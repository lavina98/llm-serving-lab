"""Day 5: continuous batching - decide the batch at EVERY decode step: new requests join, finished ones leave.

Day 4's static batching had two problems:
  1. nobody can join a running batch  -> a request arriving 100 ms late waits for the whole batch (~450 ms+)
  2. finished requests keep their slot -> 46% of decode work went to sequences that were already done

Continuous batching (a.k.a. iteration-level scheduling; vLLM, TGI, TensorRT-LLM all do it):

  step 1:  A B C D
  step 2:  A B C D E        <- E arrived: prefill it, then it decodes with everyone at the next step
  ...
  step 9:  A C D E F        <- B finished and left at once; F took its slot

Same API as Days 2-4 (POST /v1/completions, SSE). Extra endpoints:
  GET /stats  steps run, mean batch size, prefills    POST /stats/reset
  GET /trace  [(time s, batch size, step ms, "prefill"/"decode"), ...] for the batch-size-over-time chart

How the pieces fit:
  RunningBatch (boilerplate): the GPU state of every running request in ONE set of tensors
      admit(req)  prefill req's prompt alone (B=1), then pad its KV cache into the batch   -> its 1st token
      step()      one decode step for every running request                                -> one token each
      remove(rows) drop those rows from the batch (and the KV cache)
  deliver(req, token) (boilerplate): send one token to req's stream; after its last token, send DONE, req.done = True
  scheduler() (YOUR PART): the loop that decides, every step, who joins and who leaves.

YOUR PART: scheduler() - marked TODO. day5.py checks it in-process before starting the server.

Day 6 adds (YOUR PART 1 + 2): newcomers join in GROUPS with one batched prefill (prefill_group, scheduler_batched),
capped by a prefill token budget. POST /config {"admit": "one"|"batched", "max_batch": .., "prefill_budget": ..}

Run on its own:  python continuous_server.py --port 8400 --max-batch 16 [--admit batched --prefill-budget 4096]
"""
import argparse
import asyncio
import sys
import time
import traceback
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "loadgen"))
from anatomy import DEV, load  # noqa: E402
from loadgen import high_res_timer  # noqa: E402
from naive_server import DONE, MAX_CONTEXT, sse  # noqa: E402


# ---------------------------------------------------------------- requests (boilerplate)

@dataclass
class Req:
    ids: list[int]
    max_tokens: int
    out: asyncio.Queue = field(default_factory=asyncio.Queue)   # SSE strings for this request's stream, then DONE
    tokens: list[int] = field(default_factory=list)              # token ids sent so far
    times: list[float] = field(default_factory=list)             # when each was sent (perf_counter), for checks
    t_arrival: float = field(default_factory=time.perf_counter)
    done: bool = False                                           # True once all max_tokens are sent


def deliver(engine, req: Req, token_id: int):
    """Send one token to req's stream. After its last token: send DONE and set req.done = True."""
    req.tokens.append(token_id)
    req.times.append(time.perf_counter())
    last = len(req.tokens) == req.max_tokens
    req.out.put_nowait(sse(engine.tok.decode([token_id]), "length" if last else None))
    if last:
        req.out.put_nowait(DONE)
        req.done = True


# ---------------------------------------------------------------- the running batch (boilerplate)

class RunningBatch:
    """Every running request's GPU state, as one batch. Row i of every tensor belongs to self.reqs[i].

      kv[layer] = (K, V), each (B, heads, L, head_dim): the KV cache of all rows, LEFT-padded to a common length L
      mask      (B, L)  1 = a real token, 0 = padding
      pos       (B, 1)  each row's next position (= its real length so far)
      nxt       (B, 1)  each row's newest token: the input of the next decode step

    Rows have different lengths (A is 300 tokens in, E just joined at 256), so they're left-padded like Day 4,
    but now the padding changes as rows join and leave. vLLM avoids this padding with PagedAttention (Week 2).
    """

    def __init__(self, model):
        self.model = model
        self.reqs: list[Req] = []
        self._kv = self._cache = None
        self.mask = self.pos = self.nxt = None
        self.trace = []                                   # (t, batch size, ms, kind)
        self.groups = []                                  # (requests, prompt tokens) per prefill call

    def __len__(self):
        return len(self.reqs)

    @property
    def kv(self):                                         # [(K, V) per layer], read from the live cache if there is one
        return [(l.keys, l.values) for l in self._cache.layers] if self._cache is not None else self._kv

    @kv.setter
    def kv(self, value):
        self._kv, self._cache = value, None

    @torch.no_grad()
    def admit(self, req: Req) -> int:
        """Day 5: prefill req's prompt ALONE (B = 1), then pad its KV cache into the batch. Returns its first token."""
        t0 = time.perf_counter()
        ids = torch.tensor([req.ids], device=DEV)
        out = self.model(ids, use_cache=True)
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        kv = [(layer.keys, layer.values) for layer in out.past_key_values.layers]
        self._merge([req], kv, torch.ones_like(ids), nxt)
        first = int(nxt)                                  # waits for the GPU
        self._log(t0, [req], "prefill")
        return first

    @torch.no_grad()
    def admit_many(self, reqs: list[Req]) -> list[int]:
        """Day 6: prefill ALL of reqs in ONE forward pass (your prefill_group), then merge them into the batch.
        Returns each newcomer's first token, in the order of reqs."""
        t0 = time.perf_counter()
        kv, mask, nxt = prefill_group(self.model, [r.ids for r in reqs])
        self._merge(reqs, kv, mask, nxt)
        firsts = nxt[:, 0].tolist()                       # waits for the GPU
        self._log(t0, reqs, "prefill")
        return firsts

    def _merge(self, reqs, kv, mask, nxt):
        """Add freshly prefilled rows to the batch. kv[layer] = (K, V) of shape (n, H, T, D), mask (n, T) LEFT-padded,
        nxt (n, 1). Pads the newcomers or the running rows on the left so both have the same length, then stacks."""
        pos = mask.sum(dim=1, keepdim=True)               # each newcomer's next position = its real length
        T = mask.shape[1]
        if not self.reqs:
            self.kv, self.mask, self.pos, self.nxt = kv, mask, pos, nxt
        else:
            L = self.mask.shape[1]
            if T < L:                                     # the newcomers are shorter: pad them on the left
                kv = [(_lpad(k, L - T), _lpad(v, L - T)) for k, v in kv]
                mask = F.pad(mask, (L - T, 0))
            elif T > L:                                   # the newcomers are longer: pad everyone else
                self.kv = [(_lpad(k, T - L), _lpad(v, T - L)) for k, v in self.kv]
                self.mask = F.pad(self.mask, (T - L, 0))
            self.kv = [(torch.cat([k0, k1]), torch.cat([v0, v1])) for (k0, v0), (k1, v1) in zip(self.kv, kv)]
            self.mask = torch.cat([self.mask, mask])
            self.pos = torch.cat([self.pos, pos])
            self.nxt = torch.cat([self.nxt, nxt])
        self.reqs.extend(reqs)

    def _log(self, t0, reqs, kind):
        self.trace.append((time.perf_counter(), len(self.reqs), (time.perf_counter() - t0) * 1000, kind))
        self.groups.append((len(reqs), sum(len(r.ids) for r in reqs)))   # (requests, prompt tokens) per prefill

    @torch.no_grad()
    def step(self) -> list[int]:
        """One decode step for every running request. Returns one token per row, in the order of self.reqs."""
        t0 = time.perf_counter()
        B = len(self.reqs)
        self.mask = torch.cat([self.mask, self.mask.new_ones((B, 1))], dim=1)
        if self._cache is None:                           # rebuilt only after admit/remove changed the rows
            self._cache = _cache(self._kv)
        out = self.model(self.nxt, attention_mask=self.mask, position_ids=self.pos, past_key_values=self._cache,
                         use_cache=True)                  # appends this step's K, V to the cache in place
        self.nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        self.pos = self.pos + 1
        toks = self.nxt[:, 0].tolist()                    # waits for the GPU
        self.trace.append((time.perf_counter(), B, (time.perf_counter() - t0) * 1000, "decode"))
        return toks

    def remove(self, rows: list[int]):
        """Drop these rows (indices into self.reqs) from the batch."""
        if not rows:
            return
        drop = set(rows)
        keep = [i for i in range(len(self.reqs)) if i not in drop]
        self.reqs = [self.reqs[i] for i in keep]
        if not keep:
            self.kv = self.mask = self.pos = self.nxt = None
            return
        idx = torch.tensor(keep, device=DEV)
        self.kv = [(k[idx], v[idx]) for k, v in self.kv]
        self.mask, self.pos, self.nxt = self.mask[idx], self.pos[idx], self.nxt[idx]
        # drop padding columns no remaining row needs (all zeros on the left), so L shrinks again
        first_real = int(self.mask.argmax(dim=1).min())
        if first_real > 0:
            self.kv = [(k[:, :, first_real:], v[:, :, first_real:]) for k, v in self.kv]
            self.mask = self.mask[:, first_real:]


def _lpad(t: torch.Tensor, n: int) -> torch.Tensor:
    return F.pad(t, (0, 0, n, 0))                         # (B, H, L, D): n zeros before position 0 on the L axis


def _cache(kv):
    from transformers import DynamicCache
    return DynamicCache(ddp_cache_data=kv)


# ---------------------------------------------------------------- DAY 6, YOUR PART 1: one prefill for many newcomers

@torch.no_grad()
def prefill_group(model, prompts: list[list[int]]):
    """TODO (Day 6): prefill several prompts in ONE forward pass. Returns (kv, mask, nxt):
        kv    [(K, V) per layer], each (n, heads, T, head_dim), T = the longest prompt   (from the model's cache)
        mask  (n, T) long, 1 = real token, 0 = padding, padding on the LEFT
        nxt   (n, 1) long, each prompt's first generated token (greedy argmax of the last position's logits)

      This is the first half of Day 4's generate_batch(): left-pad, mask, position_ids, one model call.
      1. T = longest prompt; pad each prompt on the LEFT to T (any pad id works, the mask hides it: use 0)
      2. ids, mask as tensors on DEV (dtype long);  pos = (mask.cumsum(-1) - 1).clamp(min=0)
      3. out = model(ids, attention_mask=mask, position_ids=pos, use_cache=True)
      4. nxt = argmax of out.logits[:, -1, :]  (keepdim -> shape (n, 1))
      5. kv  = [(layer.keys, layer.values) for layer in out.past_key_values.layers]

      Why bother: Day 5 prefilled newcomers ONE AT A TIME, and nobody decodes during a prefill. 16 newcomers
      = 16 prefills x ~17 ms = ~270 ms with every running request frozen (ITL p99 ~103 ms). One pass for all
      16 is ~106 ms (Day 4 part A): prefill gets batched just like decode.
    """
    
    T = max(len(p) for p in prompts)                       # longest prompt (len(max(...)) = longest LIST by value)
    ids, mask = [], []
    for p in prompts:
        n_pad = T - len(p)
        ids.append([0] * n_pad + p)                        # pad on the LEFT; + builds a new list
        mask.append([0] * n_pad + [1] * len(p))
    ids = torch.tensor(ids, device=DEV)                    # the model takes tensors, not lists
    mask = torch.tensor(mask, device=DEV)
    pos = (mask.cumsum(-1) - 1).clamp(min=0)               # once, on the whole (n, T) mask tensor

    out = model(ids, attention_mask=mask, position_ids=pos, use_cache=True)
    nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)        # (n, 1)
    kv = [(layer.keys, layer.values) for layer in out.past_key_values.layers]
    return kv, mask, nxt

# ---------------------------------------------------------------- DAY 5, YOUR PART: the scheduler

async def scheduler(engine):
    """TODO: the continuous-batching loop. Runs forever; decides at EVERY step who joins and who leaves.

      You have:
        engine.queue       asyncio.Queue of Req, in arrival order (completions() puts them there)
        engine.batch       the RunningBatch: len(batch), batch.reqs, batch.admit(r), batch.step(), batch.remove(rows)
        engine.max_batch   the most requests that may run at once
        deliver(engine, r, token_id)   sends a token to r's stream; after r's last token it sets r.done = True

      Every pass of the loop:
      1. IDLE: if nothing is running, wait (as long as it takes) for a request: r = await engine.queue.get(),
         and admit it (step 2 for this one r). Waiting with await uses no CPU, unlike a loop that keeps checking.
      2. ADMIT: while there's room (len(batch) < max_batch) and someone is waiting (not engine.queue.empty()):
             r = engine.queue.get_nowait()
             first = await asyncio.to_thread(batch.admit, r)     # prefill on the GPU, off the event loop
             deliver(engine, r, first)                           # its first token goes out right away
      3. STEP: if anything is running: toks = await asyncio.to_thread(batch.step)
             then deliver toks[i] to batch.reqs[i], for every i
      4. EVICT: remove every finished request: batch.remove([i for each i where batch.reqs[i].done])
         (Check after admitting too: a request with max_tokens = 1 is done after its first token.)

      Compare Day 4: there, the batch was chosen ONCE (collect_batch) and ran to the end. Here steps 2 and 4
      run between every decode step, so a newcomer waits for ~one step (~6 ms) instead of a whole batch, and a
      finished request's slot is free for the next step. There is no batch window: the queue fills the batch.

      Mini example of the timeline you're building (max_batch 2):
          A arrives          -> admit A (prefill), A gets token 1
          step               -> A token 2
          B arrives          -> admit B, B gets token 1
          step, step, ...    -> A and B together, one token each per step
          A done             -> remove A; C waiting -> admit C next pass
    """

    batch = engine.batch
    while True:                                               # a server never stops scheduling
        # 1. IDLE: nothing running -> sleep until a request arrives (no CPU used)
        if len(batch) == 0:
            r = await engine.queue.get()
            deliver(engine, r, await asyncio.to_thread(batch.admit, r))

        # 2. ADMIT: fill free slots from whoever is already waiting (never block here)
        while len(batch) < engine.max_batch and not engine.queue.empty():
            r = engine.queue.get_nowait()
            deliver(engine, r, await asyncio.to_thread(batch.admit, r))

        # 4a. EVICT after admit: a max_tokens=1 request is already done
        batch.remove([i for i, r in enumerate(batch.reqs) if r.done])

        # 3. STEP: one decode step for every running row
        if len(batch):
            toks = await asyncio.to_thread(batch.step)
            for r, t in zip(batch.reqs, toks):
                deliver(engine, r, t)

            # 4b. EVICT: finished rows leave now, their slots are free next pass
            batch.remove([i for i, r in enumerate(batch.reqs) if r.done])



# ---------------------------------------------------------------- DAY 6, YOUR PART 2: admit in groups

async def scheduler_batched(engine):
    """TODO (Day 6): Day 5's scheduler, but newcomers join in GROUPS: one admit_many() call per pass.

      You have (on top of Day 5's):
        engine.waiting         a collections.deque of Req: taken off the queue but not admitted yet.
                               A deque lets you look at the front (waiting[0]) before deciding to take it;
                               an asyncio.Queue doesn't. vLLM's scheduler keeps exactly such a "waiting" deque.
        engine.prefill_budget  the most PROMPT TOKENS one prefill call may take (sum of len(r.ids) in the group)
        batch.admit_many(group) -> list of first tokens, in the order of group (calls your prefill_group)

      Every pass of the loop:
      1. IDLE: nothing running and nothing waiting -> engine.waiting.append(await engine.queue.get())
      2. DRAIN: move everything already in engine.queue into engine.waiting (get_nowait while not empty)
      3. PICK a group from the FRONT of waiting (arrival order: popleft), while
             len(batch) + len(group) < max_batch                     (room)
         and adding the next prompt keeps the group's tokens <= prefill_budget,
         BUT always take at least one (a prompt longer than the budget must still get in, alone)
      4. ADMIT: if group: firsts = await asyncio.to_thread(batch.admit_many, group); deliver each its first token
      5. EVICT, STEP, deliver, EVICT: exactly as in your Day 5 scheduler

      The budget is the knob between two kinds of waiting:
        big budget   -> fewer, longer prefills: newcomers start sooner, but running rows freeze longer (ITL spikes)
        small budget -> shorter freezes, but newcomers wait more passes for their turn (TTFT grows)
      vLLM's version is max_num_batched_tokens; with chunked prefill it even splits one long prompt across steps.
    """

    batch, waiting = engine.batch, engine.waiting
    while True:                                                  # a server never stops scheduling
        # 1. IDLE: only when nothing is running AND nobody is waiting (a leftover from a full batch counts)
        if len(batch) == 0 and not waiting:
            waiting.append(await engine.queue.get())

        # 2. DRAIN: everyone who arrived meanwhile joins the line, in arrival order
        while not engine.queue.empty():
            waiting.append(engine.queue.get_nowait())

        # 3. PICK: from the front, while there's a free slot and the next prompt fits the budget
        group, tokens = [], 0
        while waiting and len(batch) + len(group) < engine.max_batch:
            nxt_len = len(waiting[0].ids)                        # peek first: if it doesn't fit, it stays in line
            if group and tokens + nxt_len > engine.prefill_budget:
                break                                            # (an empty group always takes one)
            r = waiting.popleft()
            group.append(r)
            tokens += nxt_len

        # 4. ADMIT: ONE prefill for the whole group; each newcomer gets its first token
        if group:
            firsts = await asyncio.to_thread(batch.admit_many, group)
            for r, t in zip(group, firsts):
                deliver(engine, r, t)
            batch.remove([i for i, r in enumerate(batch.reqs) if r.done])   # max_tokens=1 is done already

        # 5. STEP + EVICT: exactly as Day 5
        if len(batch):
            toks = await asyncio.to_thread(batch.step)
            for r, t in zip(batch.reqs, toks):
                deliver(engine, r, t)
            batch.remove([i for i, r in enumerate(batch.reqs) if r.done])


class Engine:
    def __init__(self, max_batch: int, model=None, tok=None, admit: str = "one", prefill_budget: int = 4096):
        if model is None:
            model, tok = load()
        self.model, self.tok = model, tok
        self.max_batch = max_batch
        self.batch = RunningBatch(model)
        self.queue: asyncio.Queue | None = None                 # created inside the event loop
        self.waiting: deque = deque()                           # Day 6: taken off the queue, not admitted yet
        self.admit = admit                                      # "one" = Day 5 scheduler, "batched" = Day 6
        self.prefill_budget = prefill_budget
        self.t0 = time.perf_counter()
        warm = Req([tok.eos_token_id] * 16, 4)                  # pay the first CUDA calls now
        self.batch.admit(warm)
        self.batch.admit(Req([tok.eos_token_id] * 8, 4))
        for _ in range(3):
            self.batch.step()
        self.batch.remove([0, 1])
        self.batch.trace.clear()
        self.batch.groups.clear()

    def summary(self) -> dict:
        tr = [x for x in self.batch.trace if x[0] >= self.t0]
        dec = [x for x in tr if x[3] == "decode"]
        pre = [x for x in tr if x[3] == "prefill"]
        g = self.batch.groups[-len(pre):] if pre else []
        return {"admit": self.admit, "prefill_budget": self.prefill_budget,
                "mean_group": sum(n for n, _ in g) / max(len(g), 1),
                "mean_group_tokens": sum(t for _, t in g) / max(len(g), 1),
                "max_prefill_ms": max((x[2] for x in pre), default=0.0),
                "decode_steps": len(dec), "prefills": len(pre),
                "mean_batch": sum(x[1] for x in dec) / max(len(dec), 1),
                "mean_step_ms": sum(x[2] for x in dec) / max(len(dec), 1),
                "mean_prefill_ms": sum(x[2] for x in pre) / max(len(pre), 1), "max_batch": self.max_batch}


async def run_scheduler(engine):
    while True:
        try:
            await (scheduler_batched if engine.admit == "batched" else scheduler)(engine)
            return
        except NotImplementedError:
            raise
        except Exception:                                       # print, fail the running requests, keep serving
            traceback.print_exc()
            for r in engine.batch.reqs:
                r.out.put_nowait(DONE)
            for r in engine.waiting:
                r.out.put_nowait(DONE)
            engine.waiting.clear()
            engine.batch.remove(list(range(len(engine.batch))))


def make_app(engine: Engine) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        engine.queue = asyncio.Queue()
        app.state.task = asyncio.create_task(run_scheduler(engine))
        yield
        app.state.task.cancel()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"ok": True}

    @app.get("/stats")
    async def stats():
        return engine.summary()

    @app.post("/stats/reset")
    async def reset():
        engine.t0 = time.perf_counter()
        engine.batch.trace.clear()
        engine.batch.groups.clear()
        return {"ok": True}

    @app.post("/config")
    async def config(req: Request):
        """Day 6: {"max_batch": 16, "admit": "one" | "batched", "prefill_budget": 4096}, no restart needed.
        Switch "admit" only between runs (it restarts the scheduler task)."""
        body = await req.json()
        engine.max_batch = int(body.get("max_batch", engine.max_batch))
        engine.prefill_budget = int(body.get("prefill_budget", engine.prefill_budget))
        if body.get("admit", engine.admit) != engine.admit:
            engine.admit = body["admit"]
            app.state.task.cancel()
            app.state.task = asyncio.create_task(run_scheduler(engine))
        return engine.summary()

    @app.get("/trace")
    async def trace():
        return [(t - engine.t0, b, ms, kind) for t, b, ms, kind in engine.batch.trace if t >= engine.t0]

    @app.post("/v1/completions")
    async def completions(req: Request):
        body = await req.json()
        if not body.get("stream"):
            raise HTTPException(400, "only \"stream\": true is supported")
        ids = engine.tok(body["prompt"])["input_ids"]
        max_tokens = int(body.get("max_tokens", 16))
        if len(ids) + max_tokens > MAX_CONTEXT:
            raise HTTPException(400, f"prompt ({len(ids)}) + max_tokens ({max_tokens}) > {MAX_CONTEXT}")
        r = Req(ids, max_tokens)
        engine.queue.put_nowait(r)

        async def stream():
            while True:
                item = await r.out.get()
                yield item
                if item is DONE:
                    return
        return StreamingResponse(stream(), media_type="text/event-stream")

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8400)
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument("--admit", choices=("one", "batched"), default="one")
    ap.add_argument("--prefill-budget", type=int, default=4096)
    a = ap.parse_args()
    high_res_timer()
    engine = Engine(a.max_batch, admit=a.admit, prefill_budget=a.prefill_budget)
    print(f"continuous-batching server ready on http://127.0.0.1:{a.port} (max_batch {a.max_batch}, "
          f"admit {a.admit}, prefill_budget {a.prefill_budget})", flush=True)
    uvicorn.run(make_app(engine), host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
