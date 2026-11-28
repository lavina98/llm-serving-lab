"""Day 4: static batching - collect up to B requests, run them through the GPU TOGETHER until all of them finish.

Day 3 showed batch-1 decode leaves the GPU idle ~60% of the time: one decode step costs about the same for
1 sequence as for 16 (it's overhead-bound: Python + kernel launches, not math). So run many sequences per step.

  Day 3 (naive):     [A: prefill + 63 steps][B: prefill + 63 steps][C: ...]       one request per GPU step
  Day 4 (static):    [A+B+C+D: prefill together + 63 steps together][E+F+...]      up to B requests per GPU step

Same API as Days 2-3 (POST /v1/completions, SSE), so the load generator measures it unchanged. Extra endpoints:
  GET  /stats         batches run, mean batch size, wasted slots (for part D)
  POST /stats/reset
  POST /config        {"max_batch": 16, "window_ms": 20}   change the batching knobs without a restart (part E)

How it works (boilerplate below):
  completions() puts each request in engine.queue and streams from the request's own `out` queue.
  ONE background task, batcher(), loops forever:
      batch = await collect_batch(queue, max_batch, window)     # YOUR PART 2
      run generate_batch() for max(max_tokens) steps             # YOUR PART 1
      after each step, hand every request its token; a request that has all its tokens gets DONE
  Only batcher() touches the GPU, so there is no lock: the "line" is engine.queue.

YOUR PART: generate_batch() and collect_batch() - marked TODO. day4.py checks both before starting the server.

Run on its own:  python static_server.py --port 8300 --max-batch 16 --window-ms 20     (day4.py starts it for you)
"""
import argparse
import asyncio
import sys
import time
import traceback
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "loadgen"))
from anatomy import DEV, load  # noqa: E402
from loadgen import high_res_timer  # noqa: E402
from naive_server import DONE, MAX_CONTEXT, sse  # noqa: E402


# ---------------------------------------------------------------- YOUR PART 1: the batched model

@torch.no_grad()
def generate_batch(model, prompts: list[list[int]], max_tokens: int, pad_id: int):
    """TODO: greedy generation for SEVERAL prompts at once. A generator, like Day 1's generate_stream().

        prompts:    B prompts, each a list of token ids. They can have DIFFERENT lengths.
        max_tokens: steps to run (every sequence gets this many tokens; the server drops the extras)
        pad_id:     token id to fill the gaps with (any id works: the mask hides it)
        yields:     one list of B ints per step: [token for prompt 0, token for prompt 1, ...]

      The problem: a tensor must be a rectangle, so shorter prompts get PADDING. Pad on the LEFT, so every
      prompt's last real token is in the last column: then logits[:, -1] is the next token for every row.

      Example: prompts [[5, 6, 7], [8, 9]], pad_id 0 (B = 2, longest T = 3):
          ids  = [[5, 6, 7],      mask = [[1, 1, 1],      pos = [[0, 1, 2],
                  [0, 8, 9]]              [0, 1, 1]]              [0, 0, 1]]
        - mask: 1 = real token, 0 = padding. Attention ignores the 0s.
        - pos:  each row's REAL tokens are numbered 0, 1, 2, ... (pos = mask.cumsum(-1) - 1, then clamp(min=0)).
                Without it, GPT-2 numbers columns 0..T-1, so "8" would sit at position 1 instead of 0 and the
                short prompt would get a different answer than when served alone. The check catches that.

      Steps:
      1. Build ids, mask (both (B, T), dtype long, on the model's device: DEV) and pos.
      2. PREFILL: out = model(ids, attention_mask=mask, position_ids=pos, use_cache=True)
                  nxt = argmax of out.logits[:, -1, :], keepdim -> shape (B, 1); cache = out.past_key_values
                  yield nxt[:, 0].tolist()            (.tolist() waits for the GPU, like Day 1's int())
      3. DECODE, max_tokens - 1 times. Each step adds one column for every row:
             mask = torch.cat([mask, mask.new_ones((B, 1))], dim=1)    # the new token is real for every row
             pos  = pos[:, -1:] + 1                                      # (B, 1): each row's next position
             out  = model(nxt, attention_mask=mask, position_ids=pos, past_key_values=cache, use_cache=True)
         then the same argmax / cache / yield as in prefill.
      Day 1's generate_stream() is this with B = 1 and no padding.
    """

    B = len(prompts)
    max_len = max(len(p) for p in prompts)                  # longest prompt (max(prompts) compares contents)

    ids, mask, pos = [], [], []
    for p in prompts:
        n_pad = max_len - len(p)
        ids.append([pad_id] * n_pad + p)                     # + joins lists; .append() returns None
        mask.append([0] * n_pad + [1] * len(p))
        pos.append([0] * n_pad + list(range(len(p))))        # real tokens numbered 0, 1, 2, ...

    ids = torch.tensor(ids, device=DEV)                      # the model takes tensors, not lists: (B, T)
    mask = torch.tensor(mask, device=DEV)
    pos = torch.tensor(pos, device=DEV)

    # PREFILL: all B prompts in one pass
    out = model(ids, attention_mask=mask, position_ids=pos, use_cache=True)
    nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)  # (B, vocab) -> (B, 1)
    cache = out.past_key_values
    yield nxt[:, 0].tolist()                                 # B ints: token 1 of every request

    # DECODE: one new column per step, for every row
    for _ in range(max_tokens - 1):
        mask = torch.cat([mask, mask.new_ones((B, 1))], dim=1)   # the new token is real in every row
        pos = pos[:, -1:] + 1                                     # (B, 1): each row's next position
        out = model(nxt, attention_mask=mask, position_ids=pos, past_key_values=cache, use_cache=True)
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        cache = out.past_key_values
        yield nxt[:, 0].tolist()

# ---------------------------------------------------------------- YOUR PART 2: the batching policy

async def collect_batch(queue: asyncio.Queue, max_batch: int, window_s: float) -> list:
    """TODO: take the next batch of requests from the queue. This decides WHEN a batch starts and how big it is.

      Rules:
      1. Wait (as long as it takes) for the first request: first = await queue.get()
      2. The batching WINDOW starts now: deadline = time.perf_counter() + window_s
      3. Keep adding requests until the batch has max_batch requests OR the deadline passes:
           - a request already waiting in the queue: take it right away (queue.get_nowait()), even if the
             window is 0 or over. Never leave a waiting request behind while there's room.
           - otherwise wait for the next arrival, but only until the deadline:
                 r = await asyncio.wait_for(queue.get(), timeout=seconds_left)
             it raises asyncio.TimeoutError if nothing arrives in time -> the batch is done
      4. Return the list (1..max_batch requests, in arrival order)

      Examples (max_batch 4, window 100 ms; times from when you start waiting):
        - 6 requests already waiting           -> the first 4, immediately
        - one arrives at 0 ms, nothing else    -> [it], at 100 ms
        - arrivals at 50, 80, 120, 300 ms      -> 3 requests at 150 ms (window = 50 -> 150; 300 is too late)
        - window 0, 2 waiting                  -> both, immediately

      Mini example of wait_for:
          try:
              x = await asyncio.wait_for(queue.get(), timeout=0.05)   # an item, or ...
          except asyncio.TimeoutError:
              ...                                                     # ... nothing arrived within 50 ms
    """
    batch = [await queue.get()]                              # 1. wait as long as it takes for the first
    deadline = time.perf_counter() + window_s                # 2. the window starts now
    while len(batch) < max_batch:                            # 3. fill up to max_batch ...
        if not queue.empty():
            batch.append(queue.get_nowait())                 #    already waiting: take it, no waiting
            continue
        left = deadline - time.perf_counter()
        if left <= 0:                                        #    ... or until the window is over
            break
        try:
            batch.append(await asyncio.wait_for(queue.get(), timeout=left))   # time LEFT, not the full window
        except asyncio.TimeoutError:
            break                                            #    nobody came in time: go with what we have
    return batch


# ---------------------------------------------------------------- the server (boilerplate)

@dataclass
class Req:
    ids: list[int]
    max_tokens: int
    out: asyncio.Queue = field(default_factory=asyncio.Queue)     # SSE strings for this request, then DONE


class Engine:
    def __init__(self, max_batch: int, window_ms: float):
        self.model, self.tok = load()
        self.max_batch, self.window_s = max_batch, window_ms / 1000
        self.queue: asyncio.Queue | None = None                   # created inside the event loop (startup)
        self.reset_stats()
        warm = [[self.tok.eos_token_id] * 16]
        for _ in generate_batch(self.model, warm * 4, 4, self.tok.eos_token_id):   # pay the first CUDA calls now
            pass

    def reset_stats(self):
        self.stats = {"batches": 0, "requests": 0, "slot_steps": 0, "useful_steps": 0,
                      "prompt_slots": 0, "prompt_tokens": 0, "gpu_busy_s": 0.0, "t0": time.perf_counter()}

    def summary(self) -> dict:
        s = self.stats
        b = max(s["batches"], 1)
        return {**s, "mean_batch": s["requests"] / b,
                "slot_use": s["useful_steps"] / max(s["slot_steps"], 1),        # decode slots doing real work
                "prompt_pad_waste": 1 - s["prompt_tokens"] / max(s["prompt_slots"], 1),
                "busy": s["gpu_busy_s"] / max(time.perf_counter() - s["t0"], 1e-9),
                "max_batch": self.max_batch, "window_ms": self.window_s * 1000}


async def run_batch(engine: Engine, batch: list[Req]):
    steps = max(r.max_tokens for r in batch)
    gen = generate_batch(engine.model, [r.ids for r in batch], steps, engine.tok.eos_token_id)
    t = time.perf_counter()
    for i in range(steps):
        toks = await asyncio.to_thread(next, gen)          # one GPU step for the whole batch, off the event loop
        for r, tok_id in zip(batch, toks):
            if i < r.max_tokens:                           # finished requests stay in the batch: wasted slots
                last = i == r.max_tokens - 1
                r.out.put_nowait(sse(engine.tok.decode([tok_id]), "length" if last else None))
                if last:
                    r.out.put_nowait(DONE)
    s = engine.stats
    s["gpu_busy_s"] += time.perf_counter() - t
    s["batches"] += 1
    s["requests"] += len(batch)
    s["slot_steps"] += len(batch) * steps
    s["useful_steps"] += sum(r.max_tokens for r in batch)
    s["prompt_slots"] += len(batch) * max(len(r.ids) for r in batch)
    s["prompt_tokens"] += sum(len(r.ids) for r in batch)


async def batcher(engine: Engine):
    while True:
        batch = await collect_batch(engine.queue, engine.max_batch, engine.window_s)
        try:
            await run_batch(engine, batch)
        except Exception:                                   # don't let one bad batch kill the server
            traceback.print_exc()
            for r in batch:
                r.out.put_nowait(DONE)


def make_app(engine: Engine) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):                    # runs inside the event loop: start the batcher next to the API
        engine.queue = asyncio.Queue()
        task = asyncio.create_task(batcher(engine))
        yield
        task.cancel()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"ok": True}

    @app.get("/stats")
    async def stats():
        return engine.summary()

    @app.post("/stats/reset")
    async def reset():
        engine.reset_stats()
        return {"ok": True}

    @app.post("/config")
    async def config(req: Request):
        body = await req.json()
        engine.max_batch = int(body.get("max_batch", engine.max_batch))
        engine.window_s = float(body.get("window_ms", engine.window_s * 1000)) / 1000
        return engine.summary()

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
    ap.add_argument("--port", type=int, default=8300)
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument("--window-ms", type=float, default=20)
    a = ap.parse_args()
    high_res_timer()
    engine = Engine(a.max_batch, a.window_ms)
    print(f"static-batching server ready on http://127.0.0.1:{a.port} (max_batch {a.max_batch}, "
          f"window {a.window_ms:g} ms)", flush=True)
    uvicorn.run(make_app(engine), host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
