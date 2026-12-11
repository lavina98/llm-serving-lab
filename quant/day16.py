"""Day 16: SGLang vs vLLM on Qwen2.5-1.5B (bf16) - same GPU, same model, same KV cache size, same limits.

  check - your three functions below, against hand-worked cases
  A. Setup: both engines get 86,016 KV tokens, at most 64 running requests, 2,048-token prefill chunks, 4,096 context
  B. Plain traffic, nothing to reuse: unique 64-token prompts -> 256 tokens, 1 / 16 / 64 users.
     Same model, same memory: is one engine simply faster?
  C. Shared system prompt: 16 users; every prompt = the SAME 1,500-token system prompt + 64 unique tokens -> 64 out.
     vLLM caches in 64-token blocks, SGLang token by token (a radix tree). Hit rate vs your expected_hit_rate()
  D. Multi-turn chat: 32 users, each has an 8-turn conversation, thinks 1 s between turns, and every turn resends
     the whole history. vLLM (prefix cache on) vs SGLang (radix cache on) vs SGLang with --disable-radix-cache.
     Hit rate vs your expected_hit_rate(); throughput vs your chat_throughput()
  -> day16.png, results/day16.json, logs/day16_*.log

YOUR PART: make_conversation(), expected_hit_rate(), chat_throughput() below - marked TODO.

Run (Windows, from quant/):  python day16.py     (~15 min; 3 server starts. Plugged in)
"""
import asyncio
import json
import random
import re
import subprocess
import sys
import time
from itertools import count
from pathlib import Path

import httpx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "vllm"))
sys.path.insert(0, str(ROOT / "loadgen"))
import loadgen  # noqa: E402
from day8 import check_parse, parse_metrics  # noqa: E402
from loadgen import HEADER, Workload, high_res_timer, new_client, row, run, run_closed  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
RESULTS, LOGS = HERE / "results", HERE / "logs"
URL = "http://127.0.0.1:8000"
SLO_TTFT_MS, SLO_TPOT_MS = 500, 50
MODEL = "~/models/Qwen2.5-1.5B-Instruct"
NAME = "qwen"

KV_TOKENS = 86_016          # what vLLM gets at --gpu-memory-utilization 0.85 (Day 14); SGLang is capped to the same
VLLM_ARGS = "--gpu-memory-utilization 0.85 --max-model-len 4096 --max-num-seqs 64 --max-num-batched-tokens 2048"
SGL_ARGS = (f"--mem-fraction-static 0.8 --context-length 4096 --max-running-requests 64 --max-total-tokens {KV_TOKENS} "
            f"--chunked-prefill-size 2048 --cuda-graph-max-bs-decode 64 --enable-metrics")
SERVERS = {   # name -> (engine, extra flags)
    "vllm": ("vllm", ""),
    "sglang": ("sglang", ""),
    "sglang-nocache": ("sglang", "--disable-radix-cache"),
}
PAGE = {"vllm": 64, "sglang": 1}    # cache granularity in tokens: vLLM's KV block; SGLang's radix tree (page_size 1)

USERS_B, WL_B = (1, 16, 64), dict(prompt_len=64, max_tokens=256)
USERS_C, SYSTEM_C, UNIQUE_C, OUT_C, N_C = 16, 1500, 64, 64, 64
USERS_D, TURNS_D, SYSTEM_D, USER_D, ANSWER_D, THINK_D = 32, 8, 500, 80, 80, 1.0


# ---------------------------------------------------------------- YOUR PART

def make_conversation(system: list[int], turns: int, user_len: int, answer_len: int, new_tokens) -> list[list[int]]:
    """TODO: the prompt (a list of token ids) that a chat app sends on each turn of ONE conversation.

      A chat API has no memory: every turn resends the system prompt + the whole history so far + the new message.
        turn 1 prompt = system + user_1
        turn 2 prompt = system + user_1 + answer_1 + user_2
        turn 3 prompt = system + user_1 + answer_1 + user_2 + answer_2 + user_3     ... and so on
      new_tokens(n) returns n fresh token ids. Draw them in conversation order: user_1, answer_1, user_2, answer_2, ...
      (answer_k is our stand-in for what the model said on turn k. The real reply would differ, see NOTES.)
      Return the list of `turns` prompts.

      Check (tokens from 100 up): system [1, 2], 3 turns, user_len 2, answer_len 1 ->
        [[1, 2, 100, 101],  [1, 2, 100, 101, 102, 103, 104],  [1, 2, 100, 101, 102, 103, 104, 105, 106, 107]]
    """
    # (fixed by Claude) one history that GROWS, instead of fresh tokens per turn: the same tokens must repeat
    # in every later turn, or there's no shared prefix for the cache to reuse
    result = []
    history = list(system)
    for i in range(0, turns):
        history.extend(new_tokens(user_len))       # user_k
        result.append(list(history))               # this turn's prompt (a COPY: history keeps growing)
        history.extend(new_tokens(answer_len))     # answer_k, part of every later turn
    return result


def expected_hit_rate(prompt_lens: list[int], system_len: int, page: int) -> float:
    """TODO: the fraction of prompt tokens that should come from the prefix cache, over one conversation.

      prompt_lens[k] is the length of turn k's prompt. What's already in the cache when turn k arrives?
        - turn 1: only the system prompt (other users sent it already)
        - turn k > 1: the previous turn's whole prompt (it's a prefix of this one). Not the previous answer:
          the cache holds what the model REALLY generated, and our history has a stand-in there
      The cache only reuses whole pages: a cached prefix of L tokens gives (L // page) * page tokens.
      vLLM: page = 64 (a KV block). SGLang: page = 1 (every token).
      hit rate = sum of cached tokens / sum of prompt tokens.

      Check: ([4, 7, 10], system 2, page 1) -> (2 + 4 + 7) / 21 = 0.619;  (same, page 4) -> (0 + 4 + 4) / 21 = 0.381;
             ([1564], system 1500, page 64) -> 1472 / 1564 = 0.941
    """

    cached=[]

    cached.append((system_len// page) *page)
    for i in range(0, len(prompt_lens)-1):
        cached.append((prompt_lens[i]// page) *page)

    return sum(cached)/sum(prompt_lens)


def chat_throughput(users: int, response_s: float, think_s: float) -> float:
    """TODO: requests per second from `users` chat users (a closed loop WITH think time).

      Each user does this forever: send a turn, wait response_s for the whole reply, think for think_s, repeat.
      How many turns per second does ONE user send? Then all of them? (This is Little's law again, with
      think time: users = throughput x (response + think). It's called the "response time law".)

      Check: (32, 3.0, 1.0) -> 8.0;  (10, 0.5, 2.0) -> 4.0
    """
    return users/(response_s+think_s)


def check_mine() -> bool:
    try:
        nxt = count(100)
        conv = make_conversation([1, 2], 3, 2, 1, lambda n: [next(nxt) for _ in range(n)])
        h = (expected_hit_rate([4, 7, 10], 2, 1), expected_hit_rate([4, 7, 10], 2, 4), expected_hit_rate([1564], 1500, 64))
        t = (chat_throughput(32, 3.0, 1.0), chat_throughput(10, 0.5, 2.0))
    except NotImplementedError as e:
        print(f"check:  ❌ TODO not done yet: {e}()")
        return False
    except Exception as e:
        print(f"check:  ❌ crashed: {e!r}")
        return False
    want_c = [[1, 2, 100, 101], [1, 2, 100, 101, 102, 103, 104], [1, 2, 100, 101, 102, 103, 104, 105, 106, 107]]
    ok_c = conv == want_c
    ok_h = all(abs(a - b) < 1e-3 for a, b in zip(h, (13 / 21, 8 / 21, 1472 / 1564)))
    ok_t = all(abs(a - b) < 1e-6 for a, b in zip(t, (8.0, 4.0)))
    print("make_conversation:", "✅ 3 prompts of 4, 7, 10 tokens" if ok_c else f"❌ got {conv}, want {want_c}")
    print("expected_hit_rate:", "✅ 0.619, 0.381, 0.941" if ok_h else f"❌ got {h}, want (0.619, 0.381, 0.941)")
    print("chat_throughput:  ", "✅ 8.0, 4.0" if ok_t else f"❌ got {t}, want (8.0, 4.0)")
    return ok_c and ok_h and ok_t


# ---------------------------------------------------------------- servers

def wait_up(p, name, timeout_s=600):
    """Like Day 8's wait_health, but SGLang's /health generates one token before it answers: ~1.0 s, every time.
    Day 8 gave each try 1 s, so it timed out by a hair and never saw the server come up."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if p.poll() is not None:
            raise RuntimeError(f"{name} exited during startup")
        try:
            if httpx.get(f"{URL}/health", timeout=10).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"{name} did not start within {timeout_s} s")


def start(tag):
    engine, extra = SERVERS[tag]
    LOGS.mkdir(exist_ok=True)
    log = open(LOGS / f"day16_{tag}.log", "w", encoding="utf-8")
    if engine == "vllm":
        cmd = (f"source ~/vllm-env/bin/activate && HF_HUB_OFFLINE=1 exec vllm serve {MODEL} --port 8000 "
               f"--served-model-name {NAME} {VLLM_ARGS} {extra}")
    else:   # SGLang compiles a few kernels with ninja + nvcc on first use
        cmd = (f"source ~/sglang-env/bin/activate && export CUDA_HOME=/usr/local/cuda-12.6 && "
               f"export PATH=$CUDA_HOME/bin:$PATH && HF_HUB_OFFLINE=1 exec python -m sglang.launch_server "
               f"--model-path {MODEL} --port 8000 --served-model-name {NAME} {SGL_ARGS} {extra}")
    p = subprocess.Popen(["wsl", "-e", "bash", "-lc", cmd], stdout=log, stderr=subprocess.STDOUT)
    print(f"\n{'=' * 110}\nstarting {tag} {extra}...", flush=True)
    t0 = time.time()
    wait_up(p, f"{tag} (see logs/day16_{tag}.log)")
    up = time.time() - t0
    print(f"  up in {up:.0f} s", flush=True)
    return p, up


def stop(p=None):
    subprocess.run(["wsl", "-e", "bash", "-lc",
                    "pkill -INT -f '[v]llm.entrypoints' ; pkill -INT -f '[s]glang.launch_server' ; sleep 5 ; "
                    "pkill -9 -f '[v]llm.entrypoints' ; pkill -9 -f 'VLLM::' ; pkill -9 -f '[s]glang' ; true"],
                   capture_output=True)
    if p:
        p.terminate()
    time.sleep(3)


def log_facts(tag) -> dict:
    t = (LOGS / f"day16_{tag}.log").read_text(encoding="utf-8", errors="replace")
    f = {}
    for k, pat in (("kv_tokens", r"KV cache size:\s*([\d,]+)\s*tokens"),             # vLLM
                   ("kv_tokens", r"max_total_num_tokens=(\d+)"),                     # SGLang
                   ("weights_gib", r"Model loading took ([\d.]+) GiB"),
                   ("graph_bs", r"decode CUDA graph end\. bs=(\[[^\]]*\])")):
        m = re.search(pat, t)
        if m and k not in f:
            f[k] = m.group(1) if k == "graph_bs" else float(m.group(1).replace(",", ""))
    return f


# The two engines name their /metrics differently
METRIC = {"vllm": dict(running="vllm:num_requests_running", waiting="vllm:num_requests_waiting",
                       hits="vllm:prefix_cache_hits", queries="vllm:prefix_cache_queries"),
          "sglang": dict(running="sglang:num_running_reqs", waiting="sglang:num_queue_reqs",
                         hits="sglang:cached_tokens_total", queries="sglang:prompt_tokens_total")}


def metrics(engine) -> dict:
    m = parse_metrics(httpx.get(f"{URL}/metrics", timeout=5).text)
    pick = lambda name: sum(v for k, v in m.items() if k.startswith(name))  # noqa: E731
    return {k: pick(v) for k, v in METRIC[engine].items()}


class Sampler:
    """Polls /metrics every 100 ms: mean running (batch size) while busy, peak waiting; prefix-cache hit rate."""
    def __init__(self, engine):
        self.engine, self.samples, self.stop = engine, [], asyncio.Event()

    async def __aenter__(self):
        self.m0 = metrics(self.engine)

        async def loop():
            async with httpx.AsyncClient() as c:
                while not self.stop.is_set():
                    try:
                        m = parse_metrics((await c.get(f"{URL}/metrics", timeout=2)).text)
                        names = METRIC[self.engine]
                        self.samples.append([sum(v for k, v in m.items() if k.startswith(names[x]))
                                             for x in ("running", "waiting")])
                    except httpx.HTTPError:
                        pass
                    try:
                        await asyncio.wait_for(self.stop.wait(), 0.1)
                    except asyncio.TimeoutError:
                        pass
        self.task = asyncio.create_task(loop())
        return self

    async def __aexit__(self, *a):
        self.stop.set()
        await self.task
        m1 = metrics(self.engine)
        q = m1["queries"] - self.m0["queries"]
        busy = [r for r, _ in self.samples if r > 0] or [0.0]
        self.summary = {"mean_running": sum(busy) / len(busy),
                        "max_waiting": max((w for _, w in self.samples), default=0.0),
                        "hit_rate": (m1["hits"] - self.m0["hits"]) / q if q > 0 else 0.0,
                        "prompt_tokens": q}


_rng = random.Random(0)


def fresh(n):
    """n random token ids: never seen before, so nothing to reuse (Qwen's vocab is 151,936)."""
    return [_rng.randrange(1000, 150000) for _ in range(n)]


async def send_ids(client, ids, max_tokens):
    """Send one prompt given as token ids (both engines accept them). send_request calls make_prompt()
    before its first await, so swapping it right before the call is safe in single-threaded asyncio."""
    loadgen.make_prompt = lambda n: ids
    return await loadgen.send_request(client, URL, Workload(model=NAME, prompt_len=len(ids), max_tokens=max_tokens))


# ---------------------------------------------------------------- B. plain traffic

async def closed(engine, wl, users, n):
    async with Sampler(engine) as s:
        recs = await run_closed(URL, wl, users, n)
    return {"server": s.summary, **run(recs, SLO_TTFT_MS, SLO_TPOT_MS)}


def part_b(tag, engine):
    print(f"\nB. {tag}: unique {WL_B['prompt_len']}-token prompts -> {WL_B['max_tokens']} tokens\n" + HEADER +
          " | running  waiting")
    loadgen.make_prompt = fresh
    rows = []
    for c in USERS_B:
        random.seed(c)
        r = {"users": c, **asyncio.run(closed(engine, Workload(model=NAME, **WL_B), c, max(8, 2 * c)))}
        print(row(f"C={c}", r) + f" | {r['server']['mean_running']:>7.1f} {r['server']['max_waiting']:>8.0f}", flush=True)
        rows.append(r)
    return rows


# ---------------------------------------------------------------- C. shared system prompt

def part_c(tag, engine):
    system = fresh(SYSTEM_C)
    loadgen.make_prompt = lambda n: system + fresh(n - SYSTEM_C)
    r = asyncio.run(closed(engine, Workload(model=NAME, prompt_len=SYSTEM_C + UNIQUE_C, max_tokens=OUT_C), USERS_C, N_C))
    r["expected_hit"] = expected_hit_rate([SYSTEM_C + UNIQUE_C], SYSTEM_C, PAGE[engine])
    print(f"\nC. {tag}: {USERS_C} users, {SYSTEM_C}-token shared system prompt + {UNIQUE_C} unique -> {OUT_C}\n"
          + HEADER + " | hit rate (expected)\n" + row("shared", r) +
          f" | {r['server']['hit_rate']:>8.1%} ({r['expected_hit']:.1%})", flush=True)
    return r


# ---------------------------------------------------------------- D. multi-turn chat

async def chat_run(engine):
    system = fresh(SYSTEM_D)                                    # every user's app has the same system prompt
    convs = [make_conversation(system, TURNS_D, USER_D, ANSWER_D, fresh) for _ in range(USERS_D)]
    assert all(len(c) == TURNS_D for c in convs), "make_conversation must return one prompt per turn"
    recs = []
    async with new_client() as client:
        async def user(i, prompts):
            await asyncio.sleep(THINK_D * i / USERS_D)          # stagger the starts over one think time
            for ids in prompts:
                recs.append(await send_ids(client, ids, ANSWER_D))
                await asyncio.sleep(THINK_D)
        async with Sampler(engine) as s:
            t0 = time.perf_counter()
            await asyncio.gather(*(user(i, c) for i, c in enumerate(convs)))
            wall = time.perf_counter() - t0
    r = {"server": s.summary, **run(recs, SLO_TTFT_MS, SLO_TPOT_MS)}
    ok = [x for x in recs if x["ok"]]
    r["wall_s"], r["turns_per_s"] = wall, len(ok) / wall
    r["mean_e2e_s"] = sum(x["e2e_ms"] for x in ok) / max(1, len(ok)) / 1000
    r["predicted_turns_per_s"] = chat_throughput(USERS_D, r["mean_e2e_s"], THINK_D)
    r["expected_hit"] = expected_hit_rate([len(p) for p in convs[0]], SYSTEM_D, PAGE[engine])
    r["prompt_lens"] = [len(p) for p in convs[0]]
    return r


def part_d(tag, engine):
    random.seed(16)
    r = asyncio.run(chat_run(engine))
    if tag == "sglang-nocache":
        r["expected_hit"] = 0.0
    print(f"\nD. {tag}: {USERS_D} users x {TURNS_D} turns, think {THINK_D:.0f} s, prompts "
          f"{r['prompt_lens'][0]} -> {r['prompt_lens'][-1]} tokens, {ANSWER_D} out\n" + HEADER +
          " | hit rate (expected) | turns/s (chat_throughput)\n" + row("chat", r) +
          f" | {r['server']['hit_rate']:>8.1%} ({r['expected_hit']:.1%}) | "
          f"{r['turns_per_s']:.2f} ({r['predicted_turns_per_s']:.2f})", flush=True)
    return r


# ---------------------------------------------------------------- report

def report(res, facts):
    print("\n" + "=" * 110 + "\nA. SETUP\n")
    for tag, f in facts.items():
        print(f"  {tag:>15}: KV {f.get('kv_tokens', 0):>9,.0f} tokens | up in {f['up_s']:>4.0f} s"
              + (f" | decode CUDA graphs for batch {f['graph_bs']}" if "graph_bs" in f else ""))

    print("\nB. PLAIN TRAFFIC (unique 64 -> 256)\n")
    print(f"  {'users':>5} | {'TPOT vLLM':>9} {'SGLang':>7} | {'TTFT p50 vLLM':>13} {'SGLang':>7} | "
          f"{'req/s vLLM':>10} {'SGLang':>7}")
    for i, c in enumerate(USERS_B):
        v, s = res["vllm"]["B"][i], res["sglang"]["B"][i]
        print(f"  {c:>5} | {v['tpot_ms']['p50']:>9.1f} {s['tpot_ms']['p50']:>7.1f} | "
              f"{v['ttft_ms']['p50']:>13.0f} {s['ttft_ms']['p50']:>7.0f} | {v['req_per_s']:>10.2f} {s['req_per_s']:>7.2f}")

    print(f"\nC. SHARED SYSTEM PROMPT ({SYSTEM_C} + {UNIQUE_C} -> {OUT_C}, {USERS_C} users)\n")
    print(f"  {'engine':>15} | {'hit rate':>8} {'expected':>8} | {'TTFT p50':>8} {'p99':>6} | {'req/s':>6}")
    for tag in ("vllm", "sglang"):
        r = res[tag]["C"]
        print(f"  {tag:>15} | {r['server']['hit_rate']:>8.1%} {r['expected_hit']:>8.1%} | "
              f"{r['ttft_ms']['p50']:>8.0f} {r['ttft_ms']['p99']:>6.0f} | {r['req_per_s']:>6.2f}")

    print(f"\nD. MULTI-TURN CHAT ({USERS_D} users x {TURNS_D} turns, think {THINK_D:.0f} s)\n")
    print(f"  {'engine':>15} | {'hit rate':>8} {'expected':>8} | {'TTFT p50':>8} {'p99':>6} | {'TPOT p50':>8} | "
          f"{'mean E2E s':>10} | {'turns/s':>7} {'predicted':>9}")
    for tag in SERVERS:
        r = res[tag]["D"]
        print(f"  {tag:>15} | {r['server']['hit_rate']:>8.1%} {r['expected_hit']:>8.1%} | "
              f"{r['ttft_ms']['p50']:>8.0f} {r['ttft_ms']['p99']:>6.0f} | {r['tpot_ms']['p50']:>8.1f} | "
              f"{r['mean_e2e_s']:>10.2f} | {r['turns_per_s']:>7.2f} {r['predicted_turns_per_s']:>9.2f}")


def chart(res):
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    colors = {"vllm": "#1f77b4", "sglang": "#d62728", "sglang-nocache": "#ff9896"}
    for tag in ("vllm", "sglang"):
        b = res[tag]["B"]
        ax[0, 0].plot(USERS_B, [r["tpot_ms"]["p50"] for r in b], "o-", color=colors[tag], label=tag)
        ax[0, 1].plot(USERS_B, [r["req_per_s"] for r in b], "o-", color=colors[tag], label=tag)
    ax[0, 0].set(title="B. plain traffic: TPOT p50 (ms)", xlabel="users", xscale="log", xticks=USERS_B,
                 xticklabels=USERS_B)
    ax[0, 1].set(title="B. plain traffic: requests/s", xlabel="users", xscale="log", xticks=USERS_B,
                 xticklabels=USERS_B)
    tags = list(SERVERS)
    d = [res[t]["D"] for t in tags]
    ax[1, 0].bar(tags, [r["ttft_ms"]["p50"] for r in d], color=[colors[t] for t in tags], label="p50")
    ax[1, 0].scatter(tags, [r["ttft_ms"]["p99"] for r in d], color="k", marker="_", s=400, label="p99", zorder=3)
    ax[1, 0].set(title="D. multi-turn chat: TTFT (ms)")
    x = range(len(tags))
    ax[1, 1].bar([i - 0.2 for i in x], [r["server"]["hit_rate"] * 100 for r in d], 0.4,
                 color=[colors[t] for t in tags], label="measured")
    ax[1, 1].bar([i + 0.2 for i in x], [r["expected_hit"] * 100 for r in d], 0.4, color="lightgray",
                 label="your expected_hit_rate")
    ax[1, 1].set(title="D. multi-turn chat: prefix-cache hit rate (%)", xticks=list(x), xticklabels=tags, ylim=(0, 100))
    for a in ax.flat:
        a.grid(alpha=0.3)
        a.legend()
    fig.suptitle("Day 16: SGLang vs vLLM, Qwen2.5-1.5B bf16, RTX 3050 8 GB, 86,016 KV tokens each")
    fig.tight_layout()
    fig.savefig(HERE / "day16.png", dpi=110)
    print(f"\nsaved {HERE / 'day16.png'}")


def main():
    if not (check_parse() and check_mine()):
        return
    high_res_timer()
    RESULTS.mkdir(exist_ok=True)
    stop()
    res, facts = {}, {}
    for tag, (engine, _) in SERVERS.items():
        p, up = start(tag)
        try:
            facts[tag] = {"up_s": up, **log_facts(tag)}
            res[tag] = {}
            if tag != "sglang-nocache":
                res[tag]["B"] = part_b(tag, engine)
                res[tag]["C"] = part_c(tag, engine)
            res[tag]["D"] = part_d(tag, engine)
        finally:
            stop(p)
    report(res, facts)
    chart(res)
    out = RESULTS / "day16.json"
    out.write_text(json.dumps({"facts": facts, "results": res}, indent=1, default=str))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
