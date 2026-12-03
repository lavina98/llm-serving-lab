"""Day 11: chunked prefill (max_num_batched_tokens) + prefix caching, on Qwen2.5-1.5B.

  check - your chunk_schedule() and block_hashes() / cached_tokens(), against hand-worked cases
  A. Chunked prefill: --max-num-batched-tokens 512 / 2048 (default here) / 8192. 16 users, half send 64-token
     prompts, half 2,048. Small budget = short steps (smooth ITL) but long prompts take more steps (slower TTFT).
     Your chunk schedule x a step-time model -> predicted worst step and long-prompt TTFT, vs measured
  B. Prefix caching: every prompt = the SAME 1,536-token "system prompt" + 64 unique tokens.
     Caching off vs on, plus all-unique prompts with caching on (the control). Hit rate from vLLM's /metrics
  -> day11.png, results/day11.json, logs/day11_*.log

YOUR PART: chunk_schedule(), block_hashes(), cached_tokens() below - marked TODO.

Run (Windows, from vllm/):  python day11.py     (~10 min; 5 vLLM restarts. Plugged in)
"""
import asyncio
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import httpx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "loadgen"))
import loadgen  # noqa: E402
from day8 import MetricsSampler, check_parse, parse_metrics, wait_health  # noqa: E402
from loadgen import HEADER, Workload, high_res_timer, row, run, run_closed  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
RESULTS, LOGS = HERE / "results", HERE / "logs"
URL = "http://127.0.0.1:8000"
SLO_TTFT_MS, SLO_TPOT_MS = 500, 50
MODEL = "~/models/Qwen2.5-1.5B-Instruct"
BLOCK = 64                                   # vLLM 0.34's KV block size (tokens)

# Step-time model for Qwen on this GPU (Claude's, from Days 9-10):
#   a step reads the weights (~16 ms floor) and does 2 x 1.54e9 FLOPs per token it processes, at ~19 TFLOPS
#   (Day 9: a step carrying a 2,048-token chunk took ~334 ms)
FLOOR_MS, FLOPS_PER_TOKEN, EFF_FLOPS = 16.0, 2 * 1.54e9, 19e12

BUDGETS = (512, 2048, 8192)
USERS_A, OUT_A = 16, 128
SHORT, LONG = 64, 2048
WL_A = Workload(prompt_len_mix=(SHORT, LONG), max_tokens=OUT_A, model="qwen")
USERS_B, PREFIX, UNIQUE, OUT_B = 16, 1536, 64, 64


def step_ms(tokens: int) -> float:
    """Claude's model: time of one engine step that processes `tokens` tokens (decode rows + prefill chunk)."""
    return max(FLOOR_MS, tokens * FLOPS_PER_TOKEN / EFF_FLOPS * 1000)


# ---------------------------------------------------------------- YOUR PART

def chunk_schedule(prompt_tokens: int, decode_rows: int, budget: int) -> list[int]:
    """TODO: how vLLM's chunked prefill splits ONE new prompt across steps.

      Every step has a token budget (max_num_batched_tokens). The scheduler fills it in this order:
        1. each running decode request gets 1 token (decodes go FIRST, so they never stall for a whole prompt)
        2. whatever budget is left goes to the new prompt's prefill, as one chunk
      Repeat until the whole prompt is prefilled. Return the list of chunk sizes, one per step.

        chunk_schedule(2000, 16, 512)  -> [496, 496, 496, 496, 16]     (512 - 16 = 496 per step)
        chunk_schedule(2000, 16, 8192) -> [2000]
      (Assume decode_rows < budget.)
    """

    schedule =[]
    while prompt_tokens>0:
        current = min(prompt_tokens, budget-decode_rows)
        schedule.append(current)
        prompt_tokens -= current

    return schedule


def block_hashes(token_ids: list[int], block: int) -> list[int]:
    """TODO: prefix caching identifies each FULL block of KV by a hash of
           (the previous block's hash, this block's tokens)
      - a CHAIN, so a block only matches if everything before it matched too.
      Python: hash((prev_hash, tuple(chunk))), with prev_hash = None for the first block.
      Skip the last block if it is partial (not full blocks can't be shared).

        block_hashes(list(range(150)), 64) -> 2 hashes (tokens 0-63 and 64-127; the last 22 tokens are skipped)
    """
    hashes = []                              # not "hash": that name hides Python's hash() we need below
    prev = None                              # the chain: each block's hash includes the previous one
    elements = len(token_ids) // block       # FULL blocks only (ceil would include the partial last block)
    for i in range(0, elements):
        prev = hash((prev, tuple(token_ids[i*block: (i+1)*block])))
        hashes.append(prev)

    return hashes

def cached_tokens(cache: set, token_ids: list[int], block: int) -> int:
    """TODO: how many of this prompt's tokens can skip prefill, given `cache` = the set of block hashes already
      in the KV cache? Walk this prompt's block_hashes() from the start; count blocks while they are in the cache,
      stop at the first miss. Return the count in TOKENS (blocks x block).
    """

    hashes = block_hashes(token_ids, block)
    hits = 0
    for h in hashes:
        if h not in cache:                   # cache is a set: membership with "in", not cache[h]
            break
        hits += 1                            # a counter, so "every block hit" counts all of them

    return hits*block


def check_mine() -> bool:
    try:
        s1, s2, s3 = chunk_schedule(2000, 16, 512), chunk_schedule(2000, 16, 8192), chunk_schedule(100, 0, 64)
        a = list(range(1000, 2600))                     # 1,600 tokens
        cache = set(block_hashes(a, 64))
        h = len(block_hashes(list(range(150)), 64))
        c_same_prefix = cached_tokens(cache, a[:1536] + [7] * 64, 64)    # same 1,536 tokens, new tail
        c_short_prefix = cached_tokens(cache, a[:1500] + [7] * 100, 64)  # shares 1,500: only full blocks count
        c_first_diff = cached_tokens(cache, [7] + a[1:], 64)             # differs ONLY in token 0
    except NotImplementedError as e:
        print(f"check:  ❌ {e}")
        return False
    except Exception as e:
        print(f"check:  ❌ crashed: {e!r}")
        return False
    ok_s = s1 == [496, 496, 496, 496, 16] and s2 == [2000] and s3 == [64, 36]
    ok_h = h == 2
    ok_c = (c_same_prefix, c_short_prefix, c_first_diff) == (1536, 1472, 0)
    print("chunk_schedule:", f"✅ 2,000 tokens, 16 decodes: budget 512 -> {s1}; 8192 -> {s2}" if ok_s
          else f"❌ got {s1} / {s2} / {s3}, want [496, 496, 496, 496, 16] / [2000] / [64, 36]")
    print("block_hashes:  ", "✅ 150 tokens -> 2 full blocks" if ok_h else f"❌ 150 tokens gave {h} hashes, want 2")
    print("cached_tokens: ", "✅ same 1,536 prefix -> 1,536; shares 1,500 -> 1,472; token 0 differs -> 0 (the chain)"
          if ok_c else f"❌ got {(c_same_prefix, c_short_prefix, c_first_diff)}, want (1536, 1472, 0)")
    return ok_s and ok_h and ok_c


# ---------------------------------------------------------------- prompts as token ids (exact control)

_rng = random.Random(0)
SYSTEM = [random.Random(42).randrange(1000, 100000) for _ in range(PREFIX)]   # the shared "system prompt"


def use_prompts(kind):
    """Swap the load generator's prompt maker: vLLM's /v1/completions also accepts a list of token ids."""
    if kind == "unique":
        loadgen.make_prompt = lambda n: [_rng.randrange(1000, 100000) for _ in range(n)]
    elif kind == "shared":
        loadgen.make_prompt = lambda n: SYSTEM + [_rng.randrange(1000, 100000) for _ in range(n - PREFIX)]


# ---------------------------------------------------------------- vLLM

def start_vllm(tag, extra):
    LOGS.mkdir(exist_ok=True)
    log = open(LOGS / f"day11_{tag}.log", "w", encoding="utf-8")
    cmd = (f"source ~/vllm-env/bin/activate && HF_HUB_OFFLINE=1 exec vllm serve {MODEL} --port 8000 "
           f"--served-model-name qwen --gpu-memory-utilization 0.85 --max-model-len 4096 {extra}")
    p = subprocess.Popen(["wsl", "-e", "bash", "-lc", cmd], stdout=log, stderr=subprocess.STDOUT)
    print(f"\nstarting vLLM: {tag} ({extra}) ...", flush=True)
    wait_health(URL, p, f"vLLM {tag} (see logs/day11_{tag}.log)")
    return p


def stop_vllm(p):
    subprocess.run(["wsl", "-e", "bash", "-lc", "pkill -INT -f '[v]llm serve' ; sleep 4; pkill -9 -f '[v]llm serve' ; true"],
                   capture_output=True)
    p.terminate()
    time.sleep(3)


def prefix_counters() -> tuple[float, float]:
    m = parse_metrics(httpx.get(f"{URL}/metrics", timeout=5).text)
    pick = lambda s: sum(v for k, v in m.items() if k.startswith(f"vllm:prefix_cache_{s}"))  # noqa: E731
    return pick("hits"), pick("queries")


def closed(wl, c, n, seed):
    random.seed(seed)
    h0, q0 = prefix_counters()
    with MetricsSampler(URL) as s:
        recs = asyncio.run(run_closed(URL, wl, c, n))
    h1, q1 = prefix_counters()
    r = {"server": s.summary(), "hit_rate": (h1 - h0) / (q1 - q0) if q1 > q0 else 0.0,
         **run(recs, SLO_TTFT_MS, SLO_TPOT_MS)}
    return r


# ---------------------------------------------------------------- experiments

def part_a():
    print("\n" + "=" * 110 + f"\nA. CHUNKED PREFILL: {USERS_A} users, prompts {SHORT} or {LONG} tokens -> {OUT_A}\n")
    use_prompts("unique")
    rows = []
    for b in BUDGETS:
        p = start_vllm(f"budget{b}", f"--disable-prefix-caching --max-num-batched-tokens {b}")
        try:
            print(HEADER + " | running")
            r = closed(WL_A, USERS_A, 3 * USERS_A, seed=b)
            print(row(f"b={b}", r) + f" | {r['server']['mean_batch']:>7.1f}", flush=True)
            rows.append({"budget": b, **r})
        finally:
            stop_vllm(p)
    return rows


def predict_a():
    out = []
    for b in BUDGETS:
        chunks = chunk_schedule(LONG, USERS_A - 1, b)
        steps = [step_ms(min(b, c + USERS_A - 1)) for c in chunks]
        out.append({"budget": b, "chunks": len(chunks), "worst_step_ms": max(steps), "long_prefill_ms": sum(steps)})
    return out


def part_b():
    print("\n" + "=" * 110 + f"\nB. PREFIX CACHING: {USERS_B} users, prompt = {PREFIX} shared + {UNIQUE} unique tokens "
          f"-> {OUT_B}\n")
    wl = Workload(prompt_len=PREFIX + UNIQUE, max_tokens=OUT_B, model="qwen")
    runs = {}
    for tag, extra, kinds in (("cache_off", "--disable-prefix-caching", ("shared",)),
                              ("cache_on", "--enable-prefix-caching", ("shared", "unique"))):
        p = start_vllm(tag, extra)
        try:
            print(HEADER + " | hit rate")
            for kind in kinds:
                use_prompts(kind)
                r = closed(wl, USERS_B, 4 * USERS_B, seed=1)
                label = f"{tag.replace('cache_', '')}/{kind}"
                print(row(label, r) + f" | {r['hit_rate']:>7.0%}", flush=True)
                runs[label] = r
        finally:
            stop_vllm(p)
    return runs


def report(a, pa, b):
    print("\n" + "=" * 110 + "\nA. YOUR CHUNK SCHEDULE x STEP MODEL vs MEASURED\n")
    print(f"{'budget':>7} | {'chunks':>6} {'pred worst step':>15} {'pred long prefill':>17} | {'ITL p99':>8} "
          f"{'TTFT p50':>9} {'TTFT p99':>9} {'req/s':>6}")
    for r, p in zip(a, pa):
        print(f"{r['budget']:>7} | {p['chunks']:>6} {p['worst_step_ms']:>13.0f}ms {p['long_prefill_ms']:>15.0f}ms | "
              f"{r['itl_ms']['p99']:>6.0f}ms {r['ttft_ms']['p50']:>7.0f}ms {r['ttft_ms']['p99']:>7.0f}ms "
              f"{r['req_per_s']:>6.2f}")
    print("\nB. PREFIX CACHING\n")
    base = b["off/shared"]["ttft_ms"]["p50"]
    for k, r in b.items():
        print(f"  {k:>12}: TTFT p50 {r['ttft_ms']['p50']:>6.0f} ms ({base / r['ttft_ms']['p50']:.1f}x vs off), "
              f"req/s {r['req_per_s']:.2f}, hit rate {r['hit_rate']:.0%}")


def chart(a, pa, b):
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    x = [str(r["budget"]) for r in a]
    ax[0].plot(x, [r["itl_ms"]["p99"] for r in a], "o-", color="C3", label="measured ITL p99")
    ax[0].plot(x, [r["itl_ms"]["max"] for r in a], "^--", color="C3", alpha=0.5, label="measured ITL max")
    ax[0].plot(x, [p["worst_step_ms"] for p in pa], "s:", color="C3", alpha=0.6, label="predicted worst step")
    ax[0].plot(x, [r["ttft_ms"]["p99"] for r in a], "o-", color="C0", label="measured TTFT p99 (long prompts)")
    ax[0].plot(x, [p["long_prefill_ms"] for p in pa], "s:", color="C0", alpha=0.6, label="predicted 2,048 prefill")
    ax[0].set(title="Chunked prefill: the budget trades ITL for TTFT", xlabel="max_num_batched_tokens",
              ylabel="ms", yscale="log")
    ax[0].legend(fontsize=8)
    ax[1].bar(x, [r["req_per_s"] for r in a], color="C2")
    for i, r in enumerate(a):
        ax[1].text(i, r["req_per_s"], f"SLO {r['slo_attainment']:.0%}", ha="center", va="bottom", fontsize=9)
    ax[1].set(title="Throughput by budget", xlabel="max_num_batched_tokens", ylabel="req/s")
    k = list(b)
    ax[2].bar(k, [b[i]["ttft_ms"]["p50"] for i in k], color=["C7", "C2", "C1"][:len(k)])
    for i, key in enumerate(k):
        ax[2].text(i, b[key]["ttft_ms"]["p50"], f"hit {b[key]['hit_rate']:.0%}\n{b[key]['req_per_s']:.1f} req/s",
                   ha="center", va="bottom", fontsize=9)
    ax[2].set(title=f"Prefix caching: {PREFIX} shared + {UNIQUE} unique tokens", ylabel="TTFT p50 (ms)")
    fig.suptitle("Day 11: chunked prefill and prefix caching (Qwen2.5-1.5B-Instruct, vLLM, RTX 3050)")
    fig.tight_layout()
    fig.savefig(HERE / "day11.png", dpi=120)
    print(f"\nsaved {HERE / 'day11.png'}")


def main():
    high_res_timer()
    if not (check_parse() and check_mine()):
        return
    pa = predict_a()
    a, b = part_a(), part_b()
    report(a, pa, b)
    chart(a, pa, b)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "day11.json").write_text(json.dumps({"A": a, "A_predicted": pa, "B": b}, indent=1))
    print(f"saved {RESULTS / 'day11.json'}")


if __name__ == "__main__":
    main()
