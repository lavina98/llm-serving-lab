"""Day 4: static batching - run up to B requests through the GPU together. How much does it buy, and what does it cost?

  checks  - generate_batch() gives the same tokens as serving each prompt alone; collect_batch() follows the rules
  A. In-process  - one decode step for B = 1 -> 32 sequences: does a step get slower as the batch grows?
  B. Closed loop - 1 -> 16 users, same workload as Day 3 (256 -> 64): latency and throughput vs the naive server
  C. Open loop   - Poisson arrivals at 2 -> 32 req/s (the naive server's capacity was ~2.2-2.8)
  D. Mixed sizes - 16 users, prompts 32-512 and outputs 16-256 tokens: padding, wasted slots, head-of-line blocking
  E. Window      - open loop at 6 req/s, batch window 0 -> 250 ms: bigger batches vs waiting longer
  -> day4.png, results/day4.json

SLO as before: TTFT <= 500 ms, TPOT <= 50 ms.

YOUR PART: generate_batch() and collect_batch() in static_server.py - marked TODO.

Run:  python day4.py      (~5 min; starts and stops the server itself. Plugged in, Best performance mode)
"""
import asyncio
import json
import math
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "loadgen"))
from anatomy import DEV, generate_stream, load, prompt_ids  # noqa: E402
from day3 import GpuSampler  # noqa: E402
from loadgen import HEADER, Workload, high_res_timer, row, run, run_closed, run_open  # noqa: E402
from static_server import collect_batch, generate_batch  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
RESULTS = HERE / "results"
SERVER = HERE / "static_server.py"
PORT = 8300
URL = f"http://127.0.0.1:{PORT}"
MAX_BATCH, WINDOW_MS = 16, 20

WL = Workload(prompt_len=256, max_tokens=64)
MIXED = Workload(prompt_len_mix=(32, 256, 512), max_tokens_mix=(16, 64, 256))
SLO_TTFT_MS, SLO_TPOT_MS = 500, 50
BATCHES = (1, 2, 4, 8, 16, 32)
CONCURRENCY = (1, 2, 4, 8, 16)
RATES = (2, 4, 8, 16, 24, 32)
WINDOWS_MS = (0, 25, 100, 250)
WINDOW_RATE = 6

DAY3 = RESULTS / "day3.json"


# ---------------------------------------------------------------- checks of YOUR PART

def check_generate_batch() -> bool:
    # fp32 here: in bf16, padding changes the rounding slightly and greedy picks can flip after ~10 tokens even
    # when the code is right. In fp32 a correct batch gives exactly the same tokens as serving each prompt alone.
    model, tok = load()
    model = model.float()
    prompts = [prompt_ids(tok, n)[0].tolist() for n in (20, 100, 256)]
    alone = [list(generate_stream(model, torch.tensor([p], device=DEV), 24)) for p in prompts]
    try:
        steps = list(generate_batch(model, prompts, 24, tok.eos_token_id))
    except NotImplementedError as e:
        print(f"generate_batch check:  ❌ {e}")
        return False
    del model
    torch.cuda.empty_cache()
    if len(steps) != 24 or any(not isinstance(s, list) or len(s) != 3 for s in steps):
        print(f"generate_batch check:  ❌ expected 24 steps of 3 ints each, got {len(steps)} steps, first: {steps[:1]}")
        return False
    bad = []
    for i, (p, a) in enumerate(zip(prompts, alone)):
        got = [s[i] for s in steps]
        if got != a:
            k = next(j for j in range(24) if got[j] != a[j])
            bad.append(f"the {len(p)}-token prompt differs from token {k}")
    if bad:
        hint = ("padding on the right, or the wrong position_ids?" if len(bad) < 3 else
                "is the mask/cache updated each step?")
        print(f"generate_batch check:  ❌ {'; '.join(bad)} ({hint})")
        return False
    print("generate_batch check:  ✅ prompts of 20, 100 and 256 tokens in one batch = the same 24 tokens as alone")
    return True


async def _collect(waiting: int, arrivals_ms: list[float], max_batch: int, window_ms: float):
    q = asyncio.Queue()
    for i in range(waiting):
        q.put_nowait(f"w{i}")
    t0 = time.perf_counter()

    async def arrive():
        for i, a in enumerate(arrivals_ms):
            await asyncio.sleep(max(0.0, t0 + a / 1000 - time.perf_counter()))
            q.put_nowait(f"a{i}")
    feeder = asyncio.create_task(arrive())
    batch = await collect_batch(q, max_batch, window_ms / 1000)
    ms = (time.perf_counter() - t0) * 1000
    feeder.cancel()
    return batch, ms


def check_collect_batch() -> bool:
    cases = [  # (description, waiting, arrivals ms, max_batch, window ms, expected batch, expected return ms)
        ("6 waiting, max_batch 4", 6, [], 4, 100, ["w0", "w1", "w2", "w3"], 0),
        ("one arrival at 0 ms, window 100", 0, [0], 4, 100, ["a0"], 100),
        ("arrivals at 50, 80, 120, 300 ms, window 100", 0, [50, 80, 120, 300], 4, 100, ["a0", "a1", "a2"], 150),
        ("window 0, 2 waiting", 2, [], 4, 0, ["w0", "w1"], 0),
    ]
    ok = True
    for desc, waiting, arr, mb, win, want, want_ms in cases:
        try:
            got, ms = asyncio.run(_collect(waiting, arr, mb, win))
        except NotImplementedError as e:
            print(f"collect_batch check:   ❌ {e}")
            return False
        good = got == want and abs(ms - want_ms) < 30
        ok &= good
        if not good:
            print(f"collect_batch check:   ❌ {desc}: got {got} at {ms:.0f} ms, expected {want} at ~{want_ms} ms")
    if ok:
        print("collect_batch check:   ✅ all 4 examples from the docstring: right requests, right time")
    return ok


# ---------------------------------------------------------------- A. in-process batch sweep

def part_a():
    print("=" * 110, "\nA. IN-PROCESS: B copies of a 256-token prompt -> 64 tokens, one generate_batch() (no server)\n")
    model, tok = load()
    p = prompt_ids(tok, 256)[0].tolist()
    list(generate_batch(model, [p] * 4, 4, tok.eos_token_id))        # warm-up
    print(f"{'B':>3} | {'prefill ms':>10} | {'decode step ms':>14} | {'step vs B=1':>11} | {'tokens/s (all B)':>16} | {'GPU mem MiB':>11}")
    rows = []
    for b in BATCHES:
        torch.cuda.reset_peak_memory_stats()
        g = generate_batch(model, [p] * b, 65, tok.eos_token_id)
        t0 = time.perf_counter()
        next(g)
        t1 = time.perf_counter()
        for _ in g:
            pass
        t2 = time.perf_counter()
        step = (t2 - t1) * 1000 / 64
        rows.append({"batch": b, "prefill_ms": (t1 - t0) * 1000, "step_ms": step, "tok_per_s": b * 64 / (t2 - t1),
                     "mem_mib": torch.cuda.max_memory_allocated() / 2**20})
        r = rows[-1]
        print(f"{b:>3} | {r['prefill_ms']:>10.1f} | {step:>14.2f} | {step / rows[0]['step_ms']:>10.2f}x | "
              f"{r['tok_per_s']:>16,.0f} | {r['mem_mib']:>11,.0f}")
    del model
    torch.cuda.empty_cache()
    return rows


# ---------------------------------------------------------------- the server

def start_server() -> subprocess.Popen:
    p = subprocess.Popen([sys.executable, str(SERVER), "--port", str(PORT),
                          "--max-batch", str(MAX_BATCH), "--window-ms", str(WINDOW_MS)])
    for _ in range(600):
        if p.poll() is not None:
            raise RuntimeError("the server exited during startup: see its error above")
        try:
            if httpx.get(f"{URL}/health", timeout=1).status_code == 200:
                return p
        except httpx.HTTPError:
            time.sleep(0.1)
    p.kill()
    raise RuntimeError("the server did not start within 60 s")


def config(**kw):
    httpx.post(f"{URL}/config", json=kw)


def bench(coro) -> tuple[dict, dict, list]:
    """Run one load level; return (latency summary, server batch stats, raw records)."""
    httpx.post(f"{URL}/stats/reset")
    recs = asyncio.run(coro)
    return run(recs, SLO_TTFT_MS, SLO_TPOT_MS), httpx.get(f"{URL}/stats").json(), recs


# ---------------------------------------------------------------- B. closed loop

def part_b(day3):
    print("\n" + "=" * 110, f"\nB. CLOSED LOOP: C users, 256 -> 64 tokens, max_batch {MAX_BATCH}, window {WINDOW_MS} ms\n")
    print(HEADER + " | batch | GPU util | naive: TTFT p50  tok/s")
    rows = []
    for i, c in enumerate(CONCURRENCY):
        with GpuSampler() as gpu:
            s, st, _ = bench(run_closed(URL, WL, c, max(32, 4 * c)))
        n = day3["B"][i] if day3 else None
        naive = f"{n['ttft_ms']['p50']:>10,.0f} ms {n['output_tok_per_s']:>6.0f}" if n else ""
        print(row(f"C={c}", s) + f" | {st['mean_batch']:>5.1f} | {gpu.util:>7.0f}% | {naive}")
        rows.append({"concurrency": c, "gpu_util_pct": gpu.util, "server": st, **s})
    return rows


# ---------------------------------------------------------------- C. open loop

def part_c():
    print("\n" + "=" * 110, "\nC. OPEN LOOP: Poisson arrivals, 80 requests per rate. Naive server capacity: ~2.2-2.8 req/s\n")
    print(HEADER + " | batch | GPU busy")
    rows = []
    for r in RATES:
        s, st, _ = bench(run_open(URL, WL, r, 80, seed=0))
        print(row(f"R={r:g}", s) + f" | {st['mean_batch']:>5.1f} | {st['busy']:>7.0%}")
        rows.append({"rate": r, "server": st, **s})
    return rows


# ---------------------------------------------------------------- D. mixed sizes

def by_length(recs: list[dict]) -> dict:
    out = {}
    for n in sorted({r["n_tokens"] for r in recs if r["ok"]}):
        g = [r for r in recs if r["ok"] and r["n_tokens"] == n]
        out[n] = {"count": len(g), "ttft_p50": statistics.median(r["ttft_ms"] for r in g),
                  "e2e_p50": statistics.median(r["e2e_ms"] for r in g)}
    return out


def part_d():
    print("\n" + "=" * 110, "\nD. MIXED SIZES: 16 users, 96 requests. Fixed 256 -> 64 vs prompts {32, 256, 512} "
          "x outputs {16, 64, 256}\n")
    print(HEADER + " | batch | slots used | prompt padding")
    rows = {}
    for name, wl in (("fixed", WL), ("mixed", MIXED)):
        random.seed(0)
        s, st, recs = bench(run_closed(URL, wl, 16, 96))
        print(row(name, s) + f" | {st['mean_batch']:>5.1f} | {st['slot_use']:>10.0%} | {st['prompt_pad_waste']:>14.0%}")
        rows[name] = {"server": st, "by_length": by_length(recs), **s}
    print("\n  mixed, by output length (prompt lengths averaged):")
    print(f"  {'output tokens':>13} | {'requests':>8} | {'TTFT p50 ms':>11} | {'E2E p50 ms':>10}")
    for n, g in rows["mixed"]["by_length"].items():
        print(f"  {n:>13} | {g['count']:>8} | {g['ttft_p50']:>11,.0f} | {g['e2e_p50']:>10,.0f}")
    print("\n  slots used = token-steps that produced a token someone wanted / all token-steps the GPU ran")
    return rows


# ---------------------------------------------------------------- E. window sweep

def part_e():
    print("\n" + "=" * 110, f"\nE. BATCH WINDOW: open loop at {WINDOW_RATE} req/s, 60 requests, max_batch {MAX_BATCH}\n")
    print(HEADER + " | batch | window")
    rows = []
    for w in WINDOWS_MS:
        config(window_ms=w)
        s, st, _ = bench(run_open(URL, WL, WINDOW_RATE, 60, seed=1))
        print(row(f"W={w}ms", s) + f" | {st['mean_batch']:>5.1f} | {w:>4} ms")
        rows.append({"window_ms": w, "server": st, **s})
    config(window_ms=WINDOW_MS)
    return rows


# ---------------------------------------------------------------- chart

def chart(a, b, c, e, day3):
    fig, ax = plt.subplots(1, 4, figsize=(21, 4.8))

    x = [str(r["batch"]) for r in a]
    ax[0].bar(x, [r["step_ms"] for r in a], color="C0", label="decode step (ms)")
    ax[0].set(title="A. One decode step vs batch size", xlabel="batch size B", ylabel="ms per step")
    t = ax[0].twinx()
    t.plot(x, [r["tok_per_s"] for r in a], "o-", color="C3", label="tokens/s (all B)")
    t.set_ylabel("tokens/s", color="C3")
    ax[0].legend(loc="upper left")

    x = [r["concurrency"] for r in b]
    ax[1].plot(x, [r["ttft_ms"]["p50"] for r in b], "o-", label="static: TTFT p50")
    ax[1].plot(x, [r["tpot_ms"]["p50"] for r in b], "s-", label="static: TPOT p50")
    if day3:
        ax[1].plot(x, [r["ttft_ms"]["p50"] for r in day3["B"]], "o:", color="gray", label="naive (Day 3): TTFT p50")
        ax[1].plot(x, [r["tpot_ms"]["p50"] for r in day3["B"]], "s:", color="silver", label="naive: TPOT p50")
    ax[1].set(title="B. Closed loop: latency vs users", xlabel="concurrent users (C)", ylabel="ms",
              xscale="log", yscale="log", xticks=x)
    ax[1].set_xticklabels([str(v) for v in x])
    ax[1].legend(fontsize=8)

    x = [r["rate"] for r in c]
    ax[2].plot(x, [r["req_per_s"] for r in c], "o-", label="static: throughput")
    ax[2].plot(x, [r["goodput_req_per_s"] for r in c], "s-", label="static: goodput")
    ax[2].plot(x, x, ":", color="lightgray", label="arrival rate")
    ax[2].axhline(2.8, ls="--", color="gray", label="naive capacity (~2.8)")
    ax[2].set(title="C. Open loop: throughput vs goodput", xlabel="arrival rate (req/s)", ylabel="req/s", ylim=(0, None))
    ax[2].legend(fontsize=8)

    x = [str(r["window_ms"]) for r in e]
    ax[3].plot(x, [r["ttft_ms"]["p50"] for r in e], "o-", label="TTFT p50")
    ax[3].plot(x, [r["ttft_ms"]["p99"] for r in e], "s--", label="TTFT p99")
    ax[3].set(title=f"E. Batch window at {WINDOW_RATE} req/s (label: mean batch)", xlabel="window (ms)", ylabel="ms")
    for i, r in enumerate(e):
        ax[3].annotate(f"{r['server']['mean_batch']:.1f}", (i, r["ttft_ms"]["p50"]), textcoords="offset points",
                       xytext=(0, 8), ha="center", fontsize=9)
    ax[3].legend()

    fig.suptitle(f"Day 4: static batching (GPT-2 on the RTX 3050; max_batch {MAX_BATCH}; 256 → 64 tokens unless noted)")
    fig.tight_layout()
    fig.savefig(HERE / "day4.png", dpi=120)
    print(f"\nsaved {HERE / 'day4.png'}")


def main():
    high_res_timer()
    ok = check_generate_batch()
    ok = check_collect_batch() and ok
    if not ok:
        return
    day3 = json.loads(DAY3.read_text()) if DAY3.exists() else None
    a = part_a()
    server = start_server()
    try:
        b, c, d, e = part_b(day3), part_c(), part_d(), part_e()
    finally:
        server.terminate()
    chart(a, b, c, e, day3)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "day4.json").write_text(json.dumps(
        {"workload": WL.__dict__, "mixed": MIXED.__dict__, "max_batch": MAX_BATCH, "window_ms": WINDOW_MS,
         "slo": {"ttft_ms": SLO_TTFT_MS, "tpot_ms": SLO_TPOT_MS}, "A": a, "B": b, "C": c, "D": d, "E": e},
        indent=1, default=str))
    print(f"saved {RESULTS / 'day4.json'}")


if __name__ == "__main__":
    main()
