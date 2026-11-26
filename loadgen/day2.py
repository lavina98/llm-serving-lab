"""Day 2: build and validate the load generator on a fake server whose timings we know.

  A. Validate     - 1 user at a time: does the load generator measure what the mock was configured to do?
  B. Closed loop  - 1 -> 16 concurrent users: latency per user, throughput, and Little's law
  C. Open loop    - Poisson arrivals at 1 -> 3.3 req/s: what happens as the arrival rate nears capacity?
  D. Chart        -> day2.png, results/day2.json

The mock copies Day 1's GPT-2 server: one request at a time, prefill 5 ms + 0.025 ms/token, decode 5 ms/token.
Every request: 256-token prompt -> 64 output tokens.

YOUR PART: summarize() in metrics.py and poisson_gaps() in loadgen.py - marked TODO.

Run:  python day2.py      (~4 min; starts and stops the mock server itself)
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

from loadgen import Workload, high_res_timer, row, HEADER, run, run_closed, run_open, poisson_gaps
from metrics import summarize

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).parent
OUT = HERE                      # where the chart goes
RESULTS = HERE / "results"
PORT = 8100
URL = f"http://127.0.0.1:{PORT}"

# the mock's settings (mock_server.py defaults) and the workload
PREFILL_BASE_MS, PREFILL_PER_TOKEN_MS, DECODE_MS = 5.0, 0.025, 5.0
WL = Workload(prompt_len=256, max_tokens=64)
SLO_TTFT_MS, SLO_TPOT_MS = 500, 50

EXPECTED_TTFT = PREFILL_BASE_MS + PREFILL_PER_TOKEN_MS * WL.prompt_len      # 11.4 ms
EXPECTED_E2E = EXPECTED_TTFT + DECODE_MS * (WL.max_tokens - 1)              # 326.4 ms
CAPACITY = 1000 / EXPECTED_E2E                                              # ~3.06 req/s, one at a time

CONCURRENCY = (1, 2, 4, 8, 16)
RATES = (1.0, 2.0, 2.5, 2.8, 3.0, 3.3)


# ---------------------------------------------------------------- checks of YOUR PART

def check_summarize() -> bool:
    recs = [{"ok": True, "ttft_ms": 50, "tpot_ms": 8, "itl_ms": [8, 8], "e2e_ms": 66, "n_tokens": 3},
            {"ok": True, "ttft_ms": 150, "tpot_ms": 9, "itl_ms": [9, 9, 9], "e2e_ms": 177, "n_tokens": 4}]
    s = summarize(recs, 2.0, 100, 10)
    ok = (s["n_requests"] == 2 and s["n_ok"] == 2 and abs(s["req_per_s"] - 1.0) < 1e-9
          and abs(s["output_tok_per_s"] - 3.5) < 1e-9 and abs(s["itl_ms"]["mean"] - 8.6) < 1e-9
          and abs(s["slo_attainment"] - 0.5) < 1e-9 and abs(s["goodput_req_per_s"] - 0.5) < 1e-9
          and abs(s["ttft_ms"]["p50"] - 100) < 1e-9)
    failed = summarize(recs + [{"ok": False, "error": "boom"}], 2.0, 100, 10)
    ok = ok and failed["n_requests"] == 3 and failed["n_ok"] == 2 and abs(failed["slo_attainment"] - 1 / 3) < 1e-9
    print("summarize check:   ", "✅ matches the docstring example" if ok else f"❌ got {s}")
    return ok


def check_gaps() -> bool:
    gaps = poisson_gaps(2.0, 20_000, random.Random(0))
    mean = sum(gaps) / len(gaps)
    under_half_mean = sum(g < 0.5 * mean for g in gaps) / len(gaps)   # exponential: 1 - e^-0.5 = 39%
    ok = len(gaps) == 20_000 and abs(mean - 0.5) < 0.02 and 0.36 < under_half_mean < 0.42
    print("poisson_gaps check:", f"✅ mean gap {mean:.3f} s at 2 req/s, {under_half_mean:.0%} of gaps < half the mean"
          if ok else f"❌ len {len(gaps)}, mean {mean:.3f} (want 0.5), {under_half_mean:.0%} < half the mean (want ~39%)")
    return ok


# ---------------------------------------------------------------- the mock server

def start_mock() -> subprocess.Popen:
    p = subprocess.Popen([sys.executable, str(HERE / "mock_server.py"), "--port", str(PORT),
                          "--prefill-base-ms", str(PREFILL_BASE_MS), "--prefill-per-token-ms", str(PREFILL_PER_TOKEN_MS),
                          "--decode-ms", str(DECODE_MS), "--max-concurrent", "1"])
    for _ in range(100):
        try:
            if httpx.get(f"{URL}/health", timeout=1).status_code == 200:
                return p
        except httpx.HTTPError:
            time.sleep(0.1)
    p.kill()
    raise RuntimeError("mock server did not start")


# ---------------------------------------------------------------- A. validate

def part_a():
    print("=" * 110, f"\nA. VALIDATE: 1 user, 10 requests. Does the load generator measure what the mock was told to do?\n")
    recs = asyncio.run(run_closed(URL, WL, 1, 10))
    s = run(recs, SLO_TTFT_MS, SLO_TPOT_MS)
    for name, got, want in (("TTFT", s["ttft_ms"]["p50"], EXPECTED_TTFT), ("TPOT", s["tpot_ms"]["p50"], DECODE_MS),
                            ("E2E", s["e2e_ms"]["p50"], EXPECTED_E2E)):
        print(f"  {name:>4} p50: measured {got:7.2f} ms | configured {want:7.2f} ms | off by {got - want:+.2f} ms")
    print(f"  the difference = HTTP + JSON + event-loop overhead per request: the load generator's own error")
    return s


# ---------------------------------------------------------------- B. closed loop

def part_b():
    print("\n" + "=" * 110, f"\nB. CLOSED LOOP: C users, each sends its next request when the last finishes (32 requests per level)\n")
    print(HEADER + " | Little: λ x W")
    rows = []
    for c in CONCURRENCY:
        s = run(asyncio.run(run_closed(URL, WL, c, 32)), SLO_TTFT_MS, SLO_TPOT_MS)
        little = s["req_per_s"] * s["e2e_ms"]["mean"] / 1000      # avg requests in the system
        print(row(f"C={c}", s) + f" | {little:>13.2f}")
        rows.append({"concurrency": c, "little_L": little, **s})
    print(f"\nLittle's law: requests in the system (L) = throughput (λ) x time each one spends there (W).")
    print(f"In a closed loop L is exactly C, so the last column should be ~C. If it is, the timings are consistent.")
    return rows


# ---------------------------------------------------------------- C. open loop

def part_c():
    print("\n" + "=" * 110, f"\nC. OPEN LOOP: Poisson arrivals, 40 requests per rate. Capacity = 1 / {EXPECTED_E2E:.0f} ms "
          f"= {CAPACITY:.2f} req/s\n")
    print(HEADER + " | load")
    rows = []
    for r in RATES:
        s = run(asyncio.run(run_open(URL, WL, r, 40, seed=0)), SLO_TTFT_MS, SLO_TPOT_MS)
        print(row(f"R={r:g}", s) + f" | {r / CAPACITY:>4.0%}")
        rows.append({"rate": r, "utilization": r / CAPACITY, **s})
    return rows


# ---------------------------------------------------------------- D. chart

def chart(b, c):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))

    x = [r["concurrency"] for r in b]
    ax[0].plot(x, [r["ttft_ms"]["p50"] for r in b], "o-", label="TTFT p50")
    ax[0].plot(x, [r["ttft_ms"]["p99"] for r in b], "o--", label="TTFT p99")
    ax[0].plot(x, [r["tpot_ms"]["p50"] for r in b], "s-", label="TPOT p50")
    ax[0].set(title="B. Closed loop: latency vs concurrent users", xlabel="concurrent users (C)", ylabel="ms", xscale="log", xticks=x)
    ax[0].set_xticklabels([str(v) for v in x])
    t = ax[0].twinx()
    t.plot(x, [r["req_per_s"] for r in b], "k^:", label="throughput")
    t.set(ylabel="req/s", ylim=(0, CAPACITY * 1.3))
    ax[0].legend(loc="upper left"); t.legend(loc="center left")

    x = [r["rate"] for r in c]
    ax[1].plot(x, [r["ttft_ms"]["p50"] for r in c], "o-", label="TTFT p50")
    ax[1].plot(x, [r["ttft_ms"]["p99"] for r in c], "o--", label="TTFT p99")
    ax[1].axvline(CAPACITY, color="C3", ls=":", label=f"capacity {CAPACITY:.2f} req/s")
    ax[1].axhline(SLO_TTFT_MS, color="gray", ls=":", label=f"SLO {SLO_TTFT_MS} ms")
    ax[1].set(title="C. Open loop: TTFT vs arrival rate", xlabel="arrival rate (req/s)", ylabel="ms", yscale="log")
    ax[1].legend()

    ax[2].plot(x, x, color="gray", ls=":", label="offered load")
    ax[2].plot(x, [r["req_per_s"] for r in c], "o-", label="throughput")
    ax[2].plot(x, [r["goodput_req_per_s"] for r in c], "s-", label=f"goodput (TTFT ≤ {SLO_TTFT_MS}, TPOT ≤ {SLO_TPOT_MS} ms)")
    ax[2].axvline(CAPACITY, color="C3", ls=":")
    ax[2].set(title="C. Throughput vs goodput", xlabel="arrival rate (req/s)", ylabel="req/s", ylim=(0, None))
    ax[2].legend()

    fig.suptitle("Day 2: load generator on a mock of Day 1's server (one request at a time; 256 → 64 tokens)")
    fig.tight_layout()
    fig.savefig(OUT / "day2.png", dpi=120)
    print(f"\nsaved {OUT / 'day2.png'}")


def main():
    high_res_timer()
    try:
        if not (check_summarize() & check_gaps()):
            return
    except NotImplementedError as e:
        print(f"{e}() is still a TODO")
        return
    mock = start_mock()
    try:
        a, b, c = part_a(), part_b(), part_c()
    finally:
        mock.terminate()
    chart(b, c)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "day2.json").write_text(json.dumps(
        {"mock": {"prefill_base_ms": PREFILL_BASE_MS, "prefill_per_token_ms": PREFILL_PER_TOKEN_MS, "decode_ms": DECODE_MS,
                  "max_concurrent": 1, "capacity_req_s": CAPACITY},
         "workload": WL.__dict__, "slo": {"ttft_ms": SLO_TTFT_MS, "tpot_ms": SLO_TPOT_MS},
         "A": a, "B": b, "C": c}, indent=1))
    print(f"saved {RESULTS / 'day2.json'}")


if __name__ == "__main__":
    main()
