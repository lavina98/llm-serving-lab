"""Day 23: the final benchmark - the headline numbers of the whole stack, measured end to end.

The Day 21 stack (gateway with 'little' admission control + vLLM + Prometheus + Grafana, Docker Compose) on the
RTX 3050, Qwen2.5-1.5B-Instruct bf16, 64-token prompt -> 256 tokens, SLO TTFT <= 2 s and TPOT <= 50 ms:

  1. STEADY    open loop (Poisson) at 0.6 C for 60 s, through the gateway: what a normal day looks like
  2. CAPACITY  64 users, closed loop, through the gateway: C, the most it serves
  3. SPIKE     Day 20's spike (0.6 C -> 1.6 C for 40 s -> 0.6 C), straight to vLLM (no admission control)
  4. SPIKE     the same arrivals through the gateway
  -> day23.png, results/day23.json

Run (Windows, from final/):  python day23.py     (~10 min, plugged in, Docker Desktop running)
                             python day23.py --warm   (reuse an already running stack)
"""
import asyncio
import json
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "loadgen"))
sys.path.insert(0, str(ROOT / "gateway"))
sys.path.insert(0, str(ROOT / "stack"))
from loadgen import HEADER, Workload, row, run, run_closed  # noqa: E402
from day20 import good, run_spike  # noqa: E402
import day21  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
RESULTS = HERE / "results"
VLLM_URL, GW_URL = day21.VLLM_URL, day21.GW_URL
WL = dict(prompt_len=64, max_tokens=256)
SLO_TTFT_MS, SLO_TPOT_MS = 2000, 50
SPIKE = ((0.6, 20), (1.6, 40), (0.6, 40))


def summary(recs, seconds) -> dict:
    ok = [r for r in recs if r["ok"]]
    rej = sum((not r["ok"]) and r.get("error", "").startswith("HTTP 429") for r in recs)
    ttft = np.array([r["ttft_ms"] for r in ok]) if ok else np.array([np.nan])
    tpot = np.array([r["tpot_ms"] for r in ok]) if ok else np.array([np.nan])
    g = sum(good(r) for r in recs)
    return {"sent": len(recs), "ok": len(ok), "rejected": rej, "failed": len(recs) - len(ok) - rej,
            "good": g, "goodput": g / seconds, "slo_met_of_sent": g / max(1, len(recs)),
            "ttft_p50": float(np.percentile(ttft, 50)), "ttft_p99": float(np.percentile(ttft, 99)),
            "ttft_max": float(np.max(ttft)), "tpot_p50": float(np.percentile(tpot, 50)),
            "tpot_p99": float(np.percentile(tpot, 99)),
            "points": [(round(r["offset_s"], 2), round(r["ttft_ms"]) if r["ok"] else None,
                        "ok" if r["ok"] else ("429" if r.get("error", "").startswith("HTTP 429") else "fail"))
                       for r in recs]}


def line(name, s):
    print(f"  {name:<26} sent {s['sent']:>5}  rejected {s['rejected']:>4} ({s['rejected'] / s['sent']:>3.0%})  "
          f"good {s['good']:>5} ({s['slo_met_of_sent']:>4.0%})  goodput {s['goodput']:>5.2f} req/s  "
          f"TTFT p50 {s['ttft_p50']:>7.0f} p99 {s['ttft_p99']:>7.0f} max {s['ttft_max']:>7.0f} ms  "
          f"TPOT p50 {s['tpot_p50']:>5.1f} ms", flush=True)


def main():
    if "--warm" in sys.argv:                   # reuse a running stack (e.g. after a killed run)
        day21.compose("up -d", 600)
        a = {"ready_s": None}
        for _ in range(60):
            try:
                if __import__("httpx").get(GW_URL + "/health", timeout=3).status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(5)
    else:
        a = day21.part_a()                     # docker compose up from nothing (vLLM + gateway 'little' + monitoring)
    day21.wait_prometheus()
    wl = Workload(model="qwen", **WL)
    asyncio.run(run_closed(GW_URL, wl, 4, 8))  # warm-up

    print("\nCAPACITY: 64 users, closed loop, through the gateway\n")
    print(HEADER)
    cap = run(asyncio.run(run_closed(GW_URL, wl, 64, 192)), SLO_TTFT_MS, SLO_TPOT_MS)
    print(row("C=64", cap), flush=True)
    C = cap["req_per_s"]

    print(f"\nSTEADY: open loop at 0.6 C = {0.6 * C:.1f} req/s for 60 s, through the gateway\n")
    steady = summary(asyncio.run(run_spike(GW_URL, wl, ((round(0.6 * C, 2), 60),), seed=23)), 60)
    line("steady 0.6 C", steady)

    phases = tuple((round(x * C, 2), s) for x, s in SPIKE)
    total = sum(s for _, s in SPIKE)
    print(f"\nSPIKE: {' -> '.join(f'{r:.1f} req/s for {s} s' for r, s in phases)}, same arrivals twice\n")
    time.sleep(10)
    direct = summary(asyncio.run(run_spike(VLLM_URL, wl, phases, seed=20)), total)
    line("spike, straight to vLLM", direct)
    time.sleep(45)                             # let vLLM drain the direct run's backlog
    via = summary(asyncio.run(run_spike(GW_URL, wl, phases, seed=20)), total)
    line("spike, through the gateway", via)

    res = {"cold_start": {"ready_s": a["ready_s"]}, "capacity": cap, "C": C, "steady": steady,
           "spike_direct": direct, "spike_gateway": via}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "day23.json").write_text(json.dumps(res, indent=1, default=str))
    print(f"\nsaved {RESULTS / 'day23.json'}")
    chart(res)
    print(day21.compose("down", 300, check=False).stdout or "stack down")


def chart(r):
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.5))
    x = ax[0]
    labels = ["steady 0.6 C\n(gateway)", f"capacity\n64 users", "spike 1.6 C\nstraight to vLLM", "spike 1.6 C\nthrough gateway"]
    gp = [r["steady"]["goodput"], r["capacity"]["goodput_req_per_s"], r["spike_direct"]["goodput"], r["spike_gateway"]["goodput"]]
    cols = ["tab:gray", "tab:gray", "tab:red", "tab:blue"]
    x.bar(range(4), gp, color=cols)
    for i, v in enumerate(gp):
        x.text(i, v, f"{v:.2f}", ha="center", va="bottom")
    x.set_xticks(range(4), labels)
    x.set_ylabel("goodput (req/s within the SLO)")
    x.set_title(f"goodput (capacity C = {r['C']:.2f} req/s)")
    x.grid(alpha=.3, axis="y")
    for k, (key, title, col) in enumerate((("spike_direct", "spike, straight to vLLM", "tab:red"),
                                            ("spike_gateway", "spike, through the gateway", "tab:blue"))):
        x = ax[k + 1]
        pts = r[key]["points"]
        okp = [(t, ms / 1000) for t, ms, s in pts if s == "ok"]
        if okp:
            x.scatter(*zip(*okp), s=5, color=col, label="TTFT of served requests")
        rj = [t for t, _, s in pts if s == "429"]
        if rj:
            x.scatter(rj, [0.05] * len(rj), s=8, marker="|", color="tab:orange", label=f"429 ({len(rj)})")
        x.axhline(2, color="k", ls="--", lw=1)
        x.axvspan(SPIKE[0][1], SPIKE[0][1] + SPIKE[1][1], color="0.92", zorder=0)
        x.set_yscale("log")
        x.set_ylim(0.03, 40)
        s = r[key]
        x.set_title(f"{title}: goodput {s['goodput']:.2f}, TTFT p50 {s['ttft_p50'] / 1000:.2f} s, "
                    f"{s['rejected'] / s['sent']:.0%} rejected", fontsize=10)
        x.set_xlabel("seconds (shaded: 1.6 C); dashed: 2 s SLO")
        x.set_ylabel("TTFT, s (log)")
        x.legend(loc="upper left", fontsize=8)
        x.grid(alpha=.3)
    fig.suptitle("Day 23: the final stack (gateway + vLLM in Docker Compose), Qwen2.5-1.5B on an RTX 3050 laptop GPU")
    fig.tight_layout()
    fig.savefig(HERE / "day23.png", dpi=110)
    print(f"saved {HERE / 'day23.png'}")


if __name__ == "__main__":
    if "--chart" in sys.argv:                  # redraw from results/day23.json
        chart(json.loads((RESULTS / "day23.json").read_text()))
    else:
        main()
