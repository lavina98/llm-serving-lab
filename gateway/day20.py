"""Day 20: admission control - a gateway in front of vLLM that says "no" early instead of "yes" too late.

  check - your three functions in gateway.py, against hand-worked cases
  A. Cost of the gateway (1 user: direct vs through it) and CAPACITY C (64 users, closed loop, through it)
  B. A traffic SPIKE, open loop (Poisson): 0.6 C for 20 s -> 1.6 C for 40 s -> 0.6 C for 40 s.
     Same arrivals (same seed) against three gateway policies:
       none    queue everything (= vLLM alone)
       fixed   reject when 64 are waiting
       little  reject when queue / finish rate > 1.5 s
     For each: how many rejected, how many of ALL requests met the SLO (goodput), TTFT of the admitted ones,
     the queue over time, how long it took to recover after the spike.
  -> day20.png, results/day20.json, logs/day20_*

Model: Qwen2.5-1.5B-Instruct bf16 on vLLM (Day 14 settings, 64 slots). Requests: 64-token prompt -> 256 tokens.
SLO: TTFT <= 2 s, TPOT <= 50 ms.

YOUR PART: finish_rate(), estimate_wait(), should_admit() in gateway.py.

Run (Windows, from gateway/):  python day20.py     (~12 min, plugged in)
"""
import asyncio
import json
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "loadgen"))
from loadgen import (HEADER, Workload, high_res_timer, new_client, poisson_gaps, row, run,  # noqa: E402
                     run_closed, send_request)
import gateway as gw  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
RESULTS, LOGS = HERE / "results", HERE / "logs"
VLLM_URL, GW_PORT = "http://127.0.0.1:8000", 9000
GW_URL = f"http://127.0.0.1:{GW_PORT}"
NAME = "qwen"
VLLM_CMD = ("source ~/vllm-env/bin/activate && HF_HUB_OFFLINE=1 exec vllm serve ~/models/Qwen2.5-1.5B-Instruct "
            f"--port 8000 --served-model-name {NAME} --gpu-memory-utilization 0.85 --max-model-len 4096 "
            "--max-num-seqs 64 --disable-prefix-caching")
WL = dict(prompt_len=64, max_tokens=256)
SLO_TTFT_MS, SLO_TPOT_MS = 2000, 50
SLOTS = 64                                   # vLLM --max-num-seqs = gateway --max-inflight
MAX_QUEUE, WAIT_BUDGET_S, WINDOW_S = 64, 1.5, 5.0
PHASES = ((0.6, 20), (1.6, 40), (0.6, 40))   # (x capacity, seconds)
POLICIES = ("none", "fixed", "little")


# ---------------------------------------------------------------- checks

def check_mine() -> bool:
    try:
        r = (gw.finish_rate([1, 2, 8, 9, 9.5], 10, 2), gw.finish_rate([], 10, 2))
        w = (gw.estimate_wait(30, 10.0), gw.estimate_wait(0, 10.0), gw.estimate_wait(0, 0.0), gw.estimate_wait(5, 0.0))
        a = (gw.should_admit("none", 999, 1.0, 10, 1.5), gw.should_admit("fixed", 9, 1.0, 10, 1.5),
             gw.should_admit("fixed", 10, 1.0, 10, 1.5), gw.should_admit("little", 15, 10.0, 10, 1.5),
             gw.should_admit("little", 16, 10.0, 10, 1.5), gw.should_admit("little", 50, 0.0, 10, 1.5))
    except NotImplementedError as e:
        print(f"check:  ❌ TODO not done yet: {e}()")
        return False
    except Exception as e:
        print(f"check:  ❌ crashed: {e!r}")
        return False
    ok_r = all(abs(x - y) < 1e-9 for x, y in zip(r, (1.0, 0.0)))
    ok_w = w[:3] == (3.0, 0.0, 0.0) and w[3] == float("inf")
    ok_a = a == (True, True, False, True, False, True)
    print("finish_rate:  ", "✅ 1.0, 0.0" if ok_r else f"❌ got {r}; want (1.0, 0.0)")
    print("estimate_wait:", "✅ 3.0, 0.0, 0.0, inf" if ok_w else f"❌ got {w}; want (3.0, 0.0, 0.0, inf)")
    print("should_admit: ", "✅ T T F T F T" if ok_a else f"❌ got {a}; want (True, True, False, True, False, True)")
    return ok_r and ok_w and ok_a


# ---------------------------------------------------------------- servers

def wait_health(url, p, name, timeout_s=600):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if p.poll() is not None:
            raise RuntimeError(f"{name} exited during startup")
        try:
            if httpx.get(f"{url}/health", timeout=3).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"{name} did not start within {timeout_s} s")


def start_vllm():
    LOGS.mkdir(exist_ok=True)
    log = open(LOGS / "day20_vllm.log", "w", encoding="utf-8")
    p = subprocess.Popen(["wsl", "-e", "bash", "-lc", VLLM_CMD], stdout=log, stderr=subprocess.STDOUT)
    print("starting vLLM (Qwen2.5-1.5B, 64 slots) ...", flush=True)
    t0 = time.time()
    wait_health(VLLM_URL, p, "vLLM (see logs/day20_vllm.log)")
    print(f"  up in {time.time() - t0:.0f} s", flush=True)
    return p


def stop_vllm(p=None):
    subprocess.run(["wsl", "-e", "bash", "-lc", "pkill -INT -f '[v]llm.entrypoints' ; sleep 4 ; "
                    "pkill -9 -f '[v]llm.entrypoints' ; pkill -9 -f 'VLLM::' ; true"], capture_output=True)
    if p:
        p.terminate()
    time.sleep(3)


def start_gateway(policy):
    log = open(LOGS / f"day20_gateway_{policy}.log", "w", encoding="utf-8")
    p = subprocess.Popen([sys.executable, str(HERE / "gateway.py"), "--upstream", VLLM_URL, "--port", str(GW_PORT),
                          "--policy", policy, "--max-inflight", str(SLOTS), "--max-queue", str(MAX_QUEUE),
                          "--wait-budget", str(WAIT_BUDGET_S), "--window", str(WINDOW_S)],
                         stdout=log, stderr=subprocess.STDOUT)
    wait_health(GW_URL, p, f"gateway {policy} (see logs/day20_gateway_{policy}.log)", 60)
    return p


def stop_gateway(p):
    p.terminate()
    p.wait(10)


class GatewaySampler:
    """Polls the gateway's /stats every 200 ms: (seconds since start, waiting, inflight, finish rate, est. wait)."""
    def __init__(self):
        self.samples, self._stop = [], threading.Event()

    def __enter__(self):
        self.t0 = time.perf_counter()

        def loop():
            with httpx.Client() as c:
                while not self._stop.is_set():
                    try:
                        s = c.get(f"{GW_URL}/stats", timeout=2).json()
                        self.samples.append((time.perf_counter() - self.t0, s["waiting"], s["inflight"],
                                             s["finish_rate"], s["estimated_wait_s"]))
                    except httpx.HTTPError:
                        pass
                    self._stop.wait(0.2)
        self.th = threading.Thread(target=loop, daemon=True)
        self.th.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self.th.join()


# ---------------------------------------------------------------- A. gateway cost + capacity

def part_a() -> dict:
    print("\nA. COST OF THE GATEWAY (1 user, 10 requests) AND CAPACITY (64 users, closed loop, through the gateway)\n")
    print(HEADER)
    wl = Workload(model=NAME, **WL)
    asyncio.run(run_closed(VLLM_URL, wl, 1, 2))                                # warm-up
    direct = run(asyncio.run(run_closed(VLLM_URL, wl, 1, 10)), SLO_TTFT_MS, SLO_TPOT_MS)
    print(row("direct", direct), flush=True)
    p = start_gateway("none")
    try:
        via = run(asyncio.run(run_closed(GW_URL, wl, 1, 10)), SLO_TTFT_MS, SLO_TPOT_MS)
        print(row("gateway", via), flush=True)
        cap = run(asyncio.run(run_closed(GW_URL, wl, SLOTS, 3 * SLOTS)), SLO_TTFT_MS, SLO_TPOT_MS)
        print(row("C=64", cap), flush=True)
    finally:
        stop_gateway(p)
    c = cap["req_per_s"]
    print(f"\n  gateway adds {via['ttft_ms']['p50'] - direct['ttft_ms']['p50']:+.1f} ms TTFT, "
          f"{via['tpot_ms']['p50'] - direct['tpot_ms']['p50']:+.2f} ms TPOT.  Capacity C = {c:.2f} req/s")
    return {"direct": direct, "gateway": via, "capacity": cap, "C": c}


# ---------------------------------------------------------------- B. the spike

async def run_spike(url, wl, phases, seed) -> list[dict]:
    """Open loop with piecewise rates: phases = ((rate, seconds), ...). Same seed -> same arrival times."""
    rng = random.Random(seed)
    schedule = []                                                  # (send offset s, phase index)
    t = 0.0
    for i, (rate, secs) in enumerate(phases):
        end = t + secs
        for g in poisson_gaps(rate, int(rate * secs * 2) + 10, rng):
            t += g
            if t >= end:
                break
            schedule.append((t, i))
        t = end
    tasks = []
    async with new_client() as client:
        t0 = time.perf_counter()

        async def one(offset, phase):
            r = await send_request(client, url, wl)
            r["offset_s"], r["phase"] = offset, phase
            r["rejected"] = (not r["ok"]) and r.get("error", "").startswith("HTTP 429")
            return r

        for offset, phase in schedule:
            await asyncio.sleep(max(0.0, t0 + offset - time.perf_counter()))
            tasks.append(asyncio.create_task(one(offset, phase)))
        return list(await asyncio.gather(*tasks))


def good(r) -> bool:
    return r["ok"] and r["ttft_ms"] <= SLO_TTFT_MS and r["tpot_ms"] <= SLO_TPOT_MS


def summarize_spike(recs, samples, phases) -> dict:
    total_s = sum(s for _, s in phases)
    spike_end = phases[0][1] + phases[1][1]
    ok = [r for r in recs if r["ok"]]
    ttft = np.array([r["ttft_ms"] for r in ok]) if ok else np.array([np.nan])
    tpot = np.array([r["tpot_ms"] for r in ok]) if ok else np.array([np.nan])
    after = [s for s in samples if s[0] >= spike_end]
    recovered = next((s[0] - spike_end for s in after if s[1] <= 2), None)
    by_phase = []
    for i in range(len(phases)):
        ph = [r for r in recs if r["phase"] == i]
        by_phase.append({"sent": len(ph), "rejected": sum(r["rejected"] for r in ph), "good": sum(good(r) for r in ph)})
    return {
        "sent": len(recs), "rejected": sum(r["rejected"] for r in recs),
        "errors": sum((not r["ok"]) and not r["rejected"] for r in recs), "ok": len(ok),
        "good": sum(good(r) for r in recs), "goodput_req_per_s": sum(good(r) for r in recs) / total_s,
        "slo_met_of_admitted": sum(good(r) for r in ok) / max(1, len(ok)),
        "ttft_p50_ms": float(np.percentile(ttft, 50)), "ttft_p99_ms": float(np.percentile(ttft, 99)),
        "ttft_max_ms": float(ttft.max()), "tpot_p50_ms": float(np.percentile(tpot, 50)),
        "max_queue": max((s[1] for s in samples), default=0),
        "queue_at_spike_end": next((s[1] for s in after), 0),
        "recovery_s": recovered, "by_phase": by_phase,
    }


def part_b(C) -> dict:
    phases = tuple((round(x * C, 2), s) for x, s in PHASES)
    print(f"\nB. SPIKE: {' -> '.join(f'{r:.1f} req/s for {s} s' for r, s in phases)}  "
          f"(capacity C = {C:.2f}; same arrivals for every policy)")
    res = {}
    for policy in POLICIES:
        p = start_gateway(policy)
        try:
            with GatewaySampler() as smp:
                recs = asyncio.run(run_spike(GW_URL, Workload(model=NAME, **WL), phases, seed=20))
        finally:
            stop_gateway(p)
        s = summarize_spike(recs, smp.samples, phases)
        s["trace"] = [(round(t, 2), w, i, round(fr, 2)) for t, w, i, fr, _ in smp.samples]
        s["points"] = [(round(r["offset_s"], 2), round(r["ttft_ms"]) if r["ok"] else None, r["rejected"]) for r in recs]
        res[policy] = s
        rec = "never" if s["recovery_s"] is None else f"{s['recovery_s']:.0f} s after"
        print(f"  {policy:>6}: sent {s['sent']}, rejected {s['rejected']} ({s['rejected'] / s['sent']:.0%}), "
              f"good {s['good']} -> goodput {s['goodput_req_per_s']:.2f} req/s | admitted: TTFT p50 "
              f"{s['ttft_p50_ms']:.0f} / p99 {s['ttft_p99_ms']:.0f} ms, SLO met {s['slo_met_of_admitted']:.0%} | "
              f"queue max {s['max_queue']}, at spike end {s['queue_at_spike_end']}, recovered {rec}", flush=True)
    return {"phases": phases, "policies": res}


# ---------------------------------------------------------------- report

def report(a, b):
    C = a["C"]
    print("\n" + "=" * 110 + "\nSUMMARY\n")
    print(f"{'policy':>7} | {'sent':>5} {'rejected':>9} | {'good':>5} {'goodput':>8} | {'SLO met':>7} {'TTFT p50':>8} "
          f"{'p99':>7} {'max':>7} | {'max queue':>9} {'recovery':>8}")
    for pol, s in b["policies"].items():
        rec = "never" if s["recovery_s"] is None else f"{s['recovery_s']:.0f} s"
        print(f"{pol:>7} | {s['sent']:>5} {s['rejected']:>5} {s['rejected'] / s['sent']:>3.0%} | {s['good']:>5} "
              f"{s['goodput_req_per_s']:>8.2f} | {s['slo_met_of_admitted']:>7.0%} {s['ttft_p50_ms']:>8.0f} "
              f"{s['ttft_p99_ms']:>7.0f} {s['ttft_max_ms']:>7.0f} | {s['max_queue']:>9} {rec:>8}")
    spike = b["phases"][1]
    print(f"\nLittle's law, for comparison: spike excess (1.6 - 1) x C x 40 s = {0.6 * C * spike[1]:.0f} queued with "
          f"no admission; the 'little' policy should hold the queue near {WAIT_BUDGET_S} s x C = "
          f"{WAIT_BUDGET_S * C:.0f}; a queue of {MAX_QUEUE} means a wait of {MAX_QUEUE / C:.1f} s")


def chart(a, b):
    C = a["C"]
    p0, p1 = b["phases"][0][1], b["phases"][0][1] + b["phases"][1][1]
    colors = {"none": "#d62728", "fixed": "#ff7f0e", "little": "#2ca02c"}
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.5))
    for pol, s in b["policies"].items():
        t = [x[0] for x in s["trace"]]
        ax[0].plot(t, [x[1] for x in s["trace"]], color=colors[pol], label=pol)
        pts = [(o, v) for o, v, rej in s["points"] if v is not None]
        ax[1].scatter([o for o, _ in pts], [v / 1000 for _, v in pts], s=4, color=colors[pol], alpha=0.5, label=pol)
    for x in ax[:2]:
        x.axvspan(p0, p1, color="gray", alpha=0.12)
        x.set_xlabel("seconds since start (shaded: 1.6 x capacity)")
        x.grid(alpha=0.3)
        x.legend()
    ax[0].axhline(WAIT_BUDGET_S * C, ls=":", color="#2ca02c")
    ax[0].axhline(MAX_QUEUE, ls=":", color="#ff7f0e")
    ax[0].set(title="queue in the gateway (waiting for one of 64 slots)", ylabel="requests waiting")
    ax[1].axhline(SLO_TTFT_MS / 1000, ls="--", color="k", label="TTFT SLO")
    ax[1].set(title="TTFT of every admitted request", ylabel="seconds", yscale="log")
    pols = list(b["policies"])
    x = np.arange(len(pols))
    s = [b["policies"][p] for p in pols]
    ax[2].bar(x - 0.2, [v["good"] for v in s], 0.4, label="met the SLO", color="#2ca02c")
    ax[2].bar(x + 0.2, [v["rejected"] for v in s], 0.4, label="rejected (429)", color="#7f7f7f")
    ax[2].bar(x + 0.2, [v["ok"] - v["good"] for v in s], 0.4, bottom=[v["rejected"] for v in s],
              label="admitted, missed the SLO", color="#d62728")
    ax[2].set(title=f"outcome of the same {s[0]['sent']} requests", xticks=x, xticklabels=pols)
    ax[2].legend()
    ax[2].grid(alpha=0.3, axis="y")
    fig.suptitle(f"Day 20: admission control in a gateway, Qwen2.5-1.5B on vLLM, capacity {C:.1f} req/s, "
                 f"SLO TTFT {SLO_TTFT_MS / 1000:g} s")
    fig.tight_layout()
    fig.savefig(HERE / "day20.png", dpi=110)
    print(f"\nsaved {HERE / 'day20.png'}")


def main():
    if not check_mine():
        return
    RESULTS.mkdir(exist_ok=True)
    LOGS.mkdir(exist_ok=True)
    high_res_timer()
    stop_vllm()
    p = start_vllm()
    try:
        a = part_a()
        b = part_b(a["C"])
    finally:
        stop_vllm(p)
    report(a, b)
    chart(a, b)
    out = RESULTS / "day20.json"
    out.write_text(json.dumps({"A": a, "B": b}, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
