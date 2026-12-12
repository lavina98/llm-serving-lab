"""Day 18: Triton knobs - queue delay, preferred batch sizes, two model copies (same MiniLM ONNX as Day 17).

  check - your two functions below, against hand-worked cases
  perf_analyzer, closed loop, 1 / 4 / 16 / 64 clients, one sentence per request, six configs:
    minilm             - Day 17: no dynamic batching, one copy
    minilm_x2          - no dynamic batching, TWO copies (instance_group count 2): two requests can run at once
    minilm_batched     - Day 17: dynamic batching, never waits on purpose
    minilm_batched_x2  - dynamic batching + two copies
    minilm_delay       - dynamic batching that waits up to 2 ms for more requests (max_queue_delay_microseconds)
    minilm_delay_pref  - waits up to 2 ms, but runs at once when the queue reaches 4 / 8 / 16 / 32 / 64
  Then: which config would you deploy for a given latency SLO and load?
  -> day18.png, results/day18.json, logs/day18_*

YOUR PART: predict_delay(), pick_config() below - marked TODO.

Run (Windows, from triton/):  python day18.py     (~12 min; Docker Desktop running, plugged in)
"""
import json
import sys

import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import day17
from day17 import HERE, LOGS, RESULTS, perf_analyzer, start_triton, stats, stop_triton

sys.stdout.reconfigure(encoding="utf-8")
USERS = (1, 4, 16, 64)
DELAY_MS = 2.0                              # max_queue_delay_microseconds: 2000 in both delay configs
MODELS = ("minilm", "minilm_x2", "minilm_batched", "minilm_batched_x2", "minilm_delay", "minilm_delay_pref")
SLOS = ((1, 5.0), (16, 20.0), (64, 100.0), (64, 20.0))     # (clients, p99 SLO in ms) for the pick table


# ---------------------------------------------------------------- YOUR PART

def predict_delay(t1_ms: float, delay_ms: float) -> tuple[float, float]:
    """TODO: ONE client, closed loop, dynamic batching with max_queue_delay = delay_ms.

      The client sends a request, waits for the answer, then sends the next one. A request arrives at an empty
      queue. Triton holds it, hoping more requests join the batch, until delay_ms has passed (nobody else can
      come: there's only one client). Then it runs it alone, which takes t1_ms. Ignore network/client time.

      Return (throughput in requests/s, latency per request in ms).

      Check: (2.0, 2.0) -> (250.0, 4.0);  (2.0, 0.0) -> (500.0, 2.0)
    """

    time = t1_ms + delay_ms
    throughput = 1000/time

    latency = (1/throughput)*1000
    return (throughput, latency)


def pick_config(rows: list[dict], users: int, slo_p99_ms: float) -> str | None:
    """TODO: the config you'd deploy: at `users` clients, the one with the HIGHEST req/s whose p99 latency
    meets the SLO (p99_ms <= slo_p99_ms). None if no config meets it.

      rows: one dict per (config, users) measurement, e.g.
        {"model": "minilm_batched", "users": 16, "req_per_s": 1000.0, "p99_ms": 21.0, ...}

      Check (rows below): (16, 25.0) -> "b";  (16, 15.0) -> "a";  (16, 5.0) -> None;  (1, 100.0) -> "c"
        a: 16 users, 500 req/s, p99 12 ms    b: 16 users, 900 req/s, p99 21 ms
        c:  1 user,  400 req/s, p99  3 ms    d: 16 users, 950 req/s, p99 40 ms
    """
    # Claude (at user's request): rows at this load that meet the SLO, then the one with the most req/s
    ok = [r for r in rows if r["users"] == users and r["p99_ms"] <= slo_p99_ms]
    if not ok:
        return None
    return max(ok, key=lambda r: r["req_per_s"])["model"]


def check_mine() -> bool:
    rows = [{"model": "a", "users": 16, "req_per_s": 500.0, "p99_ms": 12.0},
            {"model": "b", "users": 16, "req_per_s": 900.0, "p99_ms": 21.0},
            {"model": "c", "users": 1, "req_per_s": 400.0, "p99_ms": 3.0},
            {"model": "d", "users": 16, "req_per_s": 950.0, "p99_ms": 40.0}]
    try:
        d = (predict_delay(2.0, 2.0), predict_delay(2.0, 0.0))
        p = (pick_config(rows, 16, 25.0), pick_config(rows, 16, 15.0), pick_config(rows, 16, 5.0),
             pick_config(rows, 1, 100.0))
    except NotImplementedError as e:
        print(f"check:  ❌ TODO not done yet: {e}()")
        return False
    except Exception as e:
        print(f"check:  ❌ crashed: {e!r}")
        return False
    ok_d = all(abs(x - y) < 1e-6 for x, y in zip(np.ravel(d), (250, 4, 500, 2)))
    ok_p = p == ("b", "a", None, "c")
    print("predict_delay:", "✅ (250, 4), (500, 2)" if ok_d else f"❌ got {d}; want ((250, 4), (500, 2))")
    print("pick_config:  ", "✅ b, a, None, c" if ok_p else f"❌ got {p}; want ('b', 'a', None, 'c')")
    return ok_d and ok_p


# ---------------------------------------------------------------- run

def measure(ids, mask, tt) -> list[dict]:
    for m in MODELS:                            # warm up every model (first calls pick CUDA kernels)
        for b in (1, 8, 64, 1):
            day17.infer(m, ids[:b], mask[:b], tt[:b])
    rows = []
    print(f"\n  {'config':<18} {'users':>5} | {'req/s':>6} | {'p50 ms':>7} {'p99':>6} | {'queue':>6} {'compute':>7} | "
          f"{'avg batch':>9}")
    for model in MODELS:
        for u in USERS:
            s0 = stats(model)
            r = perf_analyzer(model, u, day="day18")
            r["model"] = model
            r["avg_batch"] = day17.avg_batch_size(s0, stats(model))
            print(f"  {model:<18} {u:>5} | {r['req_per_s']:>6.0f} | {r['p50_ms']:>7.2f} {r['p99_ms']:>6.2f} | "
                  f"{r['queue_ms']:>6.2f} {r['compute_ms']:>7.2f} | {r['avg_batch']:>9.1f}", flush=True)
            rows.append(r)
        print()
    return rows


def report(rows) -> dict:
    one = {r["model"]: r for r in rows if r["users"] == 1}
    t1 = one["minilm_batched"]["compute_ms"]
    pred = predict_delay(t1, DELAY_MS)
    print(f"ONE CLIENT, 2 ms queue delay: predicted {pred[0]:.0f} req/s, {pred[1]:.2f} ms (from compute {t1:.2f} ms)")
    for m in ("minilm_batched", "minilm_delay", "minilm_delay_pref"):
        print(f"  {m:<18} measured {one[m]['req_per_s']:>5.0f} req/s, p50 {one[m]['p50_ms']:.2f} ms, "
              f"queue {one[m]['queue_ms']:.2f} ms")
    print("\nWHICH CONFIG TO DEPLOY (highest req/s that meets the p99 SLO)")
    picks = {}
    for u, slo in SLOS:
        m = pick_config(rows, u, slo)
        picks[f"{u} clients, p99 <= {slo:g} ms"] = m
        got = next((r for r in rows if r["model"] == m and r["users"] == u), None)
        print(f"  {u:>2} clients, p99 <= {slo:>4g} ms -> {m or 'none meets it'}"
              + (f"  ({got['req_per_s']:.0f} req/s, p99 {got['p99_ms']:.1f} ms)" if got else ""))
    return {"predict_delay_1_client": pred, "compute_1_ms": t1, "picks": picks}


def chart(rows):
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.5))
    style = {"minilm": ("#1f77b4", "-"), "minilm_x2": ("#1f77b4", "--"), "minilm_batched": ("#d62728", "-"),
             "minilm_batched_x2": ("#d62728", "--"), "minilm_delay": ("#2ca02c", "-"), "minilm_delay_pref": ("#2ca02c", "--")}
    for m in MODELS:
        rs = [r for r in rows if r["model"] == m]
        u = [r["users"] for r in rs]
        c, ls = style[m]
        ax[0].plot(u, [r["req_per_s"] for r in rs], "o", ls=ls, color=c, label=m)
        ax[1].plot(u, [r["p99_ms"] for r in rs], "o", ls=ls, color=c, label=m)
        ax[2].plot(u, [r["avg_batch"] for r in rs], "o", ls=ls, color=c, label=m)
    for a, t in zip(ax, ("throughput (requests/s)", "p99 latency (ms)", "average batch Triton ran")):
        a.set(title=t, xlabel="concurrent clients", xscale="log", xticks=USERS, xticklabels=USERS)
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    ax[1].set_yscale("log")
    fig.suptitle("Day 18: Triton knobs on all-MiniLM-L6-v2, RTX 3050 - queue delay, preferred batch sizes, 2 instances")
    fig.tight_layout()
    fig.savefig(HERE / "day18.png", dpi=110)
    print(f"\nsaved {HERE / 'day18.png'}")


def main():
    if not check_mine():
        return
    RESULTS.mkdir(exist_ok=True)
    LOGS.mkdir(exist_ok=True)
    ids, mask, tt = day17.tokenize(day17.sentences())
    day17.write_inputs(ids, mask, tt)
    start_triton(MODELS)
    try:
        rows = measure(ids, mask, tt)
    finally:
        stop_triton("day18")
    summary = report(rows)
    chart(rows)
    out = RESULTS / "day18.json"
    out.write_text(json.dumps({"rows": rows, **summary}, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
