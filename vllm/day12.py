"""Day 12: observability - vLLM /metrics -> Prometheus -> Grafana + alerts, on Qwen2.5-1.5B.

  check - your counter_rate(), bucket_quantile(), alert_fires() against hand-worked cases, and your ALERTS thresholds
  Then one 5-minute "incident" against a live vLLM, watched by Prometheus (scrapes every 1 s):
      normal   1.5 req/s   60 s     everything healthy
      spike    RATE_SPIKE  45 s     more than the server can take: queue, KV cache, TTFT, ITL
      recovery 1.5 req/s   90 s     the backlog drains, alerts should clear
      outage   vLLM killed 30 s     nothing to scrape
  The KV cache is squeezed to 256 blocks (16,384 tokens, ~25 requests of 512 + 128) so it fills up like a busy
  production GPU does.
  After the run, Prometheus' own numbers vs YOUR functions on the same raw data:
      rate(...)               vs counter_rate()
      histogram_quantile(...)  vs bucket_quantile()     (and both vs the true p99 the load generator measured)
      Prometheus alert rules   vs alert_fires()
  -> day12.png, results/day12.json, logs/day12_vllm.log

YOUR PART: counter_rate(), bucket_quantile(), alert_fires(), and the thresholds in ALERTS - marked TODO.
 
Run (Windows, from vllm/):  python day12.py     (~8 min. Plugged in. Docker Desktop running)
Watch it live:  Grafana http://localhost:3000  (dashboard "vLLM (Day 12)")   Prometheus http://localhost:9090/alerts
"""
import asyncio
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import httpx
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "loadgen"))
from day8 import wait_health  # noqa: E402
from loadgen import Workload, high_res_timer, run_closed, run_open  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
RESULTS, LOGS, OBS = HERE / "results", HERE / "logs", HERE / "observability"
URL, PROM = "http://127.0.0.1:8000", "http://127.0.0.1:9090"
MODEL = "~/models/Qwen2.5-1.5B-Instruct"
KV_BLOCKS = 256                                   # x 64 tokens = 16,384 tokens of KV cache
WL = Workload(prompt_len=512, max_tokens=128, model="qwen")
RATE_SPIKE = 8.0
PHASES = [("normal", 1.5, 60), ("spike", RATE_SPIKE, 45), ("recovery", 1.5, 90), ("outage", 0.0, 30)]
W = 15                                            # rate() window, seconds (>= 4 scrapes; production: 1-5 min)
SLO_TTFT_S, SLO_ITL_S = 0.5, 0.05


# ---------------------------------------------------------------- YOUR PART

def counter_rate(samples: list[tuple[float, float]]) -> float:
    """TODO: Prometheus' rate(), on one counter's samples [(time_s, value), ...] sorted by time.

      A COUNTER only goes up (total tokens generated, total requests, total preemptions). Its raw value is useless
      on a dashboard ("12,345,678 tokens since the server started"); what you want is how fast it grows: per second.

        rate = (total increase from the first sample to the last) / (last time - first time)

      One catch: when the server RESTARTS, the counter starts again from 0. A drop in value means a reset, so for
      that step the increase is the new value itself (it counted up from 0), not new - old (which is negative).
      Fewer than 2 samples -> 0.0.

        [(0, 10), (10, 30)]                -> 2.0     (20 more in 10 s)
        [(0, 100), (5, 150), (10, 20)]     -> 7.0     (+50, then a restart and +20: 70 in 10 s)
    """

    if len(samples) < 2:                     # nothing to measure a rate over
        return 0.0

    start=-1
    end=-1
    count=0
    prev=-1

    for s in samples:
        current_time, tokens = s
        if start == -1:
            start = current_time
            prev = tokens
            continue

        if tokens<prev:
            prev=0
        
        count = count + (tokens-prev)
        prev = tokens
        end = current_time

    return count / (end - start)             # elapsed time; "/ end" only works when the first sample is at t=0

def bucket_quantile(buckets: list[tuple[float, float]], q: float) -> float:
    """TODO: Prometheus' histogram_quantile(): estimate the q-quantile (0.99 = p99) from histogram buckets.

      vLLM doesn't send every TTFT to Prometheus. It counts them into fixed buckets:
      buckets = [(upper_bound, CUMULATIVE count of observations <= upper_bound), ...], sorted, last bound = inf.

        [(0.1, 0), (0.5, 50), (1.0, 90), (inf, 100)]   = 0 requests took <= 0.1 s, 50 took <= 0.5 s, 90 <= 1.0 s, 100 total

      To find p-q:
        1. rank = q x total                      (p70 of 100 requests: the 70th)
        2. find the FIRST bucket whose cumulative count >= rank (here (1.0, 90): the 70th is between 0.5 and 1.0 s)
        3. assume the observations are spread EVENLY inside that bucket and interpolate:
              lower + (upper - lower) x (rank - count below this bucket) / (count in this bucket)
              0.5   + (1.0  - 0.5)    x (70   - 50)                     / (90 - 50)              = 0.75
           The first bucket's lower bound is 0.
        4. if that bucket is the +inf one, there is no upper bound to interpolate to: return the previous bucket's
           upper bound (here 1.0). Prometheus does the same: a p99 can never be above the largest finite bucket.
      total = 0 -> float("nan").

        q=0.5 -> 0.5     q=0.7 -> 0.75     q=0.1 -> 0.18     q=0.99 -> 1.0
    """

    time_last, total_last = buckets[-1]
    if total_last == 0:                      # no observations in the window: no quantile
        return float("nan")
    rank = q* total_last

    required_bucket = None                   # one name: it was "required_bucket_index" here, "required_bucket" below
    for i in range(0, len(buckets)):
        time_last, total_last = buckets[i]
        if total_last>= rank:
            required_bucket =i
            break

    upper, count_upto = buckets[required_bucket]
    if math.isinf(upper):                    # landed in +inf: nothing to interpolate to, cap at the last finite bound
        return buckets[required_bucket - 1][0]

    lower=0
    count_below =0

    if required_bucket !=0:
        lower, count_below = buckets[required_bucket-1]

    if count_upto == count_below:            # empty bucket (rank 0): avoid 0/0
        return upper

    obs = lower + (upper - lower) * (rank-count_below) / (count_upto - count_below)   # (upper - lower): the bucket's WIDTH

    return obs

    


def alert_fires(series: list[tuple[float, float | None]], threshold: float, for_s: float) -> list[tuple[float, float]]:
    """TODO: when does an alert rule `value > threshold, for: for_s` FIRE? Prometheus' pending -> firing logic.

      series = [(time_s, value), ...] sorted, one point per second. value None = no data (e.g. vLLM is down, so
      its metrics are gone): treat as "condition false".

      Walk the series. The condition starts being true at some time t_start (the alert is now PENDING).
        - it becomes FIRING at the first time t where the condition has been true continuously and t - t_start >= for_s
        - it stops firing at the first time the condition is false again
        - if the condition goes false before for_s has passed, it never fired (a blip): no alert
      Return a list of (fire_start, fire_end). If it is still firing at the end of the series, end = the last time.

        s = [(0, 0), (1, 5), (2, 5), (3, 5), (4, 0), (5, 5), (6, 0)]       (true at 1-3, and a blip at 5)
        alert_fires(s, 1, 2) -> [(3, 4)]            pending at 1, firing at 3 (3 - 1 >= 2), cleared at 4. The blip: no
        alert_fires(s, 1, 0) -> [(1, 4), (5, 6)]    no 'for': every blip pages someone
    """
    # (written by Claude, at your request)
    fired = []
    pending_since = None                     # when the condition became true (None = not pending)
    firing_since = None                      # when the alert started firing (None = not firing)
    for t, v in series:
        if v is not None and v > threshold:
            if pending_since is None:
                pending_since = t            # condition just became true: PENDING
            if firing_since is None and t - pending_since >= for_s:
                firing_since = t             # true long enough: FIRING
        else:
            if firing_since is not None:
                fired.append((firing_since, t))   # condition false: the alert clears
            pending_since = firing_since = None   # a blip that never reached for_s just resets
    if firing_since is not None:
        fired.append((firing_since, series[-1][0]))   # still firing at the end
    return fired


# The 5 numbers to alert on. Prometheus evaluates `expr > threshold` every second; the alert fires once that has been
# true for `for_s` seconds. The PromQL is given. TODO: choose threshold and for_s for the last 4 and say WHY in `why`.
# Things to know:
#  - our SLO: TTFT <= 0.5 s, TPOT/ITL <= 0.05 s. Day 11: a step with a 2,048-token prefill chunk takes ~330 ms
#  - under normal load (1.5 req/s) ~5 requests are running, nothing waits, the KV cache is ~20% used
#  - a page wakes a human: an alert that fires during healthy load is worse than useless (people learn to ignore it)
#  - production uses for: 2-10 minutes. Our phases last ~1 minute, so think in seconds (scaled down ~10x)
R = f"[{W}s]"
ALERTS = [
    {"name": "VLLMDown",        # worked example
     "expr": 'up{job="vllm"} == bool 0',
     "threshold": 0.5, "for_s": 5,
     "why": "Prometheus couldn't scrape vLLM: 1 = down. 5 s so one slow scrape doesn't page; prod: 1-2 min"},
    {"name": "QueueBacklog",    # saturation: requests are arriving faster than the engine admits them
     "expr": "sum(vllm:num_requests_waiting)",
     "threshold": 5, "for_s": 10,
     "why": "Healthy load never queues (waiting = 0). > 5 for 10 s = arrivals beat capacity, not one burst. (Claude's pick)"},
    {"name": "KVCacheNearlyFull",   # capacity: 1.0 = every block in use
     "expr": "max(vllm:kv_cache_usage_perc)",
     "threshold": 0.9, "for_s": 10,
     "why": "Above 90% new requests wait for blocks and running ones get preempted. (Claude's pick)"},
    {"name": "TTFTSLOBreach",   # latency the user sees first (includes queue time), seconds
     "expr": f"histogram_quantile(0.99, sum by (le) (rate(vllm:time_to_first_token_seconds_bucket{R})))",
     "threshold": 0.5, "for_s": 10,
     "why": "The TTFT SLO itself: p99 over 0.5 s for 10 s means users are waiting. (Claude's pick)"},
    {"name": "ITLSLOBreach",    # streaming smoothness: the gap between tokens, seconds
     "expr": f"histogram_quantile(0.99, sum by (le) (rate(vllm:inter_token_latency_seconds_bucket{R})))",
     "threshold": 0.2, "for_s": 10,
     "why": "NOT the 50 ms SLO: every prefill makes a ~100 ms step even when healthy, so 50 ms would page all day. 0.2 s = streaming visibly stutters. (Claude's pick)"},
]


def check_mine() -> bool:
    ok_all = True
    try:
        r1 = counter_rate([(0, 10), (10, 30)])
        r2 = counter_rate([(0, 100), (5, 150), (10, 20)])
        r3 = counter_rate([(0, 5)])
        ok = (r1, r2, r3) == (2.0, 7.0, 0.0)
        print("counter_rate:   ", "✅ 2.0 / 7.0 (a restart) / 0.0 (1 sample)" if ok
              else f"❌ got {(r1, r2, r3)}, want (2.0, 7.0, 0.0)")
        ok_all &= ok
    except Exception as e:
        print(f"counter_rate:    ❌ {e!r}")
        ok_all = False
    try:
        b = [(0.1, 0), (0.5, 50), (1.0, 90), (math.inf, 100)]
        got = [bucket_quantile(b, q) for q in (0.5, 0.7, 0.1, 0.99)]
        nan = bucket_quantile([(0.1, 0), (math.inf, 0)], 0.5)
        ok = all(abs(g - w) < 1e-9 for g, w in zip(got, (0.5, 0.75, 0.18, 1.0))) and math.isnan(nan)
        print("bucket_quantile:", "✅ p50 0.5, p70 0.75, p10 0.18, p99 1.0 (capped at the last finite bucket), empty nan"
              if ok else f"❌ got {got} / empty {nan}, want [0.5, 0.75, 0.18, 1.0] / nan")
        ok_all &= ok
    except Exception as e:
        print(f"bucket_quantile: ❌ {e!r}")
        ok_all = False
    try:
        s = [(0, 0), (1, 5), (2, 5), (3, 5), (4, 0), (5, 5), (6, 0)]
        a1, a2 = alert_fires(s, 1, 2), alert_fires(s, 1, 0)
        a3 = alert_fires([(0, 5), (1, None), (2, 5), (3, 5)], 1, 1)
        ok = [tuple(x) for x in a1] == [(3, 4)] and [tuple(x) for x in a2] == [(1, 4), (5, 6)] \
            and [tuple(x) for x in a3] == [(3, 3)]
        print("alert_fires:    ", "✅ for 2 s -> [(3, 4)], the blip ignored; for 0 -> both; None = false"
              if ok else f"❌ got {a1} / {a2} / {a3}, want [(3, 4)] / [(1, 4), (5, 6)] / [(3, 3)]")
        ok_all &= ok
    except Exception as e:
        print(f"alert_fires:     ❌ {e!r}")
        ok_all = False
    todo = [a["name"] for a in ALERTS if a["threshold"] is None or a["for_s"] is None or not a["why"]]
    print("ALERTS:         ", f"❌ fill threshold, for_s and why for: {', '.join(todo)}" if todo
          else "✅ " + "; ".join(f"{a['name']} > {a['threshold']} for {a['for_s']}s" for a in ALERTS))
    return ok_all and not todo


# ---------------------------------------------------------------- the stack

def stack_up():
    try:
        if httpx.get(f"{PROM}/-/ready", timeout=2).status_code == 200:
            return
    except httpx.HTTPError:
        pass
    print("starting Prometheus + Grafana (docker compose) ...", flush=True)
    subprocess.run(["docker", "compose", "up", "-d"], cwd=OBS, check=True)
    for _ in range(60):
        try:
            if httpx.get(f"{PROM}/-/ready", timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(1)
    raise RuntimeError("Prometheus didn't come up on :9090 - is Docker Desktop running?")


def write_rules():
    """Your ALERTS -> observability/prometheus/alerts.yml (Prometheus rule format), then tell Prometheus to reload."""
    lines = ["# Written by day12.py from ALERTS. Edit thresholds there, not here.", "groups:", "  - name: vllm",
             "    interval: 1s", "    rules:"]
    for a in ALERTS:
        lines += [f"      - alert: {a['name']}", f"        expr: ({a['expr']}) > {a['threshold']}",
                  f"        for: {a['for_s']}s", "        labels: {severity: page}",
                  f"        annotations: {{summary: {json.dumps(a['why'])}}}"]
    (OBS / "prometheus" / "alerts.yml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    httpx.post(f"{PROM}/-/reload", timeout=10).raise_for_status()
    time.sleep(2)
    groups = httpx.get(f"{PROM}/api/v1/rules", timeout=5).json()["data"]["groups"]
    n = sum(len(g["rules"]) for g in groups)
    assert n == len(ALERTS), f"Prometheus loaded {n} rules, expected {len(ALERTS)}: check alerts.yml"
    print(f"Prometheus loaded your {n} alert rules -> http://localhost:9090/alerts")


# ---------------------------------------------------------------- vLLM

def start_vllm():
    LOGS.mkdir(exist_ok=True)
    log = open(LOGS / "day12_vllm.log", "w", encoding="utf-8")
    cmd = (f"source ~/vllm-env/bin/activate && HF_HUB_OFFLINE=1 exec vllm serve {MODEL} --port 8000 "
           f"--served-model-name qwen --gpu-memory-utilization 0.85 --max-model-len 4096 --disable-prefix-caching "
           f"--num-gpu-blocks-override {KV_BLOCKS}")
    p = subprocess.Popen(["wsl", "-e", "bash", "-lc", cmd], stdout=log, stderr=subprocess.STDOUT)
    print(f"\nstarting vLLM: Qwen, KV cache {KV_BLOCKS} blocks ...", flush=True)
    wait_health(URL, p, "vLLM (see logs/day12_vllm.log)")
    return p


def stop_vllm(p=None):
    # the process is "python -c ...vllm.entrypoints.cli.main... serve": the pattern 'vllm serve' doesn't match it
    subprocess.run(["wsl", "-e", "bash", "-lc", "pkill -INT -f '[v]llm.entrypoints' ; sleep 4 ; "
                    "pkill -9 -f '[v]llm.entrypoints' ; pkill -9 -f 'VLLM::' ; true"], capture_output=True)
    if p:
        p.terminate()


# ---------------------------------------------------------------- the incident

async def incident(p):
    """All phases on one clock: a phase's arrivals start on time even if the previous phase's requests are queued."""
    t0 = time.time()
    perf0 = time.perf_counter()
    marks, start = [], 0.0
    for name, rate, dur in PHASES:
        marks.append({"phase": name, "t0": t0 + start, "t1": t0 + start + dur, "rate": rate})
        start += dur

    async def phase(m, seed):
        await asyncio.sleep(max(0.0, m["t0"] - time.time()))
        print(f"  {time.time() - t0:5.0f}s  {m['phase']:<8} " +
              (f"{m['rate']} req/s for {m['t1'] - m['t0']:.0f} s" if m["rate"] else "killing vLLM"), flush=True)
        if not m["rate"]:
            await asyncio.to_thread(stop_vllm, p)
            await asyncio.sleep(max(0.0, m["t1"] - time.time()))
            return []
        return await run_open(URL, WL, m["rate"], round(m["rate"] * (m["t1"] - m["t0"])), seed=seed)

    print(f"\nINCIDENT ({sum(d for *_, d in PHASES)} s). Watch Grafana: http://localhost:3000", flush=True)
    recs = await asyncio.gather(*(phase(m, i) for i, m in enumerate(marks)))
    records = [dict(r, phase=m["phase"]) for m, rs in zip(marks, recs) for r in rs]
    for r in records:                                     # perf_counter -> wall clock, to line up with Prometheus
        r["t_send_wall"] = t0 + (r["t_send"] - perf0)
        if r["ok"]:
            r["t_first_wall"] = r["t_send_wall"] + r["ttft_ms"] / 1000
    return t0, marks, records


# ---------------------------------------------------------------- Prometheus queries

def prom_range(expr, t0, t1, by=None) -> dict:
    """query_range at 1 s -> {label value (or ''): {t: value}}; NaN -> None."""
    r = httpx.get(f"{PROM}/api/v1/query_range",
                  params={"query": expr, "start": t0, "end": t1, "step": "1s"}, timeout=30).json()
    assert r["status"] == "success", r
    out = {}
    for s in r["data"]["result"]:
        key = s["metric"].get(by, "") if by else ""
        out[key] = {round(float(t)): (None if v in ("NaN", "+Inf", "-Inf") else float(v)) for t, v in s["values"]}
    return out


def on_grid(d: dict, grid) -> list:
    return [(t, d.get(t)) for t in grid]


def intervals(series) -> list[tuple[float, float]]:
    """Prometheus' own ALERTS{alertstate="firing"} series -> [(start, end)]."""
    out, cur = [], None
    for t, v in series:
        if v and cur is None:
            cur = t
        elif not v and cur is not None:
            out.append((cur, t))
            cur = None
    if cur is not None:
        out.append((cur, series[-1][0]))
    return out


def analyse(t0, marks, records):
    t_start, t_end = math.floor(t0), math.ceil(marks[-1]["t1"]) + 5
    grid = list(range(t_start, t_end + 1))
    prom = {"running": "sum(vllm:num_requests_running)", "waiting": "sum(vllm:num_requests_waiting)",
            "kv": "max(vllm:kv_cache_usage_perc)", "preempt_rate": f"sum(rate(vllm:num_preemptions_total{R}))",
            "tok_rate": f"sum(rate(vllm:generation_tokens_total{R}))"}
    s = {k: on_grid(prom_range(e, t_start, t_end).get("", {}), grid) for k, e in prom.items()}
    for a in ALERTS:
        s[a["name"]] = on_grid(prom_range(a["expr"], t_start, t_end).get("", {}), grid)
    firing = prom_range('ALERTS{alertstate="firing"}', t_start, t_end, by="alertname")

    # YOUR counter_rate on the raw counter vs Prometheus' rate()
    raw_tok = prom_range("sum(vllm:generation_tokens_total)", t_start - W, t_end).get("", {})
    mine_rate = []
    for t in grid:
        win = [(u, v) for u, v in sorted(raw_tok.items()) if t - W <= u <= t and v is not None]
        mine_rate.append((t, counter_rate(win) if len(win) >= 2 else None))

    # YOUR bucket_quantile on the raw TTFT buckets (rates from YOUR counter_rate) vs histogram_quantile()
    raw_b = prom_range("sum by (le) (vllm:time_to_first_token_seconds_bucket)", t_start - W, t_end, by="le")
    les = sorted(raw_b, key=float)
    mine_p99 = []
    for t in grid:
        b = []
        for le in les:
            win = [(u, v) for u, v in sorted(raw_b[le].items()) if t - W <= u <= t and v is not None]
            b.append((float(le), counter_rate(win) if len(win) >= 2 else 0.0))
        q = bucket_quantile(b, 0.99) if b and b[-1][1] > 0 else float("nan")
        mine_p99.append((t, None if math.isnan(q) else q))

    # the truth: p99 of the TTFTs the load generator measured, first token in the same 15 s window
    ok = [r for r in records if r["ok"]]
    true_p99 = []
    for t in grid:
        xs = [r["ttft_ms"] / 1000 for r in ok if t - W < r["t_first_wall"] <= t]
        true_p99.append((t, float(np.percentile(xs, 99)) if xs else None))

    alerts = {}
    for a in ALERTS:
        mine = alert_fires(s[a["name"]], a["threshold"], a["for_s"])
        theirs = intervals(on_grid(firing.get(a["name"], {}), grid))
        alerts[a["name"]] = {"mine": [list(x) for x in mine], "prometheus": [list(x) for x in theirs]}

    def err(xs, ys):
        pairs = [(x, y) for (_, x), (_, y) in zip(xs, ys) if x is not None and y is not None and y > 0]
        return float(np.median([abs(x - y) / y for x, y in pairs])) if pairs else float("nan")

    return {"t0": t0, "grid": grid, "marks": marks, "series": s, "mine_rate": mine_rate, "mine_p99": mine_p99,
            "true_p99": true_p99, "alerts": alerts,
            "rate_err": err(mine_rate, s["tok_rate"]), "p99_err": err(mine_p99, s["TTFTSLOBreach"]),
            "phases": {m["phase"]: phase_stats(m, records) for m in marks if m["rate"]}}


def phase_stats(m, records):
    rs = [r for r in records if r["phase"] == m["phase"]]
    ok = [r for r in rs if r["ok"]]
    ttft = [r["ttft_ms"] for r in ok]
    itl = [x for r in ok for x in r["itl_ms"]]
    return {"sent": len(rs), "ok": len(ok), "failed": len(rs) - len(ok),
            "ttft_p50_ms": float(np.percentile(ttft, 50)) if ttft else None,
            "ttft_p99_ms": float(np.percentile(ttft, 99)) if ttft else None,
            "itl_p99_ms": float(np.percentile(itl, 99)) if itl else None}


# ---------------------------------------------------------------- report + chart

def report(a):
    t0 = a["t0"]
    rel = lambda t: f"{t - t0:4.0f}s"  # noqa: E731
    print("\n" + "=" * 100 + "\nWHAT THE CLIENTS SAW (load generator)\n")
    print(f"{'phase':<9} | {'sent':>4} {'failed':>6} | {'TTFT p50':>9} {'p99':>8} | {'ITL p99':>8}")
    for k, v in a["phases"].items():
        f = lambda x: f"{x:>7.0f}ms" if x is not None else "      -  "  # noqa: E731
        print(f"{k:<9} | {v['sent']:>4} {v['failed']:>6} | {f(v['ttft_p50_ms'])} {f(v['ttft_p99_ms'])} | "
              f"{f(v['itl_p99_ms'])}")
    print("\nPHASES: " + ", ".join(f"{m['phase']} {rel(m['t0'])}-{rel(m['t1'])}" for m in a["marks"]))
    print("\nALERTS (seconds since the start)\n")
    print(f"{'alert':<18} | {'rule':<28} | {'yours: fired -> cleared':<34} | Prometheus")
    for al in ALERTS:
        x = a["alerts"][al["name"]]
        fmt = lambda iv: ", ".join(f"{rel(s)} -> {rel(e)}" for s, e in iv) or "never"  # noqa: E731
        print(f"{al['name']:<18} | {'> ' + str(al['threshold']) + ' for ' + str(al['for_s']) + 's':<28} | "
              f"{fmt(x['mine']):<34} | {fmt(x['prometheus'])}")
    spike = next(m for m in a["marks"] if m["phase"] == "spike")
    first = {k: min((s for s, _ in v["prometheus"] if s >= spike["t0"]), default=None) for k, v in a["alerts"].items()}
    order = sorted((v - spike["t0"], k) for k, v in first.items() if v is not None and k != "VLLMDown")
    print("\nAfter the spike began, Prometheus paged in this order: " +
          (", ".join(f"{k} (+{d:.0f}s)" for d, k in order) or "nothing"))
    print(f"\nYOUR counter_rate vs Prometheus rate():              median error {a['rate_err']:.1%}")
    print(f"YOUR bucket_quantile vs Prometheus histogram_quantile: median error {a['p99_err']:.1%}")
    tp = [(x, y) for (_, x), (_, y) in zip(a["series"]["TTFTSLOBreach"], a["true_p99"]) if x and y]
    if tp:
        print(f"Histogram p99 vs the TRUE p99 the clients measured:   median error "
              f"{np.median([abs(x - y) / y for x, y in tp]):.1%}, worst {max(abs(x - y) / y for x, y in tp):.0%}")


def chart(a):
    t0 = a["t0"]
    x = lambda ser: [t - t0 for t, _ in ser]  # noqa: E731
    y = lambda ser: [np.nan if v is None else v for _, v in ser]  # noqa: E731
    fig, ax = plt.subplots(5, 1, figsize=(14, 16), sharex=True,
                           gridspec_kw={"height_ratios": [1, 1, 1.3, 1, 1.1]})
    shade = {"spike": "#f4c7c3", "outage": "#d9d9d9"}
    for axis in ax:
        for m in a["marks"]:
            if m["phase"] in shade:
                axis.axvspan(m["t0"] - t0, m["t1"] - t0, color=shade[m["phase"]], alpha=0.5, lw=0)
        axis.grid(alpha=0.3, lw=0.5)
    s = a["series"]
    ax[0].plot(x(s["running"]), y(s["running"]), lw=2, label="running (the batch)")
    ax[0].plot(x(s["waiting"]), y(s["waiting"]), lw=2, label="waiting (the queue)")
    ax[0].set(ylabel="requests", title="Requests running vs waiting")
    ax[1].plot(x(s["kv"]), [v * 100 if v == v else v for v in y(s["kv"])], lw=2, color="C2")
    ax[1].set(ylabel="KV cache used (%)", ylim=(0, 105), title="KV cache usage")
    ax[2].plot(x(a["true_p99"]), y(a["true_p99"]), lw=2, color="k", label="TRUE p99 (load generator)")
    ax[2].plot(x(s["TTFTSLOBreach"]), y(s["TTFTSLOBreach"]), lw=2, color="C3", label="Prometheus histogram_quantile")
    ax[2].plot(x(a["mine_p99"]), y(a["mine_p99"]), lw=1, ls="--", color="C1", label="your bucket_quantile")
    ax[2].axhline(SLO_TTFT_S, color="C3", ls=":", lw=1, label=f"SLO {SLO_TTFT_S} s")
    ax[2].set(ylabel="seconds (log)", yscale="log", title=f"TTFT p99, {W} s window")
    ax[3].plot(x(s["ITLSLOBreach"]), [v * 1000 for v in y(s["ITLSLOBreach"])], lw=2, color="C4", label="ITL p99")
    ax[3].axhline(SLO_ITL_S * 1000, color="C4", ls=":", lw=1, label=f"SLO {SLO_ITL_S * 1000:.0f} ms")
    ax[3].set(ylabel="ms", title="Inter-token latency p99 (Prometheus)")
    names = [al["name"] for al in ALERTS]
    for i, n in enumerate(names):
        for s0, s1 in a["alerts"][n]["prometheus"]:
            ax[4].broken_barh([(s0 - t0, max(s1 - s0, 0.5))], (i - 0.35, 0.3), color="C3")
        for s0, s1 in a["alerts"][n]["mine"]:
            ax[4].broken_barh([(s0 - t0, max(s1 - s0, 0.5))], (i + 0.05, 0.3), color="C0")
    ax[4].set_yticks(range(len(names)), names)
    ax[4].invert_yaxis()
    ax[4].set(xlabel="seconds since the incident started", title="Alerts firing: Prometheus (red, top) vs your "
              "alert_fires (blue, bottom)")
    for axis in ax[:4]:
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=8, loc="upper right")
    for m in a["marks"]:
        ax[0].text((m["t0"] + m["t1"]) / 2 - t0, 1.02, m["phase"], transform=ax[0].get_xaxis_transform(),
                   ha="center", fontsize=9)
    fig.suptitle("Day 12: one incident as Prometheus saw it (Qwen2.5-1.5B, vLLM, KV squeezed to 16k tokens, RTX 3050)",
                 y=0.995)
    fig.tight_layout()
    fig.savefig(HERE / "day12.png", dpi=110)
    print(f"\nsaved {HERE / 'day12.png'}")


def main():
    high_res_timer()
    if not check_mine():
        return
    stack_up()
    write_rules()
    stop_vllm()                                           # in case one is left over from an earlier run
    p = start_vllm()
    try:
        random.seed(0)
        asyncio.run(run_closed(URL, WL, 4, 8))            # warm-up
        time.sleep(W + 2)                                 # let the warm-up fall out of the rate() window
        t0, marks, records = asyncio.run(incident(p))
    finally:
        stop_vllm(p)
    time.sleep(6)                                         # last scrapes + rule evaluations
    a = analyse(t0, marks, records)
    report(a)
    chart(a)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "day12.json").write_text(json.dumps({k: v for k, v in a.items() if k != "grid"}, indent=1))
    print(f"saved {RESULTS / 'day12.json'}")


if __name__ == "__main__":
    main()
