"""Day 8: vLLM vs our own engine. Same model (GPT-2), same GPU, same load generator, same workloads.

  check - your parse_metrics(): reads vLLM's Prometheus /metrics text into {name: value}
  A. Closed loop, 16 users, 96 requests: fixed 256 -> 64 and mixed sizes (Day 6's part A)
  B. Open loop, mixed sizes, Poisson arrivals 4 -> 32 req/s: goodput vs arrival rate
  C. Closed loop, fixed 256 -> 64, 1 -> 128 users: how far does each engine scale?
  Ours = engine/continuous_server.py, batched prefill, budget 4096 (max_batch 16 in A, 64 in B and C).
  vLLM = `vllm serve gpt2` in WSL, defaults (max_num_seqs 256, chunked prefill on, CUDA graphs on).
  -> day8.png, results/day8.json, logs/day8_vllm.log

YOUR PART: parse_metrics() below - marked TODO.

Run (Windows, from vllm/):  python day8.py     (~10 min; starts and stops both servers. Plugged in, Best performance)
"""
import asyncio
import json
import random
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "loadgen"))
sys.path.insert(0, str(ROOT / "engine"))
from day4 import MIXED, WL  # noqa: E402
from loadgen import HEADER, high_res_timer, row, run, run_closed, run_open  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
RESULTS, LOGS = HERE / "results", HERE / "logs"
OURS_URL, VLLM_URL = "http://127.0.0.1:8400", "http://127.0.0.1:8000"
SLO_TTFT_MS, SLO_TPOT_MS = 500, 50
RATES = (4, 8, 12, 16, 24, 32)
USERS = (1, 16, 64, 128)
VLLM_CMD = ("source ~/vllm-env/bin/activate && HF_HUB_OFFLINE=1 exec vllm serve ~/models/gpt2 --port 8000 --served-model-name gpt2 "
            "--gpu-memory-utilization 0.5 --max-model-len 1024 --disable-prefix-caching")


# ---------------------------------------------------------------- YOUR PART: read vLLM's metrics

def parse_metrics(text: str) -> dict[str, float]:
    """TODO: turn Prometheus text (what GET /metrics returns) into {metric name: value}.

      The format, one sample per line:
          # HELP vllm:num_requests_running Number of requests in model execution batches.
          # TYPE vllm:num_requests_running gauge
          vllm:num_requests_running{engine="0",model_name="gpt2"} 12.0
          vllm:kv_cache_usage_perc{engine="0",model_name="gpt2"} 0.034
          process_cpu_seconds_total 41.2

      Rules:
        - skip blank lines and lines starting with "#"
        - the NAME is everything before "{" (or before the space, if there are no labels)
        - the VALUE is the LAST space-separated field, as a float
        - the same name can appear with different labels: ADD them up (e.g. one line per engine)

      Then the sampler below can ask: how many requests is vLLM running right now (its batch size),
      how many are waiting, and how full is its KV cache? Production dashboards are built on exactly these.
    """
    out: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):                # blank lines and # HELP / # TYPE comments
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]       # before the labels (or before the value)
        value = float(line.rsplit(" ", 1)[-1])              # the last field
        out[name] = out.get(name, 0.0) + value              # same name, different labels: add up
    return out


def check_parse() -> bool:
    sample = ('# HELP vllm:num_requests_running Number of requests.\n# TYPE vllm:num_requests_running gauge\n'
              'vllm:num_requests_running{engine="0",model_name="gpt2"} 12.0\n'
              'vllm:num_requests_running{engine="1",model_name="gpt2"} 3.0\n\n'
              'vllm:kv_cache_usage_perc{engine="0",model_name="gpt2"} 0.034\n'
              'process_cpu_seconds_total 41.2\n'
              'vllm:e2e_request_latency_seconds_bucket{le="0.5",model_name="gpt2"} 7.0\n')
    try:
        m = parse_metrics(sample)
    except NotImplementedError as e:
        print(f"parse check:  ❌ {e}")
        return False
    except Exception as e:
        print(f"parse check:  ❌ parse_metrics() crashed: {e!r}")
        return False
    want = {"vllm:num_requests_running": 15.0, "vllm:kv_cache_usage_perc": 0.034, "process_cpu_seconds_total": 41.2,
            "vllm:e2e_request_latency_seconds_bucket": 7.0}
    bad = {k: (m.get(k), v) for k, v in want.items() if m.get(k) is None or abs(m[k] - v) > 1e-9}
    print("parse check: ", "✅ names, labels, comments and summed duplicates all right" if not bad else
          f"❌ got vs expected: {bad}" + (" (comment lines must be skipped)" if any(k.startswith("#") for k in m) else ""))
    return not bad


class MetricsSampler:
    """Polls vLLM's /metrics every 100 ms during a run: mean running (= batch size), peak waiting, peak KV use."""
    def __init__(self, url):
        self.url, self.samples, self._stop = url, [], threading.Event()

    def __enter__(self):
        def loop():
            with httpx.Client() as c:
                while not self._stop.is_set():
                    try:
                        self.samples.append(parse_metrics(c.get(f"{self.url}/metrics", timeout=2).text))
                    except httpx.HTTPError:
                        pass
                    self._stop.wait(0.1)
        self.t = threading.Thread(target=loop, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self.t.join()

    def summary(self) -> dict:
        def get(m, *names):
            return next((m[n] for n in names if n in m), 0.0)
        run_ = [get(m, "vllm:num_requests_running") for m in self.samples]
        busy = [r for r in run_ if r > 0] or [0.0]
        return {"mean_batch": sum(busy) / len(busy),
                "max_waiting": max((get(m, "vllm:num_requests_waiting") for m in self.samples), default=0.0),
                "max_kv_pct": 100 * max((get(m, "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc")
                                         for m in self.samples), default=0.0),
                "preemptions": max((get(m, "vllm:num_preemptions_total", "vllm:num_preemptions") for m in self.samples),
                                   default=0.0)}


# ---------------------------------------------------------------- servers

def wait_health(url, p, name, timeout_s=600):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if p.poll() is not None:
            raise RuntimeError(f"{name} exited during startup (see {LOGS / 'day8_vllm.log'} for vLLM)")
        try:
            if httpx.get(f"{url}/health", timeout=1).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"{name} did not start within {timeout_s} s")


def start_ours():
    p = subprocess.Popen([sys.executable, str(ROOT / "engine" / "continuous_server.py"), "--port", "8400",
                          "--max-batch", "16", "--admit", "batched"])
    wait_health(OURS_URL, p, "our server", 120)
    return p


def start_vllm():
    LOGS.mkdir(exist_ok=True)
    log = open(LOGS / "day8_vllm.log", "w", encoding="utf-8")
    p = subprocess.Popen(["wsl", "-e", "bash", "-lc", VLLM_CMD], stdout=log, stderr=subprocess.STDOUT)
    print("starting vLLM in WSL (first start compiles CUDA graphs: ~1-3 min)...", flush=True)
    wait_health(VLLM_URL, p, "vLLM")
    return p


def stop_vllm(p):
    subprocess.run(["wsl", "-e", "bash", "-lc", "pkill -INT -f '[v]llm serve' ; sleep 4; pkill -9 -f '[v]llm serve' ; true"],
                   capture_output=True)
    p.terminate()


def vllm_startup_facts() -> dict:
    text = (LOGS / "day8_vllm.log").read_text(encoding="utf-8", errors="replace")
    facts = {}
    for key, pat in (("kv_cache_tokens", r"KV cache size:\s*([\d,]+)\s*tokens"),
                     ("max_concurrency", r"Maximum concurrency for [\d,]+ tokens per request:\s*([\d.]+)x"),
                     ("version", r"LLM engine \(v([\w.+-]+)\)")):
        m = re.search(pat, text)
        if m:
            facts[key] = m.group(1)
    return facts


# ---------------------------------------------------------------- benchmark

def bench(url, coro, vllm):
    if vllm:
        with MetricsSampler(url) as s:
            recs = asyncio.run(coro)
        st = s.summary()
    else:
        httpx.post(f"{url}/stats/reset")
        recs = asyncio.run(coro)
        st = httpx.get(f"{url}/stats").json()
    return {"server": st, **run(recs, SLO_TTFT_MS, SLO_TPOT_MS)}


def suite(url, vllm, label):
    out = {"A": {}, "B": [], "C": []}
    print("\n" + "=" * 118 + f"\n{label}\n" + "=" * 118)
    print(HEADER + " | batch")
    if not vllm:
        httpx.post(f"{url}/config", json={"max_batch": 16})
    for name, wl in (("fixed", WL), ("mixed", MIXED)):
        random.seed(0)
        r = bench(url, run_closed(url, wl, 16, 96), vllm)
        print(row(f"A {name}", r) + f" | {r['server']['mean_batch']:>5.1f}")
        out["A"][name] = r
    if not vllm:
        httpx.post(f"{url}/config", json={"max_batch": 64})
    for rate in RATES:
        random.seed(rate)
        r = bench(url, run_open(url, MIXED, rate, max(40, 6 * rate), seed=rate), vllm)
        print(row(f"B R={rate}", r) + f" | {r['server']['mean_batch']:>5.1f}")
        out["B"].append({"rate": rate, **r})
    for c in USERS:
        r = bench(url, run_closed(url, WL, c, max(32, 3 * c)), vllm)
        print(row(f"C C={c}", r) + f" | {r['server']['mean_batch']:>5.1f}")
        out["C"].append({"users": c, **r})
    return out


def compare(ours, vl):
    print("\n" + "=" * 118 + "\nSIDE BY SIDE (vLLM / ours)\n")
    print(f"{'':>14} | {'req/s ours':>10} {'vLLM':>7} {'x':>5} | {'TTFT p50':>8} {'vLLM':>7} | {'TPOT p50':>8} {'vLLM':>6} | "
          f"{'ITL p99':>7} {'vLLM':>6}")

    def line(lab, a, b):
        print(f"{lab:>14} | {a['req_per_s']:>10.2f} {b['req_per_s']:>7.2f} {b['req_per_s'] / a['req_per_s']:>4.1f}x | "
              f"{a['ttft_ms']['p50']:>8.0f} {b['ttft_ms']['p50']:>7.0f} | {a['tpot_ms']['p50']:>8.1f} "
              f"{b['tpot_ms']['p50']:>6.1f} | {a['itl_ms']['p99']:>7.1f} {b['itl_ms']['p99']:>6.1f}")
    for k in ("fixed", "mixed"):
        line(f"A {k}", ours["A"][k], vl["A"][k])
    for a, b in zip(ours["B"], vl["B"]):
        line(f"B R={a['rate']}", a, b)
    for a, b in zip(ours["C"], vl["C"]):
        line(f"C C={a['users']}", a, b)


def chart(ours, vl, facts):
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    x = range(2)
    for i, (lab, d, col) in enumerate((("ours", ours, "C0"), ("vLLM", vl, "C2"))):
        ax[0].bar([j + (i - 0.5) * 0.38 for j in x], [d["A"][w]["req_per_s"] for w in ("fixed", "mixed")], 0.38,
                  color=col, label=lab)
    ax[0].set_xticks(list(x))
    ax[0].set_xticklabels(["fixed 256 -> 64", "mixed sizes"])
    ax[0].set(title="A. 16 users: throughput", ylabel="req/s")
    ax[0].legend()
    for lab, d, col in (("ours", ours, "C0"), ("vLLM", vl, "C2")):
        ax[1].plot(RATES, [r["goodput_req_per_s"] for r in d["B"]], "o-", color=col, label=lab)
        ax[2].plot(USERS, [r["output_tok_per_s"] for r in d["C"]], "o-", color=col, label=lab)
    ax[1].plot(RATES, RATES, ":", color="k", lw=0.8, label="perfect")
    ax[1].set(title="B. Open loop, mixed: goodput", xlabel="arrival rate (req/s)", ylabel="goodput (req/s)")
    ax[1].legend()
    ax[2].set(title="C. Fixed 256 -> 64: tokens/s vs users", xlabel="users (closed loop)", ylabel="output tokens/s",
              xscale="log", xticks=USERS, xticklabels=[str(u) for u in USERS])
    ax[2].legend()
    fig.suptitle(f"Day 8: vLLM {facts.get('version', '')} vs our engine (GPT-2, RTX 3050)")
    fig.tight_layout()
    fig.savefig(HERE / "day8.png", dpi=120)
    print(f"\nsaved {HERE / 'day8.png'}")


def main():
    high_res_timer()
    if not check_parse():
        return
    p = start_ours()
    try:
        ours = suite(OURS_URL, False, "OURS: engine/continuous_server.py, batched prefill")
    finally:
        p.terminate()
    time.sleep(2)
    p = start_vllm()
    try:
        facts = vllm_startup_facts()
        print(f"vLLM {facts.get('version', '?')}: KV cache {facts.get('kv_cache_tokens', '?')} tokens, "
              f"max concurrency at 1,024 tokens/request: {facts.get('max_concurrency', '?')}x")
        vl = suite(VLLM_URL, True, "vLLM: vllm serve gpt2 (defaults)")
    finally:
        stop_vllm(p)
    compare(ours, vl)
    chart(ours, vl, facts)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "day8.json").write_text(json.dumps({"vllm_facts": facts, "ours": ours, "vllm": vl}, indent=1))
    print(f"saved {RESULTS / 'day8.json'}")


if __name__ == "__main__":
    main()
