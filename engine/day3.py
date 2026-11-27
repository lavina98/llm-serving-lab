"""Day 3: benchmark the naive server (real GPT-2, one request at a time) with the Day 2 load generator.

  checks  - does stream_completion() stream correctly, keep the event loop free, and serve one request at a time?
  A. One user     - TTFT / TPOT over HTTP vs Day 1's in-process numbers: what does the server add?
  B. Closed loop  - 1 -> 16 users: latency, throughput, and what nvidia-smi says about GPU utilization
  C. Open loop    - Poisson arrivals at 33% -> 108% of the capacity measured in A
  D. Chart        -> day3.png, results/day3.json, compared with Day 2's mock

Same workload as Day 2: 256-token prompt -> 64 output tokens; SLO TTFT <= 500 ms, TPOT <= 50 ms.

YOUR PART: stream_completion() in naive_server.py - marked TODO.

Run:  python day3.py      (~4 min; starts and stops the server itself. Plugged in, Best performance mode)
"""
import asyncio
import json
import math
import statistics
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
sys.path.insert(0, str(HERE.parent / "loadgen"))
from loadgen import Workload, HEADER, high_res_timer, new_client, row, run, run_closed, run_open, send_request  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
RESULTS = HERE / "results"
SERVER = HERE / "naive_server.py"
PORT = 8200
URL = f"http://127.0.0.1:{PORT}"

WL = Workload(prompt_len=256, max_tokens=64)
SLO_TTFT_MS, SLO_TPOT_MS = 500, 50
CONCURRENCY = (1, 2, 4, 8, 16)
LOADS = (0.33, 0.65, 0.82, 0.92, 0.98, 1.08)        # open-loop rates as a fraction of capacity (same as Day 2)

DAY1 = HERE / "results" / "day1.json"
DAY2 = HERE.parent / "loadgen" / "results" / "day2.json"


# ---------------------------------------------------------------- the server

def start_server() -> subprocess.Popen:
    p = subprocess.Popen([sys.executable, str(SERVER), "--port", str(PORT)])
    for _ in range(600):                                  # loading GPT-2 + warm-up takes ~10-30 s
        if p.poll() is not None:
            raise RuntimeError("the server exited during startup: see its error above")
        try:
            if httpx.get(f"{URL}/health", timeout=1).status_code == 200:
                return p
        except httpx.HTTPError:
            time.sleep(0.1)
    p.kill()
    raise RuntimeError("the server did not start within 60 s")


class GpuSampler:
    """Polls nvidia-smi every 100 ms while a benchmark runs: GPU utilization (%) and memory used (MiB)."""

    def __enter__(self):
        self.samples = []
        self.p = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                   "--format=csv,noheader,nounits", "-lms", "100"],
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.t = threading.Thread(target=self._read, daemon=True)
        self.t.start()
        return self

    def _read(self):
        for line in self.p.stdout:
            try:
                util, mem = (float(x) for x in line.split(","))
            except ValueError:
                continue
            self.samples.append((util, mem))

    def __exit__(self, *exc):
        self.p.terminate()
        self.t.join(timeout=2)

    @property
    def util(self) -> float:
        return statistics.mean(u for u, _ in self.samples) if self.samples else math.nan

    @property
    def mem(self) -> float:
        return max(m for _, m in self.samples) if self.samples else math.nan


# ---------------------------------------------------------------- checks of YOUR PART

async def _checks():
    async with new_client() as client:
        one = await send_request(client, URL, Workload(prompt_len=16, max_tokens=16))
        # a long request (~2 s), then /health and a short request while it streams
        long = asyncio.create_task(send_request(client, URL, Workload(prompt_len=16, max_tokens=400)))
        await asyncio.sleep(0.3)
        async def health():
            t = time.perf_counter()
            await client.get(f"{URL}/health")
            return (time.perf_counter() - t) * 1000
        health_ms, short = await asyncio.gather(health(), send_request(client, URL, Workload(prompt_len=16, max_tokens=16)))
        long = await long
    return one, long, short, health_ms


def check_server() -> bool:
    one, long, short, health_ms = asyncio.run(_checks())
    ok1 = one["ok"] and one["n_tokens"] == 16
    print("streaming check:      ", "✅ 16 tokens streamed, then [DONE]" if ok1 else
          f"❌ {one.get('error') or str(one['n_tokens']) + ' tokens, expected 16'} (server errors, e.g. a TODO, print above)")
    ok2 = health_ms < 50
    print("event-loop check:     ", f"✅ /health answered in {health_ms:.0f} ms while a request was streaming" if ok2 else
          f"❌ /health took {health_ms:.0f} ms while a request was streaming: the GPU work is running ON the event "
          f"loop. Run next(gen) with asyncio.to_thread")
    ok3 = long["ok"] and short["ok"] and short["ttft_ms"] > 1000
    print("one-at-a-time check:  ", f"✅ a request sent mid-stream waited {short.get('ttft_ms', 0):,.0f} ms for its turn" if ok3 else
          f"❌ a request sent while another was streaming started after {short.get('ttft_ms', 0):.0f} ms: "
          f"it didn't wait for the lock. Wrap the GPU work in `async with engine.gpu:`")
    return ok1 and ok2 and ok3


# ---------------------------------------------------------------- A. one user

def part_a():
    print("=" * 110, "\nA. ONE USER over HTTP (10 requests, 256 -> 64 tokens). What does the server add to Day 1's numbers?\n")
    s = run(asyncio.run(run_closed(URL, WL, 1, 10)), SLO_TTFT_MS, SLO_TPOT_MS)
    d1 = json.loads(DAY1.read_text())["A"] if DAY1.exists() else {"ttft_ms": math.nan, "tpot_ms": math.nan}
    print(f"  TTFT p50: {s['ttft_ms']['p50']:6.2f} ms over HTTP | {d1['ttft_ms']:6.2f} ms in-process (Day 1) "
          f"| the load generator alone adds ~4.5 ms (Day 2)")
    print(f"  TPOT p50: {s['tpot_ms']['p50']:6.2f} ms over HTTP | {d1['tpot_ms']:6.2f} ms in-process (Day 1)")
    print(f"  E2E  p50: {s['e2e_ms']['p50']:6.1f} ms -> capacity = 1000 / E2E = {1000 / s['e2e_ms']['p50']:.2f} req/s "
          f"(the mock's was 3.06)")
    return s


# ---------------------------------------------------------------- B. closed loop

def part_b(mock):
    print("\n" + "=" * 110, "\nB. CLOSED LOOP: C users, 32 requests per level. nvidia-smi sampled every 100 ms\n")
    print(HEADER + " | GPU util | mock TTFT p50")
    rows = []
    for i, c in enumerate(CONCURRENCY):
        with GpuSampler() as gpu:
            s = run(asyncio.run(run_closed(URL, WL, c, 32)), SLO_TTFT_MS, SLO_TPOT_MS)
        m = mock["B"][i]["ttft_ms"]["p50"] if mock else math.nan
        print(row(f"C={c}", s) + f" | {gpu.util:>7.0f}% | {m:>10,.0f} ms")
        rows.append({"concurrency": c, "gpu_util_pct": gpu.util, "gpu_mem_mib": gpu.mem, **s})
    print("\nGPU util = the share of time ANY kernel was running, not how much of the GPU the kernels used.")
    return rows


# ---------------------------------------------------------------- C. open loop

def part_c(capacity, mock):
    print("\n" + "=" * 110, f"\nC. OPEN LOOP: Poisson arrivals, 40 requests per rate. Capacity (from A) = {capacity:.2f} req/s\n")
    print(HEADER + " | load | mock goodput")
    rows = []
    for i, load in enumerate(LOADS):
        r = round(load * capacity, 2)
        s = run(asyncio.run(run_open(URL, WL, r, 40, seed=0)), SLO_TTFT_MS, SLO_TPOT_MS)
        m = mock["C"][i]["goodput_req_per_s"] if mock else math.nan
        print(row(f"R={r:g}", s) + f" | {load:>4.0%} | {m:>12.2f}")
        rows.append({"rate": r, "utilization": load, **s})
    return rows


# ---------------------------------------------------------------- D. chart

def chart(b, c, mock):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))

    x = [r["concurrency"] for r in b]
    ax[0].plot(x, [r["ttft_ms"]["p50"] for r in b], "o-", label="naive server: TTFT p50")
    ax[0].plot(x, [r["tpot_ms"]["p50"] for r in b], "s-", label="naive server: TPOT p50")
    if mock:
        ax[0].plot(x, [r["ttft_ms"]["p50"] for r in mock["B"]], "o:", color="gray", label="Day 2 mock: TTFT p50")
    ax[0].set(title="B. Closed loop: latency vs users", xlabel="concurrent users (C)", ylabel="ms", xscale="log", yscale="log", xticks=x)
    ax[0].set_xticklabels([str(v) for v in x])
    ax[0].legend()

    x = [r["utilization"] * 100 for r in c]
    ax[1].plot(x, [r["req_per_s"] for r in c], "o-", label="naive: throughput")
    ax[1].plot(x, [r["goodput_req_per_s"] for r in c], "s-", label="naive: goodput")
    if mock:
        ax[1].plot(x, [r["req_per_s"] for r in mock["C"]], "o:", color="gray", label="mock: throughput")
        ax[1].plot(x, [r["goodput_req_per_s"] for r in mock["C"]], "s:", color="silver", label="mock: goodput")
    ax[1].set(title="C. Open loop: throughput vs goodput", xlabel="arrival rate (% of capacity)", ylabel="req/s", ylim=(0, None))
    ax[1].legend()

    x = [str(r["concurrency"]) for r in b]
    ax[2].bar(x, [r["gpu_util_pct"] for r in b], color="C2")
    for i, r in enumerate(b):
        ax[2].text(i, r["gpu_util_pct"] + 1, f"{r['output_tok_per_s']:.0f} tok/s", ha="center", fontsize=9)
    ax[2].set(title="B. nvidia-smi GPU utilization (label: server tokens/s)", xlabel="concurrent users (C)", ylabel="%", ylim=(0, 110))

    fig.suptitle("Day 3: naive server (real GPT-2 on the RTX 3050, one request at a time; 256 → 64 tokens)")
    fig.tight_layout()
    fig.savefig(HERE / "day3.png", dpi=120)
    print(f"\nsaved {HERE / 'day3.png'}")


def main():
    high_res_timer()
    mock = json.loads(DAY2.read_text()) if DAY2.exists() else None
    server = start_server()
    try:
        if not check_server():
            return
        a = part_a()
        capacity = 1000 / a["e2e_ms"]["p50"]
        b, c = part_b(mock), part_c(capacity, mock)
    finally:
        server.terminate()
    chart(b, c, mock)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "day3.json").write_text(json.dumps(
        {"workload": WL.__dict__, "slo": {"ttft_ms": SLO_TTFT_MS, "tpot_ms": SLO_TPOT_MS}, "capacity_req_s": capacity,
         "A": a, "B": b, "C": c}, indent=1))
    print(f"saved {RESULTS / 'day3.json'}")


if __name__ == "__main__":
    main()
