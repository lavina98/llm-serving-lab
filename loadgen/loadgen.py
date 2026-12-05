"""Load generator for LLM servers that speak the OpenAI streaming completions API (POST /v1/completions, stream=true).

Used all month: on the mock server (Day 2), our own servers (Days 3-6), vLLM (Week 2), Triton (Week 3).

Two ways to send load - they answer different questions:
  CLOSED loop  (--concurrency C): C virtual users. Each sends its next request as soon as its last one finishes.
               A slow server slows the senders down too, so the server can never be overloaded.
               Answers: "with C users at once, what latency does each one see?"
  OPEN loop    (--rate R): requests arrive at random times, R per second on average, whether or not the server
               has kept up - like real traffic from many independent users (a Poisson process).
               Answers: "at R requests/s, does the server keep up?" Past capacity the queue grows without limit.

YOUR PART: poisson_gaps() here, and summarize() in metrics.py.

CLI:
  python loadgen.py --url http://127.0.0.1:8100 --concurrency 1,4,16 --n 32
  python loadgen.py --url http://127.0.0.1:8100 --rate 1,2,3 --n 40 --out results/run.json
"""
import argparse
import asyncio
import json
import random
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import httpx 

sys.path.insert(0, str(Path(__file__).parent))
from metrics import request_metrics, summarize  # noqa: E402


# ---------------------------------------------------------------- YOUR PART

def poisson_gaps(rate: float, n: int, rng: random.Random) -> list[float]:
    """TODO: n random gaps (seconds) between request arrivals, `rate` requests per second on average.

      Real users act independently, so arrivals aren't evenly spaced: sometimes 3 arrive at once, sometimes
      nobody for a while. Th e standard model is a Poisson process. Its gaps follow an EXPONENTIAL distribution
      with mean 1 / rate. rng.expovariate(rate) draws one such gap.

      Example: rate = 2 req/s -> gaps like [0.12, 0.81, 0.33, 0.05, 0.94, ...], mean ~0.5 s
      Use rng (not the global `random`), so a run can be repeated with the same seed.
    """
    result =[]
    for i in range(n):
        result.append(rng.expovariate(rate))

    return result


# ---------------------------------------------------------------- client (boilerplate)

@dataclass
class Workload:
    prompt_len: int = 256       # prompt tokens per request
    max_tokens: int = 64        # output tokens per request (ignore_eos: always exactly this many)
    model: str = "gpt2"         # vLLM checks this name; our own servers ignore it
    prompt_len_mix: tuple = ()  # Day 4+: if set, each request picks its prompt length at random from these
    max_tokens_mix: tuple = ()  # Day 4+: same for output length (seed with random.seed() for repeatable runs)

    def sample(self) -> tuple[int, int]:
        return (random.choice(self.prompt_len_mix) if self.prompt_len_mix else self.prompt_len,
                random.choice(self.max_tokens_mix) if self.max_tokens_mix else self.max_tokens)


def high_res_timer():
    """Windows rounds sleeps up to ~16 ms by default; the open loop's arrival times need 1 ms timers."""
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.winmm.timeBeginPeriod(1)


def make_prompt(n_tokens: int) -> str:
    # "hello hello hello ..." is 1 token per word in GPT-2 (and most tokenizers), so length is easy to control.
    return " ".join(["hello"] * n_tokens)


async def send_request(client: httpx.AsyncClient, url: str, wl: Workload) -> dict:
    """Send one streaming request; record the time each token arrives. Never raises: errors become records."""
    prompt_len, max_tokens = wl.sample()
    payload = {"model": wl.model, "prompt": make_prompt(prompt_len), "max_tokens": max_tokens,
               "stream": True, "temperature": 0, "ignore_eos": True}
    t_send = time.perf_counter()
    times = []
    try:
        async with client.stream("POST", f"{url}/v1/completions", json=payload) as r:
            if r.status_code != 200:
                body = (await r.aread()).decode(errors="replace")[:200]
                return {"ok": False, "t_send": t_send, "error": f"HTTP {r.status_code}: {body}"}
            async for line in r.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[len("data: "):].strip()
                if data == "[DONE]":
                    break
                if json.loads(data)["choices"][0].get("text"):
                    times.append(time.perf_counter())        # one streamed chunk = one token
    except (httpx.HTTPError, json.JSONDecodeError, KeyError, IndexError) as e:   # KeyError: an {"error": ...} chunk (server died mid-stream)
        return {"ok": False, "t_send": t_send, "error": repr(e)}
    if not times:
        return {"ok": False, "t_send": t_send, "error": "no tokens received"}
    return {"ok": True, "t_send": t_send, "t_done": times[-1], **request_metrics(t_send, times)}


def new_client() -> httpx.AsyncClient:
    # no timeout (requests can queue for a long time); no connection limit (or the CLIENT becomes the bottleneck)
    return httpx.AsyncClient(timeout=None, limits=httpx.Limits(max_connections=None, max_keepalive_connections=None))


def run_duration(records: list[dict]) -> float:
    """First request sent -> last request finished, in seconds."""
    done = [r["t_done"] for r in records if r["ok"]]
    return (max(done) - min(r["t_send"] for r in records)) if done else float("nan")


async def run_closed(url: str, wl: Workload, concurrency: int, n: int) -> list[dict]:
    """CLOSED loop: `concurrency` users share n requests; each user sends its next one when the last finishes."""
    records = []
    todo = iter(range(n))                     # shared: each user takes the next request number
    async with new_client() as client:
        async def user():
            for _ in todo:
                records.append(await send_request(client, url, wl))
        await asyncio.gather(*(user() for _ in range(concurrency)))
    return records


async def run_open(url: str, wl: Workload, rate: float, n: int, seed: int = 0) -> list[dict]:
    """OPEN loop: n requests arrive at Poisson times, `rate` per second on average, no matter how the server copes."""
    gaps = poisson_gaps(rate, n, random.Random(seed))
    assert len(gaps) == n, f"poisson_gaps returned {len(gaps)} gaps, expected {n}"
    tasks = []
    async with new_client() as client:
        t_next = time.perf_counter()
        for g in gaps:
            t_next += g
            await asyncio.sleep(max(0.0, t_next - time.perf_counter()))
            tasks.append(asyncio.create_task(send_request(client, url, wl)))   # fire and don't wait
        return list(await asyncio.gather(*tasks))


def run(records: list[dict], slo_ttft_ms: float, slo_tpot_ms: float) -> dict:
    return summarize(records, run_duration(records), slo_ttft_ms, slo_tpot_ms)


# ---------------------------------------------------------------- printing

HEADER = (f"{'load':>9} | {'req/s':>5} | {'tok/s':>6} | {'TTFT p50':>8} {'p99':>7} | {'TPOT p50':>8} {'p99':>6} | "
          f"{'ITL p99':>7} | {'E2E p50':>7} | {'SLO met':>7} | {'goodput':>7}")


def row(label: str, s: dict) -> str:
    return (f"{label:>9} | {s['req_per_s']:>5.2f} | {s['output_tok_per_s']:>6.0f} | "
            f"{s['ttft_ms']['p50']:>8.0f} {s['ttft_ms']['p99']:>7.0f} | {s['tpot_ms']['p50']:>8.1f} {s['tpot_ms']['p99']:>6.1f} | "
            f"{s['itl_ms']['p99']:>7.1f} | {s['e2e_ms']['p50']:>7.0f} | {s['slo_attainment']:>7.0%} | {s['goodput_req_per_s']:>7.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8100")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--concurrency", help="closed loop, comma-separated levels, e.g. 1,4,16")
    g.add_argument("--rate", help="open loop, comma-separated req/s, e.g. 1,2,3")
    ap.add_argument("--n", type=int, default=32, help="requests per level")
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--slo-ttft-ms", type=float, default=500)
    ap.add_argument("--slo-tpot-ms", type=float, default=50)
    ap.add_argument("--out", help="save the summaries as JSON")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    high_res_timer()

    wl = Workload(a.prompt_len, a.max_tokens, a.model)
    mode = "concurrency" if a.concurrency else "rate"
    levels = [float(x) for x in (a.concurrency or a.rate).split(",")]
    print(f"{mode} sweep on {a.url} | {wl} | n={a.n} | SLO: TTFT <= {a.slo_ttft_ms:.0f} ms, TPOT <= {a.slo_tpot_ms:.0f} ms\n")
    print(HEADER)
    out = []
    for lv in levels:
        coro = run_closed(a.url, wl, int(lv), a.n) if mode == "concurrency" else run_open(a.url, wl, lv, a.n)
        recs = asyncio.run(coro)
        s = run(recs, a.slo_ttft_ms, a.slo_tpot_ms)
        print(row(f"{'C' if mode == 'concurrency' else 'R'}={lv:g}", s))
        failed = [r["error"] for r in recs if not r["ok"]]
        if failed:
            print(f"          {len(failed)} failed, e.g. {failed[0]}")
        out.append({mode: lv, **s})
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"workload": asdict(wl), "mode": mode, "levels": out}, indent=1))
        print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
