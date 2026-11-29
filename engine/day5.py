"""Day 5: continuous batching - does deciding the batch at every step fix Day 4's two problems?

  checks - your scheduler(), in-process (fp32, no HTTP):
             answers   requests joining and leaving mid-batch get exactly the tokens they get alone
             join      a request arriving while a long one runs starts within ~one step, not after it
             leave     a finished request's slot is freed at once (the batch shrinks while others keep going)
             max_batch never more than max_batch running; the rest wait their turn and all finish
             idle      no busy-waiting: an idle scheduler uses ~no CPU
  A. Mixed sizes - Day 4's worst case (16 users, prompts 32-512, outputs 16-256): continuous vs static
  B. Closed loop - 8 and 16 users, 256 -> 64 (Day 4's C=8 split into two groups taking turns)
  C. Trace       - batch size and step time over time during A's mixed run
  -> day5.png, results/day5.json.   Day 6 does the full benchmark (open loop, max_batch, prefill stalls).

YOUR PART: scheduler() in continuous_server.py - marked TODO.

Run:  python day5.py      (~2 min; starts and stops the server itself. Plugged in, Best performance mode)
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
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "loadgen"))
import continuous_server as cs  # noqa: E402
from anatomy import DEV, generate_stream, load, prompt_ids  # noqa: E402
from day4 import MIXED, WL, by_length  # noqa: E402
from loadgen import HEADER, high_res_timer, row, run, run_closed  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
RESULTS = HERE / "results"
SERVER = HERE / "continuous_server.py"
PORT = 8400
URL = f"http://127.0.0.1:{PORT}"
MAX_BATCH = 16
SLO_TTFT_MS, SLO_TPOT_MS = 500, 50
DAY4 = RESULTS / "day4.json"


# ---------------------------------------------------------------- checks of YOUR PART (in-process)

async def _serve(engine, specs, settle_s=0.0):
    """Run your scheduler; submit requests at the given times. specs: [(at_s, prompt_len, max_tokens)]."""
    engine.queue = asyncio.Queue()
    task = asyncio.create_task(cs.scheduler(engine))
    reqs, t0 = [], time.perf_counter()
    try:
        for at, T, n in specs:
            await asyncio.sleep(max(0.0, t0 + at - time.perf_counter()))
            r = cs.Req(prompt_ids(engine.tok, T)[0].tolist(), n)
            reqs.append(r)
            engine.queue.put_nowait(r)
        deadline = time.perf_counter() + 60
        while not all(r.done for r in reqs):
            if task.done():
                task.result()                                    # re-raise the scheduler's error
                raise RuntimeError("scheduler() returned while requests were still running")
            if time.perf_counter() > deadline:
                raise TimeoutError(f"only {sum(r.done for r in reqs)} of {len(reqs)} requests finished in 60 s")
            await asyncio.sleep(0.005)
        cpu0, n_trace = time.process_time(), len(engine.batch.trace)
        await asyncio.sleep(settle_s)                            # idle: nothing should happen
        idle_cpu = time.process_time() - cpu0
        idle_steps = len(engine.batch.trace) - n_trace
    finally:
        task.cancel()
    return reqs, idle_cpu, idle_steps


def checks() -> bool:
    # fp32: in bf16, padding changes rounding and greedy picks can flip after ~10 tokens even when the code is right
    model, tok = load()
    model = model.float()
    ok = True

    def run_case(max_batch, specs, settle_s=0.0):
        engine = cs.Engine(max_batch, model, tok)
        try:
            reqs, cpu, steps = asyncio.run(_serve(engine, specs, settle_s))
        except NotImplementedError as e:
            print(f"scheduler checks:   ❌ {e}")
            return None
        except Exception as e:
            print(f"scheduler checks:   ❌ the scheduler crashed or hung: {e!r}")
            return None
        return engine, reqs, cpu, steps

    # answers: 7 requests, joining at different times, prompts shorter AND longer than the running batch
    specs = [(0.0, 100, 40), (0.1, 20, 30), (0.15, 300, 10), (0.2, 5, 1), (0.25, 50, 60), (0.3, 64, 20), (0.35, 128, 25)]
    res = run_case(4, specs, settle_s=0.3)
    if res is None:
        return False
    engine, reqs, idle_cpu, idle_steps = res
    wrong = []
    for (_, T, n), r in zip(specs, reqs):
        alone = list(generate_stream(model, torch.tensor([r.ids], device=DEV), n))
        if r.tokens != alone:
            wrong.append(f"{T}-token prompt: got {len(r.tokens)} tokens, " +
                         (f"first difference at token {next((i for i, (a, b) in enumerate(zip(alone, r.tokens)) if a != b), len(r.tokens))}"))
    good = not wrong
    print("answers check:      ", "✅ 7 requests joining and leaving mid-batch got exactly the tokens they get alone" if good
          else f"❌ {'; '.join(wrong)} (every token from admit() and step() must go to the right request: toks[i] -> batch.reqs[i])")
    ok &= good

    peak = max(b for _, b, _, _ in engine.batch.trace)
    good = peak <= 4
    print("max_batch check:    ", f"✅ never more than max_batch (4) running, and all 7 finished" if good
          else f"❌ {peak} requests ran at once with max_batch 4")
    ok &= good

    good = idle_steps == 0 and idle_cpu < 0.1
    print("idle check:         ", f"✅ idle for 0.3 s: {idle_steps} GPU calls, {idle_cpu * 1000:.0f} ms of CPU" if good
          else f"❌ while idle: {idle_steps} GPU calls and {idle_cpu * 1000:.0f} ms of CPU in 0.3 s. When nothing is "
               f"running, `await engine.queue.get()` (it sleeps until a request arrives) instead of looping")
    ok &= good

    # join + leave: a long request, then a short one arrives mid-way
    res = run_case(4, [(0.0, 256, 200), (0.4, 256, 16)])
    if res is None:
        return False
    engine, (long, short), _, _ = res
    ttft = (short.times[0] - short.t_arrival) * 1000
    good = ttft < 100 and short.times[-1] < long.times[-1]
    print("join check:         ", f"✅ a request arriving mid-batch got its first token after {ttft:.0f} ms "
          f"(static batching: wait for the 200-token request to finish)" if good
          else f"❌ a request arriving mid-batch waited {ttft:.0f} ms for its first token. Admit waiting requests "
               f"between EVERY step, not only when the batch is empty")
    ok &= good
    sizes = [b for _, b, _, k in engine.batch.trace if k == "decode"]
    shrank = any(sizes[i] == 2 and sizes[i + 1] == 1 for i in range(len(sizes) - 1))
    good = shrank and sizes[-1] == 1
    print("leave check:        ", "✅ the short request left as soon as it finished; the long one kept going alone" if good
          else "❌ the batch never went 2 -> 1 while the long request ran. Remove finished requests after every step")
    ok &= good
    del model
    torch.cuda.empty_cache()
    return ok


# ---------------------------------------------------------------- the server

def start_server() -> subprocess.Popen:
    p = subprocess.Popen([sys.executable, str(SERVER), "--port", str(PORT), "--max-batch", str(MAX_BATCH)])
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


def bench(coro):
    httpx.post(f"{URL}/stats/reset")
    recs = asyncio.run(coro)
    return run(recs, SLO_TTFT_MS, SLO_TPOT_MS), httpx.get(f"{URL}/stats").json(), recs


# ---------------------------------------------------------------- A. mixed sizes

def part_a(day4):
    print("=" * 110, "\nA. MIXED SIZES: 16 users, 96 requests, prompts {32, 256, 512} x outputs {16, 64, 256}. "
          "Continuous vs Day 4 static\n")
    print(HEADER + " | batch")
    out = {}
    for name, wl in (("fixed", WL), ("mixed", MIXED)):
        random.seed(0)
        s, st, recs = bench(run_closed(URL, wl, 16, 96))
        print(row(f"{name}", s) + f" | {st['mean_batch']:>5.1f}")
        if day4:
            d = day4["D"][name]
            print(row(f"Day4 {name}", d) + f" | {d['server']['mean_batch']:>5.1f}")
        out[name] = {"server": st, "by_length": by_length(recs), **s}
        if name == "mixed":
            out["trace"] = httpx.get(f"{URL}/trace").json()
    print("\n  mixed, by output length:      continuous            Day 4 static")
    print(f"  {'output tokens':>13} | {'TTFT p50':>9} {'E2E p50':>9} | {'TTFT p50':>9} {'E2E p50':>9}")
    for n, g in out["mixed"]["by_length"].items():
        d = day4["D"]["mixed"]["by_length"].get(str(n)) if day4 else None
        old = f"{d['ttft_p50']:>9,.0f} {d['e2e_p50']:>9,.0f}" if d else ""
        print(f"  {n:>13} | {g['ttft_p50']:>9,.0f} {g['e2e_p50']:>9,.0f} | {old}")
    return out


# ---------------------------------------------------------------- B. closed loop

def part_b(day4):
    print("\n" + "=" * 110, "\nB. CLOSED LOOP: 256 -> 64 tokens. Day 4's C=8 split into two groups taking turns\n")
    print(HEADER + " | batch")
    rows = []
    for c in (8, 16):
        s, st, _ = bench(run_closed(URL, WL, c, 4 * c))
        print(row(f"C={c}", s) + f" | {st['mean_batch']:>5.1f}")
        if day4:
            d = next(r for r in day4["B"] if r["concurrency"] == c)
            print(row(f"Day4 C={c}", d) + f" | {d['server']['mean_batch']:>5.1f}   (Day 4 B ran in the slow power state)")
        rows.append({"concurrency": c, "server": st, **s})
    return rows


# ---------------------------------------------------------------- C. chart

def chart(a, day4):
    fig, ax = plt.subplots(1, 2, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1, 2]})

    lens = list(a["mixed"]["by_length"].keys())
    x = range(len(lens))
    ax[0].bar([i - 0.2 for i in x], [a["mixed"]["by_length"][n]["ttft_p50"] for n in lens], 0.4, label="continuous")
    if day4:
        ax[0].bar([i + 0.2 for i in x], [day4["D"]["mixed"]["by_length"][str(n)]["ttft_p50"] for n in lens], 0.4,
                  color="gray", label="Day 4 static")
    ax[0].set(title="A. Mixed sizes: TTFT p50 by output length", xlabel="output tokens", ylabel="ms", yscale="log")
    ax[0].set_xticks(list(x))
    ax[0].set_xticklabels([str(n) for n in lens])
    ax[0].legend()

    tr = a["trace"]
    dec = [(t, b) for t, b, ms, k in tr if k == "decode"]
    pre = [(t, b) for t, b, ms, k in tr if k == "prefill"]
    ax[1].step([t for t, _ in dec], [b for _, b in dec], where="post", lw=0.8, label="running requests (each decode step)")
    ax[1].plot([t for t, _ in pre], [b for _, b in pre], "|", color="C3", ms=8, label="a request joins (prefill)")
    ax[1].set(title="C. Batch size over time, mixed run (continuous)", xlabel="seconds", ylabel="requests in the batch",
              ylim=(0, MAX_BATCH + 1))
    ax[1].legend(loc="lower right")

    fig.suptitle(f"Day 5: continuous batching (GPT-2 on the RTX 3050, max_batch {MAX_BATCH}, 16 users)")
    fig.tight_layout()
    fig.savefig(HERE / "day5.png", dpi=120)
    print(f"\nsaved {HERE / 'day5.png'}")


def main():
    high_res_timer()
    if not checks():
        return
    day4 = json.loads(DAY4.read_text()) if DAY4.exists() else None
    server = start_server()
    try:
        a, b = part_a(day4), part_b(day4)
    finally:
        server.terminate()
    chart(a, day4)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "day5.json").write_text(json.dumps({"max_batch": MAX_BATCH, "A": a, "B": b}, indent=1, default=str))
    print(f"saved {RESULTS / 'day5.json'}")


if __name__ == "__main__":
    main()
