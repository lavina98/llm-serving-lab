"""Day 6: fix continuous batching's prefill stall, then benchmark all three servers in ONE run (same power state).

  checks - your prefill_group() and scheduler_batched(), in-process (fp32, no HTTP):
             prefill   one padded forward pass gives every prompt the same first token and KV cache as alone
             merge     newcomers prefilled together, merged into a RUNNING batch, generate exactly what they do alone
             groups    requests that arrive together are admitted in ONE prefill call, in arrival order
             budget    no group over prefill_budget tokens (except a single prompt longer than it), max_batch holds
             join/idle a newcomer still joins mid-batch within ~one step; idle = no GPU calls, ~no CPU
  A. Three servers, same run: static (Day 4) vs continuous one-at-a-time (Day 5) vs continuous batched (today),
     on the fixed 256 -> 64 workload and the mixed one. 16 users. Who wins where, and the ITL p99 fix
  B. Open loop, mixed sizes, Poisson arrivals: goodput vs arrival rate, static vs batched
  C. max_batch sweep (4 -> 64), 64 users: throughput vs per-token latency
  D. prefill_budget sweep (256 -> 4096 tokens), 16 users: the TTFT vs ITL trade-off
  -> day6.png, results/day6.json

YOUR PART: prefill_group() and scheduler_batched() in continuous_server.py - marked TODO.

Run:  python day6.py      (~8 min; starts and stops both servers itself. Plugged in, Best performance mode)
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
from loadgen import HEADER, high_res_timer, row, run, run_closed, run_open  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
RESULTS = HERE / "results"
STATIC = ("static", HERE / "static_server.py", 8300, ["--max-batch", "16", "--window-ms", "20"])
CONT = ("continuous", HERE / "continuous_server.py", 8400, ["--max-batch", "16", "--admit", "batched"])
SURL, CURL = "http://127.0.0.1:8300", "http://127.0.0.1:8400"
SLO_TTFT_MS, SLO_TPOT_MS = 500, 50
RATES = (2, 4, 8, 12, 16)
MAX_BATCHES = (4, 8, 16, 32, 64)
BUDGETS = (256, 512, 1024, 2048, 4096)


# ---------------------------------------------------------------- checks of YOUR PART (in-process)

def _alone(model, ids, n):
    return list(generate_stream(model, torch.tensor([ids], device=DEV), n))


def check_prefill(model, tok) -> bool:
    lens = (5, 100, 37)
    prompts = [prompt_ids(tok, T)[0].tolist() for T in lens]
    try:
        kv, mask, nxt = cs.prefill_group(model, prompts)
    except NotImplementedError as e:
        print(f"prefill check:       ❌ {e}")
        return False
    except Exception as e:
        print(f"prefill check:       ❌ prefill_group() crashed: {e!r}")
        return False
    T = max(lens)
    problems = []
    if tuple(mask.shape) != (3, T):
        problems.append(f"mask shape {tuple(mask.shape)}, expected (3, {T})")
    elif mask.sum(1).tolist() != list(lens) or not bool((mask[:, -1] == 1).all()):
        problems.append(f"mask should have {list(lens)} ones per row, padding on the LEFT (last column all 1)")
    if tuple(nxt.shape) != (3, 1):
        problems.append(f"nxt shape {tuple(nxt.shape)}, expected (3, 1) (argmax with keepdim=True)")
    if len(kv) != model.config.n_layer or tuple(kv[0][0].shape[:1]) + tuple(kv[0][0].shape[2:3]) != (3, T):
        problems.append(f"kv should be {model.config.n_layer} (K, V) pairs of shape (3, heads, {T}, head_dim)")
    if not problems:
        for i, p in enumerate(prompts):
            out = model(torch.tensor([p], device=DEV), use_cache=True)
            if int(out.logits[0, -1].argmax()) != int(nxt[i, 0]):
                problems.append(f"the {len(p)}-token prompt's first token differs from alone (position_ids or mask?)")
                break
            k_alone = out.past_key_values.layers[-1].keys[0]
            if not torch.allclose(kv[-1][0][i, :, T - len(p):], k_alone, atol=1e-3):
                problems.append(f"the {len(p)}-token prompt's KV cache differs from alone at the real positions")
                break
    print("prefill check:      ", "✅ one padded pass: 3 prompts (5, 100, 37 tokens) got the same first token and KV "
          "cache as alone" if not problems else "❌ " + "; ".join(problems))
    if problems:
        return False

    # merge: 1 running request, then 3 newcomers (shorter AND longer) join it in one admit_many
    b = cs.RunningBatch(model)
    specs = [(60, 30), (20, 25), (150, 25), (3, 25)]
    reqs = [cs.Req(prompt_ids(tok, T)[0].tolist(), n) for T, n in specs]
    got = {id(r): [] for r in reqs}
    got[id(reqs[0])].append(b.admit(reqs[0]))
    for _ in range(4):
        for r, t in zip(b.reqs, b.step()):
            got[id(r)].append(t)
    for r, t in zip(reqs[1:], b.admit_many(reqs[1:])):
        got[id(r)].append(t)
    for _ in range(24):
        for r, t in zip(b.reqs, b.step()):
            got[id(r)].append(t)
    wrong = [f"{len(r.ids)}-token prompt" for r in reqs
             if got[id(r)] != _alone(model, r.ids, len(got[id(r)]))]
    print("merge check:        ", "✅ 3 newcomers prefilled together and merged into a running batch generated "
          "exactly what they do alone" if not wrong else f"❌ wrong tokens for: {', '.join(wrong)}")
    return not wrong


async def _serve(engine, specs, settle_s=0.0):
    """Run scheduler_batched; requests with the same arrival time are submitted together (no await between)."""
    engine.queue = asyncio.Queue()
    task = asyncio.create_task(cs.scheduler_batched(engine))
    reqs, t0 = [], time.perf_counter()
    try:
        for at in sorted({s[0] for s in specs}):
            await asyncio.sleep(max(0.0, t0 + at - time.perf_counter()))
            for a, T, n in specs:
                if a == at:
                    r = cs.Req(prompt_ids(engine.tok, T)[0].tolist(), n)
                    reqs.append(r)
                    engine.queue.put_nowait(r)
        deadline = time.perf_counter() + 60
        while not all(r.done for r in reqs):
            if task.done():
                task.result()
                raise RuntimeError("scheduler_batched() returned while requests were still running")
            if time.perf_counter() > deadline:
                raise TimeoutError(f"only {sum(r.done for r in reqs)} of {len(reqs)} requests finished in 60 s")
            await asyncio.sleep(0.005)
        cpu0, n_trace = time.process_time(), len(engine.batch.trace)
        await asyncio.sleep(settle_s)
        idle_cpu, idle_steps = time.process_time() - cpu0, len(engine.batch.trace) - n_trace
    finally:
        task.cancel()
    return reqs, idle_cpu, idle_steps


def check_scheduler(model, tok) -> bool:
    def run_case(max_batch, budget, specs, settle_s=0.0):
        engine = cs.Engine(max_batch, model, tok, admit="batched", prefill_budget=budget)
        try:
            return (engine, *asyncio.run(_serve(engine, specs, settle_s)))
        except NotImplementedError as e:
            print(f"scheduler checks:    ❌ {e}")
        except Exception as e:
            print(f"scheduler checks:    ❌ scheduler_batched() crashed or hung: {e!r}")
        return None

    ok = True
    # groups: 4 arrive together, then 4 more together while they run
    specs = [(0, 100, 40), (0, 20, 30), (0, 300, 10), (0, 5, 1), (0.15, 50, 60), (0.15, 64, 20), (0.15, 128, 25),
             (0.15, 7, 5)]
    res = run_case(16, 4096, specs, settle_s=0.3)
    if res is None:
        return False
    engine, reqs, idle_cpu, idle_steps = res
    wrong = [f"{len(r.ids)}-token prompt" for r in reqs if r.tokens != _alone(model, r.ids, r.max_tokens)]
    sizes = [n for n, _ in engine.batch.groups]
    good = not wrong and sizes == [4, 4]
    print("groups check:       ", "✅ 2 waves of 4 requests -> 2 prefill calls of 4, every answer exact (incl. a "
          "max_tokens=1 request)" if good else
          f"❌ prefill calls admitted {sizes} requests (expected [4, 4]: DRAIN the whole queue, then admit_many the "
          f"group)" + (f"; wrong tokens for {', '.join(wrong)}" if wrong else ""))
    ok &= good
    good = idle_steps == 0 and idle_cpu < 0.1
    print("idle check:         ", f"✅ idle 0.3 s: {idle_steps} GPU calls, {idle_cpu * 1000:.0f} ms of CPU" if good
          else f"❌ while idle: {idle_steps} GPU calls, {idle_cpu * 1000:.0f} ms of CPU. Nothing running and nothing "
               f"waiting -> await engine.queue.get()")
    ok &= good

    # budget + max_batch + FIFO: 6 x 256 tokens and one 700-token prompt, budget 512, max_batch 4
    specs = [(0, 256, 8)] * 3 + [(0, 700, 4)] + [(0, 256, 8)] * 3
    res = run_case(4, 512, specs)
    if res is None:
        return False
    engine, reqs, _, _ = res
    groups = engine.batch.groups
    over = [(n, t) for n, t in groups if t > 512 and n > 1]
    alone_700 = (1, 700) in [(n, t) for n, t in groups]
    peak = max(b for _, b, _, _ in engine.batch.trace)
    firsts = [r.times[0] for r in reqs]
    fifo = all(a <= b for a, b in zip(firsts, firsts[1:]))
    wrong = [f"{len(r.ids)}-token prompt" for r in reqs if r.tokens != _alone(model, r.ids, r.max_tokens)]
    good = not over and alone_700 and peak <= 4 and fifo and not wrong
    why = []
    if over:
        why.append(f"groups over the 512-token budget: {over}")
    if not alone_700:
        why.append("the 700-token prompt (longer than the budget) must still be admitted, alone")
    if peak > 4:
        why.append(f"{peak} running with max_batch 4")
    if not fifo:
        why.append("requests were admitted out of arrival order (take from the FRONT: popleft)")
    if wrong:
        why.append(f"wrong tokens for {', '.join(wrong)}")
    print("budget check:       ", f"✅ groups {[(n, t) for n, t in groups]} (requests, tokens): none over 512, the "
          f"700-token prompt went alone, max 4 running, arrival order kept" if good else "❌ " + "; ".join(why))
    ok &= good

    res = run_case(4, 4096, [(0, 256, 200), (0.3, 256, 16)])
    if res is None:
        return False
    _, (long, short), _, _ = res
    ttft = (short.times[0] - short.t_arrival) * 1000
    good = ttft < 100 and short.times[-1] < long.times[-1]
    print("join check:         ", f"✅ a newcomer joined a running batch after {ttft:.0f} ms and left before the long "
          f"request" if good else f"❌ a newcomer waited {ttft:.0f} ms (admit between EVERY step)")
    return ok and good


def checks() -> bool:
    model, tok = load()
    model = model.float()          # fp32: in bf16, padding flips greedy picks after ~10 tokens even when correct
    try:
        with torch.no_grad():
            return check_prefill(model, tok) and check_scheduler(model, tok)
    finally:
        del model
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- the servers

def start(server) -> subprocess.Popen:
    name, path, port, args = server
    p = subprocess.Popen([sys.executable, str(path), "--port", str(port), *args])
    for _ in range(600):
        if p.poll() is not None:
            raise RuntimeError(f"the {name} server exited during startup: see its error above")
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=1).status_code == 200:
                return p
        except httpx.HTTPError:
            time.sleep(0.1)
    p.kill()
    raise RuntimeError(f"the {name} server did not start within 60 s")


def config(url, **kw):
    httpx.post(f"{url}/config", json=kw).raise_for_status()


def bench(url, coro):
    httpx.post(f"{url}/stats/reset")
    recs = asyncio.run(coro)
    return run(recs, SLO_TTFT_MS, SLO_TPOT_MS), httpx.get(f"{url}/stats").json(), recs


def extra(st) -> str:
    if "mean_group" not in st:
        return f" | {st['mean_batch']:>5.1f} |       |"
    return f" | {st['mean_batch']:>5.1f} | {st['mean_group']:>5.1f} | {st['max_prefill_ms']:>6.0f}"


XHEAD = " | batch | group | max prefill ms"


# ---------------------------------------------------------------- A. three servers

def part_a():
    print("=" * 120, "\nA. THREE SERVERS, SAME RUN: 16 users, 96 requests. group = requests per prefill call\n")
    print(HEADER + XHEAD)
    out = {}
    for name, wl in (("fixed", WL), ("mixed", MIXED)):
        out[name] = {}
        for label, url, admit in (("static", SURL, None), ("one", CURL, "one"), ("batched", CURL, "batched")):
            if admit:
                config(url, admit=admit, max_batch=16, prefill_budget=4096)
            random.seed(0)
            s, st, recs = bench(url, run_closed(url, wl, 16, 96))
            print(row(f"{name[:3]} {label}", s) + extra(st))
            out[name][label] = {"server": st, "by_length": by_length(recs), **s}
        print()
    return out


# ---------------------------------------------------------------- B. open loop

def part_b():
    print("=" * 120, "\nB. OPEN LOOP, MIXED SIZES: Poisson arrivals. Static vs continuous batched\n")
    print(HEADER + XHEAD)
    out = {"static": [], "batched": []}
    config(CURL, admit="batched", max_batch=16, prefill_budget=4096)
    for r in RATES:
        for label, url in (("static", SURL), ("batched", CURL)):
            random.seed(r)
            s, st, _ = bench(url, run_open(url, MIXED, r, max(40, 6 * r), seed=r))
            print(row(f"R={r} {label[:4]}", s) + extra(st))
            out[label].append({"rate": r, "server": st, **s})
    return out


# ---------------------------------------------------------------- C. max_batch

def part_c():
    print("\n" + "=" * 120, "\nC. MAX_BATCH SWEEP: 64 users, 256 -> 64 tokens, continuous batched\n")
    print(HEADER + XHEAD + " | step ms")
    out = []
    for mb in MAX_BATCHES:
        config(CURL, admit="batched", max_batch=mb, prefill_budget=4096)
        s, st, _ = bench(CURL, run_closed(CURL, WL, 64, 192))
        print(row(f"mb={mb}", s) + extra(st) + f" | {st['mean_step_ms']:>7.1f}")
        out.append({"max_batch": mb, "server": st, **s})
    return out


# ---------------------------------------------------------------- D. prefill budget

def part_d():
    print("\n" + "=" * 120, "\nD. PREFILL BUDGET SWEEP: 16 users, 256 -> 64 tokens, max_batch 16, continuous batched\n")
    print(HEADER + XHEAD)
    out = []
    for b in BUDGETS:
        config(CURL, admit="batched", max_batch=16, prefill_budget=b)
        s, st, _ = bench(CURL, run_closed(CURL, WL, 16, 96))
        print(row(f"budget={b}", s) + extra(st))
        out.append({"budget": b, "server": st, **s})
    config(CURL, prefill_budget=4096)
    return out


# ---------------------------------------------------------------- chart

def chart(a, b, c, d):
    fig, ax = plt.subplots(2, 2, figsize=(15, 9))
    labels, colors = ("static", "one", "batched"), ("gray", "C1", "C0")

    x = range(2)
    for i, (lab, col) in enumerate(zip(labels, colors)):
        ax[0, 0].bar([j + (i - 1) * 0.27 for j in x], [a[w][lab]["req_per_s"] for w in ("fixed", "mixed")], 0.27,
                     color=col, label=lab)
        for j, w in enumerate(("fixed", "mixed")):
            ax[0, 0].text(j + (i - 1) * 0.27, a[w][lab]["req_per_s"], f"ITL p99\n{a[w][lab]['itl_ms']['p99']:.0f} ms",
                          ha="center", va="bottom", fontsize=7)
    ax[0, 0].set_xticks(list(x))
    ax[0, 0].set_xticklabels(["fixed 256 -> 64", "mixed sizes"])
    ax[0, 0].set(title="A. Throughput, 16 users (label: ITL p99)", ylabel="req/s")
    ax[0, 0].legend()

    for lab, col in (("static", "gray"), ("batched", "C0")):
        ax[0, 1].plot([r["rate"] for r in b[lab]], [r["goodput_req_per_s"] for r in b[lab]], "o-", color=col, label=lab)
    ax[0, 1].plot(RATES, RATES, ":", color="k", lw=0.8, label="perfect (goodput = arrival rate)")
    ax[0, 1].set(title="B. Open loop, mixed sizes: goodput", xlabel="arrival rate (req/s)", ylabel="goodput (req/s)")
    ax[0, 1].legend()

    mbs = [r["max_batch"] for r in c]
    ax[1, 0].plot(mbs, [r["output_tok_per_s"] for r in c], "o-", label="tokens/s")
    ax[1, 0].set(title="C. max_batch: throughput vs TPOT (64 users)", xlabel="max_batch", ylabel="output tokens/s",
                 xscale="log", xticks=mbs, xticklabels=[str(m) for m in mbs])
    t = ax[1, 0].twinx()
    t.plot(mbs, [r["tpot_ms"]["p50"] for r in c], "s--", color="C3", label="TPOT p50")
    t.set_ylabel("TPOT p50 (ms)", color="C3")

    bs = [r["budget"] for r in d]
    ax[1, 1].plot(bs, [r["ttft_ms"]["p50"] for r in d], "o-", label="TTFT p50")
    ax[1, 1].plot(bs, [r["itl_ms"]["p99"] for r in d], "s-", color="C3", label="ITL p99")
    ax[1, 1].set(title="D. prefill_budget: newcomers' wait vs running requests' stall", xlabel="prefill budget (tokens)",
                 ylabel="ms", xscale="log", xticks=bs, xticklabels=[str(x) for x in bs])
    ax[1, 1].legend()

    fig.suptitle("Day 6: batched prefill, and the full benchmark (GPT-2 on the RTX 3050)")
    fig.tight_layout()
    fig.savefig(HERE / "day6.png", dpi=120)
    print(f"\nsaved {HERE / 'day6.png'}")


def main():
    high_res_timer()
    if not checks():
        return
    servers = [start(STATIC), start(CONT)]
    try:
        a, b, c, d = part_a(), part_b(), part_c(), part_d()
    finally:
        for p in servers:
            p.terminate()
    chart(a, b, c, d)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "day6.json").write_text(json.dumps({"A": a, "B": b, "C": c, "D": d}, indent=1, default=str))
    print(f"saved {RESULTS / 'day6.json'}")


if __name__ == "__main__":
    main()
