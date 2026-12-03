"""Day 10: vLLM's knobs - CUDA graphs on/off, max_num_seqs, gpu_memory_utilization.

  check - your three functions below, against hand-worked numbers
  A. CUDA graphs: the same server with and without --enforce-eager, GPT-2 and Qwen2.5-1.5B, 1 / 16 / 64 users.
     Each decode step is split into  floor (reading memory) + launch overhead (what graphs remove) + other
  B. max_num_seqs 8 / 32 / 256 (default) on Qwen, 64 users: fewer slots = faster steps but a queue.
     Your queueing prediction vs the measured TTFT
  C. gpu_memory_utilization 0.6 / 0.7 / 0.85 on Qwen: KV cache size from the startup log (no load)
  -> day10.png, results/day10.json, logs/day10_*.log

YOUR PART: decode_floor_ms(), overhead_split(), predict_queue_wait_s() below - marked TODO.

Run (Windows, from vllm/):  python day10.py     (~20 min; 8 vLLM restarts. Plugged in)
"""
import asyncio
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "loadgen"))
from day8 import MetricsSampler, check_parse, wait_health  # noqa: E402
from day9 import GPT2, QWEN, kv_bytes_per_token  # noqa: E402
from loadgen import HEADER, Workload, high_res_timer, row, run, run_closed  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
RESULTS, LOGS = HERE / "results", HERE / "logs"
URL = "http://127.0.0.1:8000"
SLO_TTFT_MS, SLO_TPOT_MS = 500, 50
BANDWIDTH_GBS = 190                     # this GPU's memory bandwidth (GB/s), same figure as Day 8

MODELS = {   # name -> (path in WSL, config dict, vLLM args)
    "gpt2": ("~/models/gpt2", GPT2, "--gpu-memory-utilization 0.5 --max-model-len 1024"),
    "qwen": ("~/models/Qwen2.5-1.5B-Instruct", QWEN, "--gpu-memory-utilization 0.85 --max-model-len 4096"),
}
USERS_A = (1, 16, 64)
WL_A = dict(prompt_len=64, max_tokens=256)              # decode-heavy: we're timing decode steps
CTX_A = 64 + 256 // 2                                   # average context during decode (prompt + half the output)
WL_B = dict(prompt_len=512, max_tokens=256)             # Day 9's workload
USERS_B, SEQS_B = 64, (8, 32, 256)
UTILS_C = (0.6, 0.7, 0.85)


# ---------------------------------------------------------------- YOUR PART

def decode_floor_ms(weight_bytes: float, kv_bytes_per_token: float, batch: int, context_tokens: int,
                    bandwidth_gbs: float) -> float:
    """TODO: the FASTEST one decode step can possibly be on this GPU (the memory "roofline").

      Decode is memory-bound: the arithmetic is tiny, the time goes to READING from GPU memory.
      In one step the GPU must read:
        - every weight, once (shared by the whole batch - that's why batching is nearly free)
        - the KV cache of every running request: batch x context_tokens x kv_bytes_per_token
      time = bytes read / bandwidth.  bandwidth_gbs is in GB/s (1e9 bytes/s); return MILLISECONDS.

      GPT-2 at batch 1, no context: 248 MB / 190 GB/s = 1.31 ms.
    """
    weight_read = weight_bytes
    kv_per_req = batch * context_tokens * kv_bytes_per_token
    time = (weight_read+ kv_per_req)/(bandwidth_gbs * 1e9)   # GB/s -> bytes/s, so this is seconds
    return time * 1000                                          # -> ms


def overhead_split(tpot_eager_ms: float, tpot_graphs_ms: float, floor_ms: float) -> dict:
    """TODO: split the measured decode step (TPOT) into three parts. Return a dict with keys
         "floor":  the memory floor - no engine can beat it
         "launch": the time CUDA graphs remove (the gap between eager and graphs)
         "other":  what is still above the floor WITH graphs (attention kernels, sampling, scheduler, ...)
      floor + launch + other must add up to the eager TPOT.
    """
    return {
        "floor": floor_ms,
        "launch": tpot_eager_ms-tpot_graphs_ms,
        "other": tpot_graphs_ms- floor_ms
    }


def predict_queue_wait_s(users: int, slots: int, service_s: float) -> float:
    """TODO: closed loop - `users` users, each always has exactly one request in the system.
      The server runs at most `slots` requests at once (max_num_seqs); the rest wait in the queue.
      A running request takes `service_s` seconds (its whole generation) and then frees its slot.

      How long does a request wait before it starts? Hints:
        - throughput when every slot is busy = slots / service_s   requests per second
        - Little's law: requests in the system = throughput x time each one spends in the system
        - time in the system = waiting + service
        - if slots >= users, nobody waits
    """
    if slots >= users:                       # everyone gets a slot right away
        return 0.0
    throughput = slots / service_s           # requests/s when every slot is busy
    requests_system = users                  # closed loop: each user always has one request in the system
    time_system = requests_system / throughput   # Little's law: N = X * T  ->  T = N / X
    return time_system - service_s           # time in system = waiting + service


def check_mine() -> bool:
    try:
        f1 = decode_floor_ms(248e6, 36864, 1, 0, 190)
        f2 = decode_floor_ms(248e6, 36864, 64, 192, 190)
        s = overhead_split(6.0, 2.0, 1.3)
        w = [predict_queue_wait_s(64, 8, 5.0), predict_queue_wait_s(16, 32, 5.0), predict_queue_wait_s(64, 32, 4.0)]
    except NotImplementedError as e:
        print(f"check:  ❌ {e}")
        return False
    except Exception as e:
        print(f"check:  ❌ crashed: {e!r}")
        return False
    ok_f = abs(f1 - 1.305) < 0.01 and abs(f2 - 3.69) < 0.01
    ok_s = isinstance(s, dict) and all(abs(s.get(k, -9) - v) < 1e-6 for k, v in (("floor", 1.3), ("launch", 4.0),
                                                                                   ("other", 0.7)))
    ok_w = all(abs(a - b) < 1e-6 for a, b in zip(w, (35.0, 0.0, 4.0)))
    print("decode_floor_ms:     ", f"✅ GPT-2 {f1:.2f} ms at batch 1, {f2:.2f} ms at 64 x 192 tokens" if ok_f
          else f"❌ got {f1:.3f} / {f2:.3f} ms, want 1.305 / 3.69 (bytes / (GB/s x 1e9), then x 1000 for ms)")
    print("overhead_split:      ", "✅ 6.0 ms eager = 1.3 floor + 4.0 launch + 0.7 other" if ok_s
          else f"❌ got {s}, want floor 1.3, launch 4.0, other 0.7 for (6.0, 2.0, 1.3)")
    print("predict_queue_wait_s:", "✅ 64 users / 8 slots / 5 s -> 35 s; 16 / 32 -> 0; 64 / 32 / 4 s -> 4 s" if ok_w
          else f"❌ got {w}, want [35.0, 0.0, 4.0]")
    return ok_f and ok_s and ok_w


# ---------------------------------------------------------------- vLLM

def start_vllm(tag, model, extra=""):
    path, _, args = MODELS[model]
    LOGS.mkdir(exist_ok=True)
    log = open(LOGS / f"day10_{tag}.log", "w", encoding="utf-8")
    cmd = (f"source ~/vllm-env/bin/activate && HF_HUB_OFFLINE=1 exec vllm serve {path} --port 8000 "
           f"--served-model-name {model} {args} --disable-prefix-caching {extra}")
    p = subprocess.Popen(["wsl", "-e", "bash", "-lc", cmd], stdout=log, stderr=subprocess.STDOUT)
    print(f"\nstarting vLLM: {tag} ...", flush=True)
    t0 = time.time()
    wait_health(URL, p, f"vLLM {tag} (see logs/day10_{tag}.log)")
    print(f"  up in {time.time() - t0:.0f} s", flush=True)
    return p


def stop_vllm(p=None):
    subprocess.run(["wsl", "-e", "bash", "-lc", "pkill -INT -f '[v]llm serve' ; sleep 4; pkill -9 -f '[v]llm serve' ; true"],
                   capture_output=True)
    if p:
        p.terminate()
    time.sleep(3)


def log_facts(tag) -> dict:
    t = (LOGS / f"day10_{tag}.log").read_text(encoding="utf-8", errors="replace")
    f = {}
    for k, pat in (("kv_tokens", r"KV cache size:\s*([\d,]+)\s*tokens"),
                   ("kv_gib", r"Extended KV cache to [\d,]+ blocks \(([\d.]+) GiB\)"),
                   ("graph_gib", r"Graph capturing finished in .*?took ([\d.]+) GiB")):
        m = re.search(pat, t)
        if m:
            f[k] = float(m.group(1).replace(",", ""))
    err = re.findall(r"(?:ValueError|RuntimeError|torch\.OutOfMemoryError): (.+)", t)
    if err:
        f["error"] = err[-1][:200]
    return f


def closed(model, wl, c, n):
    random.seed(c)
    with MetricsSampler(URL) as s:
        recs = asyncio.run(run_closed(URL, Workload(model=model, **wl), c, n))
    return {"users": c, "server": s.summary(), **run(recs, SLO_TTFT_MS, SLO_TPOT_MS)}


def sweep_a(model, label):
    print(f"\n{label}: {WL_A['prompt_len']}-token prompts -> {WL_A['max_tokens']} tokens\n" + HEADER + " | running")
    rows = []
    for c in USERS_A:
        r = closed(model, WL_A, c, max(8, 2 * c))
        print(row(f"C={c}", r) + f" | {r['server']['mean_batch']:>7.1f}", flush=True)
        rows.append(r)
    return rows


def run_b(model, seqs):
    r = closed(model, WL_B, USERS_B, 2 * USERS_B)
    print(row(f"seqs={seqs}", r) + f" | {r['server']['mean_batch']:>7.1f} {r['server']['max_waiting']:>9.0f} "
          f"{r['server']['preemptions']:>8.0f}", flush=True)
    return {"max_num_seqs": seqs, **r}


# ---------------------------------------------------------------- report

def report_a(a):
    print("\n" + "=" * 110 + "\nA. WHERE THE DECODE STEP GOES (TPOT p50, ms)\n")
    print(f"{'model':>6} {'users':>5} | {'floor':>6} {'graphs':>7} {'eager':>7} | {'= floor':>8} {'+ launch':>9} "
          f"{'+ other':>8} | graphs speedup")
    out = {}
    for m, (_, cfg, _) in MODELS.items():
        out[m] = []
        for g, e in zip(a[m]["graphs"], a[m]["eager"]):
            c = g["users"]
            floor = decode_floor_ms(cfg["params_billion"] * 2e9, kv_bytes_per_token(cfg), c, CTX_A, BANDWIDTH_GBS)
            tg, te = g["tpot_ms"]["p50"], e["tpot_ms"]["p50"]
            s = overhead_split(te, tg, floor)
            out[m].append({"users": c, "floor": floor, "graphs": tg, "eager": te, **{f"split_{k}": v for k, v in s.items()}})
            print(f"{m:>6} {c:>5} | {floor:>6.2f} {tg:>7.2f} {te:>7.2f} | {s['floor']:>8.2f} {s['launch']:>9.2f} "
                  f"{s['other']:>8.2f} | {te / tg:.2f}x")
    return out


def report_b(b):
    print("\n" + "=" * 110 + f"\nB. max_num_seqs vs QUEUEING ({USERS_B} users, 512 -> 256 tokens)\n")
    print(f"{'max_num_seqs':>12} | {'service s':>9} {'predicted wait s':>16} {'measured TTFT p50 s':>19} | "
          f"{'TPOT p50':>8} {'req/s':>6} {'goodput':>7}")
    out = []
    for r in b:
        service = r["tpot_ms"]["p50"] * WL_B["max_tokens"] / 1000
        pred = predict_queue_wait_s(USERS_B, r["max_num_seqs"], service)
        out.append({"max_num_seqs": r["max_num_seqs"], "service_s": service, "predicted_wait_s": pred,
                    "ttft_p50_s": r["ttft_ms"]["p50"] / 1000})
        print(f"{r['max_num_seqs']:>12} | {service:>9.1f} {pred:>16.1f} {r['ttft_ms']['p50'] / 1000:>19.1f} | "
              f"{r['tpot_ms']['p50']:>8.1f} {r['req_per_s']:>6.2f} {r['goodput_req_per_s']:>7.2f}")
    return out


def chart(split, b, bq, c):
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    for m, col in (("gpt2", "C0"), ("qwen", "C1")):
        d = split[m]
        u = [x["users"] for x in d]
        ax[0].plot(u, [x["eager"] for x in d], "s--", color=col, label=f"{m} eager")
        ax[0].plot(u, [x["graphs"] for x in d], "o-", color=col, label=f"{m} CUDA graphs")
        ax[0].plot(u, [x["floor"] for x in d], ":", color=col, label=f"{m} memory floor")
    ax[0].set(title="Decode step (TPOT p50) vs the memory floor", xlabel="users", ylabel="ms", xscale="log",
              yscale="log")
    ax[0].set_xticks(USERS_A)
    ax[0].set_xticklabels([str(x) for x in USERS_A])
    ax[0].legend(fontsize=8)

    labels, fl, la, ot = [], [], [], []
    for m in ("gpt2", "qwen"):
        x = split[m][0]
        labels.append(f"{m}\n1 user")
        fl.append(x["split_floor"])
        la.append(x["split_launch"])
        ot.append(x["split_other"])
    pct = lambda v, tot: [a / t * 100 for a, t in zip(v, tot)]  # noqa: E731
    tot = [a + b_ + c_ for a, b_, c_ in zip(fl, la, ot)]
    ax[1].bar(labels, pct(fl, tot), color="C7", label="memory floor")
    ax[1].bar(labels, pct(la, tot), bottom=pct(fl, tot), color="C3", label="launch overhead (graphs remove)")
    ax[1].bar(labels, pct(ot, tot), bottom=[a + b_ for a, b_ in zip(pct(fl, tot), pct(la, tot))], color="C9",
              label="other")
    for i, t in enumerate(tot):
        ax[1].text(i, 101, f"eager {t:.1f} ms", ha="center", fontsize=9)
    ax[1].set(title="Eager decode step, 1 user: where the time goes", ylabel="% of eager TPOT", ylim=(0, 110))
    ax[1].legend(fontsize=8, loc="lower right")

    s = [x["max_num_seqs"] for x in bq]
    xs = range(len(s))
    ax[2].bar([i - 0.2 for i in xs], [x["ttft_p50_s"] for x in bq], 0.4, color="C3", label="measured TTFT p50")
    ax[2].bar([i + 0.2 for i in xs], [x["predicted_wait_s"] for x in bq], 0.4, color="C7", label="your predicted wait")
    for i, r in enumerate(b):
        ax[2].text(i, max(bq[i]["ttft_p50_s"], bq[i]["predicted_wait_s"]) + 0.3,
                   f"TPOT {r['tpot_ms']['p50']:.0f} ms\n{r['req_per_s']:.2f} req/s", ha="center", fontsize=8)
    ax[2].set_xticks(list(xs))
    ax[2].set_xticklabels([f"max_num_seqs\n{x}" for x in s])
    ax[2].set(title=f"Qwen, {USERS_B} users: slots vs queueing", ylabel="seconds")
    ax[2].legend(fontsize=8)
    kv = ", ".join(f"{u}: {c[u].get('kv_tokens', 0):,.0f}" if "kv_tokens" in c[u] else f"{u}: failed"
                   for u in UTILS_C)
    fig.suptitle(f"Day 10: vLLM knobs (RTX 3050).   Qwen KV tokens by gpu_memory_utilization - {kv}")
    fig.tight_layout()
    fig.savefig(HERE / "day10.png", dpi=120)
    print(f"\nsaved {HERE / 'day10.png'}")


def main():
    high_res_timer()
    if not (check_parse() and check_mine()):
        return
    a = {m: {} for m in MODELS}
    b, c = [], {}

    for m in MODELS:
        for mode, extra in (("graphs", ""), ("eager", "--enforce-eager")):
            tag = f"{m}_{mode}"
            p = start_vllm(tag, m, extra)
            try:
                a[m][mode] = sweep_a(m, f"A. {m}, {mode}")
                if m == "qwen" and mode == "graphs":       # the default server: also B at 256 and C at 0.85
                    c[0.85] = log_facts(tag)
                    print(f"\nB. max_num_seqs, {USERS_B} users\n" + HEADER + " | running  max wait  preempt")
                    b.append(run_b(m, 256))
            finally:
                stop_vllm(p)

    for seqs in SEQS_B[:-1]:
        p = start_vllm(f"qwen_seqs{seqs}", "qwen", f"--max-num-seqs {seqs}")
        try:
            print(HEADER + " | running  max wait  preempt")
            b.append(run_b("qwen", seqs))
        finally:
            stop_vllm(p)
    b.sort(key=lambda r: r["max_num_seqs"])

    print("\n" + "=" * 110 + "\nC. gpu_memory_utilization (startup only)")
    for u in UTILS_C[:-1]:
        tag = f"qwen_util{u}"
        try:
            p = start_vllm(tag, "qwen", f"--gpu-memory-utilization {u}")   # the later flag wins
            stop_vllm(p)
        except RuntimeError as e:
            print(f"  {e}")
            stop_vllm()
        c[u] = log_facts(tag)
    for u in UTILS_C:
        f = c[u]
        print(f"  {u:.2f} x 8 GiB = {u * 8:.1f} GiB -> " + (f"{f['kv_tokens']:,.0f} KV tokens ({f.get('kv_gib', '?')} GiB), "
                                                           f"{f['kv_tokens'] / 768:.0f} Day 9 requests" if "kv_tokens" in f
                                                           else f"did not start: {f.get('error', 'see log')}"))

    split, bq = report_a(a), report_b(b)
    chart(split, b, bq, c)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "day10.json").write_text(json.dumps({"A": a, "A_split": split, "B": b, "B_queue": bq,
                                                    "C": {str(k): v for k, v in c.items()}}, indent=1))
    print(f"saved {RESULTS / 'day10.json'}")


if __name__ == "__main__":
    main()
