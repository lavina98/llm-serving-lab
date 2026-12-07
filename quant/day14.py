"""Day 14: int4 weight quantization on Qwen2.5-1.5B-Instruct - bf16 vs AWQ vs GPTQ, same vLLM, same GPU.

  check - your four functions below, against hand-worked numbers
  A. Memory: weights (vLLM's "Model loading took X GiB") vs your predicted bytes; KV cache tokens freed for requests
  B. Speed: closed loop 1 / 16 / 64 users, 64-token prompts -> 256 tokens (decode-heavy). TPOT vs the memory floor
     (your Day 10 decode_floor_ms, with each model's real weight size). Every server runs --max-num-seqs 64,
     so 64 users = the server is full: that req/s is its CAPACITY
  C. Quality: perplexity on text no model has seen (this repo's own vLLM write-up, and loadgen.py),
     and how many of 16 greedy chat answers come out token-for-token identical to bf16's.
     Control: the int4 kernels compute in fp16, not bf16. So the SAME bf16 weights are also served with
     --dtype float16 ("fp16", A + C only): whatever it changes is the dtype, not the int4
  D. Queueing: Poisson arrivals at 1.25x bf16's capacity for 60 s, on every model.
     Your predicted queue and wait (from each model's capacity in B) vs the measured ones
  -> day14.png, results/day14.json, logs/day14_*.log

YOUR PART: weight_bytes(), perplexity(), first_divergence(), predict_backlog() below - marked TODO.

Run (Windows, from quant/):  python day14.py     (~25 min; 4 vLLM servers, one after another. Plugged in)
"""
import asyncio
import json
import math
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
sys.path.insert(0, str(ROOT / "vllm"))
sys.path.insert(0, str(ROOT / "loadgen"))
from day8 import check_parse, parse_metrics, wait_health  # noqa: E402
from day10 import decode_floor_ms  # noqa: E402            your Day 10 memory floor
from day9 import QWEN, kv_bytes_per_token  # noqa: E402    your Day 9 KV math
from loadgen import HEADER, Workload, high_res_timer, row, run, run_closed, run_open  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
RESULTS, LOGS = HERE / "results", HERE / "logs"
URL = "http://127.0.0.1:8000"
SLO_TTFT_MS, SLO_TPOT_MS = 500, 50
BANDWIDTH_GBS = 190
GIB = 2 ** 30

MODELS = {   # name -> folder in WSL (copied there by Claude). vLLM reads the quantization from config.json
    "bf16": "~/models/Qwen2.5-1.5B-Instruct",
    "fp16": "~/models/Qwen2.5-1.5B-Instruct",          # control: same weights, computed in fp16 like the int4 kernels
    "awq": "~/models/Qwen2.5-1.5B-Instruct-AWQ",
    "gptq": "~/models/Qwen2.5-1.5B-Instruct-GPTQ-Int4",
}
BITS = {"bf16": 16, "fp16": 16, "awq": 4, "gptq": 4}
EXTRA = {"fp16": "--dtype float16"}
CONTROL = {"fp16"}                # runs A + C only
GROUP = 128                       # both int4 checkpoints: one scale + one zero point per 128 weights
VLLM_ARGS = ("--gpu-memory-utilization 0.85 --max-model-len 4096 --max-num-seqs 64 --disable-prefix-caching")

USERS_B = (1, 16, 64)
WL_B = dict(prompt_len=64, max_tokens=256)
CTX_B = 64 + 256 // 2             # average context during decode
OVERLOAD, D_SECONDS = 1.25, 60    # D: arrivals at 1.25x bf16's capacity, for 60 s

# Qwen2.5-1.5B's shapes (config.json). Every Linear layer in the 28 blocks gets quantized;
# the embedding table, the norms and the biases stay 16-bit.
H, FF, L, VOCAB = 1536, 8960, 28, 151936
KV_DIM = QWEN["num_key_value_heads"] * H // QWEN["num_attention_heads"]          # 2 x 128 = 256
LINEAR_PER_LAYER = H * H + H * KV_DIM + H * KV_DIM + H * H + 3 * H * FF          # q, k, v, o, gate, up, down
LINEAR = L * LINEAR_PER_LAYER                                                     # 1.310 B
SMALL = L * (H + 2 * KV_DIM + 2 * H) + H                                          # biases (q,k,v) + norms
EMBED = VOCAB * H                                                                 # 0.233 B


# ---------------------------------------------------------------- YOUR PART

def weight_bytes(linear_params: int, other_params: int, bits: int, group_size: int) -> float:
    """TODO: how many BYTES the weights take on the GPU.

      linear_params: weights of the Linear layers (q/k/v/o projections + the MLP) - these get quantized
      other_params:  everything else (embedding table, lm_head if it's a separate copy, norms, biases) - stays 16-bit
      bits:          16 = no quantization (then EVERYTHING is 2 bytes/param);  4 = int4
      group_size:    int4 weights are stored in groups of group_size. Each group also stores
                       - a scale:      16-bit  (2 bytes)
                       - a zero point: `bits` bits  (int4 -> 0.5 byte)
                     so each group costs group_size x bits/8 bytes + 2 bytes + bits/8 bytes

      Check: 1,000,000 linear params at int4, group 128 -> 500,000 + 7,812.5 x 2.5 = 519,531 bytes
             (+ other_params x 2).  At bits=16 -> 2 bytes for every param, linear or not.
    """

    if bits >= 16:                                  # (fixed) no quantization: no groups, every param is 2 bytes
        return (linear_params + other_params) * 2
    linear = linear_params * (bits/8)
    linear_group = (linear_params / group_size) * (2 + bits/8)   # (fixed) per group: 2-byte scale + 0.5-byte zero point

    return linear + linear_group + other_params *2

def perplexity(token_logprobs: list[float]) -> float:
    """TODO: perplexity from the model's log-probability of each real next token (natural log).

      perplexity = exp( - mean(logprobs) )
      Read it as "the model was, on average, choosing between this many equally likely tokens".
      Lower = the model predicts the text better. Every logprob is <= 0.

      Check: [log 0.5, log 0.5] -> 2.0;  [log 0.25] -> 4.0
    """
    avg = sum(token_logprobs) / len(token_logprobs)   # (fixed) `mean` wasn't imported
    return math.exp(-avg)                              # (fixed) exp**-avg -> math.exp(-avg)


def first_divergence(ref: list[str], out: list[str]) -> int:
    """TODO: index of the first token where `out` differs from `ref` (both are greedy answers to the same prompt).

      If one list is a prefix of the other, the first divergence is where the shorter one ends.
      If they are identical, return len(ref).

      Check: (["a","b","c"], ["a","b","x"]) -> 2;  (["a","b"], ["a","b"]) -> 2;  (["a","b"], ["a"]) -> 1;  ([], []) -> 0
    """

    min_len = min(len(ref), len(out))
    for i in range(0, min_len):
        if ref[i] != out[i]:
            return i

    return min_len



def predict_backlog(rate: float, capacity: float, seconds: float) -> tuple[float, float]:
    """TODO: requests arrive at `rate` per second for `seconds`; the server finishes `capacity` per second
      when it's full. Return (queue length at the end, how long the LAST arrival waits before it starts).

      Ask: how many arrive, how many get done, what's left over? Then: how many are ahead of the last
      arrival, and how fast does the line move? If rate <= capacity, this simple model says no queue at all
      (D shows you what really happens).

      Check: (14, 10, 120) -> (480.0, 48.0);  (5, 10, 60) -> (0.0, 0.0)
    """

    diff = (rate-capacity)
    if diff <=0:
        return (0,0)

    return(diff*seconds, (diff*seconds)/capacity)


def check_mine() -> bool:
    try:
        b1 = weight_bytes(1_000_000, 0, 4, 128)
        b2 = weight_bytes(1_000_000, 500, 16, 128)
        p = (perplexity([math.log(0.5)] * 2), perplexity([math.log(0.25)]))
        d = (first_divergence(list("abc"), list("abx")), first_divergence(list("ab"), list("ab")),
             first_divergence(list("ab"), list("a")), first_divergence([], []))
        q = (predict_backlog(14, 10, 120), predict_backlog(5, 10, 60))
    except NotImplementedError as e:
        print(f"check:  ❌ TODO not done yet: {e}()")
        return False
    except Exception as e:
        print(f"check:  ❌ crashed: {e!r}")
        return False
    ok_b = abs(b1 - 519_531.25) < 1 and abs(b2 - 2_001_000) < 1
    ok_p = abs(p[0] - 2) < 1e-9 and abs(p[1] - 4) < 1e-9
    ok_d = d == (2, 2, 1, 0)
    ok_q = all(abs(a - b) < 1e-6 for a, b in zip(q[0] + q[1], (480, 48, 0, 0)))
    print("weight_bytes:     ", "✅ 1M int4 params g128 -> 519,531 B; at 16 bits everything is 2 B" if ok_b
          else f"❌ got {b1:,.1f} / {b2:,.1f}, want 519,531.25 / 2,001,000")
    print("perplexity:       ", "✅ 2.0 and 4.0" if ok_p else f"❌ got {p}, want (2.0, 4.0)")
    print("first_divergence: ", "✅ 2, 2, 1, 0" if ok_d else f"❌ got {d}, want (2, 2, 1, 0)")
    print("predict_backlog:  ", "✅ 14 vs 10 req/s for 2 min -> 480 queued, last waits 48 s" if ok_q
          else f"❌ got {q}, want ((480, 48), (0, 0))")
    return ok_b and ok_p and ok_d and ok_q


# ---------------------------------------------------------------- vLLM

def start_vllm(name):
    LOGS.mkdir(exist_ok=True)
    log = open(LOGS / f"day14_{name}.log", "w", encoding="utf-8")
    cmd = (f"source ~/vllm-env/bin/activate && HF_HUB_OFFLINE=1 exec vllm serve {MODELS[name]} --port 8000 "
           f"--served-model-name {name} {VLLM_ARGS} {EXTRA.get(name, '')}")
    p = subprocess.Popen(["wsl", "-e", "bash", "-lc", cmd], stdout=log, stderr=subprocess.STDOUT)
    print(f"\n{'=' * 110}\nstarting vLLM: {name} ...", flush=True)
    t0 = time.time()
    wait_health(URL, p, f"vLLM {name} (see logs/day14_{name}.log)")
    print(f"  up in {time.time() - t0:.0f} s", flush=True)
    return p


def stop_vllm(p=None):
    subprocess.run(["wsl", "-e", "bash", "-lc", "pkill -INT -f '[v]llm.entrypoints' ; sleep 4 ; "
                    "pkill -9 -f '[v]llm.entrypoints' ; pkill -9 -f 'VLLM::' ; true"], capture_output=True)
    if p:
        p.terminate()
    time.sleep(3)


def log_facts(name) -> dict:
    t = (LOGS / f"day14_{name}.log").read_text(encoding="utf-8", errors="replace")
    f = {}
    for k, pat in (("weights_gib", r"Model loading took ([\d.]+) GiB"),
                   ("kv_tokens", r"KV cache size:\s*([\d,]+)\s*tokens"),
                   ("max_concurrency", r"Maximum concurrency for [\d,]+ tokens per request:\s*([\d.]+)x")):
        m = re.search(pat, t)
        if m:
            f[k] = float(m.group(1).replace(",", ""))
    m = re.search(r"Using (\w+LinearKernel)", t)
    f["kernel"] = m.group(1) if m else "dense"
    m = re.search(r"dtype=torch\.(\w+)", t)
    f["dtype"] = m.group(1) if m else "?"
    return f


def model_config(name) -> dict:
    out = subprocess.run(["wsl", "-e", "bash", "-lc", f"cat {MODELS[name]}/config.json"], capture_output=True, text=True)
    return json.loads(out.stdout)


class TimedSampler:
    """Polls /metrics every 100 ms; keeps (seconds since start, running, waiting)."""
    def __init__(self):
        self.samples, self._stop = [], threading.Event()

    def __enter__(self):
        self.t0 = time.perf_counter()

        def loop():
            with httpx.Client() as c:
                while not self._stop.is_set():
                    try:
                        m = parse_metrics(c.get(f"{URL}/metrics", timeout=2).text)
                        self.samples.append((time.perf_counter() - self.t0, m.get("vllm:num_requests_running", 0.0),
                                             m.get("vllm:num_requests_waiting", 0.0)))
                    except httpx.HTTPError:
                        pass
                    self._stop.wait(0.1)
        self.th = threading.Thread(target=loop, daemon=True)
        self.th.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self.th.join()


# ---------------------------------------------------------------- A/B/C/D for one server

def part_b(name):
    print(f"\nB. {name}: {WL_B['prompt_len']}-token prompts -> {WL_B['max_tokens']} tokens\n" + HEADER + " | running")
    rows = []
    for c in USERS_B:
        random.seed(c)
        with TimedSampler() as s:
            recs = asyncio.run(run_closed(URL, Workload(model=name, **WL_B), c, max(8, 2 * c)))
        r = {"users": c, **run(recs, SLO_TTFT_MS, SLO_TPOT_MS)}
        busy = [x[1] for x in s.samples if x[1] > 0] or [0]
        r["mean_batch"] = sum(busy) / len(busy)
        print(row(f"C={c}", r) + f" | {r['mean_batch']:>7.1f}", flush=True)
        rows.append(r)
    return rows


PROSE = (ROOT / "vllm" / "README.md").read_text(encoding="utf-8")[:7000]
CODE = (ROOT / "loadgen" / "loadgen.py").read_text(encoding="utf-8")[:7000]
CHAT = [
    "Explain what a KV cache is in two sentences.",
    "Write a Python function that checks whether a string is a palindrome.",
    "What is 17 * 23? Show your steps.",
    "Give three tips for writing a good commit message.",
    "Translate to French: 'The server is overloaded, please try again later.'",
    "What causes the seasons on Earth?",
    "List the planets of the solar system in order from the Sun.",
    "Write a haiku about a GPU running out of memory.",
    "What is the difference between a process and a thread?",
    "A train leaves at 9:40 and the trip takes 2 h 35 min. When does it arrive?",
    "Summarize the plot of Romeo and Juliet in three sentences.",
    "Write a SQL query that returns the 5 customers with the highest total order amount.",
    "Why is the sky blue? Answer for a ten-year-old.",
    "What does HTTP status code 429 mean, and how should a client react?",
    "Name four sorting algorithms and their average time complexity.",
    "Is 221 a prime number? Explain.",
]


def prompt_logprobs(client, name, text) -> list[float]:
    r = client.post(f"{URL}/v1/completions", json={"model": name, "prompt": text, "max_tokens": 1, "temperature": 0,
                                                   "prompt_logprobs": 0}).json()
    lp = r["choices"][0]["prompt_logprobs"]
    return [next(iter(d.values()))["logprob"] for d in lp if d]        # first position has no prediction (None)


def part_c(name):
    out = {}
    with httpx.Client(timeout=300) as c:
        for tag, text in (("prose", PROSE), ("code", CODE)):
            lps = prompt_logprobs(c, name, text)
            out[f"ppl_{tag}"] = perplexity(lps)
            out[f"n_{tag}"] = len(lps)
        answers = []
        for q in CHAT:
            r = c.post(f"{URL}/v1/chat/completions", json={"model": name, "messages": [{"role": "user", "content": q}],
                                                           "max_tokens": 128, "temperature": 0, "logprobs": True}).json()
            ch = r["choices"][0]
            answers.append({"tokens": [t["token"] for t in ch["logprobs"]["content"]], "text": ch["message"]["content"]})
        out["answers"] = answers
    print(f"\nC. {name}: perplexity prose {out['ppl_prose']:.2f} ({out['n_prose']} tokens), "
          f"code {out['ppl_code']:.2f} ({out['n_code']} tokens)", flush=True)
    return out


def part_d(name, rate):
    n = round(rate * D_SECONDS)
    print(f"\nD. {name}: Poisson arrivals at {rate:.2f} req/s for {D_SECONDS} s ({n} requests)", flush=True)
    with TimedSampler() as s:
        recs = asyncio.run(run_open(URL, Workload(model=name, **WL_B), rate, n, seed=14))
    t0 = min(r["t_send"] for r in recs)
    last = [r for r in recs if r["ok"] and r["t_send"] - t0 >= D_SECONDS - 3]       # arrived in the last 3 s
    r = {"rate": rate, "n": n, **run(recs, SLO_TTFT_MS, SLO_TPOT_MS),
         "max_waiting": max((x[2] for x in s.samples), default=0),
         "waiting_at_60s": next((x[2] for x in s.samples if x[0] >= D_SECONDS), 0),
         "last_arrivals_ttft_s": sum(x["ttft_ms"] for x in last) / max(1, len(last)) / 1000,
         "trace": [(round(t, 2), w) for t, _, w in s.samples]}
    print(HEADER + "\n" + row(f"{rate:.1f}/s", r), flush=True)
    print(f"   queue: max {r['max_waiting']:.0f}, at 60 s {r['waiting_at_60s']:.0f};  "
          f"last 3 s of arrivals waited {r['last_arrivals_ttft_s']:.1f} s (TTFT)", flush=True)
    return r


# ---------------------------------------------------------------- report

def report(res, facts, pred, d_pred):
    print("\n" + "=" * 110 + "\nA. MEMORY\n")
    print(f"{'model':>5} {'kernel / dtype':>30} | {'predicted GiB':>13} {'vLLM GiB':>8} | {'KV tokens':>9} {'x bf16':>6} "
          f"{'768-tok requests':>16}")
    for m in MODELS:
        f = facts[m]
        print(f"{m:>5} {f['kernel'] + ' / ' + f['dtype']:>30} | {pred[m] / GIB:>13.2f} {f.get('weights_gib', 0):>8.2f} | "
              f"{f.get('kv_tokens', 0):>9,.0f} {f.get('kv_tokens', 0) / facts['bf16']['kv_tokens']:>6.2f} "
              f"{f.get('kv_tokens', 0) / 768:>16.0f}")

    print("\nB. SPEED (TPOT p50, ms) vs the memory floor\n")
    print(f"{'model':>5} | " + " ".join(f"{f'{u} user' + ('s' if u > 1 else ''):>16}" for u in USERS_B) +
          " | capacity (64 users)")
    for m in (x for x in MODELS if "B" in res[x]):
        cells = []
        for r in res[m]["B"]:
            fl = decode_floor_ms(facts[m]["weights_gib"] * GIB, kv_bytes_per_token(QWEN), r["users"], CTX_B, BANDWIDTH_GBS)
            cells.append(f"{r['tpot_ms']['p50']:>6.1f} (fl {fl:>4.1f})")
        print(f"{m:>5} | " + " ".join(f"{c:>16}" for c in cells) + f" | {res[m]['B'][-1]['req_per_s']:.2f} req/s")

    print("\nC. QUALITY\n")
    ref = res["bf16"]["C"]["answers"]
    print(f"{'model':>5} | {'ppl prose':>9} {'ppl code':>8} | {'identical':>9} {'median 1st diff':>15}")
    for m in MODELS:
        c = res[m]["C"]
        divs = [first_divergence(a["tokens"], b["tokens"]) for a, b in zip(ref, c["answers"])]
        same = sum(a["tokens"] == b["tokens"] for a, b in zip(ref, c["answers"]))
        c["first_div"], c["identical"] = divs, same
        print(f"{m:>5} | {c['ppl_prose']:>9.3f} {c['ppl_code']:>8.3f} | {same:>6}/16 {sorted(divs)[8]:>15}")
    print("  (fp16 = the bf16 weights computed in fp16: the part of the change that is NOT int4)")
    q = "awq" if "awq" in res else list(res)[-1]
    i = min(range(16), key=lambda k: res[q]["C"]["first_div"][k])
    print(f"\n  earliest {q} split (prompt {i + 1}, token {res[q]['C']['first_div'][i]}): {CHAT[i]!r}")
    for m in ("bf16", q):
        print(f"   {m:>5}: {res[m]['C']['answers'][i]['text'][:160]!r}")

    print(f"\nD. QUEUEING: arrivals at {OVERLOAD}x bf16's capacity for {D_SECONDS} s\n")
    print(f"{'model':>5} {'capacity':>8} {'rate':>5} | {'pred queue':>10} {'queue @60s':>10} {'max queue':>9} | "
          f"{'pred last wait s':>16} {'last 3s TTFT s':>14} | {'SLO met':>7}")
    for m in (x for x in MODELS if "D" in res[x]):
        d, (pq, pw) = res[m]["D"], d_pred[m]
        print(f"{m:>5} {res[m]['B'][-1]['req_per_s']:>8.2f} {d['rate']:>5.2f} | {pq:>10.0f} {d['waiting_at_60s']:>10.0f} "
              f"{d['max_waiting']:>9.0f} | {pw:>16.1f} {d['last_arrivals_ttft_s']:>14.1f} | {d['slo_attainment']:>7.0%}")


def chart(res, facts):
    fig, ax = plt.subplots(1, 4, figsize=(22, 5))
    names, cols = list(MODELS), {"bf16": "C0", "fp16": "C3", "awq": "C1", "gptq": "C2"}
    loaded = [m for m in names if "B" in res[m]]
    w = [facts[m]["weights_gib"] for m in names]
    kv = [facts[m]["kv_tokens"] * kv_bytes_per_token(QWEN) / GIB for m in names]
    ax[0].bar(names, w, color="C7", label="weights")
    ax[0].bar(names, kv, bottom=w, color="C9", label="KV cache")
    for i, m in enumerate(names):
        ax[0].text(i, w[i] + kv[i] + 0.05, f"{facts[m]['kv_tokens'] / 1000:.0f}K KV tokens", ha="center", fontsize=9)
    ax[0].set(title="GPU memory: weights + KV cache", ylabel="GiB")
    ax[0].legend(fontsize=8)

    for m in loaded:
        u = [r["users"] for r in res[m]["B"]]
        ax[1].plot(u, [r["tpot_ms"]["p50"] for r in res[m]["B"]], "o-", color=cols[m], label=m)
        ax[1].plot(u, [decode_floor_ms(facts[m]["weights_gib"] * GIB, kv_bytes_per_token(QWEN), x, CTX_B, BANDWIDTH_GBS)
                       for x in u], ":", color=cols[m])
    ax[1].set(title="Decode step (TPOT p50); dotted = memory floor", xlabel="users", ylabel="ms", xscale="log")
    ax[1].set_xticks(USERS_B)
    ax[1].set_xticklabels([str(x) for x in USERS_B])
    ax[1].legend(fontsize=8)

    x = range(len(names))
    ax[2].bar([i - 0.2 for i in x], [res[m]["C"]["ppl_prose"] for m in names], 0.4, color="C4", label="prose")
    ax[2].bar([i + 0.2 for i in x], [res[m]["C"]["ppl_code"] for m in names], 0.4, color="C5", label="code")
    for i, m in enumerate(names):
        ax[2].text(i, max(res[m]["C"]["ppl_prose"], res[m]["C"]["ppl_code"]) + 0.1,
                   f"{res[m]['C']['identical']}/16 same as bf16", ha="center", fontsize=8)
    ax[2].set_xticks(list(x))
    ax[2].set_xticklabels(names)
    ax[2].set(title="Quality: perplexity (lower = better)")
    ax[2].legend(fontsize=8)

    for m in loaded:
        t = res[m]["D"]["trace"]
        ax[3].plot([a for a, _ in t], [b for _, b in t], color=cols[m],
                   label=f"{m} (capacity {res[m]['B'][-1]['req_per_s']:.1f} req/s)")
    ax[3].axvline(D_SECONDS, color="k", ls=":", lw=1)
    ax[3].set(title=f"Queue: arrivals at {res['bf16']['D']['rate']:.1f} req/s for {D_SECONDS} s",
              xlabel="seconds", ylabel="requests waiting")
    ax[3].legend(fontsize=8)
    fig.suptitle("Day 14: int4 weight quantization, Qwen2.5-1.5B-Instruct on an RTX 3050 (vLLM)")
    fig.tight_layout()
    fig.savefig(HERE / "day14.png", dpi=120)
    print(f"\nsaved {HERE / 'day14.png'}")


def main():
    high_res_timer()
    if not (check_parse() and check_mine()):
        return
    res, facts, pred, d_pred = {}, {}, {}, {}
    for m in MODELS:
        cfg = model_config(m)
        lm_head = 0 if cfg.get("tie_word_embeddings", True) else EMBED       # a separate lm_head = a 2nd embedding-sized matrix
        pred[m] = weight_bytes(LINEAR, EMBED + lm_head + SMALL, BITS[m], GROUP)
        p = start_vllm(m)
        try:
            facts[m] = log_facts(m)
            f = facts[m]
            print(f"A. {m}: {f['kernel']}, {f['dtype']}, tie_word_embeddings={cfg.get('tie_word_embeddings')}; "
                  f"weights {f.get('weights_gib', 0):.2f} GiB (you predicted {pred[m] / GIB:.2f}); "
                  f"KV cache {f.get('kv_tokens', 0):,.0f} tokens", flush=True)
            if m in CONTROL:
                res[m] = {"C": part_c(m)}
                continue
            res[m] = {"B": part_b(m)}
            res[m]["C"] = part_c(m)
            cap = res[m]["B"][-1]["req_per_s"]
            rate = OVERLOAD * res["bf16"]["B"][-1]["req_per_s"]
            d_pred[m] = predict_backlog(rate, cap, D_SECONDS)
            print(f"   your prediction for D: capacity {cap:.2f}, rate {rate:.2f} -> queue {d_pred[m][0]:.0f}, "
                  f"last arrival waits {d_pred[m][1]:.1f} s", flush=True)
            res[m]["D"] = part_d(m, rate)
        finally:
            stop_vllm(p)
    report(res, facts, pred, d_pred)
    chart(res, facts)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "day14.json").write_text(json.dumps({"facts": facts, "predicted_bytes": pred, "D_predicted": d_pred,
                                                    **res}, indent=1))
    print(f"saved {RESULTS / 'day14.json'}")


if __name__ == "__main__":
    main()
