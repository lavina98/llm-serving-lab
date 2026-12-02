"""Day 9: PagedAttention and KV cache math, on a real chat model (Qwen2.5-1.5B-Instruct, bf16).

  check - your kv_bytes_per_token() and predict_kv_tokens(), against hand-worked numbers
  A. Prediction vs vLLM: your predicted KV cache size (tokens) vs what vLLM's startup log reports
  B. Squeeze the KV cache: cap it at 128 blocks x 64 tokens = 8,192 tokens, then send 4 -> 64 users with
     512-token prompts and 256 output tokens (each needs up to 768 tokens of KV). Watch running / waiting /
     KV use / preemptions from /metrics (your Day 8 parse_metrics), and what that does to TTFT and TPOT
  C. Same load with the full KV cache: the difference is what KV memory buys you
  -> day9.png, results/day9.json, logs/day9_*.log

YOUR PART: kv_bytes_per_token() and predict_kv_tokens() below - marked TODO. (parse_metrics comes from day8.py.)

Run (Windows, from vllm/):  python day9.py     (~12 min; starts and stops vLLM itself. Plugged in)
"""
import asyncio
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import httpx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "loadgen"))
from day8 import MetricsSampler, check_parse, wait_health  # noqa: E402
from loadgen import HEADER, Workload, high_res_timer, row, run, run_closed  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
RESULTS, LOGS = HERE / "results", HERE / "logs"
URL = "http://127.0.0.1:8000"
SLO_TTFT_MS, SLO_TPOT_MS = 500, 50
MODEL_DIR = "~/models/Qwen2.5-1.5B-Instruct"        # in WSL (copied there by Claude)
GPU_UTIL, MAX_LEN = 0.85, 4096
SQUEEZE_BLOCKS, BLOCK = 128, 64                   # vLLM 0.34 uses 64-token blocks
WL = Workload(prompt_len=512, max_tokens=256, model="qwen")
USERS = (4, 8, 16, 32, 64)

# Qwen2.5-1.5B-Instruct's config.json (the parts that matter)
QWEN = {"num_hidden_layers": 28, "num_attention_heads": 12, "num_key_value_heads": 2, "hidden_size": 1536,
        "torch_dtype": "bfloat16", "params_billion": 1.54}
GPT2 = {"num_hidden_layers": 12, "num_attention_heads": 12, "num_key_value_heads": 12, "hidden_size": 768,
        "torch_dtype": "bfloat16", "params_billion": 0.124}


# ---------------------------------------------------------------- YOUR PART: KV cache math

def kv_bytes_per_token(cfg: dict) -> int:
    """TODO: bytes of KV cache ONE token takes, across the whole model.

      Every layer stores a K vector and a V vector for every token.
      Each is (num_key_value_heads x head_dim) numbers, head_dim = hidden_size / num_attention_heads.
      bf16 = 2 bytes per number.
          bytes/token = 2 (K and V) x layers x kv_heads x head_dim x 2 bytes

      GPT-2: 2 x 12 x 12 x 64 x 2 = 36,864 B ≈ 36 KB (our Week 1 number).
      Qwen2.5 uses GROUPED-QUERY ATTENTION: 12 query heads share only 2 K/V heads. Watch what that does.
    """
    head_dim = cfg["hidden_size"] // cfg["num_attention_heads"]
    return 2 * cfg["num_hidden_layers"] * cfg["num_key_value_heads"] * head_dim * 2   # K+V x layers x kv heads x dim x bf16


def predict_kv_tokens(cfg: dict, gpu_gb: float, gpu_util: float, overhead_gb: float) -> int:
    """TODO: how many tokens of KV cache will vLLM make room for?

      vLLM's budget = gpu_gb x gpu_util. From it, it subtracts
          the weights:   params_billion x 1e9 x 2 bytes (bf16)
          the overhead:  activations for the biggest batch it profiles + CUDA graphs ≈ overhead_gb
      and EVERYTHING LEFT becomes KV cache, carved into fixed-size blocks (64 tokens in vLLM 0.34; the paper used 16).
          tokens = (budget - weights - overhead) / kv_bytes_per_token(cfg)
      Use 1 GB = 1e9 bytes here. (vLLM's own log uses GiB: 1 GiB = 2^30 = 1.074e9 bytes.)
    """
    budget = gpu_gb * gpu_util * 1e9
    weights = cfg["params_billion"] * 1e9 * 2
    return int((budget - weights - overhead_gb * 1e9) / kv_bytes_per_token(cfg))


def check_math() -> bool:
    try:
        g, q = kv_bytes_per_token(GPT2), kv_bytes_per_token(QWEN)
        p = predict_kv_tokens(QWEN, 8.0, 0.85, 0.5)
    except NotImplementedError as e:
        print(f"math check:   ❌ {e}")
        return False
    except Exception as e:
        print(f"math check:   ❌ crashed: {e!r}")
        return False
    want_p = int((8.0 * 0.85 - 1.54 * 2 - 0.5) * 1e9 / 28672)
    ok = g == 36864 and q == 28672 and abs(p - want_p) <= 1
    print("math check:  ", f"✅ GPT-2 {g:,} B/token, Qwen2.5-1.5B {q:,} B/token, 8 GB at 0.85 -> {p:,} tokens" if ok
          else f"❌ GPT-2 {g} (want 36,864), Qwen {q} (want 28,672), predicted {p} (want {want_p:,}; "
               f"head_dim = hidden_size / num_attention_heads, then use num_key_value_heads)")
    return ok


# ---------------------------------------------------------------- vLLM

def start_vllm(tag, extra=""):
    LOGS.mkdir(exist_ok=True)
    log = open(LOGS / f"day9_{tag}.log", "w", encoding="utf-8")
    cmd = (f"source ~/vllm-env/bin/activate && HF_HUB_OFFLINE=1 exec vllm serve {MODEL_DIR} --port 8000 --served-model-name qwen "
           f"--gpu-memory-utilization {GPU_UTIL} --max-model-len {MAX_LEN} --disable-prefix-caching {extra}")
    p = subprocess.Popen(["wsl", "-e", "bash", "-lc", cmd], stdout=log, stderr=subprocess.STDOUT)
    print(f"starting vLLM ({tag}) ...", flush=True)
    wait_health(URL, p, f"vLLM {tag} (see logs/day9_{tag}.log)")
    return p


def stop_vllm(p):
    subprocess.run(["wsl", "-e", "bash", "-lc", "pkill -INT -f '[v]llm serve' ; sleep 4; pkill -9 -f '[v]llm serve' ; true"],
                   capture_output=True)
    p.terminate()
    time.sleep(3)


def log_facts(tag) -> dict:
    t = (LOGS / f"day9_{tag}.log").read_text(encoding="utf-8", errors="replace")
    f = {}
    for k, pat in (("kv_tokens", r"KV cache size:\s*([\d,]+)\s*tokens"),
                   ("max_concurrency", r"Maximum concurrency for [\d,]+ tokens per request:\s*([\d.]+)x"),
                   ("kv_gib", r"Available KV cache memory:\s*([\d.]+)\s*GiB"),
                   ("weights_gib", r"Model loading took\s*([\d.]+)\s*GiB"),
                   ("blocks", r"num_gpu_blocks=([\d,]+)"),
                   ("extended_blocks", r"Extended KV cache to ([\d,]+) blocks")):
        m = re.search(pat, t)
        if m:
            f[k] = float(m.group(1).replace(",", ""))
    return f


def sweep(tag):
    print(f"\n{tag}: 512-token prompts -> 256 tokens\n" + HEADER + " | running  max wait  max KV%  preempt")
    rows = []
    for c in USERS:
        random.seed(c)
        with MetricsSampler(URL) as s:
            recs = asyncio.run(run_closed(URL, WL, c, max(16, 2 * c)))
        st, r = s.summary(), run(recs, SLO_TTFT_MS, SLO_TPOT_MS)
        print(row(f"C={c}", r) + f" | {st['mean_batch']:>7.1f} {st['max_waiting']:>9.0f} {st['max_kv_pct']:>7.0f}% "
              f"{st['preemptions']:>8.0f}")
        rows.append({"users": c, "server": st, **r})
    return rows


def chart(squeeze, full, facts_sq):
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    for lab, d, col in (("KV capped at 8,192 tokens", squeeze, "C3"), ("full KV cache", full, "C2")):
        ax[0].plot(USERS, [r["server"]["mean_batch"] for r in d], "o-", color=col, label=lab)
        ax[1].plot(USERS, [r["ttft_ms"]["p50"] for r in d], "o-", color=col, label=lab)
        ax[2].plot(USERS, [r["output_tok_per_s"] for r in d], "o-", color=col, label=lab)
    cap = SQUEEZE_BLOCKS * BLOCK / (WL.prompt_len + WL.max_tokens)
    ax[0].axhline(cap, ls=":", color="C3", lw=0.8)
    ax[0].text(USERS[0], cap, f" 8,192 / 768 = {cap:.1f} requests", va="bottom", fontsize=8, color="C3")
    ax[0].set(title="Requests running at once (mean)", xlabel="users", ylabel="running")
    ax[1].set(title="TTFT p50: queueing for KV space", xlabel="users", ylabel="ms", yscale="log")
    ax[2].set(title="Output tokens/s", xlabel="users", ylabel="tok/s")
    for a in ax:
        a.set_xscale("log")
        a.set_xticks(USERS)
        a.set_xticklabels([str(u) for u in USERS])
        a.legend()
    fig.suptitle("Day 9: KV cache capacity limits the batch (Qwen2.5-1.5B-Instruct, vLLM, RTX 3050)")
    fig.tight_layout()
    fig.savefig(HERE / "day9.png", dpi=120)
    print(f"\nsaved {HERE / 'day9.png'}")


def main():
    high_res_timer()
    if not (check_parse() and check_math()):
        return
    pred = predict_kv_tokens(QWEN, 8.0, GPU_UTIL, 0.5)

    p = start_vllm("full")
    try:
        full_facts = log_facts("full")
        got = full_facts.get("kv_tokens")
        print("\n" + "=" * 110 + "\nA. YOUR PREDICTION vs vLLM's STARTUP LOG\n")
        print(f"  predicted KV cache: {pred:,} tokens  ({kv_bytes_per_token(QWEN):,} B/token)")
        print(f"  vLLM says:          {got:,.0f} tokens   (weights {full_facts.get('weights_gib', '?')} GiB, "
              f"KV {full_facts.get('kv_gib', '?')} GiB, max concurrency at {MAX_LEN:,} tokens: "
              f"{full_facts.get('max_concurrency', '?')}x)" if got else "  vLLM's log line not found (see logs)")
        print("\n" + "=" * 110 + "\nC. FULL KV CACHE")
        full = sweep("full KV cache")
    finally:
        stop_vllm(p)

    p = start_vllm("squeeze", f"--num-gpu-blocks-override {SQUEEZE_BLOCKS}")
    try:
        sq_facts = log_facts("squeeze")
        print("\n" + "=" * 110 + f"\nB. KV CACHE CAPPED: {SQUEEZE_BLOCKS} blocks x {BLOCK} = "
              f"{SQUEEZE_BLOCKS * BLOCK:,} tokens (a request needs up to 768)")
        squeeze = sweep("KV capped")
    finally:
        stop_vllm(p)

    chart(squeeze, full, sq_facts)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "day9.json").write_text(json.dumps({"predicted_kv_tokens": pred, "full_facts": full_facts,
                                                   "squeeze_facts": sq_facts, "full": full, "squeeze": squeeze},
                                                  indent=1))
    print(f"saved {RESULTS / 'day9.json'}")


if __name__ == "__main__":
    main()
