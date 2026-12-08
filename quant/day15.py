"""Day 15: a 7B model on an 8 GB GPU - Qwen2.5-7B-Instruct-AWQ vs the 1.5B models (bf16 and AWQ).

  check - your four functions below, against hand-worked numbers
  A. Fit: first the 7B with Day 14's flags (it does NOT start - the log says why), then with an explicit
     KV cache size. Weights, KV tokens, and how many requests fit at once
  B. Speed + slots: closed loop 1 / 16 / 64 users, 64-token prompts -> 256 tokens. Running requests and
     preemptions from /metrics. Your max_running() + Day 10 predict_queue_wait_s() vs the measured TTFT
  C. Quality, scored right/wrong this time: 100 GSM8K math word problems + 100 ARC-Challenge science
     questions (multiple choice), greedy, the same questions for every model. Accuracy with a 95% interval
  D. The trade-off: quality vs speed vs capacity, one table and one chart
  -> day15.png, results/day15.json, logs/day15_*.log

YOUR PART: max_running(), extract_number(), extract_choice(), accuracy_ci() below - marked TODO.

Run (Windows, from quant/):  python day15.py     (~15 min; 4 vLLM starts, one of them fails on purpose. Plugged in)
"""
import asyncio
import json
import math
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
sys.path.insert(0, str(ROOT / "vllm"))
sys.path.insert(0, str(ROOT / "loadgen"))
from day8 import MetricsSampler, check_parse, wait_health  # noqa: E402
from day10 import decode_floor_ms, predict_queue_wait_s  # noqa: E402     your Day 10 functions
from loadgen import HEADER, Workload, high_res_timer, row, run, run_closed  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
RESULTS, LOGS, EVALS = HERE / "results", HERE / "logs", HERE / "evals"
URL = "http://127.0.0.1:8000"
SLO_TTFT_MS, SLO_TPOT_MS = 500, 50
BANDWIDTH_GBS = 190
GIB = 2 ** 30

BASE = "--gpu-memory-utilization 0.85 --max-model-len 4096 --max-num-seqs 64 --disable-prefix-caching"
KV_7B_BYTES = int(0.8 * GIB)      # the fix for the 7B: an explicit KV cache size (see NOTES, Day 15 setup)
MODELS = {   # name -> (folder in WSL, extra flags, KV bytes per token)
    "1.5b-bf16": ("~/models/Qwen2.5-1.5B-Instruct", "", 2 * 28 * 2 * 128 * 2),
    "1.5b-awq": ("~/models/Qwen2.5-1.5B-Instruct-AWQ", "", 2 * 28 * 2 * 128 * 2),
    "7b-awq": ("~/models/Qwen2.5-7B-Instruct-AWQ", f"--kv-cache-memory-bytes {KV_7B_BYTES}", 2 * 28 * 4 * 128 * 2),
}
MAX_SEQS = 64
USERS_B = (1, 16, 64)
WL_B = dict(prompt_len=64, max_tokens=256)
TOKENS_PER_REQ = 64 + 256
CTX_B = 64 + 256 // 2
EVAL_USERS = 16


# ---------------------------------------------------------------- YOUR PART

def max_running(kv_tokens: int, tokens_per_request: int, max_num_seqs: int) -> int:
    """TODO: how many requests can run at the same time?

      Two limits, whichever is hit first:
        - the KV cache: each running request needs up to tokens_per_request tokens of KV, and a request
          can't run with part of its KV (round DOWN)
        - max_num_seqs: the scheduler never runs more than this many

      Check: (14_976, 320, 64) -> 46;  (157_696, 320, 64) -> 64;  (1_000, 320, 64) -> 3
    """

    possible = kv_tokens // tokens_per_request
    return min(possible, max_num_seqs)
    


def extract_number(text: str) -> float | None:
    """TODO: the model's final numeric answer to a math word problem, as a float (None if there's no number).

      The prompt asks the model to end with a line "Answer: <number>". Models don't always obey, so:
        1. if the text contains "Answer:", take the first number AFTER the LAST "Answer:"
        2. otherwise take the LAST number anywhere in the text
      Numbers may have commas ("1,250"), a "$" in front, a minus sign, or decimals ("7.5").
      Hint: re.findall(r"-?\\d[\\d,]*\\.?\\d*", s) finds them; remove the commas before float().

      Check: "So 3 + 4 = 7.\\nAnswer: $1,250" -> 1250.0;  "it costs 18 dollars" -> 18.0;
             "Answer: -3.5 apples" -> -3.5;  "no idea" -> None;  "Answer: 12. Then 13" -> 12.0
    """
    # (fixed) single backslashes in a raw string; apply the "Answer:" rule; return ONE float, not the list
    has_answer = "Answer:" in text
    s = text.rsplit("Answer:", 1)[1] if has_answer else text      # the part after the LAST "Answer:"
    nums = re.findall(r"-?\d[\d,]*\.?\d*", s)
    if not nums:
        return None
    pick = nums[0] if has_answer else nums[-1]                      # first after "Answer:", else the last one
    return float(pick.replace(",", ""))


def extract_choice(text: str, labels: list[str]) -> str | None:
    """TODO: which option the model picked in a multiple-choice question (None if it named none of them).

      labels are the valid letters, usually ["A", "B", "C", "D"]. The model is told to reply with the letter
      only, but may say "B", "B.", "(B)", "The answer is B" or "B) Planetary days ...".
      Return the FIRST valid label that appears as a whole word (not the "A" inside "Answer" or "a").
      Hint: re.search(r"\\b(A|B|C|D)\\b", text) - build the pattern from labels.

      Check: ("B", [A..D]) -> "B";  ("(C) days", ..) -> "C";  ("The answer is D.", ..) -> "D";
             ("Answer: A", ..) -> "A";  ("none", ..) -> None
    """
    # (fixed) build the pattern from labels (some ARC questions use 1-4), single backslashes, return the letter
    m = re.search(r"\b(" + "|".join(re.escape(l) for l in labels) + r")\b", text)
    return m.group(1) if m else None


def accuracy_ci(correct: list[bool]) -> tuple[float, float, float]:
    """TODO: accuracy and its 95% interval: (accuracy, low, high).

      With n questions, accuracy p is an estimate: a different 100 questions would give a different p.
      The usual 95% interval is  p +/- 1.96 x sqrt(p x (1 - p) / n).  Clamp low/high to [0, 1].
      This tells you whether two models are really different, or just lucky on these 100 questions.

      Check: 80 right of 100 -> (0.80, 0.7216, 0.8784);  all 10 right -> (1.0, 1.0, 1.0)
    """
    n = len(correct)                                  # (filled by Claude)
    p = sum(correct) / n
    half = 1.96 * math.sqrt(p * (1 - p) / n)
    return p, max(0.0, p - half), min(1.0, p + half)


def check_mine() -> bool:
    L = ["A", "B", "C", "D"]
    try:
        m = (max_running(14_976, 320, 64), max_running(157_696, 320, 64), max_running(1_000, 320, 64))
        n = (extract_number("So 3 + 4 = 7.\nAnswer: $1,250"), extract_number("it costs 18 dollars"),
             extract_number("Answer: -3.5 apples"), extract_number("no idea"), extract_number("Answer: 12. Then 13"))
        c = tuple(extract_choice(t, L) for t in ("B", "(C) days", "The answer is D.", "Answer: A", "none"))
        a, b = accuracy_ci([True] * 80 + [False] * 20), accuracy_ci([True] * 10)
    except NotImplementedError as e:
        print(f"check:  ❌ TODO not done yet: {e}()")
        return False
    except Exception as e:
        print(f"check:  ❌ crashed: {e!r}")
        return False
    ok_m = m == (46, 64, 3)
    ok_n = n == (1250.0, 18.0, -3.5, None, 12.0)
    ok_c = c == ("B", "C", "D", "A", None)
    ok_a = all(abs(x - y) < 1e-3 for x, y in zip(a + b, (0.8, 0.7216, 0.8784, 1, 1, 1)))
    print("max_running:    ", "✅ 46, 64, 3" if ok_m else f"❌ got {m}, want (46, 64, 3)")
    print("extract_number: ", "✅ 1250, 18, -3.5, None, 12" if ok_n else f"❌ got {n}, want (1250.0, 18.0, -3.5, None, 12.0)")
    print("extract_choice: ", "✅ B, C, D, A, None" if ok_c else f"❌ got {c}, want ('B', 'C', 'D', 'A', None)")
    print("accuracy_ci:    ", "✅ 0.80 [0.72, 0.88]; 1.0 [1.0, 1.0]" if ok_a
          else f"❌ got {a} / {b}, want (0.8, 0.7216, 0.8784) / (1.0, 1.0, 1.0)")
    return ok_m and ok_n and ok_c and ok_a


# ---------------------------------------------------------------- vLLM

def start_vllm(tag, path, extra, must_start=True):
    LOGS.mkdir(exist_ok=True)
    log = open(LOGS / f"day15_{tag}.log", "w", encoding="utf-8")
    cmd = (f"source ~/vllm-env/bin/activate && HF_HUB_OFFLINE=1 exec vllm serve {path} --port 8000 "
           f"--served-model-name {tag} {BASE} {extra}")
    p = subprocess.Popen(["wsl", "-e", "bash", "-lc", cmd], stdout=log, stderr=subprocess.STDOUT)
    print(f"\n{'=' * 110}\nstarting vLLM: {tag} {extra}...", flush=True)
    t0 = time.time()
    try:
        wait_health(URL, p, f"vLLM {tag} (see logs/day15_{tag}.log)")
    except RuntimeError:
        if must_start:
            raise
        print(f"  did not start ({time.time() - t0:.0f} s) - as expected", flush=True)
        stop_vllm(p)
        return None
    print(f"  up in {time.time() - t0:.0f} s", flush=True)
    return p


def stop_vllm(p=None):
    subprocess.run(["wsl", "-e", "bash", "-lc", "pkill -INT -f '[v]llm.entrypoints' ; sleep 4 ; "
                    "pkill -9 -f '[v]llm.entrypoints' ; pkill -9 -f 'VLLM::' ; true"], capture_output=True)
    if p:
        p.terminate()
    time.sleep(3)


def log_facts(tag) -> dict:
    t = (LOGS / f"day15_{tag}.log").read_text(encoding="utf-8", errors="replace")
    f = {}
    for k, pat in (("weights_gib", r"Model loading took ([\d.]+) GiB"),
                   ("kv_tokens", r"KV cache size:\s*([\d,]+)\s*tokens"),
                   ("available_kv_gib", r"Available KV cache memory: ([\d.]+) GiB"),
                   ("free_after_warmup_gib", r"Memory after warmup: ([\d.]+) GiB free")):
        m = re.search(pat, t)
        if m:
            f[k] = float(m.group(1).replace(",", ""))
    m = re.findall(r"ValueError: ([^\n]{0,240})", t)
    if m:
        f["error"] = m[-1]
    return f


# ---------------------------------------------------------------- B. speed + slots

def part_b(name):
    print(f"\nB. {name}: {WL_B['prompt_len']}-token prompts -> {WL_B['max_tokens']} tokens\n" + HEADER +
          " | running  waiting  preempt")
    rows = []
    for c in USERS_B:
        random.seed(c)
        with MetricsSampler(URL) as s:
            recs = asyncio.run(run_closed(URL, Workload(model=name, **WL_B), c, max(8, 2 * c)))
        r = {"users": c, "server": s.summary(), **run(recs, SLO_TTFT_MS, SLO_TPOT_MS)}
        sv = r["server"]
        print(row(f"C={c}", r) + f" | {sv['mean_batch']:>7.1f} {sv['max_waiting']:>8.0f} {sv['preemptions']:>8.0f}",
              flush=True)
        rows.append(r)
    return rows


# ---------------------------------------------------------------- C. quality

def load_jsonl(name):
    return [json.loads(x) for x in (EVALS / name).read_text(encoding="utf-8").splitlines() if x.strip()]


GSM = load_jsonl("gsm8k_test_100.jsonl")
ARC = load_jsonl("arc_challenge_test_100.jsonl")


def gsm_prompt(q):
    return f"{q}\nSolve it step by step. Finish with a last line of the form 'Answer: <number>'."


def arc_prompt(r):
    opts = "\n".join(f"{l}. {t}" for l, t in zip(r["labels"], r["choices"]))
    return f"{r['question']}\n{opts}\nReply with the letter of the correct answer only."


async def ask_all(name, prompts, max_tokens):
    sem = asyncio.Semaphore(EVAL_USERS)
    async with httpx.AsyncClient(timeout=None) as c:
        async def one(p):
            async with sem:
                r = await c.post(f"{URL}/v1/chat/completions", json={
                    "model": name, "messages": [{"role": "user", "content": p}], "max_tokens": max_tokens,
                    "temperature": 0})
                ch = r.json()["choices"][0]
                return ch["message"]["content"] or "", ch.get("finish_reason")
        return await asyncio.gather(*(one(p) for p in prompts))


def part_c(name):
    t0 = time.time()
    g = asyncio.run(ask_all(name, [gsm_prompt(r["question"]) for r in GSM], 512))
    a = asyncio.run(ask_all(name, [arc_prompt(r) for r in ARC], 8))
    gsm_ok = []
    for r, (text, _) in zip(GSM, g):
        x = extract_number(text)
        gsm_ok.append(x is not None and abs(x - float(r["answer"])) < 1e-6)
    arc_ok = [extract_choice(text, r["labels"]) == r["answer"] for r, (text, _) in zip(ARC, a)]
    out = {"gsm": accuracy_ci(gsm_ok), "arc": accuracy_ci(arc_ok), "gsm_ok": gsm_ok, "arc_ok": arc_ok,
           "gsm_text": [t for t, _ in g], "arc_text": [t for t, _ in a],
           "gsm_cut": sum(fr == "length" for _, fr in g), "seconds": time.time() - t0}
    print(f"\nC. {name}: GSM8K {out['gsm'][0]:.0%} [{out['gsm'][1]:.0%}, {out['gsm'][2]:.0%}]  "
          f"ARC {out['arc'][0]:.0%} [{out['arc'][1]:.0%}, {out['arc'][2]:.0%}]  "
          f"({out['gsm_cut']} math answers hit the 512-token limit; {out['seconds']:.0f} s)", flush=True)
    return out


# ---------------------------------------------------------------- report

def report(res, facts, default_7b):
    print("\n" + "=" * 110 + "\nA. FIT\n")
    print(f"  7B with Day 14's flags: weights {default_7b.get('weights_gib', 0):.2f} GiB, KV memory "
          f"{default_7b.get('available_kv_gib', 0):.2f} GiB available -> did not start:\n    {default_7b.get('error', '?')}")
    print(f"\n{'model':>10} | {'weights GiB':>11} {'KV tokens':>9} {'KV KB/token':>11} | {'max running (320-tok)':>21}")
    for m, (_, _, kvb) in MODELS.items():
        f = facts[m]
        print(f"{m:>10} | {f['weights_gib']:>11.2f} {f['kv_tokens']:>9,.0f} {kvb / 1024:>11.0f} | "
              f"{max_running(int(f['kv_tokens']), TOKENS_PER_REQ, MAX_SEQS):>21}")

    print("\nB. SPEED AND SLOTS (64 -> 256 tokens)\n")
    print(f"{'model':>10} | {'TPOT 1 user':>11} {'floor':>6} | {'TPOT 16':>7} {'TPOT 64':>7} | {'req/s @64':>9} | "
          f"{'pred running':>12} {'measured':>8} {'preempt':>7} | {'pred wait s':>11} {'TTFT p50 s':>10}")
    for m, (_, _, kvb) in MODELS.items():
        b, f = res[m]["B"], facts[m]
        fl = decode_floor_ms(f["weights_gib"] * GIB, kvb, 1, CTX_B, BANDWIDTH_GBS)
        slots = max_running(int(f["kv_tokens"]), TOKENS_PER_REQ, MAX_SEQS)
        service = b[-1]["tpot_ms"]["p50"] * WL_B["max_tokens"] / 1000
        wait = predict_queue_wait_s(64, slots, service)
        res[m]["B_pred"] = {"slots": slots, "wait_s": wait, "floor_1_ms": fl}
        print(f"{m:>10} | {b[0]['tpot_ms']['p50']:>11.1f} {fl:>6.1f} | {b[1]['tpot_ms']['p50']:>7.1f} "
              f"{b[2]['tpot_ms']['p50']:>7.1f} | {b[2]['req_per_s']:>9.2f} | {slots:>12} {b[2]['server']['mean_batch']:>8.1f} "
              f"{b[2]['server']['preemptions']:>7.0f} | {wait:>11.1f} {b[2]['ttft_ms']['p50'] / 1000:>10.1f}")

    print("\nC. QUALITY (100 questions each, 95% interval)\n")
    for m in MODELS:
        c = res[m]["C"]
        print(f"{m:>10} | GSM8K {c['gsm'][0]:>4.0%} [{c['gsm'][1]:.0%}-{c['gsm'][2]:.0%}] | "
              f"ARC {c['arc'][0]:>4.0%} [{c['arc'][1]:.0%}-{c['arc'][2]:.0%}]")
    big, small = res["7b-awq"]["C"], res["1.5b-awq"]["C"]
    i = next((k for k in range(len(GSM)) if big["gsm_ok"][k] and not small["gsm_ok"][k]), None)
    if i is not None:
        print(f"\n  a problem the 7B got right and the 1.5B-AWQ got wrong (answer {GSM[i]['answer']}):\n"
              f"    {GSM[i]['question'][:200]!r}\n    1.5b-awq ends: {small['gsm_text'][i][-160:]!r}\n"
              f"    7b-awq ends:   {big['gsm_text'][i][-160:]!r}")

    print("\nD. THE TRADE-OFF\n")
    print(f"{'model':>10} | {'GSM8K':>5} {'ARC':>4} | {'TPOT 1 user':>11} | {'req/s @64':>9} | {'weights GiB':>11} "
          f"{'KV tokens':>9}")
    for m in MODELS:
        c, b, f = res[m]["C"], res[m]["B"], facts[m]
        print(f"{m:>10} | {c['gsm'][0]:>5.0%} {c['arc'][0]:>4.0%} | {b[0]['tpot_ms']['p50']:>8.1f} ms | "
              f"{b[2]['req_per_s']:>9.2f} | {f['weights_gib']:>11.2f} {f['kv_tokens']:>9,.0f}")


def chart(res, facts):
    names = list(MODELS)
    cols = {"1.5b-bf16": "C0", "1.5b-awq": "C1", "7b-awq": "C3"}
    fig, ax = plt.subplots(1, 4, figsize=(22, 5))
    w = [facts[m]["weights_gib"] for m in names]
    kv = [facts[m]["kv_tokens"] * MODELS[m][2] / GIB for m in names]
    ax[0].bar(names, w, color="C7", label="weights")
    ax[0].bar(names, kv, bottom=w, color="C9", label="KV cache")
    for i, m in enumerate(names):
        ax[0].text(i, w[i] + kv[i] + 0.05, f"{facts[m]['kv_tokens'] / 1000:.0f}K tokens", ha="center", fontsize=9)
    ax[0].set(title="GPU memory: weights + KV cache", ylabel="GiB")
    ax[0].legend(fontsize=8)

    for m in names:
        b = res[m]["B"]
        ax[1].plot([r["users"] for r in b], [r["tpot_ms"]["p50"] for r in b], "o-", color=cols[m], label=m)
    ax[1].set(title="Decode step (TPOT p50)", xlabel="users", ylabel="ms", xscale="log")
    ax[1].set_xticks(USERS_B)
    ax[1].set_xticklabels([str(x) for x in USERS_B])
    ax[1].legend(fontsize=8)

    x = range(len(names))
    for k, (key, off, col) in enumerate((("gsm", -0.2, "C4"), ("arc", 0.2, "C5"))):
        acc = [res[m]["C"][key] for m in names]
        ax[2].bar([i + off for i in x], [a[0] * 100 for a in acc], 0.4, color=col, label="GSM8K (math)" if k == 0 else "ARC (science)",
                  yerr=[[100 * (a[0] - a[1]) for a in acc], [100 * (a[2] - a[0]) for a in acc]], capsize=4)
    ax[2].set_xticks(list(x))
    ax[2].set_xticklabels(names)
    ax[2].set(title="Accuracy, 100 questions each (bars = 95% interval)", ylabel="% correct", ylim=(0, 105))
    ax[2].legend(fontsize=8)

    for m in names:
        cap, acc = res[m]["B"][2]["req_per_s"], res[m]["C"]["gsm"][0] * 100
        ax[3].scatter(cap, acc, s=120, color=cols[m])
        ax[3].annotate(f"{m}\nTPOT {res[m]['B'][0]['tpot_ms']['p50']:.0f} ms", (cap, acc), textcoords="offset points",
                       xytext=(8, -4), fontsize=9)
    ax[3].set(title="The trade-off: quality vs capacity", xlabel="capacity at 64 users (req/s)", ylabel="GSM8K %")
    fig.suptitle("Day 15: Qwen2.5-7B-AWQ vs 1.5B on an 8 GB RTX 3050 (vLLM)")
    fig.tight_layout()
    fig.savefig(HERE / "day15.png", dpi=120)
    print(f"\nsaved {HERE / 'day15.png'}")


def main():
    high_res_timer()
    if not (check_parse() and check_mine()):
        return
    res, facts = {}, {}
    path7 = MODELS["7b-awq"][0]
    start_vllm("7b-default", path7, "", must_start=False)              # A: Day 14's flags - expected to fail
    default_7b = log_facts("7b-default")
    print(f"A. 7B, Day 14's flags: weights {default_7b.get('weights_gib', 0):.2f} GiB, KV memory available "
          f"{default_7b.get('available_kv_gib', 0):.2f} GiB -> {default_7b.get('error', 'no error?')[:160]}", flush=True)
    for m, (path, extra, kvb) in MODELS.items():
        p = start_vllm(m, path, extra)
        try:
            facts[m] = log_facts(m)
            f = facts[m]
            print(f"A. {m}: weights {f['weights_gib']:.2f} GiB, KV cache {f['kv_tokens']:,.0f} tokens -> your "
                  f"max_running: {max_running(int(f['kv_tokens']), TOKENS_PER_REQ, MAX_SEQS)} requests of "
                  f"{TOKENS_PER_REQ} tokens", flush=True)
            res[m] = {"B": part_b(m), "C": part_c(m)}
        finally:
            stop_vllm(p)
    report(res, facts, default_7b)
    chart(res, facts)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "day15.json").write_text(json.dumps({"facts": facts, "default_7b": default_7b, **res}, indent=1))
    print(f"saved {RESULTS / 'day15.json'}")


if __name__ == "__main__":
    main()
