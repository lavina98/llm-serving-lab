"""Day 1: the anatomy of ONE LLM request - where the time goes, before we try to serve many.

  A. One request    - every token's timestamp -> TTFT, TPOT, ITL, end-to-end latency
  B. Prompt length  - TTFT vs TPOT as the prompt grows (the cost of prefill vs decode)
  C. Output length  - how much of a request is prefill and how much is decode
  D. A queue of 8   - 8 users arrive at once; the server handles one request at a time
  E. Chart          -> anatomy.png, results/day1.json

The four latency metrics every serving benchmark reports (vLLM, TensorRT-LLM, Triton, ...):
  TTFT - time to first token: arrival -> first token = queueing + prefill.   "When does text start appearing?"
  ITL  - inter-token latency: the gap between two consecutive tokens. One number per gap.
  TPOT - time per output token: (E2E - TTFT) / (n - 1) = one request's average ITL.   "How fast does it stream?"
  E2E  - end-to-end latency: arrival -> last token = TTFT + TPOT x (n - 1)

YOUR PART: generate_stream() and request_metrics() - marked TODO.
generate_stream() becomes the core of the naive server on Day 3, so write it carefully.

Run:  python anatomy.py      (~1 min; downloads GPT-2 the first time)
"""
import json
import statistics
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).parent
RESULTS = HERE / "results"
DEV, DTYPE = "cuda", torch.bfloat16      # serving runs in 16-bit (Month 1, Day 10)

PROMPT_LENS = (32, 128, 256, 512, 896)   # GPT-2's context window is 1024 = prompt + output
OUTPUT_LENS = (16, 64, 256, 512)
QUEUE_USERS = 8


# ---------------------------------------------------------------- YOUR PART

@torch.no_grad()
def generate_stream(model, ids: torch.Tensor, max_new_tokens: int):
    """TODO: stream a greedy generation one token at a time. This is a Python GENERATOR: use `yield`.

        ids:            (1, T) prompt token ids, already on the GPU
        max_new_tokens: how many tokens to produce. We ignore end-of-text, as benchmarks do,
                        so every request produces exactly this many tokens.
        yields:         each new token as a plain Python int, the moment it is ready

      It's your Month 1 Day 11 prefill() + decode_step(), turned into a stream:
      1. PREFILL: out = model(ids, use_cache=True)
                  nxt = greedy pick from the LAST position, shape (1, 1)
                  cache = out.past_key_values
      2. yield int(nxt)
             int() copies the token to the CPU, so it WAITS for the GPU to finish. The caller records the
             time right after each yield, so that time is when the token really exists. A real server has
             to do this copy anyway, to turn the id into text and send it to the user.
      3. DECODE: repeat (max_new_tokens - 1) times: feed only nxt plus the cache, pick the next token, yield it.

      Mini example of a generator:
          def count(n):
              for i in range(n):
                  yield i
          for x in count(3): print(x)    # 0 1 2 - each value arrives as soon as it is yielded
    """
    # PREFILL: the whole prompt in one pass
    out = model(ids, use_cache=True)                            # out.logits: (1, T, vocab)
    nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)    # last position (1, vocab) -> token id (1, 1)
    cache = out.past_key_values                                 # K, V for all T prompt tokens

    yield int(nxt)                                              # token 1 (int() waits for the GPU)

    # DECODE: one token per pass; prefill already produced token 1, so max_new_tokens - 1 more
    for _ in range(max_new_tokens - 1):
        out = model(nxt, past_key_values=cache, use_cache=True)    # input: only the newest token, (1, 1)
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)    # out.logits: (1, 1, vocab) -> (1, 1)
        cache = out.past_key_values                                 # now holds one more token

        yield int(nxt)


def request_metrics(t_arrival: float, token_times: list[float]) -> dict:
    """TODO: turn one request's timestamps into the latency metrics, all in MILLISECONDS.

        t_arrival:   time.perf_counter() when the request arrived (seconds)
        token_times: time.perf_counter() when each output token was ready, in order (seconds)
        returns:     {"ttft_ms": float, "tpot_ms": float, "itl_ms": list[float], "e2e_ms": float, "n_tokens": int}

      - ttft = first token time - arrival
      - e2e  = last token time - arrival
      - itl  = the gaps between consecutive token times: n tokens -> n - 1 gaps
      - tpot = (e2e - ttft) / (n - 1). With only 1 token there are no gaps: use 0.0
      seconds -> ms: x 1000

      Example: arrival 0.0, tokens at 0.020, 0.025, 0.031 (seconds)
               -> ttft 20, itl [5, 6], e2e 31, tpot (31 - 20) / 2 = 5.5, n_tokens 3
    """

    n = len(token_times)
    ttft = (token_times[0] - t_arrival) * 1000                 # seconds -> ms
    e2e = (token_times[-1] - t_arrival) * 1000
    itl = [(token_times[i+1] - token_times[i]) * 1000 for i in range(0, n - 1)]
    tpot = (e2e - ttft) / (n - 1) if n > 1 else 0.0            # 1 token -> no gaps
    return {
        "ttft_ms": ttft,
        "tpot_ms": tpot,
        "itl_ms": itl,
        "e2e_ms": e2e,
        "n_tokens": n,
    }


# ---------------------------------------------------------------- helpers (boilerplate)

# Opening of "Pride and Prejudice" (public domain), repeated to make prompts of any length.
TEXT = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in "
    "want of a wife. However little known the feelings or views of such a man may be on his first entering a "
    "neighbourhood, this truth is so well fixed in the minds of the surrounding families, that he is considered "
    "the rightful property of some one or other of their daughters. My dear Mr. Bennet, said his lady to him one "
    "day, have you heard that Netherfield Park is let at last? Mr. Bennet replied that he had not. "
)


def load():
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2", torch_dtype=DTYPE).to(DEV).eval()
    return model, tok


def prompt_ids(tok, n: int) -> torch.Tensor:
    """The first n tokens of TEXT (repeated as needed), as (1, n) on the GPU."""
    one = tok(TEXT)["input_ids"]
    ids = (one * (n // len(one) + 1))[:n]
    return torch.tensor([ids], device=DEV)


def run_request(model, ids, n_new: int, t_arrival: float | None = None):
    """Serve one request; return (token ids, token timestamps, arrival time)."""
    t_arrival = time.perf_counter() if t_arrival is None else t_arrival
    toks, times = [], []
    for t in generate_stream(model, ids, n_new):
        times.append(time.perf_counter())
        toks.append(t)
    assert len(toks) == n_new, f"generate_stream yielded {len(toks)} tokens, expected {n_new}"
    assert all(isinstance(t, int) for t in toks), "yield plain ints: int(nxt)"
    return toks, times, t_arrival


def pct(xs, p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def check_metrics():
    m = request_metrics(0.0, [0.020, 0.025, 0.031])
    ok = (abs(m["ttft_ms"] - 20) < 1e-6 and abs(m["e2e_ms"] - 31) < 1e-6 and abs(m["tpot_ms"] - 5.5) < 1e-6
          and [round(x, 6) for x in m["itl_ms"]] == [5, 6] and m["n_tokens"] == 3)
    one = request_metrics(0.0, [0.010])
    ok = ok and one["tpot_ms"] == 0.0 and one["itl_ms"] == [] and abs(one["ttft_ms"] - 10) < 1e-6
    print("request_metrics check:", "✅ matches the docstring example" if ok else f"❌ got {m} and {one}")
    return ok


# ---------------------------------------------------------------- A. one request

def part_a(model, tok):
    T, N = 256, 128
    print("=" * 84, f"\nA. ONE REQUEST: {T}-token prompt -> {N} new tokens  (GPT-2, bf16, batch 1)\n")
    ids = prompt_ids(tok, T)
    toks, times, t0 = run_request(model, ids, N)
    m = request_metrics(t0, times)
    itl = m["itl_ms"]
    print(f"TTFT {m['ttft_ms']:.1f} ms | TPOT {m['tpot_ms']:.2f} ms | E2E {m['e2e_ms']:.1f} ms | "
          f"{m['n_tokens']} tokens -> {m['n_tokens'] / m['e2e_ms'] * 1000:.0f} tokens/s for this user")
    print(f"ITL  p50 {pct(itl, 50):.2f} | p99 {pct(itl, 99):.2f} | max {max(itl):.2f} ms   "
          f"(the gaps the user actually feels; a single slow gap = a visible stutter)")
    print(f"check: TTFT + TPOT x (n-1) = {m['ttft_ms'] + m['tpot_ms'] * (m['n_tokens'] - 1):.1f} ms  vs  E2E {m['e2e_ms']:.1f} ms")
    print(f"\nprompt ends: {tok.decode(ids[0])[-70:]!r}")
    print(f"generated:   {tok.decode(toks[:40])!r}")
    return {"prompt_len": T, "n_new": N, **m, "token_times_ms": [(t - t0) * 1000 for t in times]}


# ---------------------------------------------------------------- B. prompt length

def part_b(model, tok, n_new=64, repeats=3):
    print("\n" + "=" * 84, f"\nB. PROMPT LENGTH: TTFT vs TPOT ({n_new} new tokens, median of {repeats})\n")
    print(f"{'prompt':>7} | {'TTFT ms':>8} | {'TTFT ms / prompt token':>22} | {'TPOT ms':>8}")
    rows = []
    for T in PROMPT_LENS:
        ids = prompt_ids(tok, T)
        ms = []
        for _ in range(repeats):
            _, times, t0 = run_request(model, ids, n_new)
            ms.append(request_metrics(t0, times))
        ttft = statistics.median(x["ttft_ms"] for x in ms)
        tpot = statistics.median(x["tpot_ms"] for x in ms)
        rows.append({"prompt_len": T, "ttft_ms": ttft, "tpot_ms": tpot})
        print(f"{T:>7} | {ttft:>8.1f} | {ttft / T:>22.3f} | {tpot:>8.2f}")
    a, b = rows[0], rows[-1]
    print(f"\n{b['prompt_len'] // a['prompt_len']}x the prompt -> TTFT {b['ttft_ms'] / a['ttft_ms']:.1f}x, "
          f"TPOT {b['tpot_ms'] / a['tpot_ms']:.2f}x")
    return rows


# ---------------------------------------------------------------- C. output length

def part_c(model, tok, T=128):
    print("\n" + "=" * 84, f"\nC. OUTPUT LENGTH: where does a request's time go? ({T}-token prompt)\n")
    print(f"{'output':>7} | {'E2E ms':>8} | {'prefill (TTFT)':>14} | {'decode':>8} | {'% prefill':>9}")
    ids = prompt_ids(tok, T)
    rows = []
    for N in OUTPUT_LENS:
        _, times, t0 = run_request(model, ids, N)
        m = request_metrics(t0, times)
        dec = m["e2e_ms"] - m["ttft_ms"]
        rows.append({"n_new": N, "e2e_ms": m["e2e_ms"], "ttft_ms": m["ttft_ms"], "decode_ms": dec})
        print(f"{N:>7} | {m['e2e_ms']:>8.1f} | {m['ttft_ms']:>11.1f} ms | {dec:>8.1f} | {m['ttft_ms'] / m['e2e_ms']:>8.1%}")
    return rows


# ---------------------------------------------------------------- D. a queue

def part_d(model, tok, T=256, N=64):
    print("\n" + "=" * 84, f"\nD. A QUEUE: {QUEUE_USERS} users arrive at the same moment; one request at a time (FIFO)\n"
          f"   each: {T}-token prompt -> {N} tokens\n")
    ids = prompt_ids(tok, T)
    t_arrival = time.perf_counter()                 # everyone arrives now
    rows = []
    for u in range(QUEUE_USERS):
        _, times, _ = run_request(model, ids, N, t_arrival=t_arrival)
        m = request_metrics(t_arrival, times)
        rows.append({"user": u + 1, "ttft_ms": m["ttft_ms"], "e2e_ms": m["e2e_ms"], "tpot_ms": m["tpot_ms"]})
    total_s = (time.perf_counter() - t_arrival)
    print(f"{'user':>5} | {'TTFT ms':>8} | {'E2E ms':>8} | {'TPOT ms':>8}")
    for r in rows:
        print(f"{r['user']:>5} | {r['ttft_ms']:>8.1f} | {r['e2e_ms']:>8.1f} | {r['tpot_ms']:>8.2f}")
    ttfts = [r["ttft_ms"] for r in rows]
    print(f"\nTTFT: user 1 {ttfts[0]:.0f} ms, user {QUEUE_USERS} {ttfts[-1]:.0f} ms ({ttfts[-1] / ttfts[0]:.0f}x), "
          f"mean {statistics.mean(ttfts):.0f} ms")
    print(f"TPOT is the same for everyone - the queue only hurts TTFT.")
    print(f"server throughput: {QUEUE_USERS * N / total_s:.0f} tokens/s  (one sequence at a time)")
    return {"rows": rows, "throughput_tok_s": QUEUE_USERS * N / total_s}


# ---------------------------------------------------------------- E. chart

def chart(a, b, c, d):
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))

    t = a["token_times_ms"]
    ax[0, 0].plot(t, range(1, len(t) + 1), ".", ms=3)
    ax[0, 0].axvline(a["ttft_ms"], color="C3", ls="--", label=f"TTFT {a['ttft_ms']:.0f} ms")
    ax[0, 0].set(title=f"A. One request: when each token arrived", xlabel="ms since arrival", ylabel="tokens received")
    ax[0, 0].legend()

    x = [r["prompt_len"] for r in b]
    ax[0, 1].plot(x, [r["ttft_ms"] for r in b], "o-", label="TTFT (prefill)")
    ax[0, 1].plot(x, [r["tpot_ms"] for r in b], "s-", label="TPOT (decode)")
    ax[0, 1].set(title="B. Prompt length", xlabel="prompt tokens", ylabel="ms", ylim=(0, None))
    ax[0, 1].legend()

    lbl = [str(r["n_new"]) for r in c]
    ax[1, 0].bar(lbl, [r["ttft_ms"] for r in c], label="prefill (TTFT)")
    ax[1, 0].bar(lbl, [r["decode_ms"] for r in c], bottom=[r["ttft_ms"] for r in c], label="decode")
    ax[1, 0].set(title="C. Where a request's time goes", xlabel="output tokens", ylabel="ms")
    ax[1, 0].legend()

    u = [r["user"] for r in d["rows"]]
    ax[1, 1].bar(u, [r["e2e_ms"] for r in d["rows"]], color="C7", alpha=0.5, label="E2E")
    ax[1, 1].bar(u, [r["ttft_ms"] for r in d["rows"]], label="TTFT (mostly waiting)")
    ax[1, 1].set(title=f"D. {QUEUE_USERS} users at once, served one at a time", xlabel="user (arrival order)", ylabel="ms")
    ax[1, 1].legend()

    fig.suptitle("Day 1: anatomy of an LLM request (GPT-2 124M, bf16, RTX 3050)")
    fig.tight_layout()
    fig.savefig(HERE / "anatomy.png", dpi=120)
    print(f"\nsaved {HERE / 'anatomy.png'}")


def main():
    if not check_metrics():
        return
    model, tok = load()
    try:
        run_request(model, prompt_ids(tok, 64), 16)    # warm-up: CUDA init, kernel selection
    except NotImplementedError:
        print("generate_stream() is still a TODO")
        return
    a, b, c, d = part_a(model, tok), part_b(model, tok), part_c(model, tok), part_d(model, tok)
    chart(a, b, c, d)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "day1.json").write_text(json.dumps(
        {"gpu": torch.cuda.get_device_name(), "dtype": str(DTYPE), "A": a, "B": b, "C": c, "D": d}, indent=1))
    print(f"saved {RESULTS / 'day1.json'}")


if __name__ == "__main__":
    main()
