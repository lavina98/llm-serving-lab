# Week 1 · Build a tiny serving engine

**Days 1–7.** Goal: build the core of an LLM server myself on GPT-2 (124M), so that vLLM in Week 2 is a set of answers to problems I've already hit, not a black box.

The question this week answers: **when many users send requests at once, how should the server schedule the GPU?**

| Day | Work | Status |
|---|---|---|
| 1 | Anatomy of one request: prefill vs decode, TTFT / TPOT / ITL / E2E (`anatomy.py`) | ✅ |
| 2 | Load generator: async client, Poisson arrivals, concurrency sweep, p50/p95/p99, goodput | |
| 3 | Naive server: FastAPI + streaming, one request at a time | |
| 4 | Static batching: batch window, padding waste, head-of-line blocking | |
| 5–6 | Continuous batching: a scheduler that adds and removes sequences at every decode step | |
| 7 | Benchmark naive vs static vs continuous, charts, quiz | |


## Day 1: Anatomy of one request (`anatomy.py`)

### Tasks
- [x] Read (~45 min, notes below):
  - LLM Inference Handbook (by BentoML, now hosted by Modular):
    - [How does LLM inference work?](https://handbook.modular.com/llm-inference-basics/how-does-llm-inference-work/): the section "The two phases of LLM inference" (prefill, decode)
    - [Key metrics for LLM inference](https://handbook.modular.com/llm-inference-basics/llm-inference-metrics/): TTFT, ITL, TPOT, E2EL, goodput
  - Databricks, [LLM Inference Performance Engineering: Best Practices](https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices): the metrics section, then "Why is memory bandwidth the main bottleneck" and "Model Bandwidth Utilization (MBU)"
- [x] Write predictions (below) **before** running
- [x] Fill in the TODOs in `anatomy.py`: `generate_stream()` (a Python generator) and `request_metrics()`
- [ ] `~python anatomy.py~` → `anatomy.png`, `results/day1.json`
- [ ] Answer the questions below in my own words, then write "What I learned"

### Predictions (before running)
GPT-2, bf16, batch 1. Month 1 measured ~5 ms per decode step at batch 1, overhead-bound.
1. 32-token prompt vs 896-token prompt (28× longer): TTFT will grow by 1×, and TPOT will grow by 1×
2. A 128-token prompt + 512 output tokens: ___5% of the time is prefill
3. 8 users arrive at once, each 256 prompt + 64 output tokens, served one at a time: user 8's TTFT ≈ _40__ ms(assuming its sequnctial batching)

### Predictions vs actual
_Actual = my final run (Oct 19)._

| # | Predicted | Actual | |
|---|---|---|---|
| 1a | TTFT 1× | **4.0×** (6.7 → 27.1 ms) | ❌ partly |
| 1b | TPOT 1× | **0.99×** (5.3 → 5.2 ms) | ✅ |
| 2 | 5% prefill | **0.2%** | ❌ right direction, 25× too high |
| 3 | user 8 TTFT 40 ms | **2,326 ms** (256× user 1) | ❌ |

1. **TTFT: 1× holds only for short prompts.** 32 and 128 tokens both took ~5–7 ms. Such a short prefill is overhead-bound, like a decode step: the GPU mostly waits on kernel launches, not math. From ~256 tokens on there's enough work to keep the GPU busy, and TTFT grows with prompt length. 28× the tokens → 4.0× the time. On a big model (e.g. Llama-8B) prefill is compute-bound at almost any length, and it would grow much closer to 28×.
   **TPOT: right.** Each decode step still takes in 1 token. A longer prompt only lengthens the cache it attends over, which is tiny work at ≤ 1k tokens, so TPOT stays flat.
2. **Prefill is one forward pass and decode is 512 passes:** ~6 ms vs 512 × 5.2 ≈ 2,650 ms → 0.2%. For chat-length outputs **decode is almost the whole request**, so speeding up decode (by batching) is what matters.
3. **My mistake: I counted only the earlier users' prefills (8 × 5 ms).** A one-at-a-time server finishes user 1 *completely*, all 64 decode steps, before starting user 2. One request ≈ 9 ms prefill + 64 × 5 ms ≈ 320 ms, so user 8 waits for 7 full requests ≈ 2.3 s before its own prefill. TPOT is identical for every user; **the queue only hurts TTFT.** That's the problem batching (Days 4–6) solves.

### Questions (open: answer before the Day 7 quiz)
1. Prefill handles the whole prompt in one forward pass, and decode handles one token per pass. Which one is **compute-bound** and which is **memory-bandwidth-bound** on a large model? Why? (Hint: how many times is each weight used per byte read from memory?)
2. Which metric matters most for (a) a chatbot, (b) a code autocomplete, (c) an overnight batch job that summarizes 1M documents?
3. TPOT is a mean. Why do serving SLOs use **p99 ITL** too? What does the user see when p99 ITL is bad?
4. What is **goodput**, and why is it a better target than raw throughput?
5. In part D, TPOT is the same for every user, but TTFT is not. What is user 8's TTFT made of? What would have to change in the server to fix it?

### Results
GPT-2 124M, bf16, batch 1, RTX 3050. Final run, plugged in with background apps closed.

![anatomy](anatomy.png)

**A. One request** (256-token prompt → 128 tokens): TTFT **9.2 ms** · TPOT **5.03 ms** · E2E **648 ms** · ITL p50 4.8 / p99 7.4 / max 8.2 ms · **~199 tokens/s** for one user. Check: TTFT + TPOT × 127 = E2E exactly.

**B. Prompt length** (64 new tokens, median of 3)

| prompt | TTFT ms | TPOT ms |
|---|---|---|
| 32 | 6.7 | 5.31 |
| 128 | 5.4 | 5.15 |
| 256 | 8.7 | 5.32 |
| 512 | 15.4 | 5.32 |
| 896 | 27.1 | 5.25 |

**C. Output length** (128-token prompt)

| output | E2E ms | prefill ms | % prefill |
|---|---|---|---|
| 16 | 82 | 5.5 | 6.7% |
| 64 | 332 | 8.1 | 2.4% |
| 256 | 1,334 | 5.4 | 0.4% |
| 512 | 2,652 | 5.8 | 0.2% |

**D. Queue of 8, one request at a time** (256 → 64 tokens each)

| user | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| TTFT ms | 9 | 326 | 644 | 996 | 1,347 | 1,688 | 2,011 | **2,326** |
| TPOT ms | 4.9 | 4.9 | 5.4 | 5.4 | 5.3 | 5.0 | 4.9 | 4.8 |

Server throughput: **195 tokens/s**, the same as a single user's speed. The GPU never works on more than one sequence.

### What I learned
- **Prefill is one pass and decode is one pass per token**, so for chat-length outputs decode is nearly the whole request (99.8% at 512 tokens). Speeding up decode is what matters.
- **Short prefills are overhead-bound too:** 32 and 128 tokens cost the same ~6 ms. TTFT only starts growing with length past ~256 tokens; 28× the prompt → 4× the TTFT on this small model.
- **TPOT doesn't depend on prompt length here** (~5.2 ms at 32 and at 896 tokens): each decode step reads 1 token, and attending over ≤ 1k cached tokens is tiny work.
- **A one-at-a-time server makes the queue a TTFT problem:** every user streams at the same speed once started, but user 8 waits 2.3 s for the first word, 256× user 1. Throughput stays at one user's speed (195 tok/s).
- **Measurement lesson:** an earlier run showed TPOT ~11.5 ms, 2× slower, on the same code and GPU, because the laptop was in a power-saving state. Batch-1 decode is overhead-bound, so its speed depends on the **CPU** launching kernels. Benchmark plugged in, in Best performance mode, with background apps closed.
