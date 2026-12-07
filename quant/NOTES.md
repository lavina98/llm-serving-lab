# Week 3: quantization + NVIDIA Triton

Week 2 showed that on this GPU, decode is **memory-bound**: each step reads every weight once, so the floor is weight bytes ÷ 190 GB/s. Qwen2.5-1.5B's 2.98 GiB of bf16 weights set a floor of ~16 ms per step, and they take 2.98 of the 6.8 GiB budget, leaving less room for the KV cache. Week 3 asks three questions:
1. **What does int4 buy, and what does it cost?** Smaller weights mean a lower floor, more KV cache and a 7B model on an 8 GB GPU. The costs are quality, plus dequantization work once the batch is big.
2. **Is vLLM the only good answer?** SGLang is the other major open-source LLM engine. Its RadixAttention keeps the KV cache of every past request in a tree, so any shared prefix is reused: system prompts, multi-turn chat, few-shot examples.
3. **How do you serve a model that isn't an LLM?** NVIDIA Triton Inference Server: dynamic batching for a small encoder model, the standard way to serve embedding, reranking and classification models.

Same load generator, same SLO (TTFT ≤ 500 ms, TPOT ≤ 50 ms), same laptop (RTX 3050 8 GB). vLLM runs in WSL2 (`~/vllm-env`); SGLang gets its own environment in WSL (Day 16), and Triton will run in Docker.

| Day | Topic | Status |
|---|---|---|
| 14 | int4 on Qwen2.5-1.5B: bf16 vs AWQ vs GPTQ. Memory, KV freed, speed at 1/16/64 users, quality, queueing | ✅ |
| 15 | Qwen2.5-**7B**-AWQ on 8 GB: does it fit, how much KV is left, 7B-int4 vs 1.5B-bf16 (speed vs quality) | |
| 16 | **SGLang** vs vLLM on Qwen2.5-1.5B: same loadgen workloads (Days 8/11), RadixAttention vs vLLM's prefix caching on multi-turn chat and shared prefixes | |
| 17 | Triton: a MiniLM encoder (ONNX), no batching vs dynamic batching, `perf_analyzer` | |
| 18 | Triton knobs: `max_queue_delay`, preferred batch sizes, instance groups; vs a plain FastAPI server | |
| 19 | Write-up + Week 3 quiz | |

---

## Day 14: int4 weight quantization (`day14.py`)

**What int4 means here.** Every weight of every Linear layer (q/k/v/o and the MLP) becomes a 4-bit integer, 0..15. Weights are stored in **groups of 128**. Each group keeps one 16-bit **scale** and one 4-bit **zero point**, and the real value is recovered as `w ≈ scale × (q − zero)`. The GPU stores int4 and converts back to 16-bit inside the matmul kernel (vLLM uses the **Marlin** kernels for both formats on this GPU). The embedding table, norms and biases stay 16-bit.

AWQ and GPTQ produce the **same storage format**. They differ in how they choose the rounding:
- **GPTQ** quantizes one column at a time and adjusts the not-yet-quantized weights to cancel the error just made. It uses a little calibration data and second-order (Hessian) information.
- **AWQ** (activation-aware) notices that ~1% of weight channels matter far more, the ones that meet large activations. It scales those channels up before rounding so they lose less precision.

Both are **weight-only**: activations and the KV cache stay 16-bit, and the math still runs in 16-bit after dequantizing.

### Setup (done by Claude)
- `Qwen/Qwen2.5-1.5B-Instruct-AWQ` and `Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4` (Qwen's official int4 checkpoints), downloaded on Windows and copied into WSL `~/models/`
- **A control server, `fp16`:** the int4 kernels compute in **fp16**, while the baseline computes in bf16. So the run also serves the *same bf16 weights* with `--dtype float16` (parts A and C only). Whatever changes there comes from the dtype, not from int4
- Every server runs with the same flags: `--gpu-memory-utilization 0.85 --max-model-len 4096 --max-num-seqs 64 --disable-prefix-caching`. With `--max-num-seqs 64`, **64 users fill the server**, so the req/s at 64 users is its capacity

### Tasks
- [ ] Read (~30 min):
  - [A Visual Guide to Quantization](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization) (Maarten Grootendorst): the sections on common data types, symmetric vs asymmetric quantization, and GPTQ
  - [AWQ paper](https://arxiv.org/abs/2306.00978): the abstract + Figure 2 (why 1% of the weights matter)
  - [vLLM docs: Quantization](https://docs.vllm.ai/en/latest/features/quantization/index.html): skim the hardware table (which methods run on Ampere / sm_86)
- [ ] Predictions (below), **before** running
- [ ] TODO in `day14.py` (~15 lines total, each has a check):
  - `weight_bytes()`: int4 bytes with group scales and zeros; 16-bit params stay 2 bytes
  - `perplexity()`: exp(−mean logprob)
  - `first_divergence()`: where two greedy answers split
  - `predict_backlog()`: queue length and the last arrival's wait when arrivals outrun capacity
- [ ] Plugged in, Best performance; `cd quant` → `python day14.py` (~25 min; 4 servers)
- [ ] Questions, "What I learned"

### Predictions (before running)
Setup facts:
- Qwen2.5-1.5B: **1.54 B** params = 1.31 B in Linear layers + 0.23 B in the embedding table (151,936 × 1,536) + tiny norms/biases. bf16 weights in vLLM: **2.98 GiB**
- Download sizes, both int4 with group size 128: **AWQ 1.63 GB, GPTQ 1.16 GB**
- bf16 with today's flags: KV cache **83,968 tokens** (from the startup log)
- Memory floor (your Day 10 formula) at 1 user: bf16 ≈ 3.2 GB ÷ 190 GB/s ≈ **16.8 ms** per step
- RTX 3050 compute: ~9 TFLOPS fp32, ~35 TFLOPS fp16 tensor cores (estimate). Dequantizing int4 → fp16 costs extra instructions per weight, every step

1. **Weights:** int4 is 4× fewer bits than bf16. vLLM's "Model loading took": AWQ ≈ ___ GiB, GPTQ ≈ ___ GiB. Why isn't it 2.98 ÷ 4 = 0.75? Why are the two downloads different sizes when both are int4 g128?
2. **KV cache:** AWQ ≈ ___ tokens (bf16 83,968). Where does the freed memory go?
3. **Speed:** TPOT at **1 user**: bf16 ≈ ___ ms, AWQ ≈ ___ ms (× faster?). At **64 users**: is AWQ's advantage bigger, the same, smaller, or reversed? Why?
4. **Quality:** perplexity on prose: AWQ is ___ % higher than bf16. Of 16 greedy chat answers (128 tokens), ___ come out token-for-token identical to bf16. And for the fp16 control (same weights, only the dtype changes): ___ of 16.
5. **Queueing (D).** Say B measures bf16's capacity at **6 req/s** and AWQ's at **9 req/s**. Arrivals: 1.25 × 6 = **7.5 req/s** for 60 s, Poisson.
   - bf16: queue at 60 s ≈ ___; the last arrival waits ≈ ___ s. (How many are ahead of it, and how fast does the line move?)
   - AWQ: 7.5 < 9, so the simple model says no queue. Will AWQ's measured queue be exactly 0 the whole time? Why / why not?

*Filled by Claude (Dec 7, at your request).* These were written **after** the run, so they're worked answers from the setup facts, not scored predictions:
- **1.** ≈ **1.07 GiB** for both. 1.31 B linear params × 0.5 B = 0.66 GB, plus group scales/zeros (1.31 B ÷ 128 × 2.5 B = 0.03 GB), plus the **embedding, which stays 16-bit**: 0.23 B × 2 B = 0.47 GB. Total 1.15 GB = 1.07 GiB. It isn't 0.75 because 30% of the int4 model is the bf16 embedding table. The downloads differ because the **AWQ file stores `lm_head` as a separate copy** of the embedding (another 0.47 GB), even though its config says `tie_word_embeddings: true`. vLLM ties them and drops the copy, so both load the same size.
- **2.** bf16's KV is 83,968 × 28,672 B = 2.24 GiB. int4 frees 2.98 − 1.07 = 1.9 GiB, and **all of it goes to the KV cache** → ≈ 4.1 GiB ≈ **154K tokens** (1.8×).
- **3.** Decode is memory-bound at 1 user, so TPOT ≈ the floor: bf16 ≈ **16.8 ms**, AWQ ≈ 1.15 GB ÷ 190 GB/s ≈ **6.1 ms** (**2.7×**). At 64 users the gain is **smaller**: with 64 rows the matmuls do real work, and int4 adds dequantization on every weight. That part isn't memory-bound, so 4× fewer bytes doesn't make it 4× faster.
- **4.** Perplexity **+5–10%**. Identical greedy answers: few, maybe **2–4 of 16**. Greedy decoding amplifies tiny differences, because one different token changes everything after it. fp16 control: **most of 16**, because fp16 and bf16 differ only in rounding.
- **5.** bf16: 7.5 − 6 = 1.5 req/s left over × 60 s = **90 queued**. The last arrival has 90 ahead of it, and the line moves at 6/s → **15 s**. AWQ: **not 0.** Poisson arrivals clump. In a 2-second window you can get 20 arrivals instead of 15, and a short queue forms even below capacity, then drains. Averages hide bursts.

### Predictions vs actual
_Run Dec 7, plugged in. bf16, fp16 control, AWQ, GPTQ, one after another._

| # | Worked answer | Actual | |
|---|---|---|---|
| 1 | int4 weights 1.07 GiB; download gap = AWQ's extra lm_head copy | **AWQ 1.10, GPTQ 1.10 GiB** (bf16 2.98) | ✅ within 3% |
| 2 | KV ≈ 154K tokens (1.8×) | **157,696 tokens (1.88×)**, 205 requests of 768 tokens vs 109 | ✅ |
| 3 | 1 user: 16.8 → 6.1 ms (2.7×); gain smaller at 64 | **16.0 → 6.8 ms (2.35×)**; 64 users **22.1 → 18.1 ms (1.22×)** | ✅ direction, ~10% off |
| 4 | ppl +5–10%; 2–4/16 identical; fp16 most | ppl **+7.8%** prose; **0/16** AWQ, **1/16** GPTQ (median split at token 6); fp16 **11/16** | ½: far fewer identical than guessed |
| 5 | (6 vs 7.5 req/s example) 90 queued, 15 s; AWQ not 0 | at 12.88 req/s: bf16 **187** queued (formula 155), last wait **18.6 s** (15.0); AWQ **80** (36), **6.9 s** (2.9) | formula too optimistic, see note 4 |

### Results
| | bf16 | AWQ | GPTQ |
|---|---|---|---|
| Weights (vLLM) | 2.98 GiB | **1.10 GiB** | 1.10 GiB |
| KV cache | 83,968 tokens | **157,696** (1.88×) | 157,696 |
| TPOT p50, 1 / 16 / 64 users | 16.0 / 18.3 / 22.1 ms | **6.8 / 8.0 / 18.1** | 6.8 / 8.0 / 18.1 |
| Memory floor, 1 / 16 / 64 | 16.9 / 17.3 / 18.7 | 6.2 / 6.7 / 8.1 | same as AWQ |
| Capacity (64 users, closed loop) | 10.31 req/s | **12.28** (+19%) | 12.10 |
| Perplexity prose / code | 13.00 / 5.70 | 14.01 / 6.04 | 14.02 / 6.26 |
| Greedy answers identical to bf16 | 16/16 | **0/16** | 1/16 |
| D: queue at 60 s, last arrivals' wait | 187, 18.6 s | 80, 6.9 s | 90, 7.7 s |

fp16 control (bf16 weights computed in fp16): perplexity 13.01 / 5.70 (+0.07%), **11/16** identical. Chart: `day14.png`.

### Notes (Claude)
1. **int4 wins big where decode is memory-bound.** At 1 and 16 users TPOT is 2.3× lower, and both formats sit right on their memory floors (6.8 vs 6.2 ms). Fewer bytes to read means a faster step. bf16 at 1 user (16.0 ms) even ran slightly *below* the 16.9 ms floor, so this GPU's real bandwidth is ~200 GB/s, not 190.
2. **At 64 users the gain shrinks to 1.22×.** AWQ's step is 18.1 ms against a floor of 8.1. The extra 10 ms is compute: 64 rows of matmul, dequantizing every int4 weight on every step, and attention over 64 KV caches. bf16 is at 22.1 vs 18.7, so it was still mostly memory-bound. So int4 helps latency a lot and **throughput only +19%**. On a big GPU at large batch it can even be a loss. That's why throughput-focused deployments often prefer **FP8** (native tensor-core math, no dequant step) over int4.
3. **Quality: perplexity says "small", greedy says "everything diverged".** +7.8% perplexity is a modest loss. Yet 0 of 16 answers matched bf16, and half split by token 6. The fp16 control shows this is int4: changing only the dtype kept 11/16 identical with no perplexity change. A different answer isn't necessarily a wrong one (prompt 3: AWQ switched from long multiplication to "break it into parts"), but it means **you can't validate int4 by diffing outputs.** You need task-level evals (accuracy on a benchmark or your own test set). GPTQ was slightly worse than AWQ on code (6.26 vs 6.04).
4. **D, queueing: the formula was right, the capacity input wasn't.** Your `predict_backlog` used the **closed-loop** capacity from B (10.31 req/s). Under open-loop arrivals, the server never runs a clean batch of 64 decodes: new prompts keep arriving, and their prefills ride inside decode steps. TPOT went from **22.1 ms in B to 25.9 ms in D**, so the real capacity was 64 ÷ (256 × 25.9 ms) = **9.65 req/s**. Redo the arithmetic with that: (12.88 − 9.65) × 60 = **194 queued** (actual 187), and the last arrival waits 187 ÷ 9.65 = **19.4 s** (actual 18.6). AWQ: 64 ÷ (256 × 21.9 ms) = 11.4 req/s → (12.88 − 11.4) × 60 = **89** (actual 80), wait **7.0 s** (actual 6.9). **Lesson: capacity = slots ÷ service time, and the service time must be measured under the real traffic mix.** The closed-loop number was 7–19% optimistic, and the error in the queue is much bigger (36 → 80) because the queue is the *difference* between two close numbers.
5. **AWQ ran only 5% over its (real) capacity, and still 88% of requests missed the SLO.** Near capacity, a small overload costs a lot: 80 requests waiting = 7 s of TTFT. int4 bought +19% capacity, which moves the cliff but doesn't remove it. Admission control (Week 4's gateway) is what keeps you off the cliff.

### Questions
1. AWQ and GPTQ store weights in the same int4 format and run on the same Marlin kernel. So what is actually different between them, and where would that show up in your results?
2. Weight-only int4 makes the **weights** 4× smaller but not the KV cache. On a long-context workload (32K tokens per request), how much would int4 weights help capacity? What would you quantize instead?
3. At 1 user, why does int4 speed decode up? At 64 users, why does the gain shrink (or reverse)? Use the words "memory-bound" and "compute-bound".
4. Perplexity changed by a few percent, yet several greedy answers diverged after a few dozen tokens. Is a diverged answer a *wrong* answer? How would you test quality properly before shipping int4 to users?
5. Your manager asks: "Should we serve the int4 model?" Give the answer in 3 lines with numbers from today: what we gain (memory, latency, capacity), what we risk, and the one check you'd run first.

*Your answers (Dec 7), then fixes by Claude:*
1. AWQ is attention-based: important weights stay fp16, the rest int4 or fp8. GPTQ quantizes layer by layer. Some difference in the quantization, so some difference in total GB of weights.
2. It helps capacity because the weights need less memory. What's needed for more tokens is a smaller batch size.
3. At 1 user there's only one computation per decode step, so the time goes into loading the weights: memory-bound. At 64 users there's more multiplication, so it becomes compute-bound.
4. It's not wrong. It's sensitive when dequantizing: the values get affected a lot.
5. We gain memory, latency at low load, and room for more users / more context. We lose some accuracy.

*Fixed:*
1. **½.** GPTQ ✅ (layer by layer, and inside a layer column by column, correcting the remaining weights for the error just made). **AWQ is "activation-aware", not attention-based, and it keeps *nothing* in fp16:** every Linear weight is int4. The paper's first observation was that keeping the ~1% of salient channels in fp16 saves quality. But mixed precision is slow on GPUs, so the actual method **scales those channels up before rounding** (so they lose less precision) and scales the activations down to compensate. **Size is not where they differ:** both loaded at **1.10 GiB**, and the download gap was AWQ's redundant `lm_head` copy. Where it shows: **quality only**. Speed was identical (same Marlin kernel, 6.8 / 8.0 / 18.1 ms), and perplexity on code was 6.04 (AWQ) vs 6.26 (GPTQ).
2. **¼.** Do the math. One 32K-token request needs 32,768 × 28 KB = **0.9 GiB of KV**. bf16 has 2.24 GiB of KV → **2 requests**. int4 weights have 4.12 GiB → **4 requests**. So it helps, but at long context **the KV cache, not the weights, is the memory**: one request's KV is almost as big as the whole int4 model. "Smaller batch" is the *symptom*, not a fix. **The fix is to quantize the KV cache:** fp8 KV (`--kv-cache-dtype fp8`) halves 28 KB → 14 KB per token, so **8 requests** with int4 weights.
3. **¾.** ✅ the right mechanism. Add the numbers and the int4-specific part: at 1 user AWQ took 6.8 ms vs a 6.2 ms memory floor, so it's **memory-bound** and 2.7× fewer bytes gives 2.35×. At 64 users it took 18.1 ms vs an 8.1 ms floor: ~10 ms of **compute**, and int4 adds compute, because every weight is **dequantized (int4 → fp16) on every step**. Fewer bytes don't help compute, so the gain drops to 1.22×. On a GPU with much more bandwidth per FLOP, or at bigger batch, int4 can even be slower than fp16.
4. **¼.** "Not necessarily wrong" ✅. The mechanism: rounding adds small errors to every weight. When the top two next-token candidates are nearly tied, a small error **flips** the greedy pick, and every token after that continues a different sentence. So one tiny difference turns into a whole different answer (median split at token 6). **How to test properly:** score **task accuracy** on questions with right answers, both bf16 and int4 on the same set: a benchmark (GSM8K for math, MMLU for knowledge, HumanEval for code) **plus your own production prompts** with an LLM-judge or human side-by-side. Ship if the accuracy drop is within your budget (e.g. < 1 point). Perplexity and output diffs are not enough.
5. **½.** Right list, missing the numbers and the check. 3 lines:
   - **Gain:** weights 2.98 → 1.10 GiB, KV cache 1.88× (109 → 205 concurrent requests), TPOT 16 → 6.8 ms at low load, capacity only +19% (10.3 → 12.3 req/s) at full load.
   - **Risk:** perplexity +7.8%, and 0/16 answers identical to bf16, so quality changes in ways we haven't measured yet.
   - **First check:** task accuracy, bf16 vs int4, on our own eval set + one public benchmark. Ship only if the drop is within budget.

**Score ~2.25 / 5.** Mechanism questions (Q3) are solid now. Gaps: doing the arithmetic for Q2 (you had the formula from Day 9), and how to *evaluate* quality (Q4).

### What I learned
