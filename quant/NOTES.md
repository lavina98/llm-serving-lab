# Week 3: quantization + NVIDIA Triton

Week 2 showed that on this GPU, decode is **memory-bound**: each step reads every weight once, so the floor is weight bytes ÷ 190 GB/s. Qwen2.5-1.5B's 2.98 GiB of bf16 weights set a floor of ~16 ms per step, and they take 2.98 of the 6.8 GiB budget, leaving less room for the KV cache. Week 3 asks three questions:
1. **What does int4 buy, and what does it cost?** Smaller weights mean a lower floor, more KV cache and a 7B model on an 8 GB GPU. The costs are quality, plus dequantization work once the batch is big.
2. **Is vLLM the only good answer?** SGLang is the other major open-source LLM engine. Its RadixAttention keeps the KV cache of every past request in a tree, so any shared prefix is reused: system prompts, multi-turn chat, few-shot examples.
3. **How do you serve a model that isn't an LLM?** NVIDIA Triton Inference Server: dynamic batching for a small encoder model, the standard way to serve embedding, reranking and classification models.

Same load generator, same SLO (TTFT ≤ 500 ms, TPOT ≤ 50 ms), same laptop (RTX 3050 8 GB). vLLM runs in WSL2 (`~/vllm-env`); SGLang gets its own environment in WSL (Day 16), and Triton will run in Docker.

| Day | Topic | Status |
|---|---|---|
| 14 | int4 on Qwen2.5-1.5B: bf16 vs AWQ vs GPTQ. Memory, KV freed, speed at 1/16/64 users, quality, queueing | ✅ |
| 15 | Qwen2.5-**7B**-AWQ on 8 GB: does it fit, how much KV is left, 7B-int4 vs 1.5B (speed vs quality, scored on GSM8K + ARC) | ✅ |
| 16 | **SGLang** vs vLLM on Qwen2.5-1.5B: same loadgen workloads (Days 8/11), RadixAttention vs vLLM's prefix caching on multi-turn chat and shared prefixes | ✅ |
| 17 | Triton: a MiniLM encoder (ONNX), no batching vs dynamic batching, `perf_analyzer` | ✅ |
| 18 | Triton knobs: `max_queue_delay`, preferred batch sizes, 2 instances; which config meets an SLO (plain FastAPI comparison cut: Week 1 covered it) | ✅ |
| 19 | Write-up + Week 3 quiz | ✅ |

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

---

## Day 15: a 7B model on an 8 GB GPU (`day15.py`)

Day 14 showed that int4 makes a 1.5B model faster and leaves more room for KV. The other way to use int4 is to fit a **bigger, smarter** model in the same GPU. Qwen2.5-**7B**-Instruct is 5× the parameters of the 1.5B. In bf16 it would need ~15 GB, so it can't fit on this GPU at all. In AWQ int4 it might just squeeze in. Today asks:
1. **Does it fit, and what's left for the KV cache?** Box math again: budget − weights − overhead = KV.
2. **How fast is it,** and how many users can share it?
3. **Is it actually better?** Day 14 compared outputs, but a different answer isn't a wrong one. Today scores **right/wrong** on real benchmark questions.
4. **Which model would you ship,** for which product?

### Setup (done by Claude)
- `Qwen/Qwen2.5-7B-Instruct-AWQ` (5.58 GB download) is in WSL `~/models/`. The 1.5B bf16 and AWQ models are from Day 14
- `evals/`: the first 100 test questions of **GSM8K** (grade-school math word problems, numeric answers, [MIT license](https://huggingface.co/datasets/openai/gsm8k)) and of **ARC-Challenge** (science multiple choice A–D, [CC BY-SA 4.0](https://huggingface.co/datasets/allenai/ai2_arc)). Every model gets the same questions, greedy, scored by your `extract_number` / `extract_choice`
- Flags as on Day 14: `--gpu-memory-utilization 0.85 --max-model-len 4096 --max-num-seqs 64 --disable-prefix-caching`. The run first starts the 7B with exactly these flags and records what happens. Then it starts it again with one extra flag, `--kv-cache-memory-bytes` (0.8 GiB), which sets the KV cache size by hand. Claude checked that this size survives 64 users and 3,000-token prompts without running out of memory
- **fp8 KV cache: tried, and left out (Dec 8).** `--kv-cache-dtype fp8` stores K/V in 1 byte instead of 2. With `ninja` installed and the CUDA 12.6 compiler on the PATH, FlashInfer compiled its fp8 kernels (~2 min, once) and the 7B started with **29,952 KV tokens, exactly 2×**. Under load it looked *better*: 64 users ran 59.8 at once (not 47), **0 preemptions**, 3.45 req/s instead of 2.77. **But the text was garbage:** "The first glass glass glass costs $5 ... price,,,,,,". GSM8K fell from 89% to **6%**, ARC to 71%. `fp8_e5m2` (wider range, less precision) was worse: 2%. The Triton attention backend refused outright: *"native FP8 (fp8e4nv) requires SM89+"*. The RTX 3050 is Ampere (SM86), and FP8 hardware arrived with Ada/Hopper (RTX 40xx, L4, H100). On SM86, FlashInfer falls back to an emulated path, and here it ran but produced wrong numbers. **Lesson: the server started, the metrics looked great, and the answers were broken. Only a right/wrong eval caught it.** That's why part C exists

### Tasks
- [ ] Read (~25 min):
  - [vLLM docs: Conserving memory](https://docs.vllm.ai/en/latest/configuration/conserving_memory/): the knobs that trade features for memory
  - [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640) (Evan Miller, 2024): the abstract and the intro. Why "model A scored 62%, model B 58%" may mean nothing
  - [GSM8K](https://huggingface.co/datasets/openai/gsm8k): the dataset card, and look at 2–3 questions in `evals/gsm8k_test_100.jsonl`
- [ ] Predictions (below), **before** running
- [ ] TODO in `day15.py` (~20 lines total, each has a check): `max_running()`, `extract_number()`, `extract_choice()`, `accuracy_ci()`
- [ ] Plugged in, Best performance; `cd quant` → `python day15.py` (~15 min)
- [ ] Questions, "What I learned"

### Predictions (before running)
Setup facts:
- Qwen2.5-7B: 28 layers, hidden 3,584, 28 query heads, **4 KV heads**, head_dim 128, MLP 18,944, vocab 152,064. **7.6 B params** = 6.53 B in Linear layers (int4) + the embedding table (0.545 B) + a **separate** `lm_head` of the same size (`tie_word_embeddings: false`), both 16-bit. AWQ int4 with **group size 128** (its `config.json`: `"bits": 4, "group_size": 128`), same as Day 14
- Day 14's box: budget 0.85 × 8 = **6.8 GiB**. With the 1.5B, everything that wasn't weights or KV (CUDA context, activations, CUDA graphs) took **~1.6 GiB**. Windows itself holds ~1 GiB of this GPU (6.98 of 8 GiB free at startup)
- vLLM refuses to start unless the KV cache can hold at least **one** request of `max_model_len` (4,096 tokens)
- Day 14, 64 → 256 tokens: 1.5B-AWQ TPOT 6.8 ms at 1 user, 18.1 ms at 64 users; 1.5B-bf16 16.0 ms at 1 user

1. **Weights:** the 7B in vLLM ≈ ___ GiB (use your Day 14 `weight_bytes`: which params are int4, which stay 16-bit?).
2. **Day 14's flags:** KV bytes per token for the 7B = ___ KB (2 × layers × KV heads × head_dim × 2). KV memory left = 6.8 − weights − 1.6 ≈ ___ GiB. Does that hold one 4,096-token request (= ___ GiB)? Will it start?
3. **With the KV cache set to 0.8 GiB:** ≈ ___ tokens → `max_running` for 320-token requests (64 + 256) = ___ at once.
4. **Speed at 1 user:** memory floor = weights ÷ 190 GB/s ≈ ___ ms. Will the 7B's TPOT be above or below that floor? (Think about which weights a decode step actually reads.)
5. **Queueing, 64 users:** with ___ slots (your #3), each request running for 256 × TPOT ≈ ___ s, how long does a request wait before it starts? (How many are ahead of it, and how fast does the line move? Your Day 10 `predict_queue_wait_s`.) Will there be preemptions?
6. **Quality:** GSM8K % for 1.5B-bf16 ___, 1.5B-AWQ ___, 7B-AWQ ___. ARC % for the same ___ / ___ / ___. With 100 questions, how big must a gap be before you believe it's real?

*Your answers (Dec 8, by voice):*
1. Weights ≈ **5.2 GiB**. You worked through it with Claude: first you used the KV formula by mistake, then the whole 7.6 B instead of the 6.53 B Linear part. The linear layers become int4 ✅; the embedding stays 16-bit ✅; you weren't sure about `lm_head` (it stays 16-bit too).
2. 56 KB per token ✅. KV left = 6.8 − 5.2 − 1.6 ≈ **0**. One 4,096-token request needs **~0.21 GiB**. **It won't start.**
3. ≈ **15,000 tokens**, `max_running` ≈ **48**.
4. Floor ≈ **27 ms**. TPOT will be **above** the floor: the step reads the whole embedding table, and kernel launches add time.
5. (With Claude's arithmetic.) Your 48 slots. Guess TPOT at 64 users ≈ 2.7 × the 1-user time, the same ratio as the 1.5B-AWQ on Day 14 (6.8 → 18.1 ms): ≈ 73 ms. Service = 256 × 73 ms ≈ 18.7 s. Throughput = 48 ÷ 18.7 = 2.6 req/s, cycle = 64 ÷ 2.6 = 24.9 s, so **wait ≈ 6.2 s**. Preemptions: no prediction.
6. Order: **1.5B-bf16 > 7B-AWQ > 1.5B-AWQ**, the same for ARC. No numbers.

### Predictions vs actual
_Run Dec 8, plugged in._

| # | Predicted | Actual | |
|---|---|---|---|
| 1 | 5.2 GiB | **5.29 GiB** | ✅ (with help) |
| 2 | ~0 GiB left, needs 0.21 GiB → won't start | **didn't start**: vLLM first estimated 0.80 GiB for KV, then after warmup kept its fixed **1 GiB safety margin** free → 0 blocks | ✅ outcome; the real reason is the margin |
| 3 | 15,000 tokens, 48 running | **14,976 tokens, 46** (14,976 ÷ 320 = 46.8 → round **down**) | ½ |
| 4 | floor 27 ms, TPOT **above** it | floor 30.0 ms (5.29 GiB, as the script computes it), TPOT **23.1 ms: below** | ❌ see note 2 |
| 5 | wait ≈ 6.2 s (assisted) | TTFT p50 **3.1 s**; TPOT at 64 users **61.7 ms**; **47.6 running** (more than 46!) and **36 preemptions** | see note 3 |
| 6 | 1.5B-bf16 > 7B > 1.5B-AWQ | **7B 89% / 89%** ≫ 1.5B-bf16 71% / 74% > 1.5B-AWQ 65% / 71% | ❌ the 7B is far ahead |

**~2 / 6.**

### Results
| | 1.5B-bf16 | 1.5B-AWQ | **7B-AWQ** |
|---|---|---|---|
| Weights | 2.98 GiB | 1.10 GiB | **5.29 GiB** |
| KV cache | 86,016 tokens | 155,648 | **14,976** (set by hand: 0.8 GiB) |
| Max running, 320-token requests | 64 | 64 | **46** |
| TPOT 1 / 16 / 64 users | 16.0 / 18.5 / 22.1 ms | 6.8 / 8.0 / 18.2 | **23.1 / 26.6 / 61.7** |
| Capacity (64 users) | 10.2 req/s | 10.4 | **2.8** |
| GSM8K (95% interval) | 71% [62–80] | 65% [56–74] | **89% [83–95]** |
| ARC | 74% [65–83] | 71% [62–80] | **89% [83–95]** |

Example: Wendi's chickens (answer 20). The 1.5B-AWQ computed 560 ÷ 20 = **28**. The 7B got **20**. Chart: `day15.png`.

### Notes (Claude)
1. **The 7B doesn't fit with default settings, and not for the reason you'd compute.** The box math says ~0 left. vLLM's own first estimate was 0.80 GiB for KV, enough for 3.6 requests of 4,096 tokens. Then, after warmup and CUDA graph capture, vLLM 0.34's "extensible" KV cache keeps a **fixed 1 GiB of free memory as a safety margin** against memory spikes. That margin was designed for 80 GB GPUs. On this laptop only ~1 GiB was free, so the cache got **0 blocks**. Setting `--kv-cache-memory-bytes` by hand skips the margin. That's safe only because Claude load-tested it (64 users, 3,000-token prompts, no out-of-memory).
2. **Q4: below the floor, because the embedding table is never read in full.** At each decode step the embedding does a **lookup**: one row (3,584 numbers = 7 KB) per new token, not 0.55 B params. The `lm_head` *is* read in full (it scores all 152,064 words). So the bytes actually read per step are 5.68 − 1.09 = **4.59 GB → floor ≈ 24 ms**, and the measured 23.1 ms sits right on it (this GPU does slightly better than 190 GB/s, as on Day 14). In the 1.5B the two are **one shared matrix**, which gets read anyway as the lm_head, so its floor was right. Kernel launches don't add time here: CUDA graphs are on by default (eager is off).
3. **Q5: vLLM admits more than "fits", then kicks some out.** `max_running` assumed each request reserves all 320 tokens up front. vLLM doesn't reserve: it admits a request when its **current** blocks fit (a 64-token prompt = 1 block of 64). So **47.6** ran on average, slightly more than 46. As they all grew toward 320 tokens, the KV cache filled up, and vLLM **preempted** the newest requests (**36 times**): it threw away their KV and recomputed them later. That's why measured TTFT (3.1 s) beat the strict queue model (6.2 s), and why TPOT p99 and ITL p99 got bad (wasted recompute work in the steps). The queue math is the right first estimate; the scheduler's optimism changes the details.
4. **Q6: the 7B is in a different league. Bigger beats higher-precision.** 89% vs 71% on math, 89% vs 74% on science, and the intervals **don't overlap** (83–95 vs 62–80), so the gap is real. A 7B-int4 is far smarter than a 1.5B-bf16. That's the main reason people quantize: to fit a **bigger** model, not to make a small one faster.
5. **1.5B-bf16 vs 1.5B-AWQ (71 vs 65 on GSM8K) is *not* proven by 100 questions.** The intervals overlap heavily (62–80 vs 56–74). With p ≈ 0.7 and n = 100, each score is ±9 points, so two models need to differ by **~13 points** before 100 questions can tell them apart. To detect a 3-point drop you'd need ~**1,800 questions** per model (n ≈ 2 × 1.96² × p(1 − p) ÷ 0.03²). Comparing the same questions pairwise needs fewer. That's what the "error bars" paper is about.
6. **The price of the 7B: 3.7× less capacity** (2.8 vs 10.4 req/s), **3.4× slower per token** at 1 user (23 vs 6.8 ms), and only 46 requests fit. TTFT p50 at 16 users is already 627 ms (p99 828), over the 500 ms SLO. On this GPU the 7B is a **few-users, quality-first** model.

### Questions
1. List every knob that frees GPU memory for the KV cache on a small GPU (at least 5) and what each one costs you.
2. vLLM keeps a 1 GiB safety margin free, and we overrode it with an explicit KV cache size. What's the risk, and how would you check it's safe before production?
3. 1.5B-bf16 vs 1.5B-AWQ on GSM8K: is the difference real, judging by the intervals? Roughly how many questions would you need to detect a 3-point drop?
4. Pick a model for two products, with today's numbers: (a) a customer-support chatbot with 50 concurrent users and a 500 ms TTFT SLO; (b) a math homework helper with 5 users who care about correct answers.
5. The 7B at 64 users: was it limited by compute, by `max_num_seqs`, or by the KV cache? Which number in the table tells you?

*Your answers (Dec 8, by voice), then fixes by Claude:*
1. Weight quantization, a shorter context length, a smaller batch size, and eager mode so the CUDA graphs don't take space.
2. The margin is there so that when a long-context request puts in its KV cache, the weights don't get evicted. Without a margin, keep the batch size and context length limited. The risk: if weights or older KV got evicted, they'd have to be read again.
3. Not sure, maybe 100–200 questions.
4. Pick the model with the better evals. (Asked for the table.)
5. The KV cache: the weights take the GPU memory first, and the KV gets what's left. With 320-token requests only ~46 fit, not 64.

*Fixed:*
1. **¾.** ✅ int4 weights (frees 1.9 GiB on the 1.5B), ✅ `--max-model-len` (lets vLLM start with less KV; doesn't free memory on its own), ✅ `--enforce-eager` (frees the CUDA graphs, ~0.1–0.4 GiB, costs a few % speed). "Smaller batch" (`--max-num-seqs`) mostly *uses* less KV rather than freeing it, and costs queueing (Day 10). Missing: **`--gpu-memory-utilization` up** (more of the GPU for vLLM; risk: other processes, here Windows holds ~1 GiB), **`--kv-cache-memory-bytes`** (today's fix; it skips the safety margin), **`--max-num-batched-tokens` down** (smaller prefill activations; costs TTFT on long prompts, Day 11), **fp8 KV** (2× the tokens, but broken on this SM86 GPU), **a smaller model**, and **nothing else on the GPU** (a headless server gets the ~1 GiB Windows uses).
2. **¼.** GPU memory isn't a cache: **nothing gets evicted** and the weights never move. If an allocation doesn't fit, the server **crashes with CUDA out-of-memory**, and every running request fails. The margin is for **temporary** memory that the startup measurement can't see: activations of an unusually large prefill step, kernel scratch space, allocator fragmentation. **How to check:** load-test the **worst case** for a long time (longest prompts, full `max_num_batched_tokens` steps, max concurrency, mixed lengths). Watch the GPU's peak memory and the logs for out-of-memory. Keep the GPU dedicated to vLLM, and alert on restarts. Claude's check today: 64 users plus 8 × 3,000-token prompts, no out-of-memory. That's a smoke test, not proof.
3. **¼.** The ranges **overlap** (62–80 vs 56–74), so the 6-point gap is **not proven**. With 100 questions each score is ±9 points; two models need ~13 points between them before 100 questions can tell. For a 3-point drop: n ≈ 2 × 1.96² × 0.7 × 0.3 ÷ 0.03² ≈ **1,800 questions** per model. Asking both models the same questions and counting where they disagree needs fewer.
4. **¼.** "Better evals" is only half: each product has a **latency/capacity requirement** too, and the model must meet it before quality decides.
   - **(a) Support chatbot, 50 users, TTFT ≤ 500 ms → 1.5B-AWQ.** The 7B is already at 627 ms TTFT with **16** users, and its capacity is 2.8 req/s. 1.5B-AWQ: TTFT ~200 ms at 16 users, capacity 10.4 req/s, TPOT 7–18 ms. Its quality (65–71%) is fine for FAQ-style support, and you'd check with your own support evals.
   - **(b) Math helper, 5 users, correctness → 7B-AWQ.** 89% vs 65–71% on GSM8K, and the gap is real (ranges don't overlap). 5 users is far below its limits: 23–27 ms per token is ~40 tokens/s per user, faster than anyone reads.
5. **¾.** ✅ the KV cache. The numbers that prove it: **running 47.6, below `max_num_seqs` 64** (so not the seq limit), **KV usage 100%**, **36 preemptions**, and **23 requests waiting** even though slots were "free". TPOT 61.7 ms shows the steps got slower too (more compute per step), but the cap on how many could run at all was the KV cache.

**~2 / 5.** Q5 and Q1 are solid. The gaps: GPU memory is **allocate-or-crash**, not a cache (Q2), and **error bars** (Q3).

### What I learned

## Day 16: SGLang vs vLLM (`day16.py`)

vLLM isn't the only open serving engine. **SGLang** (LMSYS, 2024) is the other big one; xAI, LinkedIn, Cursor and many others run it in production. Its headline idea is **RadixAttention**: instead of hashing 64-token blocks like vLLM's prefix cache (Day 11), it keeps every cached prompt in a **radix tree** (a prefix tree), **token by token**. A new request walks down the tree as far as its tokens match and reuses all of that KV. Today asks:
1. **On plain traffic (nothing to reuse), is one engine just faster?** Same model, same GPU, same KV size, same limits.
2. **With a shared system prompt,** does caching token-by-token beat 64-token blocks?
3. **On multi-turn chat,** where every turn resends the whole conversation, how much prefill does the cache save, and what does that do to TTFT?
4. **Queueing with think time:** real chat users read and type between turns. How many turns per second do 32 of them send?

### Setup (done by Claude)
- **SGLang 1.0.0** in its own WSL venv `~/sglang-env` (torch 2.14.1, FlashInfer 0.7.4 attention). It was 9 GB of packages: downloaded on Windows and copied in, like vLLM. It also needed `ninja` (it compiles a CUDA graph for prefill at startup). Smoke test Dec 9: "What is 17*3?" → "17*3 = 51"
- **Same box for both:** SGLang's default (`--mem-fraction-static 0.8`) gave it **96,329** KV tokens but CUDA graphs only for batch 1–8, because the memory was gone. It's now capped at **`--max-total-tokens 86016`**, exactly vLLM's KV at `--gpu-memory-utilization 0.85` (Day 14). That leaves room for decode graphs up to **batch 64** (`--cuda-graph-max-bs-decode 64`). Both: **64** running requests max, **2,048**-token prefill chunks, 4,096 context. Prefix caching **on** in both (vLLM's default since Week 2; SGLang's radix cache default)
- Prompts are **random token ids** (not "hello hello …") so nothing is reused by accident. Both engines accept token ids on `/v1/completions`
- Hit rate: vLLM `prefix_cache_hits / prefix_cache_queries`; SGLang `cached_tokens_total / prompt_tokens_total` (both counted in tokens, from `/metrics`)
- **D's "answers":** a real chat appends the model's actual reply to the history. Here the history gets a random 80-token stand-in, so the next turn can reuse the previous **prompt** but not the reply. Both engines would cache the real reply too; this makes the hit rate a bit lower than a real chat's, but **exactly predictable**

### Tasks
- [ ] Read (~30 min):
  - [LMSYS blog: Fast and Expressive LLM Inference with RadixAttention and SGLang](https://lmsys.org/blog/2024-01-17-sglang/) (Jan 2024): the RadixAttention section and its tree figure
  - [SGLang paper](https://arxiv.org/abs/2312.07104), §3 (RadixAttention): how the tree is matched, inserted into and evicted (LRU), and the cache-aware scheduler
  - Your own Day 11 notes in `vllm/NOTES.md` (prefix caching): what vLLM hashes, and when it can't reuse
- [x] Predictions (below), **before** running
- [x] TODO in `day16.py` (~15 lines total, each has a check): `make_conversation()`, `expected_hit_rate()`, `chat_throughput()`
- [x] Plugged in, Best performance; `cd quant` → `python day16.py` (~15 min, 3 server starts)
- [ ] Questions, "What I learned"

### Predictions (before running)
Setup facts:
- Qwen2.5-1.5B bf16: weights **2.98 GiB**, memory floor ≈ 16.9 ms per decode step. vLLM, Day 15 (unique 64 → 256): TPOT **16.0** ms at 1 user, **18.5** at 16, **22.1** at 64; **10.2 req/s** at 64 users
- vLLM caches in **64-token blocks**; SGLang in **1-token** pages. Day 11 (vLLM, 1,536 shared + 64 unique): hit rate ≈ 96%, TTFT dropped a lot
- Prefill ≈ **0.16 ms per prompt token** on this GPU when it's compute-bound (Day 11: a 2,048-token chunk ≈ 330 ms)
- **C:** 16 users; prompt = **1,500** shared tokens + 64 unique; 64 out
- **D:** 32 users × 8 turns; system prompt **500** tokens (the same for every user), each user message **80**, each answer **80**. Turn 1 prompt = 580 tokens, turn 8 = 1,700. Think time 1 s

1. **Plain traffic:** TPOT at 1 user, vLLM vs SGLang: ___ vs ___ ms. At 64 users, which engine gets more req/s, and by roughly how much? (Same weights and the same kernels family; what *could* differ?)
2. **Shared system prompt (C):** hit rate vLLM ___ %, SGLang ___ % (how many of the 1,500 shared tokens can each reuse?). Which gets the lower TTFT, and is the gap big or small?
3. **Multi-turn chat (D):** hit rate vLLM ___ %, SGLang ___ % (your `expected_hit_rate` does it; or by hand for turn 8 alone). With the radix cache **off**, how many times more prefill work is that, and roughly what TTFT p50: on ___ ms, off ___ ms?
4. **Queueing (D):** 32 users, think 1 s. If a turn takes 2 s from send to last token, how many turns per second arrive? (`chat_throughput`.) How many requests are **running on the server** at once, on average? (Little's law on the server alone: running = throughput × time each one spends there.) If turning the cache off made each turn take 3 s instead, what happens to both numbers?

*Your answers (Dec 10):*
1. 1 user: **the same** for both. 64 users: **SGLang more**, because it gets more cache hits. *(Claude: Part B's prompts are all unique, so neither engine can hit the cache there. The run shows what's left: CPU-side scheduling and kernel differences.)*
2. vLLM reuses **23 full blocks** (23 × 64 = 1,472 of 1,500) ✅ → hit **94.1%**; SGLang 1,500 → **95.9%** *(percentages: Claude)*. **TTFT lower for SGLang**, because of more cache hits. *(Claude: the gap should be small. SGLang computes 64 tokens per request, vLLM 92: 28 × 0.16 ms ≈ 4.5 ms.)*
3. Cache off: every turn is computed again → **~8× more prefill work**.
   *Filled by Claude, at your request (from the formulas; Claude had seen the test run, so these don't count for you):*
   - Hit rate: vLLM **84.9%** (7,744 / 9,120), SGLang **86.8%** (7,920 / 9,120). Only ~2 points apart: rounding down to 64 loses ≤ 63 tokens per turn, small next to 580–1,700-token prompts
   - Prefill work off vs on: SGLang 9,120 / 1,200 = **7.6×**, vLLM 9,120 / 1,376 = **6.6×**
   - TTFT p50: on ≈ **a few hundred ms**: own prefill is small (~150 new tokens ≈ 25 ms), but each turn waits behind other users' prefills and decode steps. Off ≈ **several × higher, 1 s+**: ~1,140 tokens ≈ 180 ms of own prefill, and everyone's prefills are 7.6× bigger, so the queue grows too
4. *Filled by Claude, at your request:*
   - (a) 32 ÷ (2 + 1) = **10.7 turns/s**
   - (b) running = 10.7 × 2 s ≈ **21** on the server (the other ~11 users are thinking)
   - (c) 3 s turns: 32 ÷ 4 = **8 turns/s** (fewer), running = 8 × 3 = **24** (more). Slower turns mean fewer turns per second but MORE requests piled up on the server, which makes each step slower again

### Predictions vs actual
_Run Dec 10, plugged in. (First attempt: SGLang "didn't start". It was up in 30 s, but its `/health` generates one token before answering, ~1.0 s every time, and Day 8's `wait_health` gives each try exactly 1 s. Day 16 now has its own `wait_up` with a 10 s timeout.)_

| # | Predicted | Actual | |
|---|---|---|---|
| 1 | 1 user: same. 64 users: SGLang more (cache hits) | TPOT 16.0 vs 16.1 ms; 64 users 10.27 vs **10.46** req/s (+1.9%). Hit rate ~0 in both: the prompts are unique | ½: right direction, wrong reason |
| 2 | vLLM 23 blocks = 1,472 → 94.1%, SGLang 95.9%; SGLang TTFT lower | Hit vLLM **92.6%**, SGLang **91.4%** (lower!). TTFT p50 320 vs **232** ms, but p99 568 vs **1,041** | ¾: blocks ✅, TTFT p50 ✅; missed the cold start |
| 3 | ~8× more prefill with cache off | 7.6× by construction ✅. Hit rates 84.8% / 86.5% vs expected 84.9% / 86.8% *(Claude's)*. TTFT p50 684 / 644 ms on, **2,951 ms off (4.3–4.6×)**, p99 **9.1 s** | ½ (the rest was Claude's) |
| 4 | *(Claude)* 2 s turns → 10.7 turns/s, 21 on the server; 3 s → 8 turns/s, 24 | Turns took 2.7–2.8 s → **8.3–8.5 turns/s**, 23 on the server. Cache off: turns took **8.1 s** (not 3) → **3.5 turns/s**, **28** of 32 users on the server | n/a |

**~1¾ / 3** of the ones you answered.

### Results
**A. Setup:** both engines 86,016 KV tokens, max 64 running, 2,048-token chunks; up in 42 s (vLLM) / 47 s (SGLang).

**B. Plain traffic** (unique 64 → 256)

| users | TPOT vLLM | SGLang | TTFT p50 vLLM | SGLang | req/s vLLM | SGLang |
|---|---|---|---|---|---|---|
| 1 | 16.0 | 16.1 | 29 | 30 | 0.24 | 0.24 |
| 16 | 18.3 | 18.4 | 215 | 214 | 3.28 | 3.25 |
| 64 | 22.0 | 21.8 | 571 | 532 | 10.27 | 10.46 |

**C. Shared 1,500-token system prompt** (+ 64 unique → 64, 16 users)

| engine | hit rate | expected | TTFT p50 | p99 | req/s | max waiting |
|---|---|---|---|---|---|---|
| vLLM | 92.6% | 94.1% | 320 | 568 | 9.22 | 0 |
| SGLang | 91.4% | 95.9% | 232 | 1,041 | 9.58 | 13 |

**D. Multi-turn chat** (32 users × 8 turns, prompts 580 → 1,700, think 1 s)

| engine | hit rate | expected | TTFT p50 | p99 | TPOT p50 | mean turn s | turns/s | `chat_throughput` | on server (X × R) |
|---|---|---|---|---|---|---|---|---|---|
| vLLM | 84.8% | 84.9% | 684 | 1,082 | 27.2 | 2.78 | 8.27 | 8.46 | 23 |
| SGLang | 86.5% | 86.8% | 644 | 1,147 | 25.2 | 2.67 | 8.54 | 8.71 | 23 |
| SGLang, no cache | 0% | 0% | 2,951 | 9,138 | 54.3 | 8.12 | 3.47 | 3.51 | 28 |

![day16](day16.png)

### Notes (Claude)
- **B: with nothing to reuse, the engines are the same machine.** Same weights read from the same memory at the same bandwidth: TPOT 16.0 vs 16.1 ms at 1 user, both right at the ~16.9 ms floor. At 64 users SGLang is 1.9% ahead (21.8 vs 22.0 ms TPOT), which is within run-to-run noise (Day 15's vLLM run gave 10.23, this one 10.27). On a small model on one GPU, the **engine** choice barely matters for plain decode; the **GPU and model** set the speed.
- **C: SGLang's hit rate came out LOWER than vLLM's, despite token-level caching.** Expected 95.9% assumes the system prompt is always cached. But all 16 users send at t = 0, and nothing is cached yet. vLLM admitted all 16 at once (max waiting 0) and computed the shared part for only ~1 request before the rest hit it: 92.6 / 94.1 ≈ 98% of the expected hits. SGLang held up to **13 in its queue**, then admitted a few at a time; about 3 of the first requests computed the system prompt without the cache (91.4 / 95.9 ≈ 95%). Those queued first requests are the **p99 of 1,041 ms**. After the cold start SGLang was faster: **p50 232 vs 320 ms**, and more req/s (9.58 vs 9.22). The 28 extra cached tokens (4.5 ms) don't explain an 88 ms gap; it's how each schedules prefills. This run can't say exactly which part
- **D: the cache is the whole story, not the engine.** vLLM and SGLang are within ~5% on everything, and both match `expected_hit_rate` to 0.3 points. **Turning the cache off is what hurts:** 7.6× the prefill tokens → TTFT 4.3× (684 → 2,951 ms), p99 9.1 s, and **TPOT doubles** (27 → 54 ms), because the decode steps now share the GPU with huge prefills. Turns per second fall 2.5× (8.5 → 3.5)
- **D, block vs token caching:** 84.8% vs 86.5%. That's the 64-token rounding: at most 63 tokens lost per turn, out of 580–1,700. Token-level caching wins big only when shared prefixes are **short or oddly aligned**: many small shared pieces, branching (few-shot examples, tree-of-thought, agents forking the same context). Plain chat is one long growing prefix, which 64-token blocks handle almost as well
- **D, Little's law with think time works:** `chat_throughput` predicted 8.46 / 8.71 / 3.51 vs measured 8.27 / 8.54 / 3.47 (within 2.5%; the gap is the ramp-up and the staggered starts). And users on the server = X × R: **23 of 32** with the cache, **28 of 32** without. Slower turns ⇒ fewer turns per second, but MORE requests stuck on the server, which makes each step slower again. The no-cache server is close to saturation: most users are waiting, not thinking
- **Metrics caveat:** SGLang's "running" averaged 19 with no cache, not 28. Little's law counts everyone on the server: running + **queued** (up to 29 waiting). The sampler also averages only busy moments, so its "running" reads a little high for vLLM (27 vs 23)

### Questions
1. Part B: same weights, same KV, and the two engines are within 2%. Why can't a different engine make 1-user decode much faster here? What *would* make it faster?
2. Part C: SGLang caches token by token, yet its hit rate (91.4%) was **lower** than vLLM's (92.6%), and its p99 TTFT was almost 2× vLLM's. All 16 users send at t = 0. Explain both.
3. Part D: with the cache off, TTFT rose 4.3× and **TPOT doubled**, even though the cache only skips prefill. Why does decode get slower?
4. Little's law: no cache, 3.47 turns/s × 8.12 s = **28** users on the server, but SGLang's `running` metric averaged **19**. Where are the other 9? Which metric would you alert on?
5. You're shipping a chatbot on one 8 GB GPU with this model. vLLM or SGLang? Which **setting** matters far more than the engine choice, and what workload would make you pick SGLang?

*Your answers (Dec 10, by voice):*
1. The engine can't help: 1-user decode is the floor cost of reading the weights. A better GPU, with more bandwidth, would make it faster.
2. SGLang queues and lets only a few in at a time, so its hit rate is lower than vLLM's.
3. Chunked prefill: while a prefill is happening, decode is paused, so TPOT goes up.
4. The other 9 are in SGLang's queue: the **waiting** number shows it. Alert on both waiting and running.
5. SGLang if many users send similar questions/prompts (more cache hits). Otherwise **vLLM**: it has PagedAttention, the KV cache, chunked prefill and a lot of internals.

*Fixed:*
1. **¾.** ✅ the weight-reading floor (2.98 GiB ÷ ~190 GB/s ≈ 16 ms) and ✅ a higher-bandwidth GPU. Two more you've already seen: **read fewer bytes**, int4 (Day 14: 16.0 → 6.8 ms on this GPU), and **get more tokens per read**, speculative decoding (a small draft model guesses several tokens, the big model checks them all in one step).
2. **½.** ✅ the queuing. The mechanism: a request only hits the cache if an earlier request has **finished computing** the system prompt. SGLang's first prefill batches took several requests **together**, before any had stored the prompt, so ~3 computed it from scratch. vLLM computed it once and everyone after hit. **p99:** the requests SGLang held in its queue (up to 13) waited there; that wait is the 1,041 ms TTFT.
3. **¾.** ✅ chunked prefill. But decode isn't **paused**: it rides in the **same step**, and the step got bigger. Cache on: ~150 new prompt tokens per turn. Cache off: ~1,140, so steps carry big prefill chunks (up to ~330 ms for 2,048 tokens, Day 11) instead of ~20 ms. One token per request per step ⇒ slower steps = higher TPOT (27 → 54 ms).
4. **¾.** ✅ waiting (SGLang showed up to 29). Little's law counts **everyone on the server = running + waiting**. **Alert on waiting** (and TTFT): a queue that keeps growing means arrivals > capacity. `running` stuck at its max only says "busy", and a busy server can be healthy. Day 12's alerts used the same rule.
5. **½.** vLLM is a fine pick, but not for those reasons: **SGLang has all of them too** (paged KV, prefix cache, chunked prefill). Today they were within ~5% everywhere. **The setting that matters far more than the engine: prefix caching ON.** Off cost 2.5× the throughput and 4.3× the TTFT. And "similar prompts" isn't a reason for SGLang either: vLLM caches shared prefixes almost as well (84.8% vs 86.5%). **Pick SGLang** for **branching** reuse: many short shared pieces, few-shot templates, agents that fork the same context, tree search, and fast **constrained (JSON) decoding**. Also pick it where it's simply faster on *your* benchmark, or for features vLLM lacks. Decide by load-testing your own traffic, not by feature lists.

**3¼ / 5.** Q1, Q3 and Q4 solid. The gaps: *why* queuing loses hits (Q2), and "both engines have the same core features, so the config matters more than the choice" (Q5).

### What I learned

## Day 17: NVIDIA Triton, dynamic batching for an embedding model (`../triton/day17.py`)

Everything so far was an LLM: one request = hundreds of decode steps. Most production ML serving is different: **embedding, reranking and classification models**. One request = **one forward pass**, one answer. Search, RAG and recommendation systems call an embedding model for every query and every document. **NVIDIA Triton Inference Server** is the standard server for these: it serves ONNX / TensorRT / PyTorch models, and its main trick is **dynamic batching**: requests that arrive close together are merged into one GPU batch on the server, without the clients doing anything. Today asks:
1. **What does a batch cost?** Is 64 sentences 64× the cost of one? (For LLM decode it was ~1×: Week 2.)
2. **One request at a time vs dynamic batching:** throughput and latency at 1 → 64 concurrent clients.
3. **Queueing:** where does a request's time go (waiting vs computing), and can you predict it from the cost of a batch?

### Setup (done by Claude)
- **Triton 26.11** (`nvcr.io/nvidia/tritonserver:26.11-py3`, 9.8 GB) runs in Docker Desktop with `--gpus all`. **`perf_analyzer`** comes from the SDK image (`…-py3-sdk`, 5 GB); the `perf-analyzer` package on PyPI is an empty placeholder. Both pulled Dec 10
- **Model: `sentence-transformers/all-MiniLM-L6-v2`** (Apache-2.0): 6 layers, hidden 384, 12 heads, **22.7 M params** (11.7 M of them the 30,522 × 384 token table), **fp32**. The Hub's ONNX returns one 384-vector **per token** (128 × 384 × 4 B = 196 KB per sentence). `triton/export_minilm.py` re-exports it with **mean pooling + L2 normalization inside**, so a request returns one 384-vector (1.5 KB), like a real embedding API. Triton's output matches PyTorch to 1e-4
- `triton/model_repository/`: **`minilm`** (no `dynamic_batching` block: each request runs on its own, in order) and **`minilm_batched`** (`dynamic_batching { }`, `max_queue_delay` 0: never waits on purpose). Same ONNX, one GPU instance each, `max_batch_size: 64`. ONNX Runtime with the CUDA execution provider
- Inputs: 512 real sentences (this repo's own notes), tokenized and **padded to 128 tokens** (fixed shape, so any requests can be batched)
- Part A uses Triton's own statistics (`/v2/models/<m>/stats`: GPU time per batch size), so HTTP time doesn't count. Part B: `perf_analyzer` over gRPC, closed loop, **one sentence per request**; it splits latency into **server queue**, **server compute** and everything else (network, client)

### Tasks
- [ ] Read (~30 min):
  - [Triton Conceptual Guide, Part 2: Improving resource utilization](https://github.com/triton-inference-server/tutorials/tree/main/Conceptual_Guide/Part_2-improving_resource_utilization): dynamic batching and concurrent model execution, with a `perf_analyzer` walkthrough
  - [perf_analyzer README](https://github.com/triton-inference-server/perf_analyzer/blob/main/README.md): what "concurrency" means, and the latency breakdown it prints
  - `triton/model_repository/minilm_batched/config.pbtxt`: the whole difference between the two models is one line
- [x] Predictions (below), **before** running
- [x] TODO in `triton/day17.py` (~10 lines total, each has a check): `avg_batch_size()`, `predict_nobatch()`, `predict_batched()`
- [x] Docker Desktop running, plugged in; `cd triton` → `python day17.py` (~10 min)
- [ ] Questions, "What I learned"

### Predictions (before running)
Setup facts:
- Work per sentence: the token table is a lookup, not a matmul, so ~11 M params do math: 2 × 11 M × 128 tokens ≈ **2.8 GFLOP**, + attention ≈ **3 GFLOP per sentence** 
- RTX 3050 laptop, fp32: ~2,048 CUDA cores × ~1.5 GHz × 2 ≈ **6 TFLOPS** peak. Reading the 90 MB of weights at 190 GB/s ≈ **0.5 ms**
- Every GPU call also has fixed costs: launching ~100 small kernels, ONNX Runtime and Triton bookkeeping (Week 1: kernel launches added ms to small steps)
- Week 2 contrast: Qwen decode at batch 64 cost ~1.4× batch 1 (memory-bound: the weights are read once per step, whatever the batch)

1. **Cost of a batch (A):** one sentence ≈ _1.5__ ms; 64 sentences ≈ _33__ ms. Is this model compute-bound or memory-bound at batch 64? Will 64 sentences cost closer to 1× or 64× one sentence? 64x one sentence
2. **No batching, 16 clients (B, `minilm`):** throughput ≈ _666__ req/s, latency ≈ _11__ ms (your `predict_nobatch` with your #1). How much of that latency is **queue** and how much **compute**?max will be queue time. compuet only 1.5ms
3. **Dynamic batching, 16 clients (`minilm_batched`):** average batch Triton forms ≈ 1034 ___; throughput ≈ _1034__ req/s; latency ≈ 1.5___ ms. How many times better than #2, and what limits the gain?
4. **Queueing, 1 client:** which model is faster with **one** client, and by how much? Then at **64 clients without batching**: what's p50 latency, and is most of it queue or compute? (Little's law: 64 requests in the system, served one at a time.)
64 clients without batching has max time spent in queing 


  
 
_TODOs: `avg_batch_size` and `predict_nobatch` yours (Claude fixed: 0 executions → 0.0 instead of a crash; latency `users / throughput` is in seconds → ×1000 for ms). `predict_batched` written by Claude from your logic (biggest batch ≤ users; throughput = b / batch_ms, not time / users)._

### Predictions vs actual
_Run Dec 12, plugged in. Score ~2/4._

| # | You | Actual | |
|---|---|---|---|
| 1 | 1 sentence 1.5 ms, 64 → 33 ms, "64×" | **2.68 ms** (A; Triton's compute in B: 1.74) and **47.2 ms**: **17.6×**, not 64×. Per sentence 2.68 → 0.74 ms, then flat from batch 32: compute-bound (0.74 ms vs ~0.5 ms of pure math) | ½: numbers in range, but your 33 ms itself says ~22×, not 64× |
| 2 | 666 req/s, 11 ms, mostly queue | **500 req/s**, p50 **28.5 ms**: queue **28.2**, compute 1.8 | ½: queue ✅; latency should be 16 / 666 = 24 ms by your own numbers |
| 3 | batch 1,034, 1,034 req/s, 1.5 ms | batch **8.4** (not 16!), **1,036 req/s**, p50 **15.7 ms** (queue 6.5, compute 8.3). **2.1×** #2 | ½: req/s spot on; a batch can't exceed the 16 clients, and 16 clients / 1,036 req/s = 15.4 ms |
| 4 | 64 no batching: mostly queue | 1 client: **same** (443 vs 446 req/s, 1.9 ms: nothing to batch). 64 no batching: p50 **118 ms**, queue **117.4** of it (64 × 1.8 ms) | ½: queue ✅, no number, 1-client half missing |

### Results
**A. Cost of a batch** (Triton's GPU time per batch, 128 tokens per sentence)

| batch | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| ms | 2.68 | 2.49 | 4.29 | 8.91 | 16.36 | 25.33 | 47.20 |
| ms per sentence | 2.68 | 1.25 | 1.07 | 1.11 | 1.02 | 0.79 | 0.74 |

**B. perf_analyzer, closed loop, 1 sentence per request**

| clients | `minilm` req/s | p50 / p99 ms | `minilm_batched` req/s | p50 / p99 ms | avg batch | queue / compute ms (batched) |
|---|---|---|---|---|---|---|
| 1 | 443 | 1.9 / 4.2 | 446 | 1.9 / 3.8 | 1.0 | 0.0 / 1.9 |
| 4 | 500 | 7.1 / 12.1 | 788 | 4.8 / 7.4 | 2.0 | 2.2 / 2.4 |
| 16 | 500 | 28.5 / 52.9 | 1,036 | 15.7 / 20.7 | 8.4 | 6.5 / 8.3 |
| 64 | 508 | 118 / **366** | 1,195 | 47.8 / 97.2 | 54.5 | 6.6 / 42.7 |

![day17](../triton/day17.png)

### Notes (Claude)
- **Batching is worth 2.4× here, not 45×.** No batching tops out at ~500 req/s, dynamic batching at ~1,200. The ceiling is the per-sentence cost: 1.8 ms alone vs 0.74 ms in a batch of 64. MiniLM at 128 tokens is **compute-bound**: 64 sentences are 64× the math, so batching only removes the fixed overhead. Qwen decode (Week 2) was memory-bound: batch 64 cost 1.4× batch 1, so batching was nearly free.
- **16 clients made batches of ~8, not 16.** Triton starts a batch the moment the GPU is free, with whatever is waiting. The clients split into **two groups that take turns**: group A's 8 run while group B's 8 come back and queue; then B runs while A comes back. Week 1's static server did the same (C=8 → batches of 4.6). A queue delay could merge them (Day 18).
- **Predictions from part A were off at 1 client** (374 predicted vs 443–500 measured): part A's batch-1 cost (2.68 ms, sent over JSON HTTP) is noisier and higher than Triton's compute under perf_analyzer (1.74 ms). Batch 2 even cost less than batch 1. At 64 batched the prediction was close: 47.2 ms vs 47.8 measured p50.
- **No batching at 64 clients: p99 366 ms, 3× the p50.** A request's wait is 63 others × 1.8 ms ≈ 115 ms on average, but gRPC/Triton don't serve strictly in arrival order, so some requests are passed over more than once.
- **Batched p99 ≈ 2× p50 at 64 clients** (97 vs 48 ms): a request that just misses a batch waits for that whole batch (~43 ms), then runs in the next one.
- With dynamic batching the **queue time stays ~6.5 ms from 16 to 64 clients**, while compute grows: the wait is now "the batch ahead of you", not "everyone ahead of you".

### Questions
1. Dynamic batching gave Qwen decode ~45× at batch 64 (Week 2) but MiniLM only ~2.4×. Why? Which number in part A tells you?
   - **You (voice):** MiniLM is small, so its compute time was small; Qwen is bigger. **Fix (¼):** it's the opposite of "small compute". What matters is whether the batch adds *work* the GPU has to do. Qwen decode makes **1 token** per request per step but must read all **3 GB** of weights each step: the GPU is waiting on memory, so 63 more requests ride along almost free (batch 64 = 1.4× batch 1 → ~45×). MiniLM runs **128 tokens** per sentence: each sentence is real math (~3 GFLOP), so 64 sentences ≈ 64× the math. Batching only removes the fixed per-call overhead. The row that shows it: **ms per sentence** drops 2.7 → 0.74 and then goes flat: that floor is the compute cost, and 2.7 / 0.74 ≈ the max gain.
2. With 16 clients, Triton ran batches of ~8, not 16. Draw the timeline for 16 clients (two groups). Would 32 clients make batches of 32?
   - **You:** the next group hadn't arrived, so it went ahead with the 8 it had; they run after this batch. 32 clients may not give 32 because the delay passes. **Fix (½):** the "next group hadn't arrived" part is right, but Day 17 has **no delay** (0): Triton starts the moment the GPU is free, with whatever is queued. Timeline: A1–A8 run (8.9 ms). B1–B8 come back during that batch and queue. A finishes → B starts *immediately* with 8; A1–A8 come back during B's batch. The groups never line up. 32 clients → average **21**, not 32: same leapfrogging, with uneven groups.
3. Batched, 64 clients: p50 48 ms, p99 97 ms. Why is p99 about 2× p50? What is the worst-case wait for a request?
   - **You:** worst case is arriving just after a batch started ✅; p99 higher because it waits for all 64. **Fix (½):** nothing waits for 64 to fill (no delay). A request that just misses a batch waits for **that whole batch** (~43 ms), then runs in the next one (~43 ms) → ~**90 ms** worst, ≈ p99 97. A typical request waits half a batch or less → p50 ≈ one batch, 48 ms. So p99 ≈ 2× p50.
4. Embedding SLO: p99 ≤ 50 ms. Roughly how many concurrent clients can `minilm` serve without batching, and how many with? (Use the table.)
   - **You:** batched **32** clients (p99 46.8) ✅; without batching **4**. **Fix (½):** without batching 8 clients still meet it (p99 22 ms) and 16 just miss (52.9) → **~15 clients**. Rule: no batching, p99 ≈ 2 × clients × 1.8 ms.
5. A RAG service embeds one query per request. At 300 req/s, do you need dynamic batching? At 900 req/s? Use the capacities above and what you know about queueing near 100% utilization.
   - **You:** 300 req/s is fine without batching (ceiling 500); 900 needs batching ✅. **Added (¾):** 300 is **60% busy**, and real traffic is bursty (open loop): average wait ≈ ρ / (1 − ρ) × service = 1.5 × 2 ms ≈ 3 ms, fine. 900 is **above** the 500 no-batching ceiling, so the queue grows without limit; with batching it's 900 / 1,200 = **75% busy**: OK but watch p99. Score: **2.5/5**.

## Day 18: Triton knobs (`../triton/day18.py`)

Day 17 had one knob: dynamic batching on or off. Real Triton configs have three more, and today measures each one on the same MiniLM model, same `perf_analyzer` load (1 / 4 / 16 / 64 clients, one sentence per request):
- **`max_queue_delay_microseconds`**: how long Triton may **hold** a request, hoping more arrive so the batch is bigger. Trades latency for batch size.
- **`preferred_batch_size`**: "don't wait the full delay if the queue already has 4 / 8 / 16 … requests: run now."
- **`instance_group { count: 2 }`**: two copies of the model on the same GPU, so two batches (or two single requests) can run at the same time.

Then the question a platform team actually answers: **given a latency SLO and a load, which config do you deploy?**

### Setup (done by Claude)
- 4 new configs in `triton/model_repository/` (same ONNX as Day 17; each `config.pbtxt` says in one comment what it changes):

  | config | dynamic batching | queue delay | preferred sizes | copies |
  |---|---|---|---|---|
  | `minilm` (Day 17) | no | – | – | 1 |
  | `minilm_x2` | no | – | – | **2** |
  | `minilm_batched` (Day 17) | yes | 0 | – | 1 |
  | `minilm_batched_x2` | yes | 0 | – | **2** |
  | `minilm_delay` | yes | **2 ms** | – | 1 |
  | `minilm_delay_pref` | yes | **2 ms** | **4, 8, 16, 32, 64** | 1 |
- Triton now starts in `--model-control-mode=explicit` and loads only the day's models (Day 17 loads its 2, Day 18 its 6)
- Plain FastAPI comparison **cut**: Week 1's naive server already showed one-at-a-time vs batching

### Tasks
- [ ] Read (~15 min): [Triton model configuration: dynamic batcher](https://github.com/triton-inference-server/server/blob/main/docs/user_guide/model_configuration.md#dynamic-batcher) (delayed batching, preferred batch sizes) and [instance groups](https://github.com/triton-inference-server/server/blob/main/docs/user_guide/model_configuration.md#instance-groups)
- [x] Predictions (below), **before** running
- [x] TODO in `triton/day18.py` (~10 lines, each has a check): `predict_delay()`, `pick_config()`
- [x] Docker Desktop running, plugged in; `cd triton` → `python day18.py` (~12 min)
- [ ] Questions, "What I learned"

### Predictions (before running)
Setup facts:
- Use **your Day 17 results**: the cost of a batch (part A), and `minilm` / `minilm_batched` at 1, 16 and 64 clients
- A closed-loop client sends its next request only after the previous answer comes back. With **one** client the queue is never more than 1
- At batch 1 the GPU is mostly idle: Day 17's setup facts put the math at ~0.5 ms, and the rest is fixed overhead (kernel launches, ONNX Runtime, Triton bookkeeping). At batch 64 it's compute-bound
- Two instances share **one** GPU: they can overlap each other's idle gaps, but they can't add compute the GPU doesn't have

1. **Queueing, 1 client, `minilm_delay`:** latency ≈ ___ ms and throughput ≈ ___ req/s (your `predict_delay`). How much worse than `minilm_batched` at 1 client? Does `minilm_delay_pref` fix it, and why / why not? (What is the queue length when the request arrives?)
   - **You (voice):** every request waits 2 ms then computes 1.9 ms → **3.9 ms, ~263 req/s**, about half of no delay (~526). Preferred sizes fix it *if 1 is a preferred size*.
2. **16 clients, `minilm_delay` vs `minilm_batched`:** look at Day 17's **average batch at 16 clients**: was it 16? If not, why not (when does the first returning client's request start a batch?). Does a 2 ms delay make batches bigger, and does throughput go up or down?
   - **You:** throughput goes **up**; but batches stay at **8**, not 16: a group of 8 only sends its next requests after its batch completes, so the two groups don't merge.
3. **Two copies, no batching (`minilm_x2`):** at 16 clients, throughput ≈ ___ req/s vs `minilm`'s Day 17 number. ×2, ×1, or in between, and why?
   - **You:** **×2**, ~1,000 req/s: two copies process twice as many.
4. **Two copies with batching (`minilm_batched_x2`) at 64 clients:** better than `minilm_batched`? What limits it?
   - **You:** yes, better: 2 copies + more clients. Limit: needs a sensible timeout, or it waits for all 64 slots to fill.
5. **Which config do you deploy?** (a) 1 client, p99 ≤ 5 ms; (b) 16 clients, p99 ≤ 20 ms; (c) 64 clients, p99 ≤ 100 ms; (d) 64 clients, p99 ≤ 20 ms. Name a config (or "none") for each.
   - **You:** (a) `minilm`, (b) `minilm_batched`, (c) `minilm_batched`, (d) `minilm_delay`.

_TODOs: `predict_delay` yours, correct (latency = 1 / throughput: Little's law with one client). `pick_config` written by Claude at your request._

### Predictions vs actual
_Run Dec 13, plugged in. Score ~1.5/5._

| # | You | Actual | |
|---|---|---|---|
| 1 | 2 + 1.9 = 3.9 ms, ~263 req/s, half of no delay; preferred sizes fix it only if 1 is a size | `minilm_delay` **4.4 ms, 220 req/s** (no delay: 1.8 ms, 512): **2.3× worse**, queue exactly **2.08 ms**. `minilm_delay_pref`: **4.6 ms, 199**: not fixed, a queue of 1 never reaches size 4 | ¾: the method and the size-1 reasoning are right |
| 2 | throughput up; batches stay at 8 | batches **16.0** (was 8.4): the 2 ms wait **merged the two groups**. Throughput **same** (1,039 vs 1,055), p99 **better**: 20.7 → **16.3 ms**, queue 6.3 → 1.9 ms | ✗ |
| 3 | ×2, ~1,000 req/s | **663** vs 574 at 16 clients: **+15%** | ✗ |
| 4 | better: 2 copies + more clients; limit: timeout | **1,366 vs 1,348** req/s (+1%), p99 86 → 76 ms. Average batch **23** (vs 54): the two copies split the queue into smaller batches. The limit is the **one GPU's compute** | ¼ |
| 5 | (a) `minilm` (b) `minilm_batched` (c) `minilm_batched` (d) `minilm_delay` | (a) any no-delay config (p99 2.9–3.1 ms; the delay configs miss at 5.5) ✅ (b) **`minilm_delay`** (p99 16.3); `minilm_batched` misses by a hair (20.7) ✗ (c) all four batching configs meet 100 ms, `batched_x2` highest by 1% ✅ (d) **none**: a batch of 64 alone takes ~40 ms ✗ | ½ |

### Results
perf_analyzer, closed loop, 1 sentence per request. req/s · p99 ms · average batch

| config | 1 client | 4 | 16 | 64 |
|---|---|---|---|---|
| `minilm` | 493 · 3.1 · 1 | 545 · 10.5 · 1 | 574 · 40.5 · 1 | 582 · 134 · 1 |
| `minilm_x2` | 509 · 3.1 · 1 | 644 · 8.2 · 1 | 663 · 35.8 · 1 | 602 · 115 · 1 |
| `minilm_batched` | 512 · 2.9 · 1 | 794 · 6.0 · 2 | 1,055 · 20.7 · 8.4 | 1,348 · 86.2 · 54 |
| `minilm_batched_x2` | 520 · 3.0 · 1 | 897 · 9.7 · 1.5 | 1,129 · 21.3 · 5.0 | 1,366 · 75.9 · 23 |
| `minilm_delay` (2 ms) | **220 · 5.5** · 1 | 613 · 7.7 · 4 | 1,039 · **16.3 · 16** | 1,365 · 83.6 · 57 |
| `minilm_delay_pref` | 199 · 5.6 · 1 | 891 · 7.1 · 4 | 1,018 · 16.5 · **8** | 1,302 · **69.8 · 33** |

**Which config to deploy** (`pick_config`): 1 client, p99 ≤ 5 ms → `minilm_batched_x2` (520 req/s, but all no-delay configs are within noise) · 16 clients, ≤ 20 ms → **`minilm_delay`** · 64 clients, ≤ 100 ms → `minilm_batched_x2` (1,366; `delay` 1,365, `batched` 1,348) · 64 clients, ≤ 20 ms → **none**

![day18](../triton/day18.png)

### Notes (Claude)
- **A queue delay is a 1-client tax.** Every request waits the full 2 ms because nobody else can join: 1.8 → 4.4 ms, 512 → 220 req/s. `predict_delay` said 3.6 ms / 276 req/s; the extra ~0.7 ms is client and network time it ignores.
- **But at 16 clients the delay fixed Day 17's two groups.** Without a delay, group B starts the instant group A's batch ends, and the groups never merge (batch 8.4). With 2 ms, Triton holds B's first arrivals until A's 8 also return, so every batch is the full 16. Throughput is the same (16 in 12.8 ms ≈ two 8s in 2 × 7.5 ms), but **p99 drops 20.7 → 16.3 ms**: every request now waits exactly one batch, never "the batch ahead plus mine". That's the only config that meets 20 ms at 16 clients.
- **Preferred sizes undid it.** With 8 in `preferred_batch_size`, Triton fires the moment 8 are queued, so the groups split again (batch 8.0). At 64 clients it fired at 32 (batch 33): the **lowest p99 at 64 (70 ms)**, because smaller batches mean a shorter worst-case wait, at −3% throughput. Preferred sizes should match the load you expect, not "every power of 2".
- **Two copies on one GPU: +15% without batching, +1% with.** At batch 1 the GPU has idle gaps between kernels (1.6 ms of compute for ~0.5 ms of math) that a second copy fills a little. With batching the GPU is already busy with math, so a second copy just splits the queue (average batch 54 → 23) and the two copies take turns on the same cores. Second instances pay off with **more GPUs**, CPU-heavy backends (Python, tokenization), or models too small to fill the GPU.
- **No config meets p99 ≤ 20 ms at 64 clients.** Little's law: 64 clients / ~1,350 req/s ≈ 47 ms average. The fix isn't a Triton knob; it's less work per request (next question).
- The `minilm` p99 at 64 clients was 134 ms today vs 366 on Day 17: no-batching tails are noisy between runs. p50s match within ~10%.

### Questions
1. At 16 clients, a 2 ms delay made batches exactly 16 and cut p99 from 20.7 to 16.3 ms, with the same throughput. Explain with the two-group timeline. Why didn't p50 change?
   - **You (voice):** the delay made batches exactly 16; before, Triton started whenever the GPU was free ✅. p50: not sure. **Fix (½):** throughput didn't change, so by **Little's law** the *average* latency can't change either: 16 clients / ~1,040 req/s ≈ 15.4 ms in both. p50 sits near that average. The delay only removed the **spread**: before, a request either caught the next batch of 8 or waited for the other group's batch first; now everyone waits exactly one batch of 16. Same average, narrower spread → lower p99.
2. `minilm_delay_pref` at 16 clients went back to batches of 8. Why? Which preferred sizes would you set if you expect ~16 concurrent clients?
   - **You:** the delay passed before 16 arrived; increase the delay. **Fix (0):** the delay never got a chance. **8 is a preferred size**, so the moment 8 requests are queued Triton runs them *without waiting*: group B's 8 fire on their own, and the groups split again. Fix: preferred sizes that match the expected load: **`[16, 32, 64]`** (drop 4 and 8), keeping the 2 ms delay. A longer delay wouldn't help: preferred sizes cut the delay short.
3. Two copies without batching gave +15%, not 2×. Why? Name one situation where a second instance would help a lot.
   - **You:** both copies share the same GPU; on a second GPU it would be ~2× ✅. **(1)** Added: the +15% exists at all because one copy at batch 1 leaves gaps (1.6 ms of GPU time for ~0.5 ms of math) that the other copy fills. Second copies also help when the backend is CPU-heavy (Python, tokenizing).
4. Your embedding service has ~1 client all night and ~64 during the day. Pick one config. What does it cost you at night, and what does it buy during the day?
   - **You:** night = few requests, one client is fine; day = more requests, so you need this config; the GPU is free for other work at night. **Fix (¼):** the question asks for **one** config, since you can't switch at sunset. Pick **`minilm_batched` (no delay)**: at night it costs **nothing** (1.8 ms, same as no batching), and by day it gives 1,348 req/s, within 1% of the best. `minilm_delay` would make every night request **2.4× slower** (4.4 ms) to buy +1% by day. A delay only pays off when it reliably merges groups (16 clients: p99 20.7 → 16.3).
5. Nothing met p99 ≤ 20 ms at 64 clients. Give three ways to meet it that aren't Triton knobs, and estimate one with numbers. (Hint: the sentences average **30 real tokens** but are padded to 128.)
   - **You:** group requests of similar length instead of padding to 128 ✅; fewer clients; a stronger GPU ✅. **Fix (¾):** good answer, missing the estimate. Padding to the **real length** (~30 tokens, so ~32): ~4× less work per sentence → a batch of 64 ≈ 47 / 4 ≈ **12 ms** → ~5,000 req/s → Little's law: 64 / 5,000 ≈ **13 ms**: meets 20 ms. Others: fp16 / TensorRT (~2× on this GPU), a smaller model, more GPUs. "Fewer clients" doesn't fix it: requests that can't get in wait at the gateway instead (that's admission control, Week 4). Score: **2.5/5**.


## Day 19: Week 3 write-up, revision of Weeks 1–3, quiz

- [ ] Revise (~45 min): [`../REVISION.md`](../REVISION.md), one page: every formula with a number from your own runs, and your 7 recurring mistakes at the end
- [ ] "What I learned" for Days 14–18 (~30 min, by voice is fine; Claude tidies them)
- [ ] Review the write-ups (~30 min): [`README.md`](README.md) (Days 14–16) and [`../triton/README.md`](../triton/README.md) (Days 17–18). Correct anything that doesn't match what you saw. Root README updated
- [x] Week 3 quiz (~45–60 min, by voice, **no notes**): covers all 3 weeks, 5 of 10 on queueing

### Quiz
1. **Closed loop with think time.** 40 users, each thinks 4 s between requests, and a response takes 1 s when the server isn't busy. What throughput do you expect? The server can do at most 6 req/s: what actually happens, and what is the response time then?
2. **Same throughput.** A Triton config change leaves throughput at 1,040 req/s with 16 clients. What is the average latency before and after? The p99 dropped from 21 to 16 ms: how is that possible if the average didn't move?
3. **Slots.** 64 users, 16 slots, each request takes 2 s once running, no think time. TTFT p50 ≈ ? Then the slots go to 64: what happens to TTFT and to TPOT, and which matters more for the user?
4. **Open-loop overload.** A closed-loop test says capacity is 10 req/s. Under real (open-loop) traffic, TPOT is 15% higher than in that test. Traffic arrives at 10 req/s for 5 minutes. What's the real capacity, how long is the queue after 5 minutes, and how long does the last request wait?
5. **Bursts.** Embeddings at 300 req/s on a server that does 500 (no batching, 2 ms each). p50 is 2.5 ms but p99 is 15 ms, and nothing is overloaded. What did the p99 request experience? Roughly what average wait do you expect at 60% busy, and at 90%?
6. **What fits.** A 7B model: 28 layers, 4 KV heads, head_dim 128, KV in bf16. KV bytes per token? You have 0.8 GiB for KV: how many tokens, and how many 320-token requests run at once? Why might vLLM still run slightly more than that, and what does it cost?
7. **One principle, two results.** int4 made Qwen-1.5B 2.35× faster per token at 1 user but only 1.22× at 64 users. Dynamic batching gave Qwen decode ~45× but MiniLM only ~2.4×. Explain all four numbers with one idea.
8. **Evals.** Model A scores 80% and model B 74% on the same 200 questions. Is A really better? Give each interval. How many questions per model would you need to trust a 6-point gap?
9. **Prefix caching.** An agent forks one 1,000-token context into 10 branches, each adding 30 unique tokens. Hit rate with vLLM's 64-token blocks vs SGLang's token-level cache? Separately: on Day 16, turning the cache off doubled **TPOT**, not just TTFT. Why would decode get slower?
10. **Week 4 preview.** You put a gateway in front of vLLM: capacity 10 req/s, TTFT SLO 3 s. At what queue length should the gateway start rejecting (HTTP 429) new requests, and why is rejecting better than queueing them? Which two alerts page a human?

### Quiz results
_Dec 14, by voice, no notes: **4.25 / 10** (Week 1: 6.75, Week 2: 4.5). Queueing questions (1–5, 10): 2.75 / 6._

| # | Topic | Score | What was missing |
|---|---|---|---|
| 1 | 40 users, think 4 s, server max 6 req/s | ½ | X = 40 / 5 = **8** ✅, queueing ✅. But a **closed loop doesn't pile up forever**: waiting users can't send. It settles at 6 req/s: 6 = 40 / (R + 4) → **R ≈ 2.7 s** |
| 2 | Same throughput, p99 21 → 16 ms | ¼ | "Same latency" ✅ but used Q1's numbers. **16 / 1,040 = 15.4 ms** both times. Throughput didn't change: the **spread** narrowed (everyone waits exactly one batch) |
| 3 | 64 users, 16 slots, 2 s each | ½ | Rounds idea ✅, but TTFT excludes your own run and steady state is the same for all: 64 / (16/2) = 8 s − 2 = **6 s** = 2 × (64/16 − 1). 64 slots: TTFT ~0 ✅; TPOT gets **worse** (bigger steps, Week 2: 20 → 42 ms) |
| 4 | Capacity 10 closed-loop, TPOT +15% open-loop | ½ | 10 / 1.15 = **8.7** ✅. Arithmetic: 1.5 × 60 = 90, not 45. Queue (10 − 8.7) × 300 ≈ **390**, last wait 390 / 8.7 ≈ **45 s** |
| 5 | Bursts at 60%; wait at 60% vs 90% | ½ | Bursts ✅. Wait ≈ ρ / (1 − ρ) × service: 60% → 1.5 × 2 = **3 ms**; 90% → 9 × 2 = **18 ms**. Waiting **explodes** near 100%, it doesn't creep (said 2 → 3 ms) |
| 6 | 7B KV math, 0.8 GiB | ¾ | 57,344 B ✅, ~15,000 tokens ✅, 46 ✅. Running more: vLLM admits by **current** blocks, not the full 320 → later **preempts** (recompute). Said PagedAttention saves waste (related, not the reason) |
| 7 | int4 2.35× vs 1.22×; batching 45× vs 2.4× | ½ | Batching half ✅. One idea: **memory-bound vs compute-bound**. int4 helps when the step waits on reading weights (1 user); at 64 users the step is **compute** (64 rows of matmul + dequant), not prefill |
| 8 | 80% vs 74% on 200 questions | 0 | Intervals: A 80 ± **5.5** (74.5–85.5), B 74 ± **6.1** (67.9–80.1): **overlap**, not proven. 6-point gap: n ≈ 2 × 1.96² × p(1 − p) / 0.06² ≈ **~375 per model** (a paired test on the same questions needs fewer) |
| 9 | Fork 10 branches; cache off doubled TPOT | ¼ | Direction ✅, no numbers. Prompt 1,030: SGLang 1,000 / 1,030 = **97%**; vLLM 15 full blocks = 960 / 1,030 = **93%**. TPOT: the KV **within** a request is still cached. Cache off means huge **prefills ride in the same steps** as decodes (chunked prefill), so every step is slower |
| 10 | Gateway: capacity 10, TTFT SLO 3 s | ½ | Wait = queue / capacity ≤ 3 s → reject above **~30 queued**. Reject ✅ (goodput; also fails fast so the client can retry elsewhere). Page: down + TTFT SLO ✅; queue is a dashboard, not a page |

**Pattern:** formulas are used now (Week 2 they weren't), but: closed vs open loop mixed up (Q1), numbers carried over from the previous question (Q2), the ρ / (1 − ρ) blow-up not felt yet (Q5), and Little's law not reached for when the queue-length answer was one division away (Q10). Week 4's gateway is exactly Q10: it'll be coded.
