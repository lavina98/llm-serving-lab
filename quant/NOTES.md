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
