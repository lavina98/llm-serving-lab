# Week 2: vLLM

Week 1 built a serving engine from scratch: naive → static → continuous batching, with batched prefill and a prefill budget. Week 2 runs **vLLM**, the engine most companies actually deploy, and asks two questions:
1. **What does vLLM do that our engine doesn't, and how much is each part worth?** PagedAttention, CUDA graphs, chunked prefill, prefix caching.
2. **How do you size and tune it?** KV cache math, `max_num_seqs`, `gpu_memory_utilization`, `max_num_batched_tokens`, and the metrics to watch in production.

Same load generator ([`../loadgen`](../loadgen/)), same SLO (TTFT ≤ 500 ms, TPOT ≤ 50 ms), same laptop: RTX 3050 8 GB. vLLM runs in **WSL2** (Linux only), in `~/vllm-env`; the benchmarks run from Windows and reach it on `localhost`.

| Day | Topic | Status |
|---|---|---|
| 8–9 | vLLM up; GPT-2 on vLLM vs our own engine. Then PagedAttention + KV cache math on Qwen2.5-1.5B (one sitting) | ✅ |
| 10 | Knobs: `max_num_seqs`, `gpu_memory_utilization`, CUDA graphs on/off (`enforce_eager`) | ✅ |
| 11 | Chunked prefill (`max_num_batched_tokens`, our Day 6 budget) + prefix caching | ✅ |
| 12 | Observability: vLLM `/metrics`, Prometheus + Grafana, the 5 numbers to alert on | ✅ |
| 13 | Write-up + Week 2 quiz | ✅ |

---

## Day 8: vLLM vs our own engine (`day8.py`)

Same GPT-2, same GPU, same load generator and workloads as Day 6. The only change is the engine. Whatever vLLM wins by is the value of what it has and we don't:
- **CUDA graphs:** a decode step replays ~200 kernel launches as one (our Day 6 step: 6 ms at batch 1–8, mostly launch overhead)
- **PagedAttention:** the KV cache lives in fixed-size blocks (16 tokens in the paper, 64 in vLLM 0.34), with no left padding and no re-copying when requests join or leave
- **Chunked prefill:** long prompts are split and mixed into decode steps, so no request freezes for a whole prefill (our ITL p99 54 ms on mixed)
- **A scheduler in tight code**, with the CPU work (tokenizing, detokenizing, streaming) overlapped with the GPU, instead of our single Python loop
- **max_num_seqs 256** (our max_batch 16–64)

### Setup (done by Claude)
- vLLM installed in WSL Ubuntu, in `~/vllm-env` (Python 3.12). WSL's own downloads from PyPI ran at ~80 KB/s (one slow CDN edge), so the packages were downloaded on Windows with `uv pip install --python-platform x86_64-manylinux_2_28 --target` and copied in
- `day8.py` starts our server (Windows), runs everything, stops it, then starts `vllm serve gpt2` in WSL (`--gpu-memory-utilization 0.5 --max-model-len 1024`) and runs the same workloads. Windows reaches WSL on `localhost:8000`

### Tasks
- [ ] Read (~25 min): the vLLM blog post, [Easy, Fast, and Cheap LLM Serving with PagedAttention](https://blog.vllm.ai/2023/06/20/vllm.html) (all of it), and the [PagedAttention paper](https://arxiv.org/abs/2309.06180) (abstract + Figure 2)
- [ ] Predictions (below), **before** running
- [ ] TODO: `parse_metrics()` in `day8.py` (~10 lines): Prometheus text → {name: value}. The sampler uses it to read vLLM's batch size, queue and KV-cache use during each run
- [ ] Plugged in, Best performance; `cd vllm` → `python day8.py` (~10 min)
- [ ] Questions, "What I learned"

### Predictions (before running)
Setup facts. Ours (Day 6, max_batch 16): fixed 21.4 req/s, TPOT 9.9 ms, ITL p99 14 ms; mixed 6.9 req/s, ITL p99 54 ms. Our decode step: 6 ms at 1–8 rows, 8.4 at 16, 20 at 64. GPT-2's weights are ~250 MB; this GPU reads memory at ~190 GB/s, so just reading the weights takes ~1.3 ms per step.
1. **A, fixed, 16 users:** vLLM ≈ _21.4__ req/s (_1__× ours), TPOT ≈ __9.9_ ms. Why?setup like us only
2. **A, mixed:** vLLM ITL p99 ≈ _40__ ms (ours 54). Why? chunked prefill
3. **C, 128 users, fixed:** vLLM ≈ __100_ tok/s, ours (max_batch 64) ≈50 ___ tok/s.
4. **vLLM's startup log** reports its KV cache size in tokens. At `gpu_memory_utilization 0.5` (~4 GB) with GPT-2 at ~36 KB/token: ≈ _10k__ tokens, so ≈ _10__ requests of 1,024 tokens fit at once.

### Predictions vs actual
_Actual = run on Dec 1, plugged in. Ours first, then vLLM, same session. Comments by Claude._

| # | Predicted | Actual | |
|---|---|---|---|
| 1 | fixed, 16 users: vLLM 21.4 req/s (1×), TPOT 9.9 ms | **56.2 req/s (2.7×)**, TPOT **3.6 ms** (ours 10.4) | ❌ |
| 2 | mixed: ITL p99 40 ms, chunked prefill | **10.1 ms** (ours 55) | ½: right reason, 4× too pessimistic |
| 3 | 128 users: vLLM 100 tok/s, ours 50 | **5,698 tok/s** vs ours **553** (10×) | ❌ off by ~50× (req/s, not tok/s?) |
| 4 | KV cache ≈ 10k tokens, 10 requests of 1,024 | **95,552 tokens, 93×** | ❌ arithmetic: 3.5 GB ÷ 36 KB ≈ 100k, not 10k |

**Results (vLLM / ours):** fixed **2.7×**, mixed **4.4×**, open loop at 32 req/s **11×** (100% vs 0% SLO), 64 users **17×**. Chart: `day8.png`.

1. **The per-step cost is the headline:** vLLM's TPOT is **1.7 ms at 1 user** (ours 6.8) and **3.4–3.6 ms at 16** (ours 10.4). GPT-2's weights take ~1.3 ms to read, so vLLM runs close to the **memory floor**, while ours spends ~5 of its 6.8 ms on overhead: ~200 kernel launches from Python, HF's generic model code, our Python scheduler. That's **CUDA graphs + fused kernels (FlashAttention) + a scheduler that overlaps CPU work with the GPU**. Day 10 measures the CUDA-graph share with `enforce_eager`.
2. **Mixed sizes: ITL p99 10 vs 55 ms.** vLLM's chunked prefill (on by default) mixes prompt chunks into decode steps, so a 512-token prompt never freezes the batch. Ours froze everyone for up to 207 ms per group prefill.
3. **Our engine fell off a cliff from 12 req/s, and the cause is memory.** Our server's GPU memory went from **1.5 GB to 7.7 GB of 8 GB** during the 24 req/s run (Claude re-ran it to check), and the decode step from 8 ms to **70–137 ms**. Every row is padded to the longest one (up to 768 tokens × 30–60 rows), every join **copies the whole batch's KV cache** (old + new, briefly twice), and each prefill computes logits for **every** prompt position (n × T × 50,257 vocab). Near the 8 GB limit, Windows starts spilling GPU memory into system RAM, and everything slows down, including the later 16-user run (step 36 ms, vs 10 ms fresh). **vLLM reserves a fixed KV pool at startup (95,552 tokens), stores it in blocks with no padding or copying, and only admits what fits.** Its memory never grows during a run. That is PagedAttention's real job: not just less waste, but **predictable memory**.
4. **vLLM never hit its limit in B:** 100% SLO at 32 req/s with a mean batch of only 8.8 and TPOT 2.9 ms. Our test simply didn't go high enough. Its tok/s kept growing to 128 users (5,698), with TPOT 3.4 → 10 → 19 ms at 16 / 64 / 128. Decode does get more expensive with batch size, just from a 3× lower starting point.
5. **Even at 1 user, vLLM is 3.9× faster** (8.7 vs 2.2 req/s). No batching involved: pure per-step efficiency.

### Questions
1. Which of vLLM's features explains most of the gap in A fixed? How would you prove it? (Day 10 does: `enforce_eager`.)paged attention

*Fixed:* not PagedAttention: on the fixed workload every request has the same length and they join together, so there's little padding to save. The gap is **per-step speed**: TPOT 3.6 vs 10.4 ms at 16 users, and 1.7 vs 6.8 ms at **1 user**, where paging and batching can't matter at all. That's CUDA graphs (one launch instead of ~200), fused kernels, and a scheduler that overlaps CPU work with the GPU. **Proof:** rerun vLLM with `--enforce-eager` (no CUDA graphs) and see how much of the 1.7 ms comes back (Day 10).
2. Our server's TPOT rose from 6 → 20 ms as the batch grew 8 → 64. What did vLLM's do at 64–128 users, and why?it did attention paging so more users could come and also prefill chuncking so itl did not increase significantly

*Fixed:* vLLM's TPOT rose too, 3.4 → 10.0 → 19.4 ms at 16 / 64 / 128 users: decode does real work past ~16 rows on any engine (Day 6). But from a 3× lower base, and **smoothly**. Ours went 10 → 175 ms at 64 users, because our memory blew up (note 3 above). Paging is the right idea for the *users-fit* part ✅ (vLLM ran 108 at once), but TPOT itself comes from per-step efficiency. Chunked prefill keeps **ITL** low (41.6 vs 699 ms at 128 users), not TPOT.
3. In B, where does vLLM's goodput stop following the arrival rate? What's the limit there: the GPU, the KV cache, or the CPU?gpu 

*Fixed:* trick question: **it never stopped.** 100% SLO and goodput = arrival rate all the way to 32 req/s, with a mean batch of only 8.8 and KV use far below its 95k tokens. We didn't push hard enough. The closed loop shows where it heads: at 128 users TPOT reached 19 ms and TTFT p99 658 ms (91% SLO). So the limit would be **GPU compute** (decode steps get slower with batch size), long before the KV cache (95,552 tokens ÷ 320 per request ≈ 300 requests) or the CPU. You named the right limit, but read the table first: the answer was "not reached".
4. The startup log's "maximum concurrency" figure: how is it computed, and why is it a *worst case*? many instances started together

*Fixed:* it's **KV cache tokens ÷ max_model_len**: 95,552 ÷ 1,024 = **93.3×**. It's a worst case because it assumes every request uses the **full** context. Ours use 256 + 64 = 320 tokens (fixed) or up to 768 (mixed), so ~300 fixed-size requests would fit at once. Real capacity depends on your traffic's real lengths: always compute it from your own token distribution, not the log line.
5. Name one thing our engine does that vLLM does too, and one measurable thing vLLM does that ours doesn't, with the number from today's run. we also do contigous batching so does vllm. vllm does paged ttanetion and prefillchunk which we dont

*Added:* ✅ both right. The question asked for numbers: **ITL p99 on mixed: 10 ms (vLLM) vs 55 ms (ours)**, from chunked prefill; **GPU memory: fixed 95,552-token KV pool vs ours growing to 7.7 of 8 GB**, from PagedAttention; and **TPOT 3.6 vs 10.4 ms** from CUDA graphs and fused kernels, which you didn't list.

## Day 9: PagedAttention + KV cache math (`day9.py`), same sitting as Day 8

Now a real chat model: **Qwen2.5-1.5B-Instruct** in bf16, 12× GPT-2's parameters. The question: **how many requests fit on an 8 GB GPU, and what happens when they don't?**

vLLM's memory plan at startup:
```
8 GB x gpu_memory_utilization (0.85) = 6.8 GB budget
  - weights         1.54 B params x 2 bytes ≈ 3.1 GB
  - overhead        activations for the largest batch + CUDA graphs ≈ 0.5 GB
  = KV cache        everything left, cut into 64-token BLOCKS (PagedAttention; the paper used 16)
```
A request takes blocks as it grows: a 512-token prompt needs 8 blocks, and one more every 64 generated tokens. When there are no free blocks, the scheduler **stops admitting** newcomers (they queue). If running requests still need to grow, it **preempts** one: frees its blocks, puts it back in the queue, and recomputes it later.

### Tasks
- [ ] Reading: same as Day 8 (the PagedAttention blog post covers blocks, the block table and sharing)
- [ ] Predictions (below)
- [ ] TODO: `kv_bytes_per_token(cfg)` and `predict_kv_tokens(cfg, gpu_gb, gpu_util, overhead_gb)` in `day9.py` (~6 lines total; the formulas are in the docstrings)
- [ ] `python day9.py` (~12 min):
  - A: your KV prediction vs vLLM's startup log
  - C: 4 → 64 users with the full KV cache
  - B: the same load with the KV cache capped at 128 blocks × 64 = 8,192 tokens
- [ ] Questions, "What I learned"

### Predictions (before running)
Setup facts. GPT-2: 12 layers, 12 heads, hidden 768 → 36 KB/token. Qwen2.5-1.5B: 28 layers, 12 query heads but only **2 K/V heads** (grouped-query attention), hidden 1,536, 1.54 B params.
head dim = 1536/12= 128
token = 2* 1536 * 2* 128 *2 /1024 = 1536 KB

 Workload: 512-token prompt → 256 output tokens, so up to 768 tokens of KV per request.
1. Qwen's KV per token is bigger / smaller than GPT-2's 36 KB: ≈ 1536___ KB. Why, with 12× the parameters? bigger. because more params and more hidden layers
2. vLLM's KV cache at 0.85 of 8 GB ≈ _2539__ tokens ≈ __3_ requests of 768 tokens at once.
0.85*8- 1.54*2 (0 overhead) = 
3. **B, capped at 8,192 tokens, 64 users:** running at once ≈ ___; TTFT p50 ≈ better / worse than with the full cache, by about ___×; preemptions: yes / no?

*Fixed (Claude):*
- **1.** The formula has the **layers** in it, not the hidden size: 2 (K,V) × **28 layers** × **2 KV heads** × 128 head_dim × 2 bytes = **28,672 B ≈ 28 KB**. That is **smaller** than GPT-2's 36 KB, not bigger. Your head_dim (128) was right; the slip was putting 1,536 where 28 goes. The "why" is the real lesson: **KV size doesn't follow parameter count.** It follows layers × KV heads × head_dim. Most of Qwen's parameters are in the MLPs and the embedding, and those store nothing per token. Grouped-query attention cuts KV heads from 12 to 2. With full multi-head attention, Qwen would need 2 × 28 × 12 × 128 × 2 = 172 KB/token, 6× more.
- **2.** Your method was right: budget − weights, then divide by bytes/token. It inherited the 1,536 KB error, though. With 28 KB/token it gives (6.8 − 3.08) GB / 28,672 ≈ 130K tokens with zero overhead, or 112K with 0.5 GB of overhead. vLLM actually gave **71,680 tokens ≈ 93 requests** of 768 tokens. The gap from 112K comes from overhead (see Q1).
- **3.** Skipped. Actual: **10.9 running** (8,192 / 768 = 10.7), TTFT p50 **18× worse** (26.0 s vs 1.4 s), and **yes, 68 preemptions**.

### Predictions vs actual
| | Predicted | Actual | Score |
|---|---|---|---|
| 1. KV per token | 1,536 KB, bigger | **28 KB, smaller** (GQA: 2 KV heads) | 0 |
| 2. KV cache | 2,539 tokens ≈ 3 requests | **71,680 tokens ≈ 93 requests** (17.5× at 4K context) | ½ (method right) |
| 3. Capped, 64 users | (skipped) | 10.9 running, TTFT 18× worse, 68 preemptions | – |

**½ / 2 attempted.**

### Results
**A.** Formula 112,304 tokens vs vLLM 71,680 (1,120 blocks × 64 = 1.91 GiB). vLLM's first-pass planner agrees with the formula: the squeeze log says it would have made `num_gpu_blocks=1758` = 112,512 tokens, within 0.2% of the prediction. vLLM 0.34's extensible KV cache then measures memory again **after warmup** and settles on 1,120 blocks.

**C. Full KV cache** (512 → 256 tokens)
| Users | req/s | TTFT p50 | TPOT p50 | ITL p99 | Running | KV max | Preempt |
|---|---|---|---|---|---|---|---|
| 4 | 0.80 | 373 ms | 18.2 | 20 | 3.9 | 4% | 0 |
| 16 | 2.54 | 920 ms | 20.7 | 25 | 14.9 | 17% | 0 |
| 64 | **5.23** | 1.4 s | 42.8 | **363** | 55.1 | 69% | 0 |

**B. KV capped at 8,192 tokens**
| Users | req/s | TTFT p50 | TPOT p50 | ITL p99 | Running | KV max | Preempt |
|---|---|---|---|---|---|---|---|
| 4 | 0.80 | 289 ms | 18.3 | 21 | 3.9 | 38% | 0 |
| 8 | 1.47 | 553 ms | 19.1 | 21 | 7.7 | 76% | 0 |
| 16 | 1.79 | 1.1 s | 21.3 | 108 | 10.4 | 100% | 6 |
| 32 | 1.77 | 7.9 s | 22.0 | 131 | 10.6 | 100% | 24 |
| 64 | **1.79** | **26.0 s** | **22.2** | 134 | **10.9** | 100% | **68** |

### Notes (Claude)
1. **The cap is a ceiling on the batch.** Once 16 users need more than 8,192 tokens, the number running stops at 10.7 (8,192 / 768) and throughput flattens at 1.79 req/s. Every extra user only adds queueing: TTFT p50 goes 1.1 s → 7.9 s → 26 s. The full cache keeps scaling to 55 running and 5.23 req/s (2.9× more).
2. **TPOT is better when capped** (22 vs 43 ms at 64 users), because only 11 requests share each step. Running out of KV memory doesn't make the steps slower. It makes people wait to get in.
3. **Up to 8 users, the two runs are identical:** 8 × 768 = 6,144 tokens < 8,192. KV capacity only matters once the batch would need more than you have.
4. **ITL p99 of 334–363 ms with the full cache at 32+ users.** This is new compared to GPT-2. A step that carries a full prefill chunk (a few thousand prompt tokens) is **compute-bound** on a 1.5B model: about 2 × 1.5B × 2K ≈ 6 TFLOP ≈ 0.3 s on a 3050 (estimate). Every decode that rides in that step waits for it. Chunked prefill caps the spike. It can't remove it. Day 11 tunes the chunk size.
5. **The extra memory over the 0.5 GB guess.** The log's accounting for the 6.8 GiB budget: weights 2.98 + non-torch (CUDA context etc.) 0.23 + CUDA graphs 0.43 + transient activations 0.42 + KV 1.91 = 5.97 GiB. The remaining ~0.8 GiB is probably what Windows already held (only 6.98 of 8 GiB was free at startup) plus allocator slack. On a headless server GPU this would mostly go to KV.

### Questions
1. Your predicted KV tokens vs vLLM's log: how far off, and which term of the formula was wrong (weights, overhead, GiB vs GB)?
2. Grouped-query attention: what does it trade, and why does every modern serving model use it?
3. In B, did the cap show up as **queueing** (TTFT) or as **slower steps** (TPOT)? Why that one?
4. Why does PagedAttention waste < 1 block per request, while our Week 1 engine wasted (longest row − own length) per row?
5. Preemption: vLLM frees a running request's KV and **recomputes** it later instead of copying it to CPU memory. When is recomputing cheaper than swapping?

*Added (Claude):*
1. Predicted 112,304 vs actual 71,680 tokens: 1.57× too high. **Weights were right** (2.98 GiB ≈ 3.2 GB vs our 3.08 GB). **GiB vs GB** actually goes the other way: 0.85 × 8 GiB = 7.3 GB, which would push the prediction *up*. **The overhead was wrong:** about 2 GiB in reality, not 0.5 GB (see note 5). The lesson: on a small GPU, "overhead" is not a rounding error. It's a third of what's left for KV.
2. **GQA** makes groups of query heads (here 6) share one K/V head. The cost is a little attention quality, since there are fewer distinct keys and values per layer. The gain is a KV cache 6× smaller per token. That means 6× more concurrent requests or 6× longer contexts on the same GPU, and decode reads 6× less KV from memory each step (decode is memory-bandwidth-bound). In serving, KV memory is usually the limit, so every modern model uses GQA: Llama 3, Qwen, Mistral and Gemma.
3. **Queueing.** vLLM only admits a request when its blocks fit. The cap therefore limits *how many run* (10.9), and everyone else waits before their first token: TTFT p50 is 26 s vs 1.4 s. The requests that do run share a *smaller* batch, so TPOT goes down (22 vs 43 ms). Preemptions show up only as a small tail: TPOT p99 44 ms and ITL p99 134 ms, which is the recompute work.
4. PagedAttention gives out KV in **64-token blocks, on demand, as a request grows.** Only the request's last block is partly empty, so the waste is < 64 tokens (~32 on average, < 5% of 768). Nothing is reserved for tokens not yet generated. Our Week 1 engine kept one rectangular tensor. Every row was padded to the **longest** row, and the whole tensor was copied on each join. A 20-token request next to a 700-token one wasted 680 slots.
5. Compare the time per token for each option (estimates, Qwen on this laptop):
   - **Swap:** 28 KB out over PCIe, then back in. At ~10 GB/s that's ≈ 6 µs per token.
   - **Recompute:** one prefill token is 2 × 1.5B = 3 GFLOP. At ~20 TFLOPS that's ≈ 150 µs per token.

   So for a GQA model, swapping would actually be **faster** in raw time. Recompute wins when the GPU is fast relative to PCIe (an H100 does about 1,000 TFLOPS), when the KV per token is large (no GQA), or when the sequence is short. vLLM V1 still picks recompute for every model because it's **simpler and needs no extra resources**: no pinned CPU memory pool (the log even says pinned memory isn't available on WSL), no PCIe traffic competing with other copies, and nothing to keep in sync. If the KV cache is sized properly, preemption should be rare anyway (0 in run C).

### Setup notes (Claude, Dec 1)
- vLLM **0.34.0** with PyTorch 2.14 (CUDA 13.0) in `~/vllm-env`. Smoke test: GPT-2 up in 53 s; Qwen2.5-1.5B up in 65 s, answers "The capital of France is" → " Paris."
- This version's defaults differ from the 2023 paper: **64-token KV blocks**, and **prefix caching on**. Days 8–9 turn prefix caching **off** (`--disable-prefix-caching`): the load generator's prompts are all "hello hello …", so with it on, vLLM would skip almost every prefill and the comparison would be unfair. Day 11 turns it back on, on purpose
- Both smoke-test startup logs (KV cache size, max concurrency) are kept out of these notes until after your predictions

---

## Day 10: vLLM's knobs (`day10.py`)

Day 8 showed vLLM's decode step is 4× faster than ours (1.7 vs 6.8 ms on GPT-2) but couldn't say **why**. Day 9 showed KV memory caps how many requests run. Today you turn vLLM's knobs and measure what each one costs or buys:

| Knob | Default here | What it trades |
|---|---|---|
| `--enforce-eager` | off (CUDA graphs on) | Graphs: one launch per step instead of ~200, for ~0.4 GiB of memory and slower startup |
| `--max-num-seqs` | 256 | Max requests running at once. Fewer → faster steps, but the rest **queue** |
| `--gpu-memory-utilization` | 0.9 (we use 0.85) | How much of the GPU vLLM may take. Everything above weights + overhead becomes KV cache |
| `--max-num-batched-tokens` | 2,048 on this GPU | Tokens per step: the chunked-prefill chunk size (our Day 6 prefill budget). **Day 11** |

**The decode-step model:** every step must read all the weights + every running request's KV from GPU memory. That reading time is the **floor**; no engine can go faster. Whatever is measured above the floor is overhead: **launch** (what CUDA graphs remove) + **other** (attention kernels, sampling, scheduler).
```
TPOT (eager) = floor + launch + other
TPOT (graphs) = floor + other
```

### Tasks
- [ ] Reading (~15 min): vLLM docs, [Optimization and Tuning](https://docs.vllm.ai/en/latest/configuration/optimization.html) (preemption, chunked prefill, `max_num_seqs`), and the [CUDA graphs section](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/) of the PyTorch blog (intro only)
- [ ] **YOUR CODE**, in `day10.py` (~10 lines total; `python day10.py` runs the check first and stops if it fails):
  - `decode_floor_ms()`: the memory roofline for one decode step
  - `overhead_split()`: split a measured step into floor + launch + other
  - `predict_queue_wait_s()`: Little's law for a closed loop with `max_num_seqs` slots (your queueing gap from Week 1)
- [ ] Predictions (below), **before** running
- [ ] `python day10.py` (~20 min, 8 vLLM restarts; plugged in)
- [ ] Questions, "What I learned"

### Predictions (before running)
Setup facts. Memory bandwidth ~190 GB/s. GPT-2: 248 MB of weights, vLLM TPOT 1.7 ms at 1 user (Day 8). Qwen2.5-1.5B: 3.1 GB of weights, 28 KB KV/token, TPOT 18 ms at 4 users (Day 9). Day 9, 64 users, default settings: 55 running, TPOT 43 ms, TTFT p50 1.4 s.
1. **A, 1 user, `--enforce-eager`:** GPT-2 TPOT ≈ __1.2_ ms (graphs: 1.7). Qwen TPOT ≈ _12__ ms (graphs: ~18). Which model gets the bigger **%** speedup from CUDA graphs, and why?
quen because it has more weights so more kernel launches
2. **A, memory floor at 1 user:** GPT-2 ≈ _3__ ms, Qwen ≈ __34_ ms. Which model is already closer to its floor with graphs?gpt because weight and time less
3. **B, `max_num_seqs 8`, 64 users:** TPOT ≈ __1.5_ ms (better / worse than 43), TTFT p50 ≈ _2__ s, req/s higher / lower than the default? ttft higher because of queing ... tpot better because more requets
4. **C, `gpu_memory_utilization 0.6`** (4.8 GiB): KV ≈ ___ tokens, or does vLLM refuse to start? (Day 9: weights 2.98 GiB, overhead ~2 GiB.) refuse no because no space left for kv actually

*Fixed (Claude):*
- **1.** Eager is **slower** than graphs. Turning graphs off can only add launch time, so both your numbers (1.2 < 1.7, 12 < 18) went the wrong direction. Actual: GPT-2 **5.7 ms** (3.5× slower than 1.6 with graphs), Qwen **16.5 ms** (only 1.03× slower than 16.0). The bigger % gain is **GPT-2's**, not Qwen's. Qwen does launch more kernels (28 layers vs 12). But each Qwen kernel reads a lot of weights, so the GPU is busy ~16 ms per step, and the CPU queues all the launches **while the GPU is still working** (launches are asynchronous). The launch time hides behind GPU work. GPT-2's GPU work is only 1.3 ms, so the GPU sits idle waiting for the CPU's next launch.
- **2.** Floors: GPT-2 **1.34 ms**, Qwen **16.2 ms**. Yours were both ~2× high, maybe counted 2 bytes/param on top of byte counts that already include them. **Qwen** is the one at its floor: 16.0 ms measured vs 16.2 floor, i.e. 100% of the bandwidth (the floor uses 190 GB/s; the real figure is ~192). GPT-2 runs at 1.62 vs 1.34 = 1.2× its floor. A big model at batch 1 is purely memory-bound; a small one still has fixed per-step costs on top.
- **3.** TPOT **19.9 ms**: better than 43 ✅ (only 8 rows per step). The reason is the opposite of yours, though: **fewer** requests per step, not more. 1.5 ms is below even Qwen's 16 ms floor. TTFT p50 **38.2 s**, not 2 s: this is the queueing gap again. **Your own `predict_queue_wait_s` said 35.6 s.** 64 users / 8 slots = 7 groups waiting × ~5 s each. req/s **lower**: 1.47 vs 5.29.
- **4.** It **started**: 26,624 tokens (0.71 GiB), 35 Day 9 requests. Your reasoning followed my setup fact (2.98 + ~2 GiB > 4.8 GiB), but that ~2 GiB was misleading. About 0.8 GiB of it was Windows' memory, not vLLM's. vLLM's own overhead beyond weights is ~0.65 GiB at 0.6–0.7 (see note 4).

### Predictions vs actual
| # | Predicted | Actual | Score |
|---|---|---|---|
| 1 | eager GPT-2 1.2, Qwen 12 ms; Qwen gains more | **5.7 / 16.5 ms**; GPT-2 gains 3.5×, Qwen 1.03× | 0 |
| 2 | floor GPT-2 3, Qwen 34 ms; GPT-2 closer | **1.34 / 16.2 ms; Qwen at its floor** | 0 |
| 3 | seqs 8: TPOT 1.5 ms (better), TTFT 2 s | TPOT **19.9** (better ✅), TTFT **38.2 s**, req/s lower | ½ |
| 4 | 0.6 refuses to start | **starts, 26,624 tokens** | ½ (followed my misleading overhead figure) |

**1 / 4.**

### Results
**A. Where the decode step goes** (TPOT p50, ms; 64-token prompts → 256 tokens)
| Model | Users | Floor | Graphs | Eager | Launch (graphs save) | Other | Speedup |
|---|---|---|---|---|---|---|---|
| GPT-2 | 1 | 1.34 | 1.62 | 5.66 | **4.04** | 0.28 | **3.5×** |
| GPT-2 | 16 | 1.90 | 2.72 | 5.85 | 3.12 | 0.82 | 2.2× |
| GPT-2 | 64 | 3.69 | 6.17 | 6.73 | 0.57 | 2.48 | 1.09× |
| Qwen | 1 | 16.2 | 16.0 | 16.5 | **0.48** | ~0 | **1.03×** |
| Qwen | 16 | 16.7 | 18.3 | 18.9 | 0.52 | 1.66 | 1.03× |
| Qwen | 64 | 18.1 | 22.1 | 22.7 | 0.53 | 4.07 | 1.02× |

**B. `max_num_seqs`** (Qwen, 64 users, 512 → 256)
| max_num_seqs | Running | TPOT p50 | Your predicted wait | Measured TTFT p50 | req/s |
|---|---|---|---|---|---|
| 8 | 7.7 | 19.9 ms | 35.6 s | **38.2 s** | 1.47 |
| 32 | 30.0 | 29.1 ms | 7.4 s | **8.7 s** | 3.90 |
| 256 (default) | 55.4 | 42.4 ms | 0 | **1.4 s** | **5.29** |

**C. `gpu_memory_utilization`** (Qwen)
| Setting | Budget | vLLM's first estimate | KV it kept | KV tokens | Day 9 requests |
|---|---|---|---|---|---|
| 0.6 | 4.8 GiB | 1.36 GiB | 0.71 GiB | 26,624 | 35 |
| 0.7 | 5.6 GiB | 2.16 GiB | 1.53 GiB | 57,344 | 75 |
| 0.85 | 6.8 GiB | 3.36 GiB | 1.91 GiB | 71,680 | 93 |

### Notes (Claude)
1. **CUDA graphs matter when the CPU's launch time is longer than the GPU's work per step.** GPT-2 at 1 user: GPU 1.3 ms, CPU launches ~4 ms → graphs give 3.5×. Qwen: GPU 16 ms, launches hidden → 3%. This is also why our Week 1 GPT-2 engine was so overhead-bound: a small model makes launch costs show. On 70B models, graphs matter mostly at small batches and for latency-critical decode.
2. **More users hide launches too.** GPT-2's speedup falls 3.5× → 2.2× → 1.09× from 1 to 64 users: the launch count per step stays the same, but each kernel does more work.
3. **Little's law nailed B.** 35.6 vs 38.2 s and 7.4 vs 8.7 s: your one-line formula was within 7–15%. It runs slightly low because "service time" left out each request's prefill. At 256 slots it predicts 0 wait, but TTFT was 1.4 s. There, the queue is for **prefill compute**, not slots: 64 × 512 = 32K prompt tokens through a 2,048-token budget ≈ 16 steps × ~0.33 s. That's Day 11.
4. **Utilization isn't linear on this laptop.** 0.6 → 0.7 added 0.8 GiB of budget and 0.82 GiB of KV (all of it). 0.7 → 0.85 added 1.2 GiB but only 0.38 GiB of KV. At 0.85 the budget runs into what's **physically free**: Windows holds ~1 GiB (6.98 of 8 GiB free at startup). On a headless Linux server the line would stay straight up to ~0.9+.
5. **CUDA graphs cost memory:** GPT-2 eager got 3.47 GiB of KV vs 3.28 with graphs (0.17 GiB of graphs); on Qwen the graphs take 0.43 GiB. That's the trade in the knob table: on a tight GPU you could trade graphs for ~15k more Qwen tokens, which is only worth it for big models where graphs barely help.

### Questions
1. CUDA graphs: how many ms per step did they save on each model at 1 user? Why so different, when Qwen launches *more* kernels per step than GPT-2 (28 layers vs 12)? (Hint: launches are asynchronous.)
2. Why does the gap between graphs and eager shrink (in %) as users go 1 → 64?
3. B: how close was your Little's-law prediction to the measured TTFT? If it was off, which assumption broke (service time constant? prefill time? all slots always busy?)
4. B: which `max_num_seqs` would you deploy for the Day 9 SLO (TTFT ≤ 500 ms, TPOT ≤ 50 ms), and what would you do if no setting met it?
5. C: why can't vLLM just use 0.99 of the GPU? Name two things besides weights and KV that need GPU memory.

*Added (Claude):*
1. GPT-2 saves **4.0 ms** per step (5.7 → 1.6), Qwen **0.5 ms** (16.5 → 16.0). Launches are **asynchronous**: the CPU queues kernel after kernel while the GPU runs. On Qwen, each step's kernels keep the GPU busy ~16 ms (reading 3.1 GB of weights), which is longer than the CPU needs to launch them all, so the launch time disappears behind GPU work. On GPT-2 the GPU's work is 1.3 ms, but launching takes ~4 ms, so the GPU waits. **Graphs help when CPU launch time > GPU time per step**: small models, small batches.
2. The number of launches per step is fixed (per layer, per op), but the GPU work per step grows with the batch (more KV to read, bigger matmuls). At 64 users GPT-2's GPU work is ~6 ms, enough to hide most launches: 1.09×.
3. 35.6 vs 38.2 s (−7%) and 7.4 vs 8.7 s (−15%): close. Assumptions that broke: **service time left out prefill** (each 512-token prompt takes a share of a ~0.33 s chunk step before its first token), and slots don't free in neat waves. At 256 slots the model says 0, but **prefill** became the queue: 32K prompt tokens ÷ 2,048 per step ≈ 16 steps × ~0.33 s ≈ 5 s to clear the initial burst. Little's law is still the right first estimate. Then ask what else is a queue.
4. **None of them meets the SLO** at 64 users with 512 → 256: goodput 0.01 / 0.03 / 0.33 req/s. TPOT was fine everywhere (< 50 ms). TTFT failed everywhere. Deploy **256** (most req/s and most goodput), but the real answer is that this GPU is **over capacity** at 64 users. Day 9 met the SLO at 4 users (TTFT 373 ms) and half met it at 8. Fixes beyond the knobs: **cap the load per GPU** (admission control / rate limiting, return 429 past ~5 users), **add replicas**, use a smaller or quantized model, prefix caching if prompts share a start (Day 11), and a smaller `max_num_batched_tokens` if ITL matters more than TTFT (Day 11).
5. Because it's not only weights + KV. From the logs: **non-torch memory** (CUDA context, cuBLAS workspaces) 0.23 GiB, **CUDA graphs** 0.43 GiB, **activations** for the biggest step 0.42 GiB, plus allocator fragmentation, and on a desktop **other processes** (Windows held ~1 GiB here). If vLLM took 0.99, the first big step would OOM mid-serving instead of failing cleanly at startup. Common production practice: 0.9, and 0.95 on dedicated GPUs.

---

## Day 11: chunked prefill + prefix caching (`day11.py`)

Two features that both attack **prefill**, the compute-bound part. On Qwen a 2,048-token chunk takes ~0.33 s (Day 9's 334 ms ITL spikes), so prefill is what hurts everyone else.

**1. Chunked prefill: `--max-num-batched-tokens`** (default 2,048 on this GPU). This is your Day 6 prefill budget, with two differences: vLLM gives every running **decode its 1 token first**, then fills the rest of the budget with prompt tokens. It can also **cut a single long prompt into chunks** across several steps, which Day 6 couldn't do.
```
budget 512, 15 decoding, a 2,048-token prompt arrives:
step 1: [15 decode][497 prompt]   step 2: [15][497]   step 3: [15][497]   step 4: [15][497]   step 5: [15][60]
→ every step is short (decodes keep flowing), but the new prompt needs 5 steps before its first token
```
Small budget = smooth ITL for everyone running, slower TTFT for long prompts. Large budget = the reverse.

**2. Prefix caching** (on by default; we had it off on Days 8–10). The KV of a **full 64-token block** is kept after a request finishes, under a hash of (previous block's hash, this block's tokens). A new prompt that starts with the same tokens (a system prompt, a few-shot template, chat history) **skips prefill** for those blocks.

The load generator now sends prompts as **token ids**, not "hello hello …", so we control exactly what's shared:
- A: unique prompts.
- B: the same 1,536-token "system prompt" + 64 unique tokens.

### Tasks
- [ ] Reading (~15 min): vLLM docs, [Automatic Prefix Caching](https://docs.vllm.ai/en/latest/design/prefix_caching.html) (the hashing part), and the chunked prefill section of [Optimization and Tuning](https://docs.vllm.ai/en/latest/configuration/optimization.html)
- [ ] **YOUR CODE**, in `day11.py` (~15 lines; `python day11.py` checks it first):
  - `chunk_schedule()`: vLLM's chunked-prefill scheduling of one prompt (decodes first, the rest to prefill)
  - `block_hashes()`: the hash chain over full blocks
  - `cached_tokens()`: how many tokens of a new prompt hit the cache
- [ ] Predictions (below), **before** running
- [ ] `python day11.py` (~10 min, 5 vLLM restarts; plugged in)
- [ ] Questions, "What I learned"

### Predictions (before running)
Setup facts. Qwen step ≈ 16 ms floor, or ~0.16 ms per prompt token when compute-bound (a 2,048-token step ≈ 330 ms). A: 16 users, half send 64-token prompts, half 2,048; 128 output tokens.
1. **A, budget 512 vs 2,048:** ITL p99 ≈ _0.16__ ms vs _0.16__ ms. TTFT for long prompts: better / worse with 512? worse because need more cycles to complete a prefill
2. **A, budget 8,192:** ITL p99 ≈ 0.16___ ms. Which of the 3 budgets gives the most req/s? highest buget one 8192
3. **B, caching on, 1,536 shared + 64 unique:** hit rate ≈ _96__%, TTFT p50 ≈ _96__× faster than caching off.
4. **B, caching on, all-unique prompts:** faster / same / slower than caching off? Why? same because nothing can reuse cache

*Fixed (Claude):*
- **1.** 0.16 ms is the cost **per prompt token**, not the gap between tokens. ITL ≈ the longest step ≈ budget × 0.16 ms: **109 ms** at 512 (model: 83) vs **349 ms** at 2,048 (model: 332). Long-prompt TTFT worse with 512 ✅: p99 3.2 s vs 2.7 s, because the prompt needs 5 steps instead of 2.
- **2.** ITL p99 at 8,192 was **25 ms**, the lowest of the three. That's misleading: the **max was 1,429 ms**. With a big budget, several long prompts wait and then get prefilled **together** in one huge step (4 × 2,048 = 8,192 tokens ≈ 1.3 s). The stalls are rarer but much longer, so they fall in the top 1% and p99 doesn't see them. Most req/s: **2,048** (3.11), but all three are within 7% (2.90–3.11). Above ~100 tokens per step the GPU is compute-bound anyway, so the budget moves *latency* around, not throughput.
- **3.** Hit rate **94%** ✅, very close to your 96% (the maximum is 1,536 / 1,600 = 96%). TTFT **4.3×** faster (1,042 → 242 ms), not 96×. A hit rate isn't a speedup. The 64 uncached tokens, waiting for the next step, and the first requests (which miss) still cost time. The bigger effects: **req/s 3.3×** (2.80 → 9.31), **TPOT 71 → 22 ms**, and SLO **0 → 75%**. Skipping prefill frees the GPU for everyone, not only for the request that hit.
- **4.** ✅ **Same**: 1,033 vs 1,042 ms, 0% hits. Right reason. Hashing costs almost nothing.

### Predictions vs actual
| # | Predicted | Actual | Score |
|---|---|---|---|
| 1 | ITL 0.16 / 0.16 ms; long TTFT worse with 512 | ITL **109 / 349 ms**; long TTFT worse with 512 ✅ | ½ |
| 2 | 8,192: ITL 0.16 ms; most req/s | ITL p99 25 ms but **max 1.4 s**; most req/s at **2,048** (all within 7%) | 0 |
| 3 | hit 96%, TTFT 96× faster | hit **94%** ✅, TTFT **4.3×**, req/s 3.3× | ½ |
| 4 | same, nothing to reuse | **same** (1,033 vs 1,042 ms) ✅ | 1 |

**2 / 4**, your best so far in Week 2.

### Results
**A. Chunked prefill** (16 users, half 64-token prompts, half 2,048; 128 out)
| Budget | Chunks for 2,048 | Predicted worst step | ITL p99 | **ITL max** | TTFT p50 | TTFT p99 | TPOT p50 | req/s |
|---|---|---|---|---|---|---|---|---|
| 512 | 5 | 83 ms | **109 ms** | 249 ms | **678 ms** | 3.2 s | 35.7 | 2.94 |
| 2,048 | 2 | 332 ms | 349 ms | 355 ms | 1,045 ms | **2.7 s** | 32.5 | **3.11** |
| 8,192 | 1 | 334 ms | 25 ms | **1,429 ms** | 2,105 ms | 4.2 s | **28.0** | 2.90 |

**B. Prefix caching** (16 users, 1,536 shared + 64 unique tokens, 64 out)
| | Hit rate | TTFT p50 | TTFT p99 | TPOT p50 | ITL p99 | req/s | SLO met |
|---|---|---|---|---|---|---|---|
| off, shared prompts | 0% | 1,042 ms | 4.4 s | 71.2 | 355 ms | 2.80 | 0% |
| **on, shared prompts** | **94%** | **242 ms** | 752 ms | **21.6** | **37 ms** | **9.31** | **75%** |
| on, unique prompts | 0% | 1,033 ms | 4.2 s | 71.1 | 352 ms | 2.82 | 0% |

### Notes (Claude)
1. **The budget sets the worst step, and your model got it right** for 512 and 2,048 (83 vs 109 ms, 332 vs 349 ms). It broke at 8,192 because it assumed one long prompt per step. With room for four, vLLM packs four.
2. **Always look at the max (or p99.9), not just p99.** At 8,192, p99 said "25 ms, best of all" while users saw 1.4 s freezes. Rare-but-huge stalls are exactly what a percentile can hide.
3. **The small budget also gave the best TTFT p50** (678 vs 2,105 ms). Half the traffic is short prompts, and a short prompt arriving behind a 1.4 s step waits for it. The 512 budget hurt only the long prompts' TTFT. Best overall here: **512–2,048**, depending on whether you care more about ITL or long-prompt TTFT.
4. **Prefix caching is the biggest single win this week:** 3.3× req/s and SLO 0 → 75%, at zero cost when nothing is shared. It turned an overloaded GPU (Day 10: no setting met the SLO) into a mostly-working one, but only because the traffic shares a long prefix.
5. Days 8–10 ran with prefix caching **off** on purpose. With "hello hello …" prompts it would have hit ~100% and hidden everything else.

### Questions
1. Your predicted worst step vs the measured ITL p99 at each budget: where did the model break? (Hint: at 8,192, can two long prompts land in the same step?)
2. Day 6's prefill budget vs vLLM's `max_num_batched_tokens`: what's the same, and what are the two differences?
3. Why does prefix caching only reuse **full** blocks, and why a hash **chain**? What would go wrong if each block were hashed alone?
4. The hit rate wasn't 1,536 / 1,600 = 96%. Why lower?
5. Name two real traffic patterns where prefix caching pays off big, and one where it does nothing. Why can vLLM afford to turn it on by default?

*Added (Claude):*
1. 512: 83 predicted vs 109 measured; 2,048: 332 vs 349, close. The model ignores attention over the context and the decode rows' own cost, so it runs ~5–30% low. **8,192:** it predicted 334 ms (one long prompt), but the measured max was **1,429 ms**: about 4 long prompts in one step (model: 4 × 2,048 tokens ≈ 1.3 s). Those steps are rare (< 1% of token gaps), which is why p99 showed 25 ms.
2. **Same:** a per-step token cap on prefill work, so that one step can't take forever. **Differences:** (a) vLLM puts the **decodes in the same step**, first, inside the budget. Our Day 6 prefill was a separate step that froze every decode. (b) vLLM **splits one prompt** across steps. Day 6 always took a whole prompt, so a 2,048-token prompt was always one 2,048-token step, whatever the budget.
3. **Full blocks:** a partial block is still being filled by its owner, and the next tokens differ per request, so it isn't a finished, shareable unit. **Chain:** a token's K/V depends on **every token before it** (attention mixes them in at every layer). The same 64 tokens after a different prefix have different K/V. Hashing blocks alone would reuse the wrong KV and silently give wrong outputs. With the chain, a block's identity is its whole prefix.
4. The maximum is 1,536 / 1,600 = 96%. All 16 users started at once, and the first step prefilled request 1 and part of request 2 **together**, before any system-prompt block existed, so both missed. Everyone after hit blocks that were cached **as soon as they were computed** (vLLM doesn't wait for the request to finish). About 2 misses out of 64: (62 × 1,536) / (64 × 1,600) ≈ 93%; measured 94%.
5. **Pays off:** chatbots with a long system prompt; **multi-turn chat** (each turn resends the whole history); few-shot templates; agents re-sending the same tool specs every call; many questions over the same document (RAG). **Does nothing:** all-unique prompts (batch summarizing different documents), shared parts shorter than one 64-token block, or putting the shared part *after* unique content (only shared *starts* count). **Default-on** because it's nearly free: on/unique was 1,033 vs 1,042 ms. Hashing is cheap, and cached blocks only live in KV memory nobody is using; they're evicted (least recently used) when it's needed.

---

## Day 12: observability, Prometheus + Grafana + alerts (`day12.py`, `observability/`)

Days 8–11 measured vLLM **from the client** (the load generator). In production you don't control the clients; you only have what the server reports. vLLM exposes it at **`/metrics`**. **Prometheus** scrapes (fetches) that page every few seconds and stores every number as a time series. **Grafana** draws them. **Alert rules** watch them and page a human.

```
vLLM :8000/metrics  --scrape every 1 s-->  Prometheus :9090  --PromQL-->  Grafana :3000 (dashboards)
   (WSL)                                     (Docker)          \-->  alert rules: "expr > threshold for N s" -> page
```

Three kinds of metric, and each needs different math:
- **Gauge**: a value right now. `vllm:num_requests_waiting`, `vllm:kv_cache_usage_perc`. Plot it as it is.
- **Counter**: a running total that only goes up. `vllm:generation_tokens_total`. The raw value means nothing ("4 million tokens since start"); you want **`rate()`**, the growth per second.
- **Histogram**: vLLM doesn't send every TTFT. It counts them into **fixed buckets** (≤ 0.1 s, ≤ 0.25 s, ≤ 0.5 s …), each one a counter. Prometheus estimates p99 from the bucket counts with **`histogram_quantile()`**, so it's an *estimate* and can be wrong.

The experiment is one 4-minute **incident** on Qwen, with Grafana live: normal traffic, an overload spike, recovery, then vLLM is killed. Afterwards, your functions run on the same raw data as Prometheus', and both are compared with the TTFTs the load generator actually measured.

Setup: `observability/docker-compose.yml` (Prometheus + Grafana, dashboard provisioned). `day12.py` starts it if it isn't running. Prometheus reaches vLLM in WSL at `host.docker.internal:8000`. GPU metrics (NVIDIA's DCGM exporter) are skipped: DCGM doesn't support WSL2, and Days 8–11 already showed the GPU is busy.

### Tasks
- [ ] Reading (~25 min):
  - Prometheus: [Metric types](https://prometheus.io/docs/concepts/metric_types/), and [Histograms and summaries](https://prometheus.io/docs/practices/histograms/), up to and including "Errors of quantile estimation"
  - Prometheus: [Alerting rules](https://prometheus.io/docs/prometheus/latest/configuration/alerting_rules/) (what `for:` does)
  - Google SRE book, [Monitoring Distributed Systems](https://sre.google/sre-book/monitoring-distributed-systems/): the four golden signals, and "symptoms vs causes"
- [ ] **YOUR CODE**, in `day12.py` (~30 lines; `python day12.py` checks it first):
  - `counter_rate()`: Prometheus' `rate()`, including counter resets
  - `bucket_quantile()`: Prometheus' `histogram_quantile()`, interpolating inside a bucket
  - `alert_fires()`: the pending → firing logic of `for:`
  - **`ALERTS`**: pick `threshold`, `for_s` and `why` for 4 of the 5 alerts (VLLMDown is the worked example)
- [ ] Predictions (below), **before** running
- [ ] `python day12.py` (~8 min; plugged in, Docker Desktop running). Open **http://localhost:3000** while it runs and watch the incident happen
- [ ] Questions, "What I learned"

### Predictions (before running)
Setup facts:
- **Requests:** a 512-token prompt and 128 output tokens each.
- **KV cache:** squeezed to 16,384 tokens, enough for about **25** requests (640 tokens each).
- **At full batch,** the engine finishes about **5 req/s**.
- **Step model** (Days 10–11): ~16 ms floor, plus ~0.16 ms per prompt token. Prefilling one 512-token prompt makes that step about 80–100 ms long, for every request in it.
- **Phases:**

| Phase | Time | Load |
|---|---|---|
| normal | 0–60 s | 1.5 req/s | 1.5*60 = 90
| spike | 60–105 s | 8 req/s | 8 * 45 = 360
| recovery | 105–195 s | 1.5 req/s | 1.5 * 90 = 135
| outage | 195–225 s | vLLM killed |

- **TTFT buckets** (seconds): … 0.25, 0.5, 0.75, 1, 2.5, 5, 7.5, 10, 20, 40, 80.
- **ITL buckets** (seconds): … 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4 …

1. **Normal phase:** ITL p99 ≈ _100__ ms. Would an ITL alert at the SLO (50 ms) fire during *healthy* traffic? yes / no. Why?yes because above the SLO
2. **Spike** (use the arrival rate and the 5 req/s capacity, not a gut guess):
   - Queue length (`waiting`) when the spike ends at 105 s ≈ 0___
   - Time when the queue is empty again ≈ _225__ s
   - TTFT of a request that arrives at 104 s ≈ _8__ s
3. **With your thresholds:** which alert fires first after the spike starts, and about how many seconds after 60 s? Which one clears last?
   *(Claude, at your request, thresholds: waiting > 5, KV > 0.9, TTFT p99 > 0.5 s, ITL p99 > 0.2 s, all for 10 s.)* First: **QueueBacklog**, at about **+12 s** (the queue passes 5 within ~2 s, then the 10 s hold). Clears last: **TTFTSLOBreach**, at about **160 s**. The queue drains around 145 s, but the 15 s window still holds the slow TTFTs.
4. **Histogram vs truth:** while the true TTFT p99 is around 12 s, Prometheus' estimate is higher / lower / about the same? By how much could it be off, at most? (Look at the bucket bounds around 12 s.)
   *(Claude)* 12 s falls in the **10–20 s** bucket. Prometheus only knows "somewhere between 10 and 20" and interpolates, so the estimate can be anywhere from 10 to 20 s: off by up to **~8 s (~65%)**. My guess is **higher**, because the 99th rank sits near the top of the bucket, and the interpolation pushes it toward 20.


*Code (Claude):* `counter_rate`: your reset handling was right. Fixed: divided by `end` instead of `end - start` (only works when the first sample is at t=0), and returned -0.0 with < 2 samples. `bucket_quantile`: your search was right. Fixed: interpolated with `upper` instead of the bucket width `(upper - lower)`, so every p99 was wrong; no +inf case (p99 = inf); 0/0 on an empty window; two names for one variable. `alert_fires` and the 4 `ALERTS` thresholds were written by Claude at your request. Also, `loadgen.py` crashed when vLLM died mid-stream (it sends an `{"error": ...}` chunk with no `choices`): it's now a failed request.

*Fixed (Claude):*
- **1.** ✅ ITL p99 **~92 ms** by Prometheus (the clients measured 117 ms) vs your 100: spot on. ✅ **Yes**, an ITL alert at 50 ms would fire in healthy traffic. The reason is more specific than "above the SLO": **every new prompt's prefill makes one ~90 ms step for everyone running**. At 1.5 req/s that happens every ~0.7 s, so more than 1% of token gaps are ~90 ms. The SLO is about TPOT (the *average* gap, ~20 ms here), not the worst gap. That's why the ITL alert was set at 0.2 s.
- **2.** ❌ This is the queueing gap again. Arrivals are 8 req/s and the server finishes 5, so the queue **grows by 3 per second**:
  ```
  queue at 105 s   = (8 - 5) x 45 s                 = 135        measured 140
  queue empty      = 105 + 135 / (5 - 1.5)          = 144 s      measured 142 s   (drains at capacity minus the new arrivals)
  TTFT at 104 s    = 135 ahead of you / 5 per second = ~27 s      measured: spike TTFT p99 27.7 s (the last arrivals ARE the p99)
  ```
  You put 0 waiting, empty at 225 s and 8 s. Three lines of arithmetic got all three within 5%. Whenever arrivals > capacity, the queue grows by **(arrival − capacity) per second**. It never stays at 0.
- **3.** *(Claude's thresholds and prediction.)* First: QueueBacklog **and** KVCacheNearlyFull together, at **+16 s** (predicted +12; the queue took ~6 s to pass 5, not 2). Last to clear: TTFTSLOBreach at **156 s** (predicted ~160) ✅. The ITL alert cleared 1 s before it.
- **4.** *(Claude's.)* Both directions, not just higher. At 88 s: histogram 9.9 s, true 12.4 s (**lower**: the 99th rank fell just inside the 5–10 s bucket). At 91 s: histogram **19.7 s**, true 13.2 s (**+49%**: once the rank entered the 10–20 s bucket, interpolation pushed it near the top). Then, from 105 to 150 s, the true p99 was 20–27 s, but those values sit in the **20–40 s** bucket, so Prometheus said **~38 s**. Wide buckets = big errors.

### Predictions vs actual
| # | Predicted | Actual | Score |
|---|---|---|---|
| 1 | ITL p99 100 ms; yes, fires in healthy traffic | **~92 ms** (clients: 117); yes ✅ | 1 |
| 2 | queue 0 at 105 s; empty at 225 s; TTFT at 104 s = 8 s | **140**; empty at **142 s**; **~27 s**. Little's law: 135 / 144 s / 27 s | 0 |
| 3 | *(Claude)* QueueBacklog first at +12 s; TTFT clears last at ~160 s | Queue + KV at **+16 s**; TTFT cleared last at **156 s** | – |
| 4 | *(Claude)* higher, up to ~8 s off | **both directions**: −2.5 s, +6.5 s; ~38 vs 20–27 s in the 20–40 s bucket | – |

**1 / 2** of yours. Prediction 1 was a real read of the Day 11 step model. Prediction 2 is the same miss as Day 10 (gut guess, when the formula was right there).

### Results
**What the clients saw**
| Phase | Sent | Failed | TTFT p50 | TTFT p99 | ITL p99 |
|---|---|---|---|---|---|
| normal (1.5 req/s) | 90 | 0 | 140 ms | 8.1 s* | 117 ms |
| spike (8 req/s) | 360 | 0 | **17.0 s** | **27.7 s** | 338 ms |
| recovery (1.5 req/s) | 135 | **19**† | 142 ms | 25.3 s* | 238 ms |

\* the last normal requests queued behind the spike; the first recovery requests arrived into a 140-deep queue. † Poisson arrivals ran a few seconds into the outage, plus requests in flight when vLLM was killed.

**Alerts** (seconds since the start; spike 60–105 s, outage 195–225 s)
| Alert | Rule | Fired → cleared (Prometheus) | Your `alert_fires` |
|---|---|---|---|
| VLLMDown | down for 5 s | 203 → 231 | same |
| QueueBacklog | waiting > 5 for 10 s | 76 → 141 | same |
| KVCacheNearlyFull | KV > 0.9 for 10 s | 76 → **96** | 76 → **89** |
| TTFTSLOBreach | p99 > 0.5 s for 10 s | 78 → 156 | same |
| ITLSLOBreach | p99 > 0.2 s for 10 s | 79 → 156 | 79 → 155 |

**Your math vs Prometheus':** `counter_rate` vs `rate()` median error 4.1% (Prometheus extrapolates to the window's edges). `bucket_quantile` vs `histogram_quantile()` **0.0%**: same algorithm. Histogram p99 vs the true p99: median error **29%**, worst **96%**.

### Notes (Claude)
1. **Little's law ran the whole incident.** Queue growth = (arrival − capacity) × time, and drain = queue ÷ (capacity − arrival). Both landed within 5%. You can predict an incident's size from two numbers before it happens.
2. **The KV alert cleared at 89–96 s while the cache stayed 85–100% full until 140 s.** The usage *saw-tooths*: whenever a few requests finish, it dips to ~0.86 for one second. Each dip resets `for:`, and it never stayed above 0.9 for 10 s in a row again. The alert said "fixed" during the worst of the incident. Fix: alert on `avg_over_time(...[30s]) > 0.9`, or `min_over_time`. Your function and Prometheus disagreed (89 vs 96) because they sampled the dips at slightly different instants.
3. **A histogram p99 is only as good as its buckets.** vLLM's TTFT buckets jump 10 → 20 → 40 s. A true p99 of 25 s showed as 38 s. For an *alert* that's fine (both are way above 0.5 s). For a *dashboard* number you quote to someone, it's misleading. The resolution is good where the buckets are dense (0.1–1 s), which is where the SLO lives.
4. **Every alert fired 16–19 s after the spike began**, though the queue was growing from the first second: about 6 s to cross the threshold, the 10 s `for:`, then the 15 s `rate()` window for the latency ones. Detection always lags. In production, with 5 min windows and `for: 5m`, that's ~10 minutes of users suffering before anyone is paged.
5. **Order of signals:** queue and KV (causes) moved first, then the latency (symptoms). The queue is the earliest honest signal of overload, and also the clearest: it's 0 when healthy, and anything above 0 sustained means demand > capacity.

### Questions
1. Name one **gauge**, one **counter** and one **histogram** from vLLM's `/metrics`. Why can't you alert on a counter's raw value? What did your `counter_rate()` do about restarts, and why does that matter for a server that gets redeployed?
2. Prometheus' p99 vs the true p99: give **two** reasons they differ. When would you choose different bucket bounds, and what does each extra bucket cost?
3. What does `for:` buy you, and what does it cost? Did any of your alerts **flap** (fire, clear, fire again) or clear while the problem was still going on? What would fix that?
4. The SRE book says: page on **symptoms**, not causes. Sort your 5 alerts into symptoms (users feel it) and causes (why it's happening). Which would you page someone at 3 a.m. for, and which would you only put on the dashboard?
5. The queue is the earliest warning sign. With Little's law, write a PromQL expression for "a request arriving now will wait about this many seconds", using `vllm:num_requests_waiting` and the finish rate. Would that make a better alert than "waiting > N"? Why?

*Added (Claude, at your request):*
1. **Gauge:** `vllm:num_requests_waiting`, `vllm:kv_cache_usage_perc` (a value right now, can go up or down). **Counter:** `vllm:generation_tokens_total`, `vllm:num_preemptions_total` (only goes up). **Histogram:** `vllm:time_to_first_token_seconds` (`_bucket`, `_sum`, `_count`). A counter's raw value is "everything since the process started". 4 million tokens could mean a busy hour or a quiet month, and it only grows, so any threshold is eventually crossed. You alert on its **rate**. **Restarts:** after a redeploy the counter goes back to 0. Without reset handling, rate() would see a huge negative jump (−4 million tokens). `counter_rate()` treats a drop as "restarted from 0 and counted up to the new value". This matters because servers get redeployed all the time. Every deploy would otherwise produce a fake crash on every graph.
2. (a) **Buckets:** Prometheus only knows how many observations fell between two bounds, and assumes they're spread evenly. A real p99 of 25 s in the 20–40 s bucket reads as ~38 s. (b) **Different windows and clocks:** the histogram counts by when vLLM *recorded* the first token, and averages over a 15 s `rate()` window that Prometheus extrapolates. The truth line uses when the *client* got it, including HTTP time. Also, the p99 of ~20 requests in a window is basically "the slowest one". **Choose different bounds** when your SLO isn't where the buckets are dense. For example, with a 2 s TTFT SLO, add 1.5 and 3. The 10/20/40 jumps matter only if you need exact numbers there. **Cost:** each bucket is one more time series, per label combination (model, engine, instance…). 20 buckets × 50 pods × 5 models = 5,000 series for one metric. Storage and query cost grow with series count, so add buckets where decisions are made.
3. `for:` **buys** fewer false pages: a single slow scrape or one 90 ms step doesn't wake anyone. It **costs** detection delay: here, 10 s on top of crossing the threshold, and in production `for: 5m` = 5 more minutes of users suffering. **Yes:** KVCacheNearlyFull cleared at 89–96 s while the cache was still ~97% full until 140 s. Its saw-tooth dips each reset the timer, so it never re-fired. **Fix:** smooth before comparing (`avg_over_time(vllm:kv_cache_usage_perc[30s]) > 0.9`), or `keep_firing_for: 1m` (Prometheus 2.42+), which keeps it firing through short dips.
4. **Symptoms** (users feel them): **TTFTSLOBreach**, **ITLSLOBreach**, **VLLMDown** (every request fails). **Causes** (why): **QueueBacklog**, **KVCacheNearlyFull**. **Page at 3 a.m.:** the symptoms, VLLMDown and TTFT/ITL SLO breaches. Those mean users are hurting right now, whatever the reason. **Dashboard** (or a low-urgency ticket): queue and KV. They explain *why*, and they can be high without users hurting (a short burst the server absorbs). One exception: a **sustained** queue is the earliest warning, so a slow-burn ticket on "queue > 0 for 10 min" is reasonable. You debug a page by looking at the cause panels.
5. Little's law: wait ≈ queue length ÷ how fast requests leave the queue:
   ```
   sum(vllm:num_requests_waiting) / clamp_min(sum(rate(vllm:request_success_total[1m])), 0.1)
   ```
   (`clamp_min` stops a division by zero when nothing is finishing, for example when the server is stuck.) At the peak here: 140 ÷ ~4.8 req/s ≈ **29 s**, and the clients measured 27.7 s. **A better alert than "waiting > N":** it's in **seconds**, the unit of the SLO, so "predicted wait > 0.5 s" means one thing on every server. "Waiting > 20" is a disaster on a slow server and nothing on one that finishes 50 req/s. It also fires *before* the TTFT histogram does, because the histogram only records a TTFT once the request finally gets its first token, which is ~28 s too late here.


---

## Day 13: Write-up + Week 2 quiz

- [x] [`README.md`](README.md): vLLM vs our engine, what each lever was worth, the sizing formulas, the knobs table, alerts. Root README updated
- [x] Week 2 quiz (Dec 5, answered by voice, no notes): **4.5 / 10** (Week 1: 6.75)
- [ ] "What I learned" for Days 8–12

### Quiz
1. **KV math.** Llama-3-8B: 32 layers, 8 KV heads, head_dim 128, bf16. KV bytes per token? On a 24 GB GPU at `gpu_memory_utilization` 0.9, with 16 GB of weights and ~2 GB of other overhead: how many KV tokens, and how many 2,000-token requests can run at once?
2. **Closed loop, slots.** 100 users, `max_num_seqs` 20, each request takes 4 s once it's running. TTFT p50 ≈ ? (formula, then the number)
3. **Overload.** The server finishes 10 req/s. Traffic is 14 req/s for 2 minutes, then drops to 6 req/s. Queue length at the end of the 2 minutes? How long until the queue is empty? Roughly how long does the last request of the spike wait?
4. **Bursts.** Open loop at 60% of capacity: nothing is overloaded, yet TTFT p99 is ~10× the p50. Why? Describe what the p99 request experienced.
5. **CUDA graphs.** Why 3.5× faster decode on GPT-2 but only 1.03× on Qwen-1.5B? When would you run with `--enforce-eager` on purpose?
6. **KV pressure.** What is a preemption? When we capped the KV cache at 8,192 tokens, TPOT got *better* (43 → 22 ms) while TTFT got 18× worse. Explain both.
7. **On-call.** Users say streaming "freezes for about a second now and then". The dashboard's ITL p99 is 30 ms, looks fine. What's probably happening, what do you check, which knob do you turn, and what does it cost?
8. **Prefix caching.** Your product sends a 3,000-token system prompt + the chat history. A teammate adds "User: {name}, date: {today}" at the **very top** of the system prompt. What happens to the hit rate and TTFT, and why? What's the fix?
9. **Alerting.** You get 4 alerts to design for vLLM in production. Which two page a human at 3 a.m., which two are dashboard-only, and why? Why did our KV alert clear while the cache was still 97% full?
10. **Histogram.** TTFT buckets ≤ 0.5, ≤ 1, ≤ 2.5, ≤ 5 s. In one window: 90 requests ≤ 0.5, 96 ≤ 1, 99 ≤ 2.5, 100 ≤ 5. What does Prometheus report as p95 and p99? Could the true p99 be 1.1 s?

### Quiz results
| # | Topic | Score | What was missing |
|---|---|---|---|
| 1 | KV math, Llama-3-8B on 24 GB | 1 | ✅ 128 KiB/token, 3.6 GB → 29,491 tokens. Round **down**: 14 requests, not 15 (a request can't run with 70% of its KV) |
| 2 | 100 users, 20 slots, 4 s each | ¼ | Multiplied by 20 as if a batch ran one request at a time (240 s). The 20 run **together**: a batch takes 4 s. Throughput 20/4 = 5 req/s, cycle 100/5 = 20 s, wait = 20 − 4 = **16 s** = 4 × (100/20 − 1) |
| 3 | Overload 14 vs 10 req/s for 2 min, then 6 | ½ | Queue 480 ✅. Drain at **10 − 6 = 4/s** → 120 s (empty at 4 min). Last spike request: 480 ahead ÷ **10/s** = **48 s** (newcomers queue behind it, so the full rate counts) |
| 4 | Bursts: p99 ≫ p50 at 60% load | 0 | **Third miss.** Said "a long prompt". Random arrivals **clump**: most find the server idle (p50), the one landing right behind 4 others waits for all of them (p99). 60% busy on average, 300% busy for a second |
| 5 | CUDA graphs 3.5× vs 1.03× | ¾ | Mechanism ✅. Missing when to pick eager: more KV on a tight GPU with a big model (graphs ~0.4 GiB, ~3% gain), faster startup, debugging |
| 6 | Preemption; capped KV: TPOT better, TTFT worse | ¾ | Both effects ✅ (fewer rows per step; the rest queue). Preemption: when KV runs out **mid-generation**, vLLM frees a **running** request's blocks (the newest) and sends it back to the queue. It's **recomputed** later: wasted prefill work |
| 7 | "Freezes ~1 s", ITL p99 30 ms looks fine | ½ | Prefill direction ✅. Missing: **p99 hides rare huge stalls** (Day 11: p99 25 ms, max 1.4 s). Check **ITL max / p99.9** and `max_num_batched_tokens` (someone raised it, so several long prompts land in one step). Knob: **lower** it. Cost: long prompts' TTFT goes up |
| 8 | Name/date at the top of the system prompt | ½ | ✅ Date breaks reuse across days, name breaks reuse across users. Missing: the hash **chain**. Because it's the **first** block, *every* block after it misses too: all 3,000 tokens get prefilled (~0.5 s TTFT) for every new user. Fix: **move** name/date to the **end** of the system prompt; no need to remove them |
| 9 | Which 2 page, which 2 dashboard; KV alert clearing | ¼ | Vague, no sorting. **Page on symptoms:** server down, TTFT/ITL SLO breach. **Dashboard (causes):** queue, KV usage. KV cleared because its saw-tooth dips below 0.9 **reset `for:`** → use `avg_over_time` |
| 10 | Histogram p95 / p99 | 0 | Skipped. p95: rank 95, bucket 0.5–1 (90 below, 6 inside) → 0.5 + 0.5 × 5/6 = **0.92 s**. p99: rank 99, bucket 1–2.5 (96 below, 3 inside) → 1 + 1.5 × 3/3 = **2.5 s**. True p99 **could be 1.1 s**: the 3 in that bucket might all be 1.1 s, and Prometheus assumes they're spread evenly |

**Pattern:** KV math and GPU mechanics are now solid (Q1, Q5, Q6). **Queueing is still the gap** (Q2–Q4 = ¾ of 3): multiplying instead of asking "how many are ahead of me, how fast does the line move", and bursts missed for the third time. Alerting/histograms were new on Day 12 → crash course given.
