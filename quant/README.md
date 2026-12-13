# Week 3: int4 quantization, a 7B on 8 GB, and SGLang vs vLLM

Same laptop (RTX 3050 8 GB, WSL2), same load generator ([`../loadgen`](../loadgen/)), vLLM 0.34 and SGLang 1.0. Model: **Qwen2.5-1.5B-Instruct** (bf16 vs int4), then **Qwen2.5-7B-Instruct-AWQ**. Triton (Days 17–18) is in [`../triton`](../triton/).

| Day | What | File |
|---|---|---|
| 14 | int4 (AWQ, GPTQ) vs bf16: memory, KV freed, speed at 1/16/64 users, quality, overload | `day14.py` |
| 15 | A 7B on an 8 GB GPU: does it fit, how much KV is left, 7B-int4 vs 1.5B on GSM8K + ARC | `day15.py` |
| 16 | SGLang vs vLLM: plain traffic, a shared system prompt, multi-turn chat; RadixAttention vs block hashing | `day16.py` |

Predictions vs actual and Q&A for every day: [`NOTES.md`](NOTES.md).

## Headline results

**int4 on Qwen2.5-1.5B (Day 14)**
| | bf16 | AWQ int4 | |
|---|---|---|---|
| Weights | 2.98 GiB | **1.10 GiB** | 2.7× smaller |
| KV cache | 83,968 tokens | **157,696** | 1.88× more requests fit |
| TPOT, 1 user | 16.0 ms | **6.8 ms** | 2.35× (memory-bound: fewer bytes per step) |
| TPOT, 64 users | 22.1 ms | 18.1 ms | only 1.22× (compute + dequantizing every step) |
| Capacity, 64 users | 10.3 req/s | 12.3 req/s | +19% |
| Perplexity (prose) | 13.00 | 14.01 | +7.8% |
| Greedy answers identical to bf16 | – | **0 / 16** | an fp16 control kept 11/16: the divergence is int4 |

**A 7B on 8 GB (Day 15)**
| | 1.5B-bf16 | 1.5B-AWQ | **7B-AWQ** |
|---|---|---|---|
| Weights | 2.98 GiB | 1.10 GiB | **5.29 GiB** |
| KV cache | 86,016 tokens | 155,648 | **14,976** (0.8 GiB, set by hand) |
| TPOT 1 / 64 users | 16.0 / 22.1 ms | 6.8 / 18.2 | **23.1 / 61.7** |
| Capacity, 64 users | 10.2 req/s | 10.4 | **2.8** |
| GSM8K / ARC (100 questions each) | 71% / 74% | 65% / 71% | **89% / 89%** |

**SGLang vs vLLM (Day 16)**, equal KV (86,016 tokens), 64 slots, 2,048-token chunks
| Workload | vLLM | SGLang | |
|---|---|---|---|
| Plain traffic, 64 users | 10.27 req/s | 10.46 | +1.9%: the same machine when nothing is reused |
| 1,500-token shared prompt, 16 users | hit 92.6%, TTFT p50 320 / p99 568 ms | hit 91.4%, **232** / 1,041 | SGLang faster once warm, worse cold start (queued 13) |
| Multi-turn chat, 32 users × 8 turns | hit 84.8%, 8.27 turns/s | hit 86.5%, 8.54 | both match the expected hit rate to 0.3 points |
| Same chat, SGLang cache **off** | | 3.47 turns/s, TTFT p50 2,951 ms | **2.5× fewer turns/s, 4.3× TTFT, 2× TPOT** |

## What the week showed

- **int4 is a latency and memory win, not a throughput win.** Decode at low batch reads every weight per step, so 2.7× fewer bytes ≈ 2.35× faster tokens. At batch 64 the step is compute-bound, and int4 adds dequantization work, so the gain shrinks to 1.22×. For throughput on big GPUs, FP8 (native tensor-core math) is usually the better trade.
- **You can't validate int4 by diffing outputs.** Perplexity rose only 7.8%, but 0 of 16 greedy answers matched bf16 (half split by token 6). Use task-level evals with error bars: at ~70% accuracy and 100 questions, each score is ±9 points, so 71% vs 65% is **not** a proven difference. 89% vs 71% is.
- **The main reason to quantize is to fit a bigger model.** The 7B-int4 beats the 1.5B-bf16 by 15–18 points on both evals, with non-overlapping intervals. The price on this GPU is 3.7× less capacity and only 46 requests fitting, so it's a few-users, quality-first model.
- **Read below the decode floor? Check what's actually read.** The 7B's TPOT (23.1 ms) beat the naive floor (30 ms) because the embedding table is a lookup (one row per token), not a full read. Bytes actually read: 4.59 GB → floor ≈ 24 ms.
- **Default settings can fail for reasons the box math doesn't show.** vLLM keeps a fixed 1 GiB free after warm-up (designed for 80 GB GPUs), which left 0 KV blocks on this laptop. Setting `--kv-cache-memory-bytes` by hand fixed it, after a load test.
- **The prefix cache matters far more than the engine.** On plain traffic vLLM and SGLang are within 2%. On chat, turning the cache off cost 2.5× throughput. Token-level vs 64-token-block caching differed by only ~2 points on chat (one long growing prefix); token-level matters for many short or branching shared prefixes.
- **Little's law kept working.** Day 14's overload queue matched once capacity was measured under the real traffic mix (closed-loop capacity was 7–19% optimistic). Day 16's chat throughput, X = users / (turn time + think time), matched within 2.5%.

## Sizing formulas added this week

```
weights (int4)      = params × 0.5 B + scales/zeros (~1 per 128 weights × 2 B)      1.07 GiB    measured 1.10
decode floor        = bytes actually READ per step / bandwidth                         7B: 4.59 GB / ~200 GB/s ≈ 23 ms  (23.1)
eval interval       = p ± 1.96 × sqrt(p (1 − p) / n)                                   0.7, n = 100 → ±9 points
expected hit rate   = Σ cached prefix (rounded down to the page size) / Σ prompt      84.9% expected, 84.8% measured
chat throughput     = users / (response time + think time)                             8.46 predicted, 8.27 measured
open-loop queue     = (arrival − capacity measured under the real mix) × seconds       194 predicted, 187 measured
```

## Run

vLLM and SGLang run in WSL2 (`~/vllm-env`, `~/sglang-env`, models in `~/models`); the scripts start and stop them from Windows Python.
```bash
cd quant
python day14.py   # each day ~10-15 min, plugged in
python day15.py
python day16.py
```
