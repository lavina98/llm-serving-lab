# Week 2: vLLM, what it adds over our engine and how to size and tune it

Week 1 built a serving engine from scratch (naive → static → continuous batching). Week 2 runs **vLLM 0.34** on the same laptop (RTX 3050 8 GB, WSL2), with the same load generator ([`../loadgen`](../loadgen/)) and the same SLO (TTFT ≤ 500 ms, TPOT ≤ 50 ms). Models: GPT-2 to compare with Week 1, then **Qwen2.5-1.5B-Instruct** (bf16, 2.98 GiB of weights).

| Day | What | File |
|---|---|---|
| 8 | vLLM vs our Week 1 engine, same GPT-2, same benchmark | `day8.py` |
| 9 | PagedAttention + KV cache math: how many tokens fit, and what happens when they don't | `day9.py` |
| 10 | Knobs: CUDA graphs vs eager, `max_num_seqs`, `gpu_memory_utilization` | `day10.py` |
| 11 | Chunked prefill (`max_num_batched_tokens`) and prefix caching | `day11.py` |
| 12 | Observability: `/metrics` → Prometheus + Grafana, 5 alerts, one live incident | `day12.py`, `observability/` |

Predictions vs actual and Q&A for every day: [`NOTES.md`](NOTES.md).

## Headline results

**vLLM vs our engine** (GPT-2, Day 8)
| Workload | Ours (Week 1 best) | vLLM | |
|---|---|---|---|
| 16 users, fixed 256 → 64 | 21 req/s, TPOT 10.4 ms | **56 req/s, TPOT 3.6 ms** | 2.7× |
| 16 users, mixed sizes | ITL p99 55 ms | **10 ms** | 4.4× req/s |
| Open loop, 32 req/s | 0% within SLO | **100%** | 11× goodput |
| 128 users | 553 tok/s | **5,698 tok/s** | 10× |

Where it comes from: **CUDA graphs** (one launch per step instead of ~200: 3.5× on GPT-2 decode), **PagedAttention** (no padding, so 93 requests of 1,024 tokens fit where ours padded every row), and **chunked prefill** (prompts never freeze decodes for long).

**Qwen2.5-1.5B: what each lever was worth**
| Lever (Day) | Change | Effect |
|---|---|---|
| KV cache size (9) | 8,192 → 71,680 tokens, 64 users | running 10.9 → 55; req/s 1.79 → **5.23 (2.9×)**; TTFT p50 26 s → 1.4 s; 68 → 0 preemptions |
| `max_num_seqs` (10) | 8 → 256, 64 users | TTFT p50 38.2 s → 1.4 s; req/s 1.47 → **5.29 (3.6×)**; TPOT 20 → 42 ms |
| CUDA graphs (10) | eager → graphs | GPT-2 **3.5×** faster decode; Qwen **1.03×** (16 ms of GPU work hides the launches) |
| `max_num_batched_tokens` (11) | 2,048 → 512 | ITL p99 349 → **109 ms**; long prompts' TTFT p99 2.7 → 3.2 s; req/s flat (±7%) |
| Prefix caching (11) | off → on, 1,536 of 1,600 tokens shared | hit rate 94%; TTFT 1,042 → 242 ms; req/s 2.80 → **9.31 (3.3×)**; SLO 0 → 75% |

## Sizing a deployment: the formulas that held

Each of these was predicted first, then checked against a measurement:

```
KV bytes per token  = 2 (K and V) × layers × kv_heads × head_dim × bytes
                    = 2 × 28 × 2 × 128 × 2 = 28,672 B (Qwen2.5-1.5B; GQA: 2 KV heads, not 12)
KV tokens           = (util × GPU memory − weights − CUDA graphs − activations − other) / bytes per token
                      formula 112K; vLLM's first plan 112.5K; after warm-up on Windows: 71,680
max running         = KV tokens / (prompt + output)            8,192 / 768 = 10.7    measured 10.9
decode step floor   = (weights + batch × context × KV bytes) / bandwidth            16 ms   measured 16.0
prefill step        ≈ prompt tokens × 2 × params / ~19 TFLOPS   2,048 tokens ≈ 330 ms   measured 349
wait for a slot     = service time × (users / slots − 1)         35.6 s                  measured 38.2
overload queue      = (arrival − capacity) × seconds             (8 − 5) × 45 = 135      measured 140
time to drain       = queue / (capacity − arrival)               135 / 3.5 = 39 s        measured 37 s
```

## The knobs: what each buys and what it costs

| Knob | Default here | Raise it | Cost |
|---|---|---|---|
| `gpu_memory_utilization` | 0.9 (we used 0.85) | more KV → bigger batches, fewer preemptions | OOM risk if anything else uses the GPU (on this laptop: Windows holds ~1 GiB) |
| `max_num_seqs` | 256 | more requests decode at once → more req/s, far less queueing | slower steps (TPOT 20 → 42 ms at 8 → 55 running) |
| `max_num_batched_tokens` | 2,048 | long prompts finish prefill in fewer steps (lower TTFT for them) | longer worst step → ITL spikes for everyone running; at 8,192 a 1.4 s freeze hid behind a 25 ms p99 |
| `enforce_eager` | off (graphs on) | ~0.4 GiB more KV on Qwen | decode 3.5× slower on small models; ~3% on 1.5B |
| prefix caching | on | skip prefill for shared prompt starts | ~nothing (identical speed when nothing is shared) |

## Watching it in production (Day 12)

`observability/`: Prometheus scrapes vLLM's `/metrics` every second and Grafana shows the dashboard (`docker compose up -d`, then http://localhost:3000). Alerts, tested on one live incident (overload spike, then the server killed):

| Alert | Rule | Kind | Fired after the problem started |
|---|---|---|---|
| VLLMDown | scrape fails for 5 s | symptom: **page** | +8 s |
| TTFTSLOBreach | TTFT p99 > 0.5 s for 10 s | symptom: **page** | +18 s |
| ITLSLOBreach | ITL p99 > 0.2 s for 10 s (not 50 ms: each prefill makes a ~90 ms step even when healthy) | symptom: **page** | +19 s |
| QueueBacklog | waiting > 5 for 10 s | cause: dashboard/ticket | +16 s |
| KVCacheNearlyFull | KV > 90% for 10 s | cause: dashboard | +16 s, then **cleared while still ~97% full**: its saw-tooth dips reset `for:`. Use `avg_over_time` |

Lessons: a histogram p99 is only as precise as its buckets (true 25 s read as 38 s in the 20–40 s bucket). Every alert lags the problem by threshold time + `for:` + the `rate()` window. And `waiting / finish rate` (Little's law) estimates the wait in seconds, before any TTFT has been recorded.

## Run

vLLM runs in WSL2 (`~/vllm-env`, models in `~/models`); the scripts run from Windows Python and start and stop it themselves.
```bash
cd vllm
python day9.py    # ... each day ~5-10 min, plugged in
python day12.py   # also needs Docker Desktop: starts Prometheus + Grafana from observability/
```
