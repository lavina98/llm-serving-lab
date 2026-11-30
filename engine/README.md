# Week 1: a tiny LLM serving engine, three ways

GPT-2 (124M, bf16) on an RTX 3050 laptop GPU. The same OpenAI-style streaming API (`POST /v1/completions`, SSE) and the same load generator ([`../loadgen`](../loadgen/)) for every server. Only the **scheduling** changes. SLO: TTFT ≤ 500 ms, TPOT ≤ 50 ms.

| Day | What | File |
|---|---|---|
| 1 | Anatomy of one request: prefill vs decode, TTFT / TPOT / ITL / E2E | `anatomy.py` |
| 2 | Load generator: closed / open loop, percentiles, goodput | `../loadgen/` |
| 3 | **Naive**: one request at a time, behind a lock | `naive_server.py`, `day3.py` |
| 4 | **Static batching**: collect a batch (20 ms window), run it to the end | `static_server.py`, `day4.py` |
| 5 | **Continuous batching**: join and leave at every decode step | `continuous_server.py`, `day5.py` |
| 6 | Batched prefill + prefill token budget; full benchmark | `continuous_server.py`, `day6.py` |

Notes, predictions vs actual, and Q&A for every day: [`NOTES.md`](NOTES.md).

## Results: 16 users, closed loop

| Server | Workload | req/s | TTFT p50 | TPOT p50 | ITL p99 | SLO met |
|---|---|---|---|---|---|---|
| naive | fixed 256 → 64 | 2.0 | 7,095 ms | 8.0 ms | 10 ms | 6% |
| static | fixed 256 → 64 | **23.2** | 119 ms | 8.9 ms | 14 ms | 100% |
| continuous, one-at-a-time prefill | fixed 256 → 64 | 21.5 | 100 ms | 10.2 ms | 72 ms | 100% |
| continuous, batched prefill | fixed 256 → 64 | 21.4 | 118 ms | 9.9 ms | 14 ms | 100% |
| static | mixed sizes* | 4.0 | 2,503 ms | 12.1 ms | 15 ms | 33% |
| continuous, one-at-a-time prefill | mixed sizes* | **7.0** | 46 ms | 15.8 ms | 74 ms | 100% |
| continuous, batched prefill | mixed sizes* | 6.9 | 66 ms | 15.8 ms | 54 ms | 100% |

\* prompts {32, 256, 512} × outputs {16, 64, 256} tokens, picked at random. Naive: Day 3 run. Static and continuous: one Day 6 run, same power state.

**Open loop, mixed sizes (Poisson arrivals):** static misses the SLO for most requests already at 2 req/s. Continuous (batched) meets it for 100% of requests up to 8 req/s.

![Day 6 benchmark](day6.png)

## What each step fixed, and what it cost

- **Naive → static (10×):** the GPU was waiting on kernel launches, not doing math. A decode step costs the same for 1 or 32 sequences, so batching made decode nearly free. *Cost:* nobody can join a running batch, so a newcomer waits for all of it (head-of-line blocking). Finished requests keep their slot until the longest one ends (54% of slots used on mixed sizes). And everyone waits for the batch window, even alone.
- **Static → continuous (1.7× req/s, 33% → 100% SLO on mixed sizes):** the batch is re-decided at every step. A newcomer joins within one step (TTFT ~50 ms for every length), and a finished request leaves at once. *Cost:* every newcomer's prefill freezes all running requests (ITL p99 ~72 ms). On **uniform** traffic there's no waste to win back, so continuous is slightly *slower* than static (bookkeeping every step).
- **Batched prefill + budget:** all waiting newcomers in one padded prefill, at most `prefill_budget` prompt tokens per pass. ITL p99 72 → 14 ms on uniform traffic. *Remaining:* one long prompt still freezes everyone (mixed ITL p99 54 ms). The fixes are **chunked prefill** and, for the padded KV cache, **PagedAttention**: both in vLLM, Week 2.
- **max_batch:** the decode step stays flat only up to ~16 rows (6 → 20 ms at 64). Pick the **largest max_batch whose TPOT still meets the SLO**. With 64 users, max_batch 64 had 16× the goodput of 16, because queueing (TTFT) hurt more than slower steps.

## Run

```bash
cd engine
python day6.py   # ~7 min: checks, then starts static + continuous servers and runs every benchmark
```
Plugged in, Windows "Best performance": on battery the decode step is ~2.5× slower.
