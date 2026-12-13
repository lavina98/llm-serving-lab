# Revision: Weeks 1–3 on one page

Every formula here was predicted first and then measured in this repo. The number after each one is the real result, and where it came from.

## 1. The metrics
```
TTFT  time to first token = queue wait + prefill                     GPT-2 alone ~12 ms; 16 users naive 7,095 ms (Days 3-4)
TPOT  time per output token (decode step, as one request sees it)    Qwen-1.5B: 16.0 ms at 1 user, 22.1 at 64
ITL   gap between two tokens; p99/max catch prefill stalls           Day 11: p99 25 ms but max 1.4 s -> check max, not only p99
E2E   = TTFT + (output tokens - 1) x TPOT
goodput = requests per second that MEET the SLO (throughput counts every request, even ones that missed it)
```

## 2. Queueing: the recurring gap. Ask "how many are ahead of me, and how fast does the line move?"
```
Little's law       on the server = throughput x time on the server    L = X x R        works for any stable system
closed loop        X = users / (response time + think time)           Day 16 chat: 32 / (2.8 + 1) = 8.46 predicted, 8.27 measured
same X => same average R                                               Day 18: a 2 ms delay changed p99 (20.7 -> 16.3), not p50
wait for a slot    = service time x (users / slots - 1)                Day 10: 35.6 s predicted, 38.2 measured
one at a time      R = users x service                                 Day 17: 64 x 1.8 ms = 115 ms, measured 118 (117 of it queue)
overload           queue grows (arrival - capacity) x seconds          Day 14: (12.88 - 9.65) x 60 = 194, measured 187
drain time         = queue / (capacity - arrival)                      Week 2: 135 / 3.5 = 39 s, measured 37
last request waits = queue ahead / capacity (the FULL rate)            Week 2 quiz: 480 / 10 = 48 s
busy fraction      rho = arrival / capacity;  avg wait ~ rho/(1-rho) x service   60% -> 1.5 x service; 90% -> 9x
```
- **Bursts:** random arrivals clump. At 60% average load most requests find an idle server (p50) and an unlucky one lands behind 4 others (p99). p99 ≫ p50 with no overload at all (missed 3 times).
- **Capacity must be measured under the real mix.** Closed-loop capacity was 7–19% optimistic for open-loop traffic (Day 14), and the queue is the **difference** of two close numbers, so small errors blow up.
- **Servers don't wait for a full batch unless told to.** Continuous batching and Triton (no delay) start as soon as they can, with whatever is waiting. Closed-loop clients then split into groups that take turns (Day 4: 8 users → batches of 4.6; Day 17: 16 → 8.4).

## 3. Memory: what fits
```
weights            = params x bytes  (bf16 2, int8 1, int4 0.5 + ~3% scales/zeros)   1.5B: 2.98 GiB bf16, 1.10 int4; 7B-AWQ 5.29
KV bytes / token   = 2 (K,V) x layers x KV heads x head_dim x bytes                    Qwen-1.5B: 2 x 28 x 2 x 128 x 2 = 28,672 B
KV tokens          = (util x GPU - weights - graphs - activations - other) / bytes per token     71,680-86,016 on this laptop
max running        = KV tokens / (prompt + output), ROUND DOWN                         14,976 / 320 = 46
```
- vLLM admits by **current** blocks, not the full request, so it can run more than "fits" and then **preempts** (frees a running request's KV and recomputes it later). Day 15: 47.6 running, 36 preemptions.
- Defaults can fail where the box math says OK: vLLM's fixed 1 GiB margin left 0 KV blocks for the 7B (Day 15).

## 4. Speed: memory-bound vs compute-bound
```
decode floor       = bytes actually READ per step / bandwidth (~200 GB/s here)        1.5B bf16 16.9 ms -> 16.0; 7B: 4.59 GB -> 23.1 ms
prefill            ~ 2 x params x prompt tokens / FLOPS                                2,048 tokens ~ 330 ms, measured 349 (Qwen-1.5B)
batching gain      = cost(1) x b / cost(b)                                            Qwen decode b=64: 64/1.4 ~ 45x; MiniLM: ~2.4x
```
- **Memory-bound** (LLM decode, small batch): every step reads all weights for 1 token per request, so extra requests ride along almost free. Fewer bytes (int4) means faster steps: 2.35×.
- **Compute-bound** (prefill, encoders at 128 tokens, decode at large batch): each extra item is real math. Batching only removes fixed overhead. int4 helps little (1.22× at 64) because dequantization adds work.
- **Fixed overhead** (kernel launches): CUDA graphs = 3.5× on GPT-2, 1.03× on Qwen-1.5B (16 ms of real GPU work hides the launches).

## 5. Scheduling: what each step fixed
| Step | Fixed | Cost |
|---|---|---|
| naive → static batching | decode nearly free per extra row: 10× | newcomers wait for the whole batch; finished rows hold slots |
| static → continuous | join/leave every step: mixed SLO 33% → 100% | every prefill freezes running requests (ITL p99 72 ms) |
| chunked prefill (`max_num_batched_tokens`) | caps the worst step: ITL p99 349 → 109 ms | long prompts' TTFT goes up |
| PagedAttention | no padding: 93 × 1,024-token requests fit | – |
| prefix caching | 94% hit: TTFT 1,042 → 242 ms, 3.3× req/s | ~nothing; put changing text (name, date) at the **end** |
| RadixAttention (SGLang) | token-level, branching prefixes | same as blocks on plain chat (86.5 vs 84.8%) |
| Triton dynamic batching | 2.4× on a compute-bound encoder | queue delay = a tax on lone requests |

## 6. Quality: int4
- Perplexity +7.8%, yet 0/16 greedy answers identical. **Validate with task evals, not output diffs.**
- Interval: `p ± 1.96 × sqrt(p(1−p)/n)`. 70% on 100 questions = ±9 points. Detecting a 3-point drop takes ~1,800 questions.
- A bigger model in int4 beats a smaller one in bf16: 7B-AWQ 89% vs 1.5B-bf16 71% (GSM8K).

## 7. Alerting
- **Page on symptoms** (server down, TTFT/ITL SLO breach); **dashboard the causes** (queue length, KV usage).
- Every alert lags by threshold time + `for:` + the `rate()` window. Saw-tooth metrics reset `for:` → use `avg_over_time`.
- A histogram p99 is only as precise as its buckets (true 25 s read as 38 s). Little's law gives the wait early: `waiting / finish rate`.

## 8. My recurring mistakes (check before every answer)
1. **Reaching for GPU internals when the answer is queueing.** First ask: is this request waiting, or computing?
2. **Skipping Little's law.** If throughput didn't change, the average latency didn't either.
3. **Assuming the server waits for a full batch.** Only if a delay is configured.
4. **Multiplying instead of thinking in parallel.** 20 slots running together finish 20 in one service time, not 20 service times.
5. **Units.** `users / throughput` is in **seconds**; × 1000 for ms.
6. **Closed-loop capacity for open-loop traffic.** Measure the service time under the real mix.
7. **Reading p99 and stopping.** Check max / p99.9 for rare huge stalls.
