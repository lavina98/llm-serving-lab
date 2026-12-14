# Week 4: a production-style serving stack

Weeks 1–3 measured engines. Week 4 builds what sits **around** an engine in production, and measures that too:
1. **A gateway with admission control**: the queue moves out of vLLM into a place you can see, and requests that can't meet the SLO get a fast "no" (HTTP 429) instead of a slow failure. This is quiz Q10, in code.
2. **A Docker Compose stack**: gateway + vLLM + Prometheus + Grafana (from `vllm/observability/`), one command to start.
3. **Helm manifests**: the same stack as Kubernetes objects (lint and template only; no cluster on this laptop).
4. **Final benchmark, architecture diagram, README, resume bullets.**

Same laptop (RTX 3050 8 GB), same load generator, Qwen2.5-1.5B-Instruct bf16 on vLLM.

| Day | Topic | Status |
|---|---|---|
| 20 | Gateway: 64-slot cap, three admission policies (none / fixed / Little's law) under a traffic spike |✅ |
| 21 | Docker Compose stack: gateway + vLLM + Prometheus + Grafana, gateway metrics and alerts | |
| 22 | Helm chart: Deployments, Services, probes, GPU requests, HPA on queue length (lint + template) | |
| 23 | Final benchmark through the full stack + architecture diagram | |
| 24 | README, resume bullets, final quiz | |

---

## Day 20: a gateway with admission control (`day20.py`, `gateway.py`)

When traffic exceeds capacity, **someone** has to wait or be turned away. vLLM alone queues everything: a request that will wait 30 s is accepted just like one that will wait 0.1 s, and by the time it gets its first token, the user has given up. Production systems put a **gateway** in front that:
- **caps** the requests sent to the engine at its slot count (vLLM `--max-num-seqs` 64), so the line forms in the gateway, where it can be measured, not invisibly inside vLLM;
- **admits or rejects each request on arrival**: if it can't meet the latency SLO anyway, answer **429 Too Many Requests** right away. The client can retry later or go to another replica, and the requests already in line don't get slower.

The question is *how to decide*. Today compares three policies on the same spike:
- **none**: queue everything (= vLLM alone)
- **fixed**: reject when 64 requests are waiting (a static limit, the most common first attempt)
- **little**: estimate the wait with Little's law, **queue length ÷ finish rate** (measured live, last 5 s), and reject when it's over the budget (1.5 s, leaving 0.5 s of the 2 s TTFT SLO for prefill)

### Setup (done by Claude)
- `gateway.py`: FastAPI + httpx streaming proxy (OpenAI `/v1/completions`). A semaphore of 64 = vLLM's slots; the requests waiting on it are the queue. `/stats` (JSON) and `/metrics` (Prometheus: queue length, in flight, admitted, rejected, finish rate, estimated wait), ready for Day 21's dashboard. 429 responses carry a `Retry-After` header
- `day20.py`: starts vLLM (Day 14 settings: bf16, 64 slots, prefix caching off), then:
  - **A.** the cost of the extra hop (1 user, direct vs through the gateway), and **capacity C** (64 users, closed loop, through the gateway)
  - **B.** an **open-loop spike** scaled to C: **0.6 C for 20 s → 1.6 C for 40 s → 0.6 C for 40 s**, the same arrival times (same seed) for each policy. Records every request (admitted or 429), and samples the gateway's queue every 200 ms
- Requests: 64-token prompt → 256 tokens. **SLO: TTFT ≤ 2 s, TPOT ≤ 50 ms.** "Goodput" = requests that met the SLO ÷ 100 s, counting **all** requests sent (a 429 is not good, but neither is a 30 s TTFT)

### Tasks
- [ ] Read (~30 min):
  - [Google SRE book, "Handling Overload"](https://sre.google/sre-book/handling-overload/): why rejecting early beats accepting everything, and client-side retries
  - [AWS Builders' Library, "Using load shedding to avoid overload"](https://aws.amazon.com/builders-library/using-load-shedding-to-avoid-overload/): goodput, and why a server under overload should spend as little as possible on work it will waste
- [ ] Predictions (below), **before** running
- [ ] TODO in `gateway.py` (~12 lines, each has a check in `day20.py`): `finish_rate()`, `estimate_wait()`, `should_admit()`
- [ ] Plugged in; `cd gateway` → `python day20.py` (~12 min)
- [ ] Questions, "What I learned"

### Predictions (before running)
Setup facts:
- Day 14, same model and settings: capacity **10.3 req/s** with 64 closed-loop users, but under **open-loop** traffic TPOT was 17% higher, so the real capacity was ~**9.7**. The spike is scaled to the closed-loop C
- At 64 running, one request takes ~256 tokens × ~22–26 ms ≈ **6 s**. 64 slots / 6 s ≈ 10 req/s (Little's law again)
- The gateway is a Python process on the same machine: one extra localhost HTTP hop, and it re-streams every token
- Little's law for a queue: wait ≈ queue ÷ finish rate

1. **Cost of the gateway:** how many ms does it add to TTFT at 1 user? To TPOT?
   - **You (voice):** minimal, ~1–2 ms. The extra hop from the gateway to the server is the main cost (keep them in the same region). A real gateway also spends time on auth and queueing. (This gateway has no auth: it's a localhost hop + Python re-streaming every token.)
2. **Queueing, `none`:** the spike sends 1.6 C for 40 s. Queue length at the end of the spike ≈ ___ (use C ≈ 10, then think about the open-loop capacity). How long after the spike until the queue is empty (arrivals drop to 0.6 C)? Worst TTFT ≈ ___ s. Roughly what % of **all** requests meet the 2 s SLO?
   - **You (voice):** 6 extra per second × 40 s ≈ **240** in the queue. To drain it: 240 ÷ 4 spare per second ≈ 80 s (but the 0.6 C phase only lasts 40 s, and newer requests may be served first). Worst TTFT = the queueing time. SLO met: the first 20 s, plus everything after the queue is gone.
3. **`fixed` (64 waiting):** what TTFT does a request at the back of a full queue see? So, of the requests it admits during the spike, how many meet the SLO? Rejected ≈ ___ %.
   - **You (voice):** TTFT at the back = waiting time + processing time. _(Rest worked by Claude at your request, see below.)_
4. **`little` (budget 1.5 s):** the queue should hover around ___ requests. During the spike, what fraction of arrivals must be rejected so the rest flow at capacity? (excess ÷ arrival rate.) Over all 100 s, rejected ≈ ___ %.
5. **Which policy has the highest goodput, and by how much?** Then: rejecting looks like "losing" requests. Why isn't it, for the user and for the server? What does a client have to do when it gets a 429 (and what goes wrong if every client retries immediately)?

_TODOs: yours, two fixes by Claude: `estimate_wait` returned a bare `inf` (NameError, now `math.inf`); `should_admit` used `<` instead of `<=` (exactly 1.5 s must be admitted)._

_Q3–5 worked by Claude at your request (back-of-envelope with C ≈ 10, real capacity ≈ 9.7, spike 16 req/s; ~1,000 requests sent in 100 s: 120 + 640 + 240)._
- **3 (`fixed`)**: back of a full queue waits 64 ÷ 9.7 ≈ **6.6 s** (TTFT = wait + prefill, ~0.05 s; not the whole 6 s generation). So once the queue is full, **almost none** of the admitted spike requests meet 2 s. The queue fills in 64 ÷ 6.3 ≈ 10 s, then rejects the excess (~6.3/s) for the remaining ~30 s ≈ 190 requests → **~19% rejected**. After the spike the 64 drain at 3.7/s ≈ 17 s before TTFT is under 2 s again.
- **4 (`little`)**: queue ≈ budget × finish rate = 1.5 × 9.7 ≈ **15**. During the spike reject the excess: (16 − 9.7) ÷ 16 ≈ **39%** of arrivals. Over 100 s: ~6.3 × 40 ≈ 250 of 1,000 → **~25% rejected**. Almost everything admitted waits ≤ 1.5 s → meets the SLO.
- **5 (goodput)**: `none` ≈ 120 (first 20 s) + ~50 (first ~3 s of the spike, before the queue passes 2 s × 9.7 ≈ 19) ≈ 170 → **~1.7 req/s**. `fixed` ≈ 120 + ~50 + ~140 (after it drains) ≈ 310 → **~3 req/s**. `little` ≈ 1,000 − 250 ≈ 750 → **~7.5 req/s**. **`little` wins: ~4× `none`, ~2× `fixed`**, while rejecting only a bit more than `fixed`.
  - Why a 429 isn't "lost": the user hears **in ~1 ms** instead of waiting 26 s for an answer they've given up on, and can retry later or on another replica. The server doesn't spend 6 s of a slot on a request nobody is waiting for; that slot serves someone who will still be there.
  - Client on a 429: honour `Retry-After`, back off **exponentially with jitter**, cap the retries (and have a retry budget, e.g. ≤ 10% extra load). If every client retries immediately, each rejected request comes back at once: 3 retries can turn 16 req/s into ~40, the queue never drains (**retry storm**), and the gateway spends its time rejecting.

### Predictions vs actual
_Run Dec 14, plugged in. Your score ~0.75/2 (Q1, Q2); Q3–5 were Claude's back-of-envelope._

| | Predicted | Actual |
|---|---|---|
| **1.** gateway cost, TTFT / TPOT | 1–2 ms / ~0 | ❌ **+47 ms** / ✅ −0.06 ms |
| **2.** `none` queue at spike end | ✅ 240 | **264** (max 265) |
| `none` empty after the spike | 80 s (Claude: ~50 s) | **53 s** |
| `none` worst TTFT / % met | "the queueing time" / no number (Claude: 26 s, 17%) | **27.2 s**, **19%** |
| **3.** `fixed` wait at the back | wait + processing (Claude: 6.6 s) | **TTFT max 7.4 s**, p50 3.6 s |
| `fixed` rejected / goodput | Claude: 19% / ~3 | **20% / 3.42** |
| **4.** `little` queue / rejected | Claude: ~15 / 25% | **max 18, ~15 / 25%** |
| **5.** goodput none / fixed / little | Claude: 1.7 / 3 / 7.5 | **1.93 / 3.42 / 6.66** |

- **Q1** was the miss: 1–2 ms is the cost of a hop in *compiled* code. This gateway is Python (uvicorn + httpx) and the first token took **47 ms** longer. Every later token costs nothing extra (TPOT −0.06 ms), so it's a one-time cost per request, not per token.
- **Q2**: your queue (240) was right. Drain: 240 ÷ 4 = 60, not 80; and the queue is first-in-first-out, so new arrivals go to the back. Numbers > words: "worst TTFT = the queueing time" → 250 ÷ 9.7 = 26 s.
- The back-of-envelope model (4 facts + Little's law) landed within ~15% on every number. The one it overestimated: `little`'s goodput (6.66 vs 7.5), because only 86% of its admitted requests met the SLO, not ~100% (see Notes).

### Results
`day20.png`, `results/day20.json`. Capacity C = 10.21 req/s (64 users, closed loop, through the gateway). Spike: 6.1 → 16.3 → 6.1 req/s, 1,031 requests, the same arrival times for each policy.

| Policy | Rejected | Good (met SLO) | Goodput | Admitted: SLO met | TTFT p50 / p99 / max (ms) | Max queue | Recovery |
|---|---|---|---|---|---|---|---|
| none | 0 (0%) | 193 | 1.93 req/s | 19% | 14,282 / 26,645 / 27,200 | 265 | 53 s |
| fixed (64) | 209 (20%) | 342 | 3.42 req/s | 42% | 3,602 / 7,182 / 7,390 | 64 | 18 s |
| **little (1.5 s)** | 254 (25%) | **666** | **6.66 req/s** | **86%** | **156** / 3,445 / 3,555 | 18 | **1 s** |

1 user: direct TTFT p50 26 ms → through the gateway 73 ms (+47 ms); TPOT 16.1 → 16.0 ms.

### Notes (Claude)
- **`little` rejects 45 more requests than `fixed` and serves 324 more within the SLO** (666 vs 342): 3.4× `none`. Saying "no" to the right 25% is what keeps the other 75% fast. `fixed` rejected almost as many, but its line of 64 = 6.3 s of waiting, so most of the people it admitted missed the SLO anyway: **a queue limit has to be in seconds, not requests**.
- **`none` is worse than it looks**: 0% rejected, but 81% of the admitted requests waited 2–27 s. Real users would have given up and retried, adding load. It also took **53 s** after the spike to recover; `little` took **1 s**.
- **Why `little` met 86%, not ~100%**: the green stripes in the middle chart. Requests that start together finish together ~6 s later, so finishes come in **bursts**, and the 5 s finish-rate window over- or under-counts them. When it over-counts, the estimate says 1.5 s but the real wait is up to **3.4 s**. Fixes: a longer window (slower to react), a smaller budget (1.0 s), or estimate from the slots that will free up (tokens left per running request).
- **Gateway cost**: +47 ms is suspiciously close to **40 ms**, the classic TCP delayed-ACK + Nagle stall on a small write (a hypothesis, not measured here). A Go/Rust/Envoy gateway, or `TCP_NODELAY`, would be ~1 ms. Against a 2 s SLO it's 2%; against a 200 ms SLO it'd matter.
- **The policy needs no capacity number.** `little` measured the finish rate live. If the GPU were half as fast or outputs twice as long, it would hold a 1.5 s queue anyway. `fixed`'s 64 is right for exactly one capacity.

### Questions
1. The gateway added 47 ms to the **first** token and nothing to the others. Why only the first? Where could 47 ms come from (hint: 40 ms is a famous TCP number)? Would you still put a Python gateway in front of a 200 ms-SLO service?
   - **You (voice):** only the first token is queued (for prefill); once in the batch, decodes have no other queue. **Fix (¼):** at **1 user there is no queue**. The 47 ms is the gateway's fixed per-request cost (parse the request, open the upstream stream, pass the first chunk; maybe the 40 ms delayed-ACK stall). Later tokens flow through an open stream, and forwarding token n overlaps with generating token n+1, so TPOT is unchanged. 200 ms SLO: 47 ms = ~25% of the budget → no; use a compiled proxy (Envoy/Go) or fix the stall.
2. `little` admitted with an estimated wait ≤ 1.5 s, yet some admitted requests waited **3.4 s**. Look at the green stripes in the middle chart: why is the estimate wrong at times? Name one fix and what it costs.
   - **You:** requests come in bursts; fix: more instances. **Fix (¼):** bursts ✅, but what's wrong is the **estimate**: requests that start together finish together, so the 5 s finish rate swings and sometimes over-counts (estimate 1.5 s, real 3.4 s). More instances add capacity; they don't fix the estimate. Fixes: smaller budget (1.0 s) → more rejections; longer window → slower to react; estimate from tokens left per running request → more code.
3. **Queueing:** what `max_queue` would make `fixed` behave like `little` here (use Little's law)? Then the outputs become 1,024 tokens instead of 256: what happens to that `max_queue`'s wait in seconds, and what does `little` do differently?
   - **You:** didn't know the first part; longer outputs → longer wait ✅; `little` keeps rejecting when the wait > 1.5 s ✅. **Added (½):** `max_queue` ≈ 1.5 s × 10 req/s = **15**. At 1,024 tokens capacity drops ~4× to ~2.5 req/s, so 15 waiting = **6 s**. `little` measures the lower finish rate and holds ~1.5 × 2.5 ≈ **4**, with nobody telling it the capacity.
4. **Queueing:** the spike becomes **2 C** instead of 1.6 C. With `little`: what % of spike arrivals is rejected, and what's the TTFT of the admitted ones, worse or the same? With `none`: queue at the end of 40 s?
   - **You (voice):** at least 0.4× rejected, ~25%; admitted TTFT the same because `little` already rejects; `none`: definitely queueing, the spike is much more than capacity. **Fix (¼):** the excess is 2C − C = C, so **50%** of spike arrivals are rejected ((arrival − capacity) ÷ arrival, not 0.4). Admitted TTFT **the same** ✅: the queue is still held at 1.5 s × C ≈ 15, whatever the arrival rate. `none`: (20.4 − 10.2) × 40 ≈ **410** waiting → 40 s wait. Always finish with the number.
5. Every rejected client retries **after exactly 1 s**, once. What happens to the arrival rate during the spike, and to `little`'s rejection %? What should the client do instead, and what does the gateway's `Retry-After` header help with?
   - **You:** load keeps increasing: next second's new requests plus the retries; instead just return 429 and don't retry. **Added (½):** ✅ the retries stack up. During the spike ~6 rejected/s come back 1 s later: arrivals ≈ 16.3 + 6 ≈ **22/s**, so `little` rejects (22 − 10.2) ÷ 22 ≈ **54%** of attempts (the same users, asking twice). Not retrying at all is too strict: the client should retry with **exponential backoff + jitter**, capped (a retry budget, ≤ ~10% extra), or go to another replica. `Retry-After` tells it *when*: the gateway knows its wait (queue ÷ finish rate), so it can say "come back in 3 s" instead of every client guessing 1 s.

_Score: **1.75/5**. Gap again: answers stop at words ("there will be queueing") instead of the number (queue = excess × time; rejected = excess ÷ arrival)._

### What I learned
_(pending: by voice)_
