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
| 21 | Docker Compose stack: gateway + vLLM + Prometheus + Grafana, gateway metrics and alerts |✅ |
| 22 | Helm chart: Deployments, Services, probes, GPU requests, HPA on queue length (lint + template) |✅ |
| 23 | Final benchmark through the full stack + architecture diagram |✅ |
| 24 | README, resume bullets, final quiz |✅ |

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

---

## Day 21: the stack in Docker Compose (`stack/day21.py`, `stack/docker-compose.yml`)

Day 20's gateway ran as a Python process on Windows, vLLM in a WSL venv, Prometheus + Grafana in Docker (Day 12). Four things started by hand, in the right order, with hard-coded addresses. Production is **one declared stack**: each service is an image, they find each other by **name**, each says when it's **healthy**, they start in **dependency order**, a crashed one is **restarted**, and Prometheus watches all of it. Today: build that, check it serves the same numbers, then see how it behaves under a spike and a crash.

```
client --> gateway :9000 --> vllm :8000 (GPU, weights mounted from WSL)
               \                 /
                prometheus :9090 (scrapes both every 1 s, evaluates alerts)  -->  grafana :3000
```

### Setup (done by Claude)
- `gateway.py`: new `--host` flag (default 127.0.0.1) and a `gateway_upstream_errors_total` counter (requests that broke between the gateway and vLLM). `gateway/requirements.txt` (fastapi, uvicorn, httpx, pinned), `.dockerignore`
- `stack/docker-compose.yml`: `vllm` (the official `vllm/vllm-openai:v0.34.0` image, same version as the WSL venv; Day 14 settings; GPU reservation; weights mounted read-only from `${HOME}/models`; a healthcheck on `/health` every 5 s; `restart: unless-stopped`; a volume for the compile cache), `prometheus`, `grafana`. **The `gateway` service is yours**
- `stack/prometheus/`: scrape config (targets by service name: `vllm:8000`, `gateway:9000`), `alerts.yml` with 3 worked alerts (VLLMDown, GatewayDown, UpstreamErrors) and **2 for you**
- `stack/grafana/`: a dashboard "LLM stack" (gateway queue / running, admitted vs rejected per second, estimated wait, vLLM running / waiting, TTFT inside vLLM, up/down)
- `stack/day21.py` (runs compose inside WSL, so `${HOME}` is WSL's):
  - **check**: builds your Dockerfile and runs `--help`; reads `docker compose config` for your gateway service; `promtool check rules`, then promtool unit tests: each of your alerts must stay **quiet** when healthy (10 req/s, 0 rejected, wait 0.2 s) and **fire** under overload (37% rejected, wait 1.5 s)
  - **A.** cold start from nothing (`down -v`, then `up`): when each service is running / healthy
  - **B.** 1 user direct vs via the gateway, and capacity C, vs Day 20
  - **C.** Day 20's spike (`little`) through the stack, with the alert states every second
  - **D.** crash drill: 0.5 C for 150 s, vLLM's engine process SIGKILLed at 20 s
  - The stack **stays up** afterwards for you to look at; `python day21.py --down` stops it

### Tasks
- [ ] Read (~25 min):
  - [Compose: control startup order](https://docs.docker.com/compose/how-tos/startup-order/) (`depends_on` + `condition: service_healthy`)
  - [Compose: GPU support](https://docs.docker.com/compose/how-tos/gpu-support/), and [vLLM: using Docker](https://docs.vllm.ai/en/latest/deployment/docker.html) (why `--ipc=host`)
  - [Docker build cache](https://docs.docker.com/build/cache/) (why copy `requirements.txt` before the code)
- [ ] Predictions (below), **before** running
- [ ] YOUR PART (each checked by `day21.py`):
  - `gateway/Dockerfile` (~6 lines)
  - the `gateway` service in `stack/docker-compose.yml` (~12 lines)
  - `GatewayShedding` and `GatewayWaitHigh` in `stack/prometheus/alerts.yml` (2 PromQL expressions + `for`)
- [ ] Plugged in, close Chrome; `cd stack` → `python day21.py` (~15 min)
- [ ] Open Grafana (http://localhost:3000) and Prometheus alerts (http://localhost:9090/alerts): find the spike and the crash on the dashboard (~10 min), then `python day21.py --down`
- [ ] Questions, "What I learned"

### Predictions (before running)
Setup facts:
- vLLM in WSL started in **31–76 s** (76 the first time after a reboot, 31 with warm caches). In the container the compile cache starts **empty** (`down -v` deletes the volume)
- Day 20, no containers: 1 user TTFT **26 ms direct, 73 ms via the gateway**; TPOT **16.1 ms**; capacity **C = 10.21 req/s**
- With Docker Desktop, your Windows client reaches `localhost:9000` through Docker's port forwarder into the WSL VM, then the container. Gateway → vLLM is container to container on Docker's own network
- Prometheus scrapes and evaluates every **1 s**; rates use a **15 s** window; then your `for:` has to pass
- Docker runs the healthcheck every **5 s**, unhealthy after **3** failures. `restart: unless-stopped` restarts a container whose process **exits**. Docker does **not** restart a container that is merely *unhealthy* (Kubernetes does: Day 22)
- Crash drill: 0.5 C ≈ **5 req/s**; at half load a request takes ~**5 s** (256 tokens × ~18 ms)

1. **Cold start:** in what order do the 4 services start, and which one waits for which? Time from `docker compose up` until the gateway is healthy ≈ ___ s. Faster or slower than vLLM in WSL, and why?
   - **You (voice):** vLLM first, then the gateway (it waits for vLLM); Prometheus after vLLM and the gateway (it scrapes them), Grafana after Prometheus (it displays its metrics). Gateway healthy at **~90 s**: slower than WSL, because each service only starts after the one it depends on succeeds.
2. **Cost of containers:** 1 user TTFT direct ≈ ___ ms, via the gateway ≈ ___ ms; TPOT ≈ ___ ms; capacity C ≈ ___ req/s. Which (if any) changes, and why?
   - **You:** TTFT direct **~20 ms**, via the gateway **~20 ms** (lower than Day 20's 26 / 73); TPOT the same, **~16 ms**; capacity a little higher, **~15 req/s**, because prefill (TTFT) is faster.
3. **Queueing, alerts in the spike** (spike from 20 to 60 s): your `GatewayShedding` fires at ≈ ___ s and resolves at ≈ ___ s (count the 15 s rate window and your `for`). An alert "gateway_queue_length > 20 for 10 s": would it fire with the `little` policy? So, once a gateway sheds load, what is the overload signal?
   - **You:** it fires once requests start being discarded, at **~40–50 s**, depending on the load; resolves after the queued requests are processed, **~70–80 s**. (`queue > 20` and the overload signal: not answered.)
4. **Queueing, the crash:** how many requests are inside vLLM when its engine is killed (Little's law, 5 req/s × ~5 s)? They fail. vLLM is healthy again after T ≈ ___ s (guess); how many more requests arrive in T, and what happens to them? Which alert fires first, and roughly when?
   - **You:** **~26** requests inside vLLM. Healthy again after **~1 s**. The queueing alert fires: the queue grows and requests get dropped.
5. **The gateway during the outage:** every request now fails in ~1 ms, and the gateway counts each failure as a *finished* request. What happens to its finish rate and estimated wait, and so does `little` admit or reject? Is that what you want? What should the gateway do instead (2 ideas)?
   - **You:** not what we want: a failed request should not count as finished. Counting it raises the finish rate, so the estimated wait is (wrongly) low, so `little` rejects new requests. The gateway should fail those requests without them counting toward the finish rate.

_TODOs (Dockerfile, the `gateway` compose service, `GatewayShedding` / `GatewayWaitHigh`) written by Claude at your request: `GatewayShedding` = 15 s reject ratio > 5% for 10 s, `GatewayWaitHigh` = estimated wait > 1 s for 5 s._

### Predictions vs actual
_Run Dec 16, plugged in. Score ~2.25/5._

| | Predicted | Actual |
|---|---|---|
| **1.** start order | vLLM → gateway → Prometheus → Grafana | **Prometheus and Grafana at 1 s** (nothing to wait for), vLLM at 2 s, gateway at **62 s** (the moment vLLM turned healthy) |
| time to stack ready | ~90 s, slower than WSL | **67 s** (vLLM healthy at 62 s, empty compile cache); WSL was 31–76 s |
| **2.** TTFT direct / via gateway | ~20 / ~20 ms | **26 / 27 ms** |
| TPOT, capacity | ~16 ms ✅, ~15 req/s | **16.0 ms, 10.22 req/s** |
| **3.** `GatewayShedding` fires / resolves | ~40–50 s / ~70–80 s | **37 s / 74 s** ✅ |
| **4.** requests inside vLLM at the kill | ~26 ✅ | **21** got an error mid-stream |
| healthy again after | ~1 s | **49 s** |
| **5.** finish rate during the outage / what `little` does | up, wait looks low ✅ / rejects | **9.6 req/s** (healthy: 5.1) / **admitted everything: 0 rejected, 257 failed** |

- **Q1 (½)**: ~90 s was close (67), but the order wasn't. `depends_on` is the *only* thing that orders services. Prometheus has none, and it doesn't need its targets to be up to start: it scrapes, records `up = 0`, and keeps trying. Grafana waits only for Prometheus to be *started*.
- **Q2 (½)**: ✅ the gateway's cost collapsed. ❌ TTFT direct and capacity didn't change: the same GPU runs the same kernels in a container (a container is a process with its own view of files and network, not a VM). Capacity = 64 ÷ time per request, and TPOT didn't move, so C couldn't go to 15.
- **Q3 (½)**: fire and resolve times ✅. Still unanswered: "queue > 20" would **never** fire, because `little` held it at 18 max. With admission control the queue looks healthy *because* the gateway is rejecting; the overload signal is the **reject rate**.
- **Q4 (¼)**: 26 ✅ by Little's law. But a killed engine is a full restart (load weights, compile, CUDA graphs), so 49 s, not 1. In those 49 s about 5 × 47 ≈ 235 more requests arrived and **all failed**.
- **Q5 (½)**: the chain ✅ (failures counted as finishes → finish rate 9.6 → estimated wait ~0). But a low estimated wait makes `little` **admit**, so it said yes to all 257, and every one failed.

### Results
`day21.png`, `results/day21.json`, `stack/logs/day21_*`.

**A. Cold start** (`down -v`, then `up`): Prometheus and Grafana running at 1 s; vLLM running at 2 s, **healthy at 62 s**; the gateway created at 62 s (`service_healthy`), healthy at 67 s. **Stack ready in 67 s.**

**B. Containers vs Day 20**

| | Day 20 (WSL vLLM + Windows gateway) | Day 21 (all in containers) |
|---|---|---|
| TTFT direct, 1 user | 26.0 ms | 26.2 ms |
| TTFT via gateway, 1 user | **73.1 ms** | **26.7 ms** |
| TPOT, 1 user | 16.1 ms | 16.0 ms |
| Capacity C (64 users) | 10.21 req/s | 10.22 req/s |

**C. Day 20 spike through the stack (`little`)**: 1,033 sent, 25% rejected, goodput **6.56 req/s**, 84% of admitted met the SLO, max queue 18 (Day 20: 6.66, 86%, 18).

| Alert (spike = 20–60 s) | Pending | Firing |
|---|---|---|
| GatewayShedding (reject ratio > 5% for 10 s) | 27 s | **37 → 74 s** |
| GatewayWaitHigh (est. wait > 1 s for 5 s) | 26 s | 37 → 50 s, then pending on and off until 62 s |

**D. Crash drill** (5.1 req/s, engine SIGKILLed at 20 s):
- vLLM healthy again **49 s** after the kill (the compile cache survived in its volume; cold start was 62 s)
- **257 failed** of 778: 21 in flight got an error chunk mid-stream (`KeyError('choices')`), 235 got "peer closed connection"; failures from requests sent at 15 s to 65 s. **0 rejected.**
- Gateway finish rate during the outage: up to **9.6 req/s** (healthy 5.1)
- VLLMDown: pending 23 s, **firing 28 → 66 s**; UpstreamErrors: firing 28 → 80 s

### Notes (Claude)
- **Day 20's +47 ms was Windows, not the gateway.** The same `gateway.py` in a Linux container adds **0.4 ms** (26.2 → 26.7). On Windows the localhost hop goes through Python's Windows event loop and the Windows TCP stack (the 40 ms delayed-ACK hypothesis fits). Lesson: measure overhead on the platform you deploy to.
- **Containers cost nothing on the GPU path**: TPOT 16.0 vs 16.1 ms, C 10.22 vs 10.21. It's the same kernels on the same GPU; only the file system and network namespaces differ.
- **Alerts lag by design.** `GatewayShedding` fired 17 s after the spike began: ~3 s for the queue to reach 15 and rejections to start, ~4 s for the 15 s reject ratio to pass 5%, then 10 s of `for:`. It cleared 14 s after the spike ended: the 15 s window still holds the last rejections. `GatewayWaitHigh` **flapped**: the estimate swings with bursty finishes (Day 20's stripes), and each dip below 1 s resets `for:`. The ratio over 15 s is smooth, so it didn't.
- **With admission control, the queue looks healthy during an overload.** It never passed 18. Alert on what the gateway *does* about overload (rejecting), not on the queue it's protecting.
- **The crash fooled the gateway.** Every failure was counted as a finished request, so the finish rate *doubled* while vLLM was dead. `little` concluded the wait was ~0 and admitted all 257 requests into a dead server: an outage turned into 257 slow-ish failures (each held a connection until it broke) instead of 257 instant 503s. Fixes: count only successful finishes; and a **circuit breaker**: after N upstream errors in a row, answer 503 immediately and probe vLLM's `/health` until it's back.
- **Who noticed first**: `VLLMDown` went pending 3 s after the kill and fired 8 s after (5 s `for:`). Users noticed at once: the 21 in flight broke immediately. Detection always lags the users.
- The Docker healthcheck only *reports*. Here the vLLM process exited, so `restart: unless-stopped` restarted it. A vLLM that **hangs** (alive, `/health` failing) would stay "unhealthy" forever: Compose doesn't act on health. Kubernetes' liveness probe does (Day 22).

### Questions
1. The same `gateway.py` added 47 ms on Windows and 0.4 ms in a Linux container. What does that tell you about where the 47 ms came from? If someone shows you a latency benchmark from their laptop, what do you ask first?
   - **You (voice):** on Windows it's a process; in a container it's an image, and once the image is cached, startup is quick. **Fix (0):** the 47 ms is added to **every request**, not to startup, so image caching can't explain it. Same Python code, different OS underneath: on Windows the localhost hop goes through Windows' TCP stack and Python's Windows event loop (likely the 40 ms delayed-ACK stall); in the Linux container it's 0.4 ms. First question for a laptop benchmark: *is this the OS and network path you deploy on?*
2. Prometheus and Grafana started at 1 s, a minute before vLLM could answer. Is that a problem? What did Prometheus record meanwhile? Why does the gateway need `condition: service_healthy`, but Prometheus needs no `depends_on` at all?
   - **You:** Prometheus is a monitoring service: it shows the status of the gateway and of vLLM. **Added (½):** ✅ that's why it must *not* wait: its job includes seeing things that are down. Until vLLM answered it recorded `up{job="vllm"} = 0` every second and kept retrying. The gateway is different: it **forwards traffic**, so starting it before vLLM is ready turns every request into an error. Ordering matters only for services that *use* another one.
3. **Queueing:** `GatewayShedding` fired 17 s after the spike began and cleared 14 s after it ended. Break each delay into its parts. If you change the window from 15 s to 5 s, what do you gain and what do you lose? Why did `GatewayWaitHigh` flap and `GatewayShedding` didn't?
   - **You:** didn't understand the question. **Worked (Claude):** fire delay 17 s = **~3 s** (queue fills to 15 at 6.3/s, rejections start ~23 s) + **~4 s** (the 15 s reject ratio climbs past 5%; pending at 27 s) + **10 s** `for:` → 37 s. Clear delay 14 s: the last rejection is at ~60 s, and the 15 s window still contains it until ~75 s (no `for:` on the way out) → 74 s. **5 s window**: fires ~3 s and clears ~10 s sooner, but one bursty second of rejections becomes a large ratio → false pages. **Flapping**: the wait estimate is an instant value that swings with bursty finishes, and each dip below 1 s resets `for:`; the ratio is averaged over 15 s, so it's smooth.
4. **Queueing:** 257 requests failed in the crash. Split them with Little's law: how many were inside vLLM at the kill, and how many arrived during the 49 s outage? (Check against 21 + 235.) With a circuit breaker that answers 503 at once while vLLM is down, how many *fail*, and what changes for the user and for the gateway?
   - **You:** didn't understand. **Worked (Claude):** Little's law twice. **Inside vLLM at the kill** = arrival rate × time per request = 5.1 × ~4.5 s ≈ **23** → measured **21** (broken mid-stream, `KeyError('choices')`). **Arrived during the outage** = arrival rate × outage = 5.1 × ~46 s ≈ **235** → measured **235** (connection closed). 21 + 235 + 1 = 257 ✅. With a circuit breaker: the 21 in flight still fail (they were already inside); the 235 get a **503 in ~1 ms with `Retry-After`** instead of a broken stream. Still failures, but the user knows at once and can retry elsewhere or after vLLM is back, and the gateway holds no connections to a dead server.
5. Docker restarted vLLM because its process died. What if vLLM **hung** instead (process alive, `/health` timing out)? Who notices, and who restarts it, in Compose? In Kubernetes?
   - **You:** the requests it's running stay stuck and the waiting queue keeps growing. **Added (¼):** ✅ the 64 slots never free, so the gateway queue grows; the finish rate falls to 0 → estimated wait = ∞ → `little` **rejects everything** (the right call this time). **Who restarts it**: in Compose, **nobody**: the healthcheck marks it `unhealthy` and Docker only reports that. In Kubernetes a **liveness probe** fails → the kubelet kills and restarts the container; a **readiness probe** failing removes the pod from the Service so no traffic is sent to it (Day 22).

_Score: **1.25/5**. Q1 mixed up startup with per-request cost. The Little's-law split (Q4) is the pattern to remember: **in flight = rate × duration**, **lost during an outage = rate × outage length**._

### What I learned
_(pending: by voice)_


---

## Day 22: the stack as a Helm chart (`deploy/day22.py`, `deploy/llm-stack/`)

Compose runs a stack on **one machine**. Kubernetes runs it on a **cluster**: it decides which node gets each pod, restarts what's stuck, replaces old versions with new ones, and adds replicas under load. Helm packages those objects as one chart with a `values.yaml` of knobs. Three knobs decide whether an LLM service survives production, and today you set them: **probes**, **rollout strategy**, **autoscaling**.

There's no cluster on this laptop. So the chart is checked the way CI checks charts (`helm lint`, `helm template`, **kubeconform** against the Kubernetes 1.32 API, all in Docker), and what your values would *do* is **simulated with Day 21's measurements**: cold start 60 s, restart 49 s, C = 10.2 req/s per replica, the gateway's `little` policy.

### Setup (done by Claude)
- `deploy/llm-stack/`: `Chart.yaml`, `values.yaml` (your TODOs, with what each knob does), `templates/`:
  - `vllm.yaml`: Deployment (official image, GPU in `limits`, weights from a read-only volume, `/dev/shm` as a RAM volume instead of Compose's `ipc: host`, Prometheus scrape annotations, the 3 probes from your values) + Service `vllm` (same DNS name as in Compose)
  - `gateway.yaml`: Deployment + `LoadBalancer` Service (the one entry point)
  - `hpa.yaml`: autoscaling/v2 HPA on the External metric `gateway_estimated_wait_seconds` (needs prometheus-adapter in a real cluster)
  - `models-pvc.yaml`: the weights volume (ReadOnlyMany)
- `deploy/day22.py`: check (lint, template, kubeconform, values sensible), then
  - **A.** probes: does vLLM survive its own cold start? A hang at 5.1 req/s: when noticed, when serving again, how many lost
  - **B.** rollout of a new version on a 1-GPU node: yours vs the alternatives
  - **C.** HPA, fluid simulation: the Day 20 spike (40 s) and a long one (5 min) at 1.6 C: 1 replica vs your HPA vs your HPA when the node must first pull the 25.7 GB image

### Tasks
- [ ] Read (~25 min):
  - [Kubernetes: liveness, readiness and startup probes](https://kubernetes.io/docs/concepts/configuration/liveness-readiness-startup-probes/)
  - [Deployments: strategy, maxSurge, maxUnavailable](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/#strategy)
  - [Horizontal Pod Autoscaling: the algorithm and `behavior`](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/#algorithm-details)
- [ ] Predictions (below), **before** running
- [ ] YOUR PART: the TODOs in `deploy/llm-stack/values.yaml` (9 numbers / choices)
- [ ] `cd deploy` → `python day22.py` (~1 min); look at `helm template` output once (`docker run --rm -v "${PWD}:/apps" -w /apps alpine/helm:3.17.3 template llm llm-stack`, in PowerShell from `deploy/`)
- [ ] Questions, "What I learned"

### Predictions (before running)
Setup facts:
- vLLM: **60 s** from container start to healthy (cold), **49 s** after a crash. Capacity **10.2 req/s** per replica; at 5.1 req/s a request takes ~4.5 s
- Probes run every `periodSeconds` and act after `failureThreshold` failures in a row. **startup** fails → container killed; **readiness** fails → no traffic, not restarted; **liveness** fails → killed and restarted
- The node has **one GPU**. Kubernetes' default strategy is RollingUpdate 25% / 25%, which with 1 replica means maxSurge **1**, maxUnavailable **0**
- The HPA looks every **15 s**: desired = ceil(replicas × metric ÷ target). The metric (estimated wait) can't exceed **1.5 s** (the gateway sheds above that)

1. **Startup probe:** with `periodSeconds 10, failureThreshold 3`, what happens to vLLM, every time? What budget do you pick, and why not simply 1 hour?
   - **You:** the container gets killed. Measure how long vLLM takes to start and set the budget above that, but not much more: if it errors out early, it still waits for the whole budget before being killed. ~100 s each → budget **300 s**.
2. **Queueing, a hang:** vLLM hangs (alive, `/health` stops answering) at 5.1 req/s. With your liveness numbers, it's killed at ___ s, serving again at ___ s (+49 s restart). Requests lost ≈ in flight + rate × outage = ___.
   - **You:** liveness failing = the container isn't responding; check every **2 s**. Serving again +49 s ✅. Lost = in flight + rate × outage (formula correct; no numbers).
3. **Rollout on one GPU:** with the default strategy, what happens to a new version? With `Recreate`, how long is vLLM down and how many requests are lost at 5.1 req/s? What would you need for zero downtime?
   - **You:** a new pod is created; during the rollout there are 2, then the old one is deleted. With `Recreate` there's downtime, **49 s** → ~49 × 5.1 ≈ **250** lost. Zero downtime needs more maxSurge.
4. **Queueing, autoscaling the Day 20 spike** (1.6 C for 40 s): the HPA asks for a 2nd pod at ~___ s; it serves at ~___ s (+60 s start). Does it reduce rejections? For the **5-minute** spike: rejections before the new pod is ready ≈ excess × time = ___; after it?
   - **You:** the new pod takes 60 s to start, so it only helps after that. Before it's up: ~0.6 C extra ≈ **6 req/s × 60 s = 360** rejected.
5. **Scale-down:** with Kubernetes' default 300 s scale-down stabilization, how long do the extra GPUs stay after the spike? What goes wrong with 0 s? And if the node has to pull the 25.7 GB image first (~4 min), what's autoscaling worth for a 5-minute spike?
   - **You:** default: maybe fine. With 0 s, pods whose GPUs aren't used get deleted. If the pod lands on a node that already has the image, the pull is fast; for new nodes, pre-pull the image so pods launch fast.

_Values: yours (startup 60 s × 3, readiness 30 s × 1, liveness 2 s × 1, default RollingUpdate, HPA 1–2 pods, target 15 s, up 0 s / down 300 s). One fix by Claude: `strategy: RollingUpdate` → `{type: RollingUpdate}` (Kubernetes wants an object)._

### Predictions vs actual
_Run Dec 19. Score ~2.5/5._

| | Predicted | Actual (simulated with Day 21's numbers) |
|---|---|---|
| **1.** 30 s startup budget | killed ✅ | killed at 30 s, every time (CrashLoopBackOff) |
| your budget | 300 s ("100 s each") | you set 60 s × 3 = 180 s ✅ fits; but serving at **90 s** although vLLM is ready at 60 |
| **2.** hang: killed / serving again / lost | check every 2 s; +49 s ✅; formula ✅ | killed at **2 s**, serving at **92 s**, **~493** lost |
| **3.** default strategy on 1 GPU | 2 pods, then the old one deleted | **STUCK**: the new pod is Pending (no free GPU), the new version never runs |
| `Recreate` downtime / lost | 49 s / ~250 | **~90 s / ~483** (a new pod cold-starts, and your probes add 30 s) |
| zero downtime | more maxSurge | maxSurge 1 **and a free GPU** (with 2 GPUs: 0 downtime) |
| **4.** before the new pod helps | 6 req/s × 60 s = 360 | your HPA **never scaled** (target 15 s); with target 0.5 s (Claude's run): 2nd pod asked at 75 s, serving at 142 s → ~6.1 × 82 ≈ **500** rejected before it |
| **5.** scale-down / image pull | pre-pull ✅ | with a 4 min pull, the long spike's HPA gave **nothing** (21% rejected, same as 1 replica) and the pods arrived after the spike |

- **Q1 (¾)**: the rule is right (above the measured start, not far above). Mixing up the two knobs cost 30 s: the period is *how often you look*, so a 60 s period sees "ready" only at the next look. 5 s × 36 = the same 180 s, serving ~5 s after ready.
- **Q2 (½)**: formula ✅, numbers missing. 2 s × 1 failure is far too trigger-happy: any 2 s stall (a long prefill, CPU starvation, a slow `/health` under load) **restarts a healthy vLLM**, which costs 49 s of zero capacity.
- **Q3 (¼)**: "two pods during the rollout" needs two GPUs. On one GPU the second pod can't be scheduled, so a default rolling update never finishes. And `Recreate` makes a *new* pod: a cold start, not the 49 s in-place restart.
- **Q4 (½)**: excess × time ✅. Add the HPA's detection delay (15 s loop, and the wait has to rise first), and check that the target is one the metric can reach.
- **Q5 (½)**: pre-pull ✅. 0 s scale-down: a 20 s dip removes a pod, and when traffic returns the replacement needs ~65 s again (flapping).

### Results
`day22.png`, `results/day22.json`. Chart: lint ✅, kubeconform 6/6 valid (PVC, 2 Services, 2 Deployments, HPA).

**A. Probes (yours)**: startup budget 180 s fits the 60 s cold start; serving at ~90 s (startup check at 60 s, then the first readiness check 30 s later). A hang: liveness kills at ~2 s, readiness would have removed it at ~30 s; serving again at ~92 s; **~493 requests lost** (23 in flight + 5.1/s × 92 s).

**B. Rollout on 1 GPU**: default RollingUpdate (yours) → **stuck**, new version never runs; maxSurge 0 / maxUnavailable 1 or `Recreate` → ~90 s down, ~483 lost; default with 2 GPUs → 0 downtime.

**C. Autoscaling** (sent / rejected / goodput / GPU-minutes):

| Scenario | 1 replica | Your HPA (target 15 s, max 2) | Claude's (target 0.5 s, max 3) | Claude's + 4 min image pull |
|---|---|---|---|---|
| Day 20 spike (40 s) | 231 rej (7%), 6.49, 8.3 GPU-min | same: never scaled | same rejections, **19.8 GPU-min** (3 pods arrive after the spike) | same, 19.8 GPU-min |
| Long spike (5 min) | 1,825 rej (21%), 7.51, 15.0 | same: never scaled | **488 rej (6%), 8.99**, 27.5 | 1,825 rej (21%), 7.51, 35.0 |

### Notes (Claude)
- **Your HPA could never fire.** The metric (estimated wait) is capped at 1.5 s by the gateway's own shedding, and the target was 15 s: desired = ceil(1 × 1.5 / 15) = 1, always. An autoscaling target must be a value the metric actually reaches *before* users suffer. With 0.5 s: ceil(1 × 1.5 / 0.5) = 3 pods.
- **Autoscaling can't catch a spike shorter than the pod start.** The 40 s spike was over before the 2nd pod (67 s to serve) arrived: 0 rejections saved, 2.4× the GPU-minutes. For a 5-minute spike it cut rejections 21% → 6%. If the node must first pull the 25.7 GB image, the pods arrive after even the 5-minute spike: nothing saved, 2.3× the cost. **For LLMs, autoscaling handles trends (the daily curve), not bursts; admission control handles bursts.**
- **The HPA overshoots**: the metric stays at 1.5 s while the new pods are still starting, so it keeps asking (3 pods, not the 2 that would do). `scaleUp` stabilization or a `policies` rate limit tames that.
- **A GPU makes rollouts a capacity question.** Kubernetes' default (surge 1, unavailable 0) assumes a spare slot for one more pod. With one GPU, either you keep a spare GPU for rollouts, or you accept downtime (`Recreate`), or you run 2+ replicas and roll one at a time at reduced capacity.
- **Probe periods are latency.** Your 60 s startup and 30 s readiness periods turned a 60 s start into 90 s. Every rollout, restart and scale-up pays that.

### Questions
1. vLLM was ready at 60 s but served at 90 s with your probes. Where did the 30 s go? Pick startup and readiness numbers that keep the 180 s budget but serve within ~5 s of ready.
   - **Answer (Claude, at your request):** probes only *look* every period. Startup looked at 60 s (passed), then readiness made its first look 30 s later → 90 s. Fix: startup **5 s × 36** (same 180 s budget) and readiness **5 s × 2** → passes at 60 s, in the Service at ~65 s.
2. Your liveness probe restarts vLLM after one 2 s failure. Name a real event that would restart a *healthy* vLLM. **Queueing:** if that happens in the middle of the Day 20 spike (16 req/s arriving), how many requests are lost during the 49 s restart, and what happens to the gateway's queue?
   - **Answer (Claude):** a long prefill or a burst of new prompts can stall the event loop for > 2 s; CPU throttling or a slow `/health` under load does the same → the kubelet kills a *working* vLLM. Mid-spike: 16.3 req/s × 49 s ≈ **800** arrivals with zero capacity, plus the ~64 running ones lost. The gateway's finish rate drops to 0 → estimated wait = ∞ → `little` rejects everything (or, with today's code, upstream errors inflate the finish rate and it admits into a dead server, Day 21). Liveness should only catch a **real** hang: e.g. 10 s × 3 = 30 s.
3. Your HPA never scaled. Why, in one line? What target would you choose, and how many pods does the HPA ask for when the gateway is shedding (metric = 1.5 s)?
   - **Answer (Claude):** the metric (estimated wait) can never exceed 1.5 s because the gateway sheds above that, so a 15 s target is never reached: desired = ceil(1 × 1.5 / 15) = 1. Choose a target well below the shedding budget, e.g. **0.5 s** (a third of it): when shedding, desired = ceil(1 × 1.5 / 0.5) = **3** pods.
4. **Queueing:** with target 0.5 s, the 5-minute spike still had 488 rejections. Where in time did they happen? Check it with excess × time (excess = 0.6 C ≈ 6.1 req/s; the HPA asks at 75 s, the pod serves at 142 s, the spike starts at 60 s).
   - **Answer (Claude):** all of them **before the 2nd pod was serving**, 60 → 142 s. In that window: ~3 s to fill the queue, then 6.1 req/s × ~79 s ≈ **480** ✅ (488). After 142 s, 2–3 pods = 20–30 req/s of capacity > 16.3 arriving: 0 rejections. The delay is the HPA noticing (the wait must rise, next 15 s loop → asks at 75 s) + 67 s of pod start.
5. You need zero-downtime rollouts for vLLM on GPU nodes. Give two ways, and what each costs.
   - **Answer (Claude):** (1) **A spare GPU for the surge**: maxSurge 1, maxUnavailable 0; the new pod starts on the spare GPU, the old one goes once the new one is ready. Cost: one idle GPU per node pool, all the time (or a cluster autoscaler adding a node, + minutes). (2) **N ≥ 2 replicas, maxSurge 0, maxUnavailable 1**: replace one pod at a time. Cost: capacity drops to (N−1)/N for ~65 s per pod, so the gateway sheds more during rollouts; schedule them off-peak. (Blue-green = a full second set of GPUs during the switch: the most expensive.)

_Score: Q1–5 answered by Claude at your request._

### What I learned
_(pending: by voice)_


---

## Day 23: the final benchmark (`final/day23.py`)

One end-to-end run of the finished stack (Day 21's Compose: gateway with `little` admission control + vLLM + Prometheus + Grafana), four workloads, the numbers that go in the README and on the resume. Plus the month in one table and the architecture diagram (top-level `README.md`). _Setup, run, README, diagram and month table: Claude, at your request. Yours: the predictions below._

| # | Workload | Path |
|---|---|---|
| 1 | **Capacity**: 64 users, closed loop | through the gateway |
| 2 | **Steady**: open loop (Poisson) at 0.6 C for 60 s | through the gateway |
| 3 | **Spike**: 0.6 C → 1.6 C for 40 s → 0.6 C | straight to vLLM (no admission control) |
| 4 | **Spike**: the same arrivals | through the gateway |

### Predictions (before looking at the results)
Setup facts: Day 21 in the same stack: C = 10.22 req/s, TPOT 16.0 ms at 1 user and 22.6 ms at 64; Day 20 spike: `none` goodput 1.93, `little` 6.66; a request is 64 prompt tokens + 256 output tokens.

1. **Capacity:** C ≈ ___ req/s; TTFT p50 ≈ ___ ms; TPOT p50 ≈ ___ ms. Why isn't TTFT ~26 ms like with 1 user?
2. **Queueing, steady 0.6 C (≈ 6.1 req/s):** how many requests are inside vLLM at once, on average? (Little's law: L = λ × W, W ≈ 256 × TPOT at that load.) Any rejections? TTFT p50 ≈ ___ ms.
3. **Spike straight to vLLM:** goodput ≈ ___ req/s, TTFT max ≈ ___ s. (vLLM queues internally instead of in the gateway: same or different from Day 20's `none`?)
4. **Spike through the gateway:** goodput ≈ ___ req/s, rejected ≈ ___ %.
5. **The one-line headline:** "the gateway gives ___× the goodput of vLLM alone under a 1.6× spike, by rejecting ___% of requests."

**Your answers (by voice):**
1. With 64 users everything takes longer (26 → ~40, units mixed up: 1-user TTFT is 26 *ms*); TPOT higher; throughput higher. TTFT is slower because all 64 prefills happen together, more compute.
2. Assumed TPOT 5 ms → time per request 256 × 5 = 1.28 s → L = 6.1 × 1.28 ≈ 7.8 requests inside vLLM.
3. Straight to vLLM there is no admission control: queueing happens only in the gateway, so it's the same as Day 20's `none`.
4. Through the gateway it depends on the policy; goodput and rejections follow from it.
5. The gateway gives ~1.5× the goodput by rejecting at least 25%.

### Predictions vs actual
| # | Predicted | Actual | |
|---|---|---|---|
| 1 | TTFT up, TPOT up, throughput up | **C = 10.19 req/s** (same as Day 21's 10.22: a 64-user capacity is a ceiling, not "higher"); TTFT p50 **517 ms** (20× the 1-user 26 ms); TPOT **22.5 ms** (1.4× the 16 ms) | ½: directions right, no numbers |
| 2 | L = 6.1 × 1.28 s ≈ 7.8 | TPOT at this load **21.1 ms**, not 5 → W = 0.08 + 255 × 0.0211 ≈ **5.5 s** → L = 6.05 × 5.5 ≈ **33 inside vLLM**; 0 rejected; TTFT p50 **76 ms** | ½: the method was exactly right, the input wasn't (5 ms is GPT-2 in our Week 1 engine; Qwen-1.5B's decode floor is 16 ms) |
| 3 | same as `none` | goodput **1.93** (Day 20 `none`: 1.93), TTFT p50 14.5 s, max **27.8 s** (Day 20: 27.2) | ✅ 1 |
| 4 | depends on the policy (it was `little`) | goodput **6.54**, **25%** rejected, TTFT p50 **103 ms** | ¼ |
| 5 | ~1.5× by rejecting ≥25% | **3.4×** (6.54 / 1.93) by rejecting **25%** | ½: the 25% was right |

**Score: ~2.75/5.** Queueing (Q2): the Little's-law method is now right; the miss was the time per token. Anchor it: Qwen-1.5B never decodes faster than ~16 ms per token on this GPU (bytes per step ÷ bandwidth, Day 9).

### Results
Qwen2.5-1.5B bf16, vLLM 0.34 + gateway (`little`, 1.5 s budget) in Docker Compose, 64-token prompt → 256 tokens, SLO TTFT ≤ 2 s, TPOT ≤ 50 ms.

| Workload | Sent | Rejected | Met the SLO | Goodput | TTFT p50 / p99 / max | TPOT p50 |
|---|---|---|---|---|---|---|
| Capacity: 64 users, closed loop | 192 | 0 | 100% | **10.19 req/s** | 517 / 802 / 802 ms | 22.5 ms |
| Steady: 6.1 req/s for 60 s | 363 | 0 | 100% | **6.05** | 76 / 113 / 130 ms | 21.1 ms |
| Spike 1.6 C, straight to vLLM | 1,031 | 0 | 19% | **1.93** | 14.5 / 27.5 / 27.8 s | 26.0 ms |
| Spike 1.6 C, through the gateway | 1,031 | 255 (25%) | 63% | **6.54** | 0.10 / 3.4 / 3.6 s | 24.4 ms |

0 failed requests in all four. Chart: [`../final/day23.png`](../final/day23.png).

### Notes
- **Little's law checks out everywhere.** Capacity: 10.19 req/s × 6.25 s per request = 63.7 ≈ the 64 users. Steady: 6.05 × 5.5 s ≈ 33 requests inside vLLM, and none waiting, so TTFT is just one prefill plus a step (76 ms).
- **Why TTFT is 517 ms at 64 users (your Q1):** a request's time is TTFT + 255 × TPOT = 0.52 + 5.74 = 6.25 s, so TTFT is only 8% of it. Your idea is part of it: closed-loop users started together, so they finish and come back in clumps, and each clump's prefills share steps with ~63 running decodes. The run didn't record a breakdown, so the exact split isn't measured.
- **Day 20 reproduced end to end, in containers.** Straight to vLLM: 1.93 req/s goodput, exactly Day 20's `none`; through the gateway: 6.54 vs Day 20's 6.66 (Day 21 in Compose: 6.56). The number is stable across 3 runs and 2 deployments.
- **Where the gateway's p99 (3.4 s) comes from.** 122 of the 776 served missed the 2 s TTFT, all of them during the spike (seconds 20–60), spread through it, none outside. The admission test is an *average* estimate (queue ÷ finish rate ≤ 1.5 s), and Poisson bursts push some admitted requests past 2 s anyway. A lower budget (e.g. 1 s) should trade more rejections for fewer misses (not measured). Median TTFT stays 103 ms.
- The run was done on a warm stack (`--warm`, after a first attempt was killed by the low-memory reaper), so cold start comes from Day 21: 67 s.

### What I learned
_(pending: by voice)_

---

## Day 24: README, resume bullets, final quiz

_README, diagram, resume bullets and talk track: Claude, at your request (below and in the top-level `README.md`). Yours: the quiz._

### Resume bullets (Claude's draft: edit into your own words)
Project line: **LLM Serving Lab**: production-style LLM inference stack on a single 8 GB GPU (vLLM, SGLang, Triton, FastAPI, Docker Compose, Helm, Prometheus/Grafana). github.com/lavina98/llm-serving-lab

- Built an LLM serving engine from scratch (naive → static → continuous batching with batched prefill) and a load generator measuring TTFT/TPOT/p99 and goodput; continuous batching raised throughput **10×** over naive serving and met the latency SLO for **100%** of mixed-size requests (vs 33% with static batching).
- Benchmarked and tuned **vLLM** on Qwen2.5-1.5B: sized the KV cache from first principles (predicted 10.7 concurrent requests, measured 10.9), and quantified each lever: KV capacity **2.9×** req/s, chunked prefill ITL p99 **349 → 109 ms**, prefix caching **3.3×** req/s; compared **SGLang** (within 2%) and **NVIDIA Triton** dynamic batching (**2.3×** on an embedding model).
- Fit a **7B model on an 8 GB GPU** with AWQ int4 (5.3 GiB weights, KV budget set by hand after the default config left 0 blocks); +18 points on GSM8K over the 1.5B model, with 95% confidence intervals to separate real gains from noise.
- Designed an **LLM gateway with Little's-law admission control** (estimated wait = queue ÷ live finish rate): under a 1.6× capacity spike it delivered **3.4× the goodput** of vLLM alone and cut median TTFT from **14.5 s to 0.10 s** by rejecting 25% of requests in ~1 ms with `429 Retry-After` (reproduced in 3 runs).
- Shipped the stack as **Docker Compose** and a **Helm chart** (GPU scheduling, startup/readiness/liveness probes, HPA on a custom Prometheus metric) with **Prometheus/Grafana** alerting; ran a crash drill (recovery in 49 s, every lost request accounted for by Little's law) and showed in simulation that a default Kubernetes rolling update deadlocks on single-GPU nodes.

### 2-minute talk track (for "tell me about a project")
1. **What** (15 s): "I built a production-style LLM serving stack on a laptop GPU, one layer at a time, and benchmarked every layer: I predicted each result first, then measured it."
2. **Engine** (25 s): "I started by writing my own engine: naive, then static, then continuous batching. Decode is memory-bound, so batching is nearly free: 10× throughput. That's why vLLM exists, and then I measured what vLLM adds: CUDA graphs, PagedAttention, chunked prefill, prefix caching, each with its number."
3. **Sizing** (20 s): "I learned to size a deployment from first principles: KV bytes per token, how many requests fit, the decode floor from memory bandwidth, and Little's law for capacity and queueing. On a 7B I found vLLM's default left zero KV blocks on 8 GB and had to set the budget by hand."
4. **The gateway** (35 s): "The most interesting part was overload. vLLM queues everything, so in a spike everyone waits 20+ seconds. I built a gateway that estimates each newcomer's wait with Little's law, queue over live finish rate, and rejects early if it would miss the SLO. Same spike: 3.4× more requests served within the SLO, median TTFT from 14 s to about 100 ms. A fixed queue cap did much worse, because a limit in requests isn't a limit in seconds."
5. **Production** (20 s): "Then Compose and Helm, with Prometheus alerts. A crash drill showed the gateway counted failures as finishes and kept admitting into a dead server, so the fix is a circuit breaker. And on GPUs, Kubernetes defaults assume spare capacity: a default rolling update deadlocks on a one-GPU node."
6. **Takeaway** (5 s): "Admission control handles bursts, autoscaling handles trends, and Little's law explains both."

### Final quiz (all 4 weeks; 6 of 10 are queueing)
Answer by voice, with numbers. Each question is worth 1.

1. **(Week 1)** Static → continuous batching gave 1.7× req/s on mixed sizes but was slightly *slower* on uniform 256 → 64 traffic. Why both?
2. **(Week 2)** Qwen2.5-1.5B: 28 layers, 2 KV heads, head dim 128, bf16. KV bytes per token? With 4 GiB free for KV and requests of 512 + 256 tokens, how many run at once?
3. **(Week 2, queueing)** 64 closed-loop users, 16 slots, each request takes 6 s. How long does a request wait for a slot? What's the throughput?
4. **(Week 3)** int4 made TPOT 2.35× faster at 1 user but only 1.22× at 64 users. Why the difference?
5. **(Week 3, queueing)** Triton served 1,350 req/s to 64 closed-loop clients. Average latency? Can any batching knob get p99 to 20 ms? What would?
6. **(Week 4, queueing)** Capacity 10 req/s; arrivals jump to 15 req/s for 30 s, then drop to 6 req/s. Queue at the end of the jump? Wait for the last one in line? Time to drain?
7. **(Week 4, queueing)** The gateway's `little` policy with a 2 s budget and capacity 10 req/s: how long does the queue get? At 15 req/s arriving, what fraction is rejected? Why is that better than a fixed cap of 64?
8. **(Week 4, queueing)** 8 req/s, each request takes 5 s, vLLM is down for 40 s. How many requests fail? With a circuit breaker, which of them still fail, and what changes for the rest?
9. **(Week 4)** Why doesn't autoscaling help with a 40 s spike on this stack, and what does? When *is* autoscaling worth it?
10. **(Week 4)** A default Kubernetes rolling update of a 1-replica vLLM on a 1-GPU node: what happens? Give two fixes and their costs.

### Quiz: your answers (by voice) and scores
| # | Your answer | Correct answer | Score |
|---|---|---|---|
| 1 | Mixed: short ones leave, newcomers join, nobody waits for the longest. Uniform: static wastes nothing; continuous pauses decodes for each newcomer's prefill | ✅ (+ per-step bookkeeping) | 1 |
| 2 | 2 × 28 × 128 × 2 = 14,336 B; 768 tokens → ~10.5 MB; ~390 requests | Missed the **2 KV heads**: 2 × 28 × 2 × 128 × 2 = **28,672 B**; 768 × 28 KB ≈ 21 MiB; 4 GiB ÷ 21 MiB ≈ **195** | ½ |
| 3 | Waves wait 0 / 6 / 12 / 18 s, average ~9 s; throughput "~7" | That's only the first minute. Steady state: X = slots ÷ service = 16 ÷ 6 = **2.67 req/s**; loop = 64 ÷ 2.67 = 24 s → wait = 24 − 6 = **18 s** (= 6 × (64/16 − 1)) | ¼ |
| 4 | More KV read with more users; weights must be expanded (dequantized) | Plus the frame: 1 user is **memory-bound** (fewer weight bytes → 2.35×); 64 users is **compute-bound**, KV reads aren't shrunk, dequant adds compute → 1.22× | ½ |
| 5 | 64 ÷ 1,350 = 47 ms ✅; more batching gets p99 to 20 ms | No knob can: the *average* is 47 ms and batching already maxed throughput (compute-bound). Fix: less work per request (pad to ~30 real tokens, not 128 → ~13 ms), fewer clients or more GPUs | ½ |
| 6 | Queue 150 ✅; last waits 15 s, then changed to 37 s; drain 150 ÷ 4 ≈ 37 s ✅ | The last one's wait is **15 s** (150 ahead ÷ 10 per second; newcomers queue *behind* them). 37 s is when the whole line is empty | ¾ |
| 7 | Queue max 20 ✅ ("per second": it's requests); rest: asked for the concept | Full queue → only as many get in as finish (10/s) → rejected (15 − 10) ÷ 15 = **33%**. A fixed cap of 64 rejects the **same 33%** in a long overload, but its admitted wait is 6.4 s (all late); `little` admits only those who'll wait ≤ 2 s. Rejected fraction is set by arrivals; the limit sets the wait | ¼ |
| 8 | 8 × 40 = 320 fail; with a breaker the queued ones fail, new ones are rejected without reaching vLLM | Plus **in flight**: 8 × 5 = 40 → **360**. With a breaker the 40 in flight still fail; the 320 still aren't served, but get **503 + Retry-After in ~1 ms** instead of hanging, the dead server isn't hammered, clients retry with backoff + jitter after recovery, and failures don't inflate the gateway's finish rate | ½ |
| 9 | A pod takes time to scale and become ready; the spike is over by then; worth it for longer spikes or faster detection | ✅ ~67 s to serve (+ minutes for a 25.7 GB image pull) vs a 40 s spike. Missing: **admission control** handles the burst; autoscaling is for sustained trends (minutes–hours), and costs GPU-minutes | ¾ |
| 10 | Without surge, the running requests go down; fix: maxSurge = 1, cost one more GPU | The **default already is** maxSurge 1 / maxUnavailable 0: the new pod stays Pending (no free GPU) and the rollout is **stuck forever**, old pod keeps serving. Fixes: `Recreate` (or unavailable 1, surge 0): ~65–90 s down, ~350–480 requests lost at 5 req/s; or a spare GPU so surge works: pay for an idle GPU; blue-green: a full second set during the switch | ½ |

**Score: 5.5/10. Queueing (Q3, 5, 6, 7, 8): 2.25/5.** Earlier quizzes: Week 1 6.75, Week 2 4.5, Week 3 4.25 (all with queueing as the weakest part). What improved: Little's law is now applied without prompting (Q5, Q6, Day 23 Q2). Still to drill: (1) in a closed loop the **slots** set the throughput; (2) one person's wait = what's **ahead** of them ÷ finish rate, not the whole line; (3) in overload, **what gets rejected is set by arrivals**, the limit only sets the wait; (4) count what's **in flight**, not only what arrives.
