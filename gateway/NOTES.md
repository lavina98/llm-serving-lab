# Week 4: a production-style serving stack

Weeks 1–3 measured engines. Week 4 builds what sits **around** an engine in production, and measures that too:
1. **A gateway with admission control**: the queue moves out of vLLM into a place you can see, and requests that can't meet the SLO get a fast "no" (HTTP 429) instead of a slow failure. This is quiz Q10, in code.
2. **A Docker Compose stack**: gateway + vLLM + Prometheus + Grafana (from `vllm/observability/`), one command to start.
3. **Helm manifests**: the same stack as Kubernetes objects (lint and template only; no cluster on this laptop).
4. **Final benchmark, architecture diagram, README, resume bullets.**

Same laptop (RTX 3050 8 GB), same load generator, Qwen2.5-1.5B-Instruct bf16 on vLLM.

| Day | Topic | Status |
|---|---|---|
| 20 | Gateway: 64-slot cap, three admission policies (none / fixed / Little's law) under a traffic spike | |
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
2. **Queueing, `none`:** the spike sends 1.6 C for 40 s. Queue length at the end of the spike ≈ ___ (use C ≈ 10, then think about the open-loop capacity). How long after the spike until the queue is empty (arrivals drop to 0.6 C)? Worst TTFT ≈ ___ s. Roughly what % of **all** requests meet the 2 s SLO?
3. **`fixed` (64 waiting):** what TTFT does a request at the back of a full queue see? So, of the requests it admits during the spike, how many meet the SLO? Rejected ≈ ___ %.
4. **`little` (budget 1.5 s):** the queue should hover around ___ requests. During the spike, what fraction of arrivals must be rejected so the rest flow at capacity? (excess ÷ arrival rate.) Over all 100 s, rejected ≈ ___ %.
5. **Which policy has the highest goodput, and by how much?** Then: rejecting looks like "losing" requests. Why isn't it, for the user and for the server? What does a client have to do when it gets a 429 (and what goes wrong if every client retries immediately)?
