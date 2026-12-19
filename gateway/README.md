# Week 4: a production-style stack around the engine

Weeks 1–3 measured engines. Week 4 builds what sits **around** an engine in production, and measures that too: a gateway that decides who gets served, the whole stack as one Compose file, the same stack as a Helm chart, and an end-to-end benchmark. Same laptop (RTX 3050 8 GB, WSL2 + Docker Desktop), **Qwen2.5-1.5B-Instruct** bf16 on **vLLM 0.34**, 64-token prompt → 256 tokens, SLO **TTFT ≤ 2 s, TPOT ≤ 50 ms**.

| Day | What | Where |
|---|---|---|
| 20 | Gateway: 64-slot cap + three admission policies (none / fixed queue cap / Little's-law wait) under a 1.6× capacity spike | [`gateway.py`](gateway.py), [`day20.py`](day20.py) |
| 21 | Docker Compose stack: gateway + vLLM + Prometheus + Grafana; alerts; a crash drill | [`../stack/`](../stack/) |
| 22 | Helm chart: probes, rollout strategy, HPA on the gateway's wait; lint + kubeconform + simulation | [`../deploy/`](../deploy/) |
| 23 | Final end-to-end benchmark of the finished stack | [`../final/`](../final/) |

Predictions vs actual and Q&A for every day: [`NOTES.md`](NOTES.md).

## Headline results

**Admission control under a spike (Day 20)**: 0.6 C → **1.6 C for 40 s** → 0.6 C, capacity C = 10.2 req/s, the same 1,031 arrivals for each policy

| Policy | Rejected (429) | Met the SLO | Goodput | TTFT p50 / max | Max queue | Recovery |
|---|---|---|---|---|---|---|
| none (= vLLM alone) | 0% | 19% | 1.93 req/s | 14.3 s / 27.2 s | 265 | 53 s |
| fixed: reject at 64 waiting | 20% | 33% | 3.42 req/s | 3.6 s / 7.4 s | 64 | 18 s |
| **little: reject if queue ÷ finish rate > 1.5 s** | 25% | **65%** | **6.66 req/s** | **0.16 s** / 3.6 s | 18 | **1 s** |

**The stack in containers (Day 21)**

| | Day 20 (WSL vLLM + Windows gateway) | Day 21 (Docker Compose) |
|---|---|---|
| TTFT via gateway, 1 user | 73.1 ms | **26.7 ms** (the gateway itself: 0.4 ms) |
| TPOT / capacity | 16.1 ms / 10.21 req/s | 16.0 ms / 10.22 req/s |
| Cold start | – | 67 s to a healthy stack (vLLM 62 s) |
| Crash (engine SIGKILLed at 5.1 req/s) | – | healthy again in 49 s; 257 failed = 21 in flight + 235 arrived during the outage |

**What the Helm chart's settings would do (Day 22, simulated with Day 21's numbers)**

| Setting | Outcome |
|---|---|
| Default RollingUpdate (surge 1, unavailable 0) on a 1-GPU node | **stuck**: the new pod can't get a GPU, the new version never runs |
| `Recreate` | ~65–90 s down, ~350–480 requests lost at 5 req/s |
| HPA on the gateway's wait, target 0.5 s, 5-min spike at 1.6 C | rejections 21% → **6%**; 40 s spike: **no gain** (a pod takes 67 s to serve), 2.4× the GPU-minutes |
| Same HPA when the node must pull the 25.7 GB image first | no gain even for the 5-min spike |

**The finished stack, end to end (Day 23)**: Compose, gateway `little`, 0 failed requests in every run

| Workload | Rejected | Met the SLO | Goodput | TTFT p50 / p99 | TPOT p50 |
|---|---|---|---|---|---|
| Capacity: 64 users, closed loop | 0 | 100% | **10.19 req/s** | 517 / 802 ms | 22.5 ms |
| Normal day: 6.1 req/s (0.6 C), Poisson | 0 | 100% | 6.05 req/s | **76** / 113 ms | 21.1 ms |
| Spike 1.6 C, straight to vLLM | 0 | 19% | 1.93 req/s | 14.5 s / 27.5 s | 26.0 ms |
| Spike 1.6 C, through the gateway | 25% | 63% | **6.54 req/s (3.4×)** | **0.10 s** / 3.4 s | 24.4 ms |

![Day 23 benchmark](../final/day23.png)

## What the week showed

- **Reject early, in seconds, not in requests.** A queue cap of 64 is 64 ÷ 10.2 ≈ 6.3 s of waiting, so `fixed` admitted people who were going to miss the SLO anyway. The Little's-law policy rejected only 45 more requests than `fixed` and served **324 more** within the SLO. It needs no capacity number: it measures the finish rate live, so it adapts if the GPU, the model or the output length changes. The result held in three runs and two deployments (6.66, 6.56, 6.54 req/s).
- **With admission control, the queue looks healthy during an overload.** It never passed 18. Alert on what the gateway *does* (the reject ratio), not on the queue it protects. Every alert lags: queue fill + `rate()` window + `for:` = 17 s here.
- **Measure overhead on the platform you deploy to.** Day 20's +47 ms gateway hop was the Windows network stack; the same code in a Linux container added 0.4 ms. Containers cost nothing on the GPU path.
- **Failures must not count as finishes.** In the crash drill every error looked like a finished request, the finish rate doubled, and the gateway admitted 257 requests into a dead server. A circuit breaker (fail fast with 503 + `Retry-After` while the upstream is down) is the fix.
- **Little's law explains outages too.** Lost in a crash = in flight (rate × request time ≈ 23) + rate × outage (5.1 × 46 ≈ 235): it matched to the request. And at a normal 6 req/s, 6.05 × 5.5 s ≈ 33 requests are inside vLLM at any moment, none waiting.
- **On GPUs, Kubernetes defaults assume capacity you don't have.** A rolling update needs a spare GPU; probe periods add straight to every start (60 s ready became 90 s serving); an HPA target must be reachable (the gateway caps the wait at 1.5 s, so a 15 s target never fires). And autoscaling is for **trends**: a pod takes ~67 s to serve, longer than a burst. **Bursts are admission control's job.**

## Run

```bash
cd gateway && python day20.py     # ~12 min: vLLM in WSL, gateway on Windows
cd stack   && python day21.py     # ~15 min: the Compose stack (Docker Desktop with GPU); `python day21.py --down` to stop
cd deploy  && python day22.py     # ~1 min: helm lint / template + kubeconform (in Docker), then the simulations
cd final   && python day23.py     # ~10 min: the end-to-end benchmark (`--warm` reuses a running stack, `--chart` redraws)
```
