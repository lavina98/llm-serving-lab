# LLM Serving Lab

A production-style LLM inference stack built step by step on **one 8 GB laptop GPU** (RTX 3050), with a benchmark, a prediction and a post-mortem for every step: my own serving engine, vLLM and its knobs, int4 quantization, SGLang, NVIDIA Triton, and finally a gateway with admission control, a Docker Compose stack, a Helm chart and an end-to-end benchmark.

It continues [ml-fundamentals](https://github.com/lavina98/ml-fundamentals), which measured a single model: the KV cache, bf16 and the latency/throughput knee. This repo is about **serving many users at once**.

## The finished stack

```mermaid
flowchart LR
    C["Clients<br/>OpenAI /v1/completions<br/>(SSE streaming)"] -->|":9000"| A

    subgraph GW["Gateway (FastAPI + httpx, 154 MB image) · +0.4 ms"]
        A{"admit?<br/>queue ÷ finish rate ≤ 1.5 s<br/>(Little's law, measured live)"}
        Q[("queue")]
        S["64-slot cap<br/>= vLLM max-num-seqs"]
        A -->|yes| Q --> S
    end

    A -.->|"no: 429 + Retry-After in ~1 ms"| C
    S -->|":8000, stream"| V["vLLM 0.34 · Qwen2.5-1.5B bf16<br/>continuous batching · PagedAttention<br/>RTX 3050 8 GB · 10.2 req/s"]
    V -.->|tokens| C

    P["Prometheus<br/>scrape + rules every 1 s"] -->|/metrics| GW
    P -->|/metrics| V
    P --> AL["Alerts: VLLMDown · GatewayDown · UpstreamErrors<br/>GatewayShedding (429 ratio) · GatewayWaitHigh"]
    G["Grafana dashboard"] --> P
```

Runs as **Docker Compose** ([`stack/`](stack/): one command, healthchecks, start order, restart on crash) and as a **Helm chart** ([`deploy/llm-stack/`](deploy/llm-stack/): Deployments, Services, GPU limits, startup / readiness / liveness probes, an HPA on the gateway's estimated wait).

**Under a traffic spike at 1.6× capacity, the gateway's Little's-law admission control gives 3.4× the goodput of vLLM alone (6.54 vs 1.93 req/s within the SLO) and cuts median time-to-first-token from 14.5 s to 0.10 s, by rejecting 25% of requests in ~1 ms.**

## Final benchmark (Day 23)

The whole stack in Docker Compose, Qwen2.5-1.5B bf16, 64-token prompt → 256 tokens, SLO TTFT ≤ 2 s and TPOT ≤ 50 ms ([`final/`](final/)):

| Workload | Rejected | Met the SLO | Goodput | TTFT p50 / p99 | TPOT p50 |
|---|---|---|---|---|---|
| Capacity: 64 users, closed loop | 0 | 100% | **10.19 req/s** | 517 / 802 ms | 22.5 ms |
| Normal day: 6.1 req/s (0.6 × capacity) | 0 | 100% | 6.05 req/s | **76** / 113 ms | 21.1 ms |
| Spike: 16.3 req/s for 40 s, straight to vLLM | 0 | 19% | 1.93 req/s | 14.5 s / 27.5 s | 26.0 ms |
| The same spike, through the gateway | 25% | 63% | **6.54 req/s** | **0.10 s** / 3.4 s | 24.4 ms |

![Day 23 benchmark](final/day23.png)

## What each layer was worth

Every number below was predicted first, then measured on the same laptop with the same [load generator](loadgen/).

| Week | Layer | Change | Measured |
|---|---|---|---|
| 1 | Batching (my engine, GPT-2, 16 users) | naive → static | **2.0 → 23.2 req/s** (10×): decode is launch-bound, a batch is nearly free |
| 1 | | static → continuous (mixed sizes) | 4.0 → **7.0 req/s**, SLO met 33% → **100%** |
| 2 | Engine | my engine → vLLM (GPT-2, 128 users) | 553 → **5,698 tok/s** (10×): CUDA graphs + PagedAttention + chunked prefill |
| 2 | KV cache (Qwen2.5-1.5B, 64 users) | 8K → 72K tokens | running 10.9 → 55, **1.79 → 5.23 req/s**, TTFT p50 26 s → 1.4 s |
| 2 | Chunked prefill | 2,048 → 512 tokens per step | ITL p99 **349 → 109 ms** |
| 2 | Prefix caching | 1,536 of 1,600 tokens shared | **2.80 → 9.31 req/s**, TTFT 1,042 → 242 ms |
| 3 | int4 (AWQ) | bf16 → int4 | weights 2.98 → **1.10 GiB**; TPOT 16.0 → **6.8 ms** at 1 user, only 1.22× at 64 |
| 3 | Bigger model | 1.5B bf16 → **7B-AWQ on 8 GB** | GSM8K 71% → **89%**, at 2.8 vs 10.2 req/s |
| 3 | SGLang vs vLLM | same KV, same slots | within **2%**; prefix cache off: 2.5× fewer chat turns/s |
| 3 | Triton (MiniLM embeddings) | no batching → dynamic batching | 582 → **1,348 req/s** at 64 clients (compute-bound: 2.4×, not 45×) |
| 4 | Admission control | none → Little's-law wait estimate | goodput **1.93 → 6.54 req/s**, TTFT p50 14.5 s → **0.10 s** (3 runs: 6.66, 6.56, 6.54) |
| 4 | Containers | Windows process → Compose | gateway hop 47 ms → **0.4 ms**; GPU path unchanged (TPOT 16.0 ms) |
| 4 | Failure | engine SIGKILLed at 5 req/s | healthy in **49 s**; 257 lost = 21 in flight + 235 during the outage (Little's law, exact) |
| 4 | Kubernetes (simulated) | HPA on the gateway's wait, 5-min spike | rejections 21% → **6%**; a 40 s spike: no gain (a pod needs 67 s) |

## The formulas that held

```
KV bytes per token  = 2 × layers × kv_heads × head_dim × bytes      Qwen2.5-1.5B: 28,672 B
max running         = KV tokens / (prompt + output)                  8,192 / 768 = 10.7    measured 10.9
decode step floor   = bytes read per step / bandwidth                16 ms                 measured 16.0
Little's law        = in system = throughput × time in system        10.19 req/s × 6.25 s = 63.7   (64 users)
wait in a queue     = queue / finish rate                            250 / 9.7 = 26 s      measured 27 s
overload queue      = (arrival − capacity) × seconds                 6.3 × 40 = 250        measured 265
lost in an outage   = rate × request time + rate × outage            23 + 235              measured 21 + 235
```
More, each with its measurement: [`REVISION.md`](REVISION.md).

## Plan (4 weeks)

| Week | Focus | Results |
|---|---|---|
| 1 | [Build a tiny serving engine](engine/): load generator, naive server → static batching → continuous batching, on GPT-2 | [engine/README.md](engine/README.md) |
| 2 | [vLLM](vllm/): vs our engine, KV cache math, CUDA graphs and scheduler knobs, chunked prefill, prefix caching, Prometheus + Grafana alerts, on Qwen2.5-1.5B | [vllm/README.md](vllm/README.md) |
| 3 | [Quantization](quant/): bf16 vs AWQ/GPTQ int4, Qwen2.5-7B-AWQ on 8 GB; SGLang vs vLLM; [NVIDIA Triton](triton/) dynamic batching on an encoder | [quant/README.md](quant/README.md), [triton/README.md](triton/README.md) |
| 4 | [Production-style](gateway/): gateway with admission control, Docker Compose stack, Helm chart, end-to-end benchmark | [gateway/README.md](gateway/README.md) |

Every day has predictions vs actual, results, notes and Q&A in the week's `NOTES.md`.

## Layout

```
engine/      Week 1: my own serving engine (request anatomy, naive / static / continuous batching)
vllm/        Week 2: vLLM experiments (Days 8-12) + observability/ (Prometheus + Grafana stack)
quant/       Week 3: int4 quantization (Days 14-15), SGLang vs vLLM (Day 16)
triton/      Week 3: NVIDIA Triton, dynamic batching and its knobs on an embedding model (Days 17-18)
gateway/     Week 4: LLM gateway with admission control (Day 20) and its Dockerfile
stack/       Week 4: Docker Compose stack - gateway + vLLM + Prometheus + Grafana, alerts, crash drill (Day 21)
deploy/      Week 4: Helm chart (probes, rollout strategy, HPA on the gateway's wait), validated and simulated (Day 22)
final/       Week 4: end-to-end benchmark of the finished stack (Day 23)
loadgen/     load generator used by every benchmark (closed / open loop, TTFT / TPOT / ITL percentiles, goodput) + mock server
```

## Setup

Hardware: NVIDIA RTX 3050 laptop GPU (8 GB), Windows 11 + WSL2 (Ubuntu) + Docker Desktop, Python 3.10, PyTorch 2.6 (CUDA 12.6).
Week 1 runs on Windows Python. vLLM, SGLang and Triton run in WSL2 or Docker; Week 4's stack runs in Docker Compose (images: `vllm/vllm-openai:v0.34.0`, the gateway's own). Model weights live outside this repo (`~/models` in WSL).

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```
