# LLM Serving Lab

A production-style LLM inference stack built step by step on one 8 GB GPU, with a benchmark for each step: latency (TTFT, TPOT, p99), throughput, concurrency and GPU utilization.

It continues [ml-fundamentals](https://github.com/lavina98/ml-fundamentals), which measured a single model: the KV cache, bf16 and the latency/throughput knee. This repo is about **serving many users at once**.

## Plan (4 weeks)

| Week | Focus | Status |
|---|---|---|
| 1 | [Build a tiny serving engine](engine/): load generator, naive server → static batching → continuous batching, on GPT-2 ([results](engine/README.md)) | ✅ |
| 2 | [vLLM](vllm/): vs our engine, KV cache math, CUDA graphs and scheduler knobs, chunked prefill, prefix caching, Prometheus + Grafana alerts, on Qwen2.5-1.5B ([results](vllm/README.md)) | ✅ |
| 3 | [Quantization](quant/): bf16 vs AWQ/GPTQ int4 on Qwen2.5-1.5B, Qwen2.5-7B-AWQ on 8 GB; SGLang vs vLLM (RadixAttention); NVIDIA Triton (dynamic batching on an encoder, [Triton results](triton/README.md)) ([results](quant/README.md)) | ✅ |
| 4 | [Production-style](gateway/): gateway with admission control, Docker Compose stack, Helm chart, architecture diagram, final benchmarks | in progress |

## Layout

```
engine/      Week 1: my own serving engine (request anatomy, naive / static / continuous batching)
vllm/        Week 2: vLLM experiments (Days 8-12) + observability/ (Prometheus + Grafana stack)
quant/       Week 3: int4 quantization (Days 14-15), SGLang vs vLLM (Day 16)
triton/      Week 3: NVIDIA Triton, dynamic batching and its knobs on an embedding model (Days 17-18)
gateway/     Week 4: LLM gateway with admission control (Day 20) and its Dockerfile
stack/       Week 4: Docker Compose stack - gateway + vLLM + Prometheus + Grafana, alerts, crash drill (Day 21)
deploy/      Week 4: Helm chart (probes, rollout strategy, HPA on the gateway's wait), validated and simulated (Day 22)
loadgen/     load generator used by every benchmark (closed / open loop, TTFT / TPOT / ITL percentiles, goodput) + mock server
```

Revision sheet for Weeks 1-3 (every formula with a measured number): [`REVISION.md`](REVISION.md).

## Setup

Hardware: NVIDIA RTX 3050 (8 GB), Windows 11 + WSL2 (Ubuntu) + Docker Desktop, Python 3.10, PyTorch 2.6 (CUDA 12.6).
Week 1 runs on Windows Python. vLLM and Triton (weeks 2–4) run in WSL2/Docker. Model weights live in the Hugging Face cache, outside this repo.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```
