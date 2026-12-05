# LLM Serving Lab

A production-style LLM inference stack built step by step on one 8 GB GPU, with a benchmark for each step: latency (TTFT, TPOT, p99), throughput, concurrency and GPU utilization.

It continues [ml-fundamentals](https://github.com/lavina98/ml-fundamentals), which measured a single model: the KV cache, bf16 and the latency/throughput knee. This repo is about **serving many users at once**.

## Plan (4 weeks)

| Week | Focus | Status |
|---|---|---|
| 1 | [Build a tiny serving engine](engine/): load generator, naive server → static batching → continuous batching, on GPT-2 ([results](engine/README.md)) | ✅ |
| 2 | [vLLM](vllm/): vs our engine, KV cache math, CUDA graphs and scheduler knobs, chunked prefill, prefix caching, Prometheus + Grafana alerts, on Qwen2.5-1.5B ([results](vllm/README.md)) | ✅ |
| 3 | Quantization (AWQ/GPTQ int4) and NVIDIA Triton (dynamic batching, vLLM backend) | |
| 4 | Production-style: gateway with admission control, Docker Compose stack, Helm chart, architecture diagram, final benchmarks | |

## Layout

```
engine/      Week 1: my own serving engine (request anatomy, naive / static / continuous batching)
vllm/        Week 2: vLLM experiments (Days 8-12) + observability/ (Prometheus + Grafana stack)
loadgen/     load generator used by every benchmark (closed / open loop, TTFT / TPOT / ITL percentiles, goodput) + mock server
```

## Setup

Hardware: NVIDIA RTX 3050 (8 GB), Windows 11 + WSL2 (Ubuntu) + Docker Desktop, Python 3.10, PyTorch 2.6 (CUDA 12.6).
Week 1 runs on Windows Python. vLLM and Triton (weeks 2–4) run in WSL2/Docker. Model weights live in the Hugging Face cache, outside this repo.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```
