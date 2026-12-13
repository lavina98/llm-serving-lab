# Week 3, Days 17–18: NVIDIA Triton and dynamic batching for an embedding model

Not every model is an LLM. Search, RAG and recommendations call an **embedding model** for every query: one request = one forward pass. **NVIDIA Triton Inference Server** (26.11, Docker) serves it here: **all-MiniLM-L6-v2** (22.7 M params, fp32) exported to ONNX with mean pooling built in, ONNX Runtime on the GPU (RTX 3050 laptop). Load: `perf_analyzer`, closed loop, one sentence (padded to 128 tokens) per request.

| Day | What | File |
|---|---|---|
| 17 | Cost of a batch; no batching vs dynamic batching at 1 → 64 clients; queue vs compute | `day17.py` |
| 18 | Knobs: 2 ms queue delay, preferred batch sizes, 2 instances on one GPU; which config meets an SLO | `day18.py` |

Model configs: [`model_repository/`](model_repository/) (one `config.pbtxt` per variant; the ONNX is rebuilt by `export_minilm.py`). Predictions vs actual and Q&A: [`../quant/NOTES.md`](../quant/NOTES.md) (Days 17–18).

## Headline results

**A batch of 64 costs 17.6× one sentence** (2.7 → 47 ms): this model at 128 tokens is **compute-bound**, so batching only removes fixed per-call overhead. Compare Qwen decode, where batch 64 cost 1.4× batch 1.

| clients | no batching req/s · p99 | dynamic batching req/s · p99 · avg batch |
|---|---|---|
| 1 | 493 · 3.1 ms | 512 · 2.9 ms · 1 |
| 16 | 574 · 40.5 ms | 1,055 · 20.7 ms · 8.4 |
| 64 | 582 · 134 ms | **1,348 · 86 ms · 54** |

**Knobs (Day 18)**
| Config | 1 client | 16 clients | 64 clients |
|---|---|---|---|
| dynamic batching, no delay | 512 req/s, p99 2.9 ms | 1,055, p99 20.7, batch 8.4 | 1,348, p99 86 |
| + 2 ms queue delay | **220**, p99 5.5 (every request waits 2 ms) | 1,039, **p99 16.3, batch 16** | 1,365, p99 84 |
| + 2 ms delay + preferred sizes 4…64 | 199, p99 5.6 | 1,018, p99 16.5, **batch 8** | 1,302, **p99 70**, batch 33 |
| 2 instances, batching | 520 | 1,129, p99 21.3 | 1,366 (+1%), batch 23 |
| 2 instances, no batching | 509 | 663 (**+15%**) | 602 |

## What the two days showed

- **Batching is worth what the per-item cost drops by.** Per sentence: 2.7 ms alone → 0.74 ms in a batch of 64, so the most batching can give is ~2.4×, and it did (500 → 1,200–1,350 req/s). For a memory-bound LLM decode the same idea gave ~45×.
- **Without a delay, Triton never waits.** It starts a batch the moment the GPU is free, with whatever is queued. Closed-loop clients then split into groups that take turns (16 clients → batches of 8), the same as Week 1's static server.
- **A queue delay trades the 1-client case for tail latency under load.** 2 ms made every lone request 2.4× slower, but at 16 clients it merged the two groups into batches of 16: same throughput (so, by Little's law, same average latency), **lower p99** (20.7 → 16.3 ms), because every request waits exactly one batch.
- **Preferred batch sizes cut the delay short.** With 8 as a preferred size the groups split again. Set them to the load you expect (e.g. `[16, 32, 64]`), not every power of 2.
- **A second instance on the same GPU doesn't add compute.** +15% without batching (it fills idle gaps between kernels), +1% with batching. Instances pay off with more GPUs or CPU-heavy backends.
- **Some SLOs no knob can meet.** p99 ≤ 20 ms at 64 clients: Little's law gives 64 / ~1,350 req/s ≈ 47 ms on average. The fix is less work per request: the sentences average 30 real tokens but are padded to 128, so padding to the real length is ~4× less compute (≈ 13 ms).

## Run

Docker Desktop with GPU support. Images: `nvcr.io/nvidia/tritonserver:26.11-py3` and `…-py3-sdk` (for `perf_analyzer`).
```bash
~/vllm-env/bin/python triton/export_minilm.py   # once, in WSL: writes model_repository/minilm/1/model.onnx
# copy model.onnx into each model_repository/*/1/ (gitignored, 90 MB each)
cd triton
python day17.py   # ~10 min
python day18.py   # ~12 min
```
