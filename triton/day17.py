"""Day 17: NVIDIA Triton - an embedding model (all-MiniLM-L6-v2, ONNX) without and with dynamic batching.

  check - your three functions below, against hand-worked cases
  A. The cost of a batch: the client sends batches of 1, 2, 4 ... 64 sentences (128 tokens each) to `minilm`,
     one at a time. Triton's statistics give the GPU time per batch: does 64 sentences cost 64x one sentence?
  B. perf_analyzer (Triton's load tester), closed loop, 1 / 2 / 4 ... 64 concurrent clients, each sending ONE
     sentence per request:
       minilm          - no dynamic batching: requests run one at a time, in order
       minilm_batched  - dynamic batching: whatever is queued when the GPU frees up runs as one batch
     Throughput, p50 / p99 latency, where the time goes (queue vs compute), and the batch size Triton formed
  C. Your predictions from A's cost curve vs B's measurements
  -> day17.png, results/day17.json, logs/day17_*

YOUR PART: avg_batch_size(), predict_nobatch(), predict_batched() below - marked TODO.

Run (Windows, from triton/):  python day17.py     (~10 min; Docker Desktop running, plugged in)
"""
import csv
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import httpx
import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).parent
ROOT = HERE.parent
RESULTS, LOGS = HERE / "results", HERE / "logs"
URL = "http://127.0.0.1:8000"

IMAGE, SDK = "nvcr.io/nvidia/tritonserver:26.11-py3", "nvcr.io/nvidia/tritonserver:26.11-py3-sdk"
_p = str(HERE.resolve())
WSL_HERE = f"/mnt/{_p[0].lower()}{_p[2:]}".replace("\\", "/")     # C:\x\triton -> /mnt/c/x/triton (for docker -v)
SEQ = 128                                   # every sentence padded to 128 tokens (fixed shape: simplest to batch)
BATCHES = (1, 2, 4, 8, 16, 32, 64)          # A: client-side batch sizes
USERS = (1, 2, 4, 8, 16, 32, 64)            # B: concurrent perf_analyzer clients
MAX_BATCH = 64                              # max_batch_size in both config.pbtxt
MODELS = ("minilm", "minilm_batched")


# ---------------------------------------------------------------- YOUR PART

def avg_batch_size(before: dict, after: dict) -> float:
    """TODO: the average batch size Triton actually ran, between two snapshots of its statistics.

      Triton counts, per model, since it started:
        inference_count  - sentences (rows) it has embedded
        execution_count  - times it ran the model on the GPU (one execution = one batch)
      Only what happened BETWEEN the snapshots counts. (0 executions -> return 0.0)

      Check: before {inference_count: 100, execution_count: 10}, after {420, 20} -> 320 / 10 = 32.0
    """
    count = after['inference_count'] - before['inference_count']
    executions = after['execution_count'] - before['execution_count']

    if executions == 0:          # Claude: no batches ran between the snapshots (the check tests this)
        return 0.0
    return count/executions


def predict_nobatch(users: int, t1_ms: float) -> tuple[float, float]:
    """TODO: NO dynamic batching. `users` clients in a closed loop, each always has one request (one sentence)
    in the system. The GPU runs ONE request at a time, and one takes t1_ms. Ignore network/client time.

      Return (throughput in requests/s, latency per request in ms).
      Hints: how many requests per second can one-at-a-time do? Then Little's law: users = throughput x latency.

      Check: (1, 4.0) -> (250.0, 4.0);  (16, 4.0) -> (250.0, 64.0)
    """
    throughput = 1000/t1_ms
    latency = users/throughput * 1000    # Claude: users/throughput is in seconds -> x1000 for ms

    return (throughput, latency)


def predict_batched(users: int, batch_ms: dict[int, float]) -> tuple[float, float]:
    """TODO: WITH dynamic batching. Same closed loop, but whenever the GPU frees up, Triton runs EVERYTHING that
    is waiting as one batch. Steady state: all `users` requests come back while a batch runs, so every batch has
    b = min(users, 64) requests. batch_ms[b] = how long a batch of b takes (from part A). users is always one of
    batch_ms's keys or > 64 (then batches of 64, and requests take turns: users / 64 batches per round).

      Return (throughput in requests/s, latency per request in ms).
      Hints: one batch finishes b requests in batch_ms[b]. Little's law again for the latency.

      Check: (16, {1: 4.0, 16: 10.0}) -> (1600.0, 10.0);  (1, {1: 4.0, 16: 10.0}) -> (250.0, 4.0)
    """
    # Claude (user's logic): biggest batch size we know that is <= users (64 when users > 64)
    b = max(k for k in batch_ms if k <= users)
    throughput = b / batch_ms[b] * 1000    # b requests finish every batch_ms[b] ms -> per second
    latency = users / throughput * 1000    # Little's law, in ms
    return (throughput, latency)


def check_mine() -> bool:
    try:
        a = avg_batch_size({"inference_count": 100, "execution_count": 10}, {"inference_count": 420, "execution_count": 20})
        z = avg_batch_size({"inference_count": 5, "execution_count": 5}, {"inference_count": 5, "execution_count": 5})
        n = (predict_nobatch(1, 4.0), predict_nobatch(16, 4.0))
        b = (predict_batched(16, {1: 4.0, 16: 10.0}), predict_batched(1, {1: 4.0, 16: 10.0}))
    except NotImplementedError as e:
        print(f"check:  ❌ TODO not done yet: {e}()")
        return False
    except Exception as e:
        print(f"check:  ❌ crashed: {e!r}")
        return False
    close = lambda x, y: all(abs(p - q) < 1e-6 for p, q in zip(np.ravel(x), np.ravel(y)))  # noqa: E731
    ok_a, ok_n, ok_b = close((a, z), (32.0, 0.0)), close(n, ((250, 4), (250, 64))), close(b, ((1600, 10), (250, 4)))
    print("avg_batch_size: ", "✅ 32.0, 0.0" if ok_a else f"❌ got {a}, {z}; want 32.0, 0.0")
    print("predict_nobatch:", "✅ (250, 4), (250, 64)" if ok_n else f"❌ got {n}; want ((250, 4), (250, 64))")
    print("predict_batched:", "✅ (1600, 10), (250, 4)" if ok_b else f"❌ got {b}; want ((1600, 10), (250, 4))")
    return ok_a and ok_n and ok_b


# ---------------------------------------------------------------- Triton

def wsl(cmd, **kw):
    return subprocess.run(["wsl", "-e", "bash", "-lc", cmd], capture_output=True, text=True, **kw)


def start_triton(models=MODELS):
    """Start Triton with only `models` loaded (the repo also holds Day 18's configs)."""
    LOGS.mkdir(exist_ok=True)
    wsl("docker rm -f triton")
    r = wsl(f"docker run -d --name triton --gpus all --shm-size 1g -p 8000:8000 -p 8001:8001 -p 8002:8002 "
            f"-v {WSL_HERE}/model_repository:/models {IMAGE} tritonserver --model-repository=/models "
            f"--model-control-mode=explicit " + " ".join(f"--load-model={m}" for m in models))
    if r.returncode:
        raise RuntimeError(f"docker run failed: {r.stderr[-500:]}")
    print("starting Triton ...", flush=True)
    t0 = time.time()
    while time.time() - t0 < 180:
        try:
            if httpx.get(f"{URL}/v2/health/ready", timeout=2).status_code == 200:
                print(f"  ready in {time.time() - t0:.0f} s", flush=True)
                return
        except httpx.HTTPError:
            pass
        time.sleep(1)
    raise RuntimeError("Triton not ready in 180 s (see `docker logs triton`)")


def stop_triton(day="day17"):
    (LOGS / f"{day}_triton.log").write_text(wsl("docker logs triton 2>&1").stdout, encoding="utf-8")
    wsl("docker rm -f triton")


def stats(model) -> dict:
    s = httpx.get(f"{URL}/v2/models/{model}/stats", timeout=5).json()["model_stats"][0]
    inf = s["inference_stats"]
    return {"inference_count": s["inference_count"], "execution_count": s["execution_count"],
            "batch_stats": {b["batch_size"]: (b["compute_infer"]["count"], b["compute_infer"]["ns"]) for b in s["batch_stats"]},
            "queue_ns": inf["queue"]["ns"], "infer_ns": inf["compute_infer"]["ns"], "success": inf["success"]["count"]}


def sentences() -> list[str]:
    """Real English sentences to embed: the lines of this repo's own notes (no dataset download needed)."""
    text = " ".join(p.read_text(encoding="utf-8") for p in sorted(ROOT.glob("*/NOTES.md")))
    text = re.sub(r"[`*|#>\[\]()_]", " ", text)
    out = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if 40 <= len(s.strip()) <= 300]
    return out[:512]


def tokenize(texts):
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(str(HERE / "tokenizer.json"))
    t.enable_padding(length=SEQ)
    t.enable_truncation(max_length=SEQ)
    enc = t.encode_batch(texts)
    ids = np.array([e.ids for e in enc], dtype=np.int64)
    mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
    return ids, mask, np.zeros_like(ids)


def infer(model, ids, mask, tt):
    body = {"inputs": [{"name": n, "shape": list(a.shape), "datatype": "INT64", "data": a.ravel().tolist()}
                       for n, a in (("input_ids", ids), ("attention_mask", mask), ("token_type_ids", tt))]}
    r = httpx.post(f"{URL}/v2/models/{model}/infer", json=body, timeout=60)
    r.raise_for_status()
    o = r.json()["outputs"][0]
    return np.array(o["data"], dtype=np.float32).reshape(o["shape"])


# ---------------------------------------------------------------- A. the cost of a batch

def part_a(ids, mask, tt) -> dict[int, float]:
    print(f"\nA. COST OF A BATCH (`minilm`, client sends b sentences x {SEQ} tokens per request, one at a time)\n")
    for _ in range(5):                                          # warm up (first calls pick CUDA kernels)
        infer("minilm", ids[:64], mask[:64], tt[:64])
    s0 = stats("minilm")["batch_stats"]
    for b in BATCHES:
        for i in range(30):
            k = (i * b) % (len(ids) - b)
            infer("minilm", ids[k:k + b], mask[k:k + b], tt[k:k + b])
    s1 = stats("minilm")["batch_stats"]
    cost = {}
    print(f"  {'batch':>5} | {'GPU ms':>7} | {'ms per sentence':>15} | {'sentences/s':>11}")
    for b in BATCHES:
        n = s1[b][0] - s0.get(b, (0, 0))[0]
        ms = (s1[b][1] - s0.get(b, (0, 0))[1]) / n / 1e6
        cost[b] = ms
        print(f"  {b:>5} | {ms:>7.2f} | {ms / b:>15.3f} | {b / ms * 1000:>11.0f}")
    return cost


# ---------------------------------------------------------------- B. perf_analyzer

def write_inputs(ids, mask, tt):
    data = [{"input_ids": {"content": ids[i].tolist(), "shape": [SEQ]},
             "attention_mask": {"content": mask[i].tolist(), "shape": [SEQ]},
             "token_type_ids": {"content": tt[i].tolist(), "shape": [SEQ]}} for i in range(len(ids))]
    (LOGS / "day17_inputs.json").write_text(json.dumps({"data": data}))


def perf_analyzer(model, users, day="day17") -> dict:
    out = f"{day}_pa_{model}_{users}.csv"
    cmd = (f"docker run --rm --network container:triton -v {WSL_HERE}/logs:/work {SDK} perf_analyzer -m {model} "
           f"-i grpc -u localhost:8001 --input-data /work/day17_inputs.json --concurrency-range {users}:{users} "
           f"--measurement-interval 4000 --stability-percentage 20 --max-trials 10 -f /work/{out} --verbose-csv")
    r = wsl(cmd, timeout=600)
    (LOGS / f"{day}_pa_{model}_{users}.txt").write_text(r.stdout + r.stderr, encoding="utf-8")
    rows = list(csv.DictReader(open(LOGS / out, encoding="utf-8"))) if (LOGS / out).exists() else []
    if not rows:
        raise RuntimeError(f"perf_analyzer gave no results, see logs/{day}_pa_{model}_{users}.txt")
    row = rows[-1]
    us = lambda k: float(row[k]) / 1000  # noqa: E731     perf_analyzer reports microseconds
    return {"users": users, "req_per_s": float(row["Inferences/Second"]),
            "p50_ms": us("p50 latency"), "p99_ms": us("p99 latency"), "avg_ms": us("Avg latency"),
            "queue_ms": us("Server Queue"), "compute_ms": us("Server Compute Infer"),
            "other_ms": us("Avg latency") - us("Server Queue") - us("Server Compute Infer")}


def part_b(cost) -> dict:
    res = {}
    for model in MODELS:
        print(f"\nB. {model}: perf_analyzer, closed loop, 1 sentence per request\n")
        print(f"  {'users':>5} | {'req/s':>6} | {'p50 ms':>7} {'p99':>6} | {'queue':>6} {'compute':>7} {'other':>6} | "
              f"{'avg batch':>9} | {'predicted req/s':>15} {'ms':>6}")
        rows = []
        for u in USERS:
            s0 = stats(model)
            r = perf_analyzer(model, u)
            r["avg_batch"] = avg_batch_size(s0, stats(model))
            r["pred_req_per_s"], r["pred_ms"] = (predict_nobatch(u, cost[1]) if model == "minilm"
                                                 else predict_batched(u, cost))
            print(f"  {u:>5} | {r['req_per_s']:>6.0f} | {r['p50_ms']:>7.2f} {r['p99_ms']:>6.2f} | {r['queue_ms']:>6.2f} "
                  f"{r['compute_ms']:>7.2f} {r['other_ms']:>6.2f} | {r['avg_batch']:>9.1f} | "
                  f"{r['pred_req_per_s']:>15.0f} {r['pred_ms']:>6.2f}", flush=True)
            rows.append(r)
        res[model] = rows
    return res


# ---------------------------------------------------------------- report

def chart(cost, res):
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    bs = list(cost)
    ax[0, 0].plot(bs, [cost[b] for b in bs], "o-", label="GPU ms per batch")
    ax[0, 0].plot(bs, [cost[1] * b for b in bs], "--", color="gray", label="b x one sentence (no batching gain)")
    ax[0, 0].set(title="A. cost of a batch (128 tokens per sentence)", xlabel="batch size", ylabel="ms",
                 xscale="log", xticks=bs, xticklabels=bs)
    colors = {"minilm": "#1f77b4", "minilm_batched": "#d62728"}
    for m, rows in res.items():
        u = [r["users"] for r in rows]
        ax[0, 1].plot(u, [r["req_per_s"] for r in rows], "o-", color=colors[m], label=m)
        ax[0, 1].plot(u, [r["pred_req_per_s"] for r in rows], ":", color=colors[m], label=f"{m} (predicted)")
        ax[1, 0].plot(u, [r["p50_ms"] for r in rows], "o-", color=colors[m], label=f"{m} p50")
        ax[1, 0].plot(u, [r["pred_ms"] for r in rows], ":", color=colors[m], label=f"{m} (predicted)")
        ax[1, 1].plot(u, [r["avg_batch"] for r in rows], "o-", color=colors[m], label=m)
    ax[0, 1].set(title="B. throughput (requests/s)", xlabel="concurrent clients", xscale="log", xticks=USERS, xticklabels=USERS)
    ax[1, 0].set(title="B. latency p50 (ms)", xlabel="concurrent clients", xscale="log", yscale="log",
                 xticks=USERS, xticklabels=USERS)
    ax[1, 1].set(title="B. average batch Triton formed", xlabel="concurrent clients", xscale="log", xticks=USERS,
                 xticklabels=USERS)
    for a in ax.flat:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.suptitle("Day 17: Triton, all-MiniLM-L6-v2 (ONNX Runtime, GPU), RTX 3050 - no batching vs dynamic batching")
    fig.tight_layout()
    fig.savefig(HERE / "day17.png", dpi=110)
    print(f"\nsaved {HERE / 'day17.png'}")


def main():
    if not check_mine():
        return
    RESULTS.mkdir(exist_ok=True)
    LOGS.mkdir(exist_ok=True)
    texts = sentences()
    ids, mask, tt = tokenize(texts)
    real = mask.sum(1)
    print(f"{len(texts)} sentences, {real.mean():.0f} real tokens on average (padded to {SEQ})")
    write_inputs(ids, mask, tt)
    start_triton()
    try:
        cost = part_a(ids, mask, tt)
        res = part_b(cost)
    finally:
        stop_triton()
    chart(cost, res)
    out = RESULTS / "day17.json"
    out.write_text(json.dumps({"cost_ms": cost, "results": res, "real_tokens_mean": float(real.mean())}, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
