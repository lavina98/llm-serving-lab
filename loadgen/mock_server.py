"""A fake LLM server with KNOWN timings, for testing the load generator before pointing it at a real one.

If the load generator measures what we configured here, we can trust it on servers whose timings we don't know.
The defaults copy Day 1's GPT-2 numbers, so the mock behaves like Day 1's one-request-at-a-time server:
  prefill = 5 ms + 0.025 ms per prompt token      (Day 1, part B: 896 tokens -> ~27 ms)
  decode  = 5 ms per output token                 (Day 1: TPOT ~5 ms)
  --max-concurrent 1 = one request at a time; the rest wait in a FIFO queue

It speaks the same API as vLLM: POST /v1/completions with "stream": true, answered as server-sent events (SSE):
  data: {"choices": [{"index": 0, "text": " tok", "finish_reason": null}]}      <- one line per token
  ...
  data: [DONE]
So the same load generator works on the mock (Day 2), our own servers (Days 3-6) and vLLM (Week 2).

Run on its own:  python mock_server.py --port 8100        (day2.py starts it for you)
"""
import argparse
import asyncio
import json
import sys
import time

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse


def high_res_timer():
    """Windows rounds sleeps up to ~16 ms by default; ask for 1 ms timers (the 5 ms decode steps need it)."""
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.winmm.timeBeginPeriod(1)


async def sleep_until(deadline: float):
    """Wait until time.perf_counter() reaches deadline.

    Not asyncio.sleep(): on Windows, asyncio's clock ticks every ~15.6 ms, and a busy event loop fires any timer
    due within one tick IMMEDIATELY, so an 11 ms prefill "sleep" returned after ~1 ms. time.sleep in a worker
    thread honours the 1 ms timer from high_res_timer(); the event loop keeps serving other requests meanwhile.
    """
    dt = deadline - time.perf_counter()
    if dt > 0:
        await asyncio.to_thread(time.sleep, dt)


def make_app(prefill_base_ms: float, prefill_per_token_ms: float, decode_ms: float, max_concurrent: int) -> FastAPI:
    app = FastAPI()
    gpu = asyncio.Semaphore(max_concurrent)    # the "GPU": only max_concurrent requests run at once

    @app.get("/health")
    async def health():
        return {"ok": True}

    @app.post("/v1/completions")
    async def completions(req: Request):
        body = await req.json()
        n_prompt = len(body["prompt"].split())             # pretend 1 word = 1 token
        n_out = int(body.get("max_tokens", 16))

        def chunk(i: int) -> str:
            c = {"choices": [{"index": 0, "text": " tok", "finish_reason": "length" if i == n_out - 1 else None}]}
            return f"data: {json.dumps(c)}\n\n"

        async def stream():
            async with gpu:                                 # wait in the queue until the "GPU" is free
                t = time.perf_counter()
                deadline = t + (prefill_base_ms + prefill_per_token_ms * n_prompt) / 1000
                for i in range(n_out):
                    # wait until an absolute deadline, so small timer errors don't add up over 64 tokens
                    await sleep_until(deadline)
                    yield chunk(i)
                    deadline += decode_ms / 1000
            yield "data: [DONE]\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--prefill-base-ms", type=float, default=5.0)
    ap.add_argument("--prefill-per-token-ms", type=float, default=0.025)
    ap.add_argument("--decode-ms", type=float, default=5.0)
    ap.add_argument("--max-concurrent", type=int, default=1)
    a = ap.parse_args()
    high_res_timer()
    app = make_app(a.prefill_base_ms, a.prefill_per_token_ms, a.decode_ms, a.max_concurrent)
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
