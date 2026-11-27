"""Day 3: the naive server - Day 1's generate_stream() behind a real HTTP API, one request at a time.

This is the simplest correct LLM server, and the baseline that static batching (Day 4), continuous batching
(Days 5-6) and vLLM (Week 2) have to beat. It speaks the same API as vLLM and the Day 2 mock:
  POST /v1/completions  {"prompt": "...", "max_tokens": 64, "stream": true}
  -> server-sent events (SSE), one line per token:
       data: {"choices": [{"index": 0, "text": " hello", "finish_reason": null}]}
       ...
       data: [DONE]
So the Day 2 load generator measures it without changes.

Two things every Python LLM server has to get right, and the reason for each line of YOUR PART:
  1. ONE REQUEST ON THE GPU AT A TIME. A lock: the first request runs, the rest wait in line (FIFO).
  2. NEVER BLOCK THE EVENT LOOP. FastAPI runs every request on ONE thread (the asyncio event loop). A GPU step
     takes ~5 ms, and while it runs on that thread NOTHING else happens: no new requests accepted, no tokens
     sent, no /health answered. So each GPU step runs in a worker thread, and the event loop stays free.

YOUR PART: stream_completion() - marked TODO.

Run on its own:  python naive_server.py --port 8200        (day3.py starts it for you)
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "loadgen"))
from anatomy import DEV, generate_stream, load  # noqa: E402  (Day 1: your generate_stream)
from loadgen import high_res_timer  # noqa: E402

MAX_CONTEXT = 1024          # GPT-2: prompt + output must fit in 1024 positions
DONE = "data: [DONE]\n\n"


def sse(text: str, finish_reason: str | None = None) -> str:
    """One token as a server-sent event, in the OpenAI / vLLM completions format."""
    c = {"choices": [{"index": 0, "text": text, "finish_reason": finish_reason}]}
    return f"data: {json.dumps(c)}\n\n"


class Engine:
    """The model, the tokenizer, and the lock that lets one request use the GPU at a time."""

    def __init__(self):
        self.model, self.tok = load()
        self.gpu = asyncio.Lock()       # FIFO: waiters get the lock in the order they asked for it
        warm = torch.tensor([[self.tok.eos_token_id] * 16], device=DEV)
        for _ in generate_stream(self.model, warm, 8):     # first CUDA calls are slow; pay that cost at startup
            pass


# ---------------------------------------------------------------- YOUR PART

async def stream_completion(engine: Engine, ids: torch.Tensor, max_tokens: int):
    """TODO: serve one request as a stream of SSE strings. This is an ASYNC generator: `async def` + `yield`.

        ids:        (1, T) prompt token ids, already on the GPU
        max_tokens: how many tokens to produce (exactly this many: we ignore end-of-text, like Day 1)
        yields:     sse(text, finish_reason) once per token, then DONE

      Steps:
      1. Wait for your turn on the GPU: `async with engine.gpu:`. Everything that touches the GPU goes inside.
      2. Make the token stream: gen = generate_stream(engine.model, ids, max_tokens). Nothing runs yet:
         a generator only does work when you ask it for the next value.
      3. For each of the max_tokens tokens:
           - get the next token id WITHOUT blocking the event loop: run `next(gen)` in a worker thread.
             `await asyncio.to_thread(f, arg)` runs f(arg) in a thread and lets the event loop do other work
             until it returns. (Calling next(gen) directly also streams tokens, but it freezes the whole server
             until the request finishes. The /health check in day3.py catches that.)
           - turn the id into text: engine.tok.decode([token_id])
           - yield sse(text, finish_reason): finish_reason is "length" on the LAST token, None before it
      4. After the loop, and OUTSIDE the `async with` (release the GPU first): yield DONE

      Mini example of to_thread with an ordinary function:
          def slow_square(x):
              time.sleep(1); return x * x
          y = await asyncio.to_thread(slow_square, 3)    # 9, and other requests were served during that second
    """
    async with engine.gpu:                                          # wait in line until the GPU is free
        gen = generate_stream(engine.model, ids, max_tokens)        # nothing runs yet
        for i in range(max_tokens):
            token_id = await asyncio.to_thread(next, gen)           # pass next itself, not next(gen)
            text = engine.tok.decode([token_id])
            finish_reason = "length" if i == max_tokens - 1 else None
            yield sse(text, finish_reason)
    yield DONE                                                      # after the lock is released

# ---------------------------------------------------------------- the HTTP API (boilerplate)

def make_app(engine: Engine) -> FastAPI:
    app = FastAPI()

    @app.get("/health")
    async def health():
        return {"ok": True}

    @app.post("/v1/completions")
    async def completions(req: Request):
        body = await req.json()
        if not body.get("stream"):
            raise HTTPException(400, "only \"stream\": true is supported")
        ids = engine.tok(body["prompt"], return_tensors="pt").input_ids.to(DEV)
        max_tokens = int(body.get("max_tokens", 16))
        if ids.shape[1] + max_tokens > MAX_CONTEXT:
            raise HTTPException(400, f"prompt ({ids.shape[1]}) + max_tokens ({max_tokens}) > {MAX_CONTEXT}")
        return StreamingResponse(stream_completion(engine, ids, max_tokens), media_type="text/event-stream")

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8200)
    a = ap.parse_args()
    high_res_timer()
    engine = Engine()
    print(f"naive server ready on http://127.0.0.1:{a.port}", flush=True)
    uvicorn.run(make_app(engine), host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
