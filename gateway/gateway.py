"""Day 20: an LLM gateway with admission control, in front of vLLM.

Clients talk to the gateway (OpenAI /v1/completions, streaming); the gateway forwards to vLLM. It does two things:
  1. CAPS what vLLM runs at once (--max-inflight, = vLLM's --max-num-seqs). Everything beyond that waits HERE,
     in a queue the gateway can see and measure (inside vLLM it would be invisible to us).
  2. ADMISSION CONTROL: when a request arrives, decide now whether it can still meet the latency SLO.
     If not, answer HTTP 429 at once ("busy, retry later") instead of letting it wait and fail anyway.

Policies (--policy):
  none    queue everything (what vLLM alone does)
  fixed   reject when --max-queue requests are already waiting (a static limit someone has to tune)
  little  reject when the ESTIMATED WAIT > --wait-budget seconds. Little's law: wait = queue / finish rate,
          with the finish rate measured live over the last --window seconds

Endpoints: POST /v1/completions (proxied), GET /health, GET /stats (JSON), GET /metrics (Prometheus).

YOUR PART: finish_rate(), estimate_wait(), should_admit() below - marked TODO. day20.py checks them.

Run:  python gateway.py --upstream http://127.0.0.1:8000 --port 9000 --policy little --wait-budget 1.5
"""
import argparse
import asyncio
import math
import time
from collections import deque

import httpx


# ---------------------------------------------------------------- YOUR PART

def finish_rate(finish_times: list[float], now: float, window_s: float) -> float:
    """TODO: how many requests per second the server is finishing RIGHT NOW.

      finish_times: time.monotonic() of every request that finished (oldest first; may include old ones)
      Count only those in the last `window_s` seconds (now - window_s < t <= now), divide by window_s.

      Check: finishes at [1, 2, 8, 9, 9.5], now 10, window 2 -> inside (8, 10]: 9 and 9.5 -> 2 / 2 = 1.0
             (8 is NOT inside: the window excludes its left edge);  [] -> 0.0
    """
    min = now-window_s
    max = now

    count =0
    for f in finish_times:
        if f>min and f<=max:
            count +=1

    return count/window_s


def estimate_wait(queue_len: int, rate: float) -> float:
    """TODO: seconds a NEW request would wait before vLLM starts it. Little's law: the line ahead of it
    (queue_len requests) drains at `rate` requests per second.

      rate == 0: nothing is finishing. Empty queue -> 0.0; otherwise math.inf (it would wait forever)

      Check: (30, 10.0) -> 3.0;  (0, 10.0) -> 0.0;  (0, 0.0) -> 0.0;  (5, 0.0) -> inf
    """
    if queue_len==0:
        return 0
    if rate ==0:
        return math.inf  # Claude: was bare `inf` (NameError)

    return queue_len/rate


def should_admit(policy: str, queue_len: int, rate: float, max_queue: int, wait_budget_s: float) -> bool:
    """TODO: admit (True) or reject with 429 (False) a request that arrives when `queue_len` are already waiting.

      "none"   -> always admit
      "fixed"  -> admit while queue_len < max_queue
      "little" -> admit if estimate_wait(queue_len, rate) <= wait_budget_s.
                  BUT if rate == 0 (nothing finished in the window yet, e.g. right after startup) we have no
                  evidence: admit. (Otherwise the gateway would reject everything until the first request ends.)

      Check: ("none", 999, 1, 10, 1.5) -> True;  ("fixed", 9, _, 10, _) -> True;  ("fixed", 10, ...) -> False
             ("little", 15, 10.0, _, 1.5) -> True (1.5 s);  ("little", 16, 10.0, ...) -> False (1.6 s)
             ("little", 50, 0.0, ...) -> True (no evidence yet)
    """
    if policy == "none":
        return True

    if policy == "fixed":
        return queue_len<max_queue

    if policy == "little":
        if rate ==0:
            return True

        if estimate_wait(queue_len, rate) <= wait_budget_s:  # Claude: was <, spec says 1.5 s exactly is admitted
            return True

    return False


# ---------------------------------------------------------------- the gateway (boilerplate)

class State:
    def __init__(self, args):
        self.args = args
        self.slots = asyncio.Semaphore(args.max_inflight)
        self.waiting = 0            # admitted, waiting for a slot
        self.inflight = 0           # forwarded to vLLM, not finished
        self.admitted = 0
        self.rejected = 0
        self.upstream_errors = 0    # Day 21: requests that broke between the gateway and vLLM
        self.finished = deque()     # finish times (monotonic), trimmed to the window

    def rate(self) -> float:
        now = time.monotonic()
        while self.finished and self.finished[0] <= now - self.args.window:
            self.finished.popleft()
        return finish_rate(list(self.finished), now, self.args.window)

    def stats(self) -> dict:
        r = self.rate()
        return {"policy": self.args.policy, "waiting": self.waiting, "inflight": self.inflight,
                "admitted": self.admitted, "rejected": self.rejected, "upstream_errors": self.upstream_errors, "finish_rate": r,
                "estimated_wait_s": estimate_wait(self.waiting, r)}


def build_app(args):
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

    app = FastAPI()
    st = State(args)
    upstream = httpx.AsyncClient(base_url=args.upstream, timeout=None,
                                 limits=httpx.Limits(max_connections=None, max_keepalive_connections=None))

    @app.get("/health")
    async def health():
        return {"ok": True}

    @app.get("/stats")
    async def stats():
        s = st.stats()
        s["estimated_wait_s"] = None if math.isinf(s["estimated_wait_s"]) else s["estimated_wait_s"]
        return s

    @app.get("/metrics")
    async def metrics():
        s = st.stats()
        w = s["estimated_wait_s"]
        lines = [
            "# TYPE gateway_queue_length gauge", f"gateway_queue_length {s['waiting']}",
            "# TYPE gateway_inflight gauge", f"gateway_inflight {s['inflight']}",
            "# TYPE gateway_admitted_total counter", f"gateway_admitted_total {s['admitted']}",
            "# TYPE gateway_rejected_total counter", f"gateway_rejected_total {s['rejected']}",
            "# TYPE gateway_upstream_errors_total counter", f"gateway_upstream_errors_total {s['upstream_errors']}",
            "# TYPE gateway_finish_rate gauge", f"gateway_finish_rate {s['finish_rate']}",
            "# TYPE gateway_estimated_wait_seconds gauge", f"gateway_estimated_wait_seconds {'+Inf' if math.isinf(w) else w}",
        ]
        return PlainTextResponse("\n".join(lines) + "\n")

    @app.post("/v1/completions")
    async def completions(req: Request):
        body = await req.json()
        rate = st.rate()
        if not should_admit(args.policy, st.waiting, rate, args.max_queue, args.wait_budget):
            st.rejected += 1
            wait = estimate_wait(st.waiting, rate)
            retry = 1 if math.isinf(wait) else max(1, math.ceil(wait - args.wait_budget))
            return JSONResponse({"error": {"message": "server busy, retry later", "type": "rate_limited",
                                           "queue": st.waiting}}, status_code=429, headers={"Retry-After": str(retry)})
        st.admitted += 1
        st.waiting += 1
        try:
            await st.slots.acquire()
        finally:
            st.waiting -= 1
        st.inflight += 1

        async def stream():
            try:
                async with upstream.stream("POST", "/v1/completions", json=body) as r:
                    async for chunk in r.aiter_raw():
                        yield chunk
            except Exception:
                st.upstream_errors += 1
                raise
            finally:
                st.inflight -= 1
                st.finished.append(time.monotonic())
                st.slots.release()

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.on_event("shutdown")
    async def close():
        await upstream.aclose()

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", default="http://127.0.0.1:8000")
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = this machine only; 0.0.0.0 = every interface (needed in a container)")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--policy", choices=("none", "fixed", "little"), default="little")
    ap.add_argument("--max-inflight", type=int, default=64, help="= vLLM --max-num-seqs")
    ap.add_argument("--max-queue", type=int, default=64, help="fixed policy: reject when this many wait")
    ap.add_argument("--wait-budget", type=float, default=1.5, help="little policy: max estimated wait (s)")
    ap.add_argument("--window", type=float, default=5.0, help="finish-rate window (s)")
    args = ap.parse_args()
    import uvicorn
    uvicorn.run(build_app(args), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
