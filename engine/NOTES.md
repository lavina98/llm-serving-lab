# Week 1 · Build a tiny serving engine

**Days 1–7.** Goal: build the core of an LLM server myself on GPT-2 (124M), so that vLLM in Week 2 is a set of answers to problems I've already hit, not a black box.

The question this week answers: **when many users send requests at once, how should the server schedule the GPU?**

| Day | Work | Status |
|---|---|---|
| 1 | Anatomy of one request: prefill vs decode, TTFT / TPOT / ITL / E2E (`anatomy.py`) | ✅ |
| 2 | Load generator: async client, Poisson arrivals, concurrency sweep, p50/p95/p99, goodput (`../loadgen/`) | ✅ |
| 3 | Naive server: FastAPI + streaming, one request at a time (`naive_server.py`) | ✅ |
| 4 | Static batching: batch window, padding waste, head-of-line blocking | |
| 5–6 | Continuous batching: a scheduler that adds and removes sequences at every decode step | |
| 7 | Benchmark naive vs static vs continuous, charts, quiz | |


## Day 1: Anatomy of one request (`anatomy.py`)

### Tasks
- [x] Read (~45 min, notes below):
  - LLM Inference Handbook (by BentoML, now hosted by Modular):
    - [How does LLM inference work?](https://handbook.modular.com/llm-inference-basics/how-does-llm-inference-work/): the section "The two phases of LLM inference" (prefill, decode)
    - [Key metrics for LLM inference](https://handbook.modular.com/llm-inference-basics/llm-inference-metrics/): TTFT, ITL, TPOT, E2EL, goodput
  - Databricks, [LLM Inference Performance Engineering: Best Practices](https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices): the metrics section, then "Why is memory bandwidth the main bottleneck" and "Model Bandwidth Utilization (MBU)"
- [x] Write predictions (below) **before** running
- [x] Fill in the TODOs in `anatomy.py`: `generate_stream()` (a Python generator) and `request_metrics()`
- [ ] `~python anatomy.py~` → `anatomy.png`, `results/day1.json`
- [ ] Answer the questions below in my own words, then write "What I learned"

### Predictions (before running)
GPT-2, bf16, batch 1. Month 1 measured ~5 ms per decode step at batch 1, overhead-bound.
1. 32-token prompt vs 896-token prompt (28× longer): TTFT will grow by 1×, and TPOT will grow by 1×
2. A 128-token prompt + 512 output tokens: ___5% of the time is prefill
3. 8 users arrive at once, each 256 prompt + 64 output tokens, served one at a time: user 8's TTFT ≈ _40__ ms(assuming its sequnctial batching)

### Predictions vs actual
_Actual = my final run (Oct 19)._

| # | Predicted | Actual | |
|---|---|---|---|
| 1a | TTFT 1× | **4.0×** (6.7 → 27.1 ms) | ❌ partly |
| 1b | TPOT 1× | **0.99×** (5.3 → 5.2 ms) | ✅ |
| 2 | 5% prefill | **0.2%** | ❌ right direction, 25× too high |
| 3 | user 8 TTFT 40 ms | **2,326 ms** (256× user 1) | ❌ |

1. **TTFT: 1× holds only for short prompts.** 32 and 128 tokens both took ~5–7 ms. Such a short prefill is overhead-bound, like a decode step: the GPU mostly waits on kernel launches, not math. From ~256 tokens on there's enough work to keep the GPU busy, and TTFT grows with prompt length. 28× the tokens → 4.0× the time. On a big model (e.g. Llama-8B) prefill is compute-bound at almost any length, and it would grow much closer to 28×.
   **TPOT: right.** Each decode step still takes in 1 token. A longer prompt only lengthens the cache it attends over, which is tiny work at ≤ 1k tokens, so TPOT stays flat.
2. **Prefill is one forward pass and decode is 512 passes:** ~6 ms vs 512 × 5.2 ≈ 2,650 ms → 0.2%. For chat-length outputs **decode is almost the whole request**, so speeding up decode (by batching) is what matters.
3. **My mistake: I counted only the earlier users' prefills (8 × 5 ms).** A one-at-a-time server finishes user 1 *completely*, all 64 decode steps, before starting user 2. One request ≈ 9 ms prefill + 64 × 5 ms ≈ 320 ms, so user 8 waits for 7 full requests ≈ 2.3 s before its own prefill. TPOT is identical for every user; **the queue only hurts TTFT.** That's the problem batching (Days 4–6) solves.

### Questions (open: answer before the Day 7 quiz)
1. Prefill handles the whole prompt in one forward pass, and decode handles one token per pass. Which one is **compute-bound** and which is **memory-bandwidth-bound** on a large model? Why? (Hint: how many times is each weight used per byte read from memory?)
2. Which metric matters most for (a) a chatbot, (b) a code autocomplete, (c) an overnight batch job that summarizes 1M documents?
3. TPOT is a mean. Why do serving SLOs use **p99 ITL** too? What does the user see when p99 ITL is bad?
4. What is **goodput**, and why is it a better target than raw throughput?
5. In part D, TPOT is the same for every user, but TTFT is not. What is user 8's TTFT made of? What would have to change in the server to fix it?

### Results
GPT-2 124M, bf16, batch 1, RTX 3050. Final run, plugged in with background apps closed.

![anatomy](anatomy.png)

**A. One request** (256-token prompt → 128 tokens): TTFT **9.2 ms** · TPOT **5.03 ms** · E2E **648 ms** · ITL p50 4.8 / p99 7.4 / max 8.2 ms · **~199 tokens/s** for one user. Check: TTFT + TPOT × 127 = E2E exactly.

**B. Prompt length** (64 new tokens, median of 3)

| prompt | TTFT ms | TPOT ms |
|---|---|---|
| 32 | 6.7 | 5.31 |
| 128 | 5.4 | 5.15 |
| 256 | 8.7 | 5.32 |
| 512 | 15.4 | 5.32 |
| 896 | 27.1 | 5.25 |

**C. Output length** (128-token prompt)

| output | E2E ms | prefill ms | % prefill |
|---|---|---|---|
| 16 | 82 | 5.5 | 6.7% |
| 64 | 332 | 8.1 | 2.4% |
| 256 | 1,334 | 5.4 | 0.4% |
| 512 | 2,652 | 5.8 | 0.2% |

**D. Queue of 8, one request at a time** (256 → 64 tokens each)

| user | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| TTFT ms | 9 | 326 | 644 | 996 | 1,347 | 1,688 | 2,011 | **2,326** |
| TPOT ms | 4.9 | 4.9 | 5.4 | 5.4 | 5.3 | 5.0 | 4.9 | 4.8 |

Server throughput: **195 tokens/s**, the same as a single user's speed. The GPU never works on more than one sequence.

### What I learned
- **Prefill is one pass and decode is one pass per token**, so for chat-length outputs decode is nearly the whole request (99.8% at 512 tokens). Speeding up decode is what matters.
- **Short prefills are overhead-bound too:** 32 and 128 tokens cost the same ~6 ms. TTFT only starts growing with length past ~256 tokens; 28× the prompt → 4× the TTFT on this small model.
- **TPOT doesn't depend on prompt length here** (~5.2 ms at 32 and at 896 tokens): each decode step reads 1 token, and attending over ≤ 1k cached tokens is tiny work.
- **A one-at-a-time server makes the queue a TTFT problem:** every user streams at the same speed once started, but user 8 waits 2.3 s for the first word, 256× user 1. Throughput stays at one user's speed (195 tok/s).
- **Measurement lesson:** an earlier run showed TPOT ~11.5 ms, 2× slower, on the same code and GPU, because the laptop was in a power-saving state. Batch-1 decode is overhead-bound, so its speed depends on the **CPU** launching kernels. Benchmark plugged in, in Best performance mode, with background apps closed.


## Day 2: Load generator (`loadgen/`)

The tool every benchmark this month uses: on my own servers (Days 3–6), vLLM (Week 2) and Triton (Week 3). It speaks vLLM's API (`POST /v1/completions`, streaming), so the same measurement works everywhere.

To check that the tool measures correctly, Day 2 runs it against `mock_server.py`: a fake server with **known** timings, copied from Day 1's GPT-2 numbers (prefill 5 ms + 0.025 ms/token, decode 5 ms/token, one request at a time). Every request: 256-token prompt → 64 output tokens ≈ 326 ms.

### Two ways to send load
- **Closed loop** (`--concurrency C`): C users, each sends its next request when its last one finishes. A slow server slows the senders down too, so it can never be overloaded. Answers: *"with C users at once, what latency does each one see?"*
- **Open loop** (`--rate R`): requests arrive at random times, R per second on average (Poisson), whether or not the server keeps up, like real traffic. Answers: *"at R requests/s, does the server keep up?"*

### Tasks
- [x] Read (~15 min): [Little's law](https://en.wikipedia.org/wiki/Little%27s_law), the intro and the "Examples" section. One line: **L = λ × W** (requests in the system = arrival rate × time each spends there)
- [x] Write predictions (below) **before** running
- [x] Fill in the TODOs:
  - `loadgen/metrics.py` → `summarize()`: many requests → percentiles, throughput, goodput (worked example in the docstring)
  - `loadgen/loadgen.py` → `poisson_gaps()`: random gaps between arrivals
- [x] `cd loadgen` → `python day2.py` (~4 min; it starts and stops the mock server) → `day2.png`, `results/day2.json`
- [x] Answer the questions, write "What I learned" (Q2 and Q5 answered by Claude; reviewed in a quiz on Nov 26, with gaps on Little's law, bursts and goodput)

### Predictions (before running)
The mock serves one request at a time and each request takes ~326 ms.
1. Closed loop, **8 users**: TTFT p50 ≈ 1022___ ms, and throughput ≈ _0.76__ req/s (vs _3__ req/s with 1 user)
2. The server's capacity = _3__ req/s. Open loop at **3.0 req/s** (98% of capacity): TTFT p50 ≈ ___ ms
3. Open loop at **2.0 req/s** (65% of capacity), below capacity: will TTFT p99 be close to TTFT p50, or much higher? Why? will be close because we are operating at lower capacity not full
4. Past capacity, **throughput** will decrease___ and **goodput** (requests meeting TTFT ≤ 500 ms and TPOT ≤ 50 ms, per second) will __decrease_

### Predictions vs actual
_Actual = my run (Oct 20)._

| # | Predicted | Actual | |
|---|---|---|---|
| 1a | C=8 TTFT 1,022 ms | **2,311 ms** | ❌ |
| 1b | C=8 throughput 0.76 req/s | **3.04 req/s** | ❌ |
| 1c | C=1 throughput 3 req/s | **3.01 req/s** | ✅ |
| 2a | capacity 3 req/s | **3.06 req/s** | ✅ |
| 2b | TTFT p50 at 3.0 req/s: (blank) | **290 ms** (p99 845) | — |
| 3 | p99 close to p50 at 2.0 req/s | p50 **20 ms**, p99 **348 ms** (17×) | ❌ |
| 4a | throughput decreases past capacity | **keeps rising** toward capacity (2.48 → 2.68) | ❌ |
| 4b | goodput decreases | **peaks at 2.05 (R=2.5), falls to 1.48 (R=3.3)** | ✅ |

1. **More users don't make the server slower; they make the queue longer.** The server always works on exactly one request and finishes one every ~326 ms, so it does ~3 req/s with 1, 8 or 16 users. Throughput isn't split between users. With 8 users, each new request lands behind the other 7: TTFT ≈ 7 × 326 ≈ **2.3 s**. That's Day 1's user 8 again, but now for *every* request. TPOT stays 5.0 ms; only the wait grows.
2. **Capacity = 1 / 326 ms = 3.06 req/s.** At 98% of capacity the queue is long and unstable: p50 290 ms, p99 845 ms.
3. **Random arrivals clump.** At 2 req/s the server is idle 35% of the time, so most requests find it free (p50 20 ms). But when two arrive close together, the second waits for the first's full ~326 ms: p99 348 ms = **one request's worth of waiting**. Averages hide this; the tail shows it.
4. **Throughput can't drop here:** past capacity the server is 100% busy and still finishes ~3 req/s; extra requests just wait. (It reads below 3.06 because a 40-request run includes idle time at the start.) On real systems throughput *can* drop under overload: timeouts, retries, memory thrashing. **Goodput ✅:** the server does more work, but more of it arrives after the 500 ms SLO and is useless to the user. Goodput peaks at **~2.5 req/s (82% of capacity)**. That's this server's real capacity under this SLO, not 3.06.

### Questions
1. Which loop type hides overload, and why? Which would you use to find the highest load a server can take while meeting its SLO?
closed loop hides overload because it has request coming only after previous one done
to find highest load server can take we use open loop
   - *Added:* in a closed loop the senders slow down when the server slows down, so the queue can never grow past C. Open loop keeps sending regardless, so overload shows up as a growing queue. That's why vLLM's benchmark uses `--request-rate`.
2. Little's law says λ × W should equal C in a closed loop. Where does it hold in part B, and where does it drift? Why? (Hint: 32 requests shared by 16 users. What happens at the end of the run?)
   - *Answer (Claude):* it holds at C=1 and 2 (1.00, 1.97) and drifts lower as C grows: 3.81 at C=4, 7.12 at 8, **12.25 at 16**. L = C only while every user has a request in the system. At the end of the run the shared pool of 32 runs out: users stop one by one, and the last requests finish with 15, 14, … 1 in the system. That drain is part of the measured duration, so the *average* L is below C. With 16 users and only 32 requests (2 each), the drain is a big part of the run, so the drift is biggest. More requests per level → the drain matters less → L gets closer to C.
3. Below capacity, the server is idle part of the time. So why do some requests still wait?
If we process in closed loop, we only process 1 request at a time thats why others wait
   - *Fixed:* "one at a time" is why waiting is *possible*, but the cause here (open loop) is **bursts**. Poisson arrivals clump: sometimes two arrive 50 ms apart, and the second waits ~326 ms for the first, even though the server was idle a moment earlier. Busy 65% of the time on average ≠ never busy when you arrive.
4. Why can goodput go **down** while throughput goes **up**? because as queue increases , TTFT increases causing good throughput to go down
   - *Added:* throughput still rises because the server stays 100% busy and completes *more* requests, but more of them miss the 500 ms SLO, so they don't count toward goodput.
5. The load generator itself adds a few ms to TTFT (part A). When does that matter, and when can you ignore it?
   - *Answer (Claude):* the tool adds ~4.5 ms (HTTP + JSON + event loop), only to TTFT; TPOT measured exactly 5.00. It **matters** when TTFT itself is a few ms: GPT-2 at low load has TTFT ~9–12 ms, so 4.5 ms is a 40–50% error. It also matters when comparing ms-level optimizations (e.g. a faster prefill). It's **noise** under load, where TTFT is hundreds to thousands of ms (290 ms at 3 req/s → 1.5%), and for large models whose prefill takes 100+ ms. It's roughly constant, so when comparing two servers with the same tool it mostly cancels out. Rule: know your tool's error and compare it to what you're measuring.

### Results
Mock of Day 1's GPT-2 server: one request at a time, prefill 5 ms + 0.025 ms/token, decode 5 ms; 256 → 64 tokens (~326 ms per request); SLO TTFT ≤ 500 ms, TPOT ≤ 50 ms.

![day2](../loadgen/day2.png)

**A. Validate** (closed loop, 1 user, 10 requests): TTFT **15.9** ms vs 11.4 configured (+4.5 ms tool overhead) · TPOT **5.00** vs 5.00 (exact) · E2E **330.9** vs 326.4. The load generator measures correctly.

**B. Closed loop** (32 requests per level)

| users C | req/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | E2E p50 ms | Little λ×W | SLO met | goodput |
|---|---|---|---|---|---|---|---|---|
| 1 | 3.01 | 16 | 19 | 5.0 | 332 | 1.00 | 100% | 3.01 |
| 2 | 3.05 | 341 | 343 | 5.0 | 655 | 1.97 | 100% | 3.05 |
| 4 | 3.05 | 997 | 1,001 | 5.0 | 1,311 | 3.81 | 6% | 0.19 |
| 8 | 3.04 | 2,311 | 2,316 | 5.0 | 2,625 | 7.12 | 6% | 0.19 |
| 16 | 3.05 | 4,933 | 4,941 | 5.0 | 5,247 | 12.25 | 6% | 0.19 |

**C. Open loop** (Poisson, 40 requests per rate; capacity 3.06 req/s)

| rate | load | req/s | TTFT p50 ms | TTFT p99 ms | ITL p99 ms | E2E p50 ms | SLO met | goodput |
|---|---|---|---|---|---|---|---|---|
| 1.0 | 33% | 0.85 | 20 | 308 | 6.5 | 334 | 100% | 0.85 |
| 2.0 | 65% | 1.69 | 20 | 348 | 6.6 | 334 | 100% | 1.69 |
| 2.5 | 82% | 2.10 | 96 | 507 | 19.1 | 408 | 97% | **2.05** |
| 2.8 | 92% | 2.34 | 218 | 718 | 27.4 | 535 | 82% | 1.93 |
| 3.0 | 98% | 2.48 | 290 | 845 | 23.5 | 604 | 72% | 1.80 |
| 3.3 | 108% | 2.68 | 460 | 1,140 | 28.3 | 774 | 55% | 1.48 |

### What I learned
- **Throughput is set by the server, not by the number of users.** A one-at-a-time server does ~3 req/s with 1 user or 16. More users only lengthen the queue: TTFT grows ~linearly with C (16 → 4,933 ms) while TPOT stays 5 ms.
- **Closed loop hides overload; open loop exposes it.** Use closed loop for "what latency do C users see", and open loop (Poisson) for "how much traffic can the server take".
- **Random arrivals queue even below capacity.** At 65% load p50 TTFT was 20 ms but p99 was 348 ms: bursts make someone wait a full request. Always report p99, not just p50.
- **Goodput, not throughput, is the real capacity.** Throughput kept rising to 2.68 req/s, but goodput peaked at ~2.05 at 82% load and then fell. Running a server near 100% utilization ruins the tail.
- **Know the tool's own error.** The load generator adds ~4.5 ms to TTFT and nothing to TPOT: fine for loaded or large-model benchmarks, significant for tiny batch-1 TTFTs.
- **Little's law (L = λW) is a sanity check** for any benchmark: in a closed loop L should ≈ C. The gap at high C is the end-of-run drain, a reminder to use enough requests per level.


## Day 3: Naive server (`naive_server.py`)

Day 1's `generate_stream()` behind a real HTTP API: FastAPI, streaming, **one request at a time**. It speaks the same API as vLLM and the Day 2 mock (`POST /v1/completions`, server-sent events), so the Day 2 load generator measures it unchanged. Now the numbers come from the real GPU instead of a mock.

This is the **baseline** that static batching (Day 4), continuous batching (Days 5–6) and vLLM (Week 2) have to beat.

### Two rules every Python LLM server must follow
- **One request on the GPU at a time.** An `asyncio.Lock`: the first request runs and the rest wait in line (FIFO).
- **Never block the event loop.** FastAPI handles every request on **one thread** (the asyncio event loop). While a GPU step runs on that thread, nothing else happens: no new requests accepted, no tokens sent, no `/health` answered. So each GPU step runs in a worker thread with `asyncio.to_thread`.

### Tasks
- [x] Read (~30 min):
  - FastAPI, [Custom Response: StreamingResponse](https://fastapi.tiangolo.com/advanced/custom-response/#streamingresponse)
  - Python docs, [asyncio: Running in threads](https://docs.python.org/3/library/asyncio-task.html#running-in-threads) (`asyncio.to_thread`)
  - MDN, [Using server-sent events](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events): the "Event stream format" section
- [x] Write predictions (below) **before** running
- [x] Fill in the TODO: `naive_server.py` → `stream_completion()` (an async generator; steps and a mini example in its docstring)
- [x] Laptop **plugged in, Best performance mode**, other apps closed. On Day 1 a power-saving state doubled TPOT (5 → 11.5 ms), and this setup was tested in that slow state
- [x] `cd engine` → `python day3.py` (~4 min; starts and stops the server) → `day3.png`, `results/day3.json`
- [ ] Answer the questions, write "What I learned"

### Predictions (before running)
_Filled in by Claude from reasoning (Nov 27), not measured. My own first guesses: 1 "more", 2 "lower, because HTTP takes time", 4 "no, if one user at a time", 5 didn't know._
Same workload as Day 2: 256-token prompt → 64 output tokens. SLO: TTFT ≤ 500 ms, TPOT ≤ 50 ms.
1. 1 user over HTTP: TTFT p50 ≈ **15 ms** (Day 1 in-process 9.2 + load generator ~4.5 + server ~1–2: tokenize, copy to GPU) and TPOT p50 ≈ **5.2 ms** (Day 1: 5.03, plus a fraction of a ms per token for the thread hop, `decode()` and one SSE line)
2. Capacity = 1000 / E2E ≈ **2.9 req/s**: E2E ≈ 15 + 63 × 5.2 ≈ 343 ms. **Slightly lower** than the mock's 3.06. HTTP's ~4.5 ms is paid once per request; only per-token costs are paid 63 times, and they are small
3. Closed loop, 8 users: TTFT p50 ≈ **2,400 ms** (7 × 343 ms waiting for the others + 15 ms own TTFT; the mock: 2,311 ms)
4. `nvidia-smi` GPU utilization with 16 users waiting ≈ **50%, well below 100%**, and **flat from 1 to 16 users**. A closed loop with 1 user already keeps the server busy nonstop, so more users add waiting, not GPU work. Below 100% because batch-1 decode is overhead-bound: the GPU sits idle between kernels while the CPU launches the next one
5. With `next(gen)` called directly, `/health` would get **no answer until the streaming request finishes**: the GPU steps run on the event loop's only thread, and sending a token doesn't give the loop a free moment, so the whole server is frozen for the request

### Predictions vs actual
_Actual = my run (Nov 27), plugged in, Best performance. Comments by Claude._

| # | Predicted | Actual | |
|---|---|---|---|
| 1a | 1 user TTFT p50 ≈ 15 ms | **11.8 ms** (Day 1 in-process: 9.2) | ✅ close, lower |
| 1b | 1 user TPOT p50 ≈ 5.2 ms | **7.0 ms** (+2 ms/token, +39%) | ❌ |
| 2 | capacity ≈ 2.9 req/s, slightly below the mock's 3.06 | **2.19 req/s** from part A (E2E 457 ms), but closed loop reached **2.83** at C=8 | ❌ from A, ✅ under load |
| 3 | C=8 TTFT p50 ≈ 2,400 ms | **2,458 ms** (mock: 2,311) | ✅ |
| 4 | GPU util ≈ 50%, flat from 1 to 16 users | **35–43%**, flat | ✅ |
| 5 | with `next(gen)` directly, `/health` frozen for the whole request | not run by me; Claude's test of the blocking variant: frozen for the whole request. Fixed version: `/health` in **2 ms** mid-stream | ✅ (Claude's test) |

1. **TTFT:** HTTP + server added only **+2.6 ms** over in-process, less than the ~4.5 ms the tool added on Day 2. So Day 2's 4.5 ms wasn't a fixed constant of the tool.
2. **TPOT is where the server costs:** +2 ms on *every* token. Paid 63 times per request, that's ~125 ms per request, and why E2E is 457 ms instead of ~343. Per-token costs matter far more than per-request costs.
3. **Surprise: TPOT went *down* with more users** (7.0 at C=1 → 5.3 at C=8) and came back at C=16 (8.0). Open question, see "Open issues" in Results.
4. **Capacity from part A was too low.** Part A ran at TPOT 7.0, part B at 5.3–5.7. So part C's "load %" labels are overstated: 108% of 2.19 = 2.36 req/s ≈ 85% of the ~2.8 the server really managed. Part C never really went past capacity.

### Questions
1. The GPU runs one request at a time anyway, so why does the server need a lock? Without it, what happens to the TTFT and TPOT of two requests running at the same time? (Hint: two threads take turns on the GPU, token by token.) their caches and next token get polluted?
   - *Fixed:* nothing gets polluted. Each request has its own generator with its own KV cache, so both answers stay correct. The real cost is **timing**. Without the lock, the two threads take turns on the GPU token by token. So each request gets a decode step only every other turn: **TPOT doubles** (~5.5 → ~11 ms) for both. B's TTFT gets better (it starts right away instead of waiting ~457 ms), but both finish late. Example, two 457 ms requests:
     - with the lock (FIFO): A finishes at 457 ms and B at 914 ms, average **686 ms**
     - without it (interleaved): both finish at ~914 ms, average **914 ms**

     Same GPU work, same throughput, worse average. With 16 users interleaved, TPOT ≈ 16 × 5.5 ≈ 88 ms: **everyone** misses the 50 ms SLO, instead of only the people at the back of the queue. Also, 16 KV caches and activations sit in memory at once (an out-of-memory risk with bigger models), and the order is no longer FIFO but whatever the thread pool does. The lock turns "everyone a bit slow" into a fair queue.
2. `nvidia-smi` showed 35–43% GPU utilization, yet throughput equals one user's speed. What does "GPU utilization" actually measure, and why is it a poor signal of whether an LLM server uses the GPU well? how much time the gpu was used.
   - *Added:* precisely, the share of each sample period in which **at least one kernel** was running. It doesn't say how much of the GPU that kernel used. A batch-1 GPT-2 kernel keeps a small part of the 3050's SMs busy, and a single tiny kernel running nonstop would still read 100%. Here 38–43% means the GPU sat **idle ~60% of the time**, waiting for Python and the CPU to launch the next kernel (Day 1: overhead-bound). The number stayed flat from 1 to 16 users because the GPU work never changed: still one request at a time. Better signals are tokens/s per GPU and DCGM's profiling metrics (the ones you know from work): `DCGM_FI_PROF_SM_ACTIVE` / `SM_OCCUPANCY` (how much of the chip is used) and `DRAM_ACTIVE` (memory bandwidth, the real limit for decode). Week 2 puts these in Grafana.
3. List every step one token goes through, from the GPU to the load generator. Which steps add to TTFT only, and which add to every token (TPOT)?only once -loading weights, prefilling, always=decoding, generating one token at a time
   - *Fixed:* loading the weights happens once at **server startup**, not per request, so it's in neither. The path of one request:
     - **Once per request (TTFT only):** client builds the JSON and sends `POST` → uvicorn parses HTTP → `req.json()` → tokenize the prompt → copy ids to the GPU → **wait for the lock** (the queue: 0 ms with 1 user, ~2.4 s with 8, *the* TTFT term under load) → prefill
     - **Every token (TPOT):** decode step on the GPU → `int()` copies the id to the CPU and waits for the GPU → worker thread hands back to the event loop → `tok.decode` → `sse()` / `json.dumps` → StreamingResponse writes the chunk to the socket → loopback TCP → client reads and parses the SSE line, stamps the time → event loop sends the next `next(gen)` to a worker thread
     - The first token pays both lists. Everything in the second list except the GPU step is the **+2 ms/token** the server added over Day 1 (5.0 → 7.0 ms).
4. Where did the real server differ from the Day 2 mock, and why? Was the mock a good model of it?
   - *Answer (Claude):* **Good model of the shape, wrong constants.**
     - **Right:** flat throughput as users grow, TTFT growing ~linearly with C (C=8: 2,458 vs 2,311 ms), Little's law (7.14 vs 7.12), and goodput peaking then falling in the open loop. All queueing, which the mock modeled exactly.
     - **Wrong:** the mock used Day 1's in-process TPOT, a constant 5.0 ms. The real server pays +0.3–3 ms/token for the per-token steps in Q3, and the extra **changes with load** (7.0 at C=1, 5.3 at C=8, 8.0 at C=16). So capacity is 2.2–2.8 req/s, not 3.06, and goodput is 20–35% lower.
     - Lesson: use a mock to test the tool and the queueing logic, and measure the real thing for the numbers.
5. TTFT grew with the number of users while TPOT stayed flat. Which of Days 4–6 attacks which problem?
   - *Answer (Claude):* TTFT grew because of **waiting in line** (C=8: 2,458 ms ≈ 7 requests × ~350 ms ahead of you). TPOT stayed flat because each request runs alone once its turn comes. Both batching days attack the **queue**, by running several requests per GPU step. Batch-1 decode leaves the GPU idle most of the time (Q2), so 8 sequences per step cost little more than 1.
     - **Day 4, static batching:** take up to B requests, run them together until **all** finish. Throughput rises a lot → the queue drains faster → TTFT falls. New costs: waiting for the batch window, padding, and **head-of-line blocking** (a request that arrives just after a batch starts waits for the whole batch to finish).
     - **Days 5–6, continuous batching:** new requests join at the **next decode step**, and finished ones leave right away. That removes the batch-window wait and head-of-line blocking. TTFT ≈ queueing + prefill even under load, and TPOT stays close to flat (it rises a little as the batch grows).
     - **Neither makes TPOT itself smaller.** That's per-token overhead (Q3) and kernel speed: CUDA graphs and vLLM (Week 2), quantization (Week 3).

### Results
Real GPT-2 (bf16) on the RTX 3050 behind `naive_server.py`, one request at a time; 256 → 64 tokens; SLO TTFT ≤ 500 ms, TPOT ≤ 50 ms. Plugged in, Best performance.

![day3](day3.png)

**Checks:** ✅ 16 tokens streamed, then `[DONE]` · ✅ `/health` answered in **2 ms** while a request streamed · ✅ a request sent mid-stream waited **2,545 ms** for its turn.

**A. One user** (10 requests): TTFT **11.83** ms (Day 1 in-process 9.18) · TPOT **6.99** ms (Day 1: 5.03) · E2E **456.9** ms → capacity **2.19** req/s (mock: 3.06).

**B. Closed loop** (32 requests per level; GPU memory ~1.9–2.1 GiB throughout)

| users C | req/s | tok/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | E2E p50 ms | Little λ×W | SLO met | goodput | GPU util | mock TTFT p50 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2.32 | 149 | 11 | 13 | 6.7 | 434 | 1.00 | 100% | 2.32 | 38% | 16 |
| 2 | 2.60 | 166 | 379 | 475 | 5.7 | 720 | 1.97 | 100% | 2.60 | 42% | 341 |
| 4 | 2.62 | 168 | 1,109 | 1,403 | 5.6 | 1,465 | 3.83 | 6% | 0.16 | 41% | 997 |
| 8 | 2.83 | 181 | 2,458 | 2,583 | 5.3 | 2,796 | 7.14 | 6% | 0.18 | 43% | 2,311 |
| 16 | 2.04 | 130 | 7,095 | 7,832 | 8.0 | 7,611 | 12.31 | 6% | 0.13 | 35% | 4,933 |

**C. Open loop** (Poisson, 40 requests per rate; "load" is a fraction of part A's 2.19 req/s, which is too low: see prediction comment 4)

| rate | load | req/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | ITL p99 ms | E2E p50 ms | SLO met | goodput | mock goodput |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.72 | 33% | 0.61 | 24 | 409 | 7.0 | 12.5 | 471 | 100% | 0.61 | 0.85 |
| 1.42 | 65% | 1.20 | 27 | 1,154 | 6.2 | 12.3 | 433 | 90% | 1.08 | 1.69 |
| 1.79 | 82% | 1.50 | 69 | 586 | 6.9 | 9.7 | 514 | 92% | **1.39** | 2.05 |
| 2.01 | 92% | 1.69 | 242 | 998 | 6.7 | 9.5 | 680 | 68% | 1.14 | 1.93 |
| 2.15 | 98% | 1.81 | 256 | 1,079 | 6.7 | 9.6 | 669 | 62% | 1.13 | 1.80 |
| 2.36 | 108% | 1.98 | 289 | 1,051 | 6.5 | 10.0 | 700 | 65% | 1.29 | 1.48 |

**Open issues (Claude):**
- **TPOT 7.0 at C=1 vs 5.3 at C=8.** Same GPU work per token. A guess to test: each token makes two thread hand-offs (event loop → worker thread → event loop). When the machine is nearly idle, CPU cores sleep between tokens and wake slowly. With more clients, the CPU stays busier and awake. Batch-1 decode is CPU-bound (Day 1), so CPU wake-up and clock speed show up directly in TPOT.
- **C=16 got worse:** TPOT 8.0, 2.04 req/s, TTFT 7.1 s vs 4.9 s for the mock. It ran ~2 min into a sustained run, so laptop thermal throttling is a candidate. Rerun C=16 alone to see if it repeats.
- **Part C's capacity should come from part B's best closed-loop req/s (~2.8)**, not one user's E2E.
