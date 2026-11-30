# Week 1 · Build a tiny serving engine

**Days 1–7.** Goal: build the core of an LLM server myself on GPT-2 (124M), so that vLLM in Week 2 is a set of answers to problems I've already hit, not a black box.

The question this week answers: **when many users send requests at once, how should the server schedule the GPU?**

| Day | Work | Status |
|---|---|---|
| 1 | Anatomy of one request: prefill vs decode, TTFT / TPOT / ITL / E2E (`anatomy.py`) | ✅ |
| 2 | Load generator: async client, Poisson arrivals, concurrency sweep, p50/p95/p99, goodput (`../loadgen/`) | ✅ |
| 3 | Naive server: FastAPI + streaming, one request at a time (`naive_server.py`) | ✅ |
| 4 | Static batching: batch window, padding waste, head-of-line blocking (`static_server.py`) | ✅ |
| 5–6 | Continuous batching: a scheduler that adds and removes sequences at every decode step (`continuous_server.py`) | ✅ |
| 7 | Benchmark naive vs static vs continuous, charts, quiz ([README](README.md)) | ✅ |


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


## Day 4: Static batching (`static_server.py`)

Day 3's lesson: with one request at a time, more users only make the line longer, and the GPU sits idle ~60% of the time (batch-1 decode is overhead-bound). Static batching runs **several requests through the GPU together**: one decode step produces one token for *every* request in the batch.

```
Day 3 (naive), 4 requests:  [A ......... 457 ms][B ......... 457 ms][C .........][D .........]   D's first token: ~1.4 s
Day 4 (static), 4 requests: [A+B+C+D prefill together, then 63 steps together]                   everyone's first token: ~window + prefill
```

**"Static"** = the batch is fixed once it starts. Nobody joins mid-batch, and the batch runs until its **longest** request finishes.

### How the server works
- `completions()` puts each request in a queue and streams from that request's own output queue.
- One background task, `batcher()`, loops: `collect_batch()` → run `generate_batch()` for `max(max_tokens)` steps → after each step, hand every request its token. Only this task touches the GPU, so no lock is needed: the queue *is* the line.
- Knobs: `max_batch` (16) and the batch **window** (20 ms): how long to wait for more requests after the first one arrives.

### Padding: making different-length prompts into one tensor
A tensor is a rectangle, so shorter prompts are filled with padding, **on the left**, so every row's last real token is in the last column.

```
prompts [5, 6, 7] and [8, 9]:   ids  [[5, 6, 7],   mask [[1, 1, 1],   positions [[0, 1, 2],
                                      [0, 8, 9]]         [0, 1, 1]]              [0, 0, 1]]
```
The mask tells attention to ignore the padding. The positions number each row's *real* tokens from 0, so a prompt gets the same answer in a batch as alone.

### The three costs of static batching (what parts D and E measure)
- **Padding:** the GPU computes the pad tokens too. Prompts of 32 and 512 tokens in one batch → the short one is 94% padding.
- **Wasted slots:** a 16-token request in a batch with a 256-token one is done after 16 steps, but its slot keeps computing for 240 more.
- **Head-of-line blocking:** a request that arrives just after a batch starts waits for the **whole batch** to finish, however short the request.

### Tasks
- [ ] Read (~30 min):
  - Anyscale, [How continuous batching enables 23x throughput in LLM inference](https://www.anyscale.com/blog/continuous-batching-llm-inference): up to and including "Static batching" (the rest is Days 5–6)
  - Hugging Face, [Generation with LLMs: common pitfalls](https://huggingface.co/docs/transformers/llm_tutorial#common-pitfalls): "Wrong padding side"
- [x] Write predictions (below) **before** running
- [x] Fill in the 2 TODOs in `static_server.py`:
  - `generate_batch()`: Day 1's `generate_stream()` for B prompts at once, with padding, mask and positions (example in the docstring)
  - `collect_batch()`: the batching policy: when a batch starts and how many requests it takes (4 examples in the docstring)
- [x] Laptop **plugged in, Best performance mode**
- [x] `cd engine` → `python day4.py` (~5 min). It checks both TODOs first (`generate_batch` must give exactly the same tokens as serving each prompt alone), then starts the server → `day4.png`, `results/day4.json`
- [ ] Answer the questions, write "What I learned"

### Predictions (before running)
Setup facts. Day 3 naive server: TPOT 5.3–7.0 ms, capacity 2.2–2.8 req/s; with 16 users TTFT p50 7,095 ms and 130 tok/s. Day 4: max_batch 16, window 20 ms, same 256 → 64 workload. SLO: TTFT ≤ 500 ms, TPOT ≤ 50 ms.
_Filled in by Claude from reasoning (Nov 28), not measured. My own first guesses: 1 decode 1×, prefill "max_len×"; 2 TTFT same as Day 3's 1 user, TPOT 6, tok/s much more; 3 worse, "all 16 users' tokens must be processed"; 4 "after the batch ended"; 5 80%, 16-token requests wait longest "because they get padded"; 6 worse, "the first requests wait 250 ms more"._

1. **A.** Decode step with 16 sequences ≈ **1.1×** B=1 (overhead-bound: 16 rows cost the same kernel launches as 1). Prefill of 16 prompts ≈ **8×** one prompt (~100 ms vs ~12 ms). 4,096 tokens in one pass is finally real math, so prefill grows ~linearly (Day 1: ~0.025 ms per prompt token).
2. **B, 16 users:** TTFT p50 ≈ **125 ms** (up to 20 ms window + ~100 ms prefill of 16 prompts + a few ms HTTP), TPOT p50 ≈ **7 ms** (one step ~5.5 ms + sending 16 tokens per step from one event loop), tokens/s ≈ **1,800**: 16 × 64 = 1,024 tokens per batch of ~125 + 63 × 7 ≈ 570 ms. That's 14× Day 3's 130.
3. **B, 1 user:** **worse**, ≈ **31 ms** vs 11. Nobody else is coming, but `collect_batch()` waits the full 20 ms window for them anyway. Batching costs latency when there's nothing to batch.
4. **C, 2 req/s:** TTFT p50 ≈ **200 ms**, p99 ≈ **500 ms**, about the same as the naive server at this load. A batch of 1–2 requests runs ~450 ms and the server is busy most of the time. A request arriving mid-batch waits on average for **half the remaining batch**, ~225 ms, and nobody can join a running batch.
5. **D:** ≈ **44%** of decode slots are useful. In a batch of ~12 random requests, at least one 256 is almost certain (chance of none = (2/3)¹² ≈ 1%), so the batch runs **256 steps**. The average request wants (16 + 64 + 256) / 3 = 112 tokens → 112 / 256 ≈ 44%. **All three lengths wait about the same (~2 s TTFT)**: your wait depends on the batch that's *running* when you arrive (almost always 256 steps), not on your own length. The 16-token requests suffer most relative to their size: ~2 s of waiting for 16 tokens of work.
6. **E:** **worse**, by about the window: 250 ms window → TTFT ≈ +200 ms. During a ~500 ms batch at 6 req/s, ~3 requests pile up in the queue, and `collect_batch()` takes them immediately. The window only adds the few that arrive *during* it (250 ms × 6/s ≈ 1.5 more), and **everyone** in the batch waits for it. When the server is busy, the queue makes the batches, not the window.

### Predictions vs actual
_Actual = my run (Nov 28). Comments by Claude. ⚠️ Parts A and B ran in the **slow power state** (in-process B=1 step 12.3 ms vs 5.0 on Day 1); from part C on the laptop was fast again (TPOT ~7 ms at batch ~1.4). Ratios inside A and B still hold, absolute ms don't. Part D "fixed" is the same workload as B's C=16, run fast._

| # | Predicted (Claude) | Actual | |
|---|---|---|---|
| 1a | decode step at B=16 ≈ 1.1× B=1 | **1.09×** (and B=32: 0.99×) | ✅ |
| 1b | prefill of 16 ≈ 8× one | **5.7×** (106 vs 18.5 ms) | ✅ roughly |
| 2 | 16 users: TTFT 125 ms, TPOT 7 ms, 1,800 tok/s | slow B: **134 ms, 14.5 ms, 961 tok/s**. Fast (D fixed): **119 ms, 8.9 ms, 1,491 tok/s** | ✅ TTFT, ❌ TPOT/tok/s ~25% off |
| 3 | 1 user: worse, ~31 ms | **worse, 50 ms** (naive 11) | ✅ direction (slow prefill) |
| 4 | 2 req/s: TTFT p50 200, p99 500 | p50 **193**, p99 **866** | ✅ p50, ❌ p99 |
| 5a | ~44% of slots useful | **54%** | ✅ method right |
| 5b | all lengths wait about the same (~2 s) | 16: **2,634** · 64: **2,174** · 256: **2,621** ms | ✅ |
| 6 | longer window = worse by ~the window | W=0 **239** → W=250 **417** ms; batch only 2.9 → 4.3 | ✅ |

1. **Batching is nearly free for decode.** A step costs the same for 1 or 32 sequences (12.3 vs 12.1 ms), so tokens/s goes 82 → **2,636 (32×)**. Prefill is different: 16 × 256 = 4,096 tokens is real math, so it grows ~linearly (18 → 106 → 212 ms for 1 → 16 → 32).
2. **16 users: TTFT 7,095 → 119–134 ms (~55×), tok/s 130 → 961–1,491 (7–11×).** Same GPU, same model, only the scheduling changed.
3. **TPOT got worse with batching** (8.9 ms at B=16 fast vs ~5.5–7 alone): the step is a bit slower, and the event loop sends 16 SSE lines per step. Still far below the 50 ms SLO.
4. **p99 at 2 req/s was 866, not 500:** an unlucky request arrives right *after* a batch starts and waits for the whole of it (~750 ms), not half.
5. **54% instead of 44%:** this sample happened to have 44 of 96 requests at 256 tokens (avg 137 tokens, not 112): 137 / 256 = 54%. All 7 mixed batches ran the full 256 steps. **Prompt padding was also 54%**.
6. **Surprise, C=8 was worse than C=4 and C=16** (TTFT 472 ms, batch 4.6, same 5.3 req/s as C=4). The 8 users split into **two groups of ~4 that take turns**: group 2 arrives while group 1's batch runs, waits, then runs its own batch while group 1 waits. Once split, static batching never merges them, because nobody can join a running batch. C=16 got lucky: all 16 arrived within the first 20 ms window.

### Questions
1. Why does one decode step cost about the same for 1 and 16 sequences, while prefill gets ~linearly slower with more prompts? At what point would decode stop being "free"?
because decode genreates only 1 token. prefill is complete prompt with varying length
   - *Added:* right core. A decode step processes **1 token per sequence**, so 16 sequences = 16 tokens: almost no math. The step's time is **fixed costs paid once per step, whatever B is**: ~150 kernel launches from Python, and reading all 124M weights (~250 MB in bf16) from GPU memory. One read of the weights serves every row of the batch. Prefill is B × T tokens (16 × 256 = 4,096): now the math is the cost, so it grows ~linearly (18 → 106 → 212 ms).
     - **When decode stops being free:** when the per-row work outgrows the fixed costs. The per-row work is mostly reading each sequence's **KV cache**. GPT-2 stores ~36 KB per token, so 32 sequences × ~320 tokens ≈ 370 MB, already more than the weights. My test: B=64 took 18.8 ms vs 12 at B=32. For bigger models and longer contexts the limit is KV cache **memory**, which is exactly what vLLM's PagedAttention manages (Week 2).
2. With 16 users, static batching cut TTFT by a lot. But at low open-loop load its TTFT was worse than the naive server's. Explain it with a timeline of two requests arriving 100 ms apart.
because in closed loop 1 request is processed at a time. open loop is basically n no of requests can come but only 1 will be processed at a time and the others will have to wait
   - *Fixed:* that describes the **naive** server (Day 3), not static batching. Static batching *can* run many at once, but **only if they start together**. Timeline (TPOT ~7 ms, so one 64-token batch ≈ 460 ms):
     ```
     Static:  0 ms    A arrives -> window 20 ms -> batch [A] starts 20, A's first token ~32 ms
              100 ms  B arrives. A's batch is running and B can't join it
              480 ms  A's batch ends -> B taken + 20 ms window -> batch [B] starts 500 -> B's first token ~510 ms
                      B's TTFT ≈ 410 ms
     Naive:   A's first token 11 ms. B waits for A (ends ~457) -> B's first token ~470 -> TTFT ≈ 370 ms
     ```
     At low load requests rarely arrive together, so batches are size 1 (part C at 2 req/s: mean batch **1.4**) and static batching gives **no gain**. It only adds the window: 50 vs 11 ms at 1 user. And B still waits for A's *whole* batch, exactly like the naive server. Measured at 2 req/s: static 193 ms p50, naive ~70–240 ms around that rate. So "worse" is only clear at 1 user. At low load the honest answer is "no better, because nobody can join a running batch".
3. Part D: why do the 16-token requests wait about as long as the 256-token ones? What fraction of the GPU's work was wasted, and on what?
because they are in same batch and add padding. requets is over only when complete batch is over. gpu work is wasted on the padded data 
   - *Fixed:* half right. "Waits until the batch is over" ✅, but it's the batch that's **already running when you arrive**, not your own. And padding isn't why anyone waits. **TTFT = time before your batch starts.** All 7 mixed batches ran the full 256 steps (each had at least one 256-token request), so every new arrival waited for a 256-step batch to finish, whatever its own length. A 16-token request: E2E 2,817 ms, of which **2,634 (94%) was waiting** for ~200 ms of its own work.
     - **Wasted GPU work, two kinds:** **46% of decode slots** (24,576 slot-steps run, 13,152 useful) went to sequences that had **already finished** but stay in the batch until the longest is done. And **54% of prompt positions** in prefill were padding (32-token prompts padded to 512).
4. What does the batch window trade? Why did a longer window barely change the batch size in part E? (Hint: when the server is busy, where do the requests in the next batch come from?)
requests in next batch come from next request 
   - *Fixed:* it trades **latency for batch size**: everyone in the batch waits up to the window, hoping more requests arrive to share the steps. But when the server is busy, the next batch comes from the **queue that built up while the previous batch ran**. ~490 ms per batch × 6 req/s ≈ 3 requests waiting → mean batch **2.9 at W=0**, with no window at all. The window only adds what arrives *during* it: 6 req/s × 0.25 s = 1.5 more → **4.3 at W=250** (2.9 + 1.5 ≈ 4.4, matches). +1.5 requests per batch for +180 ms TTFT for everyone = a bad trade. A window only helps at **low** load, when the queue is empty and batches would be size 1. Even then it costs latency, and at low load there's spare capacity, so throughput doesn't matter.
5. What would a scheduler have to do differently to fix questions 2 and 3? (That's Days 5–6.)
do dynamic batching and batch prompts of similar lengths together
   - *Fixed:* careful with the name: "dynamic batching" (Triton's term, Week 3) means collecting requests within a window, which is basically what we built today. What fixes Q2 and Q3 is scheduling at **every decode step** ("iteration-level", i.e. **continuous batching**):
     - after each step, **remove** finished sequences right away → no wasted slots (Q3)
     - **add** waiting requests at the next step (prefill them and join the running batch) → B waits ~one step, not a whole batch (Q2), and the split groups at C=8 merge again
     - **Grouping by length** helps only with prompt padding. You can't group by *output* length, because you don't know it in advance (real requests stop at end-of-text, `max_tokens` is only a cap). Continuous batching doesn't need to know it.

### Results
GPT-2 bf16 on the RTX 3050, `static_server.py` (max_batch 16, window 20 ms); 256 → 64 tokens unless noted; SLO TTFT ≤ 500 ms, TPOT ≤ 50 ms. ⚠️ A and B in the slow power state, C–E fast.

![day4](day4.png)

**Checks:** ✅ prompts of 20, 100 and 256 tokens in one batch = the same 24 tokens as alone (fp32) · ✅ `collect_batch()` passes all 4 timed examples.

**A. In-process** (B copies of a 256-token prompt)

| B | prefill ms | decode step ms | step vs B=1 | tokens/s | GPU mem MiB |
|---|---|---|---|---|---|
| 1 | 18.5 | 12.25 | 1.00× | 82 | 287 |
| 2 | 19.9 | 12.39 | 1.01× | 161 | 320 |
| 4 | 31.8 | 12.46 | 1.02× | 321 | 390 |
| 8 | 72.1 | 12.45 | 1.02× | 643 | 524 |
| 16 | 106.3 | 13.34 | 1.09× | 1,199 | 796 |
| 32 | 211.6 | 12.14 | 0.99× | 2,636 | 1,340 |

**B. Closed loop** (n = max(32, 4C) requests per level)

| users C | req/s | tok/s | TTFT p50 | TTFT p99 | TPOT p50 | E2E p50 | SLO met | goodput | mean batch | GPU util | naive TTFT p50 | naive tok/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.19 | 76 | 50 | 71 | 12.5 | 836 | 100% | 1.19 | 1.0 | 33% | 11 | 149 |
| 2 | 2.70 | 173 | 56 | 69 | 12.7 | 860 | 100% | 2.70 | 2.0 | 40% | 379 | 166 |
| 4 | 5.28 | 338 | 54 | 66 | 12.6 | 843 | 100% | 5.28 | 4.0 | 34% | 1,109 | 168 |
| 8 | 5.29 | 339 | 472 | 908 | 13.1 | 1,307 | 50% | 2.65 | 4.6 | 35% | 2,458 | 181 |
| 16 | 15.02 | 961 | 134 | 179 | 14.5 | 1,045 | 100% | 15.02 | 16.0 | 44% | 7,095 | 130 |

**C. Open loop** (Poisson, 80 requests per rate; naive capacity ~2.2–2.8 req/s)

| rate | req/s | tok/s | TTFT p50 | TTFT p99 | TPOT p50 | E2E p50 | SLO met | goodput | mean batch | GPU busy |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1.80 | 115 | 193 | 866 | 7.3 | 754 | 80% | 1.44 | 1.4 | 72% |
| 4 | 3.58 | 229 | 244 | 550 | 7.7 | 707 | 90% | 3.22 | 1.9 | 89% |
| 8 | 6.80 | 435 | 269 | 571 | 7.8 | 757 | 89% | 6.04 | 3.6 | 94% |
| 16 | 12.41 | 794 | 343 | 603 | 7.6 | 826 | 82% | 10.24 | 6.7 | 94% |
| 24 | 17.29 | 1,107 | 407 | 663 | 8.2 | 954 | 65% | **11.24** | 10.0 | 96% |
| 32 | 18.30 | 1,172 | 585 | 1,073 | 9.0 | 1,147 | 35% | 6.41 | 11.4 | 97% |

**D. Mixed sizes** (16 users, 96 requests; prompts {32, 256, 512} × outputs {16, 64, 256})

| workload | req/s | tok/s | TTFT p50 | TTFT p99 | TPOT p50 | E2E p50 | SLO met | goodput | mean batch | slots used | prompt padding |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed 256 → 64 | 23.30 | 1,491 | 119 | 126 | 8.9 | 680 | 100% | 23.30 | 16.0 | 100% | 0% |
| mixed | 4.22 | 578 | 2,543 | 3,456 | 12.4 | 3,555 | 38% | 1.58 | 13.7 | 54% | 54% |

| mixed: output tokens | requests | TTFT p50 ms | E2E p50 ms |
|---|---|---|---|
| 16 | 30 | 2,634 | 2,817 |
| 64 | 22 | 2,174 | 2,938 |
| 256 | 44 | 2,621 | 5,586 |

**E. Batch window** (open loop 6 req/s, 60 requests)

| window | TTFT p50 | TTFT p99 | TPOT p50 | SLO met | goodput | mean batch |
|---|---|---|---|---|---|---|
| 0 ms | 239 | 540 | 7.4 | 90% | 5.27 | 2.9 |
| 25 ms | 261 | 554 | 7.2 | 83% | 4.82 | 2.9 |
| 100 ms | 428 | 688 | 8.0 | 63% | 3.66 | 3.5 |
| 250 ms | 417 | 813 | 7.1 | 63% | 3.70 | 4.3 |

**Open issues (Claude):**
- **Rerun A and B in the fast state** before Day 7: the comparison with Day 3 is unfair to static batching (Day 3 ran fast). D's "fixed" row is the fast C=16 number to use meanwhile.
- **Why did the laptop switch from slow to fast mid-run?** Both Day 3 (TPOT 7.0 at C=1, 5.3 at C=8) and today point to the CPU's power state. Worth checking: Windows power mode, and running `nvidia-smi -q -d CLOCK` during a slow run.


## Day 5: Continuous batching (`continuous_server.py`)

Day 4's static batching had two problems: **nobody can join a running batch** (a request arriving 100 ms late waits for the whole batch; 8 users split into two groups taking turns), and **finished requests keep their slot** (46% of decode work wasted). Continuous batching decides the batch at **every decode step**:

```
step 1:  A B C D
step 2:  A B C D E        <- E arrived: prefill it, then it decodes with everyone from the next step
...
step 9:  A C D E F        <- B finished and left at once; F took its slot
```

Also called **iteration-level scheduling** (the Orca paper, 2022). vLLM, TGI and TensorRT-LLM all work this way.

### How the server works
- `RunningBatch` (Claude's): the GPU state of every running request in one set of tensors: the KV cache of all rows, **left-padded** to a common length, plus mask, positions and each row's newest token.
  - `admit(r)`: prefill r's prompt **alone**, pad its KV cache into the batch → r's first token
  - `step()`: one decode step for everyone → one token per row
  - `remove(rows)`: drop those rows, and trim padding no row needs anymore
- `scheduler()` (**yours**): the loop that decides, every step, who joins and who leaves.
- No batch window: the queue fills the batch.

### Tasks
- [x] Read (~30 min):
  - Anyscale, [How continuous batching enables 23x throughput](https://www.anyscale.com/blog/continuous-batching-llm-inference): the rest of the article, from "Continuous batching" on
  - Orca paper, [Yu et al., OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/yu): abstract + Figure 1 / section 3.1 (iteration-level scheduling) only
- [x] Write predictions (below) **before** running
- [x] Fill in the TODO: `continuous_server.py` → `scheduler()` (4 steps and a mini timeline in its docstring)
- [x] Laptop plugged in (part A "fixed" still ran slow, see Predictions vs actual)
- [x] `cd engine` → `python day5.py` (~2 min). 5 in-process checks first (answers, join, leave, max_batch, idle), then the server vs Day 4 → `day5.png`, `results/day5.json`
- [x] Answer the questions (Q2 and Q5 answered by Claude). "What I learned" still to write, plus Days 3 and 4

### Predictions (before running)
Setup facts. Day 4 static (fast power state): mixed sizes TTFT p50 **2,543 ms** (16-token requests 2,634), goodput 1.58 req/s, 38% met the SLO; fixed 256 → 64 with 16 users: 23.3 req/s, TPOT 8.9 ms, ITL p99 11 ms; 8 users: TTFT 472 ms, mean batch 4.6 (two groups). A decode step costs ~the same for 1–16 rows; a batch-1 prefill of a 256-token prompt takes ~12–18 ms. Continuous: max_batch 16, newcomers are prefilled **one at a time**, and nobody decodes during a prefill.
1. **Mixed sizes:** TTFT p50 of the 16-token requests ≈ _2500__ ms. Goodput ≈ _5__ req/s, _70__% meet the SLO.
2. **Fixed 256 → 64, 16 users:** continuous throughput is better / the same / worse than static, because _better. because the requests that get completed are removed and new ones come in. So the token usage is not wasted__.
3. **8 users:** TTFT p50 ≈ _2500__ ms, mean batch ≈ _2500__.
4. **ITL p99** (the worst gap between two tokens) is better / the same / worse than static's ~11–18 ms, because ___. (Hint: what are the running requests doing while a newcomer prefills?)worse. because of your hint. the running reuqets wait for the prefill fo new one to complete 

### Predictions vs actual
_Actual = my run (Nov 29). Comments by Claude. ⚠️ Part A "fixed" (TPOT 16.9) and part B C=16 (TPOT 10.1) are the same workload but ran at very different speeds, most likely a power-state change during the run. Treat A fixed as suspect; rerun in Day 6._

| # | Predicted | Actual | |
|---|---|---|---|
| 1a | mixed: 16-token TTFT p50 ≈ 2,500 ms | **57 ms** (Day 4: 2,634) | ❌ that's the static number |
| 1b | goodput ≈ 5 req/s | **6.19** (Day 4: 1.58) | ✅ |
| 1c | 70% meet the SLO | **100%** (Day 4: 38%) | ❌ too low |
| 2 | fixed 256 → 64: better, slots aren't wasted | **worse**: 12.95 vs 23.3 req/s in A (suspect); C=16 in B: 21.6 vs static's fast 23.3 | ❌ |
| 3 | C=8: TTFT ≈ 2,500 ms, batch ≈ "2500" | **52 ms**, batch **8.0** (Day 4: 472 ms, 4.6) | ❌ |
| 4 | ITL p99 worse, running requests wait for the newcomer's prefill | **worse**: 30–103 ms vs static's 11–16 | ✅ |

1. **1 and 3 used the static mental model.** The whole point of continuous batching is that a newcomer joins at the **next step** (~10 ms), not after the running batch (~2.5 s). So TTFT ≈ queue wait (~0) + own prefill (~17 ms) + a few steps: **~50 ms for every length.** By-length TTFT is 52–57 ms for 16, 64 and 256: your length no longer decides your wait, and neither does anyone else's.
2. **100% met the SLO**, because TTFT dropped 45× and TPOT (17 ms) is still far below 50 ms.
3. **Fixed workload: there was no waste to remove.** All requests are 256 → 64, so in static batching everyone finishes on the same step and no slot sits idle. Continuous batching only wins when lengths differ. On uniform work it *pays*: every newcomer is a separate batch-1 prefill that stalls the whole batch, while static prefills 16 prompts in one pass (106 ms vs 16 × ~17 = ~270 ms).
4. **8 users: no more two groups.** A user who arrives while others run just joins: mean batch 8.0, TTFT 472 → 52 ms, req/s 5.3 → 14.0 (2.6×).
5. **ITL p99 ✅, right reason.** While a newcomer prefills, all running rows wait. If several newcomers arrive together (16 users finishing at once on the fixed workload), the gap is several prefills in a row: ITL p99 103 ms ≈ 6 prefills. That's Day 6's fix.

### Questions
1. Why does a newcomer now wait only about one step? What is its *worst-case* wait (hint: the batch is full)?
because it will only do its prefill and one decode and join the batch.  yes exactly worse case is batch fiull it has to wait unitil it gets space

*Fixed:* the scheduler checks the queue **between every decode step**, so a newcomer waits at most for the step that's running (~10 ms), plus its own prefill (~17 ms). It doesn't wait for a decode of its own: its first token comes from the prefill. That's why TTFT was ~50 ms for every length. *Added, worst case:* the batch is full, so it waits until **the running request with the fewest tokens left** finishes. If all 16 just started 256-token outputs, that's ~256 × 17 ms ≈ **4.4 s**. Then it also waits for any requests ahead of it in the queue.
2. Why did continuous batching fix Day 4's 8-user split into two groups?
unclear question

*Answered by Claude:* on Day 4, 4 users' requests started a batch, and the other 4 arrived a moment later. They couldn't join a running batch, so they waited and then ran **their own** batch, and the first 4 then waited for that one. Two groups of ~4 took turns, each idle half the time (mean batch 4.6, TTFT 472 ms). Continuous batching lets a late request **join at the next step**, so the second group merges into the first and never splits again: mean batch **8.0**, TTFT **52 ms**, 2.6× the req/s.
3. What happened to ITL p99, and why? Give two ways to make it smaller. (One of them is vLLM's **chunked prefill**, Week 2.)
because when a slot gets empty, new request comes and its prefill is done and others wait for its prefill to get completed
way to make better- dont wait for its prefill to complete and go ahed with decode of the batch. once its prefill completed, add it to the batch 

*Added:* ✅ the cause is right. It got as bad as **103 ms** because on the fixed workload all 16 requests finish at the same step, so ~16 newcomers arrive together and get **16 prefills in a row** (16 × ~17 ms), with every running row frozen. Three fixes:
- **Batch the admits** (Day 6): one prefill for all waiting newcomers (~100 ms once, instead of 16 × 17).
- **Chunked prefill** (vLLM, Week 2): split a prompt into chunks of ~512 tokens, and run one chunk *in the same forward pass* as the decode step. Running rows lose a few ms per step instead of freezing for the whole prefill. Your idea, "keep decoding while the prefill happens", is the spirit of this. On one GPU the two can't really run in parallel, so you **interleave** them.
- **Disaggregated prefill** (DistServe, Splitwise; vLLM supports it): prefill on *separate GPUs*, then ship the KV cache to the decode GPUs. That's your idea taken literally.
4. On the fixed 256 → 64 workload, was continuous faster or slower than static? When is static batching good enough?
will be faster. because TTFT less waits for only its prefill not prefill of all requets. and if request> batch, static wait for all to complete but dynamic will keep admitting as and when slot free
static batcing good when total requetss = batch size

*Fixed:* **slower** on the fixed workload (12.95 vs 23.3 req/s in A; the Day 6 three-way run measures it properly). Your reasons are true for the **mixed** workload, but on fixed 256 → 64 **all requests finish on the same step**, so static wastes nothing. Continuous only adds cost there: 16 one-at-a-time prefills (~270 ms with nothing decoding) instead of one batched prefill (~106 ms). *When static is good enough:* requests of **similar length that arrive together**, such as offline batch jobs, eval runs and embeddings. That's close to your "requests = batch size": the batch fills and empties together.
5. `RunningBatch` left-pads every row's KV cache to the longest row. What memory does that waste, and what does vLLM do instead? (A preview of **PagedAttention**, Week 2.)
not sure

*Answered by Claude:* every row gets KV slots up to the **longest row's** length. A 32-token request next to an 800-token one holds ~770 empty slots in every layer. GPT-2 stores 12 layers × (K + V) × 768 × 2 bytes ≈ **36 KB per token**, so that's ~27 MB of zeros for one short row. On Llama-8B (~128 KB per token) it would be ~100 MB. Also, whenever a longer request joins, **every row is re-padded and copied**. **vLLM's PagedAttention** stores the KV cache in fixed **blocks of 16 tokens**, taken from a shared pool as a request grows, with a per-request *block table* (like OS virtual memory pages). There's no padding, no copying when rows join or leave, and < 1 block wasted per request. So more requests fit in GPU memory, which means bigger batches.

### What I learned
_(yours: 3–5 lines)_

---

## Day 6: Batched prefill + the full benchmark (`continuous_server.py`, `day6.py`)

Day 5's continuous batching fixed the waiting, but newcomers were prefilled **one at a time** while every running row froze. 16 newcomers arriving together = 16 × ~17 ms ≈ 270 ms of no decoding (ITL p99 ~103 ms), which is why it **lost to static batching on the fixed workload**. Today: admit newcomers in **groups**, with one padded prefill per group, capped by a **prefill token budget**. Then benchmark all three servers in **one run**, so the power state is the same for all.

```
Day 5:  prefill A | prefill B | prefill C | prefill D | step | step ...     running rows frozen for 4 prefills
Day 6:  prefill A B C D (one pass)        | step | step ...                 frozen once, for ~one longer pass
```

### How it works
- `prefill_group(model, prompts)` (**yours**): the first half of Day 4's `generate_batch`: left-pad, mask, position_ids, one forward pass → (kv, mask, first tokens)
- `RunningBatch.admit_many(reqs)` (Claude's): calls `prefill_group`, merges the group into the running batch (same left-padding as Day 5's `admit`)
- `scheduler_batched(engine)` (**yours**): Day 5's loop plus a `waiting` deque: drain the queue → pick a group from the front (room left, ≤ `prefill_budget` prompt tokens, always at least one) → `admit_many` → evict, step, evict
- `POST /config {"admit": "one"|"batched", "max_batch", "prefill_budget"}`: day6.py switches between Day 5 and Day 6 behaviour on the same server

### Tasks
- [x] Read (~20 min): vLLM docs, [Optimization and tuning](https://docs.vllm.ai/en/latest/configuration/optimization.html): the **Chunked prefill** section and what `max_num_batched_tokens` / `max_num_seqs` do. These are today's `prefill_budget` and `max_batch`.
- [x] Predictions (below), **before** running
- [x] TODO 1: `prefill_group()` (~10 lines; my draft had the Day 4 bugs again, fixed by Claude)
- [x] TODO 2: `scheduler_batched()` (~20 lines; I started idle/room/admit, Claude completed it)
- [x] Plugged in, **Best performance**
- [x] `python day6.py` (~6–8 min): 6 in-process checks (prefill, merge, groups, idle, budget, join), then:
  - A: static vs one-at-a-time vs batched, on fixed and mixed
  - B: open-loop goodput vs arrival rate
  - C: `max_batch` 4 → 64
  - D: `prefill_budget` 256 → 4096
  - → `day6.png`, `results/day6.json`
- [x] Questions (all 5 answered by Claude, at my request). "What I learned" still to write

### Predictions (before running)
Setup facts. Prefill of one 256-token prompt ≈ 17 ms, of 16 at once ≈ 106 ms. A decode step ≈ the same cost for 1–16 rows; Day 4 part A: B=32 also flat. Static mixed capacity ≈ 4 req/s; Day 5 continuous mixed at 16 users: 6.2 req/s.
1. **A, fixed 256 → 64:** ITL p99 for batched ≈ _60__ ms (one-at-a-time: ~100 ms). Batched throughput vs static: better / same / worse? batched better
2. **B, open loop mixed:** static's goodput stops growing at ≈ _2__ req/s, batched's at ≈ __4_ req/s.
3. **C, max_batch 4 → 64 with 64 users:** tokens/s grows _16__× from 4 to 64. TPOT at 64 is _9__ ms (at 16: ~9 ms). Which max_batch gives the best goodput, and why?
4. **D, prefill_budget 256 → 4096:** as the budget grows, TTFT p50 goes up / down, and ITL p99 goes up / down. ttft up. itl down

### Predictions vs actual
_Actual = my run (Nov 29), fast power state for the whole run (static fixed 23.2 req/s = Day 4's fast number). Comments by Claude._

| # | Predicted | Actual | |
|---|---|---|---|
| 1a | fixed: batched ITL p99 ≈ 60 ms | **14.2 ms** (one-at-a-time 72, static 14.0) | ❌ better than predicted |
| 1b | batched throughput better than static | **worse, by 8%**: 21.4 vs 23.2 req/s | ❌ |
| 2a | static goodput stops growing at ≈ 2 req/s | never above **0.71**; at R=2 already only 28% meet the SLO | ✅ roughly |
| 2b | batched stops at ≈ 4 req/s | **100% SLO up to 8 req/s**, goodput peaks at **5.3** (R=8), capacity ~8.5 | ❌ too low |
| 3a | tok/s grows 16× from max_batch 4 → 64 | **3.7×** (603 → 2,251) | ❌ |
| 3b | TPOT at 64 ≈ 9 ms | **24.9 ms** (step 6.0 → 20.0 ms) | ❌ |
| 3c | best goodput: (blank) | **max_batch 64**: 32 req/s, 92% SLO | — |
| 4a | bigger budget: TTFT up | **up**: 41 → 114 ms | ✅ |
| 4b | bigger budget: ITL down | 30 → 34 → 44 → 26 → **14** ms: up, then **down** | ✅ end to end, see 5 |

1. **Batched admits fixed the stall:** on fixed, ITL p99 went 72 → **14 ms**, the same as static. 16 newcomers now cost one ~100 ms pass instead of 16 × 17 ms. And it arrives right when the old batch has just finished, so it freezes almost nobody.
2. **Static still wins the uniform workload by 8%.** Its TPOT is 8.9 vs 9.9 ms: continuous pays every step for bookkeeping (mask concat, rebuilding the cache after every join/leave, the Python scheduler pass). With identical requests there's nothing for continuous to win back. On **mixed** it's 6.9 vs 4.0 req/s and 100% vs 33% SLO. **Use continuous unless your traffic is uniform.**
3. **On mixed, batching admits barely helped** (6.98 vs 6.87 req/s, ITL p99 74 → 54). The average group was only **2.2**: users finish at different times, so newcomers arrive one by one, and there's little to batch. The remaining 54 ms comes from **512-token prompts**, ~40 ms each to prefill. Batching can't shorten one long prompt. **Chunked prefill can:** it splits the prompt across several steps.
4. **Open loop:** static misses the SLO even at **2 req/s**: TTFT p50 895 ms, waiting for 256-token batches. Batched stays at 100% up to 8 req/s, then breaks at 12 (54%). That's when the batch is full (11.2 of 16), new arrivals **queue**, and TTFT p99 jumps to 2.6 s. Same lesson as Day 2: goodput peaks below capacity.
5. **max_batch: the decode step stops being free past 16.** The step time goes 6.0 / 6.1 / 8.4 / 11.7 / **20.0 ms** for 4 / 8 / 16 / 32 / 64 rows. Up to ~16 the step is overhead-bound (Day 4). Past that, there's real work: 64 rows × 12 layers of attention over ~300 tokens, plus bigger matmuls. So tok/s grows only 3.7×, not 16×, and TPOT triples (8.7 → 24.9). **But goodput is best at 64**, because with 64 users, a small max_batch makes everyone **queue**: TTFT at mb=4 is 6.3 s. TPOT 25 ms is still under the 50 ms SLO. **The right max_batch is the largest one whose TPOT still meets the SLO** (and, on a real GPU, fits in KV memory).
6. **ITL p99 jumps to 123–141 ms at max_batch 32–64:** budget 4096 = 16 prompts per pass ≈ 110 ms, and now **32–64 running rows** freeze for it. Bigger batch = more requests hurt by each prefill.
7. **D surprise: the biggest budget had the *lowest* ITL p99** (14 ms at 4096, vs 44 at 1024). With 16 users on a uniform workload, everyone finishes on the same step and re-arrives together:
   - **Budget 4096:** all ~16 are admitted in 1–2 passes while the batch is **empty**, so the big prefill freezes nobody.
   - **Budget 1024:** they trickle in 4 at a time over 4 passes, and each pass freezes the ones already admitted. More freezes per request, so a worse p99.
   - On **mixed or open-loop** traffic, arrivals aren't synchronized, and a big budget *does* hurt: max_batch 64 above, mixed max prefill 162 ms.
   - **The benchmark's workload shape decided the answer.** Always test with traffic that looks like production.
8. **Budget vs throughput:** 17.6 → 22.1 req/s as the budget grows. A small budget means more, smaller prefill calls (each with fixed overhead), and more decode steps that run before the batch is full again.

### Questions
1. Why does one prefill of 16 prompts cost ~100 ms when 16 separate ones cost ~270 ms? (Think Day 4 part A: what is overhead-bound and what is compute-bound?)

*Answered by Claude:* a 256-token prefill alone doesn't fill the GPU. A big part of its ~17 ms is **fixed cost**: ~200 kernel launches, Python, reading the weights. One pass for 16 prompts pays that fixed cost **once**, and only the real math grows. 4,096 tokens finally make the matmuls big enough to keep the GPU busy. 16 separate prefills pay the fixed cost 16 times. Same reason a decode step is flat from 1 to 16 rows: batching shares the overhead.

2. In C, what happens to TPOT as max_batch grows past 16, and why does a decode step stop being "free"? What would you set max_batch to for the 50 ms TPOT SLO?

*Answered by Claude:* TPOT goes 8.7 → 14.0 → **24.9 ms** at 16 / 32 / 64. Up to ~16 rows the step is overhead-bound: the GPU waits on launches, so extra rows ride along for free. Past that, there's real work: the matmuls get 64 rows tall, and attention reads every row's KV cache (64 × ~300 tokens × 12 layers), so the step time (6 → 20 ms) grows with the batch. For the **50 ms TPOT SLO**: the largest max_batch with TPOT p99 < 50 ms. Here TPOT ≈ 25 ms at 64, so likely ~96–128 (TPOT roughly doubles per doubling of the batch). Then check that TTFT and KV-cache memory still fit, and leave headroom for long prompts. On this workload, **64 had by far the best goodput** (32 req/s vs 2 at max_batch 16): a small batch makes 64 users queue for seconds.

3. In D, explain each end of the trade-off: what does a small budget cost, and what does a big one cost? Did anything in D surprise you?

*Answered by Claude:* **small budget**: short freezes for running rows, but newcomers are admitted a few per pass. The last ones wait more passes (TTFT p99), there are more prefill calls with fixed overhead each, and the batch runs below full for longer (17.6 vs 22.1 req/s). **Big budget**: newcomers all start at once (fewer passes, more throughput), but one big prefill (~100 ms for 16 × 256) **freezes every running row** (ITL spike). **Surprise:** on this test, the biggest budget had the *lowest* ITL p99 (14 ms). 16 users on a uniform workload finish together and come back together, so the big prefill runs while the batch is **empty** and freezes nobody. A small budget admitted them 4 at a time, freezing the earlier ones 3 more times. With real, unsynchronized traffic a big budget hurts (part C: 141 ms at max_batch 64). Lesson: the benchmark's traffic shape can flip the answer.

4. B: at what arrival rate does each server stop meeting the SLO? Why does static collapse so much earlier?

*Answered by Claude:* **static** misses it from the lowest rate tested: 28% met at **2 req/s**, TTFT p50 895 ms. **Batched** holds 100% up to **8 req/s**, then drops to 54% at 12, when the batch is full (11 of 16) and new arrivals queue. Static collapses early because a newcomer can't join a running batch. With mixed sizes the running batch almost always contains a 256-token request (~3 s), so TTFT ≈ waiting for the rest of that batch, at **any** load. Continuous lets a newcomer in at the next step, so TTFT only grows once there's no free slot.

5. You're now the on-call for this server. Users complain "the first word takes forever" (TTFT), and a different group says "it stutters mid-answer" (ITL). Which knob do you turn for each, and what does the other group lose?

*Answered by Claude:*
- **TTFT complaints** mean newcomers are waiting for a slot or for their turn to prefill. Raise **max_batch** (more slots, less queueing) and/or the **prefill budget** (admit more per pass). The cost goes to the **ITL group**: a bigger batch makes every step slower (TPOT 9 → 25 ms from 16 → 64), and bigger prefills freeze more running rows for longer (ITL p99 up to 141 ms).
- **ITL complaints** mean running requests freeze during prefills. **Lower the prefill budget** (shorter freezes) or turn on **chunked prefill** (vLLM: prefill chunks share each step with decodes, so no freeze, just slightly slower steps). The cost goes to the **TTFT group**: newcomers are admitted more slowly.
- If **both** are bad at once, no knob fixes it: the server is past capacity (part B at 12+ req/s). Add replicas, or a faster GPU or model, or move prefill to separate GPUs (disaggregated prefill).

### What I learned
_(yours: 3–5 lines)_

---

## Day 7: Write-up + Week 1 quiz

- [x] [`README.md`](README.md): naive vs static vs continuous in one table, and what each step fixed and cost
- [x] Week 1 quiz (Nov 29–30, answered by voice, no notes): **6.75 / 10**
- [ ] "What I learned" for Days 3–6

### Quiz
| # | Topic | Score | What was missing |
|---|---|---|---|
| 1 | The 4 latency metrics, and which phase each reflects | ¾ | **E2E** forgotten. **TTFT = queue wait + prefill**: with 16 naive users, 7,095 ms of TTFT was almost all waiting |
| 2 | Prefill is 0.2% of time → what to optimize | 1 | — (decode, by batching) |
| 3 | Naive, 8 users: user 8's TTFT, throughput | 1 | ≈ 7 × 330 ms ≈ 2.3 s; ~3 req/s whatever the number of users. "One at a time", not "one per second" |
| 4 | Open loop below capacity: why p99 ≫ p50 | 0 | **Bursts:** random arrivals clump. Most requests find the server idle (p50 ~20 ms); one arriving right behind another waits a whole service time (~330 ms) = the p99. Same miss as Day 2 |
| 5 | Little's law, 20 req/s × 0.8 s | ¾ | L = 16 ✅. The implication: you need **≥ 16 slots (max_batch)** to sustain it, or requests queue and TTFT grows |
| 6 | Why decode at B=16 ≈ B=1, and not at B=64 | ½ | Not "GPU parallelism" in general: a step at small B is **overhead-bound**. ~200 kernel launches and reading all weights once per step are paid **once for all rows**, and the extra rows' math is tiny. At 64 the math (64-row matmuls, attention over every row's KV cache) finally outweighs that overhead (step 6 → 20 ms). **Not memory**: 64 rows of GPT-2 KV ≈ 0.7 GB of 8 GB |
| 7 | Two problems of static batching, with numbers | ¾ | Right ideas, no numbers: **wasted slots** (54% used on mixed) and **no joining** (head-of-line blocking: ~2.5 s TTFT for every length; 8 users split into 2 groups) |
| 8 | Why continuous lost on fixed 256 → 64; when to pick static | ¾ | Batch was 16, not 56. Uniform requests finish together, so static wastes nothing, and continuous pays per-step bookkeeping + newcomer prefills (8% fewer req/s). Pick static for uniform, arriving-together work: offline batch jobs, evals, embeddings |
| 9 | Why left padding | ½ | Every row's newest token must be at the **same right-edge column**: decode appends there, and logits are read from the last column. Right padding leaves gaps and reads padding logits |
| 10 | On-call: "it stutters" (ITL) | ¾ | Cause ✅ (newcomers' prefills freeze decode), fixes ✅ (batched/budgeted prefill, chunked prefill). Missing: the knob (**lower the prefill budget / chunk size**) and its cost (**newcomers' TTFT goes up**) |

**Pattern:** the queueing questions improved (Q3, Q5), but **bursts (Q4)** have now been missed twice. "Why is it slow" answers still drift to GPU capacity (Q6: "the GPU cannot hold it") when the answer is overhead vs real work. Review before Week 2: Day 2 notes 3–4, Day 4 note 1, Day 6 note 5.
