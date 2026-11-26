# Week 1 · Build a tiny serving engine

**Days 1–7.** Goal: build the core of an LLM server myself on GPT-2 (124M), so that vLLM in Week 2 is a set of answers to problems I've already hit, not a black box.

The question this week answers: **when many users send requests at once, how should the server schedule the GPU?**

| Day | Work | Status |
|---|---|---|
| 1 | Anatomy of one request: prefill vs decode, TTFT / TPOT / ITL / E2E (`anatomy.py`) | ✅ |
| 2 | Load generator: async client, Poisson arrivals, concurrency sweep, p50/p95/p99, goodput (`../loadgen/`) | ✅ |
| 3 | Naive server: FastAPI + streaming, one request at a time | |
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
