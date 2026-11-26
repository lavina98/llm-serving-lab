"""Latency metrics for LLM serving, shared by every experiment in this repo.

  request_metrics()  one request's timestamps -> TTFT, TPOT, ITL, E2E    (Day 1, moved here on Day 2)
  summarize()        many requests -> percentiles, throughput, goodput   (Day 2)
"""
import numpy as np


def request_metrics(t_arrival: float, token_times: list[float]) -> dict:
    """Turn one request's timestamps into the latency metrics, all in MILLISECONDS.

        t_arrival:   time.perf_counter() when the request arrived (seconds)
        token_times: time.perf_counter() when each output token was ready, in order (seconds)
        returns:     {"ttft_ms": float, "tpot_ms": float, "itl_ms": list[float], "e2e_ms": float, "n_tokens": int}

      - ttft = first token time - arrival
      - e2e  = last token time - arrival
      - itl  = the gaps between consecutive token times: n tokens -> n - 1 gaps
      - tpot = (e2e - ttft) / (n - 1). With only 1 token there are no gaps: use 0.0
      seconds -> ms: x 1000

      Example: arrival 0.0, tokens at 0.020, 0.025, 0.031 (seconds)
               -> ttft 20, itl [5, 6], e2e 31, tpot (31 - 20) / 2 = 5.5, n_tokens 3
    """
    n = len(token_times)
    ttft = (token_times[0] - t_arrival) * 1000                 # seconds -> ms
    e2e = (token_times[-1] - t_arrival) * 1000
    itl = [(token_times[i+1] - token_times[i]) * 1000 for i in range(0, n - 1)]
    tpot = (e2e - ttft) / (n - 1) if n > 1 else 0.0            # 1 token -> no gaps
    return {
        "ttft_ms": ttft,
        "tpot_ms": tpot,
        "itl_ms": itl,
        "e2e_ms": e2e,
        "n_tokens": n,
    }


def dist(xs: list[float]) -> dict | None:
    """Summary of a list of latencies: mean, p50, p90, p99, max. None if the list is empty."""
    if not xs:
        return None
    a = np.asarray(xs, dtype=float)
    return {"mean": float(a.mean()), "p50": float(np.percentile(a, 50)), "p90": float(np.percentile(a, 90)),
            "p99": float(np.percentile(a, 99)), "max": float(a.max())}


# ---------------------------------------------------------------- YOUR PART

def summarize(records: list[dict], duration_s: float, slo_ttft_ms: float, slo_tpot_ms: float) -> dict:
    """TODO: turn a whole benchmark run (many requests) into the numbers a serving benchmark reports.

        records:     one dict per request. A successful one has "ok": True plus request_metrics()'s keys
                     ("ttft_ms", "tpot_ms", "itl_ms", "e2e_ms", "n_tokens"); a failed one is {"ok": False, "error": ...}
        duration_s:  wall time of the run, first request sent -> last request finished (seconds)
        slo_*:       the service-level objective. A request is GOOD if it succeeded AND
                     ttft_ms <= slo_ttft_ms AND tpot_ms <= slo_tpot_ms

        returns a dict with:
          "n_requests"         all records
          "n_ok"               successful records
          "req_per_s"          successful requests / duration_s                       (request throughput)
          "output_tok_per_s"   sum of n_tokens over successful requests / duration_s  (token throughput)
          "ttft_ms"            dist([one TTFT per successful request])
          "tpot_ms"            dist([one TPOT per successful request])
          "e2e_ms"             dist([one E2E per successful request])
          "itl_ms"             dist(EVERY gap of EVERY successful request, pooled into one flat list)
          "slo_attainment"     good requests / ALL requests  (a failed request counts as not good)
          "goodput_req_per_s"  good requests / duration_s

      dist() (above) does the percentiles for you.

      Why pool the ITLs instead of taking one value per request? TPOT gives each REQUEST one vote
      (request-weighted); pooled ITL gives each GAP one vote, so long responses count more (token-weighted).
      p99 ITL answers "how often does ANY user see a stutter?", which a per-request average hides.
      Flattening a list of lists:  [g for r in ok for g in r["itl_ms"]]

      Example: 2 ok requests, duration 2.0 s, SLO ttft <= 100 ms and tpot <= 10 ms
        r1: ttft 50,  tpot 8,  itl [8, 8],     n_tokens 3   -> good
        r2: ttft 150, tpot 9,  itl [9, 9, 9],  n_tokens 4   -> not good (TTFT too slow)
        -> req_per_s 1.0, output_tok_per_s 3.5, itl_ms pooled = [8, 8, 9, 9, 9],
           slo_attainment 0.5, goodput_req_per_s 0.5
    """
    success =0
    n_tokens =0
    ttft_ms =[]
    tpot_ms=[]
    e2e_ms=[]
    itl_ms=[]
    good =0

    for element in records:
        if element["ok"] == True:
            success +=1
            n_tokens += element["n_tokens"]
            ttft_ms.append(element["ttft_ms"])
            tpot_ms.append(element["tpot_ms"])
            e2e_ms.append(element["e2e_ms"])
            for el in element["itl_ms"]:
                itl_ms.append(el)
            if element["ttft_ms"] <= slo_ttft_ms and element["tpot_ms"] <= slo_tpot_ms:
                good +=1


    return {
        "n_requests": len(records),
        "n_ok": success,
        "req_per_s": success/duration_s,
        "output_tok_per_s" : n_tokens/duration_s,
        "ttft_ms" : dist(ttft_ms),
        "tpot_ms": dist(tpot_ms),
        "e2e_ms": dist(e2e_ms),
        "itl_ms": dist(itl_ms),
        "slo_attainment": good/len(records),
        "goodput_req_per_s": good/duration_s


    }
