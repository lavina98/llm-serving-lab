"""Day 21: the serving stack in Docker Compose - gateway + vLLM + Prometheus + Grafana, one command.

  check - your Dockerfile (builds, runs), your `gateway` service in docker-compose.yml, your 2 alert rules
          (promtool: valid, quiet when healthy, firing when overloaded)
  A. COLD START: `docker compose up` from nothing. When is each service running, when healthy, in what order?
  B. IS IT THE SAME IN CONTAINERS? 1 user direct to vLLM vs through the gateway, and capacity C (64 users),
     compared with Day 20 (same model, same settings, no containers)
  C. THE DAY 20 SPIKE THROUGH THE STACK ('little' policy) while Prometheus evaluates the alerts:
     when does each alert go pending -> firing -> resolved?
  D. CRASH DRILL: steady traffic at 0.5 C; at 20 s vLLM's engine process is killed (what a GPU fault /
     out-of-memory kill looks like). Who notices, how fast, how many requests fail, how long until healthy?
  -> day21.png, results/day21.json, logs/day21_*

YOUR PART: gateway/Dockerfile, the `gateway` service in docker-compose.yml, GatewayShedding and GatewayWaitHigh
in prometheus/alerts.yml.

Run (Windows, from stack/):  python day21.py     (~15 min, plugged in; the stack stays up afterwards:
Grafana http://localhost:3000, Prometheus http://localhost:9090/alerts; stop with `python day21.py --down`)
"""
import asyncio
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "loadgen"))
sys.path.insert(0, str(ROOT / "gateway"))
from loadgen import HEADER, Workload, row, run, run_closed  # noqa: E402
from day20 import GatewaySampler, good, run_spike, summarize_spike  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
RESULTS, LOGS = HERE / "results", HERE / "logs"
VLLM_URL, GW_URL, PROM_URL = "http://127.0.0.1:8000", "http://127.0.0.1:9000", "http://127.0.0.1:9090"
NAME, SLOTS = "qwen", 64
WL = dict(prompt_len=64, max_tokens=256)
SLO_TTFT_MS, SLO_TPOT_MS = 2000, 50
PHASES = ((0.6, 20), (1.6, 40), (0.6, 40))   # Day 20's spike
CRASH_RATE, CRASH_AT_S, CRASH_LEN_S = 0.5, 20, 150
PROJECT = "stack"
SERVICES = ("vllm", "gateway", "prometheus", "grafana")
MY_ALERTS = ("GatewayShedding", "GatewayWaitHigh")


def wsl_path(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    return f"/mnt/{s[0].lower()}{s[2:]}"


def sh(cmd: list[str], timeout=600, check=False) -> subprocess.CompletedProcess:
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)[:120]} failed:\n{(r.stdout + r.stderr)[-2000:]}")
    return r


def compose(args: str, timeout=900, check=True) -> subprocess.CompletedProcess:
    """docker compose, run inside WSL: ${HOME}/models in the compose file must be WSL's home."""
    return sh(["wsl", "-e", "bash", "-lc", f"cd '{wsl_path(HERE)}' && docker compose -p {PROJECT} {args}"],
              timeout, check)


def compose_popen(args: str, log) -> subprocess.Popen:
    return subprocess.Popen(["wsl", "-e", "bash", "-lc", f"cd '{wsl_path(HERE)}' && docker compose -p {PROJECT} {args}"],
                            stdout=log, stderr=subprocess.STDOUT)


def states() -> dict:
    """{service: 'running (healthy)' | 'running (health: starting)' | 'exited (137)' | 'restarting' | ...}"""
    r = sh(["docker", "ps", "-a", "--filter", f"label=com.docker.compose.project={PROJECT}", "--format",
            '{{.Label "com.docker.compose.service"}}|{{.State}}|{{.Status}}'], 20)
    out = {}
    for line in r.stdout.splitlines():
        svc, state, status = (line.split("|") + ["", ""])[:3]
        health = re.search(r"\((healthy|unhealthy|health: starting)\)", status)
        out[svc] = state + (f" ({health.group(1)})" if health else "")
    return out


# ---------------------------------------------------------------- checks

def build_gateway(tag: str) -> subprocess.CompletedProcess:
    """docker build, up to 3 tries: PyPI requests from inside Docker sometimes stall here (1 in ~8 took 35 s)."""
    for attempt in range(3):
        r = sh(["docker", "build", "-q", "-t", tag, str(ROOT / "gateway")], 900)
        if r.returncode == 0:
            return r
        print(f"  (docker build failed, attempt {attempt + 1}/3; retrying)", flush=True)
    return r


def check_dockerfile() -> bool:
    text = (ROOT / "gateway" / "Dockerfile").read_text(encoding="utf-8")
    if re.search(r"^\s*TODO", text, re.M):
        print("Dockerfile:     ❌ TODO not done yet (gateway/Dockerfile)")
        return False
    r = build_gateway("llm-gateway:check")
    if r.returncode != 0:
        print(f"Dockerfile:     ❌ docker build failed:\n{(r.stdout + r.stderr)[-1500:]}")
        return False
    h = sh(["docker", "run", "--rm", "llm-gateway:check", "--help"], 60)
    if "--upstream" not in h.stdout:
        print(f"Dockerfile:     ❌ builds, but `docker run <image> --help` didn't print gateway.py's flags. Is the "
              f"ENTRYPOINT `python gateway.py` in exec form?\n{(h.stdout + h.stderr)[-800:]}")
        return False
    size = int(sh(["docker", "image", "inspect", "-f", "{{.Size}}", "llm-gateway:check"]).stdout.strip() or 0)
    print(f"Dockerfile:     ✅ builds, runs gateway.py ({size / 1e6:.0f} MB image)")
    return True


def check_compose() -> bool:
    r = compose("config --format json", 120, check=False)
    if r.returncode != 0:
        print(f"compose:        ❌ `docker compose config` failed:\n{r.stderr[-1500:]}")
        return False
    gw = json.loads(r.stdout)["services"].get("gateway")
    if not gw:
        print("compose:        ❌ no `gateway` service yet (stack/docker-compose.yml)")
        return False
    cmd = gw.get("command") or []
    cmd = " ".join(cmd) if isinstance(cmd, list) else str(cmd)
    flag = lambda name: (re.search(rf"--{name}[= ](\S+)", cmd) or [None, None])[1]  # noqa: E731
    ports = [(str(p.get("published")), int(p.get("target", 0))) for p in gw.get("ports", [])]
    problems = []
    if not str((gw.get("build") or {}).get("context", "")).replace("\\", "/").rstrip("/").endswith("gateway"):
        problems.append("build: should be the gateway/ folder (../gateway)")
    up = flag("upstream") or ""
    if "vllm:8000" not in up:
        problems.append(f"--upstream is {up or 'missing'}: from inside the stack vLLM is http://vllm:8000")
    if flag("host") != "0.0.0.0":
        problems.append("--host 0.0.0.0 missing: the gateway would only listen inside its own container")
    if flag("policy") != "little":
        problems.append("--policy little")
    if ("9000", 9000) not in ports:
        problems.append(f"ports: publish 9000:9000 (got {ports})")
    if (gw.get("depends_on") or {}).get("vllm", {}).get("condition") != "service_healthy":
        problems.append("depends_on: vllm with condition: service_healthy")
    if not (gw.get("healthcheck") or {}).get("test"):
        problems.append("healthcheck: missing")
    if gw.get("restart") != "unless-stopped":
        problems.append("restart: unless-stopped")
    if problems:
        print("compose:        ❌ gateway service:\n" + "\n".join(f"                  - {p}" for p in problems))
        return False
    print(f"compose:        ✅ gateway: build ../gateway, upstream {up}, waits for vllm healthy, port 9000")
    return True


def promtool(args: list[str]) -> subprocess.CompletedProcess:
    return sh(["docker", "run", "--rm", "-v", f"{HERE / 'prometheus'}:/p", "-w", "/p", "--entrypoint", "promtool",
               "prom/prometheus:latest", *args], 120)


def _alert_test(name, series, eval_s, expect_none_file):
    """Writes a promtool unit test that EXPECTS NO ALERT. Returns True if the alert stayed quiet."""
    test = {"rule_files": ["alerts.yml"], "evaluation_interval": "1s",
            "tests": [{"interval": "1s", "input_series": series,
                       "alert_rule_test": [{"eval_time": f"{eval_s}s", "alertname": name, "exp_alerts": []}]}]}
    f = HERE / "prometheus" / expect_none_file
    f.write_text(json.dumps(test), encoding="utf-8")                # JSON is valid YAML
    try:
        return promtool(["test", "rules", expect_none_file]).returncode == 0
    finally:
        f.unlink(missing_ok=True)


def check_alerts() -> bool:
    text = (HERE / "prometheus" / "alerts.yml").read_text(encoding="utf-8")
    if re.search(r"^\s*(expr|for):\s*TODO", text, re.M):
        print("alerts:         ❌ TODO not done yet (stack/prometheus/alerts.yml)")
        return False
    r = promtool(["check", "rules", "alerts.yml"])
    if r.returncode != 0:
        print(f"alerts:         ❌ promtool check rules:\n{(r.stdout + r.stderr)[-1500:]}")
        return False
    lab = '{job="gateway",instance="gateway:9000"}'
    healthy = [{"series": f"gateway_admitted_total{lab}", "values": "0+10x200"},
               {"series": f"gateway_rejected_total{lab}", "values": "0x200"},
               {"series": f"gateway_estimated_wait_seconds{lab}", "values": "0.2x200"},
               {"series": f"gateway_queue_length{lab}", "values": "2x200"}]
    # overload from 20 s: 10/s admitted, 6/s rejected (37%), queue 15, estimated wait 1.5 s
    overload = [{"series": f"gateway_admitted_total{lab}", "values": "0+10x200"},
                {"series": f"gateway_rejected_total{lab}", "values": "0x20 6+6x180"},
                {"series": f"gateway_estimated_wait_seconds{lab}", "values": "0.2x20 1.5x180"},
                {"series": f"gateway_queue_length{lab}", "values": "2x20 15x180"}]
    ok = True
    for name in MY_ALERTS:
        quiet = _alert_test(name, healthy, 120, f"_check_{name}_healthy.yml")
        fired = not _alert_test(name, overload, 120, f"_check_{name}_overload.yml")
        good_ = quiet and fired
        ok &= good_
        print(f"alert {name}:".ljust(16), "✅ quiet when healthy, fires under overload (by 100 s)" if good_ else
              f"❌ {'fires when healthy (10 req/s, 0 rejected, wait 0.2 s)' if not quiet else ''}"
              f"{' and ' if (not quiet and not fired) else ''}"
              f"{'never fires under overload (37% rejected, wait 1.5 s, for 100 s)' if not fired else ''}")
    return ok


def check_mine() -> bool:
    results = [check_dockerfile(), check_compose(), check_alerts()]
    return all(results)


# ---------------------------------------------------------------- A. cold start

def free_ports():
    """Day 12's Prometheus/Grafana use the same ports; a WSL vLLM would hold 8000."""
    sh(["docker", "compose", "-p", "observability", "down"], 120)
    sh(["wsl", "-e", "bash", "-lc", "pkill -INT -f '[v]llm.entrypoints'; sleep 3; pkill -9 -f '[v]llm.entrypoints'; "
        "pkill -9 -f 'VLLM::'; true"], 60)


def part_a() -> dict:
    print("\nA. COLD START: docker compose up (vLLM's compile cache volume is wiped first)\n")
    free_ports()
    compose("down -v", 300, check=False)                     # from nothing: no containers, no volumes
    LOGS.mkdir(exist_ok=True)
    t0 = time.time()
    r = build_gateway(f"{PROJECT}-gateway")             # the name compose gives a built service's image:
    if r.returncode != 0:                               # `up` (without --build) then uses it as is
        raise RuntimeError(f"gateway image build failed:\n{(r.stdout + r.stderr)[-1500:]}")
    build_s = time.time() - t0
    print(f"  gateway image built in {build_s:.0f} s", flush=True)
    log = open(LOGS / "day21_up.log", "w", encoding="utf-8")
    t0 = time.time()
    p = compose_popen("up -d", log)
    first = {s: {} for s in SERVICES}                         # service -> {state: first time seen}
    timeline = []
    while time.time() - t0 < 900:
        now = time.time() - t0
        st = states()
        timeline.append((round(now, 1), st))
        for svc, s in st.items():
            first.setdefault(svc, {}).setdefault(s, round(now, 1))
        if "healthy" in st.get("gateway", "") and "unhealthy" not in st.get("gateway", "") and p.poll() is not None:
            break
        if p.poll() not in (None, 0):
            raise RuntimeError("docker compose up failed, see stack/logs/day21_up.log")
        time.sleep(1)
    else:
        raise RuntimeError("stack not healthy within 15 min (see `docker compose -p stack logs vllm`)")
    total = time.time() - t0
    for svc in SERVICES:
        f = first.get(svc, {})
        run_t = min((t for s, t in f.items() if s.startswith("running")), default=None)
        healthy = next((t for s, t in f.items() if s == "running (healthy)"), None)
        print(f"  {svc:>10}: running at {run_t if run_t is not None else '-':>5} s, "
              f"healthy at {healthy if healthy is not None else '- (no healthcheck)':>5}"
              + ("" if healthy is None else " s"), flush=True)
    print(f"  stack ready (gateway healthy) {total:.0f} s after `up`", flush=True)
    return {"build_s": build_s, "ready_s": total, "first": first}


def wait_prometheus(timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            r = httpx.get(f"{PROM_URL}/api/v1/targets", timeout=3).json()
            ups = {t["labels"]["job"]: t["health"] for t in r["data"]["activeTargets"]}
            if ups.get("vllm") == "up" and ups.get("gateway") == "up":
                return
        except (httpx.HTTPError, KeyError, ValueError):
            pass
        time.sleep(1)
    raise RuntimeError("Prometheus doesn't see both vllm and gateway as up (http://localhost:9090/targets)")


# ---------------------------------------------------------------- B. same numbers in containers?

def part_b() -> dict:
    print("\nB. IN CONTAINERS: 1 user direct vs through the gateway, and capacity (64 users)\n")
    print(HEADER)
    wl = Workload(model=NAME, **WL)
    asyncio.run(run_closed(VLLM_URL, wl, 1, 3))                                 # warm-up
    asyncio.run(run_closed(GW_URL, wl, 1, 3))
    direct = run(asyncio.run(run_closed(VLLM_URL, wl, 1, 10)), SLO_TTFT_MS, SLO_TPOT_MS)
    print(row("direct", direct), flush=True)
    via = run(asyncio.run(run_closed(GW_URL, wl, 1, 10)), SLO_TTFT_MS, SLO_TPOT_MS)
    print(row("gateway", via), flush=True)
    cap = run(asyncio.run(run_closed(GW_URL, wl, SLOTS, 3 * SLOTS)), SLO_TTFT_MS, SLO_TPOT_MS)
    print(row("C=64", cap), flush=True)
    d20 = json.loads((ROOT / "gateway" / "results" / "day20.json").read_text())["A"]
    f = lambda d, k: d[k]["p50"]  # noqa: E731
    print(f"\n  {'':>22} {'Day 20 (WSL + Windows)':>24} {'Day 21 (containers)':>20}")
    for label, a, b in (("TTFT direct, ms", f(d20["direct"], "ttft_ms"), f(direct, "ttft_ms")),
                        ("TTFT via gateway, ms", f(d20["gateway"], "ttft_ms"), f(via, "ttft_ms")),
                        ("TPOT direct, ms", f(d20["direct"], "tpot_ms"), f(direct, "tpot_ms")),
                        ("capacity C, req/s", d20["C"], cap["req_per_s"])):
        print(f"  {label:>22} {a:>24.2f} {b:>20.2f}")
    return {"direct": direct, "gateway": via, "capacity": cap, "C": cap["req_per_s"],
            "day20": {"direct_ttft": f(d20["direct"], "ttft_ms"), "gateway_ttft": f(d20["gateway"], "ttft_ms"),
                      "direct_tpot": f(d20["direct"], "tpot_ms"), "C": d20["C"]}}


# ---------------------------------------------------------------- C. spike + alerts

class Watcher:
    """Every second: Prometheus alert states, and (optionally) the vLLM container's state."""
    def __init__(self, containers=False):
        self.alerts, self.containers, self._stop = [], [], threading.Event()
        self.want_containers = containers

    def __enter__(self):
        self.t0 = time.perf_counter()

        def loop():
            with httpx.Client() as c:
                while not self._stop.is_set():
                    t = time.perf_counter() - self.t0
                    try:
                        a = c.get(f"{PROM_URL}/api/v1/alerts", timeout=2).json()["data"]["alerts"]
                        self.alerts.append((t, {x["labels"]["alertname"]: x["state"] for x in a}))
                    except (httpx.HTTPError, KeyError, ValueError):
                        pass
                    if self.want_containers:
                        self.containers.append((time.perf_counter() - self.t0, states().get("vllm", "?")))
                    self._stop.wait(max(0.0, 1.0 - (time.perf_counter() - self.t0 - t)))
        self.th = threading.Thread(target=loop, daemon=True)
        self.th.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self.th.join()

    def spans(self) -> dict:
        """alertname -> [(state, start s, end s)], contiguous runs of pending / firing."""
        names = sorted({n for _, d in self.alerts for n in d})
        out = {}
        for n in names:
            runs, cur = [], None
            for t, d in self.alerts:
                s = d.get(n)
                if cur and cur[0] == s:
                    cur[2] = t
                    continue
                if cur:
                    runs.append(tuple(cur))
                cur = [s, t, t] if s else None
            if cur:
                runs.append(tuple(cur))
            out[n] = [(s, round(a, 1), round(b, 1)) for s, a, b in runs]
        return out


def wait_alerts_quiet(timeout=90):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if not httpx.get(f"{PROM_URL}/api/v1/alerts", timeout=3).json()["data"]["alerts"]:
                return
        except (httpx.HTTPError, KeyError, ValueError):
            pass
        time.sleep(2)


def prom_range(expr, start, end) -> list:
    r = httpx.get(f"{PROM_URL}/api/v1/query_range", params={"query": expr, "start": start, "end": end, "step": "1s"},
                  timeout=30).json()["data"]["result"]
    return [(float(t) - start, float(v)) for t, v in r[0]["values"]] if r else []


def print_spans(spans, names):
    for n in names:
        sp = spans.get(n, [])
        txt = ", ".join(f"{s} {a:.0f}-{b:.0f} s" for s, a, b in sp) or "never active"
        print(f"    {n:>16}: {txt}")


def part_c(C) -> dict:
    phases = tuple((round(x * C, 2), s) for x, s in PHASES)
    print(f"\nC. THE DAY 20 SPIKE THROUGH THE STACK ('little'): "
          f"{' -> '.join(f'{r:.1f} req/s for {s} s' for r, s in phases)}; Prometheus evaluating alerts every 1 s\n")
    wait_alerts_quiet()
    start = time.time()
    with Watcher() as w, GatewaySampler() as smp:
        recs = asyncio.run(run_spike(GW_URL, Workload(model=NAME, **WL), phases, seed=20))
        time.sleep(30)                                           # let alerts resolve
    end = time.time()
    s = summarize_spike(recs, smp.samples, phases)
    print(f"  sent {s['sent']}, rejected {s['rejected']} ({s['rejected'] / s['sent']:.0%}), goodput "
          f"{s['goodput_req_per_s']:.2f} req/s, admitted SLO met {s['slo_met_of_admitted']:.0%}, max queue "
          f"{s['max_queue']}  (Day 20: 25%, 6.66 req/s, 86%, 18)")
    spans = w.spans()
    print("  alerts (seconds from spike start; the spike is 20-60 s):")
    print_spans(spans, [*MY_ALERTS, *[n for n in spans if n not in MY_ALERTS]])
    prom = {k: prom_range(e, start, end) for k, e in (
        ("queue", "gateway_queue_length"), ("rejected_per_s", "rate(gateway_rejected_total[15s])"),
        ("admitted_per_s", "rate(gateway_admitted_total[15s])"), ("est_wait", "gateway_estimated_wait_seconds"),
        ("vllm_waiting", "sum(vllm:num_requests_waiting)"))}
    s.pop("by_phase", None)
    return {"phases": phases, "summary": s, "alerts": spans, "prom": prom}


# ---------------------------------------------------------------- D. crash drill

KILL_ENGINE = ("import os, signal\n"
               "for p in os.listdir('/proc'):\n"
               "    if p.isdigit():\n"
               "        try: cmd = open(f'/proc/{p}/cmdline', 'rb').read()\n"
               "        except OSError: continue\n"
               "        if b'EngineCore' in cmd or b'VLLM::' in cmd:\n"
               "            os.kill(int(p), signal.SIGKILL); print('killed', p, cmd[:60])\n")


def part_d(C) -> dict:
    rate = round(CRASH_RATE * C, 2)
    print(f"\nD. CRASH DRILL: {rate:.1f} req/s for {CRASH_LEN_S} s; at {CRASH_AT_S} s vLLM's engine process is "
          f"killed (SIGKILL)\n")
    wait_alerts_quiet()
    killed = {}

    def killer(t0):
        time.sleep(max(0.0, t0 + CRASH_AT_S - time.perf_counter()))
        r = sh(["docker", "exec", f"{PROJECT}-vllm-1", "python3", "-c", KILL_ENGINE], 60)
        killed["t"] = time.perf_counter() - t0
        killed["out"] = (r.stdout + r.stderr).strip()

    with Watcher(containers=True) as w, GatewaySampler() as smp:
        th = threading.Thread(target=killer, args=(w.t0,), daemon=True)
        th.start()
        recs = asyncio.run(run_spike(GW_URL, Workload(model=NAME, **WL), ((rate, CRASH_LEN_S),), seed=21))
        th.join()
        deadline = time.time() + 240                             # if vLLM isn't back yet, keep watching
        while time.time() < deadline and "healthy" != (states().get("vllm", "").split("(")[-1].rstrip(")")):
            time.sleep(2)
        time.sleep(15)
    print(f"  kill at {killed.get('t', float('nan')):.1f} s: {killed.get('out') or '(no output: vLLM, and with it the exec session, died at once)'}"[:250])
    trans, last = [], None
    for t, s in w.containers:
        if s != last:
            trans.append((round(t, 1), s))
            last = s
    print("  vLLM container:", " -> ".join(f"{s} @{t:.0f}s" for t, s in trans))
    back = next((t for t, s in trans if t > killed.get("t", 0) and s == "running (healthy)"), None)
    ok = [r for r in recs if r["ok"]]
    failed = [r for r in recs if not r["ok"] and not r["rejected"]]
    rej = [r for r in recs if r["rejected"]]
    kt = killed.get("t", CRASH_AT_S)
    fail_t = [r["offset_s"] for r in failed]
    print(f"  requests: sent {len(recs)}, ok {len(ok)}, FAILED {len(failed)}, rejected (429) {len(rej)}; "
          f"failures between {min(fail_t, default=0):.0f} and {max(fail_t, default=0):.0f} s")
    print(f"  healthy again {back - kt:.0f} s after the kill" if back else "  NOT healthy again within the drill")
    errs = {}
    for r in failed:
        e = r.get("error", "")[:60]
        errs[e] = errs.get(e, 0) + 1
    for e, n in sorted(errs.items(), key=lambda x: -x[1])[:4]:
        print(f"    {n:>4} x {e}")
    fr = [(t, f) for t, _, _, f, _ in smp.samples]
    down = [f for t, f in fr if back and kt + 3 < t < back]
    if down:
        print(f"  gateway's finish rate while vLLM was down: max {max(down):.1f} req/s (healthy ~{rate:.1f})")
    spans = w.spans()
    print("  alerts (seconds from drill start):")
    print_spans(spans, ["VLLMDown", "UpstreamErrors", "GatewayDown", *MY_ALERTS])
    return {"rate": rate, "kill_s": kt, "kill_out": killed.get("out"), "container": trans,
            "healthy_again_s": None if back is None else back - kt, "sent": len(recs), "ok": len(ok),
            "failed": len(failed), "rejected": len(rej), "errors": errs, "alerts": spans,
            "points": [(round(r["offset_s"], 2), round(r["ttft_ms"]) if r["ok"] else None,
                        "ok" if r["ok"] else ("429" if r["rejected"] else "fail")) for r in recs],
            "finish_rate": [(round(t, 1), round(f, 2)) for t, f in fr]}


# ---------------------------------------------------------------- chart

def chart(a, b, c, d):
    fig, ax = plt.subplots(2, 2, figsize=(16, 10))
    # A: startup
    x = ax[0, 0]
    for i, svc in enumerate(SERVICES):
        f = a["first"].get(svc, {})
        run_t = min((t for s, t in f.items() if s.startswith("running")), default=None)
        hl = next((t for s, t in f.items() if s == "running (healthy)"), None)
        if run_t is not None:
            x.barh(i, (hl or run_t + 0.5) - run_t, left=run_t, color="tab:green" if hl else "tab:gray", alpha=.7)
            x.barh(i, run_t, left=0, color="lightgray")
            x.text((hl or run_t) + 1, i, f"healthy {hl:.0f} s" if hl else f"running {run_t:.0f} s", va="center")
    x.set_yticks(range(len(SERVICES)), SERVICES)
    x.set_xlabel("seconds after `docker compose up` (gray: waiting / starting, green: until healthy)")
    x.set_title(f"A. cold start: stack ready in {a['ready_s']:.0f} s (gateway image built in {a['build_s']:.0f} s)")
    x.grid(alpha=.3)
    # B: latency compare
    x = ax[0, 1]
    labels = ["TTFT direct", "TTFT via gateway", "TPOT direct x10", "capacity C x10"]
    d20 = b["day20"]
    v20 = [d20["direct_ttft"], d20["gateway_ttft"], d20["direct_tpot"] * 10, d20["C"] * 10]
    v21 = [b["direct"]["ttft_ms"]["p50"], b["gateway"]["ttft_ms"]["p50"], b["direct"]["tpot_ms"]["p50"] * 10,
           b["C"] * 10]
    xs = np.arange(len(labels))
    x.bar(xs - .2, v20, .4, label="Day 20 (no containers)", color="tab:gray")
    x.bar(xs + .2, v21, .4, label="Day 21 (containers)", color="tab:blue")
    for i in range(len(labels)):
        x.text(xs[i] + .2, v21[i], f"{v21[i]:.0f}", ha="center", va="bottom")
        x.text(xs[i] - .2, v20[i], f"{v20[i]:.0f}", ha="center", va="bottom", color="gray")
    x.set_xticks(xs, labels)
    x.set_ylabel("ms (TTFT), 0.1 ms (TPOT), 0.1 req/s (C)")
    x.set_title("B. 1 user and capacity: containers vs Day 20")
    x.legend()
    x.grid(alpha=.3, axis="y")
    # C: spike + alerts
    x = ax[1, 0]
    q = c["prom"]["queue"]
    if q:
        x.plot(*zip(*q), label="queue (Prometheus)", color="tab:green")
    rj = c["prom"]["rejected_per_s"]
    if rj:
        x.plot(*zip(*rj), label="rejected /s (15 s rate)", color="tab:red")
    x.axvspan(20, 60, color="0.92", zorder=0)
    colors = {"GatewayShedding": "tab:red", "GatewayWaitHigh": "tab:orange"}
    for k, (n, col) in enumerate(colors.items()):
        for s, t0, t1 in c["alerts"].get(n, []):
            x.plot([t0, max(t1, t0 + .5)], [-1.5 - 1.2 * k] * 2, lw=6 if s == "firing" else 2, color=col,
                   solid_capstyle="butt")
        x.text(101, -1.5 - 1.2 * k, n, va="center", fontsize=8, color=col)
    x.set_xlabel("seconds from spike start (shaded: 1.6 x C; bars below 0: thin = pending, thick = firing)")
    x.set_title("C. Day 20 spike through the stack: what Prometheus saw, when your alerts fired")
    x.legend(loc="upper right")
    x.grid(alpha=.3)
    # D: crash
    x = ax[1, 1]
    pts = d["points"]
    okp = [(t, ms / 1000) for t, ms, k in pts if k == "ok"]
    if okp:
        x.scatter(*zip(*okp), s=6, color="tab:green", label="ok: TTFT (s)")
    fl = [t for t, _, k in pts if k == "fail"]
    x.scatter(fl, [-0.5] * len(fl), s=10, marker="x", color="tab:red", label=f"failed ({len(fl)})")
    rj = [t for t, _, k in pts if k == "429"]
    if rj:
        x.scatter(rj, [-1.0] * len(rj), s=10, marker="|", color="tab:orange", label=f"429 ({len(rj)})")
    x.axvline(d["kill_s"], color="k", ls="--")
    x.text(d["kill_s"] + 1, x.get_ylim()[1] * .9 if okp else 1, "engine killed", fontsize=9)
    for k, n in enumerate(("VLLMDown", "UpstreamErrors")):
        for s, t0, t1 in d["alerts"].get(n, []):
            x.plot([t0, max(t1, t0 + .5)], [-1.6 - .5 * k] * 2, lw=6 if s == "firing" else 2,
                   color=("tab:purple", "tab:brown")[k], solid_capstyle="butt")
        x.text(CRASH_LEN_S + 2, -1.6 - .5 * k, n, va="center", fontsize=8)
    if d.get("healthy_again_s"):
        x.axvline(d["kill_s"] + d["healthy_again_s"], color="tab:green", ls=":")
    x.set_xlabel("seconds from drill start (request send time)")
    x.set_title(f"D. crash drill at {d['rate']:.1f} req/s: healthy again "
                f"{d['healthy_again_s']:.0f} s after the kill" if d.get("healthy_again_s") else "D. crash drill")
    x.legend(loc="upper right")
    x.grid(alpha=.3)
    fig.suptitle("Day 21: gateway + vLLM + Prometheus + Grafana in Docker Compose (Qwen2.5-1.5B, RTX 3050)")
    fig.tight_layout()
    fig.savefig(HERE / "day21.png", dpi=110)
    print(f"\nsaved {HERE / 'day21.png'}")


# ---------------------------------------------------------------- main

def main():
    if "--down" in sys.argv:
        print(compose("down", 300, check=False).stdout or "stack down")
        return
    if not check_mine():
        sys.exit(1)
    if "--check" in sys.argv:
        return
    a = part_a()
    wait_prometheus()
    b = part_b()
    c = part_c(b["C"])
    d = part_d(b["C"])
    LOGS.mkdir(exist_ok=True)
    (LOGS / "day21_vllm.log").write_text(compose("logs --no-color vllm", 120, check=False).stdout, encoding="utf-8")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "day21.json").write_text(json.dumps({"A": a, "B": b, "C": c, "D": d}, indent=1, default=str))
    print(f"saved {RESULTS / 'day21.json'}")
    chart(a, b, c, d)
    print("\nThe stack is still running: Grafana http://localhost:3000   Prometheus http://localhost:9090/alerts\n"
          "Stop it with:  python day21.py --down")


if __name__ == "__main__":
    main()
