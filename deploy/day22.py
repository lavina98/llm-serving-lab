"""Day 22: the stack as a Helm chart - probes, rollout strategy and autoscaling, checked against Day 21's measurements.

There is no Kubernetes cluster on this laptop (one GPU, Docker Desktop). So the chart is checked the way CI checks
charts (helm lint, helm template, kubeconform against the Kubernetes 1.32 API), and what it would DO is simulated
with the numbers measured on Days 20-21:
  vLLM cold start 62 s, restart 49 s, capacity C = 10.2 req/s per replica, the gateway's 'little' policy (1.5 s).

  check - helm lint + template + kubeconform; your values are filled in and sensible
  A. PROBES: with your startup / readiness / liveness numbers, does vLLM survive its own cold start? If it hangs
     under 5 req/s, when is it noticed, when is it serving again, how many requests are lost?
  B. ROLLOUT on one GPU: what your strategy does to a new version (and what the alternatives would do)
  C. AUTOSCALING: the Day 20 spike (40 s) and a long one (5 min) at 1.6 C, with and without your HPA
  -> day22.png, results/day22.json

YOUR PART: the TODOs in llm-stack/values.yaml (probes, strategy, autoscaling).

Run (Windows, from deploy/):  python day22.py      (~1 min; needs Docker for helm and kubeconform)
"""
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker
import numpy as np
import yaml
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).parent
ROOT = HERE.parent
CHART = HERE / "llm-stack"
RESULTS = HERE / "results"
HELM, KUBECONFORM = "alpine/helm:3.17.3", "ghcr.io/yannh/kubeconform:v0.6.7"

D21 = json.loads((ROOT / "stack" / "results" / "day21.json").read_text())
_f = D21["A"]["first"]["vllm"]
COLD_S = round(_f["running (healthy)"] - _f["running (health: starting)"], 1)   # container start -> healthy
RESTART_S = round(D21["D"]["healthy_again_s"], 1)                                # crash -> healthy (cache kept)
C = D21["B"]["C"]                                                                # req/s per replica
RATE = D21["D"]["rate"]                                                          # the crash drill's 0.5 C
REQ_S = 4.5                       # one request at half load (256 tokens x ~18 ms), for "in flight = rate x time"
BUDGET_S, SLO_S, PREFILL_S = 1.5, 2.0, 0.05
HPA_SYNC_S, SCHEDULE_S = 15, 2    # HPA evaluates every 15 s; scheduling + container start ~2 s
IMAGE_PULL_S = 260                # 25.7 GB vLLM image at ~100 MB/s, if the node doesn't have it yet


# ---------------------------------------------------------------- helm + kubeconform

def docker(args, stdin=None, timeout=300) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", "run", "--rm", *args], input=stdin, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout)


def helm(*args) -> subprocess.CompletedProcess:
    return docker(["-v", f"{HERE}:/apps", "-w", "/apps", HELM, *args])


def check_mine():
    text = (CHART / "values.yaml").read_text(encoding="utf-8")
    todo = [ln.strip() for ln in text.splitlines() if re.search(r":\s*TODO\b|\bTODO\s*[,}]", ln) and
            not ln.strip().startswith("#")]
    if todo:
        print("values.yaml:  ❌ TODO not done yet:\n" + "\n".join(f"                {t}" for t in todo))
        return None
    r = helm("lint", "llm-stack")
    if r.returncode != 0:
        print(f"helm lint:    ❌\n{(r.stdout + r.stderr)[-1500:]}")
        return None
    print("helm lint:    ✅")
    r = helm("template", "llm", "llm-stack")
    if r.returncode != 0:
        print(f"helm template: ❌\n{(r.stdout + r.stderr)[-1500:]}")
        return None
    rendered = r.stdout
    for attempt in range(3):            # kubeconform downloads the API schemas from GitHub
        k = docker(["-i", KUBECONFORM, "-strict", "-summary", "-kubernetes-version", "1.32.0", "-"], stdin=rendered)
        if k.returncode == 0 or "Invalid: 0" not in k.stdout and "Summary:" in k.stdout:
            break                       # valid, or a real schema error (not a download failure): don't retry
    if k.returncode != 0:
        print(f"kubeconform:  ❌ the rendered objects don't match the Kubernetes 1.32 API:\n{(k.stdout + k.stderr)[-1500:]}")
        return None
    print(f"kubeconform:  ✅ {k.stdout.strip().splitlines()[-1]}")
    v = yaml.safe_load(text)
    p, a, st = v["vllm"]["probes"], v["autoscaling"], v["vllm"]["strategy"]
    problems = []
    for name in ("startup", "readiness", "liveness"):
        for key in ("periodSeconds", "failureThreshold"):
            if not (isinstance(p[name][key], int) and p[name][key] >= 1):
                problems.append(f"probes.{name}.{key} must be a whole number >= 1")
    if not isinstance(st, dict) or st.get("type") not in ("Recreate", "RollingUpdate"):
        problems.append("strategy: {type: Recreate} or {type: RollingUpdate, rollingUpdate: {...}}")
    if not (1 <= a["minReplicas"] <= a["maxReplicas"]):
        problems.append("autoscaling: 1 <= minReplicas <= maxReplicas")
    if not (0 < float(a["targetWaitSeconds"])):
        problems.append("autoscaling.targetWaitSeconds > 0")
    if problems:
        print("values:       ❌\n" + "\n".join(f"                - {x}" for x in problems))
        return None
    print("values:       ✅ filled in")
    objs = [o for o in yaml.safe_load_all(rendered) if o]
    return v, objs


# ---------------------------------------------------------------- A. probes

def first_success(ready_after, period):
    """Probes run at period, 2*period, ... The first one at or after `ready_after` succeeds."""
    return math.ceil(ready_after / period) * period


def part_a(v) -> dict:
    p = v["vllm"]["probes"]
    s, r, l = p["startup"], p["readiness"], p["liveness"]
    budget = s["periodSeconds"] * s["failureThreshold"]
    print(f"\nA. PROBES (vLLM needs {COLD_S:.0f} s to start cold, {RESTART_S:.0f} s to restart; traffic {RATE:.1f} req/s)\n")
    out = {"startup_budget_s": budget}
    print(f"  startup budget = {s['periodSeconds']} s x {s['failureThreshold']} = {budget} s", end="")
    if budget < COLD_S:
        print(f"  ❌ < {COLD_S:.0f} s: the kubelet kills vLLM at {budget} s, every time -> CrashLoopBackOff, "
              f"it NEVER serves")
        out.update(crashloop=True, ready_s=None)
    else:
        ready = first_success(COLD_S, s["periodSeconds"]) + r["periodSeconds"]
        print(f"  ✅ cold start fits; serving at ~{ready} s (startup passes at "
              f"{first_success(COLD_S, s['periodSeconds'])} s, then the first readiness check)")
        print(f"    a pod that can NEVER start (bad flag, missing weights) is restarted only after {budget} s each try")
        out.update(crashloop=False, ready_s=ready)
    if budget < RESTART_S:
        print(f"  ❌ even a warm restart ({RESTART_S:.0f} s) doesn't fit")
    # a hang at t = 0 (process alive, /health stops answering)
    unready = r["periodSeconds"] * r["failureThreshold"]
    detect = l["periodSeconds"] * l["failureThreshold"]
    back = detect + first_success(RESTART_S, s["periodSeconds"]) + r["periodSeconds"]
    in_flight = RATE * REQ_S
    lost = in_flight + RATE * back
    print(f"\n  vLLM HANGS at t = 0 ({RATE:.1f} req/s; one replica, so there's nowhere else to send traffic):")
    print(f"    readiness fails  -> removed from the Service at ~{unready} s   ({r['periodSeconds']} s x {r['failureThreshold']})")
    print(f"    liveness fails   -> container killed at ~{detect} s            ({l['periodSeconds']} s x {l['failureThreshold']})")
    print(f"    restarted, serving again at ~{back} s  (+ {RESTART_S:.0f} s restart, + startup / readiness checks)")
    print(f"    lost: ~{in_flight:.0f} in flight + {RATE:.1f}/s x {back} s = ~{lost:.0f} requests "
          f"(the gateway queue fills, then 'little' rejects: finish rate 0 -> wait = inf)")
    print(f"    a stall shorter than {detect} s is tolerated; one longer than that restarts a working vLLM")
    out.update(unready_s=unready, detect_s=detect, back_s=back, lost=lost)
    return out


# ---------------------------------------------------------------- B. rollout on one GPU

def resolve(x, replicas, up):
    if isinstance(x, str) and x.endswith("%"):
        f = float(x[:-1]) / 100 * replicas
        return math.ceil(f) if up else math.floor(f)
    return int(x)


def rollout(strategy, replicas=1, gpus=1, ready_s=None) -> dict:
    ready_s = ready_s or (COLD_S + 5)
    if strategy.get("type") == "Recreate":
        surge, unavail = 0, replicas
    else:
        ru = strategy.get("rollingUpdate") or {}
        surge = resolve(ru.get("maxSurge", "25%"), replicas, True)
        unavail = resolve(ru.get("maxUnavailable", "25%"), replicas, False)
    if surge == 0 and unavail == 0:
        return {"surge": 0, "unavail": 0, "outcome": "rejected by the API (maxSurge and maxUnavailable both 0)",
                "downtime_s": None, "lost": None}
    if unavail == 0 and replicas + surge > gpus:
        return {"surge": surge, "unavail": 0, "downtime_s": 0, "lost": 0,
                "outcome": "STUCK: the new pod is Pending (no free GPU), the old one is never removed; after 600 s "
                           "the rollout is marked failed. No downtime, but the new version never runs"}
    down = ready_s
    return {"surge": surge, "unavail": unavail, "downtime_s": down, "lost": RATE * (down + REQ_S),
            "outcome": f"old pod stopped, new one cold-starts: ~{down:.0f} s with no vLLM, "
                       f"~{RATE * (down + REQ_S):.0f} requests lost at {RATE:.1f} req/s"}


def part_b(v, a) -> dict:
    print(f"\nB. ROLLOUT of a new version, 1 replica, a node with 1 GPU\n")
    mine = rollout(v["vllm"]["strategy"], ready_s=a.get("ready_s"))
    print(f"  yours {json.dumps(v['vllm']['strategy'])}:\n    maxSurge {mine['surge']}, maxUnavailable "
          f"{mine['unavail']} -> {mine['outcome']}")
    alts = {"default RollingUpdate (25% / 25%)": {"type": "RollingUpdate"},
            "RollingUpdate maxSurge 0, maxUnavailable 1": {"type": "RollingUpdate",
                                                           "rollingUpdate": {"maxSurge": 0, "maxUnavailable": 1}},
            "Recreate": {"type": "Recreate"},
            "default, but with 2 GPUs": None}
    res = {"yours": mine}
    for name, st in alts.items():
        r = rollout({"type": "RollingUpdate"}, gpus=2) if st is None else rollout(st, ready_s=a.get("ready_s"))
        if st is None:
            r["outcome"] = "new pod starts on the 2nd GPU, old one removed once it's ready: 0 downtime"
            r["downtime_s"], r["lost"] = 0, 0
        res[name] = r
        print(f"  {name}:\n    {r['outcome']}")
    return res


# ---------------------------------------------------------------- C. autoscaling

def simulate(phases, hpa, pod_ready_s, dt=0.1) -> dict:
    """Fluid model: the gateway ('little', 1.5 s) in front of N vLLM replicas of C req/s each; an HPA on the
    gateway's estimated wait. hpa=None: a fixed single replica."""
    end = sum(s for _, s in phases)
    pods = [0.0]                                    # ready time of each pod (first one already up)
    spec, recs = 1, []
    Q = sent = rej = good = 0.0
    trace, t, first_up, first_ready, back_to_min = [], 0.0, None, None, None
    gpu_s = 0.0
    for i in range(int(end / dt) + 1):
        t = i * dt
        acc = 0.0
        for rate_x, secs in phases:
            if t < acc + secs:
                lam = rate_x * C
                break
            acc += secs
        else:
            lam = 0.0
        ready = sum(1 for p in pods if p <= t)
        cap = ready * C
        a = lam * dt
        sent += a
        wait = Q / cap if cap else math.inf
        limit = BUDGET_S * cap
        adm = a if Q + a <= limit else max(0.0, limit - Q)
        rej += a - adm
        if adm and wait + PREFILL_S <= SLO_S:
            good += adm
        Q = max(0.0, Q + adm - cap * dt)
        gpu_s += len(pods) * dt
        if hpa and i % int(HPA_SYNC_S / dt) == 0 and t > 0:
            metric = min(wait, BUDGET_S) if cap else BUDGET_S
            ratio = metric / float(hpa["targetWaitSeconds"])
            desired = spec if abs(ratio - 1) <= 0.1 else math.ceil(spec * ratio)
            desired = min(max(desired, hpa["minReplicas"]), hpa["maxReplicas"])
            recs.append((t, desired))
            up = [d for tt, d in recs if tt > t - hpa["scaleUpStabilizationSeconds"] - 1e-9]
            down = [d for tt, d in recs if tt > t - hpa["scaleDownStabilizationSeconds"] - 1e-9]
            new = spec
            if desired > spec:
                new = max(spec, min(up))
            elif desired < spec:
                new = min(spec, max(down))
            if new > spec:
                pods += [t + pod_ready_s] * (new - spec)
                first_up = first_up if first_up is not None else t
                first_ready = first_ready if first_ready is not None else t + pod_ready_s
            elif new < spec:
                pods = sorted(pods)[:new]           # remove the newest
                if new == hpa["minReplicas"] and back_to_min is None and first_up is not None:
                    back_to_min = t
            spec = new
        if i % 10 == 0:
            trace.append((round(t, 1), round(Q, 2), sum(1 for p in pods if p <= t), len(pods),
                          round(lam, 2)))
    return {"sent": round(sent), "rejected": round(rej), "good": round(good), "goodput": good / end,
            "rej_pct": rej / sent, "first_scale_up_s": first_up, "first_new_ready_s": first_ready,
            "back_to_min_s": back_to_min, "max_pods": max(x[3] for x in trace), "gpu_min": gpu_s / 60,
            "trace": trace}


SCENARIOS = {
    "Day 20 spike (40 s)": ((0.6, 20), (1.6, 40), (0.6, 440)),
    "long spike (5 min)": ((0.6, 60), (1.6, 300), (0.6, 540)),
}


def part_c(v, a) -> dict:
    hpa = v["autoscaling"]
    s = v["vllm"]["probes"]["startup"]
    if a["crashloop"]:
        print("\nC. AUTOSCALING: skipped: with your startup probe a new vLLM pod never becomes ready (part A)")
        return {}
    pod_ready = SCHEDULE_S + first_success(COLD_S, s["periodSeconds"]) + v["vllm"]["probes"]["readiness"]["periodSeconds"]
    print(f"\nC. AUTOSCALING: HPA on the estimated wait, target {hpa['targetWaitSeconds']} s, {hpa['minReplicas']}-"
          f"{hpa['maxReplicas']} replicas, stabilization up {hpa['scaleUpStabilizationSeconds']} s / down "
          f"{hpa['scaleDownStabilizationSeconds']} s.\n   A new pod serves {pod_ready} s after the HPA asks for it "
          f"(image already on the node; +{IMAGE_PULL_S} s if it has to pull the 25.7 GB image)\n")
    print("   (assumes free GPUs in the cluster for new pods, and the gateway's --max-inflight raised to 64 per ready "
          "replica;\n    on this 1-GPU node a 2nd pod would stay Pending)\n")
    print(f"  {'scenario':<22} {'':<16} {'sent':>5} {'rejected':>12} {'good':>5} {'goodput':>8} "
          f"{'2nd pod asked':>13} {'serving':>8} {'max pods':>8} {'back to min':>11} {'GPU-min':>8}")
    out = {"pod_ready_s": pod_ready}
    for name, ph in SCENARIOS.items():
        out[name] = {}
        for label, h, ready in (("1 replica", None, pod_ready), ("your HPA", hpa, pod_ready),
                                ("HPA, image pull", hpa, pod_ready + IMAGE_PULL_S)):
            r = simulate(ph, h, ready)
            out[name][label] = r
            f = lambda x: "-" if x is None else f"{x:.0f} s"  # noqa: E731
            print(f"  {name:<22} {label:<16} {r['sent']:>5} {r['rejected']:>6} ({r['rej_pct']:>3.0%}) {r['good']:>5} "
                  f"{r['goodput']:>8.2f} {f(r['first_scale_up_s']):>13} {f(r['first_new_ready_s']):>8} "
                  f"{r['max_pods']:>8} {f(r['back_to_min_s']):>11} {r['gpu_min']:>8.1f}")
        print()
    return out


# ---------------------------------------------------------------- chart

def chart(v, a, b, c):
    fig, ax = plt.subplots(2, 2, figsize=(16, 10))
    x = ax[0, 0]
    rows = [("cold start", [(0, COLD_S, "tab:gray", "loading")] +
             ([(a["startup_budget_s"], 0.8, "tab:red", "killed")] if a["crashloop"] else
              [(COLD_S, a["ready_s"] - COLD_S, "tab:green", "")])),
            ("hang at 0 s", [(0, a["unready_s"], "tab:orange", "still in Service"),
                             (a["unready_s"], a["detect_s"] - a["unready_s"], "tab:red", "out of Service"),
                             (a["detect_s"], a["back_s"] - a["detect_s"], "tab:gray", "restarting")])]
    seen = set()
    for i, (lab, segs) in enumerate(rows):
        for left, w, col, txt in segs:
            if w > 0:
                x.barh(i, w, left=left, color=col, alpha=.75, label=None if (txt in seen or not txt) else txt)
                seen.add(txt)
    x.legend(loc="center right", fontsize=9)
    x.axvline(a["startup_budget_s"], color="k", ls="--")
    x.text(a["startup_budget_s"] + 1, 1.45, f"startup budget {a['startup_budget_s']} s", fontsize=9)
    x.set_yticks(range(len(rows)), [r[0] for r in rows])
    x.set_xlabel("seconds")
    x.set_title(f"A. probes: hang -> serving again at ~{a['back_s']} s, ~{a['lost']:.0f} requests lost at {RATE:.1f} req/s")
    x.grid(alpha=.3, axis="x")
    x = ax[0, 1]
    names = list(b.keys())
    lost = [b[n]["lost"] or 0 for n in names]
    cols = ["tab:blue" if n == "yours" else ("tab:orange" if "STUCK" in b[n]["outcome"] else "tab:gray") for n in names]
    x.barh(range(len(names)), lost, color=cols)
    for i, n in enumerate(names):
        x.text(lost[i] + 2, i, "stuck: new version never runs" if "STUCK" in b[n]["outcome"] else
               f"{b[n]['downtime_s']:.0f} s down, ~{lost[i]:.0f} lost", va="center", fontsize=9)
    x.set_yticks(range(len(names)), names)
    x.set_xlim(0, max(lost + [10]) * 1.6)
    x.set_xlabel(f"requests lost during the rollout at {RATE:.1f} req/s")
    x.set_title("B. rolling out a new version on one GPU")
    x.invert_yaxis()
    for k, name in enumerate(SCENARIOS):
        x = ax[1, k]
        if not c:
            x.text(.5, .5, "skipped (crash loop)", ha="center", transform=x.transAxes)
            continue
        for label, col in (("1 replica", "tab:gray"), ("your HPA", "tab:blue"), ("HPA, image pull", "tab:purple")):
            tr = np.array(c[name][label]["trace"])
            x.plot(tr[:, 0], tr[:, 2], color=col, lw=2, label=f"{label}: ready pods "
                   f"(goodput {c[name][label]['goodput']:.2f}, rejected {c[name][label]['rej_pct']:.0%})")
            if label != "1 replica":
                x.plot(tr[:, 0], tr[:, 3], color=col, lw=1, ls=":")
        tr = np.array(c[name]["1 replica"]["trace"])
        x2 = x.twinx()
        x2.plot(tr[:, 0], tr[:, 4], color="tab:red", alpha=.35, label="arrivals (req/s)")
        x2.set_ylabel("arrivals, req/s", color="tab:red")
        x.set_ylabel("vLLM pods (solid: serving, dotted: asked for)")
        x.set_ylim(0, v["autoscaling"]["maxReplicas"] + 1.5)
        x.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        x.set_xlabel("seconds")
        x.set_title(f"C. {name}")
        x.legend(loc="upper left", fontsize=8)
        x.grid(alpha=.3)
    fig.suptitle(f"Day 22: the Helm chart's probes, rollout and HPA, simulated with Day 21's numbers "
                 f"(cold start {COLD_S:.0f} s, restart {RESTART_S:.0f} s, C = {C:.1f} req/s)")
    fig.tight_layout()
    fig.savefig(HERE / "day22.png", dpi=110)
    print(f"saved {HERE / 'day22.png'}")


def main():
    got = check_mine()
    if got is None:
        sys.exit(1)
    v, objs = got
    print("  objects:", ", ".join(f"{o['kind']}/{o['metadata']['name']}" for o in objs))
    a = part_a(v)
    b = part_b(v, a)
    c = part_c(v, a)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "day22.json").write_text(json.dumps({"values": v, "A": a, "B": b, "C": c}, indent=1, default=str))
    print(f"saved {RESULTS / 'day22.json'}")
    chart(v, a, b, c)


if __name__ == "__main__":
    main()
