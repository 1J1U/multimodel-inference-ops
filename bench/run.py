"""Experiment runner: executes the suite end-to-end and stores raw data per scenario.

    python -m bench.run --platform docker --suite full --out runs/a6000
    python -m bench.run --platform native --suite quick --out runs/mock     # CPU mock stack

Outputs (per scenario directory): requests.csv, metrics.csv, events.jsonl, scenario.json.
At the end bench.analyze turns them into tables/figures under <out>/report/.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import platform as pyplatform
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from . import stats, suite
from .loadgen import LoadSpec, WorkloadLoad, run_load
from .platform import DockerPlatform, NativePlatform, Platform
from .sampler import Sampler

TARGETS = {
    "gateway": "http://localhost:8080/metrics",
    "llm": "http://localhost:8000/metrics",
    "vision": "http://localhost:8002/metrics",
    "image": "http://localhost:9101/metrics",
    "gpu": "http://localhost:9400/metrics",
}
_EXPR = re.compile(r"^\s*([0-9.]+)\s*\*\s*(cap|conc)\.(\w+)\s*$")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def resolve(value: Any, caps: dict) -> Any:
    """'0.5*cap.llm' -> 0.5 * caps['llm']['cap'];  'conc.llm' -> ceil(1.2 * caps['llm']['conc'])."""
    if not isinstance(value, str):
        return value
    if value.startswith("conc."):  # admission limit: 1.2x the typical in-flight count at the knee, at least 4
        w = value.split(".", 1)[1]
        return max(4, int(math.ceil(1.2 * caps.get(w, {}).get("conc", 8))))
    m = _EXPR.match(value)
    if not m:
        return float(value)
    k, kind, w = float(m.group(1)), m.group(2), m.group(3)
    return k * float(caps.get(w, {}).get(kind, {"llm": 2.0, "vision": 20.0, "image": 0.2}[w]
                                         if kind == "cap" else 8))


def env_info() -> dict:
    info = {"python": sys.version, "platform": pyplatform.platform(), "time": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    for cmd, key in ((["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,pcie.link.gen.current",
                       "--format=csv"], "nvidia_smi"),
                     (["git", "rev-parse", "HEAD"], "git_commit"),
                     (["nproc"], "cpus"), (["free", "-g"], "memory")):
        try:
            info[key] = subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            info[key] = None
    return info


RESTART_WATCH = ("image", "vision", "llm", "gateway")


class Runner:
    def __init__(self, args: argparse.Namespace, plat: Platform):
        self.args = args
        self.plat = plat
        self.gw = args.gateway
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.env_state: dict[str, dict] = {k: dict(v) for k, v in suite.DEFAULT_ENV.items()}
        self.caps: dict[str, dict] = {}
        self.sweep_points: dict[str, list] = {"llm": [], "vision": [], "image": []}
        self.saturated: set[str] = set()
        caps_file = self.out / "caps.json"
        if args.caps:
            self.caps = json.loads(Path(args.caps).read_text())
        elif caps_file.exists() and args.resume:
            self.caps = json.loads(caps_file.read_text())

    # ------------------------------------------------------------ helpers
    def http(self, method: str, path: str, **kw) -> Any:
        return httpx.request(method, f"{self.gw}{path}", timeout=30, **kw).json()

    def wait_ready(self, timeout: float = 900) -> None:
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                r = httpx.get(f"{self.gw}/readyz", timeout=5)
                if r.status_code == 200:
                    return
                last = r.json()
            except (httpx.HTTPError, ValueError) as e:
                last = repr(e)
            time.sleep(2)
        raise SystemExit(f"stack not ready after {timeout}s: {last}")

    def wait_idle(self, timeout: float = 180) -> None:
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                st = self.http("GET", "/admin/state")
                q = st["queue"]
                if q["queued"] == 0 and q["processing"] == 0 and not any(st["inflight"].values()):
                    time.sleep(2)
                    return
            except (httpx.HTTPError, KeyError, ValueError):
                pass
            time.sleep(1)
        log("warning: system did not become idle before the next scenario")

    def ensure_env(self, desired: dict[str, dict], events: list) -> None:
        for svc in sorted(set(self.env_state) | set(desired)):
            want = {**suite.DEFAULT_ENV.get(svc, {}), **desired.get(svc, {})}
            if self.env_state.get(svc, {}) != want:
                log(f"restarting {svc} with {want}")
                t0 = time.time()
                ok = self.plat.restart(svc, want)
                events.append({"ts": time.time(), "kind": "restart", "service": svc, "env": want, "healthy": ok,
                               "took_s": round(time.time() - t0, 1)})
                self.env_state[svc] = want
                if not ok:
                    log(f"WARNING: {svc} not healthy after restart")
        self.wait_ready()

    def action(self, act: list, events: list) -> None:
        kind, svc = act[0], act[1]
        t0 = time.time()
        res: Any = None
        if kind == "crash":
            res = self.plat.crash(svc)
        elif kind == "stop":
            self.plat.stop(svc, abrupt=True)  # simulated outage: no graceful drain
        elif kind == "stop_graceful":
            self.plat.stop(svc, abrupt=False)  # operator-initiated: SIGTERM, let it free its memory
        elif kind == "start":
            res = self.plat.start(svc)
        elif kind == "start_nowait":
            threading.Thread(target=self.plat.start, args=(svc, 30), daemon=True).start()
        elif kind == "restart_env":
            want = {**suite.DEFAULT_ENV.get(svc, {}), **(act[2] if len(act) > 2 else {})}
            res = self.plat.restart(svc, want)
            self.env_state[svc] = want
        else:
            raise ValueError(kind)
        events.append({"ts": time.time(), "kind": f"action_{kind}", "service": svc, "result": res,
                       "took_s": round(time.time() - t0, 2)})
        log(f"action {kind} {svc} -> {res}")

    def post_recovery(self, df: pd.DataFrame, events: list) -> dict | None:
        """Jobs still pending when the load window closed: are they lost, or just late?

        Polls their final state after recovery (post-actions already ran) for up to --drain-s.
        A job counts as lost only if the queue no longer knows it (not done/failed/queued/running).
        """
        if df.empty or "job_id" not in df:
            return None
        pend = df[(df["workload"] == "image") & (df["status"] == "incomplete") & df["job_id"].notna()]
        ids = [str(j) for j in pend["job_id"]]
        if not ids:
            return {"checked": 0}
        t0, final = time.time(), {}
        while True:
            for jid in ids:
                try:
                    r = httpx.get(f"{self.gw}/v1/jobs/{jid}", timeout=5)
                    final[jid] = r.json().get("status", "unknown") if r.status_code == 200 else "missing"
                except (httpx.HTTPError, ValueError):
                    final[jid] = "unknown"
            if all(v in ("done", "failed", "missing") for v in final.values()) or time.time() - t0 > self.args.drain_s:
                break
            time.sleep(2.0)
        out = {"checked": len(ids), "waited_s": round(time.time() - t0, 1), "final": final}
        for st in ("done", "failed", "queued", "running", "missing", "unknown"):
            out[st] = sum(1 for v in final.values() if v == st)
        events.append({"ts": time.time(), "kind": "post_recovery", **{k: v for k, v in out.items() if k != "final"}})
        log(f"post-recovery check of {len(ids)} pending image jobs: "
            f"{ {k: v for k, v in out.items() if k not in ('final', 'checked')} }")
        return out

    def load_spec(self, sc: dict) -> LoadSpec:
        def wl(name: str) -> WorkloadLoad:
            d = sc["load"].get(name, {})
            return WorkloadLoad(rate=float(resolve(d.get("rate", 0), self.caps)),
                                bursts=[tuple(b) for b in d.get("bursts", [])], params=dict(d.get("params", {})))
        return LoadSpec(duration_s=sc["duration_s"], llm=wl("llm"), vision=wl("vision"), image=wl("image"),
                        drain_s=self.args.drain_s)

    def calibrate(self) -> None:
        for w, pts in self.sweep_points.items():
            c = stats.capacity(pts, w)
            if c:
                self.caps[w] = c
        (self.out / "caps.json").write_text(json.dumps(self.caps, indent=2))
        log(f"capacity calibration: {json.dumps(self.caps)}")

    # ------------------------------------------------------------ scenario
    def run_scenario(self, sc: dict) -> None:
        d = self.out / sc["name"]
        if self.args.resume and (d / "requests.csv").exists():
            log(f"skip {sc['name']} (done)")
            if sc.get("sweep"):
                self._add_sweep_point(sc, pd.read_csv(d / "requests.csv"))
            return
        d.mkdir(parents=True, exist_ok=True)
        events: list[dict] = []
        log(f"=== {sc['name']}: {sc['description']}")
        started = self.plat.ensure_running()
        if started and self.args.platform == "native":
            log(f"restarted services left down by a previous scenario: {started}")
        self.wait_ready()
        self.wait_idle()
        self.http("POST", "/admin/reset", json={"purge": True})
        for act in sc.get("pre", []):
            self.action(act, events)
        if not sc.get("pre"):
            self.ensure_env(sc.get("env", {}), events)
        cfg = {k: resolve(v, self.caps) for k, v in sc["config"].items()}
        self.http("POST", "/admin/config", json=cfg)
        spec = self.load_spec(sc)
        resolved = {**sc, "config": cfg, "rates": {"llm": spec.llm.rate, "vision": spec.vision.rate,
                                                   "image": spec.image.rate}, "env_state": self.env_state}
        sampler = Sampler(TARGETS, d / "metrics.csv", interval=self.args.sample_interval).start()
        restarts_before = {s_: self.plat.restarts(s_) for s_ in RESTART_WATCH}
        time.sleep(1.0)
        t0 = time.time()
        events.append({"ts": t0, "kind": "load_start"})
        def fault_thread() -> None:  # sequential: an action never overlaps the previous one
            for f in sorted(sc.get("faults", []), key=lambda x: x[0]):
                delay = t0 + f[0] - time.time()
                if delay > 0:
                    time.sleep(delay)
                try:
                    self.action(f[1:], events)
                except Exception as e:  # noqa: BLE001
                    events.append({"ts": time.time(), "kind": "action_error", "action": f, "error": repr(e)})
        ft = threading.Thread(target=fault_thread, daemon=True)
        ft.start()
        rows = asyncio.run(run_load(spec, self.gw, t0=t0))
        ft.join()
        events.append({"ts": time.time(), "kind": "load_end"})
        time.sleep(1.0)
        sampler.stop()
        restarts_during = {}
        for s_ in RESTART_WATCH:
            a, b = restarts_before.get(s_), self.plat.restarts(s_)
            restarts_during[s_] = None if b is None else (b if a is None or b < a else b - a)
        for act in sc.get("post", []):
            self.action(act, events)
        df = pd.DataFrame(rows)
        df.to_csv(d / "requests.csv", index=False)
        post = self.post_recovery(df, events) if sc["phase"] == "fault" else None
        resolved.update(t0=t0, warmup_s=self.args.warmup_s, gateway_state=self.http("GET", "/admin/state"),
                        platform_status=self.plat.status(), restarts_during=restarts_during, post_recovery=post)
        (d / "scenario.json").write_text(json.dumps(resolved, indent=2, default=str))
        with open(d / "events.jsonl", "w") as fh:
            for e in events:
                fh.write(json.dumps(e, default=str) + "\n")
        for w in ("llm", "vision", "image"):
            s = stats.workload_summary(df, w, sc["duration_s"], self.args.warmup_s) if len(df) else {"n": 0}
            if s.get("n"):
                log(f"  {w:6s} n={s['n']:5d} ok={s['success_rate']:.3f} thr={s['throughput_rps']:.2f}/s "
                    f"p50={s['lat_p50'] or float('nan'):.3f}s p95={s['lat_p95'] or float('nan'):.3f}s")
        if sc.get("sweep"):
            self._add_sweep_point(sc, df)

    def _add_sweep_point(self, sc: dict, df: pd.DataFrame) -> None:
        w, rate = sc["sweep"]
        s = stats.workload_summary(df, w, sc["duration_s"], self.args.warmup_s)
        s["rate"] = rate
        self.sweep_points[w].append(s)
        base = sorted(self.sweep_points[w], key=lambda p: p["rate"])[0].get("lat_p95")
        if stats.saturated(s, base):
            self.saturated.add(w)
            log(f"  {w} saturated at {rate}/s -> remaining sweep points skipped")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--platform", choices=["native", "docker"], default="docker")
    ap.add_argument("--compose-file", action="append", default=None)
    ap.add_argument("--suite", choices=["full", "quick", "smoke"], default="full")
    ap.add_argument("--out", default=f"runs/{time.strftime('%Y%m%d-%H%M%S')}")
    ap.add_argument("--gateway", default="http://localhost:8080")
    ap.add_argument("--only", default="", help="comma-separated scenario names or phases")
    ap.add_argument("--skip", default="", help="comma-separated scenario names or phases to skip")
    ap.add_argument("--with-optional", action="store_true", help="include optional scenarios (VRAM overcommit fault)")
    ap.add_argument("--caps", default="", help="reuse a caps.json instead of re-running the baseline")
    ap.add_argument("--resume", action="store_true", help="skip scenarios that already have results in --out")
    ap.add_argument("--warmup-s", type=float, default=5.0)
    ap.add_argument("--drain-s", type=float, default=180.0)
    ap.add_argument("--sample-interval", type=float, default=1.0)
    ap.add_argument("--no-analyze", action="store_true")
    args = ap.parse_args()

    if args.suite == "quick":
        scenarios = suite.build({"llm": [1, 4, 8], "vision": [10, 40, 80], "image": [0.15, 0.3]})
        for sc in scenarios:
            sc["duration_s"] = max(suite.QUICK_SCALE["min_duration"], sc["duration_s"] * suite.QUICK_SCALE["duration"])
            for f in sc["faults"]:
                f[0] = f[0] * suite.QUICK_SCALE["duration"] + 3
            for wl in sc["load"].values():
                wl["bursts"] = [[b[0] * suite.QUICK_SCALE["duration"], b[1]] for b in wl.get("bursts", [])]
                ov = wl.get("params", {}).get("oversized")
                if ov:
                    ov["at"] = [t * suite.QUICK_SCALE["duration"] + 2 for t in ov["at"]]
        args.drain_s = min(args.drain_s, 60)
    else:
        scenarios = suite.build()
    if args.suite == "smoke":
        scenarios = [s for s in scenarios if s["phase"] == "smoke"]
    only = {x for x in args.only.split(",") if x}
    skip = {x for x in args.skip.split(",") if x}
    scenarios = [s for s in scenarios if (not only or s["name"] in only or s["phase"] in only)
                 and s["name"] not in skip and s["phase"] not in skip
                 and (args.with_optional or not s.get("optional"))]

    plat: Platform
    if args.platform == "native":
        plat = NativePlatform()
    else:
        plat = DockerPlatform(args.compose_file or ["docker-compose.yml"])
    runner = Runner(args, plat)
    (runner.out / "environment.json").write_text(json.dumps(env_info(), indent=2))
    (runner.out / "suite.json").write_text(json.dumps(scenarios, indent=2, default=str))
    runner.wait_ready()
    log(f"running {len(scenarios)} scenarios -> {runner.out}")
    t_all = time.time()
    calibrated = bool(runner.caps)
    for sc in scenarios:
        if sc["phase"] not in ("smoke", "baseline") and not calibrated:
            runner.calibrate()
            calibrated = True
        if sc.get("sweep") and sc["sweep"][0] in runner.saturated:
            log(f"skip {sc['name']}: {sc['sweep'][0]} already saturated at a lower rate")
            continue
        try:
            runner.run_scenario(sc)
        except Exception as e:  # noqa: BLE001 - keep going, record the failure
            log(f"scenario {sc['name']} FAILED: {e!r}")
            (runner.out / sc["name"]).mkdir(exist_ok=True, parents=True)
            (runner.out / sc["name"] / "FAILED.txt").write_text(repr(e))
    if not calibrated:
        runner.calibrate()
    # restore default service env
    try:
        runner.ensure_env({}, [])
    except SystemExit as e:
        log(f"could not restore defaults: {e}")
    log(f"suite finished in {(time.time() - t_all) / 60:.1f} min")
    # collect service logs for post-mortem / log-based analysis
    logs = runner.out / "service_logs"
    logs.mkdir(exist_ok=True)
    jsonl_dir = Path(os.environ.get("LOG_DIR", "run/jsonl"))
    if jsonl_dir.exists():  # structured JSON logs (both platforms write here)
        for f in jsonl_dir.glob("*.jsonl"):
            shutil.copy(f, logs / f.name)
    if args.platform == "native" and Path("run/logs").exists():
        for f in Path("run/logs").glob("*.log"):
            shutil.copy(f, logs / f.name)
    elif args.platform == "docker":
        with open(logs / "compose.log", "w") as fh:
            subprocess.run(plat.base + ["logs", "--no-color", "--timestamps"], stdout=fh,  # type: ignore[attr-defined]
                           stderr=subprocess.STDOUT, check=False)
    if not args.no_analyze:
        from . import analyze
        analyze.main([str(runner.out)])


if __name__ == "__main__":
    main()
