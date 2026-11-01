"""Native (no-Docker) process supervisor with a small control API.

Used when Docker / NVIDIA Container Toolkit is not available (common on shared
lab servers) and for the CPU mock stack in CI. It mirrors what Docker Compose
gives us: start order + health gating, restart policy with back-off, log files,
and a control API the benchmark runner uses for fault injection
(``kill -9`` a service) and config changes that need a restart.

Usage::

    python -m mmserve.ops.supervisor --stack configs/stack.mock.yaml --run-dir run/
    curl localhost:7070/status
"""
from __future__ import annotations

import argparse
import os
import re
import shlex
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import uvicorn
import yaml
from fastapi import FastAPI, HTTPException

_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def expand(s: str, env: dict[str, str]) -> str:
    return _VAR.sub(lambda m: env.get(m.group(1), m.group(2) if m.group(2) is not None else ""), s)


@dataclass
class Service:
    name: str
    cmd: str
    env: dict[str, str] = field(default_factory=dict)
    health: str = ""
    restart: str = "on-failure"  # no | on-failure | always
    start_timeout: float = 600.0
    proc: subprocess.Popen | None = None
    restarts: int = 0
    started_at: float = 0.0
    last_exit: int | None = None
    stopped_by_user: bool = False
    overrides: dict[str, str] = field(default_factory=dict)
    log_path: Path | None = None
    _backoff: float = 1.0
    _restart_at: float | None = None  # pending restart-policy restart (scheduled, never slept on under the lock)

    def full_env(self) -> dict[str, str]:
        base = dict(os.environ)
        base.update({k: str(v) for k, v in self.overrides.items()})  # overrides feed ${VAR} expansion
        env = dict(base)
        for k, v in self.env.items():
            env[k] = expand(str(v), base)
        env.update({k: str(v) for k, v in self.overrides.items()})
        env.setdefault("SERVICE_NAME", self.name)
        return env

    def start(self) -> None:
        env = self.full_env()
        argv = shlex.split(expand(self.cmd, env))
        assert self.log_path is not None
        logf = open(self.log_path, "ab", buffering=0)
        self.proc = subprocess.Popen(argv, env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
        self.started_at = time.time()
        self.stopped_by_user = False
        self._restart_at = None

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def signal(self, sig: int) -> None:
        if self.alive():
            os.killpg(self.proc.pid, sig)  # whole process group (vLLM spawns children)

    def stop(self, timeout: float = 30.0) -> None:
        self.stopped_by_user = True
        if not self.alive():
            return
        self.signal(signal.SIGTERM)
        try:
            self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.signal(signal.SIGKILL)
            self.proc.wait(timeout=10)
        self.last_exit = self.proc.returncode

    def healthy(self) -> bool:
        if not self.health:
            return self.alive()
        url = expand(self.health, self.full_env())
        if url.startswith("redis://"):
            import redis
            try:
                return bool(redis.Redis.from_url(url, socket_timeout=1).ping())
            except Exception:  # noqa: BLE001
                return False
        try:
            return httpx.get(url, timeout=2.0).status_code == 200
        except httpx.HTTPError:
            return False

    def status(self) -> dict[str, Any]:
        return {"name": self.name, "pid": self.proc.pid if self.proc else None, "alive": self.alive(),
                "restarts": self.restarts, "started_at": self.started_at, "last_exit": self.last_exit,
                "stopped_by_user": self.stopped_by_user, "overrides": self.overrides}


class Supervisor:
    def __init__(self, stack_file: str, run_dir: str):
        spec = yaml.safe_load(Path(stack_file).read_text())
        self.run_dir = Path(run_dir)
        (self.run_dir / "logs").mkdir(parents=True, exist_ok=True)
        self.order: list[str] = []
        self.services: dict[str, Service] = {}
        for name, s in spec["services"].items():
            svc = Service(name=name, cmd=s["cmd"], env=s.get("env", {}), health=s.get("health", ""),
                          restart=s.get("restart", "on-failure"), start_timeout=float(s.get("start_timeout", 600)))
            svc.log_path = self.run_dir / "logs" / f"{name}.log"
            self.services[name] = svc
            self.order.append(name)
        self.lock = threading.RLock()
        self.events: list[dict[str, Any]] = []

    def event(self, kind: str, **kw: Any) -> None:
        rec = {"ts": time.time(), "kind": kind, **kw}
        self.events.append(rec)
        print(f"[supervisor] {rec}", flush=True)

    def wait_healthy(self, svc: Service) -> bool:
        t0 = time.time()
        while time.time() - t0 < svc.start_timeout:
            if not svc.alive():
                return False
            if svc.healthy():
                return True
            time.sleep(0.5)
        return False

    def up(self) -> None:
        for name in self.order:
            svc = self.services[name]
            with self.lock:
                svc.start()
            self.event("start", service=name, pid=svc.proc.pid)
            ok = self.wait_healthy(svc)
            self.event("healthy" if ok else "unhealthy", service=name, after_s=round(time.time() - svc.started_at, 1))
            if not ok:
                raise SystemExit(f"service {name} failed to become healthy; see {svc.log_path}")

    def watch(self) -> None:
        """Restart policy loop (like Docker's restart: on-failure / always).

        Back-off is *scheduled* (``_restart_at``) instead of slept on while holding the lock, so the
        control API (stop/start/restart) is never blocked and never races a pending policy restart.
        """
        while True:
            with self.lock:
                now = time.time()
                for svc in self.services.values():
                    if svc.proc is None or svc.alive() or svc.stopped_by_user:
                        svc._restart_at = None if svc.stopped_by_user else svc._restart_at
                        continue
                    code = svc.proc.returncode
                    if svc.restart == "no" or (svc.restart == "on-failure" and code == 0):
                        continue
                    if svc._restart_at is None:
                        svc.last_exit = code
                        if now - svc.started_at > 30:
                            svc._backoff = 1.0  # it ran fine for a while: reset back-off
                        svc._restart_at = now + svc._backoff
                        self.event("exited", service=svc.name, code=code, restart_in_s=svc._backoff)
                        svc._backoff = min(svc._backoff * 2, 15.0)
                    elif now >= svc._restart_at:
                        svc.restarts += 1
                        svc.start()
                        self.event("restarted", service=svc.name, pid=svc.proc.pid, restarts=svc.restarts)
            time.sleep(0.2)

    def down(self) -> None:
        for name in reversed(self.order):
            self.services[name].stop()
            self.event("stopped", service=name)


def build_api(sup: Supervisor) -> FastAPI:
    api = FastAPI(title="mmserve-supervisor")

    def get(name: str) -> Service:
        if name not in sup.services:
            raise HTTPException(404, f"unknown service {name}")
        return sup.services[name]

    @api.get("/status")
    def status() -> dict:
        return {n: s.status() for n, s in sup.services.items()}

    @api.get("/events")
    def events() -> list:
        return sup.events

    @api.post("/services/{name}/kill")
    def kill(name: str, sig: str = "SIGKILL") -> dict:
        svc = get(name)
        with sup.lock:
            pid = svc.proc.pid if svc.proc else None
            svc.signal(getattr(signal, sig))
        sup.event("killed", service=name, signal=sig, pid=pid)
        return {"killed": name, "pid": pid}

    @api.post("/services/{name}/stop")
    def stop(name: str, timeout: float = 30.0) -> dict:
        """timeout=0 -> immediate SIGKILL (simulated outage); otherwise graceful SIGTERM first."""
        svc = get(name)
        with sup.lock:  # mark first so the restart policy leaves it alone
            svc.stopped_by_user = True
            svc._restart_at = None
        if timeout <= 0:
            svc.signal(signal.SIGKILL)
            if svc.proc is not None:
                svc.proc.wait(timeout=10)
        else:
            svc.stop(timeout=timeout)
        sup.event("stopped", service=name, timeout=timeout)
        return svc.status()

    @api.post("/services/{name}/start")
    def start(name: str) -> dict:
        svc = get(name)
        with sup.lock:
            if not svc.alive():
                svc.start()
        sup.event("start", service=name, pid=svc.proc.pid)
        return {"healthy": sup.wait_healthy(svc), **svc.status()}

    @api.post("/services/{name}/restart")
    def restart(name: str, body: dict | None = None) -> dict:
        svc = get(name)
        with sup.lock:  # cancel any pending policy restart before stopping
            svc.stopped_by_user = True
            svc._restart_at = None
        svc.stop()
        with sup.lock:
            if body and "env" in body:
                svc.overrides = {k: str(v) for k, v in body["env"].items()}
            if svc.alive():  # defensive: never run two copies
                svc.stop(timeout=5)
            svc.start()
        sup.event("restart_requested", service=name, overrides=svc.overrides)
        ok = sup.wait_healthy(svc)
        sup.event("healthy" if ok else "unhealthy", service=name, after_s=round(time.time() - svc.started_at, 1))
        return {"healthy": ok, **svc.status()}

    return api


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack", required=True)
    ap.add_argument("--run-dir", default="run")
    ap.add_argument("--port", type=int, default=7070)
    args = ap.parse_args()
    sup = Supervisor(args.stack, args.run_dir)

    def _term(*_):
        sup.down()
        os._exit(0)

    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGINT, _term)
    sup.up()
    threading.Thread(target=sup.watch, daemon=True).start()
    (Path(args.run_dir) / "supervisor.pid").write_text(str(os.getpid()))
    print(f"[supervisor] all services healthy; control API on :{args.port}", flush=True)
    uvicorn.run(build_api(sup), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
