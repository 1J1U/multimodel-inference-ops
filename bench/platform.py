"""Service control used by the experiment runner (restart with new env, crash injection).

Two implementations with the same interface:
* ``NativePlatform`` talks to ``mmserve.ops.supervisor`` (no Docker needed).
* ``DockerPlatform`` drives ``docker compose``.
"""
from __future__ import annotations

import os
import subprocess
import time

import httpx

# service -> health URL reachable from the host
HEALTH = {
    "llm": "http://localhost:8000/health",
    "vision": "http://localhost:8002/healthz",
    "image": "http://localhost:9101/metrics",
    "gateway": "http://localhost:8080/healthz",
}
# logical service name -> docker compose service name
COMPOSE_NAME = {"llm": "vllm", "vision": "vision-worker", "image": "image-worker", "gateway": "gateway",
                "redis": "redis", "gpu-exporter": "gpu-exporter"}
PROC_PATTERN = {"image": "mmserve.image_worker", "vision": "mmserve.vision_worker", "gateway": "mmserve.gateway",
                "llm": "vllm"}


def wait_http(url: str, timeout: float) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if httpx.get(url, timeout=2.0).status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        time.sleep(1.0)
    return False


class Platform:
    name = "base"

    def restart(self, service: str, env: dict[str, str] | None = None, timeout: float = 900) -> bool:
        raise NotImplementedError

    def crash(self, service: str) -> dict:
        """Simulate an abrupt process death (SIGKILL); the restart policy must bring it back."""
        raise NotImplementedError

    def stop(self, service: str, abrupt: bool = False) -> None:
        raise NotImplementedError

    def ensure_running(self) -> list[str]:
        """Safety net between scenarios: start anything a previous scenario left stopped."""
        return []

    def start(self, service: str, timeout: float = 900) -> bool:
        raise NotImplementedError

    def status(self) -> dict:
        return {}

    def restarts(self, service: str) -> int | None:
        """Restart-policy restarts of ``service`` so far (None if the platform cannot tell)."""
        return None


class NativePlatform(Platform):
    name = "native"

    def __init__(self, url: str = "http://localhost:7070"):
        self.url = url

    def restart(self, service, env=None, timeout=900):
        r = httpx.post(f"{self.url}/services/{service}/restart", json={"env": env or {}}, timeout=timeout)
        return bool(r.json().get("healthy"))

    def crash(self, service):
        return httpx.post(f"{self.url}/services/{service}/kill", params={"sig": "SIGKILL"}, timeout=10).json()

    def stop(self, service, abrupt=False):
        httpx.post(f"{self.url}/services/{service}/stop", params={"timeout": 0 if abrupt else 30}, timeout=120)

    def ensure_running(self):
        started = []
        for name, st in self.status().items():
            if not st.get("alive"):
                started.append(name)
                self.start(name)
        return started

    def start(self, service, timeout=900):
        try:
            return bool(httpx.post(f"{self.url}/services/{service}/start", timeout=timeout).json().get("healthy"))
        except httpx.TimeoutException:
            return False

    def status(self):
        try:
            return httpx.get(f"{self.url}/status", timeout=5).json()
        except httpx.HTTPError:
            return {}

    def restarts(self, service):
        v = self.status().get(service, {}).get("restarts")
        return int(v) if v is not None else None


class DockerPlatform(Platform):
    name = "docker"

    def __init__(self, compose_files: list[str], project_dir: str = "."):
        self.base = ["docker", "compose"] + sum((["-f", f] for f in compose_files), [])
        self.cwd = project_dir
        self.env_overrides: dict[str, str] = {}

    def _run(self, args: list[str], env: dict[str, str] | None = None, check: bool = True):
        full_env = dict(os.environ)
        full_env.update(self.env_overrides)
        if env:
            full_env.update({k: str(v) for k, v in env.items()})
        return subprocess.run(self.base + args, cwd=self.cwd, env=full_env, check=check,
                              capture_output=True, text=True)

    def restart(self, service, env=None, timeout=900):
        if env:
            self.env_overrides.update({k: str(v) for k, v in env.items()})
        self._run(["up", "-d", "--no-deps", "--force-recreate", COMPOSE_NAME[service]])
        return wait_http(HEALTH[service], timeout) if service in HEALTH else True

    def crash(self, service):
        # `docker kill` marks the container as stopped by the user, so the restart policy
        # would NOT fire. Kill the process *inside* the container instead (containers run
        # with `init: true`, so tini is PID 1 and our process is a child).
        pat = PROC_PATTERN[service]
        code = ("import os,signal\n"
                "me=os.getpid()\n"
                "for p in os.listdir('/proc'):\n"
                "  if p.isdigit() and int(p)!=me and int(p)!=1:\n"
                "    try: c=open(f'/proc/{p}/cmdline','rb').read()\n"
                "    except OSError: continue\n"
                f"    if b'{pat}' in c and b'import os' not in c: os.kill(int(p), signal.SIGKILL); print(p)\n")
        r = self._run(["exec", "-T", COMPOSE_NAME[service], "python", "-c", code], check=False)
        return {"killed": service, "pids": r.stdout.split(), "stderr": r.stderr[-300:]}

    def stop(self, service, abrupt=False):
        self._run(["stop"] + (["-t", "0"] if abrupt else []) + [COMPOSE_NAME[service]])

    def ensure_running(self):
        self._run(["up", "-d", "--no-recreate"], check=False)
        return ["(docker compose up -d --no-recreate)"]

    def start(self, service, timeout=900):
        self._run(["start", COMPOSE_NAME[service]])
        return wait_http(HEALTH[service], timeout) if service in HEALTH else True

    def status(self):
        r = self._run(["ps", "--format", "json"], check=False)
        return {"raw": r.stdout[-4000:]}

    def restarts(self, service):
        cid = self._run(["ps", "-aq", COMPOSE_NAME[service]], check=False).stdout.strip().splitlines()
        if not cid:
            return None
        r = subprocess.run(["docker", "inspect", "-f", "{{.RestartCount}}", cid[0]], capture_output=True, text=True)
        try:
            return int(r.stdout.strip())
        except ValueError:
            return None
