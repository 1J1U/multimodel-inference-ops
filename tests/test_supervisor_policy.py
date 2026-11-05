import subprocess
import threading
import time

from mmserve.ops.supervisor import Service, Supervisor


def _dead_failure() -> subprocess.Popen:
    proc = subprocess.Popen(["/bin/false"])
    proc.wait(timeout=5)
    return proc


def _supervisor(svc: Service) -> Supervisor:
    sup = Supervisor.__new__(Supervisor)
    sup.services = {svc.name: svc}
    sup.order = [svc.name]
    sup.events = []
    sup.lock = threading.RLock()
    return sup


def test_start_refused_when_free_vram_is_below_budget(monkeypatch):
    monkeypatch.setattr("mmserve.ops.supervisor.query_gpu_mib", lambda index: (100.0, 48_640.0))
    svc = Service(
        name="llm",
        cmd="vllm serve model --gpu-memory-utilization 0.60",
        env={"CUDA_VISIBLE_DEVICES": "0"},
    )
    svc.proc = _dead_failure()
    svc._restart_at = time.time() - 1
    sup = _supervisor(svc)
    sup.tick()
    assert svc.gave_up
    assert svc.restarts == 0
    assert sup.events[-1]["kind"] == "start_refused"
    assert sup.events[-1]["free_mib"] < sup.events[-1]["need_mib"]


def test_restart_stops_at_max_without_spawning():
    svc = Service(name="llm", cmd="vllm serve model --gpu-memory-utilization 0.45")
    svc.proc = _dead_failure()
    svc.restarts = svc.max_restarts
    svc._restart_at = time.time() - 1
    sup = _supervisor(svc)
    sup.tick()
    assert svc.gave_up
    assert svc.restarts == svc.max_restarts
    assert sup.events[-1]["kind"] == "restart_gave_up"
