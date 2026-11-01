"""Minimal GPU exporter (NVML) for Prometheus.

Why not dcgm-exporter? It needs the DCGM host engine and is heavier to set up on a
shared lab server; NVML via ``nvidia-ml-py`` gives the metrics this project needs
(utilisation, memory, per-process memory, power, clocks, throttling) everywhere
the NVIDIA driver is present. In mock mode the values come from the shared mock GPU.
"""
from __future__ import annotations

import os
import time

from prometheus_client import Gauge, start_http_server

from mmserve.common.settings import get_settings

S = get_settings()
LBL = ["gpu", "name"]
UTIL = Gauge("gpu_utilization_percent", "SM busy % over the last sample period", LBL)
MEM_UTIL = Gauge("gpu_memory_bandwidth_utilization_percent", "memory controller busy %", LBL)
MEM_USED = Gauge("gpu_memory_used_bytes", "framebuffer used", LBL)
MEM_TOTAL = Gauge("gpu_memory_total_bytes", "framebuffer total", LBL)
POWER = Gauge("gpu_power_watts", "board power draw", LBL)
TEMP = Gauge("gpu_temperature_celsius", "GPU temperature", LBL)
SM_CLOCK = Gauge("gpu_sm_clock_mhz", "SM clock", LBL)
THROTTLE = Gauge("gpu_clock_throttle_reasons", "NVML clocks throttle reason bitmask", LBL)
PROC_MEM = Gauge("gpu_process_memory_bytes", "per-process GPU memory", ["gpu", "pid", "process"])
NPROC = Gauge("gpu_compute_processes", "number of compute processes", LBL)


def _proc_name(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            parts = f.read().split(b"\0")
        cmd = " ".join(p.decode(errors="ignore") for p in parts if p)
        for tag in ("vllm", "image_worker", "vision_worker", "llm_mock"):
            if tag in cmd:
                return tag
        return os.path.basename(parts[0].decode(errors="ignore")) or str(pid)
    except OSError:
        return "unknown"  # other PID namespace (e.g. another container)


def run_nvml(interval: float, gpu_filter: set[int] | None) -> None:
    import pynvml as nv

    nv.nvmlInit()
    n = nv.nvmlDeviceGetCount()
    handles = [(i, nv.nvmlDeviceGetHandleByIndex(i)) for i in range(n) if not gpu_filter or i in gpu_filter]
    seen: set[tuple] = set()
    while True:
        cur: set[tuple] = set()
        for i, h in handles:
            name = nv.nvmlDeviceGetName(h)
            name = name.decode() if isinstance(name, bytes) else name
            lab = (str(i), name)
            u = nv.nvmlDeviceGetUtilizationRates(h)
            UTIL.labels(*lab).set(u.gpu)
            MEM_UTIL.labels(*lab).set(u.memory)
            m = nv.nvmlDeviceGetMemoryInfo(h)
            MEM_USED.labels(*lab).set(m.used)
            MEM_TOTAL.labels(*lab).set(m.total)
            try:
                POWER.labels(*lab).set(nv.nvmlDeviceGetPowerUsage(h) / 1000.0)
                TEMP.labels(*lab).set(nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU))
                SM_CLOCK.labels(*lab).set(nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM))
                reasons = (getattr(nv, "nvmlDeviceGetCurrentClocksEventReasons", None)
                           or getattr(nv, "nvmlDeviceGetCurrentClocksThrottleReasons"))
                THROTTLE.labels(*lab).set(reasons(h))
            except (nv.NVMLError, AttributeError):
                pass
            procs = nv.nvmlDeviceGetComputeRunningProcesses(h)
            NPROC.labels(*lab).set(len(procs))
            for p in procs:
                key = (str(i), str(p.pid), _proc_name(p.pid))
                PROC_MEM.labels(*key).set(p.usedGpuMemory or 0)
                cur.add(key)
        for key in seen - cur:
            PROC_MEM.remove(*key)
        seen = cur
        time.sleep(interval)


def run_mock(interval: float) -> None:
    import redis

    from mmserve.common import mockgpu

    r = redis.Redis.from_url(S.redis_url)
    lab = ("0", "MOCK-GPU")
    MEM_TOTAL.labels(*lab).set(mockgpu.CAPACITY_BYTES)
    seen: set[str] = set()
    while True:
        try:
            act = mockgpu.active_units(r)
            busy = min(100.0, 100.0 * (min(1.0, act.get("image", 0)) * 0.95 + min(1.0, act.get("llm", 0) / 4) * 0.6
                                       + min(1.0, act.get("vision", 0)) * 0.5))
            UTIL.labels(*lab).set(busy)
            mem = mockgpu.mem_by_workload(r)
            MEM_USED.labels(*lab).set(sum(mem.values()))
            for k, v in mem.items():
                PROC_MEM.labels("0", k, k).set(v)
            for k in seen - set(mem):
                PROC_MEM.remove("0", k, k)
            seen = set(mem)
            POWER.labels(*lab).set(80 + 2.2 * busy)
        except redis.RedisError:
            pass
        time.sleep(interval)


def main() -> None:
    port = int(os.environ.get("PORT", "9400"))
    interval = float(os.environ.get("GPU_EXPORTER_INTERVAL", "0.5"))
    start_http_server(port)
    flt = os.environ.get("GPU_INDEXES", "").strip()
    gpu_filter = {int(x) for x in flt.split(",") if x != ""} or None
    if S.backend == "mock":
        run_mock(interval)
    else:
        run_nvml(interval, gpu_filter)


if __name__ == "__main__":
    main()
