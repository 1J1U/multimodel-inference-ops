"""A tiny shared "GPU" model for mock mode (CPU only, used in CI / no-GPU review).

Mock services register what they are doing on the (single, virtual) GPU in
Redis. Each one slows down in proportion to the *other* workloads' activity and
memory is accounted against a fixed capacity. This is NOT a performance model of
a real GPU; it only reproduces the qualitative effects (time-slicing slowdown,
VRAM exhaustion, memory released when a process dies) so that the whole
pipeline - gateway, queue, scheduling, monitoring, fault injection, analysis -
can be exercised end-to-end without a GPU.
"""
from __future__ import annotations

import os
import threading
from contextlib import contextmanager

import redis

from . import keys

CAPACITY_BYTES = int(float(os.environ.get("MOCK_GPU_MEM_GB", "48")) * 1024**3)
MEM_TTL_S = 3  # a killed process' memory "is freed" when its key expires (graceful exit frees it at once)

# relative SM pressure one active unit of each workload puts on the others
WEIGHTS = {"image": 1.0, "llm": 0.04, "vision": 0.25}

_mine: dict[str, int] = {}
_keeper_started = False
_keeper_lock = threading.Lock()


class MockOOM(RuntimeError):
    pass


def _mem_key(me: str) -> str:
    return f"{keys.MOCK_GPU_MEM}:{me}"


def _active_key(me: str) -> str:
    return f"{keys.MOCK_GPU_ACTIVE}:{me}"


def _keeper(r: redis.Redis) -> None:
    import time
    while True:
        try:
            for me, nbytes in list(_mine.items()):
                r.set(_mem_key(me), nbytes, ex=MEM_TTL_S)
        except redis.RedisError:
            pass
        time.sleep(1.0)


def _release_all(r: redis.Redis) -> None:
    try:
        for me in list(_mine):
            r.delete(_mem_key(me), _active_key(me))
    except redis.RedisError:
        pass


def _ensure_keeper(r: redis.Redis) -> None:
    global _keeper_started
    with _keeper_lock:
        if not _keeper_started:
            import atexit
            atexit.register(_release_all, r)
            threading.Thread(target=_keeper, args=(r,), daemon=True).start()
            _keeper_started = True


def slowdown(r: redis.Redis, me: str) -> float:
    s = 1.0
    for k in r.scan_iter(f"{keys.MOCK_GPU_ACTIVE}:*"):
        name = k.decode().rsplit(":", 1)[-1]
        if name == me:
            continue
        units = max(0.0, float(r.get(k) or 0))
        if name == "llm":
            units = min(units, 32)
        s += WEIGHTS.get(name, 0.2) * units
    return s


def set_active(r: redis.Redis, me: str, units: float) -> None:
    r.set(_active_key(me), units, ex=MEM_TTL_S * 10)


@contextmanager
def active(r: redis.Redis, me: str, units: float = 1.0):
    r.incrbyfloat(_active_key(me), units)
    r.expire(_active_key(me), MEM_TTL_S * 10)
    try:
        yield
    finally:
        r.incrbyfloat(_active_key(me), -units)


def active_units(r: redis.Redis) -> dict[str, float]:
    out = {}
    for k in r.scan_iter(f"{keys.MOCK_GPU_ACTIVE}:*"):
        out[k.decode().rsplit(":", 1)[-1]] = max(0.0, float(r.get(k) or 0))
    return out


def set_mem(r: redis.Redis, me: str, nbytes: int) -> None:
    _mine[me] = int(nbytes)
    r.set(_mem_key(me), int(nbytes), ex=MEM_TTL_S)
    _ensure_keeper(r)


def mem_by_workload(r: redis.Redis) -> dict[str, int]:
    out = {}
    for k in r.scan_iter(f"{keys.MOCK_GPU_MEM}:*"):
        v = r.get(k)
        if v is not None:
            out[k.decode().rsplit(":", 1)[-1]] = int(float(v))
    return out


def used_mem(r: redis.Redis, exclude: str | None = None) -> int:
    return sum(v for k, v in mem_by_workload(r).items() if k != exclude)


def reserve(r: redis.Redis, me: str, base: int, extra: int) -> None:
    """Raise MockOOM if base+extra does not fit next to the other workloads."""
    free = CAPACITY_BYTES - used_mem(r, exclude=me)
    if base + extra > free:
        raise MockOOM(f"CUDA out of memory (mock): tried to allocate {(base + extra) / 2**30:.1f} GiB, "
                      f"{free / 2**30:.1f} GiB free")
    set_mem(r, me, base + extra)
