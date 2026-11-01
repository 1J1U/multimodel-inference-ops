"""Runtime-tunable configuration shared through Redis.

Why: GPU processes (vLLM, SDXL) take 30-90 s to (re)load. Scheduling/batching
policies are therefore stored in a Redis hash and polled by every service, so an
experiment can flip a policy (e.g. dynamic batching on/off) in < 1 s without a
restart. Only settings that truly need a restart (vLLM memory budget, model
version) go through environment variables.
"""
from __future__ import annotations

import threading
import time
from typing import Any

import redis

from . import keys

# name -> (type, default, description)
SCHEMA: dict[str, tuple[type, Any, str]] = {
    # --- gateway admission control / validation
    "gw.llm_max_inflight": (int, 0, "Max concurrent LLM requests admitted by the gateway (0 = unlimited)"),
    "gw.vision_max_inflight": (int, 0, "Max concurrent vision requests (0 = unlimited)"),
    "gw.image_max_queue": (int, 0, "Max queued image jobs before 429 (0 = unlimited)"),
    "gw.max_image_pixels": (int, 0, "Reject image requests above W*H pixels (0 = no validation)"),
    "gw.request_timeout_s": (float, 120.0, "Upstream timeout for sync requests"),
    "gw.cb_failure_threshold": (int, 5, "Circuit breaker: consecutive failures to open"),
    "gw.cb_open_seconds": (float, 10.0, "Circuit breaker: open duration before half-open probe"),
    # --- interactive-first scheduling (pressure controller in gateway, enforced in image worker)
    "policy.interactive_first": (int, 0, "1 = throttle/pause image generation while LLM/vision are under pressure"),
    "pressure.llm_running_hi": (int, 4, "LLM running requests at which image work pauses"),
    "pressure.llm_waiting_hi": (int, 1, "LLM waiting requests at which image work pauses"),
    "pressure.vision_queue_hi": (int, 8, "Vision queue depth at which image work pauses"),
    "pressure.llm_running_lo": (int, 1, "LLM running requests at which image batch is reduced to 1"),
    "image.max_defer_s": (float, 20.0, "Anti-starvation: a queued image job older than this runs regardless of pressure"),
    "image.yield_poll_ms": (int, 20, "Sleep granularity while yielding between denoising steps"),
    "image.max_yield_per_step_s": (float, 0.3, "Max time a running job may yield after one denoising step"),
    # --- image worker
    "image.max_batch": (int, 1, "Max jobs per diffusion batch (same resolution/steps)"),
    "image.batch_wait_ms": (int, 50, "Wait to fill a batch"),
    "image.oom_guard": (int, 0, "1 = catch CUDA OOM, split batch / fail job gracefully instead of crashing"),
    "image.vae_tiling": (int, 0, "1 = tiled VAE decode (lower peak VRAM for large images)"),
    "image.mem_fraction": (float, 0.0, "Cap the image worker's CUDA allocations to this fraction of VRAM "
                                       "(0 = no cap) so one huge job cannot starve co-located models"),
    # --- vision worker (dynamic batching)
    "vision.max_batch": (int, 1, "Max images per detector forward pass (1 = no batching)"),
    "vision.max_wait_ms": (float, 0.0, "Max wait to fill a batch"),
}


def defaults() -> dict[str, Any]:
    return {k: v[1] for k, v in SCHEMA.items()}


def coerce(name: str, value: Any) -> Any:
    if name not in SCHEMA:
        raise KeyError(f"unknown config key: {name}")
    typ = SCHEMA[name][0]
    if typ is int:
        return int(float(value))
    return typ(value)


class RuntimeConfig:
    """Cached view of the Redis config hash, refreshed at most every ``ttl`` seconds."""

    def __init__(self, r: redis.Redis, ttl: float = 1.0):
        self._r = r
        self._ttl = ttl
        self._cache: dict[str, Any] = defaults()
        self._ts = 0.0
        self._lock = threading.Lock()

    def refresh(self) -> dict[str, Any]:
        try:
            raw = self._r.hgetall(keys.CONFIG)
        except redis.RedisError:
            return self._cache  # keep last known good config if Redis blips
        cfg = defaults()
        for k, v in raw.items():
            k = k.decode() if isinstance(k, bytes) else k
            v = v.decode() if isinstance(v, bytes) else v
            if k in SCHEMA:
                try:
                    cfg[k] = coerce(k, v)
                except (TypeError, ValueError):
                    pass
        with self._lock:
            self._cache = cfg
            self._ts = time.time()
        return cfg

    def get(self, name: str) -> Any:
        if time.time() - self._ts > self._ttl:
            self.refresh()
        return self._cache[name]

    def all(self) -> dict[str, Any]:
        if time.time() - self._ts > self._ttl:
            self.refresh()
        return dict(self._cache)


def set_values(r: redis.Redis, values: dict[str, Any]) -> dict[str, Any]:
    clean = {k: coerce(k, v) for k, v in values.items()}
    if clean:
        r.hset(keys.CONFIG, mapping={k: str(v) for k, v in clean.items()})
    return clean


def reset(r: redis.Redis) -> None:
    r.delete(keys.CONFIG)
