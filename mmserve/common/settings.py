"""Static (process-start) settings read from environment variables.

Runtime-tunable knobs live in :mod:`mmserve.common.runtime_config` (Redis-backed),
so experiments can change policies without restarting GPU processes.
"""
from __future__ import annotations

import os
import socket
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


@dataclass(frozen=True)
class Settings:
    # wiring
    redis_url: str = field(default_factory=lambda: _env("REDIS_URL", "redis://localhost:6379/0"))
    llm_url: str = field(default_factory=lambda: _env("LLM_URL", "http://localhost:8000"))
    llm_model: str = field(default_factory=lambda: _env("LLM_SERVED_NAME", "llm"))  # vLLM --served-model-name
    vision_url: str = field(default_factory=lambda: _env("VISION_URL", "http://localhost:8002"))
    # backends: "real" (GPU models) or "mock" (CPU simulation for CI / no-GPU review)
    backend: str = field(default_factory=lambda: _env("MMSERVE_BACKEND", "real"))
    # image worker
    image_model: str = field(default_factory=lambda: _env("IMAGE_MODEL", "stabilityai/stable-diffusion-xl-base-1.0"))
    output_dir: str = field(default_factory=lambda: _env("OUTPUT_DIR", "./data/outputs"))
    worker_id: str = field(default_factory=lambda: _env("WORKER_ID", socket.gethostname()))
    lease_seconds: float = field(default_factory=lambda: _env_float("LEASE_SECONDS", 15.0))
    max_attempts: int = field(default_factory=lambda: _env_int("MAX_ATTEMPTS", 3))
    metrics_port: int = field(default_factory=lambda: _env_int("METRICS_PORT", 9101))
    # vision worker
    vision_model: str = field(default_factory=lambda: _env("VISION_MODEL", "fasterrcnn_resnet50_fpn_v2"))
    # misc
    service_name: str = field(default_factory=lambda: _env("SERVICE_NAME", "mmserve"))
    log_dir: str = field(default_factory=lambda: _env("LOG_DIR", ""))


def get_settings() -> Settings:
    return Settings()
