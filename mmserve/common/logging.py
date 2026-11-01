"""Structured JSON logging.

Every line is a JSON object with ``ts``, ``service``, ``level``, ``event`` and
free-form fields (``request_id``/``job_id`` for correlation). JSON lines are easy
to grep, to load into pandas during analysis, and to ship to Loki/ELK later.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from typing import Any

_lock = threading.Lock()
_service = os.environ.get("SERVICE_NAME", "mmserve")
_file = None


def configure(service: str, log_dir: str | None = None) -> None:
    global _service, _file
    _service = service
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        _file = open(os.path.join(log_dir, f"{service}.jsonl"), "a", buffering=1)


def log(event: str, level: str = "info", **fields: Any) -> None:
    rec = {"ts": round(time.time(), 6), "service": _service, "level": level, "event": event}
    rec.update(fields)
    line = json.dumps(rec, default=str, ensure_ascii=False)
    with _lock:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()
        if _file is not None:
            _file.write(line + "\n")


def warn(event: str, **fields: Any) -> None:
    log(event, level="warning", **fields)


def error(event: str, **fields: Any) -> None:
    log(event, level="error", **fields)
