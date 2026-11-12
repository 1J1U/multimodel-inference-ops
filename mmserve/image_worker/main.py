"""Image-generation worker: pulls jobs from the Redis queue and runs SDXL.

Design points (see docs/ARCHITECTURE.md):
* at-least-once: jobs are claimed with a lease; a heartbeat thread extends it
  while we run. If this process dies, the gateway's reaper re-queues the job.
* batching: up to ``image.max_batch`` jobs with identical shape run together.
* interactive-first: if the gateway signals pressure, we (a) do not start new
  work, (b) shrink batches, and (c) yield the GPU *between denoising steps* of
  an in-flight job (cooperative preemption), bounded by anti-starvation limits.
* OOM guard: with ``image.oom_guard=1`` a CUDA OOM splits the batch / fails the
  single job instead of crashing the process.
"""
from __future__ import annotations

import os
import signal
import threading
import time
from pathlib import Path

import redis
from prometheus_client import Counter, Gauge, Histogram, start_http_server

from mmserve.common import keys
from mmserve.common import logging as jlog
from mmserve.common.jobqueue import THROTTLE_PAUSE, THROTTLE_REDUCE, JobQueue, get_throttle
from mmserve.common.runtime_config import RuntimeConfig
from mmserve.common.settings import get_settings

from .backends import OutOfMemory

S = get_settings()
jlog.configure("image-worker", S.log_dir or None)

JOBS = Counter("image_jobs_total", "image jobs finished by this worker", ["status"])
BATCH = Histogram("image_batch_size", "jobs per diffusion batch", buckets=(1, 2, 3, 4, 6, 8))
INFER = Histogram("image_infer_seconds", "wall time of a diffusion batch (incl. yields)",
                  buckets=(0.5, 1, 2, 3, 5, 8, 12, 20, 30, 60))
QWAIT = Histogram("image_queue_wait_seconds", "job created -> started",
                  buckets=(0.1, 0.5, 1, 2, 5, 10, 20, 40, 80, 160))
YIELD = Counter("image_yield_seconds_total", "seconds spent yielding the GPU to interactive work")
DEFER = Counter("image_defer_seconds_total", "seconds the worker idled because of interactive pressure")
OOM = Counter("image_oom_total", "CUDA OOM events", ["handled"])
BUSY = Gauge("image_worker_busy", "1 while a diffusion batch is running")
THROTTLE = Gauge("image_throttle_level_seen", "throttle level observed by the worker (0 run,1 reduce,2 pause)")
TORCH_MEM = Gauge("image_torch_memory_bytes", "torch CUDA memory", ["kind"])
UP = Gauge("image_worker_up", "1 when the model is loaded and the loop is running")

_stop = threading.Event()
_current: list[str] = []
_current_lock = threading.Lock()


def _heartbeat(r: redis.Redis, q: JobQueue) -> None:
    while not _stop.is_set():
        try:
            r.set(keys.heartbeat(S.worker_id), time.time(), ex=5)
            with _current_lock:
                ids = list(_current)
            q.extend(ids, S.lease_seconds)
        except redis.RedisError as e:
            jlog.warn("heartbeat_failed", error=repr(e))
        _stop.wait(1.0)


def _load_backend(r: redis.Redis):
    if S.backend == "mock":
        from .backends import MockSDXL
        return MockSDXL(r)
    from .backends import SDXLBackend
    return SDXLBackend(S.image_model)


def _compatible(a: dict, b: dict) -> bool:
    return all(a.get(k) == b.get(k) for k in ("width", "height", "steps", "guidance"))


class Worker:
    def __init__(self) -> None:
        self.r = redis.Redis.from_url(S.redis_url)
        self.q = JobQueue(self.r)
        self.cfg = RuntimeConfig(self.r)
        t0 = time.time()
        self.backend = _load_backend(self.r)
        jlog.log("model_loaded", backend=self.backend.name, version=self.backend.version,
                 load_s=round(time.time() - t0, 2), worker=S.worker_id)
        Path(S.output_dir).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ scheduling
    def _pressure(self) -> int:
        if not self.cfg.get("policy.interactive_first"):
            THROTTLE.set(0)
            return 0
        level, _ = get_throttle(self.r)
        THROTTLE.set(level)
        return level

    def _claim_batch(self) -> list[tuple[str, dict]]:
        level = self._pressure()
        if level >= THROTTLE_PAUSE and self.q.oldest_queued_age() < self.cfg.get("image.max_defer_s"):
            time.sleep(0.05)
            DEFER.inc(0.05)
            return []
        max_batch = 1 if level >= THROTTLE_REDUCE else max(1, int(self.cfg.get("image.max_batch")))
        jid = self.q.claim(S.worker_id, S.lease_seconds)
        if jid is None:
            time.sleep(0.02)
            return []
        first = self.q.payload(jid)
        if first is None:  # job hash expired / removed
            return []
        batch = [(jid, first)]
        deadline = time.time() + self.cfg.get("image.batch_wait_ms") / 1000.0
        while len(batch) < max_batch and time.time() < deadline:
            nxt = self.q.claim(S.worker_id, S.lease_seconds)
            if nxt is None:
                time.sleep(0.01)
                continue
            p = self.q.payload(nxt)
            if p is None:
                continue
            if not _compatible(first, p):
                self.q.unclaim_to_front(nxt)
                break
            batch.append((nxt, p))
        return batch

    def _make_on_step(self, created: list[float], acc: dict):
        def on_step(_i: int) -> None:
            if not self.cfg.get("policy.interactive_first"):
                return
            poll = self.cfg.get("image.yield_poll_ms") / 1000.0
            cap = self.cfg.get("image.max_yield_per_step_s")
            max_defer = self.cfg.get("image.max_defer_s")
            t0 = time.time()
            while time.time() - t0 < cap:
                level, _ = get_throttle(self.r)
                if level < THROTTLE_PAUSE or time.time() - min(created) > 3 * max_defer:
                    break
                time.sleep(poll)
            waited = time.time() - t0
            if waited > 0.001:
                acc["yield_s"] += waited
                YIELD.inc(waited)
        return on_step

    # ------------------------------------------------------------ execution
    def _run(self, batch: list[tuple[str, dict]]) -> None:
        ids = [b[0] for b in batch]
        p0 = batch[0][1]
        jobs = [self.q.get(j) or {} for j in ids]
        created = [float(j.get("created_ts", time.time())) for j in jobs]
        started = time.time()
        for c in created:
            QWAIT.observe(started - c)
        with _current_lock:
            _current.extend(ids)
        BUSY.set(1)
        acc = {"yield_s": 0.0}
        self.backend.set_vae_tiling(bool(self.cfg.get("image.vae_tiling")))
        self.backend.set_mem_fraction(float(self.cfg.get("image.mem_fraction")))
        try:
            images = self.backend.generate(
                [b[1]["prompt"] for b in batch], int(p0["width"]), int(p0["height"]), int(p0["steps"]),
                float(p0.get("guidance", 5.0)), [int(b[1].get("seed", 0)) for b in batch],
                on_step=self._make_on_step(created, acc))
        except OutOfMemory as e:
            self._on_oom(batch, e)
            return
        except Exception as e:  # noqa: BLE001 - unexpected backend error: retry elsewhere, keep the worker alive
            jlog.error("generate_failed", jobs=ids, error=repr(e)[:300])
            for jid in ids:
                self.q.fail(jid, f"error: {e!r}"[:200], retryable=True, max_attempts=S.max_attempts)
                JOBS.labels("error").inc()
            return
        finally:
            BUSY.set(0)
            with _current_lock:
                for j in ids:
                    if j in _current:
                        _current.remove(j)
            for k, v in self.backend.memory().items():
                TORCH_MEM.labels(k).set(v)
        infer_s = time.time() - started
        INFER.observe(infer_s)
        BATCH.observe(len(batch))
        for (jid, _), img, c in zip(batch, images, created):
            path = ""
            if img is not None:
                path = str(Path(S.output_dir) / f"{jid}.png")
                img.save(path)
            self.q.complete(jid, {"result_path": path, "queue_wait_s": round(started - c, 4),
                                  "infer_s": round(infer_s, 4), "yield_s": round(acc["yield_s"], 4),
                                  "batch_size": len(batch), "worker": S.worker_id})
            JOBS.labels("done").inc()
        jlog.log("batch_done", jobs=ids, batch_size=len(batch), infer_s=round(infer_s, 3),
                 yield_s=round(acc["yield_s"], 3), width=p0["width"], height=p0["height"], steps=p0["steps"])

    def _on_oom(self, batch: list[tuple[str, dict]], e: Exception) -> None:
        guard = bool(self.cfg.get("image.oom_guard"))
        ids = [b[0] for b in batch]
        jlog.error("cuda_oom", jobs=ids, batch_size=len(batch), guard=guard, error=str(e)[:300])
        if not guard:
            OOM.labels("no").inc()
            # naive behaviour: an unhandled OOM kills the worker; leases expire and the
            # reaper re-queues the job -> the poison job can crash-loop the worker.
            raise SystemExit(f"unhandled CUDA OOM: {e}")
        OOM.labels("yes").inc()
        self.backend.release_memory()
        if len(batch) > 1:  # retry halves: smaller batch -> smaller activation peak
            mid = len(batch) // 2
            for part in (batch[:mid], batch[mid:]):
                for jid, _ in part:
                    self.r.hincrby(keys.job(jid), "oom_splits", 1)
                self._run(part)
            return
        jid = ids[0]
        self.q.fail(jid, f"cuda_oom: {str(e)[:200]}", retryable=False, max_attempts=S.max_attempts)
        JOBS.labels("failed_oom").inc()

    def loop(self) -> None:
        UP.set(1)
        while not _stop.is_set():
            try:
                batch = self._claim_batch()
                if batch:
                    self._run(batch)
            except redis.RedisError as e:
                jlog.warn("redis_error", error=repr(e))
                time.sleep(0.5)
        UP.set(0)
        jlog.log("stopped", worker=S.worker_id)


def main() -> None:
    w = Worker()  # loads the model first: the metrics port doubles as the readiness probe
    start_http_server(S.metrics_port)

    def _graceful(signum, _frame):  # SIGTERM: finish the current batch, then exit
        jlog.log("signal", signum=signum)
        _stop.set()

    signal.signal(signal.SIGTERM, _graceful)
    signal.signal(signal.SIGINT, _graceful)
    threading.Thread(target=_heartbeat, args=(w.r, w.q), daemon=True).start()
    jlog.log("ready", worker=S.worker_id, pid=os.getpid())
    w.loop()


if __name__ == "__main__":
    main()
