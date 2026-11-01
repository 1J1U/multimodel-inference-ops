"""Vision worker: synchronous HTTP API with server-side dynamic (micro-)batching.

Requests are decoded off the event loop, put on an asyncio queue, and a single
batcher task groups up to ``vision.max_batch`` images (waiting at most
``vision.max_wait_ms``) into one GPU forward pass. One GPU thread keeps the
CUDA stream ordered; batching trades a bounded queueing delay for fewer, larger
kernels (higher throughput, less launch overhead, less time-slicing exposure).
"""
from __future__ import annotations

import asyncio
import base64
import io
import os
import time
from concurrent.futures import ThreadPoolExecutor

import redis
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from PIL import Image
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from mmserve.common import logging as jlog
from mmserve.common.runtime_config import RuntimeConfig
from mmserve.common.settings import get_settings

S = get_settings()
jlog.configure("vision-worker", S.log_dir or None)
r = redis.Redis.from_url(S.redis_url)
CFG = RuntimeConfig(r)

REQS = Counter("vision_requests_total", "vision requests", ["status"])
QDEPTH = Gauge("vision_queue_depth", "images waiting for a batch slot")
INFLIGHT = Gauge("vision_inflight", "images in the current GPU batch")
BATCH = Histogram("vision_batch_size", "images per forward pass", buckets=(1, 2, 4, 8, 12, 16, 24, 32))
QWAIT = Histogram("vision_queue_wait_seconds", "time from arrival to batch start",
                  buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))
INFER = Histogram("vision_infer_seconds", "forward pass time per batch",
                  buckets=(0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56))
TORCH_MEM = Gauge("vision_torch_memory_bytes", "torch CUDA memory", ["kind"])

app = FastAPI(title="vision-worker")
BACKEND = None
_q: asyncio.Queue | None = None
_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu")


def _load_backend():
    if S.backend == "mock":
        from .backends import MockDetector
        return MockDetector(r)
    from .backends import TorchvisionDetector
    return TorchvisionDetector(S.vision_model, fp16=os.environ.get("VISION_FP16", "1") == "1")


async def _batcher() -> None:
    assert _q is not None
    loop = asyncio.get_running_loop()
    while True:
        first = await _q.get()
        batch = [first]
        max_b = max(1, int(CFG.get("vision.max_batch")))
        deadline = time.perf_counter() + float(CFG.get("vision.max_wait_ms")) / 1000.0
        while len(batch) < max_b:
            try:
                batch.append(_q.get_nowait())  # greedy: take what is already waiting
                continue
            except asyncio.QueueEmpty:
                pass
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            try:
                batch.append(await asyncio.wait_for(_q.get(), timeout=remaining))
            except asyncio.TimeoutError:
                break
        QDEPTH.set(_q.qsize())
        INFLIGHT.set(len(batch))
        t_start = time.time()
        try:
            outs = await loop.run_in_executor(_pool, BACKEND.infer, [b[0] for b in batch])
            err = None
        except Exception as e:  # noqa: BLE001 - surface any backend failure to every waiter
            outs, err = None, e
        t_end = time.time()
        INFLIGHT.set(0)
        BATCH.observe(len(batch))
        INFER.observe(t_end - t_start)
        for i, (_, t_enq, fut) in enumerate(batch):
            QWAIT.observe(t_start - t_enq)
            if fut.done():
                continue
            if err is not None:
                fut.set_exception(err)
            else:
                fut.set_result({"detections": outs[i], "queue_ms": round((t_start - t_enq) * 1000, 2),
                                "infer_ms": round((t_end - t_start) * 1000, 2), "batch_size": len(batch)})
        if err is not None:
            jlog.error("batch_failed", error=repr(err), batch_size=len(batch))
        for k, v in BACKEND.memory().items():
            TORCH_MEM.labels(k).set(v)


@app.on_event("startup")
async def _startup() -> None:
    global BACKEND, _q
    t0 = time.time()
    BACKEND = await asyncio.get_running_loop().run_in_executor(_pool, _load_backend)
    _q = asyncio.Queue()
    asyncio.create_task(_batcher())
    jlog.log("ready", backend=BACKEND.name, version=getattr(BACKEND, "version", ""), load_s=round(time.time() - t0, 2))


def _decode(b64: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


@app.post("/infer")
async def infer(req: Request):
    if BACKEND is None or _q is None:
        raise HTTPException(503, "loading")
    body = await req.json()
    try:
        img = await asyncio.to_thread(_decode, body["image_b64"])
    except Exception as e:  # noqa: BLE001
        REQS.labels("bad_request").inc()
        raise HTTPException(400, f"invalid image: {e}") from e
    fut = asyncio.get_running_loop().create_future()
    await _q.put((img, time.time(), fut))
    QDEPTH.set(_q.qsize())
    try:
        res = await fut
    except Exception as e:  # noqa: BLE001
        REQS.labels("error").inc()
        raise HTTPException(500, f"inference failed: {e!r}") from e
    REQS.labels("ok").inc()
    return res


@app.get("/stats")
async def stats() -> dict:
    return {"queue_depth": _q.qsize() if _q else 0, "ready": BACKEND is not None}


@app.get("/healthz")
async def healthz() -> dict:
    if BACKEND is None:
        raise HTTPException(503, "loading")
    return {"status": "ok"}


@app.get("/metrics")
async def metrics() -> PlainTextResponse:
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def main() -> None:
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8002")), log_level="warning")


if __name__ == "__main__":
    main()
