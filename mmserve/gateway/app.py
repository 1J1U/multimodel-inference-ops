"""API gateway: single entry point for the three workloads.

* LLM chat      -> sync, token streaming (SSE) proxied to vLLM (OpenAI API)
* Vision detect -> sync, forwarded to the vision worker (which micro-batches)
* Image generate-> async job: 202 + job id, executed by image workers via Redis

Cross-cutting: admission control (429), request validation, circuit breakers
(503 fast-fail), structured logs with request ids, Prometheus metrics, the
lease reaper for the job queue, and the interactive-first pressure controller.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import httpx
import redis
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from prometheus_client.parser import text_string_to_metric_families

from mmserve.common import keys
from mmserve.common import logging as jlog
from mmserve.common import runtime_config as rc
from mmserve.common.jobqueue import THROTTLE_PAUSE, THROTTLE_REDUCE, THROTTLE_RUN, JobQueue, set_throttle
from mmserve.common.settings import get_settings

from .resilience import Admission, CircuitBreaker

S = get_settings()
jlog.configure("gateway", S.log_dir or None)
R = redis.Redis.from_url(S.redis_url)
Q = JobQueue(R)
CFG = rc.RuntimeConfig(R)

# ------------------------------------------------------------------ metrics
REQS = Counter("gw_requests_total", "requests by workload and outcome", ["workload", "status"])
LAT = Histogram("gw_request_seconds", "gateway end-to-end latency (sync workloads)", ["workload"],
                buckets=(0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.5, 3, 6, 12, 25, 50, 100))
TTFT = Histogram("gw_llm_ttft_seconds", "time to first token seen at the gateway",
                 buckets=(0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.5, 3, 6, 12, 30))
INFLIGHT = Gauge("gw_inflight", "in-flight requests at the gateway", ["workload"])
IMG_Q = Gauge("gw_image_queue", "image job queue state", ["state"])
IMG_AGE = Gauge("gw_image_oldest_queued_age_seconds", "age of the oldest queued image job")
IMG_CNT = Gauge("gw_image_jobs", "image job counters (from Redis)", ["kind"])
CB = Gauge("gw_circuit_state", "0 closed, 1 open, 2 half-open", ["backend"])
PRESSURE = Gauge("gw_pressure_level", "interactive pressure -> image throttle (0 run,1 reduce,2 pause)")
PIN = Gauge("gw_pressure_input", "inputs of the pressure controller", ["signal"])
WORKERS = Gauge("gw_image_workers_alive", "image workers with a fresh heartbeat")
REAPED = Counter("gw_reaped_total", "jobs recovered from expired leases", ["outcome"])

ADM = {w: Admission(w) for w in ("llm", "vision", "image")}
BREAKERS = {"llm": CircuitBreaker("llm"), "vision": CircuitBreaker("vision")}
STATE: dict[str, Any] = {"vllm_running": 0.0, "vllm_waiting": 0.0, "vision_queue": 0.0, "pressure": 0,
                         "pressure_reason": ""}
CLIENT: httpx.AsyncClient | None = None


def _breaker(name: str) -> CircuitBreaker:
    b = BREAKERS[name]
    b.configure(CFG.get("gw.cb_failure_threshold"), CFG.get("gw.cb_open_seconds"))
    return b


def _record_failure(name: str, rid: str, err: str) -> None:
    if _breaker(name).failure():
        jlog.error("circuit_opened", backend=name, request_id=rid, error=err)
    CB.labels(name).set(BREAKERS[name].state)


def _record_success(name: str) -> None:
    BREAKERS[name].success()
    CB.labels(name).set(BREAKERS[name].state)


# ------------------------------------------------------------------ background loops
async def _reaper_loop() -> None:
    while True:
        try:
            for item in await asyncio.to_thread(Q.reap, S.max_attempts):
                jid, outcome = item.rsplit(":", 1)
                REAPED.labels(outcome).inc()
                jlog.warn("lease_expired", job_id=jid, outcome=outcome)
            d = await asyncio.to_thread(Q.depth)
            for k, v in d.items():
                IMG_Q.labels(k).set(v)
            IMG_AGE.set(await asyncio.to_thread(Q.oldest_queued_age))
            for k, v in (await asyncio.to_thread(Q.counters)).items():
                IMG_CNT.labels(k).set(v)
            alive = 0
            for _ in R.scan_iter(keys.HEARTBEAT_PATTERN):
                alive += 1
            WORKERS.set(alive)
        except redis.RedisError as e:
            jlog.warn("reaper_redis_error", error=repr(e))
        await asyncio.sleep(1.0)


def _parse_vllm(text: str) -> tuple[float, float]:
    running = waiting = 0.0
    for fam in text_string_to_metric_families(text):
        for s in fam.samples:
            if s.name == "vllm:num_requests_running":
                running += s.value
            elif s.name == "vllm:num_requests_waiting":
                waiting += s.value
    return running, waiting


async def _pressure_loop() -> None:
    """Interactive-first controller: tells image workers to run / reduce / pause.

    Inputs are cheap, local signals: LLM and vision in-flight counts at the
    gateway, vLLM's own waiting queue, and the vision worker's batch queue.
    """
    assert CLIENT is not None
    tick = 0
    while True:
        try:
            if tick % 2 == 0:  # scrape backends every 0.5 s
                try:
                    resp = await CLIENT.get(f"{S.llm_url}/metrics", timeout=1.0)
                    STATE["vllm_running"], STATE["vllm_waiting"] = _parse_vllm(resp.text)
                except (httpx.HTTPError, ValueError):
                    pass
                try:
                    resp = await CLIENT.get(f"{S.vision_url}/stats", timeout=1.0)
                    STATE["vision_queue"] = float(resp.json().get("queue_depth", 0))
                except (httpx.HTTPError, ValueError):
                    pass
            llm_load = max(ADM["llm"].inflight, STATE["vllm_running"] + STATE["vllm_waiting"])
            vis_load = max(ADM["vision"].inflight, STATE["vision_queue"])
            PIN.labels("llm_inflight").set(llm_load)
            PIN.labels("vllm_waiting").set(STATE["vllm_waiting"])
            PIN.labels("vision_inflight").set(vis_load)
            level, reason = THROTTLE_RUN, "idle"
            if CFG.get("policy.interactive_first"):
                if STATE["vllm_waiting"] >= CFG.get("pressure.llm_waiting_hi") > 0:
                    level, reason = THROTTLE_PAUSE, "llm_waiting"
                elif llm_load >= CFG.get("pressure.llm_running_hi"):
                    level, reason = THROTTLE_PAUSE, "llm_busy"
                elif vis_load >= CFG.get("pressure.vision_queue_hi"):
                    level, reason = THROTTLE_PAUSE, "vision_queue"
                elif llm_load >= CFG.get("pressure.llm_running_lo"):
                    level, reason = THROTTLE_REDUCE, "llm_active"
            if level != STATE["pressure"]:
                jlog.log("pressure_change", level=level, reason=reason, llm_load=llm_load, vision_load=vis_load)
            STATE["pressure"], STATE["pressure_reason"] = level, reason
            PRESSURE.set(level)
            await asyncio.to_thread(set_throttle, R, level, reason)
        except redis.RedisError as e:
            jlog.warn("pressure_redis_error", error=repr(e))
        tick += 1
        await asyncio.sleep(0.25)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global CLIENT
    CLIENT = httpx.AsyncClient(limits=httpx.Limits(max_connections=2000, max_keepalive_connections=200),
                               timeout=httpx.Timeout(120.0, connect=3.0))
    for b in BREAKERS:
        CB.labels(b).set(0)
    tasks = [asyncio.create_task(_reaper_loop()), asyncio.create_task(_pressure_loop())]
    jlog.log("ready", llm_url=S.llm_url, vision_url=S.vision_url)
    yield
    for t in tasks:
        t.cancel()
    await CLIENT.aclose()


app = FastAPI(title="mmserve-gateway", lifespan=lifespan)


def _rid(req: Request) -> str:
    return req.headers.get("x-request-id") or uuid.uuid4().hex[:16]


def _reject(workload: str, rid: str, code: int, msg: str, retry_after: float | None = None) -> JSONResponse:
    REQS.labels(workload, {429: "rejected", 503: "circuit_open", 400: "bad_request"}.get(code, "error")).inc()
    headers = {"x-request-id": rid}
    if retry_after:
        headers["retry-after"] = str(int(retry_after))
    jlog.log("request_rejected", workload=workload, request_id=rid, code=code, reason=msg)
    return JSONResponse({"error": msg, "request_id": rid}, status_code=code, headers=headers)


# ------------------------------------------------------------------ LLM
@app.post("/v1/llm/chat")
async def llm_chat(req: Request):
    rid = _rid(req)
    body = await req.json()
    adm = ADM["llm"]
    if not adm.try_acquire(CFG.get("gw.llm_max_inflight")):
        return _reject("llm", rid, 429, "llm at capacity", retry_after=1)
    if not _breaker("llm").allow():
        adm.release()
        return _reject("llm", rid, 503, "llm backend circuit open", retry_after=CFG.get("gw.cb_open_seconds"))
    INFLIGHT.labels("llm").set(adm.inflight)
    t0 = time.time()
    payload = {
        "model": S.llm_model,
        "messages": body.get("messages", []),
        "max_tokens": int(body.get("max_tokens", 128)),
        "temperature": float(body.get("temperature", 0.0)),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if body.get("ignore_eos"):
        payload["ignore_eos"] = True  # vLLM extension: fixed output length for controlled benchmarks
    want_stream = bool(body.get("stream", True))
    assert CLIENT is not None

    async def upstream():
        """Yield raw SSE lines from vLLM; release admission + record metrics at the end."""
        status, ttft, n_chunks, usage = "ok", None, 0, None
        try:
            async with CLIENT.stream("POST", f"{S.llm_url}/v1/chat/completions", json=payload,
                                     headers={"x-request-id": rid},
                                     timeout=httpx.Timeout(CFG.get("gw.request_timeout_s"), connect=3.0)) as resp:
                if resp.status_code >= 500:
                    status = "error"
                    _record_failure("llm", rid, f"http {resp.status_code}")
                    yield f"data: {json.dumps({'error': f'upstream {resp.status_code}'})}\n\n"
                    return
                if resp.status_code >= 400:
                    status = "bad_request"
                    text = (await resp.aread()).decode(errors="ignore")
                    yield f"data: {json.dumps({'error': text[:500]})}\n\n"
                    return
                # The backend accepted the request -> it is alive. Close the breaker now rather than
                # after the whole stream: a half-open probe would otherwise block traffic for a full
                # generation (several seconds) after the backend has already recovered.
                _record_success("llm")
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data != "[DONE]":
                        try:
                            obj = json.loads(data)
                            if obj.get("usage"):
                                usage = obj["usage"]
                            if obj.get("choices") and obj["choices"][0].get("delta", {}).get("content"):
                                n_chunks += 1
                                if ttft is None:
                                    ttft = time.time() - t0
                                    TTFT.observe(ttft)
                        except json.JSONDecodeError:
                            pass
                    yield line + "\n\n"
        except httpx.TimeoutException:
            status = "timeout"
            _record_failure("llm", rid, "timeout")
            yield f"data: {json.dumps({'error': 'upstream timeout'})}\n\n"
        except httpx.HTTPError as e:
            status = "error"
            _record_failure("llm", rid, repr(e))
            yield f"data: {json.dumps({'error': 'upstream unavailable'})}\n\n"
        finally:
            adm.release()
            INFLIGHT.labels("llm").set(adm.inflight)
            dt = time.time() - t0
            REQS.labels("llm", status).inc()
            if status == "ok":
                LAT.labels("llm").observe(dt)
            jlog.log("request_done", workload="llm", request_id=rid, status=status, latency_s=round(dt, 4),
                     ttft_s=round(ttft, 4) if ttft else None, chunks=n_chunks,
                     completion_tokens=(usage or {}).get("completion_tokens"))

    if want_stream:
        return StreamingResponse(upstream(), media_type="text/event-stream", headers={"x-request-id": rid})
    # non-streaming: aggregate on the gateway
    text_parts, usage, err = [], None, None
    async for line in upstream():
        data = line[5:].strip()
        if data == "[DONE]":
            continue
        obj = json.loads(data)
        if "error" in obj:
            err = obj["error"]
        if obj.get("usage"):
            usage = obj["usage"]
        for ch in obj.get("choices", []):
            text_parts.append(ch.get("delta", {}).get("content") or "")
    if err:
        return JSONResponse({"error": err, "request_id": rid}, status_code=502)
    return {"request_id": rid, "text": "".join(text_parts), "usage": usage, "latency_s": round(time.time() - t0, 4)}


# ------------------------------------------------------------------ Vision
@app.post("/v1/vision/detect")
async def vision_detect(req: Request):
    rid = _rid(req)
    body = await req.json()
    if "image_b64" not in body:
        return _reject("vision", rid, 400, "image_b64 required")
    adm = ADM["vision"]
    if not adm.try_acquire(CFG.get("gw.vision_max_inflight")):
        return _reject("vision", rid, 429, "vision at capacity", retry_after=1)
    if not _breaker("vision").allow():
        adm.release()
        return _reject("vision", rid, 503, "vision backend circuit open", retry_after=CFG.get("gw.cb_open_seconds"))
    INFLIGHT.labels("vision").set(adm.inflight)
    t0 = time.time()
    status = "ok"
    assert CLIENT is not None
    try:
        resp = await CLIENT.post(f"{S.vision_url}/infer", json={"image_b64": body["image_b64"]},
                                 headers={"x-request-id": rid}, timeout=CFG.get("gw.request_timeout_s"))
        if resp.status_code >= 500:
            status = "error"
            _record_failure("vision", rid, f"http {resp.status_code}")
            return JSONResponse({"error": "vision backend error", "request_id": rid}, status_code=502)
        if resp.status_code >= 400:
            status = "bad_request"
            return JSONResponse(resp.json(), status_code=resp.status_code)
        _record_success("vision")
        out = resp.json()
        out["request_id"] = rid
        out["gateway_ms"] = round((time.time() - t0) * 1000, 2)
        return out
    except httpx.TimeoutException:
        status = "timeout"
        _record_failure("vision", rid, "timeout")
        return JSONResponse({"error": "vision timeout", "request_id": rid}, status_code=504)
    except httpx.HTTPError as e:
        status = "error"
        _record_failure("vision", rid, repr(e))
        return JSONResponse({"error": "vision unavailable", "request_id": rid}, status_code=502)
    finally:
        adm.release()
        INFLIGHT.labels("vision").set(adm.inflight)
        dt = time.time() - t0
        REQS.labels("vision", status).inc()
        if status == "ok":
            LAT.labels("vision").observe(dt)
        jlog.log("request_done", workload="vision", request_id=rid, status=status, latency_s=round(dt, 4))


# ------------------------------------------------------------------ Image (async jobs)
@app.post("/v1/image/generate", status_code=202)
async def image_generate(req: Request):
    rid = _rid(req)
    body = await req.json()
    try:
        w, h = int(body.get("width", 768)), int(body.get("height", 768))
        steps = int(body.get("steps", 20))
        guidance = float(body.get("guidance", 5.0))
        prompt = str(body["prompt"])[:2000]
    except (KeyError, TypeError, ValueError):
        return _reject("image", rid, 400, "prompt (str), width/height/steps (int) required")
    if w % 8 or h % 8 or not (256 <= w <= 4096 and 256 <= h <= 4096) or not (1 <= steps <= 100):
        return _reject("image", rid, 400, "width/height must be multiples of 8 in [256, 4096]; steps in [1, 100]")
    max_px = CFG.get("gw.max_image_pixels")
    if max_px and w * h > max_px:
        return _reject("image", rid, 400, f"resolution {w}x{h} exceeds limit of {max_px} pixels")
    max_q = CFG.get("gw.image_max_queue")
    if max_q and (await asyncio.to_thread(Q.depth))["queued"] >= max_q:
        return _reject("image", rid, 429, "image queue full", retry_after=5)
    payload = {"prompt": prompt, "width": w, "height": h, "steps": steps, "guidance": guidance,
               "seed": int(body.get("seed", 0)), "request_id": rid}
    job_id = await asyncio.to_thread(Q.enqueue, payload)
    REQS.labels("image", "accepted").inc()
    jlog.log("job_enqueued", workload="image", request_id=rid, job_id=job_id, width=w, height=h, steps=steps)
    return {"job_id": job_id, "status": "queued", "status_url": f"/v1/jobs/{job_id}", "request_id": rid}


@app.get("/v1/jobs/{job_id}")
async def job_status(job_id: str):
    j = await asyncio.to_thread(Q.get, job_id)
    if j is None:
        raise HTTPException(404, "unknown job")
    out = {k: j.get(k) for k in ("id", "status", "attempts", "requeues", "error", "result_path", "worker",
                                 "batch_size", "queue_wait_s", "infer_s", "yield_s", "oom_splits")}
    for k in ("created_ts", "started_ts", "finished_ts"):
        if j.get(k):
            out[k] = float(j[k])
    if out.get("finished_ts") and out.get("created_ts"):
        out["total_s"] = round(out["finished_ts"] - out["created_ts"], 4)
    return out


# ------------------------------------------------------------------ admin / health
@app.get("/admin/config")
async def get_config() -> dict:
    return {"values": CFG.refresh(), "schema": {k: {"default": v[1], "help": v[2]} for k, v in rc.SCHEMA.items()}}


@app.post("/admin/config")
async def post_config(req: Request) -> dict:
    body = await req.json()
    try:
        applied = rc.set_values(R, body)
    except (KeyError, ValueError) as e:
        raise HTTPException(400, str(e)) from e
    CFG.refresh()
    jlog.log("config_changed", values=applied)
    return {"applied": applied, "values": CFG.all()}


@app.post("/admin/reset")
async def admin_reset(req: Request) -> dict:
    """Reset runtime config to defaults and (optionally) purge queues: isolates experiments."""
    body = await req.json() if (await req.body()) else {}
    rc.reset(R)
    if body.get("purge", True):
        R.delete(keys.IMAGE_QUEUE, keys.IMAGE_PROCESSING, keys.IMAGE_LEASES, keys.IMAGE_DLQ, keys.STATS)
    CFG.refresh()
    jlog.log("admin_reset", purge=body.get("purge", True))
    return {"values": CFG.all()}


@app.get("/admin/state")
async def admin_state() -> dict:
    return {"queue": await asyncio.to_thread(Q.depth), "counters": await asyncio.to_thread(Q.counters),
            "inflight": {k: a.inflight for k, a in ADM.items()},
            "circuits": {k: b.state for k, b in BREAKERS.items()}, "pressure": STATE}


@app.get("/healthz")
async def healthz() -> dict:
    return {"status": "ok"}


@app.get("/readyz")
async def readyz():
    assert CLIENT is not None
    checks = {}
    for name, url in (("llm", f"{S.llm_url}/health"), ("vision", f"{S.vision_url}/healthz")):
        try:
            checks[name] = (await CLIENT.get(url, timeout=2.0)).status_code == 200
        except httpx.HTTPError:
            checks[name] = False
    try:
        checks["redis"] = bool(R.ping())
    except redis.RedisError:
        checks["redis"] = False
    checks["image_workers"] = sum(1 for _ in R.scan_iter(keys.HEARTBEAT_PATTERN)) > 0
    ok = all(checks.values())
    return JSONResponse({"ready": ok, "checks": checks}, status_code=200 if ok else 503)


@app.get("/metrics")
async def metrics() -> PlainTextResponse:
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def main() -> None:
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8080")), log_level="warning",
                timeout_keep_alive=30)


if __name__ == "__main__":
    main()
