"""Mock of a vLLM OpenAI-compatible server (CPU only).

Emulates continuous batching just enough for pipeline testing: KV-cache capacity
derived from ``--gpu-memory-utilization``, a waiting queue when capacity is
exhausted, prefill/decode timings that slow down when other mock workloads are
active, and vLLM-style Prometheus metric names.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
import uuid

import redis
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from mmserve.common import mockgpu
from mmserve.common.settings import get_settings

S = get_settings()
MODEL = os.environ.get("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")
GMU = float(os.environ.get("MOCK_GPU_MEMORY_UTILIZATION", "0.45"))
_AWQ = "AWQ" in MODEL.upper()
WEIGHTS_GB = float(os.environ.get("MOCK_LLM_WEIGHTS_GB", "5.6" if _AWQ else "15.2"))
KV_BYTES_PER_TOKEN = 57344  # Qwen2.5-7B: 2 * 28 layers * 4 kv heads * 128 dim * 2 bytes
MAX_NUM_SEQS = int(os.environ.get("MOCK_MAX_NUM_SEQS", "64"))
PREFILL_S_PER_TOKEN = float(os.environ.get("MOCK_PREFILL_S_PER_TOKEN", "0.00012"))
DECODE_BASE_S = float(os.environ.get("MOCK_DECODE_BASE_S", "0.019" if _AWQ else "0.025"))
DECODE_PER_SEQ_S = float(os.environ.get("MOCK_DECODE_PER_SEQ_S", "0.0006"))

r = redis.Redis.from_url(S.redis_url)
reg = CollectorRegistry()
L = ["model_name"]
g_running = Gauge("vllm:num_requests_running", "running", L, registry=reg)
g_waiting = Gauge("vllm:num_requests_waiting", "waiting", L, registry=reg)
g_kv = Gauge("vllm:kv_cache_usage_perc", "kv usage", L, registry=reg)
h_ttft = Histogram("vllm:time_to_first_token_seconds", "ttft", L, registry=reg,
                   buckets=(0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 30))
h_tpot = Histogram("vllm:time_per_output_token_seconds", "tpot", L, registry=reg,
                   buckets=(0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1))
h_e2e = Histogram("vllm:e2e_request_latency_seconds", "e2e", L, registry=reg,
                  buckets=(0.5, 1, 2, 5, 10, 20, 40, 80))
c_gen = Counter("vllm:generation_tokens", "gen tokens", L, registry=reg)
c_prompt = Counter("vllm:prompt_tokens", "prompt tokens", L, registry=reg)
g_cache_info = Gauge("vllm:cache_config_info", "KV cache config", ["block_size", "num_gpu_blocks",
                                                                   "gpu_memory_utilization"], registry=reg)

app = FastAPI(title="vllm-mock")


class Engine:
    def __init__(self) -> None:
        free = GMU * mockgpu.CAPACITY_BYTES - WEIGHTS_GB * 1024**3
        self.kv_capacity = max(0, int(free // KV_BYTES_PER_TOKEN))
        self.kv_used = 0
        self.running = 0
        self.waiting = 0
        self.cv = asyncio.Condition()

    def gauges(self) -> None:
        g_running.labels(MODEL).set(self.running)
        g_waiting.labels(MODEL).set(self.waiting)
        g_kv.labels(MODEL).set(self.kv_used / self.kv_capacity if self.kv_capacity else 1.0)
        try:
            mockgpu.set_active(r, "llm", self.running)
        except redis.RedisError:
            pass

    async def admit(self, tokens: int) -> None:
        async with self.cv:
            self.waiting += 1
            self.gauges()
            await self.cv.wait_for(lambda: self.running < MAX_NUM_SEQS and self.kv_used + tokens <= self.kv_capacity)
            self.waiting -= 1
            self.running += 1
            self.kv_used += tokens
            self.gauges()

    async def release(self, tokens: int) -> None:
        async with self.cv:
            self.running -= 1
            self.kv_used -= tokens
            self.gauges()
            self.cv.notify_all()


ENGINE: Engine | None = None


@app.on_event("startup")
async def _startup() -> None:
    global ENGINE
    ENGINE = Engine()
    try:
        mockgpu.reserve(r, "llm", int(GMU * mockgpu.CAPACITY_BYTES), 0)
    except mockgpu.MockOOM as e:  # mirrors vLLM refusing to start without enough free memory
        raise SystemExit(f"[llm-mock] {e}") from e
    ENGINE.gauges()
    g_cache_info.labels("16", str(ENGINE.kv_capacity // 16), str(GMU)).set(1)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.get("/v1/models")
async def models() -> dict:
    return {"object": "list", "data": [{"id": MODEL, "object": "model"}]}


@app.get("/metrics")
async def metrics() -> PlainTextResponse:
    return PlainTextResponse(generate_latest(reg), media_type=CONTENT_TYPE_LATEST)


def _prompt_tokens(body: dict) -> int:
    text = "".join(m.get("content", "") if isinstance(m.get("content"), str) else "" for m in body.get("messages", []))
    return max(1, len(text) // 4)


@app.post("/v1/chat/completions")
async def chat(req: Request):
    body = await req.json()
    assert ENGINE is not None
    p_tok = _prompt_tokens(body)
    n_out = int(body.get("max_tokens") or 128)
    total = p_tok + n_out
    if total > ENGINE.kv_capacity:
        return JSONResponse({"error": {"message": "prompt too long for KV cache"}}, status_code=400)
    stream = bool(body.get("stream"))
    rid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    t0 = time.time()

    async def gen():
        await ENGINE.admit(total)
        try:
            await asyncio.sleep(PREFILL_S_PER_TOKEN * p_tok * mockgpu.slowdown(r, "llm"))
            t_first = time.time()
            h_ttft.labels(MODEL).observe(t_first - t0)
            c_prompt.labels(MODEL).inc(p_tok)
            last = t_first
            for i in range(n_out):
                if i > 0:
                    step = (DECODE_BASE_S + DECODE_PER_SEQ_S * ENGINE.running) * mockgpu.slowdown(r, "llm")
                    await asyncio.sleep(step)
                    now = time.time()
                    h_tpot.labels(MODEL).observe(now - last)
                    last = now
                c_gen.labels(MODEL).inc()
                yield f"tok{i} "
            h_e2e.labels(MODEL).observe(time.time() - t0)
        finally:
            await ENGINE.release(total)

    if stream:
        async def sse():
            async for tok in gen():
                chunk = {"id": rid, "object": "chat.completion.chunk", "model": MODEL,
                         "choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": None}]}
                yield f"data: {json.dumps(chunk)}\n\n"
            done = {"id": rid, "object": "chat.completion.chunk", "model": MODEL,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                    "usage": {"prompt_tokens": p_tok, "completion_tokens": n_out, "total_tokens": total}}
            yield f"data: {json.dumps(done)}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(sse(), media_type="text/event-stream")

    text = "".join([t async for t in gen()])
    return {"id": rid, "object": "chat.completion", "model": MODEL,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": p_tok, "completion_tokens": n_out, "total_tokens": total}}


def main() -> None:
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")), log_level="warning")


if __name__ == "__main__":
    main()
