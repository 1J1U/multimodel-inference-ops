"""Open-loop load generator for the three workloads.

Open loop (Poisson arrivals at a target rate) rather than closed loop (N users
waiting for their own response) because production traffic does not slow down
when the service slows down; a closed loop would hide queueing collapse
("coordinated omission"). Each request is recorded with client-side timings and
the server-side breakdown returned by the gateway/workers.
"""
from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from . import data


@dataclass
class WorkloadLoad:
    rate: float = 0.0                     # requests per second (Poisson)
    bursts: list[tuple[float, int]] = field(default_factory=list)  # (t_offset_s, n_requests)
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class LoadSpec:
    duration_s: float
    llm: WorkloadLoad = field(default_factory=WorkloadLoad)
    vision: WorkloadLoad = field(default_factory=WorkloadLoad)
    image: WorkloadLoad = field(default_factory=WorkloadLoad)
    seed: int = 0
    drain_s: float = 180.0                # keep polling image jobs after the load window


class Recorder:
    def __init__(self, t0: float):
        self.t0 = t0
        self.rows: list[dict[str, Any]] = []

    def add(self, **row: Any) -> None:
        self.rows.append(row)


async def _llm_one(client: httpx.AsyncClient, url: str, body: dict, rec: Recorder, tag: str) -> None:
    t_send = time.time()
    ttft = None
    n_chunks = 0
    usage: dict = {}
    status, code, err = "ok", 0, ""
    try:
        async with client.stream("POST", f"{url}/v1/llm/chat", json=body, timeout=300.0) as resp:
            code = resp.status_code
            if code != 200:
                status = {429: "rejected", 503: "unavailable", 400: "bad_request"}.get(code, "error")
                await resp.aread()
            else:
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    obj = json.loads(payload)
                    if "error" in obj:
                        status, err = "error", str(obj["error"])[:200]
                        break
                    if obj.get("usage"):
                        usage = obj["usage"]
                    ch = obj.get("choices") or []
                    if ch and ch[0].get("delta", {}).get("content"):
                        n_chunks += 1
                        if ttft is None:
                            ttft = time.time() - t_send
    except httpx.TimeoutException:
        status, err = "timeout", "client timeout"
    except httpx.HTTPError as e:
        status, err = "error", repr(e)[:200]
    t_end = time.time()
    out_tok = int(usage.get("completion_tokens") or n_chunks)
    tpot = (t_end - t_send - ttft) / (out_tok - 1) if (ttft is not None and out_tok > 1 and status == "ok") else None
    rec.add(workload="llm", tag=tag, t_send=t_send - rec.t0, t_end=t_end - rec.t0, latency_s=t_end - t_send,
            status=status, http=code, ttft_s=ttft, tpot_s=tpot, out_tokens=out_tok,
            prompt_tokens=usage.get("prompt_tokens"), error=err)


async def _vision_one(client: httpx.AsyncClient, url: str, img_b64: str, rec: Recorder, tag: str) -> None:
    t_send = time.time()
    status, code, err, js = "ok", 0, "", {}
    try:
        resp = await client.post(f"{url}/v1/vision/detect", json={"image_b64": img_b64}, timeout=60.0)
        code = resp.status_code
        if code == 200:
            js = resp.json()
        else:
            status = {429: "rejected", 503: "unavailable", 400: "bad_request"}.get(code, "error")
    except httpx.TimeoutException:
        status, err = "timeout", "client timeout"
    except httpx.HTTPError as e:
        status, err = "error", repr(e)[:200]
    t_end = time.time()
    rec.add(workload="vision", tag=tag, t_send=t_send - rec.t0, t_end=t_end - rec.t0, latency_s=t_end - t_send,
            status=status, http=code, queue_ms=js.get("queue_ms"), infer_ms=js.get("infer_ms"),
            batch_size=js.get("batch_size"), gateway_ms=js.get("gateway_ms"), error=err)


async def _image_one(client: httpx.AsyncClient, url: str, body: dict, rec: Recorder, tag: str,
                     deadline: float) -> None:
    t_send = time.time()
    status, code, err, job = "ok", 0, "", {}
    try:
        resp = await client.post(f"{url}/v1/image/generate", json=body, timeout=30.0)
        code = resp.status_code
        if code != 202:
            status = {429: "rejected", 503: "unavailable", 400: "bad_request"}.get(code, "error")
            err = resp.text[:200]
        else:
            jid = resp.json()["job_id"]
            job = {"id": jid}
            while True:
                await asyncio.sleep(0.25)
                try:
                    job = (await client.get(f"{url}/v1/jobs/{jid}", timeout=10.0)).json()
                except (httpx.HTTPError, ValueError):
                    continue
                if job.get("status") in ("done", "failed"):
                    break
                if time.time() > deadline:
                    status, err = "incomplete", f"job still {job.get('status')} at drain deadline"
                    break
            if job.get("status") == "failed":
                status, err = "failed", str(job.get("error"))[:200]
    except httpx.HTTPError as e:
        status, err = "error", repr(e)[:200]
    t_end = time.time()

    def f(k):
        v = job.get(k)
        return float(v) if v not in (None, "", "None") else None

    rec.add(workload="image", tag=tag, t_send=t_send - rec.t0, t_end=t_end - rec.t0,
            latency_s=(f("total_s") if f("total_s") is not None else t_end - t_send), status=status, http=code,
            job_id=job.get("id"), queue_wait_s=f("queue_wait_s"), infer_s=f("infer_s"), yield_s=f("yield_s"),
            batch_size=f("batch_size"), attempts=f("attempts"), requeues=f("requeues"),
            width=body.get("width"), height=body.get("height"), steps=body.get("steps"), error=err)


async def _arrivals(rate: float, duration: float, rng: random.Random, fire, t_start: float) -> None:
    if rate <= 0:
        return
    t = rng.expovariate(rate)
    while t < duration:
        now = time.time() - t_start
        if t > now:
            await asyncio.sleep(t - now)
        fire()
        t += rng.expovariate(rate)


async def _bursts(bursts, fire, t_start: float, duration: float) -> None:
    for t_off, n in sorted(bursts):
        if t_off >= duration:
            continue
        now = time.time() - t_start
        if t_off > now:
            await asyncio.sleep(t_off - now)
        for _ in range(n):
            fire()


async def run_load(spec: LoadSpec, gateway: str, t0: float | None = None) -> list[dict[str, Any]]:
    t_start = time.time()
    rec = Recorder(t0 if t0 is not None else t_start)
    rng = random.Random(spec.seed)
    lp = {"prompt_tokens": 512, "max_tokens": 128, **spec.llm.params}
    ip = {"width": 768, "height": 768, "steps": 20, **spec.image.params}
    n_llm = int(spec.llm.rate * spec.duration_s * 1.5) + sum(n for _, n in spec.llm.bursts) + 16
    n_img = int(spec.image.rate * spec.duration_s * 1.5) + sum(n for _, n in spec.image.bursts) + 16
    llm_bodies = data.llm_requests(n_llm, lp["prompt_tokens"], lp["max_tokens"], seed=spec.seed)
    imgs = data.vision_images(32, image_dir=spec.vision.params.get("image_dir"))
    img_bodies = data.image_requests(n_img, ip["width"], ip["height"], ip["steps"], seed=spec.seed)
    oversized = spec.image.params.get("oversized")  # e.g. {"width":2048,"height":2048,"at":[20,25]}
    idx = {"llm": 0, "vision": 0, "image": 0}
    tasks: list[asyncio.Task] = []
    deadline = t_start + spec.duration_s + spec.drain_s
    limits = httpx.Limits(max_connections=4000, max_keepalive_connections=512)
    async with httpx.AsyncClient(limits=limits, timeout=300.0) as client:
        def fire_llm(tag="poisson"):
            body = llm_bodies[idx["llm"] % len(llm_bodies)]
            idx["llm"] += 1
            tasks.append(asyncio.create_task(_llm_one(client, gateway, body, rec, tag)))

        def fire_vision(tag="poisson"):
            b64 = imgs[idx["vision"] % len(imgs)]
            idx["vision"] += 1
            tasks.append(asyncio.create_task(_vision_one(client, gateway, b64, rec, tag)))

        def fire_image(tag="poisson", body=None):
            if body is None:
                body = img_bodies[idx["image"] % len(img_bodies)]
                idx["image"] += 1
            tasks.append(asyncio.create_task(_image_one(client, gateway, body, rec, tag, deadline)))

        gens = [
            _arrivals(spec.llm.rate, spec.duration_s, random.Random(rng.random()), fire_llm, t_start),
            _arrivals(spec.vision.rate, spec.duration_s, random.Random(rng.random()), fire_vision, t_start),
            _arrivals(spec.image.rate, spec.duration_s, random.Random(rng.random()), fire_image, t_start),
            _bursts(spec.llm.bursts, lambda: fire_llm("burst"), t_start, spec.duration_s),
            _bursts(spec.vision.bursts, lambda: fire_vision("burst"), t_start, spec.duration_s),
            _bursts(spec.image.bursts, lambda: fire_image("burst"), t_start, spec.duration_s),
        ]
        if oversized:
            big = dict(img_bodies[0], width=oversized["width"], height=oversized["height"],
                       steps=oversized.get("steps", ip["steps"]))
            gens.append(_bursts([(t, 1) for t in oversized["at"]], lambda: fire_image("oversized", big),
                                t_start, spec.duration_s))
        await asyncio.gather(*gens)
        # wait for outstanding requests (image jobs poll until done or drain deadline)
        while tasks:
            pending = [t for t in tasks if not t.done()]
            if not pending:
                break
            await asyncio.wait(pending, timeout=max(1.0, deadline - time.time() + 5))
            if time.time() > deadline + 10:
                for t in pending:
                    t.cancel()
                break
    return rec.rows
