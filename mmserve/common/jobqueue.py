"""Reliable job queue on Redis (at-least-once delivery with leases).

Lifecycle::

    queued --claim--> running --complete--> done
       ^                 |  \\--fail(retryable, attempts<max)--> queued
       |                 |   \\-fail(non-retryable or attempts>=max)--> failed (+DLQ)
       +--reap (lease expired: worker crashed / hung)--+

* ``claim`` atomically moves a job id from the queue to the processing list and
  registers a lease deadline in a ZSET (Lua script -> no window where a job is
  owned but has no lease).
* Workers extend leases with a heartbeat while they run.
* The reaper (run by the gateway) re-queues jobs whose lease expired, so a
  ``kill -9`` of a worker loses no work; jobs that keep killing workers
  ("poison pills") are dead-lettered after ``max_attempts``.
"""
from __future__ import annotations

import json
import time
import uuid
from typing import Any

import redis

from . import keys

_CLAIM = """
local id = redis.call('LMOVE', KEYS[1], KEYS[2], 'LEFT', 'RIGHT')
if not id then return false end
redis.call('ZADD', KEYS[3], ARGV[1], id)
local jk = ARGV[3] .. id
redis.call('HSET', jk, 'status', 'running', 'worker', ARGV[2], 'started_ts', ARGV[4])
redis.call('HINCRBY', jk, 'attempts', 1)
return id
"""

_REAP = """
local ids = redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', ARGV[1])
local out = {}
for _, id in ipairs(ids) do
  redis.call('ZREM', KEYS[1], id)
  redis.call('LREM', KEYS[2], 0, id)
  local jk = ARGV[3] .. id
  local st = redis.call('HGET', jk, 'status')
  if st == 'running' then
    local attempts = tonumber(redis.call('HGET', jk, 'attempts') or '0')
    if attempts >= tonumber(ARGV[2]) then
      redis.call('HSET', jk, 'status', 'failed', 'error', 'lease_expired_max_attempts', 'finished_ts', ARGV[1])
      redis.call('RPUSH', KEYS[4], id)
      redis.call('HINCRBY', KEYS[5], 'dead_lettered', 1)
      table.insert(out, id .. ':dlq')
    else
      redis.call('HSET', jk, 'status', 'queued', 'requeued_ts', ARGV[1])
      redis.call('HINCRBY', jk, 'requeues', 1)
      redis.call('LPUSH', KEYS[3], id)
      redis.call('HINCRBY', KEYS[5], 'requeued', 1)
      table.insert(out, id .. ':requeued')
    end
  end
end
return out
"""


class JobQueue:
    def __init__(self, r: redis.Redis):
        self.r = r
        self._claim = r.register_script(_CLAIM)
        self._reap = r.register_script(_REAP)

    # ---------------------------------------------------------------- producer
    def enqueue(self, payload: dict[str, Any], job_id: str | None = None) -> str:
        job_id = job_id or uuid.uuid4().hex[:16]
        now = time.time()
        fields = {
            "id": job_id,
            "status": "queued",
            "payload": json.dumps(payload),
            "created_ts": now,
            "attempts": 0,
            "requeues": 0,
        }
        p = self.r.pipeline()
        p.hset(keys.job(job_id), mapping={k: str(v) for k, v in fields.items()})
        p.expire(keys.job(job_id), 24 * 3600)
        p.rpush(keys.IMAGE_QUEUE, job_id)
        p.hincrby(keys.STATS, "submitted", 1)
        p.execute()
        return job_id

    # ---------------------------------------------------------------- consumer
    def claim(self, worker_id: str, lease_s: float) -> str | None:
        now = time.time()
        res = self._claim(
            keys=[keys.IMAGE_QUEUE, keys.IMAGE_PROCESSING, keys.IMAGE_LEASES],
            args=[now + lease_s, worker_id, keys.job(""), now],
        )
        if not res:
            return None
        return res.decode() if isinstance(res, bytes) else res

    def unclaim_to_front(self, job_id: str) -> None:
        """Give a claimed-but-not-started job back (e.g. incompatible batch shape)."""
        p = self.r.pipeline()
        p.zrem(keys.IMAGE_LEASES, job_id)
        p.lrem(keys.IMAGE_PROCESSING, 0, job_id)
        p.hset(keys.job(job_id), mapping={"status": "queued"})
        p.hincrby(keys.job(job_id), "attempts", -1)
        p.lpush(keys.IMAGE_QUEUE, job_id)
        p.execute()

    def extend(self, job_ids: list[str], lease_s: float) -> None:
        if not job_ids:
            return
        deadline = time.time() + lease_s
        self.r.zadd(keys.IMAGE_LEASES, {j: deadline for j in job_ids}, xx=True)

    def complete(self, job_id: str, result: dict[str, Any]) -> None:
        fields = {"status": "done", "finished_ts": time.time()}
        fields.update(result)
        p = self.r.pipeline()
        p.hset(keys.job(job_id), mapping={k: str(v) for k, v in fields.items()})
        p.lrem(keys.IMAGE_PROCESSING, 0, job_id)
        p.lrem(keys.IMAGE_QUEUE, 0, job_id)  # drop a duplicate if it was re-queued meanwhile
        p.zrem(keys.IMAGE_LEASES, job_id)
        p.hincrby(keys.STATS, "completed", 1)
        p.execute()

    def fail(self, job_id: str, error: str, retryable: bool, max_attempts: int) -> str:
        attempts = int(self.r.hget(keys.job(job_id), "attempts") or 0)
        p = self.r.pipeline()
        p.lrem(keys.IMAGE_PROCESSING, 0, job_id)
        p.zrem(keys.IMAGE_LEASES, job_id)
        if retryable and attempts < max_attempts:
            p.hset(keys.job(job_id), mapping={"status": "queued", "last_error": error})
            p.lpush(keys.IMAGE_QUEUE, job_id)
            p.hincrby(keys.STATS, "retried", 1)
            outcome = "retried"
        else:
            p.hset(keys.job(job_id), mapping={"status": "failed", "error": error, "finished_ts": str(time.time())})
            p.rpush(keys.IMAGE_DLQ, job_id)
            p.hincrby(keys.STATS, "failed", 1)
            outcome = "failed"
        p.execute()
        return outcome

    # ---------------------------------------------------------------- maintenance
    def reap(self, max_attempts: int) -> list[str]:
        res = self._reap(
            keys=[keys.IMAGE_LEASES, keys.IMAGE_PROCESSING, keys.IMAGE_QUEUE, keys.IMAGE_DLQ, keys.STATS],
            args=[time.time(), max_attempts, keys.job("")],
        )
        return [x.decode() if isinstance(x, bytes) else x for x in res]

    # ---------------------------------------------------------------- queries
    def get(self, job_id: str) -> dict[str, Any] | None:
        raw = self.r.hgetall(keys.job(job_id))
        if not raw:
            return None
        d = {k.decode() if isinstance(k, bytes) else k: v.decode() if isinstance(v, bytes) else v for k, v in raw.items()}
        if "payload" in d:
            d["payload"] = json.loads(d["payload"])
        return d

    def payload(self, job_id: str) -> dict[str, Any] | None:
        raw = self.r.hget(keys.job(job_id), "payload")
        return json.loads(raw) if raw else None

    def oldest_queued_age(self) -> float:
        jid = self.r.lindex(keys.IMAGE_QUEUE, 0)
        if jid is None:
            return 0.0
        ts = self.r.hget(keys.job(jid.decode() if isinstance(jid, bytes) else jid), "created_ts")
        return max(0.0, time.time() - float(ts)) if ts else 0.0

    def depth(self) -> dict[str, int]:
        p = self.r.pipeline()
        p.llen(keys.IMAGE_QUEUE)
        p.llen(keys.IMAGE_PROCESSING)
        p.llen(keys.IMAGE_DLQ)
        q, pr, d = p.execute()
        return {"queued": int(q), "processing": int(pr), "dlq": int(d)}

    def counters(self) -> dict[str, int]:
        raw = self.r.hgetall(keys.STATS)
        return {(k.decode() if isinstance(k, bytes) else k): int(v) for k, v in raw.items()}


# ------------------------------------------------------------------ throttle signal
THROTTLE_RUN, THROTTLE_REDUCE, THROTTLE_PAUSE = 0, 1, 2


def set_throttle(r: redis.Redis, level: int, reason: str) -> None:
    r.hset(keys.CTRL_IMAGE_THROTTLE, mapping={"level": level, "reason": reason, "ts": time.time()})


def get_throttle(r: redis.Redis, stale_after_s: float = 3.0) -> tuple[int, str]:
    """Return (level, reason). A stale signal (controller dead) fails open -> RUN."""
    raw = r.hgetall(keys.CTRL_IMAGE_THROTTLE)
    if not raw:
        return THROTTLE_RUN, "no_signal"
    d = {k.decode(): v.decode() for k, v in raw.items()}
    if time.time() - float(d.get("ts", 0)) > stale_after_s:
        return THROTTLE_RUN, "stale_signal"
    return int(d.get("level", 0)), d.get("reason", "")
