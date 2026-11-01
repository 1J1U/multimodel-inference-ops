import time

from mmserve.common import keys
from mmserve.common.jobqueue import JobQueue, get_throttle, set_throttle


def test_enqueue_claim_complete(r):
    q = JobQueue(r)
    jid = q.enqueue({"prompt": "x", "width": 512, "height": 512, "steps": 2})
    assert q.depth() == {"queued": 1, "processing": 0, "dlq": 0}
    assert q.claim("w1", lease_s=10) == jid
    job = q.get(jid)
    assert job["status"] == "running" and job["attempts"] == "1" and job["worker"] == "w1"
    assert q.depth()["processing"] == 1
    q.complete(jid, {"infer_s": 1.0})
    assert q.get(jid)["status"] == "done"
    assert q.depth() == {"queued": 0, "processing": 0, "dlq": 0}
    assert q.counters()["completed"] == 1


def test_claim_empty_returns_none(r):
    assert JobQueue(r).claim("w1", 10) is None


def test_expired_lease_is_requeued_then_dead_lettered(r):
    q = JobQueue(r)
    jid = q.enqueue({"prompt": "poison"})
    for attempt in range(1, 4):
        assert q.claim("w1", lease_s=0.01) == jid      # worker "dies" without completing
        time.sleep(0.03)
        out = q.reap(max_attempts=3)
        if attempt < 3:
            assert out == [f"{jid}:requeued"]
            assert q.get(jid)["status"] == "queued"
        else:
            assert out == [f"{jid}:dlq"]
            assert q.get(jid)["status"] == "failed"
    assert q.depth() == {"queued": 0, "processing": 0, "dlq": 1}


def test_heartbeat_extension_prevents_reap(r):
    q = JobQueue(r)
    jid = q.enqueue({"prompt": "slow"})
    q.claim("w1", lease_s=0.05)
    q.extend([jid], lease_s=10)
    time.sleep(0.1)
    assert q.reap(3) == []
    assert q.get(jid)["status"] == "running"


def test_fail_retryable_and_terminal(r):
    q = JobQueue(r)
    jid = q.enqueue({"prompt": "x"})
    q.claim("w1", 10)
    assert q.fail(jid, "transient", retryable=True, max_attempts=3) == "retried"
    assert q.depth()["queued"] == 1
    q.claim("w1", 10)
    assert q.fail(jid, "cuda_oom", retryable=False, max_attempts=3) == "failed"
    assert q.get(jid)["error"] == "cuda_oom"
    assert r.llen(keys.IMAGE_DLQ) == 1


def test_unclaim_to_front_keeps_order(r):
    q = JobQueue(r)
    a, b = q.enqueue({"p": 1}), q.enqueue({"p": 2})
    assert q.claim("w", 10) == a
    q.unclaim_to_front(a)
    assert q.claim("w", 10) == a
    assert q.get(a)["attempts"] == "1"
    assert q.claim("w", 10) == b


def test_throttle_signal_fails_open_when_stale(r):
    set_throttle(r, 2, "llm_busy")
    assert get_throttle(r) == (2, "llm_busy")
    r.hset(keys.CTRL_IMAGE_THROTTLE, "ts", time.time() - 60)
    assert get_throttle(r)[0] == 0
