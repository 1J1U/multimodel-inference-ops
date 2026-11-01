import time

from mmserve.gateway.resilience import CLOSED, HALF_OPEN, OPEN, Admission, CircuitBreaker


def test_breaker_opens_after_threshold_and_recovers():
    cb = CircuitBreaker("llm", failure_threshold=3, open_seconds=0.05)
    for _ in range(2):
        assert cb.allow()
        cb.failure()
    assert cb.state == CLOSED
    assert cb.failure() is True and cb.state == OPEN
    assert not cb.allow()                      # fast fail while open
    time.sleep(0.06)
    assert cb.allow() and cb.state == HALF_OPEN  # single probe
    assert not cb.allow()
    cb.success()
    assert cb.state == CLOSED and cb.allow()


def test_breaker_half_open_failure_reopens():
    cb = CircuitBreaker("v", failure_threshold=1, open_seconds=0.01)
    cb.failure()
    time.sleep(0.02)
    assert cb.allow()
    cb.failure()
    assert cb.state == OPEN


def test_admission_limit():
    a = Admission("llm")
    assert a.try_acquire(2) and a.try_acquire(2)
    assert not a.try_acquire(2)
    a.release()
    assert a.try_acquire(2)
    assert all(Admission("x").try_acquire(0) for _ in range(100))  # 0 = unlimited
