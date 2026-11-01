"""Admission control and circuit breaker primitives used by the gateway."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

CLOSED, OPEN, HALF_OPEN = 0, 1, 2


@dataclass
class CircuitBreaker:
    """Classic three-state breaker.

    closed --(N consecutive failures)--> open --(cooldown)--> half-open
    half-open --(probe ok)--> closed ; half-open --(probe fails)--> open

    While open, requests fail fast with 503 instead of piling up on a dead
    backend (which would exhaust connections and inflate latency for everyone).
    """

    name: str
    failure_threshold: int = 5
    open_seconds: float = 10.0
    state: int = CLOSED
    failures: int = 0
    opened_at: float = 0.0
    _probe_inflight: bool = field(default=False, repr=False)

    def configure(self, failure_threshold: int, open_seconds: float) -> None:
        self.failure_threshold = max(1, int(failure_threshold))
        self.open_seconds = float(open_seconds)

    def allow(self) -> bool:
        if self.state == CLOSED:
            return True
        if self.state == OPEN:
            if time.time() - self.opened_at >= self.open_seconds:
                self.state = HALF_OPEN
                self._probe_inflight = False
            else:
                return False
        # HALF_OPEN: let exactly one probe through
        if self._probe_inflight:
            return False
        self._probe_inflight = True
        return True

    def success(self) -> None:
        self.failures = 0
        self.state = CLOSED
        self._probe_inflight = False

    def failure(self) -> bool:
        """Record a failure; return True if this transitioned the breaker to OPEN."""
        self.failures += 1
        self._probe_inflight = False
        if self.state == HALF_OPEN or self.failures >= self.failure_threshold:
            was_open = self.state == OPEN
            self.state = OPEN
            self.opened_at = time.time()
            return not was_open
        return False


@dataclass
class Admission:
    """Per-workload concurrency limit (load shedding).

    Rejecting early with 429 keeps the latency of *admitted* requests bounded
    under overload, instead of letting an unbounded queue push everyone past the SLO.
    """

    name: str
    inflight: int = 0

    def try_acquire(self, limit: int) -> bool:
        if limit > 0 and self.inflight >= limit:
            return False
        self.inflight += 1
        return True

    def release(self) -> None:
        self.inflight = max(0, self.inflight - 1)
