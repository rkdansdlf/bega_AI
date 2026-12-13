"""Provider-wide circuit breaker (CLOSED → OPEN → HALF_OPEN).

Per-request retry/fallback already exists; this adds *outage memory*: once a
provider's recent failure rate crosses a threshold we stop sending it traffic
for a cooldown instead of failing the same way on every request.

Only availability failures count (timeouts, connection errors, HTTP 429/5xx).
Client errors such as 400/401/403/404 are request/config problems, and tripping
the breaker on them would hide a bad key behind a "provider unhealthy" state.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from threading import Lock
from typing import Any, Callable, Deque, Dict, Optional, Tuple

import httpx


class CircuitState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


@dataclass(frozen=True)
class ProviderCircuitPermit:
    request_id: int
    generation: int
    is_probe: bool


def is_availability_failure(exc: BaseException) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return status in {408, 429} or status >= 500
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError, TimeoutError)):
        return True
    return False


class ProviderCircuit:
    def __init__(
        self,
        name: str,
        *,
        window_seconds: float = 60.0,
        min_requests: int = 5,
        failure_rate_threshold: float = 0.5,
        cooldown_seconds: float = 30.0,
        half_open_max_probes: int = 1,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name = name
        self._window = float(window_seconds)
        self._min_requests = max(1, int(min_requests))
        self._threshold = float(failure_rate_threshold)
        self._cooldown = float(cooldown_seconds)
        self._max_probes = max(1, int(half_open_max_probes))
        self._clock = clock
        self._events: Deque[Tuple[float, bool]] = deque()  # (t, ok)
        self._state = CircuitState.CLOSED
        self._opened_at = 0.0
        self._probes = 0
        self._generation = 0
        self._next_request_id = 0
        self._active_permits: Dict[int, ProviderCircuitPermit] = {}
        self._lock = Lock()

    # -- internals (lock held) -------------------------------------------
    def _prune(self, now: float) -> None:
        cutoff = now - self._window
        while self._events and self._events[0][0] < cutoff:
            self._events.popleft()

    def _failure_rate(self) -> Tuple[int, float]:
        total = len(self._events)
        if not total:
            return 0, 0.0
        failures = sum(1 for _, ok in self._events if not ok)
        return total, failures / total

    def _refresh_state(self, now: float) -> None:
        if self._state is CircuitState.OPEN and now - self._opened_at >= self._cooldown:
            self._state = CircuitState.HALF_OPEN
            self._probes = 0
            self._advance_generation()

    def _advance_generation(self) -> None:
        self._generation += 1
        self._active_permits.clear()

    def _consume_permit(self, permit: ProviderCircuitPermit) -> bool:
        active = self._active_permits.pop(permit.request_id, None)
        return active == permit and permit.generation == self._generation

    # -- public ----------------------------------------------------------
    @property
    def state(self) -> CircuitState:
        with self._lock:
            self._refresh_state(self._clock())
            return self._state

    def acquire_request(self) -> Optional[ProviderCircuitPermit]:
        with self._lock:
            now = self._clock()
            self._refresh_state(now)
            if self._state is CircuitState.OPEN:
                return None
            is_probe = self._state is CircuitState.HALF_OPEN
            if is_probe and self._probes >= self._max_probes:
                return None
            permit = ProviderCircuitPermit(
                request_id=self._next_request_id,
                generation=self._generation,
                is_probe=is_probe,
            )
            self._next_request_id += 1
            self._active_permits[permit.request_id] = permit
            if is_probe:
                self._probes += 1
            return permit

    def record_success(self, permit: ProviderCircuitPermit) -> None:
        with self._lock:
            if not self._consume_permit(permit):
                return
            now = self._clock()
            if self._state is CircuitState.HALF_OPEN and permit.is_probe:
                self._state = CircuitState.CLOSED
                self._probes = 0
                self._events.clear()
                self._advance_generation()
            elif self._state is CircuitState.CLOSED and not permit.is_probe:
                self._events.append((now, True))
                self._prune(now)

    def release_probe(self, permit: ProviderCircuitPermit) -> None:
        """Release this request's half-open slot when its attempt is abandoned."""
        with self._lock:
            if not self._consume_permit(permit):
                return
            if (
                self._state is CircuitState.HALF_OPEN
                and permit.is_probe
                and self._probes > 0
            ):
                self._probes -= 1

    def record_failure(
        self,
        permit: ProviderCircuitPermit,
        exc: Optional[BaseException] = None,
    ) -> None:
        """Record a failure; non-availability errors (4xx) are ignored."""
        with self._lock:
            if not self._consume_permit(permit):
                return
            if exc is not None and not is_availability_failure(exc):
                if self._state is CircuitState.HALF_OPEN and permit.is_probe:
                    self._probes = max(0, self._probes - 1)
                return
            now = self._clock()
            if self._state is CircuitState.HALF_OPEN and permit.is_probe:
                self._state = CircuitState.OPEN
                self._opened_at = now
                self._probes = 0
                self._advance_generation()
                return
            if self._state is CircuitState.CLOSED and not permit.is_probe:
                self._events.append((now, False))
                self._prune(now)
                total, rate = self._failure_rate()
                if total >= self._min_requests and rate >= self._threshold:
                    self._state = CircuitState.OPEN
                    self._opened_at = now
                    self._probes = 0
                    self._advance_generation()

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            now = self._clock()
            self._refresh_state(now)
            self._prune(now)
            total, rate = self._failure_rate()
            return {
                "provider": self.name,
                "state": self._state.value,
                "window_requests": total,
                "failure_rate": round(rate, 4),
            }
