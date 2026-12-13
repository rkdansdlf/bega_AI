from __future__ import annotations

import asyncio

import pytest
from fastapi import HTTPException

from app.core.ratelimit import (
    MAX_CLIENT_KEYS_PER_LIMITER,
    InMemoryRateLimiter,
)


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _run(coro):
    return asyncio.run(coro)


def test_default_key_capacity_is_ten_thousand_per_limiter() -> None:
    limiter = InMemoryRateLimiter(max_requests=5, window_seconds=60)

    assert MAX_CLIENT_KEYS_PER_LIMITER == 10_000
    assert limiter.max_keys == 10_000


def test_periodic_cleanup_reclaims_expired_client_keys() -> None:
    clock = FakeClock()
    limiter = InMemoryRateLimiter(
        max_requests=5, window_seconds=60, max_keys=3, clock=clock
    )
    _run(limiter.check("client-a"))
    _run(limiter.check("client-b"))

    clock.advance(61)
    _run(limiter.check("client-c"))

    assert set(limiter._hits) == {"client-c"}


def test_cleanup_keeps_recent_hits_for_active_clients() -> None:
    clock = FakeClock()
    limiter = InMemoryRateLimiter(
        max_requests=5, window_seconds=60, max_keys=3, clock=clock
    )
    _run(limiter.check("client-a"))
    clock.advance(30)
    _run(limiter.check("client-a"))

    clock.advance(31)
    _run(limiter.check("client-b"))

    assert list(limiter._hits["client-a"]) == [30]


def test_active_client_has_only_one_expiry_index_entry() -> None:
    limiter = InMemoryRateLimiter(max_requests=100, window_seconds=60, max_keys=1)

    async def check_repeatedly() -> None:
        for _ in range(25):
            await limiter.check("client-a")

    _run(check_repeatedly())

    assert len(limiter._expiry_heap) == 1


def test_capacity_rejects_only_new_keys_with_sixty_second_retry_after() -> None:
    clock = FakeClock()
    limiter = InMemoryRateLimiter(
        max_requests=2, window_seconds=60, max_keys=1, clock=clock
    )
    _run(limiter.check("client-a"))

    with pytest.raises(HTTPException) as exc_info:
        _run(limiter.check("client-b"))

    assert exc_info.value.status_code == 429
    assert exc_info.value.headers["Retry-After"] == "60"
    assert "client-b" not in limiter._hits
    _run(limiter.check("client-a"))
    assert len(limiter._hits["client-a"]) == 2


def test_expired_key_is_reclaimed_immediately_when_capacity_is_full() -> None:
    clock = FakeClock()
    limiter = InMemoryRateLimiter(
        max_requests=2, window_seconds=60, max_keys=1, clock=clock
    )
    _run(limiter.check("client-a"))

    clock.advance(60)
    with pytest.raises(HTTPException):
        _run(limiter.check("client-b"))

    clock.advance(0.1)
    _run(limiter.check("client-b"))

    assert set(limiter._hits) == {"client-b"}


def test_key_capacity_is_atomic_for_concurrent_new_clients() -> None:
    limiter = InMemoryRateLimiter(max_requests=5, window_seconds=60, max_keys=1)

    async def check_concurrently():
        return await asyncio.gather(
            limiter.check("client-a"),
            limiter.check("client-b"),
            return_exceptions=True,
        )

    results = _run(check_concurrently())

    assert sum(not isinstance(result, HTTPException) for result in results) == 1
    assert sum(isinstance(result, HTTPException) for result in results) == 1
    assert len(limiter._hits) == 1


def test_exact_window_boundary_keeps_existing_rate_limit_behavior() -> None:
    clock = FakeClock()
    limiter = InMemoryRateLimiter(
        max_requests=1, window_seconds=60, max_keys=1, clock=clock
    )
    _run(limiter.check("client-a"))

    clock.advance(60)
    with pytest.raises(HTTPException):
        _run(limiter.check("client-a"))

    clock.advance(0.1)
    _run(limiter.check("client-a"))


@pytest.mark.parametrize(
    ("elapsed", "expected_retry_after"),
    [(59.0, "2"), (59.1, "1"), (59.9, "1"), (60.0, "1")],
)
def test_blocked_client_retry_after_never_claims_immediate_retry(
    elapsed: float, expected_retry_after: str
) -> None:
    clock = FakeClock()
    limiter = InMemoryRateLimiter(
        max_requests=1, window_seconds=60, max_keys=1, clock=clock
    )
    _run(limiter.check("client-a"))
    clock.advance(elapsed)

    with pytest.raises(HTTPException) as exc_info:
        _run(limiter.check("client-a"))

    assert exc_info.value.status_code == 429
    assert exc_info.value.headers["Retry-After"] == expected_retry_after

    clock.advance(float(expected_retry_after))
    _run(limiter.check("client-a"))
