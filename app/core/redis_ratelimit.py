"""Atomic, shared sliding-window admission for AI requests."""

from __future__ import annotations

import hashlib
import hmac
import logging
import time
from functools import lru_cache
from typing import Any, Callable
from uuid import uuid4

from fastapi import HTTPException

from app.config import get_settings

logger = logging.getLogger(__name__)

# Redis time keeps all application instances on the same clock.
_SLIDING_WINDOW_SCRIPT = """
-- Redis scripts do not roll back writes after an error. Check permissions
-- for every key before the first mutation.
for i = 1, 3 do
    local key = KEYS[i]
    if not redis.acl_check_cmd('ZREMRANGEBYSCORE', key, '-inf', '0')
       or not redis.acl_check_cmd('ZSCORE', key, ARGV[4])
       or not redis.acl_check_cmd('ZCARD', key)
       or not redis.acl_check_cmd('ZRANGE', key, '0', '0', 'WITHSCORES')
       or not redis.acl_check_cmd('ZADD', key, '0', ARGV[3])
       or not redis.acl_check_cmd('PEXPIRE', key, ARGV[1]) then
        return redis.error_reply('rate limit ACL is incomplete')
    end
end
local clock = redis.call('TIME')
local now = tonumber(clock[1]) * 1000 + math.floor(tonumber(clock[2]) / 1000)
local window = tonumber(ARGV[1])
local maximum = tonumber(ARGV[2])
local max_keys = tonumber(ARGV[5])
redis.call('ZREMRANGEBYSCORE', KEYS[2], '-inf', now - window)
local tracked = redis.call('ZSCORE', KEYS[2], ARGV[4])
local target = KEYS[1]
local overflow = false
if not tracked and redis.call('ZCARD', KEYS[2]) >= max_keys then
    if max_keys == 1 then
        local first = redis.call('ZRANGE', KEYS[2], 0, 0, 'WITHSCORES')
        return {0, math.max(1, math.ceil((tonumber(first[2]) + window - now) / 1000))}
    end
    target = KEYS[3]
    overflow = true
end
redis.call('ZREMRANGEBYSCORE', target, '-inf', now - window)
if redis.call('ZCARD', target) >= maximum then
    local first = redis.call('ZRANGE', target, 0, 0, 'WITHSCORES')
    local retry = math.max(1, math.ceil((tonumber(first[2]) + window - now) / 1000))
    return {0, retry}
end
redis.call('ZADD', target, now, ARGV[3])
redis.call('PEXPIRE', target, window)
if not overflow then
    redis.call('ZADD', KEYS[2], now, ARGV[4])
    redis.call('PEXPIRE', KEYS[2], window)
end
return {1, 0}
"""


@lru_cache(maxsize=1)
def get_rate_limit_redis_client() -> Any:
    """Create the shared client on first use without logging its URL."""
    from redis.asyncio import Redis

    url = get_settings().rate_limit_redis_url
    if url is None:
        raise RuntimeError("Redis rate limit URL is not configured")
    return Redis.from_url(
        url.get_secret_value(),
        socket_connect_timeout=1,
        socket_timeout=1,
    )


async def close_rate_limit_redis_client() -> None:
    """Close the client if any request initialized it."""
    if get_rate_limit_redis_client.cache_info().currsize:
        client = get_rate_limit_redis_client()
        get_rate_limit_redis_client.cache_clear()
        await client.aclose()


class RedisRateLimiter:
    """Apply a shared limit without storing raw client identifiers."""

    def __init__(
        self,
        max_requests: int,
        window_seconds: int,
        *,
        namespace: str,
        key_secret: str,
        max_keys: int = 10_000,
        client_provider: Callable[[], Any] = get_rate_limit_redis_client,
    ) -> None:
        if (
            max_requests < 1
            or window_seconds < 1
            or max_keys < 1
            or not key_secret
            or not namespace
            or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for c in namespace)
        ):
            raise ValueError("Invalid Redis rate limit configuration")
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._namespace = namespace
        self._max_keys = max_keys
        self._key_secret = key_secret.encode("utf-8")
        self._client_provider = client_provider
        self._last_error_log = float("-inf")

    async def check(self, key: str) -> None:
        digest = hmac.new(
            self._key_secret, key.encode("utf-8"), hashlib.sha256
        ).hexdigest()
        prefix = f"kbo:ai:rate-limit:{{{self._namespace}}}"
        try:
            result = await self._client_provider().eval(
                _SLIDING_WINDOW_SCRIPT,
                3,
                f"{prefix}:client:{digest}",
                f"{prefix}:registry",
                f"{prefix}:overflow",
                self.window_seconds * 1000,
                self.max_requests,
                uuid4().hex,
                digest,
                self._max_keys,
            )
            if (
                not isinstance(result, (list, tuple))
                or len(result) != 2
                or result[0] not in (0, 1)
                or not isinstance(result[1], int)
                or (result[0] == 0 and result[1] < 1)
            ):
                raise ValueError("Invalid Redis rate limit result")
        except Exception as exc:  # noqa: BLE001
            now = time.monotonic()
            if now - self._last_error_log >= 60:
                self._last_error_log = now
                logger.warning(
                    "Redis rate limit unavailable error_type=%s", type(exc).__name__
                )
            raise HTTPException(
                status_code=503, detail="Rate limit service unavailable"
            ) from None

        if result[0] == 0:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please wait before retrying.",
                headers={"Retry-After": str(result[1])},
            )
