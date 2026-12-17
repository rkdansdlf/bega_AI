"""Shared AI rate limits, including an opt-in disposable Redis integration."""

import asyncio
import os
from uuid import uuid4

import pytest
from fastapi import Depends, FastAPI, HTTPException
from fastapi.testclient import TestClient

from app.core.ratelimit import RedisRateLimiter
from app.core.ratelimit import _dependency_factory


class FakeRedis:
    def __init__(self, result):
        self.result = result
        self.calls = []

    async def eval(self, script, numkeys, *args):
        self.calls.append((script, numkeys, args))
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def test_redis_dependency_preserves_http_limit_and_unavailable_contracts():
    redis = FakeRedis([1, 0])
    limiter = RedisRateLimiter(
        max_requests=2,
        window_seconds=60,
        namespace="http-test",
        key_secret="x" * 32,
        client_provider=lambda: redis,
    )
    app = FastAPI()

    @app.get(
        "/check", dependencies=[Depends(_dependency_factory(limiter, name="test"))]
    )
    def check():
        return {"ok": True}

    with TestClient(app) as client:
        assert client.get("/check").status_code == 200
        redis.result = [0, 7]
        response = client.get("/check")
        assert response.status_code == 429
        assert response.headers["Retry-After"] == "7"
        redis.result = RuntimeError("private connection details")
        response = client.get("/check")
        assert response.status_code == 503
        assert "private connection details" not in response.text


@pytest.mark.asyncio
async def test_redis_limit_uses_private_namespaced_keys_and_preserves_429():
    redis = FakeRedis([0, 7])
    limiter = RedisRateLimiter(
        max_requests=3,
        window_seconds=60,
        namespace="coach",
        key_secret="x" * 32,
        client_provider=lambda: redis,
    )
    with pytest.raises(HTTPException) as error:
        await limiter.check("192.0.2.4")
    assert error.value.status_code == 429
    assert error.value.headers == {"Retry-After": "7"}
    _, numkeys, args = redis.calls[0]
    assert numkeys == 3
    assert args[0].startswith("kbo:ai:rate-limit:{coach}:")
    assert "192.0.2.4" not in args[0]
    assert args[3:5] == (60000, 3)
    assert args[7] == 10000


@pytest.mark.asyncio
async def test_redis_failure_is_unavailable_without_exposing_details():
    redis = FakeRedis(RuntimeError("secret connection details"))
    limiter = RedisRateLimiter(
        max_requests=3,
        window_seconds=60,
        namespace="chat",
        key_secret="x" * 32,
        client_provider=lambda: redis,
    )
    with pytest.raises(HTTPException) as error:
        await limiter.check("client")
    assert error.value.status_code == 503
    assert "secret" not in str(error.value.detail)


@pytest.mark.asyncio
async def test_redis_malformed_result_fails_closed():
    redis = FakeRedis([1])
    limiter = RedisRateLimiter(
        max_requests=3,
        window_seconds=60,
        namespace="chat",
        key_secret="x" * 32,
        client_provider=lambda: redis,
    )
    with pytest.raises(HTTPException) as error:
        await limiter.check("client")
    assert error.value.status_code == 503


@pytest.mark.asyncio
@pytest.mark.skipif(
    not os.getenv("TEST_AI_RATE_LIMIT_REDIS_URL"),
    reason="requires disposable Redis",
)
async def test_redis_limit_is_atomic_across_independent_clients():
    from redis.asyncio import Redis

    url = os.environ["TEST_AI_RATE_LIMIT_REDIS_URL"]
    first = Redis.from_url(url)
    second = Redis.from_url(url)
    namespace = "test-" + uuid4().hex
    limiters = [
        RedisRateLimiter(
            max_requests=5,
            window_seconds=2,
            namespace=namespace,
            key_secret="x" * 32,
            client_provider=lambda client=client: client,
        )
        for client in (first, second)
    ]

    async def request(index):
        try:
            await limiters[index % 2].check("client")
            return 200
        except HTTPException as exc:
            return exc.status_code

    try:
        results = await asyncio.gather(*(request(i) for i in range(20)))
        assert results.count(200) == 5
        assert results.count(429) == 15
        keys = [
            key
            async for key in first.scan_iter(
                match=f"kbo:ai:rate-limit:{{{namespace}}}:*"
            )
        ]
        assert len(keys) == 2
        assert all(
            0 < ttl <= 2000
            for ttl in await asyncio.gather(*(first.pttl(key) for key in keys))
        )
        await asyncio.sleep(2.1)
        assert await request(0) == 200
    finally:
        await first.aclose()
        await second.aclose()


@pytest.mark.asyncio
@pytest.mark.skipif(
    not os.getenv("TEST_AI_RATE_LIMIT_REDIS_URL"),
    reason="requires disposable Redis",
)
async def test_redis_client_capacity_uses_shared_overflow():
    from redis.asyncio import Redis

    client = Redis.from_url(os.environ["TEST_AI_RATE_LIMIT_REDIS_URL"])
    namespace = "test-" + uuid4().hex
    limiter = RedisRateLimiter(
        max_requests=1,
        window_seconds=30,
        max_keys=2,
        namespace=namespace,
        key_secret="x" * 32,
        client_provider=lambda: client,
    )
    try:
        await limiter.check("first")
        await limiter.check("second")
        await limiter.check("overflow-one")
        with pytest.raises(HTTPException) as error:
            await limiter.check("overflow-two")
        assert error.value.status_code == 429
        with pytest.raises(HTTPException):
            await limiter.check("first")
    finally:
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.skipif(
    not os.getenv("TEST_AI_RATE_LIMIT_REDIS_URL"),
    reason="requires disposable Redis",
)
async def test_redis_acl_denial_fails_closed():
    from redis.asyncio import ConnectionPool, Redis

    url = os.environ["TEST_AI_RATE_LIMIT_REDIS_URL"]
    admin = Redis.from_url(url)
    username = "test-" + uuid4().hex
    password = uuid4().hex
    pool = ConnectionPool.from_url(url)
    pool.connection_kwargs.update(username=username, password=password)
    restricted = Redis(connection_pool=pool)
    try:
        await admin.execute_command(
            "ACL", "SETUSER", username, "reset", "on", f">{password}", "+acl|whoami"
        )
        assert (await restricted.execute_command("ACL", "WHOAMI")).decode() == username
        limiter = RedisRateLimiter(
            max_requests=3,
            window_seconds=60,
            namespace=username,
            key_secret="x" * 32,
            client_provider=lambda: restricted,
        )
        with pytest.raises(HTTPException) as error:
            await limiter.check("client")
        assert error.value.status_code == 503
        await admin.execute_command(
            "ACL",
            "SETUSER",
            username,
            "~kbo:ai:rate-limit:*",
            "+eval",
            "+time",
            "+zremrangebyscore",
            "+zscore",
            "+zcard",
            "+zrange",
            "+zadd",
        )
        with pytest.raises(HTTPException) as error:
            await limiter.check("client")
        assert error.value.status_code == 503
        keys = [
            key
            async for key in admin.scan_iter(
                match=f"kbo:ai:rate-limit:{{{username}}}:*"
            )
        ]
        assert keys == []
        await admin.execute_command("ACL", "SETUSER", username, "+pexpire")
        await limiter.check("client")
    finally:
        await restricted.aclose()
        await pool.aclose()
        await admin.execute_command("ACL", "DELUSER", username)
        await admin.aclose()
