from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import sys
from types import SimpleNamespace

import pytest

from app.config import Settings
from app.core.embedding_cache import (
    InMemoryLRUBackend,
    RedisEmbeddingBackend,
    _build_redis_backend,
)
from app.core import embeddings
from app.core.embeddings import _embed_signature, _get_cached_query_embedding


class _FakeRedis:
    def __init__(self, raw: str | None) -> None:
        self.raw = raw

    async def get(self, _key: str) -> str | None:
        return self.raw


class _FakeEmbeddingBackend:
    def __init__(self, embedding: list[float]) -> None:
        self.embedding = embedding

    async def get(self, _key: str) -> list[float]:
        return self.embedding


class _UnavailableRedis:
    async def get(self, _key: str) -> str:
        raise OSError("synthetic Redis outage")

    async def set(self, _key: str, _value: str, *, ex: int) -> None:
        raise OSError("synthetic Redis outage")


class _EchoingUnavailableRedis:
    async def get(self, key: str) -> str:
        raise OSError(f"synthetic Redis outage for {key}")

    async def set(self, key: str, _value: str, *, ex: int) -> None:
        raise OSError(f"synthetic Redis outage for {key}")


@pytest.mark.parametrize(
    "raw",
    [
        '{"embedding": [0.1, 0.2]}',
        '"not-a-vector"',
        "NaN",
        "[0.1, true]",
        "[0.1, null]",
        "[]",
    ],
)
def test_redis_embedding_cache_rejects_invalid_vector_payload(raw: str) -> None:
    backend = RedisEmbeddingBackend(_FakeRedis(raw), ttl_seconds=60)

    result = asyncio.run(backend.get("query-key"))

    assert result is None


def test_redis_embedding_cache_decodes_finite_numeric_vector() -> None:
    backend = RedisEmbeddingBackend(_FakeRedis("[1, 0.25, -0.5]"), ttl_seconds=60)

    result = asyncio.run(backend.get("query-key"))

    assert result == [1.0, 0.25, -0.5]


@pytest.mark.parametrize("provider", ["local", "hf"])
def test_embedding_cache_signature_includes_dimension(provider: str) -> None:
    settings_3d = Settings(
        EMBED_PROVIDER=provider,
        EMBED_MODEL="synthetic-model",
        EMBED_DIM=3,
    )
    settings_5d = Settings(
        EMBED_PROVIDER=provider,
        EMBED_MODEL="synthetic-model",
        EMBED_DIM=5,
    )

    assert _embed_signature(settings_3d) != _embed_signature(settings_5d)


def test_cached_embedding_with_wrong_dimension_is_a_miss(monkeypatch) -> None:
    backend = _FakeEmbeddingBackend([0.1, 0.2])

    async def get_backend():
        return backend

    monkeypatch.setattr("app.core.embedding_cache.get_backend", get_backend)

    result = asyncio.run(_get_cached_query_embedding("cache-key", expected_dim=3))

    assert result is None


def test_redis_connection_failure_uses_bounded_memory_fallback() -> None:
    backend = RedisEmbeddingBackend(
        _UnavailableRedis(),
        ttl_seconds=60,
        fallback_backend=InMemoryLRUBackend(max_size=4),
    )

    async def round_trip() -> list[float] | None:
        await backend.set("query-key", [0.1, 0.2], ttl=5)
        return await backend.get("query-key")

    assert asyncio.run(round_trip()) == [0.1, 0.2]


def test_redis_cache_failures_do_not_log_raw_query_key(caplog) -> None:
    query = "private synthetic query 8472"
    cache_key = f"hf:BAAI/bge-m3:1536:{query}"
    unavailable = RedisEmbeddingBackend(
        _EchoingUnavailableRedis(),
        ttl_seconds=60,
        fallback_backend=InMemoryLRUBackend(max_size=4),
    )
    malformed = RedisEmbeddingBackend(_FakeRedis("not-json"), ttl_seconds=60)

    async def exercise_failures() -> None:
        await unavailable.set(cache_key, [0.1, 0.2])
        await unavailable.get(cache_key)
        await malformed.get(cache_key)

    with caplog.at_level(logging.WARNING, logger="app.core.embedding_cache"):
        asyncio.run(exercise_failures())

    assert "Redis GET failed" in caplog.text
    assert "Redis SET failed" in caplog.text
    assert "Redis decode failed" in caplog.text
    assert query not in caplog.text


def test_redis_healthcheck_and_init_failures_do_not_log_exception_text(
    monkeypatch, caplog
) -> None:
    healthcheck_secret = "redis://cache-user:health-secret@redis.internal:6379"
    init_secret = "redis://cache-user:init-secret@redis.internal:6379"

    class _UnavailableHealthcheckRedis:
        async def ping(self) -> bool:
            raise OSError(healthcheck_secret)

    backend = RedisEmbeddingBackend(_UnavailableHealthcheckRedis(), ttl_seconds=60)
    monkeypatch.setattr(
        "app.core.embedding_cache._resolve_redis_url",
        lambda: "redis://synthetic",
    )

    def _fail_redis_init(*_args, **_kwargs):
        raise ValueError(init_secret)

    monkeypatch.setitem(
        sys.modules,
        "redis",
        SimpleNamespace(asyncio=SimpleNamespace(from_url=_fail_redis_init)),
    )

    with caplog.at_level(logging.WARNING, logger="app.core.embedding_cache"):
        healthcheck_ok = asyncio.run(backend.healthcheck())
        initialized_backend = _build_redis_backend()

    assert healthcheck_ok is False
    assert initialized_backend is None
    assert "OSError" in caplog.text
    assert "ValueError" in caplog.text
    assert healthcheck_secret not in caplog.text
    assert init_secret not in caplog.text


def test_redis_backend_factory_wires_bounded_memory_fallback(monkeypatch) -> None:
    monkeypatch.setenv("EMBEDDING_CACHE_TTL_SECONDS", "60")
    monkeypatch.setenv("EMBED_QUERY_CACHE_MAX", "4")
    monkeypatch.setattr(
        "app.core.embedding_cache._resolve_redis_url",
        lambda: "redis://synthetic",
    )
    monkeypatch.setitem(
        sys.modules,
        "redis",
        SimpleNamespace(
            asyncio=SimpleNamespace(
                from_url=lambda *_args, **_kwargs: _UnavailableRedis()
            )
        ),
    )

    backend = _build_redis_backend()

    assert isinstance(backend, RedisEmbeddingBackend)
    assert isinstance(backend._fallback_backend, InMemoryLRUBackend)

    async def round_trip() -> list[float] | None:
        await backend.set("query-key", [0.1, 0.2])
        return await backend.get("query-key")

    assert asyncio.run(round_trip()) == [0.1, 0.2]


def test_single_query_embedding_cache_key_hides_normalized_query(monkeypatch) -> None:
    secret = "synthetic-embedding-cache-secret"
    query = "Private Synthetic Query 8472"
    settings = Settings(
        APP_ENV="test",
        EMBED_PROVIDER="local",
        EMBED_MODEL="synthetic-model",
        EMBED_DIM=2,
        AI_INTERNAL_TOKEN=secret,
    )
    observed_keys: list[str] = []

    async def _miss(key: str, *, expected_dim: int | None = None):
        observed_keys.append(key)
        return None

    async def _embed(_texts, _settings, max_concurrency=1):
        return [[0.1, 0.2]]

    async def _store(key: str, _embedding, *, query: str = "") -> None:
        observed_keys.append(key)

    monkeypatch.setattr(embeddings, "_get_cached_query_embedding", _miss)
    monkeypatch.setattr(embeddings, "async_embed_texts", _embed)
    monkeypatch.setattr(embeddings, "_set_cached_query_embedding", _store)

    result = asyncio.run(embeddings.async_embed_query(query, settings))

    normalized = embeddings._normalize_query(query)
    expected_digest = hmac.new(
        secret.encode("utf-8"), normalized.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    assert result == [0.1, 0.2]
    assert len(observed_keys) == 2
    assert observed_keys[0] == observed_keys[1]
    assert normalized not in observed_keys[0]
    assert secret not in observed_keys[0]
    assert observed_keys[0].endswith(expected_digest)


def test_batch_embedding_cache_keys_hide_queries_and_share_normalization(
    monkeypatch,
) -> None:
    secret = "synthetic-embedding-cache-secret"
    queries = [
        "Private Synthetic Query",
        "PRIVATE SYNTHETIC   QUERY",
        "Different Synthetic Query",
    ]
    settings = Settings(
        APP_ENV="test",
        EMBED_PROVIDER="local",
        EMBED_MODEL="synthetic-model",
        EMBED_DIM=2,
        AI_INTERNAL_TOKEN=secret,
    )
    observed_keys: list[str] = []

    async def _hit(key: str, *, expected_dim: int | None = None):
        observed_keys.append(key)
        return [0.1, 0.2]

    monkeypatch.setattr(embeddings, "_get_cached_query_embedding", _hit)

    results = asyncio.run(embeddings.async_embed_queries_batch(queries, settings))

    normalized = embeddings._normalize_query(queries[0])
    assert results == [[0.1, 0.2], [0.1, 0.2], [0.1, 0.2]]
    assert len(observed_keys) == 3
    assert observed_keys[0] == observed_keys[1]
    assert observed_keys[2] != observed_keys[0]
    assert normalized not in observed_keys[0]
    assert embeddings._normalize_query(queries[2]) not in observed_keys[2]
    assert secret not in observed_keys[0]
    assert secret not in observed_keys[2]


def test_embedding_cache_is_bypassed_when_no_stable_key_secret_exists(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        Settings,
        "resolved_ai_internal_token",
        property(lambda _settings: None),
    )
    settings = Settings(
        APP_ENV="development",
        CORS_ORIGINS="https://app.example.test",
        EMBED_PROVIDER="local",
        EMBED_DIM=2,
    )
    embedded_texts: list[list[str]] = []

    async def _unexpected_cache_get(*_args, **_kwargs):
        raise AssertionError("cache must be bypassed without a stable secret")

    async def _unexpected_cache_set(*_args, **_kwargs):
        raise AssertionError("cache must be bypassed without a stable secret")

    async def _embed(texts, _settings, max_concurrency=1):
        embedded_texts.append(list(texts))
        return [[0.1, 0.2] for _ in texts]

    monkeypatch.setattr(
        embeddings, "_get_cached_query_embedding", _unexpected_cache_get
    )
    monkeypatch.setattr(
        embeddings, "_set_cached_query_embedding", _unexpected_cache_set
    )
    monkeypatch.setattr(embeddings, "async_embed_texts", _embed)

    single = asyncio.run(
        embeddings.async_embed_query("single synthetic query", settings)
    )
    batch = asyncio.run(
        embeddings.async_embed_queries_batch(["batch one", "batch two"], settings)
    )

    assert single == [0.1, 0.2]
    assert batch == [[0.1, 0.2], [0.1, 0.2]]
    assert embedded_texts == [["single synthetic query"], ["batch one", "batch two"]]
