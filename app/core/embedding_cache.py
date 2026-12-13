"""쿼리 임베딩 캐시 백엔드.

기본은 in-memory LRU. ``EMBEDDING_CACHE_BACKEND=redis`` 환경변수로 Redis 백엔드
활성화. Redis 백엔드는 다중 워커 환경에서 캐시 공유를 가능하게 한다.

Redis 패키지가 설치되지 않았거나 연결이 실패하면 자동으로 in-memory로 폴백한다.
캐시 실패가 요청 자체를 실패시키지 않도록 모든 호출은 try/except로 보호된다.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import time
from collections import OrderedDict
from pathlib import Path
from typing import List, Optional, Protocol, Tuple
from urllib.parse import quote

from app.core.time import kst_today
from app.observability.metrics import AI_EMBEDDING_CACHE_TOTAL

logger = logging.getLogger(__name__)


def _record_cache_result(backend: str, hit: bool) -> None:
    try:
        AI_EMBEDDING_CACHE_TOTAL.labels(
            backend=backend, result="hit" if hit else "miss"
        ).inc()
    except Exception:  # noqa: BLE001
        pass


def _calculate_embedding_ttl(query: str) -> Optional[int]:
    """활성 시즌(현재 연도) 쿼리는 3시간 TTL, 역사 데이터는 None(백엔드 기본값 사용)."""
    if str(kst_today().year) in query:
        return 3 * 3600
    return None


class EmbeddingCacheBackend(Protocol):
    async def get(self, key: str) -> Optional[List[float]]: ...

    async def set(
        self, key: str, embedding: List[float], *, ttl: Optional[int] = None
    ) -> None: ...

    async def healthcheck(self) -> bool: ...


class InMemoryLRUBackend:
    """프로세스 로컬 OrderedDict LRU 캐시 (TTL 만료 + LRU eviction)."""

    backend_label = "memory"

    def __init__(self, max_size: int) -> None:
        self._max_size = max(0, int(max_size))
        # 값은 (embedding, expires_at) 튜플. expires_at이 None이면 무기한(LRU만 적용).
        self._store: "OrderedDict[str, Tuple[List[float], Optional[float]]]" = (
            OrderedDict()
        )
        self._lock = asyncio.Lock()

    async def get(self, key: str) -> Optional[List[float]]:
        if self._max_size <= 0:
            _record_cache_result(self.backend_label, hit=False)
            return None
        async with self._lock:
            entry = self._store.get(key)
            if entry is None:
                _record_cache_result(self.backend_label, hit=False)
                return None
            embedding, expires_at = entry
            if expires_at is not None and time.monotonic() >= expires_at:
                # TTL 만료 → 삭제하고 miss로 처리
                del self._store[key]
                _record_cache_result(self.backend_label, hit=False)
                return None
            self._store.move_to_end(key)
        _record_cache_result(self.backend_label, hit=True)
        return embedding

    async def set(
        self, key: str, embedding: List[float], *, ttl: Optional[int] = None
    ) -> None:
        if self._max_size <= 0:
            return
        expires_at = time.monotonic() + ttl if ttl is not None and ttl > 0 else None
        async with self._lock:
            self._store[key] = (embedding, expires_at)
            self._store.move_to_end(key)
            while len(self._store) > self._max_size:
                self._store.popitem(last=False)

    async def healthcheck(self) -> bool:
        return True


class RedisEmbeddingBackend:
    """Redis 기반 임베딩 캐시. ``redis.asyncio.Redis`` 클라이언트 사용."""

    backend_label = "redis"

    def __init__(
        self,
        client,
        ttl_seconds: int,
        key_prefix: str = "embed",
        operation_timeout_seconds: float = 2.0,
        fallback_backend: Optional[EmbeddingCacheBackend] = None,
    ) -> None:
        self._client = client
        self._ttl = max(1, int(ttl_seconds))
        self._prefix = key_prefix
        self._operation_timeout = max(0.001, float(operation_timeout_seconds))
        self._fallback_backend = fallback_backend

    def _full_key(self, key: str) -> str:
        return f"{self._prefix}:{key}"

    async def _fallback_get(self, key: str) -> Optional[List[float]]:
        if self._fallback_backend is None:
            return None
        try:
            return await self._fallback_backend.get(key)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[EmbedCache] In-memory fallback GET failed err=%s",
                type(exc).__name__,
            )
            return None

    async def get(self, key: str) -> Optional[List[float]]:
        try:
            raw = await asyncio.wait_for(
                self._client.get(self._full_key(key)),
                timeout=self._operation_timeout,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[EmbedCache] Redis GET failed err_type=%s",
                type(exc).__name__,
            )
            _record_cache_result(self.backend_label, hit=False)
            return await self._fallback_get(key)
        if raw is None:
            _record_cache_result(self.backend_label, hit=False)
            return await self._fallback_get(key)
        try:
            value = json.loads(raw)
        except (TypeError, ValueError) as exc:
            logger.warning(
                "[EmbedCache] Redis decode failed err_type=%s",
                type(exc).__name__,
            )
            _record_cache_result(self.backend_label, hit=False)
            return await self._fallback_get(key)
        if (
            not isinstance(value, list)
            or not value
            or any(isinstance(item, bool) for item in value)
        ):
            logger.warning("[EmbedCache] Redis value is not an embedding vector")
            _record_cache_result(self.backend_label, hit=False)
            return await self._fallback_get(key)
        try:
            embedding = [float(item) for item in value]
        except (TypeError, ValueError, OverflowError):
            logger.warning("[EmbedCache] Redis value is not an embedding vector")
            _record_cache_result(self.backend_label, hit=False)
            return await self._fallback_get(key)
        if not all(math.isfinite(item) for item in embedding):
            logger.warning("[EmbedCache] Redis value is not a finite embedding vector")
            _record_cache_result(self.backend_label, hit=False)
            return await self._fallback_get(key)
        _record_cache_result(self.backend_label, hit=True)
        return embedding

    async def set(
        self, key: str, embedding: List[float], *, ttl: Optional[int] = None
    ) -> None:
        effective_ttl = max(1, int(ttl)) if ttl is not None else self._ttl
        if self._fallback_backend is not None:
            try:
                await self._fallback_backend.set(
                    key,
                    embedding,
                    ttl=effective_ttl,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "[EmbedCache] In-memory fallback SET failed err=%s",
                    type(exc).__name__,
                )
        try:
            payload = json.dumps(embedding)
            await asyncio.wait_for(
                self._client.set(self._full_key(key), payload, ex=effective_ttl),
                timeout=self._operation_timeout,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[EmbedCache] Redis SET failed err_type=%s",
                type(exc).__name__,
            )

    async def healthcheck(self) -> bool:
        try:
            return bool(
                await asyncio.wait_for(
                    self._client.ping(),
                    timeout=self._operation_timeout,
                )
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[EmbedCache] Redis healthcheck failed err_type=%s",
                type(exc).__name__,
            )
            return False


_backend_instance: Optional[EmbeddingCacheBackend] = None
_backend_lock = asyncio.Lock()


def _resolve_redis_url() -> Optional[str]:
    direct_url = os.getenv("EMBEDDING_CACHE_REDIS_URL") or os.getenv("REDIS_URL")
    if direct_url:
        return direct_url
    password_file = os.getenv("EMBEDDING_CACHE_REDIS_PASSWORD_FILE")
    if not password_file:
        return None
    try:
        password = Path(password_file).read_text(encoding="utf-8").strip()
    except OSError as exc:
        logger.warning(
            "[EmbedCache] Redis password file is unavailable: %s",
            type(exc).__name__,
        )
        return None
    if not password:
        return None
    host = (os.getenv("EMBEDDING_CACHE_REDIS_HOST") or "ai-redis").strip()
    port = int(os.getenv("EMBEDDING_CACHE_REDIS_PORT", "6379"))
    database = int(os.getenv("EMBEDDING_CACHE_REDIS_DB", "0"))
    username = (os.getenv("EMBEDDING_CACHE_REDIS_USERNAME") or "kbo_ai").strip()
    return (
        f"redis://{quote(username, safe='')}:{quote(password, safe='')}"
        f"@{host}:{port}/{database}"
    )


def _build_redis_backend() -> Optional[EmbeddingCacheBackend]:
    url = _resolve_redis_url()
    if not url:
        logger.warning(
            "[EmbedCache] EMBEDDING_CACHE_BACKEND=redis but no Redis credential source "
            "configured — falling back to in-memory backend"
        )
        return None
    try:
        from redis import asyncio as redis_asyncio  # type: ignore
    except ImportError:
        logger.warning(
            "[EmbedCache] redis package not installed — falling back to in-memory backend"
        )
        return None
    try:
        operation_timeout = max(
            0.001,
            float(os.getenv("EMBEDDING_CACHE_REDIS_TIMEOUT_SECONDS", "2.0")),
        )
        client = redis_asyncio.from_url(
            url,
            decode_responses=True,
            socket_connect_timeout=operation_timeout,
            socket_timeout=operation_timeout,
            retry_on_timeout=False,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "[EmbedCache] Redis client init failed err_type=%s — using in-memory",
            type(exc).__name__,
        )
        return None
    ttl = int(os.getenv("EMBEDDING_CACHE_TTL_SECONDS", "86400"))
    fallback = InMemoryLRUBackend(
        max_size=int(os.getenv("EMBED_QUERY_CACHE_MAX", "2048"))
    )
    logger.info("[EmbedCache] Redis backend ready ttl=%ds prefix=embed", ttl)
    return RedisEmbeddingBackend(
        client,
        ttl_seconds=ttl,
        operation_timeout_seconds=operation_timeout,
        fallback_backend=fallback,
    )


async def get_backend() -> EmbeddingCacheBackend:
    global _backend_instance
    if _backend_instance is not None:
        return _backend_instance
    async with _backend_lock:
        if _backend_instance is not None:
            return _backend_instance
        backend_name = (
            (os.getenv("EMBEDDING_CACHE_BACKEND") or "memory").strip().lower()
        )
        backend: Optional[EmbeddingCacheBackend] = None
        if backend_name == "redis":
            backend = _build_redis_backend()
        if backend is None:
            max_size = int(os.getenv("EMBED_QUERY_CACHE_MAX", "2048"))
            backend = InMemoryLRUBackend(max_size=max_size)
            logger.info("[EmbedCache] In-memory backend ready max=%d", max_size)
        _backend_instance = backend
        return backend


def reset_backend_for_tests() -> None:
    """테스트 격리용. 백엔드 싱글톤 초기화."""
    global _backend_instance
    _backend_instance = None
