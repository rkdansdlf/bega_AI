from __future__ import annotations

"""KBO RAG 시스템을 위한 임베딩 프로바이더 선택 모듈입니다.

이 모듈은 다양한 임베딩 생성 API 또는 라이브러리를 추상화하여 일관된 인터페이스를 제공합니다.
이를 통해 필요에 따라 임베딩 모델을 쉽게 교체할 수 있습니다.

지원되는 프로바이더:
    - `gemini`: Google Gemini (batchEmbedContents API 사용)
    - `openai`: OpenAI 임베딩 API
    - `openrouter`: OpenRouter 임베딩 엔드포인트
    - `hf`: HuggingFace Sentence-Transformers 라이브러리 (로컬 모델)
    - `local`: 테스트용 로컬 임베딩 (결정론적 사인파 기반)
"""

import asyncio
from .background_tasks import spawn_background_task
import hashlib
import hmac
import json
import logging
import math
import os
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx

from ..config import DEFAULT_OPENROUTER_EMBED_MODEL, LOCAL_EMBEDDING_MODEL, Settings
from .http_clients import get_shared_httpx_client

logger = logging.getLogger(__name__)

# HuggingFace SentenceTransformer 모델 인스턴스 캐시.
# `_embed_hf` 가 매 호출마다 SentenceTransformer(model_name) 으로 모델을 새로 만들면
# 디스크 로드 + GPU/CPU 초기화 비용(수백ms~수초)이 매 요청에 발생한다.
# 모델명이 동일하면 같은 인스턴스를 재사용하도록 모듈 레벨에서 캐싱한다.
# 동시 초기화 race를 막기 위해 동기 lock을 둔다 (모델 로드는 sync 작업).
import threading

_HF_MODEL_CACHE: Dict[str, "object"] = {}
_HF_MODEL_CACHE_LOCK = threading.Lock()


def _get_hf_model(model_name: str):
    """SentenceTransformer 모델을 캐시에서 반환하거나, 없으면 로드 후 캐싱한다."""
    cached = _HF_MODEL_CACHE.get(model_name)
    if cached is not None:
        return cached
    with _HF_MODEL_CACHE_LOCK:
        cached = _HF_MODEL_CACHE.get(model_name)
        if cached is not None:
            return cached
        from sentence_transformers import SentenceTransformer  # type: ignore

        logger.info("[Embeddings] Loading HF model %s (cached for reuse)", model_name)
        model = SentenceTransformer(model_name)
        _HF_MODEL_CACHE[model_name] = model
        return model


_QUERY_WHITESPACE_RE = re.compile(r"\s+")
_OPENAI_NON_RETRYABLE_QUOTA_RE = re.compile(
    r"insufficient_quota|exceeded your current quota",
    re.IGNORECASE,
)


class EmbeddingError(RuntimeError):
    """임베딩 생성 과정에서 오류가 발생했을 때 사용하는 예외 클래스."""


class InvalidEmbeddingResponseError(EmbeddingError):
    """A provider returned an invalid embedding vector or batch."""


def _is_non_retryable_openai_error(exc: Exception) -> bool:
    if not isinstance(exc, EmbeddingError):
        return False
    message = str(exc).lower()
    return "insufficient_quota" in message or "exceeded your current quota" in message


def _openai_non_retryable_error_code(response_text: str) -> Optional[str]:
    """Extract a known non-retryable quota marker without retaining the body."""
    if _OPENAI_NON_RETRYABLE_QUOTA_RE.search(response_text):
        return "insufficient_quota"
    return None


def _convert_provider_embedding(values: Sequence[Any], provider: str) -> List[float]:
    try:
        vector = list(map(float, values))
    except (TypeError, ValueError, OverflowError):
        raise InvalidEmbeddingResponseError(
            f"{provider}가 유효하지 않은 임베딩 벡터를 반환했습니다."
        ) from None
    if not all(math.isfinite(value) for value in vector):
        raise InvalidEmbeddingResponseError(
            f"{provider}가 유한하지 않은 임베딩 값을 반환했습니다."
        ) from None
    return vector


def _extract_indexed_provider_embeddings(
    data: Any,
    expected_count: int,
    provider: str,
) -> List[List[float]]:
    if not isinstance(data, dict):
        raise InvalidEmbeddingResponseError(
            f"{provider}가 잘못된 임베딩 응답 형식을 반환했습니다."
        ) from None
    items = data.get("data", [])
    if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
        raise InvalidEmbeddingResponseError(
            f"{provider}가 잘못된 임베딩 응답 형식을 반환했습니다."
        ) from None

    indexed: List[Optional[List[float]]] = [None] * expected_count
    for item in items:
        index = item.get("index")
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or index < 0
            or index >= expected_count
            or indexed[index] is not None
        ):
            raise InvalidEmbeddingResponseError(
                f"{provider} 임베딩 응답 인덱스가 유효하지 않습니다."
            ) from None

        values = item.get("embedding")
        if not values:
            raise InvalidEmbeddingResponseError(
                f"{provider} 임베딩 응답에 벡터가 없습니다."
            ) from None
        indexed[index] = _convert_provider_embedding(values, provider)

    if any(vector is None for vector in indexed):
        raise InvalidEmbeddingResponseError(
            f"{provider} 임베딩 응답 수가 입력 수와 일치하지 않습니다."
        ) from None
    return [vector for vector in indexed if vector is not None]


def _normalize_query(text: str) -> str:
    if not text:
        return ""
    return _QUERY_WHITESPACE_RE.sub(" ", text).strip().casefold()


def _embed_signature(settings: Settings) -> str:
    provider = getattr(settings, "embed_provider", None) or "unknown"
    embed_dim_value = getattr(settings, "embed_dim", None)
    embed_dim = str(embed_dim_value) if embed_dim_value else ""

    if provider == "openai":
        model = (
            getattr(settings, "openai_embed_model", None)
            or getattr(settings, "embed_model", None)
            or "text-embedding-3-small"
        )
        return f"{provider}:{model}:{embed_dim}"
    if provider == "openrouter":
        model = (
            getattr(settings, "openrouter_embed_model", None)
            or getattr(settings, "embed_model", None)
            or DEFAULT_OPENROUTER_EMBED_MODEL
        )
        return f"{provider}:{model}:{embed_dim}"
    if provider == "gemini":
        model = (
            getattr(settings, "gemini_embed_model", None)
            or getattr(settings, "embed_model", None)
            or ""
        )
        return f"{provider}:{model}:{embed_dim}"
    if provider == "hf":
        model = getattr(settings, "embed_model", None) or getattr(
            settings,
            "hf_embed_model",
            None,
        )
        return f"{provider}:{model}:{embed_dim}"
    if provider == "local":
        return f"{provider}:{LOCAL_EMBEDDING_MODEL}:{embed_dim}"

    model = getattr(settings, "embed_model", None) or ""
    return f"{provider}:{model}:{embed_dim}"


def _query_embedding_cache_key(
    normalized_query: str, settings: Settings
) -> Optional[str]:
    """Return a stable, non-plaintext key for a normalized query when configured."""
    key_secret = str(
        getattr(settings, "resolved_ai_internal_token", None) or ""
    ).strip()
    if not key_secret:
        return None
    digest = hmac.new(
        key_secret.encode("utf-8"),
        normalized_query.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return f"{_embed_signature(settings)}:qv1:{digest}"


def _expected_embedding_dimension(settings: Settings) -> Optional[int]:
    if settings.embed_provider == "local":
        return max(1, int(settings.embed_dim))
    return int(settings.embed_dim) if settings.embed_dim else None


async def _get_cached_query_embedding(
    cache_key: str,
    *,
    expected_dim: Optional[int] = None,
) -> Optional[List[float]]:
    from .embedding_cache import get_backend

    backend = await get_backend()
    embedding = await backend.get(cache_key)
    if embedding is None:
        return None
    if not isinstance(embedding, list) or (
        expected_dim is not None and len(embedding) != expected_dim
    ):
        actual_dim = len(embedding) if isinstance(embedding, list) else "invalid"
        logger.warning(
            "[Embeddings] Cached query vector has invalid dimension; treating as miss "
            "expected=%s actual=%s",
            expected_dim,
            actual_dim,
        )
        return None
    return embedding


async def _set_cached_query_embedding(
    cache_key: str, embedding: List[float], *, query: str = ""
) -> None:
    from .embedding_cache import get_backend, _calculate_embedding_ttl

    backend = await get_backend()
    ttl = _calculate_embedding_ttl(query) if query else None
    await backend.set(cache_key, embedding, ttl=ttl)


def _ensure_dimension(
    vectors: Sequence[Sequence[float]],
    expected: Optional[int],
) -> None:
    """생성된 벡터의 차원이 설정된 기대값과 일치하는지 확인하고, 다를 경우 경고를 로깅합니다."""
    if not vectors or not expected:
        return
    mismatched = {len(vec) for vec in vectors if len(vec) != expected}
    if mismatched:
        logger.warning(
            "임베딩 차원 불일치 감지. 기대값=%s, 실제값=%s",
            expected,
            sorted(list(mismatched))[:3],
        )


def _is_text_embedding_3_model(model: str) -> bool:
    return "text-embedding-3" in (model or "").lower()


def _fit_embedding_dimensions(
    vectors: Sequence[Sequence[float]],
    expected: Optional[int],
    *,
    allow_truncate: bool = False,
) -> List[List[float]]:
    """Return vectors at the expected dimension, raising before DB writes on mismatch."""
    if not vectors:
        return []

    fitted: List[List[float]] = []
    mismatched: set[int] = set()
    truncated = 0
    for vec in vectors:
        vector = list(map(float, vec))
        if not all(math.isfinite(value) for value in vector):
            raise InvalidEmbeddingResponseError(
                "임베딩 벡터에 유한하지 않은 값이 포함되어 있습니다."
            ) from None
        if not expected:
            fitted.append(vector)
            continue
        actual = len(vector)
        if actual == expected:
            fitted.append(vector)
            continue
        if allow_truncate and actual > expected:
            fitted.append(vector[:expected])
            truncated += 1
            continue
        mismatched.add(actual)

    if mismatched:
        raise EmbeddingError(
            f"임베딩 차원 불일치: 기대값={expected}, 실제값={sorted(mismatched)[:3]}"
        )
    if truncated:
        logger.info(
            "Matryoshka 임베딩 %d건을 앞 %d차원으로 축소했습니다.",
            truncated,
            expected,
        )
    return fitted


async def _embed_local(texts: Sequence[str], settings: Settings) -> List[List[float]]:
    """로컬 테스트를 위해 결정론적인 사인파 기반 벡터를 생성합니다."""
    dim = max(1, int(settings.embed_dim))

    vectors: List[List[float]] = []
    for text in texts:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], "big") % 1000
        # simple deterministic vector
        vector = [math.sin(idx + seed) for idx in range(dim)]
        vectors.append(vector)
    return vectors


async def _embed_hf(
    texts: Sequence[str],
    settings: Settings,
    *,
    max_concurrency: int,
) -> List[List[float]]:
    """HuggingFace의 Sentence-Transformers 모델을 사용하여 텍스트를 임베딩합니다."""
    try:
        # 패키지 존재만 빠르게 확인하고, 실제 모델 로드는 _get_hf_model 캐시로 위임한다.
        import sentence_transformers  # noqa: F401
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise EmbeddingError(
            "sentence-transformers 패키지가 필요합니다. `pip install sentence-transformers` 후 다시 시도하세요."
        ) from exc

    # 설정 또는 환경 변수에서 모델 이름과 배치 크기를 가져옵니다.
    model_name = settings.embed_model or settings.hf_embed_model
    batch_size = max(1, int(settings.hf_embed_batch))
    if batch_size <= 0:
        batch_size = len(texts) or 1

    # 모델 로드는 캐싱: 첫 호출만 로드, 이후 캐시 인스턴스 재사용.
    # 첫 로드 시 수백ms~수초 블로킹이 발생하므로 to_thread로 이벤트 루프 보호.
    model = await asyncio.to_thread(_get_hf_model, model_name)
    embeddings = await asyncio.to_thread(
        model.encode,
        list(texts),
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    if isinstance(embeddings, list):
        return [list(map(float, vec)) for vec in embeddings]
    return [list(map(float, embeddings[idx])) for idx in range(len(texts))]


async def _embed_gemini(
    texts: Sequence[str],
    settings: Settings,
    *,
    max_concurrency: int,
) -> List[List[float]]:
    """Google Gemini의 `batchEmbedContents` API를 사용하여 텍스트를 임베딩합니다."""
    if not settings.gemini_api_key:
        raise EmbeddingError("GEMINI_API_KEY가 설정되어 있지 않습니다.")

    # API 요청에 필요한 파라미터를 설정합니다.
    raw_model = settings.gemini_embed_model or settings.embed_model
    if not raw_model:
        raise EmbeddingError("GEMINI_EMBED_MODEL이 설정되어 있지 않습니다.")
    model_path = raw_model if raw_model.startswith("models/") else f"models/{raw_model}"
    embed_dim = max(1, int(settings.embed_dim))
    batch_size = max(1, int(settings.embed_batch_size))
    if batch_size <= 0:
        batch_size = len(texts) or 1
    max_tokens = max(1, int(settings.gemini_embed_max_tokens))
    rpm = max(1, int(settings.gemini_embed_rpm))
    min_delay = 60.0 / rpm if rpm > 0 else 0.0
    max_retries = 5

    url = (
        f"https://generativelanguage.googleapis.com/v1/{model_path}:batchEmbedContents"
    )
    headers = {
        "Content-Type": "application/json",
        "X-Goog-Api-Key": settings.gemini_api_key,
    }

    effective_concurrency = max(max_concurrency, 1)
    client = get_shared_httpx_client(
        "embeddings-gemini",
        timeout=httpx.Timeout(30.0, connect=10.0, read=30.0, pool=10.0),
        limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
    )

    async def post_chunk(
        chunk: Sequence[str], client: httpx.AsyncClient
    ) -> List[List[float]]:
        """텍스트 청크를 API에 전송하고 임베딩 결과를 받습니다."""
        prepared_texts: List[str] = []
        for text in chunk:
            # 텍스트가 토큰 제한을 초과하지 않도록 자릅니다.
            trimmed_text, trimmed = _ensure_token_limit(text, max_tokens)
            if trimmed:
                logger.debug(
                    "토큰 제한을 위해 텍스트를 잘랐습니다 (약 %s 토큰 -> %s 토큰)",
                    _estimate_tokens(text),
                    _estimate_tokens(trimmed_text),
                )
            prepared_texts.append(trimmed_text)

        payload = {
            "model": model_path,
            "requests": [
                {
                    "model": model_path,
                    "content": {"parts": [{"text": text}]},
                    "outputDimensionality": embed_dim,
                }
                for text in prepared_texts
            ],
        }
        response = await client.post(
            url,
            headers=headers,
            content=json.dumps(payload, ensure_ascii=False),
        )
        try:
            response.raise_for_status()
            data = response.json()
        except Exception:
            raise EmbeddingError(
                f"Gemini 응답 파싱 실패 (HTTP {response.status_code})"
            ) from None

        if "error" in data:
            raise EmbeddingError("Gemini API가 오류 응답을 반환했습니다.")

        embeddings: List[List[float]] = []
        # API 응답에서 임베딩 값을 추출합니다.
        if "responses" in data:
            for item in data.get("responses", []):
                values = item.get("embedding", {}).get("values")
                if values:
                    embeddings.append(_convert_provider_embedding(values, "Gemini"))
        if "embeddings" in data:
            for item in data.get("embeddings", []):
                values = item.get("values") or item.get("embedding", {}).get("values")
                if values:
                    embeddings.append(_convert_provider_embedding(values, "Gemini"))

        if not embeddings:
            raise EmbeddingError("Gemini가 임베딩을 반환하지 않았습니다.")
        return embeddings

    # 전체 텍스트를 배치 크기만큼 나누어 처리합니다.
    batches = [
        list(texts[i : i + batch_size]) for i in range(0, len(texts), batch_size)
    ]
    results_map: Dict[int, List[List[float]]] = {}
    semaphore = asyncio.Semaphore(effective_concurrency)

    async def post_with_limit(idx: int, chunk: Sequence[str]):
        async with semaphore:
            # RPM 제한을 위한 대략적인 지연 (동시 요청들 사이의 간격)
            if min_delay > 0:
                await asyncio.sleep(min_delay * (idx % effective_concurrency))

            attempt = 0
            backoff = 1.0
            while True:
                try:
                    chunk_vectors = await post_chunk(chunk, client)
                    results_map[idx] = chunk_vectors
                    break
                except InvalidEmbeddingResponseError:
                    raise
                except (EmbeddingError, httpx.HTTPError) as exc:
                    attempt += 1
                    if attempt >= max_retries:
                        logger.error(
                            "Gemini batch %d failed after %d retries (error_type=%s)",
                            idx,
                            max_retries,
                            type(exc).__name__,
                        )
                        raise
                    sleep_for = backoff + (0.1 * attempt)
                    logger.warning(
                        "Gemini batch %d retry %d/%d (error_type=%s). %.1fs delay.",
                        idx,
                        attempt,
                        max_retries,
                        type(exc).__name__,
                        sleep_for,
                    )
                    await asyncio.sleep(sleep_for)
                    backoff = min(backoff * 2, 30.0)

    # 모든 배치를 병렬로 실행
    await asyncio.gather(
        *(post_with_limit(i, chunk) for i, chunk in enumerate(batches))
    )

    # 순서대로 결과 취합
    results: List[List[float]] = []
    for i in range(len(batches)):
        results.extend(results_map[i])

    if len(results) != len(texts):
        raise EmbeddingError(
            f"Gemini 응답 수가 입력 수와 일치하지 않습니다. 입력={len(texts)}, 출력={len(results)}"
        )
    return _fit_embedding_dimensions(results, embed_dim)


async def _embed_openai(
    texts: Sequence[str],
    settings: Settings,
    *,
    max_concurrency: int,
) -> List[List[float]]:
    """OpenAI의 임베딩 API를 직접 사용하여 텍스트를 임베딩합니다."""
    if not settings.openai_api_key:
        raise EmbeddingError("OPENAI_API_KEY가 설정되어 있지 않습니다.")

    model = (
        settings.openai_embed_model or settings.embed_model or "text-embedding-3-small"
    )
    expected_dim = int(settings.embed_dim) if settings.embed_dim else None
    url = "https://api.openai.com/v1/embeddings"
    headers = {
        "Authorization": f"Bearer {settings.openai_api_key}",
        "Content-Type": "application/json",
    }

    batch_size = max(1, int(settings.embed_batch_size))
    if batch_size <= 0:
        batch_size = len(texts) or 1

    max_retries = 5

    effective_concurrency = max(max_concurrency, 1)
    client = get_shared_httpx_client(
        "embeddings-openai",
        timeout=httpx.Timeout(60.0, connect=10.0),
        limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
    )

    async def post_chunk(
        chunk: Sequence[str], client: httpx.AsyncClient
    ) -> List[List[float]]:
        payload = {
            "model": model,
            "input": list(chunk),
        }
        if expected_dim and _is_text_embedding_3_model(model):
            payload["dimensions"] = expected_dim
        response = await client.post(url, json=payload, headers=headers)

        if response.status_code != 200:
            error_code = _openai_non_retryable_error_code(response.text or "")
            suffix = f": {error_code}" if error_code else ""
            raise EmbeddingError(f"OpenAI API 오류 {response.status_code}{suffix}")

        try:
            data = response.json()
        except Exception:
            raise EmbeddingError("OpenAI JSON 파싱 실패") from None

        return _extract_indexed_provider_embeddings(data, len(chunk), "OpenAI")

    batches = [
        list(texts[i : i + batch_size]) for i in range(0, len(texts), batch_size)
    ]
    results_map: Dict[int, List[List[float]]] = {}
    semaphore = asyncio.Semaphore(effective_concurrency)

    async def post_with_limit(
        idx: int, chunk: Sequence[str], client: httpx.AsyncClient
    ):
        async with semaphore:
            attempt = 0
            backoff = 1.0
            while True:
                try:
                    chunk_vectors = await post_chunk(chunk, client)
                    results_map[idx] = chunk_vectors
                    break
                except InvalidEmbeddingResponseError:
                    raise
                except (EmbeddingError, httpx.HTTPError) as exc:
                    attempt += 1
                    if _is_non_retryable_openai_error(exc):
                        logger.error(
                            "OpenAI batch %d failed without retry (error_type=%s)",
                            idx,
                            type(exc).__name__,
                        )
                        raise
                    if attempt >= max_retries:
                        logger.error(
                            "OpenAI batch %d failed after %d retries (error_type=%s)",
                            idx,
                            max_retries,
                            type(exc).__name__,
                        )
                        raise
                    sleep_for = backoff + (0.1 * attempt)
                    logger.warning(
                        "OpenAI batch %d retry %d/%d (error_type=%s). %.1fs delay.",
                        idx,
                        attempt,
                        max_retries,
                        type(exc).__name__,
                        sleep_for,
                    )
                    await asyncio.sleep(sleep_for)
                    backoff = min(backoff * 2, 30.0)

    await asyncio.gather(
        *(post_with_limit(i, chunk, client) for i, chunk in enumerate(batches))
    )

    # 순서대로 결과 취합
    results: List[List[float]] = []
    for i in range(len(batches)):
        results.extend(results_map[i])

    if len(results) != len(texts):
        raise EmbeddingError(
            f"OpenAI 응답 수가 입력 수와 일치하지 않습니다. 입력={len(texts)}, 출력={len(results)}"
        )

    return _fit_embedding_dimensions(
        results,
        expected_dim,
        allow_truncate=_is_text_embedding_3_model(model),
    )


async def _embed_openrouter(
    texts: Sequence[str],
    settings: Settings,
    *,
    max_concurrency: int,
) -> List[List[float]]:
    """OpenRouter의 임베딩 API를 사용하여 텍스트를 임베딩합니다."""
    if not settings.openrouter_api_key:
        raise EmbeddingError("OPENROUTER_API_KEY가 설정되어 있지 않습니다.")

    model = (
        settings.openrouter_embed_model
        or settings.embed_model
        or DEFAULT_OPENROUTER_EMBED_MODEL
    )
    expected_dim = int(settings.embed_dim) if settings.embed_dim else None
    base_url = settings.openrouter_base_url.rstrip("/")
    url = f"{base_url}/embeddings"
    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if settings.openrouter_referer:
        headers["HTTP-Referer"] = settings.openrouter_referer
    if settings.openrouter_app_title:
        headers["X-Title"] = settings.openrouter_app_title
    else:
        headers.setdefault("X-Title", "KBO-Embedding")

    batch_size = max(1, int(settings.embed_batch_size))
    if batch_size <= 0:
        batch_size = 100

    max_retries = 6

    batches = [
        list(texts[i : i + batch_size]) for i in range(0, len(texts), batch_size)
    ]
    results_map: Dict[int, List[List[float]]] = {}
    effective_concurrency = max(max_concurrency, 1)
    semaphore = asyncio.Semaphore(effective_concurrency)

    client = get_shared_httpx_client(
        "embeddings-openrouter",
        timeout=httpx.Timeout(60.0, connect=10.0),
        limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
    )

    async def post_chunk(
        chunk: Sequence[str], client: httpx.AsyncClient
    ) -> List[List[float]]:
        payload = {
            "model": model,
            "input": list(chunk),
        }
        if expected_dim and (
            _is_text_embedding_3_model(model) or model == DEFAULT_OPENROUTER_EMBED_MODEL
        ):
            payload["dimensions"] = expected_dim
        response = await client.post(url, json=payload, headers=headers)

        content_type = response.headers.get("content-type", "")
        if response.status_code != 200:
            raise EmbeddingError(f"OpenRouter 오류 {response.status_code}")
        if "application/json" not in content_type:
            raise EmbeddingError(
                f"OpenRouter가 JSON이 아닌 응답을 반환했습니다 (HTTP {response.status_code})."
            )

        try:
            data = response.json()
        except Exception:
            raise EmbeddingError(
                f"OpenRouter JSON 파싱 실패 (HTTP {response.status_code})"
            ) from None

        return _extract_indexed_provider_embeddings(data, len(chunk), "OpenRouter")

    async def post_with_limit(
        idx: int, chunk: Sequence[str], client: httpx.AsyncClient
    ) -> None:
        async with semaphore:
            attempt = 0
            backoff = 1.0
            while True:
                try:
                    results_map[idx] = await post_chunk(chunk, client)
                    break
                except InvalidEmbeddingResponseError:
                    raise
                except (EmbeddingError, httpx.HTTPError) as exc:
                    attempt += 1
                    if attempt >= max_retries:
                        logger.error(
                            "OpenRouter batch %d failed after %d retries (error_type=%s)",
                            idx,
                            max_retries,
                            type(exc).__name__,
                        )
                        raise
                    sleep_for = backoff + (0.1 * attempt)
                    logger.warning(
                        "OpenRouter batch %d retry %d/%d (error_type=%s). %.1fs delay.",
                        idx,
                        attempt,
                        max_retries,
                        type(exc).__name__,
                        sleep_for,
                    )
                    await asyncio.sleep(sleep_for)
                    backoff = min(backoff * 2, 30.0)

    await asyncio.gather(
        *(post_with_limit(i, chunk, client) for i, chunk in enumerate(batches))
    )

    # 순서대로 결과 취합
    results: List[List[float]] = []
    for i in range(len(batches)):
        results.extend(results_map[i])

    return _fit_embedding_dimensions(
        results,
        expected_dim,
        allow_truncate=_is_text_embedding_3_model(model),
    )


async def async_embed_texts(
    texts: Sequence[str],
    settings: Settings,
    max_concurrency: int = 1,
) -> List[List[float]]:
    """설정된 프로바이더에 따라 비동기적으로 텍스트 임베딩을 수행합니다."""
    if not texts:
        return []

    provider = settings.embed_provider
    if provider == "local":
        return await _embed_local(texts, settings)
    if provider == "hf":
        vectors = await _embed_hf(texts, settings, max_concurrency=max_concurrency)
        expected_dim = int(settings.embed_dim) if settings.embed_dim else None
        return _fit_embedding_dimensions(vectors, expected_dim)
    if provider == "gemini":
        return await _embed_gemini(texts, settings, max_concurrency=max_concurrency)
    if provider == "openai":
        return await _embed_openai(texts, settings, max_concurrency=max_concurrency)
    if provider == "openrouter":
        return await _embed_openrouter(texts, settings, max_concurrency=max_concurrency)

    raise EmbeddingError(f"지원되지 않는 프로바이더입니다: {provider}")


async def async_embed_query(
    query: str,
    settings: Settings,
    max_concurrency: int = 1,
) -> List[float]:
    """단일 검색 질의를 임베딩하고, 정규화 키 기준으로 LRU 캐시를 사용합니다."""
    if not query:
        return []
    normalized = _normalize_query(query)
    cache_key = _query_embedding_cache_key(normalized, settings)

    if cache_key is not None:
        cached = await _get_cached_query_embedding(
            cache_key,
            expected_dim=_expected_embedding_dimension(settings),
        )
        if cached is not None:
            logger.debug("[Embeddings] Cache HIT for query (len=%d)", len(query))
            return cached
    else:
        logger.debug("[Embeddings] Query cache bypassed: no stable key secret")

    start_time = time.perf_counter()
    vectors = await async_embed_texts(
        [query], settings, max_concurrency=max_concurrency
    )
    elapsed_ms = (time.perf_counter() - start_time) * 1000
    logger.info(
        "[Embeddings] Query embedding took %.2fms (len=%d)", elapsed_ms, len(query)
    )

    if not vectors:
        return []

    embedding = vectors[0]
    if cache_key is not None:
        await _set_cached_query_embedding(cache_key, embedding, query=query)
    return embedding


async def async_embed_queries_batch(
    queries: Sequence[str],
    settings: Settings,
    max_concurrency: int = 1,
) -> List[List[float]]:
    """여러 쿼리를 배치로 임베딩합니다.

    각 쿼리에 대해 캐시를 먼저 확인하고, 캐시 미스분만 1회 배치 API 호출로 처리합니다.
    결과를 캐시에 등록하여 이후 async_embed_query 호출이 캐시 히트하도록 합니다.
    """
    if not queries:
        return []

    normalized = [_normalize_query(q) for q in queries]
    cache_keys = [
        _query_embedding_cache_key(normalized_query, settings)
        for normalized_query in normalized
    ]
    if any(cache_key is None for cache_key in cache_keys):
        logger.debug("[Embeddings] Batch query cache bypassed: no stable key secret")
        return await async_embed_texts(
            queries, settings, max_concurrency=max_concurrency
        )
    cache_keys = [cache_key for cache_key in cache_keys if cache_key is not None]
    expected_dim = _expected_embedding_dimension(settings)

    cached_results: List[Optional[List[float]]] = list(
        await asyncio.gather(
            *[
                _get_cached_query_embedding(k, expected_dim=expected_dim)
                for k in cache_keys
            ]
        )
    )

    miss_indices = [i for i, c in enumerate(cached_results) if c is None]

    if miss_indices:
        miss_texts = [queries[i] for i in miss_indices]
        start_time = time.perf_counter()
        miss_vectors = await async_embed_texts(
            miss_texts, settings, max_concurrency=max_concurrency
        )
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        logger.info(
            "[Embeddings] Batch query embedding: %d texts in %.2fms",
            len(miss_texts),
            elapsed_ms,
        )
        for list_idx, vec in zip(miss_indices, miss_vectors):
            cached_results[list_idx] = vec
            spawn_background_task(
                _set_cached_query_embedding(
                    cache_keys[list_idx], vec, query=queries[list_idx]
                ),
                label="set_cached_query_embedding",
                log=logger,
                prefix="[Embeddings]",
            )

    return [c if c is not None else [] for c in cached_results]


def embed_texts(
    texts: Sequence[str],
    settings: Settings,
    *,
    max_concurrency: int = 1,
) -> List[List[float]]:
    """`async_embed_texts` 함수의 동기적 래퍼(wrapper)입니다.
    이미 이벤트 루프가 실행 중인 경우(예: Uvicorn), 별도 스레드에서 실행하여 RuntimeError를 방지합니다.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        # 실행 중인 루프가 있으면 별도 스레드에서 실행
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(
                asyncio.run,
                async_embed_texts(texts, settings, max_concurrency=max_concurrency),
            )
            return future.result()
    else:
        # 실행 중인 루프가 없으면 새 루프를 명시적으로 생성하여 실행
        # Python 3.12+ 에서 asyncio.run() 호출 후 루프가 닫힌 상태로 남아
        # 다음 호출 시 "Event loop is closed" 오류가 발생하는 경우를 방지한다.
        # 또한 공유 httpx 클라이언트가 이전 루프에 묶여 있으면 오류가 발생하므로,
        # 루프를 닫기 전에 공유 클라이언트를 먼저 정리한다.
        new_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(new_loop)
        try:
            return new_loop.run_until_complete(
                async_embed_texts(texts, settings, max_concurrency=max_concurrency)
            )
        finally:
            # 공유 httpx 클라이언트를 현재 루프에서 정리하여 다음 루프가 깨끗하게 시작
            from app.core.http_clients import close_shared_httpx_clients

            try:
                new_loop.run_until_complete(close_shared_httpx_clients())
            except Exception:
                pass
            new_loop.close()
            asyncio.set_event_loop(None)


def _estimate_tokens(text: str) -> int:
    """간단한 토큰 수 추정 (4 글자 ≈ 1 토큰)."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def _ensure_token_limit(text: str, max_tokens: int) -> Tuple[str, bool]:
    """텍스트가 최대 토큰 예산을 초과하지 않도록 자릅니다. (잘린 텍스트, 잘림 여부)를 반환합니다."""
    if max_tokens <= 0:
        return text, False
    approx = _estimate_tokens(text)
    if approx <= max_tokens:
        return text, False
    # 대략적인 자르기: 비율에 맞춰 글자 수를 유지합니다.
    target_chars = max_tokens * 4
    trimmed = text[:target_chars]
    return trimmed, True
