from __future__ import annotations

import asyncio

import httpx
import pytest

from app.config import Settings
from app.core.embeddings import (
    EmbeddingError,
    InvalidEmbeddingResponseError,
    _embed_gemini,
    _embed_openai,
    _embed_openrouter,
    _fit_embedding_dimensions,
)


class _FakeResponse:
    def __init__(
        self,
        status_code: int,
        text: str,
        json_data=None,
        headers=None,
    ) -> None:
        self.status_code = status_code
        self.text = text
        self._json_data = json_data
        self.headers = headers or {}

    def json(self):
        if isinstance(self._json_data, Exception):
            raise self._json_data
        return self._json_data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"fake HTTP status {self.status_code}")


class _FakeAsyncClient:
    def __init__(self, responses, counters) -> None:
        self._responses = responses
        self._counters = counters

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def post(self, *args, **kwargs):
        self._counters["post"] += 1
        self._counters.setdefault("payloads", []).append(kwargs.get("json"))
        self._counters.setdefault("calls", []).append(
            {
                "url": args[0] if args else None,
                "params": kwargs.get("params"),
                "headers": kwargs.get("headers"),
            }
        )
        return self._responses.pop(0)


def _make_settings(**overrides) -> Settings:
    values = {
        "EMBED_PROVIDER": "openai",
        "OPENAI_API_KEY": "test-key",
        "OPENAI_EMBED_MODEL": "text-embedding-3-small",
    }
    values.update(overrides)
    return Settings(
        **values,
    )


def _settings_for_provider(provider: str) -> Settings:
    if provider == "gemini":
        return Settings(
            EMBED_PROVIDER="gemini",
            GEMINI_API_KEY="test-key",
            GEMINI_EMBED_MODEL="text-embedding-004",
            GEMINI_RPM=60000,
        )
    if provider == "openrouter":
        return Settings(
            EMBED_PROVIDER="openrouter",
            OPENROUTER_API_KEY="test-key",
            OPENROUTER_EMBED_MODEL="openai/text-embedding-3-small",
        )
    return _make_settings()


def _embed_for_provider(provider: str, settings: Settings):
    embed = {
        "gemini": _embed_gemini,
        "openai": _embed_openai,
        "openrouter": _embed_openrouter,
    }[provider]
    return asyncio.run(embed(["hello"], settings, max_concurrency=1))


def _patch_embedding_provider(monkeypatch, provider: str, response, attempts: int):
    counters = {"post": 0}
    headers = {"content-type": "application/json"} if provider == "openrouter" else {}
    response.headers = headers
    fake_client = _FakeAsyncClient([response] * attempts, counters)
    monkeypatch.setattr(
        "app.core.embeddings.get_shared_httpx_client",
        lambda *args, **kwargs: fake_client,
    )

    async def _fake_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr("app.core.embeddings.asyncio.sleep", _fake_sleep)
    return counters


def test_openai_embed_does_not_retry_insufficient_quota(monkeypatch, caplog) -> None:
    counters = {"post": 0, "sleep": 0}
    sentinel = "PRIVATE_PROVIDER_RESPONSE_216"
    responses = [
        _FakeResponse(
            429,
            '{"error":{"message":"' + sentinel + '","type":"insufficient_quota"}}',
        )
    ]

    fake_client = _FakeAsyncClient(responses, counters)
    monkeypatch.setattr(
        "app.core.embeddings.get_shared_httpx_client",
        lambda *args, **kwargs: fake_client,
    )

    async def _fake_sleep(_seconds: float) -> None:
        counters["sleep"] += 1

    monkeypatch.setattr("app.core.embeddings.asyncio.sleep", _fake_sleep)

    with pytest.raises(EmbeddingError) as raised:
        asyncio.run(_embed_openai(["hello"], _make_settings(), max_concurrency=1))

    assert "insufficient_quota" in str(raised.value)
    assert sentinel not in str(raised.value)
    assert sentinel not in caplog.text
    assert counters["post"] == 1
    assert counters["sleep"] == 0


def test_openai_quota_message_without_error_type_keeps_no_retry_behavior(
    monkeypatch,
) -> None:
    counters = {"post": 0, "sleep": 0}
    fake_client = _FakeAsyncClient(
        [_FakeResponse(429, '{"error":{"message":"You exceeded your current quota"}}')],
        counters,
    )
    monkeypatch.setattr(
        "app.core.embeddings.get_shared_httpx_client",
        lambda *args, **kwargs: fake_client,
    )

    async def _fake_sleep(_seconds: float) -> None:
        counters["sleep"] += 1

    monkeypatch.setattr("app.core.embeddings.asyncio.sleep", _fake_sleep)

    with pytest.raises(EmbeddingError, match="insufficient_quota"):
        asyncio.run(_embed_openai(["hello"], _make_settings(), max_concurrency=1))

    assert counters["post"] == 1
    assert counters["sleep"] == 0


def test_openai_quota_marker_after_legacy_preview_stops_retry(monkeypatch) -> None:
    counters = {"post": 0, "sleep": 0}
    long_error = (
        '{"error":{"message":"' + ("x" * 400) + '","type":"insufficient_quota"}}'
    )
    fake_client = _FakeAsyncClient(
        [
            _FakeResponse(429, long_error),
            _FakeResponse(
                200, "", {"data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}]}
            ),
        ],
        counters,
    )
    monkeypatch.setattr(
        "app.core.embeddings.get_shared_httpx_client",
        lambda *args, **kwargs: fake_client,
    )

    async def _fake_sleep(_seconds: float) -> None:
        counters["sleep"] += 1

    monkeypatch.setattr("app.core.embeddings.asyncio.sleep", _fake_sleep)

    with pytest.raises(EmbeddingError, match="insufficient_quota") as raised:
        asyncio.run(
            _embed_openai(["hello"], _make_settings(EMBED_DIM=3), max_concurrency=1)
        )

    assert long_error not in str(raised.value)
    assert counters["post"] == 1
    assert counters["sleep"] == 0


def test_gemini_embed_does_not_log_provider_response_body(monkeypatch, caplog) -> None:
    sentinel = "PRIVATE_GEMINI_RESPONSE_216"
    counters = {"post": 0}
    fake_client = _FakeAsyncClient(
        [_FakeResponse(502, sentinel)] * 5,
        counters,
    )
    monkeypatch.setattr(
        "app.core.embeddings.get_shared_httpx_client",
        lambda *args, **kwargs: fake_client,
    )

    async def _fake_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr("app.core.embeddings.asyncio.sleep", _fake_sleep)
    settings = Settings(
        EMBED_PROVIDER="gemini",
        GEMINI_API_KEY="test-key",
        GEMINI_EMBED_MODEL="text-embedding-004",
        GEMINI_RPM=60000,
    )

    with pytest.raises(EmbeddingError) as raised:
        asyncio.run(_embed_gemini(["hello"], settings, max_concurrency=1))

    assert sentinel not in str(raised.value)
    assert sentinel not in caplog.text
    assert counters["post"] == 5


def test_openrouter_embed_does_not_log_provider_response_body(
    monkeypatch, caplog
) -> None:
    sentinel = "PRIVATE_OPENROUTER_RESPONSE_216"
    counters = {"post": 0}
    fake_client = _FakeAsyncClient(
        [_FakeResponse(502, sentinel, headers={"content-type": "application/json"})]
        * 6,
        counters,
    )
    monkeypatch.setattr(
        "app.core.embeddings.get_shared_httpx_client",
        lambda *args, **kwargs: fake_client,
    )

    async def _fake_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr("app.core.embeddings.asyncio.sleep", _fake_sleep)
    settings = Settings(
        EMBED_PROVIDER="openrouter",
        OPENROUTER_API_KEY="test-key",
        OPENROUTER_EMBED_MODEL="openai/text-embedding-3-small",
    )

    with pytest.raises(EmbeddingError) as raised:
        asyncio.run(_embed_openrouter(["hello"], settings, max_concurrency=1))

    assert sentinel not in str(raised.value)
    assert sentinel not in caplog.text
    assert counters["post"] == 6


@pytest.mark.parametrize(
    ("provider", "attempts"),
    [("gemini", 5), ("openai", 5), ("openrouter", 6)],
)
def test_provider_transport_error_details_are_not_logged(
    monkeypatch,
    caplog,
    provider: str,
    attempts: int,
) -> None:
    sentinel = f"PRIVATE_{provider.upper()}_TRANSPORT_DETAIL_216"
    request = httpx.Request("POST", "https://provider.example/embeddings")
    failures = [
        httpx.ConnectError(f"transport diagnostic {sentinel}", request=request)
        for _ in range(attempts)
    ]
    counters = {"post": 0}

    class _FailingAsyncClient:
        async def post(self, *args, **kwargs):
            counters["post"] += 1
            raise failures.pop(0)

    monkeypatch.setattr(
        "app.core.embeddings.get_shared_httpx_client",
        lambda *args, **kwargs: _FailingAsyncClient(),
    )

    async def _fake_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr("app.core.embeddings.asyncio.sleep", _fake_sleep)

    with pytest.raises(httpx.ConnectError):
        _embed_for_provider(provider, _settings_for_provider(provider))

    assert sentinel not in caplog.text
    assert "error_type=ConnectError" in caplog.text
    assert counters["post"] == attempts


def test_openai_non_retryable_error_details_are_not_logged(monkeypatch, caplog) -> None:
    sentinel = "PRIVATE_OPENAI_QUOTA_DETAIL_216"
    counters = {"post": 0}

    class _FailingAsyncClient:
        async def post(self, *args, **kwargs):
            counters["post"] += 1
            raise EmbeddingError(f"insufficient_quota {sentinel}")

    monkeypatch.setattr(
        "app.core.embeddings.get_shared_httpx_client",
        lambda *args, **kwargs: _FailingAsyncClient(),
    )

    with pytest.raises(EmbeddingError):
        _embed_for_provider("openai", _make_settings())

    assert sentinel not in caplog.text
    assert "error_type=EmbeddingError" in caplog.text
    assert counters["post"] == 1


@pytest.mark.parametrize(
    ("provider", "attempts"),
    [("gemini", 5), ("openai", 5), ("openrouter", 6)],
)
def test_invalid_provider_json_does_not_retain_response_body(
    monkeypatch,
    caplog,
    provider: str,
    attempts: int,
) -> None:
    sentinel = f"PRIVATE_{provider.upper()}_PARSE_RESPONSE_216"
    response = _FakeResponse(200, sentinel, json_data=ValueError("fake parse error"))
    counters = _patch_embedding_provider(monkeypatch, provider, response, attempts)

    with pytest.raises(EmbeddingError) as raised:
        _embed_for_provider(provider, _settings_for_provider(provider))

    assert sentinel not in str(raised.value)
    assert sentinel not in caplog.text
    assert counters["post"] == attempts


@pytest.mark.parametrize(
    ("provider", "attempts"),
    [("gemini", 5), ("openai", 1), ("openrouter", 1)],
)
def test_provider_payload_without_vectors_is_not_in_error_or_logs(
    monkeypatch,
    caplog,
    provider: str,
    attempts: int,
) -> None:
    sentinel = f"PRIVATE_{provider.upper()}_DATA_RESPONSE_216"
    response = _FakeResponse(200, "", json_data={"diagnostic": sentinel})
    counters = _patch_embedding_provider(monkeypatch, provider, response, attempts)

    with pytest.raises(EmbeddingError) as raised:
        _embed_for_provider(provider, _settings_for_provider(provider))

    assert sentinel not in str(raised.value)
    assert sentinel not in caplog.text
    assert counters["post"] == attempts


@pytest.mark.parametrize("provider", ["gemini", "openai", "openrouter"])
def test_malformed_provider_vector_does_not_expose_value_or_retry(
    monkeypatch,
    caplog,
    provider: str,
) -> None:
    sentinel = f"PRIVATE_{provider.upper()}_VECTOR_216"
    payload = (
        {"embeddings": [{"values": [sentinel]}]}
        if provider == "gemini"
        else {"data": [{"index": 0, "embedding": [sentinel]}]}
    )
    response = _FakeResponse(200, "", json_data=payload)
    counters = _patch_embedding_provider(monkeypatch, provider, response, attempts=1)

    with pytest.raises(EmbeddingError) as raised:
        _embed_for_provider(provider, _settings_for_provider(provider))

    assert sentinel not in str(raised.value)
    assert sentinel not in caplog.text
    assert counters["post"] == 1


def test_openrouter_rejects_incomplete_batch_without_retry(monkeypatch) -> None:
    response = _FakeResponse(
        200,
        "",
        json_data={"data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}]},
    )
    counters = _patch_embedding_provider(
        monkeypatch, "openrouter", response, attempts=1
    )
    settings = Settings(
        EMBED_PROVIDER="openrouter",
        OPENROUTER_API_KEY="test-key",
        OPENROUTER_EMBED_MODEL="openai/text-embedding-3-small",
        EMBED_BATCH_SIZE=2,
        EMBED_DIM=3,
    )

    with pytest.raises(InvalidEmbeddingResponseError, match="응답 수"):
        asyncio.run(_embed_openrouter(["first", "second"], settings, max_concurrency=1))

    assert counters["post"] == 1


@pytest.mark.parametrize("provider", ["openai", "openrouter"])
def test_indexed_provider_embeddings_follow_input_order(
    monkeypatch, provider: str
) -> None:
    first = [0.1, 0.2, 0.3]
    second = [0.4, 0.5, 0.6]
    response = _FakeResponse(
        200,
        "",
        json_data={
            "data": [
                {"index": 1, "embedding": second},
                {"index": 0, "embedding": first},
            ]
        },
    )
    counters = _patch_embedding_provider(monkeypatch, provider, response, attempts=1)
    if provider == "openai":
        settings = Settings(
            EMBED_PROVIDER="openai",
            OPENAI_API_KEY="test-key",
            OPENAI_EMBED_MODEL="text-embedding-3-small",
            EMBED_BATCH_SIZE=2,
            EMBED_DIM=3,
        )
        embed = _embed_openai
    else:
        settings = Settings(
            EMBED_PROVIDER="openrouter",
            OPENROUTER_API_KEY="test-key",
            OPENROUTER_EMBED_MODEL="openai/text-embedding-3-small",
            EMBED_BATCH_SIZE=2,
            EMBED_DIM=3,
        )
        embed = _embed_openrouter

    result = asyncio.run(embed(["first", "second"], settings, max_concurrency=1))

    assert result == [first, second]
    assert counters["post"] == 1


@pytest.mark.parametrize("provider", ["openai", "openrouter"])
@pytest.mark.parametrize(
    "items",
    [
        [{"embedding": [0.1]}],
        [{"index": 1, "embedding": [0.1]}],
        [
            {"index": 0, "embedding": [0.1]},
            {"index": 0, "embedding": [0.2]},
        ],
    ],
)
def test_indexed_provider_embeddings_reject_invalid_indices(
    monkeypatch,
    provider: str,
    items: list[dict],
) -> None:
    response = _FakeResponse(200, "", json_data={"data": items})
    counters = _patch_embedding_provider(monkeypatch, provider, response, attempts=1)

    with pytest.raises(InvalidEmbeddingResponseError, match="인덱스"):
        _embed_for_provider(provider, _settings_for_provider(provider))

    assert counters["post"] == 1


@pytest.mark.parametrize("provider", ["gemini", "openai", "openrouter"])
@pytest.mark.parametrize("non_finite", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_provider_vector_is_rejected_without_retry(
    monkeypatch,
    provider: str,
    non_finite: str,
) -> None:
    settings = _settings_for_provider(provider)
    vector = [0.1] * settings.embed_dim
    vector[0] = non_finite
    payload = (
        {"embeddings": [{"values": vector}]}
        if provider == "gemini"
        else {"data": [{"index": 0, "embedding": vector}]}
    )
    response = _FakeResponse(200, "", json_data=payload)
    counters = _patch_embedding_provider(monkeypatch, provider, response, attempts=1)

    with pytest.raises(InvalidEmbeddingResponseError, match="유한"):
        _embed_for_provider(provider, settings)

    assert counters["post"] == 1


@pytest.mark.parametrize("non_finite", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("expected", [2, None])
def test_dimension_fit_rejects_non_finite_vectors(
    non_finite: float,
    expected: int | None,
) -> None:
    with pytest.raises(InvalidEmbeddingResponseError, match="유한"):
        _fit_embedding_dimensions([[0.1, non_finite]], expected=expected)


def test_gemini_error_payload_is_not_in_error_or_logs(monkeypatch, caplog) -> None:
    sentinel = "PRIVATE_GEMINI_ERROR_DATA_216"
    response = _FakeResponse(200, "", json_data={"error": {"message": sentinel}})
    counters = _patch_embedding_provider(monkeypatch, "gemini", response, 5)

    with pytest.raises(EmbeddingError) as raised:
        _embed_for_provider("gemini", _settings_for_provider("gemini"))

    assert sentinel not in str(raised.value)
    assert sentinel not in caplog.text
    assert counters["post"] == 5


def test_gemini_api_key_is_sent_in_header_not_query(monkeypatch) -> None:
    api_key = "SYNTHETIC_GEMINI_API_KEY"
    response = _FakeResponse(
        200,
        "",
        {"embeddings": [{"values": [0.1, 0.2, 0.3]}]},
    )
    counters = _patch_embedding_provider(monkeypatch, "gemini", response, 1)
    settings = Settings(
        EMBED_PROVIDER="gemini",
        GEMINI_API_KEY=api_key,
        GEMINI_EMBED_MODEL="text-embedding-004",
        GEMINI_RPM=60000,
        EMBED_DIM=3,
    )

    result = _embed_for_provider("gemini", settings)

    assert result == [[0.1, 0.2, 0.3]]
    call = counters["calls"][0]
    assert call["params"] is None
    assert call["headers"]["X-Goog-Api-Key"] == api_key
    assert api_key not in str(call["url"])


def test_openai_embed_retries_transient_429(monkeypatch) -> None:
    counters = {"post": 0, "sleep": 0}
    responses = [
        _FakeResponse(
            429,
            '{"error":{"message":"Rate limit reached","type":"rate_limit_exceeded"}}',
        ),
        _FakeResponse(
            200,
            "",
            {"data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}]},
        ),
    ]

    fake_client = _FakeAsyncClient(responses, counters)
    monkeypatch.setattr(
        "app.core.embeddings.get_shared_httpx_client",
        lambda *args, **kwargs: fake_client,
    )

    async def _fake_sleep(_seconds: float) -> None:
        counters["sleep"] += 1

    monkeypatch.setattr("app.core.embeddings.asyncio.sleep", _fake_sleep)

    result = asyncio.run(
        _embed_openai(["hello"], _make_settings(EMBED_DIM=3), max_concurrency=1)
    )

    assert result == [[0.1, 0.2, 0.3]]
    assert counters["post"] == 2
    assert counters["sleep"] == 1


def test_openai_embed_payload_includes_dimensions(monkeypatch) -> None:
    counters = {"post": 0}
    vector = [0.1] * 256
    responses = [_FakeResponse(200, "", {"data": [{"index": 0, "embedding": vector}]})]
    fake_client = _FakeAsyncClient(responses, counters)
    monkeypatch.setattr(
        "app.core.embeddings.get_shared_httpx_client",
        lambda *args, **kwargs: fake_client,
    )

    result = asyncio.run(
        _embed_openai(["hello"], _make_settings(EMBED_DIM=256), max_concurrency=1)
    )

    assert len(result[0]) == 256
    assert counters["payloads"][0]["dimensions"] == 256


def test_openai_embed_truncates_1536_response_to_256_prefix(monkeypatch) -> None:
    counters = {"post": 0}
    vector = [float(idx) for idx in range(1536)]
    responses = [_FakeResponse(200, "", {"data": [{"index": 0, "embedding": vector}]})]
    fake_client = _FakeAsyncClient(responses, counters)
    monkeypatch.setattr(
        "app.core.embeddings.get_shared_httpx_client",
        lambda *args, **kwargs: fake_client,
    )

    result = asyncio.run(
        _embed_openai(["hello"], _make_settings(EMBED_DIM=256), max_concurrency=1)
    )

    assert result == [vector[:256]]


def test_openai_embed_short_response_dimension_raises(monkeypatch) -> None:
    counters = {"post": 0}
    responses = [
        _FakeResponse(200, "", {"data": [{"index": 0, "embedding": [0.1] * 255}]})
    ]
    fake_client = _FakeAsyncClient(responses, counters)
    monkeypatch.setattr(
        "app.core.embeddings.get_shared_httpx_client",
        lambda *args, **kwargs: fake_client,
    )

    with pytest.raises(EmbeddingError, match="기대값=256"):
        asyncio.run(
            _embed_openai(["hello"], _make_settings(EMBED_DIM=256), max_concurrency=1)
        )


def test_openrouter_embed_payload_includes_dimensions(monkeypatch) -> None:
    counters = {"post": 0}
    vector = [0.1] * 256
    responses = [
        _FakeResponse(
            200,
            "",
            {"data": [{"index": 0, "embedding": vector}]},
            headers={"content-type": "application/json"},
        )
    ]
    fake_client = _FakeAsyncClient(responses, counters)
    monkeypatch.setattr(
        "app.core.embeddings.get_shared_httpx_client",
        lambda *args, **kwargs: fake_client,
    )
    settings = Settings(
        EMBED_PROVIDER="openrouter",
        OPENROUTER_API_KEY="test-key",
        OPENROUTER_EMBED_MODEL="openai/text-embedding-3-small",
        EMBED_DIM=256,
    )

    result = asyncio.run(_embed_openrouter(["hello"], settings, max_concurrency=1))

    assert len(result[0]) == 256
    assert counters["payloads"][0]["dimensions"] == 256
