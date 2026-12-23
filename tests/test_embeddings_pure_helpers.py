"""app.core.embeddings 순수 헬퍼 함수 단위 테스트.

_is_non_retryable_openai_error, _normalize_query, _embed_signature,
_ensure_dimension, _estimate_tokens, _ensure_token_limit 를
DB/LLM/네트워크 없이 검증한다.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from app.core.embeddings import (
    EmbeddingError,
    _embed_signature,
    _ensure_dimension,
    _ensure_token_limit,
    _estimate_tokens,
    _fit_embedding_dimensions,
    _is_non_retryable_openai_error,
    _is_text_embedding_3_model,
    _normalize_query,
)


class _EmbeddingResponse:
    status_code = 200
    headers = {"content-type": "application/json"}

    def __init__(self, dimension: int) -> None:
        self._dimension = dimension

    def json(self):
        return {"data": [{"index": 0, "embedding": [0.0] * self._dimension}]}

    @property
    def text(self) -> str:
        return ""


class _EmbeddingClient:
    def __init__(self) -> None:
        self.payload = None

    async def post(self, url, *, json, headers):
        self.payload = json
        return _EmbeddingResponse(1536)


# ── helpers ──────────────────────────────────────────────────────────────────


def _settings(**kwargs) -> SimpleNamespace:
    defaults = {
        "embed_provider": "openai",
        "embed_dim": 1536,
        "embed_model": None,
        "openai_embed_model": None,
        "openrouter_embed_model": None,
        "gemini_embed_model": None,
        "hf_embed_model": None,
    }
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


# ── TestIsNonRetryableOpenaiError ─────────────────────────────────────────────


class TestIsNonRetryableOpenaiError:
    def test_insufficient_quota_returns_true(self):
        assert (
            _is_non_retryable_openai_error(EmbeddingError("insufficient_quota")) is True
        )

    def test_exceeded_quota_returns_true(self):
        assert (
            _is_non_retryable_openai_error(
                EmbeddingError("exceeded your current quota for the month")
            )
            is True
        )

    def test_network_error_returns_false(self):
        assert _is_non_retryable_openai_error(EmbeddingError("network error")) is False

    def test_non_embedding_error_returns_false(self):
        assert _is_non_retryable_openai_error(ValueError("insufficient_quota")) is False

    def test_empty_message_returns_false(self):
        assert _is_non_retryable_openai_error(EmbeddingError("")) is False

    def test_generic_exception_returns_false(self):
        assert _is_non_retryable_openai_error(Exception("insufficient_quota")) is False


# ── TestNormalizeQuery ────────────────────────────────────────────────────────


class TestNormalizeQuery:
    def test_empty_string_returns_empty(self):
        assert _normalize_query("") == ""

    def test_none_returns_empty(self):
        assert _normalize_query(None) == ""

    def test_multiple_spaces_collapsed(self):
        assert _normalize_query("hello   world") == "hello world"

    def test_leading_trailing_stripped_and_casefolded(self):
        assert _normalize_query("  KIA  ") == "kia"

    def test_casefold_applied(self):
        assert _normalize_query("KBO League") == "kbo league"

    def test_tab_normalized_to_space(self):
        assert _normalize_query("김도영\t타율") == "김도영 타율"

    def test_mixed_whitespace_collapsed(self):
        assert _normalize_query("A \t B \n C") == "a b c"


# ── TestEmbedSignature ────────────────────────────────────────────────────────


class TestEmbedSignature:
    def test_openai_default_model(self):
        s = _settings(embed_provider="openai")
        assert _embed_signature(s) == "openai:text-embedding-3-small:1536"

    def test_openai_explicit_model(self):
        s = _settings(embed_provider="openai", openai_embed_model="ada-002")
        assert _embed_signature(s) == "openai:ada-002:1536"

    def test_openrouter_default_model(self):
        s = _settings(embed_provider="openrouter")
        assert _embed_signature(s) == "openrouter:perplexity/pplx-embed-v1-4b:1536"

    def test_gemini_empty_model(self):
        result = _embed_signature(_settings(embed_provider="gemini"))
        assert result.startswith("gemini:")
        assert result.endswith(":1536")

    def test_hf_includes_dim_in_signature(self):
        # Dimension is part of the cache key for hf/local as well (see 64b0498).
        s = _settings(embed_provider="hf", embed_model="BAAI/bge-m3")
        assert _embed_signature(s) == "hf:BAAI/bge-m3:1536"

    def test_local_returns_versioned_signature(self):
        assert (
            _embed_signature(_settings(embed_provider="local"))
            == "local:sha256-v1:1536"
        )

    def test_unknown_provider_uses_generic_format(self):
        s = _settings(embed_provider="custom", embed_model="mymodel")
        result = _embed_signature(s)
        assert result == "custom:mymodel:1536"


@pytest.mark.asyncio
async def test_openrouter_perplexity_requests_schema_dimension(monkeypatch):
    import app.core.embeddings as embeddings

    client = _EmbeddingClient()
    monkeypatch.setattr(
        embeddings,
        "get_shared_httpx_client",
        lambda *args, **kwargs: client,
    )
    settings = SimpleNamespace(
        openrouter_api_key="test-key",
        openrouter_embed_model="perplexity/pplx-embed-v1-4b",
        embed_model=None,
        embed_dim=1536,
        openrouter_base_url="https://openrouter.ai/api/v1",
        openrouter_referer=None,
        openrouter_app_title=None,
        embed_batch_size=32,
    )

    vectors = await embeddings._embed_openrouter(
        ["KBO 임베딩 차원 검증"], settings, max_concurrency=1
    )

    assert len(vectors) == 1
    assert len(vectors[0]) == 1536
    assert client.payload["dimensions"] == 1536


# ── TestEnsureDimension ───────────────────────────────────────────────────────


class TestEnsureDimension:
    def test_empty_vectors_no_op(self):
        _ensure_dimension([], 128)  # must not raise

    def test_none_expected_no_op(self):
        _ensure_dimension([[0.1, 0.2]], None)  # must not raise

    def test_matching_dims_no_warning(self, caplog):
        with caplog.at_level(logging.WARNING, logger="app.core.embeddings"):
            _ensure_dimension([[0.1, 0.2], [0.3, 0.4]], 2)
        assert not caplog.records

    def test_mismatched_dim_logs_warning(self, caplog):
        with caplog.at_level(logging.WARNING, logger="app.core.embeddings"):
            _ensure_dimension([[0.1, 0.2, 0.3], [0.4, 0.5]], 3)
        assert any(record.levelno == logging.WARNING for record in caplog.records)


class TestFitEmbeddingDimensions:
    def test_exact_dimension_is_preserved(self):
        vectors = [[0.1, 0.2]]
        assert _fit_embedding_dimensions(vectors, 2) == vectors

    def test_matryoshka_truncates_longer_vector(self):
        vector = [float(idx) for idx in range(1536)]
        result = _fit_embedding_dimensions([vector], 256, allow_truncate=True)
        assert len(result[0]) == 256
        assert result[0] == vector[:256]

    def test_shorter_vector_raises(self):
        with pytest.raises(EmbeddingError, match="기대값=256"):
            _fit_embedding_dimensions([[0.1, 0.2]], 256, allow_truncate=True)

    def test_non_matryoshka_mismatch_raises(self):
        with pytest.raises(EmbeddingError, match="실제값=\\[3\\]"):
            _fit_embedding_dimensions([[0.1, 0.2, 0.3]], 2)


class TestEmbeddingModelHelpers:
    def test_openai_text_embedding_3_supported(self):
        assert _is_text_embedding_3_model("text-embedding-3-small") is True

    def test_openrouter_text_embedding_3_supported(self):
        assert _is_text_embedding_3_model("openai/text-embedding-3-small") is True

    def test_non_matryoshka_model_not_supported(self):
        assert _is_text_embedding_3_model("text-embedding-ada-002") is False


# ── TestEstimateTokens ────────────────────────────────────────────────────────


class TestEstimateTokens:
    def test_empty_string_returns_zero(self):
        assert _estimate_tokens("") == 0

    def test_none_returns_zero(self):
        assert _estimate_tokens(None) == 0

    def test_four_chars_is_one_token(self):
        assert _estimate_tokens("aaaa") == 1

    def test_four_hundred_chars_is_hundred_tokens(self):
        assert _estimate_tokens("a" * 400) == 100

    def test_minimum_is_one_for_nonempty(self):
        assert _estimate_tokens("a") == 1  # max(1, 1//4) == max(1, 0) == 1


# ── TestEnsureTokenLimit ──────────────────────────────────────────────────────


class TestEnsureTokenLimit:
    def test_zero_max_tokens_no_trim(self):
        text = "hello world"
        result, trimmed = _ensure_token_limit(text, 0)
        assert result == text
        assert trimmed is False

    def test_negative_max_tokens_no_trim(self):
        text = "hello"
        result, trimmed = _ensure_token_limit(text, -1)
        assert result == text
        assert trimmed is False

    def test_short_text_within_budget_no_trim(self):
        text = "a" * 4  # 1 token
        result, trimmed = _ensure_token_limit(text, 10)
        assert result == text
        assert trimmed is False

    def test_long_text_trimmed(self):
        text = "a" * 400  # 100 tokens
        result, trimmed = _ensure_token_limit(text, 10)
        assert trimmed is True
        assert len(result) == 10 * 4

    def test_exact_boundary_not_trimmed(self):
        text = "a" * 40  # 10 tokens exactly
        result, trimmed = _ensure_token_limit(text, 10)
        assert result == text
        assert trimmed is False
