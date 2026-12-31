import asyncio
import json
import logging
from types import SimpleNamespace

import httpx

import app.deps as deps
from app.config import Settings
from app.deps import (
    _inspect_openrouter_stream_meta,
    clamp_coach_openrouter_max_tokens,
    is_retryable_coach_openrouter_error,
    resolve_coach_openrouter_models,
)


def test_coach_openrouter_default_model_uses_openrouter_free(monkeypatch):
    monkeypatch.delenv("COACH_OPENROUTER_MODEL", raising=False)

    settings = Settings()

    assert settings.coach_openrouter_model == "openrouter/free"


def test_resolve_coach_openrouter_models_skips_blocked_auto():
    models = resolve_coach_openrouter_models(
        "openrouter/auto",
        ["openrouter/free", "openrouter/free"],
    )

    assert models == ["openrouter/free"]


def test_resolve_coach_openrouter_models_uses_free_when_primary_is_blocked():
    models = resolve_coach_openrouter_models("openrouter/auto", [])

    assert models == ["openrouter/free"]


def test_resolve_coach_openrouter_models_uses_free_when_all_candidates_blocked():
    models = resolve_coach_openrouter_models(
        "openrouter/auto",
        ["openrouter/auto"],
    )

    assert models == ["openrouter/free"]


def test_is_retryable_coach_openrouter_error_distinguishes_404():
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    response_404 = httpx.Response(404, request=request)
    response_503 = httpx.Response(503, request=request)

    non_retryable = httpx.HTTPStatusError(
        "not found",
        request=request,
        response=response_404,
    )
    retryable = httpx.HTTPStatusError(
        "server unavailable",
        request=request,
        response=response_503,
    )

    assert is_retryable_coach_openrouter_error(non_retryable) is False
    assert is_retryable_coach_openrouter_error(retryable) is True
    assert (
        is_retryable_coach_openrouter_error(
            httpx.RemoteProtocolError("Server disconnected")
        )
        is True
    )


def test_clamp_coach_openrouter_max_tokens_limits_large_requests():
    assert clamp_coach_openrouter_max_tokens(12000) == 4000
    assert clamp_coach_openrouter_max_tokens(128) == 256


def test_is_retryable_coach_openrouter_error_retries_429():
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    response_429 = httpx.Response(429, request=request)
    rate_limited = httpx.HTTPStatusError(
        "too many requests",
        request=request,
        response=response_429,
    )

    assert is_retryable_coach_openrouter_error(rate_limited) is True


def test_inspect_openrouter_stream_meta_extracts_model_reasoning_and_finish():
    payload = {
        "model": "vendor/free-reasoning:free",
        "choices": [
            {
                "delta": {"reasoning": "thinking step"},
                "finish_reason": "length",
            }
        ],
    }
    assert _inspect_openrouter_stream_meta(payload) == (
        "vendor/free-reasoning:free",
        True,
        "length",
    )
    assert _inspect_openrouter_stream_meta(
        {
            "model": "vendor/free-alt:free",
            "choices": [{"message": {"reasoning_content": "plan"}}],
        }
    ) == ("vendor/free-alt:free", True, None)
    assert _inspect_openrouter_stream_meta(
        {"choices": [{"delta": {"reasoning_details": [{"type": "reasoning.text"}]}}]}
    ) == (None, True, None)
    assert _inspect_openrouter_stream_meta("bad") == (None, False, None)


class _FakeStreamResponse:
    def __init__(self, status_code: int, lines: tuple[str, ...] = ()) -> None:
        self.status_code = status_code
        self._lines = lines

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            request = httpx.Request(
                "POST", "https://provider.invalid/api/v1/chat/completions"
            )
            raise httpx.HTTPStatusError(
                f"http {self.status_code}",
                request=request,
                response=httpx.Response(self.status_code, request=request),
            )

    async def aiter_lines(self):
        for line in self._lines:
            yield line


class _FakeStreamContext:
    def __init__(self, response: _FakeStreamResponse) -> None:
        self._response = response

    async def __aenter__(self) -> _FakeStreamResponse:
        return self._response

    async def __aexit__(self, *_args) -> bool:
        return False


class _RecordingStreamClient:
    def __init__(self, responses: list[_FakeStreamResponse]) -> None:
        self._responses = list(responses)
        self.payloads: list[dict] = []

    def stream(self, _method: str, _url: str, json=None, **_kwargs):
        self.payloads.append(dict(json or {}))
        return _FakeStreamContext(self._responses.pop(0))


def _patch_coach_stream(monkeypatch, client: _RecordingStreamClient):
    settings = SimpleNamespace(
        openrouter_api_key="synthetic-key",
        openrouter_base_url="https://provider.invalid/api/v1",
        openrouter_referer="",
        openrouter_app_title="",
        openrouter_model="openrouter/free",
        coach_openrouter_model="openrouter/free",
        coach_openrouter_fallback_models=[],
        coach_openrouter_disable_reasoning=True,
    )
    monkeypatch.setattr(deps, "get_settings", lambda: settings)
    monkeypatch.setattr(
        deps, "get_shared_httpx_client", lambda *_args, **_kwargs: client
    )
    return deps.get_coach_llm_generator()


def test_coach_openrouter_strips_reasoning_once_on_400(monkeypatch, caplog):
    ok_line = "data: " + json.dumps(
        {
            "model": "vendor/free-nonreasoning:free",
            "choices": [{"delta": {"content": "hello"}}],
        }
    )
    client = _RecordingStreamClient(
        [
            _FakeStreamResponse(400),
            _FakeStreamResponse(200, lines=(ok_line, "data: [DONE]")),
        ]
    )
    llm = _patch_coach_stream(monkeypatch, client)

    async def collect() -> list[str]:
        return [
            chunk
            async for chunk in llm(
                [{"role": "user", "content": "hi"}],
                max_tokens=2500,
                empty_chunk_retry_limit=0,
                request_timeout_seconds=10,
            )
        ]

    with caplog.at_level(logging.INFO, logger="CoachLLM"):
        chunks = asyncio.run(collect())

    assert chunks == ["hello"]
    assert len(client.payloads) == 2
    assert client.payloads[0]["reasoning"] == {"enabled": False}
    assert "reasoning" not in client.payloads[1]
    assert "retrying without reasoning parameter" in caplog.text


def test_coach_openrouter_retries_reasoning_only_stream_with_bumped_tokens(
    monkeypatch, caplog
):
    reasoning_only_line = "data: " + json.dumps(
        {
            "model": "vendor/free-thinker:free",
            "choices": [
                {"delta": {"reasoning": "long thought"}, "finish_reason": "length"}
            ],
        }
    )
    content_line = "data: " + json.dumps(
        {
            "model": "vendor/free-thinker:free",
            "choices": [{"delta": {"content": "ok"}}],
        }
    )
    client = _RecordingStreamClient(
        [
            _FakeStreamResponse(200, lines=(reasoning_only_line, "data: [DONE]")),
            _FakeStreamResponse(200, lines=(content_line, "data: [DONE]")),
        ]
    )
    llm = _patch_coach_stream(monkeypatch, client)

    async def fast_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(deps.asyncio, "sleep", fast_sleep)

    async def collect() -> list[str]:
        return [
            chunk
            async for chunk in llm(
                [{"role": "user", "content": "hi"}],
                max_tokens=2500,
                empty_chunk_retry_limit=1,
                request_timeout_seconds=10,
            )
        ]

    with caplog.at_level(logging.INFO, logger="CoachLLM"):
        chunks = asyncio.run(collect())

    assert chunks == ["ok"]
    assert client.payloads[0]["max_tokens"] == 2500
    assert client.payloads[1]["max_tokens"] == 4000
    assert "reason=reasoning_only_stream" in caplog.text
    assert "resolved_model=vendor/free-thinker:free" in caplog.text
    assert "reasoning_chunks=1" in caplog.text


def test_deps_reexports_coach_openrouter_adapter_symbols():
    from app.coach import openrouter_adapter

    for name in (
        "COACH_OPENROUTER_BLOCKED_MODELS",
        "COACH_OPENROUTER_RETRY_LIMIT",
        "COACH_OPENROUTER_RETRY_BACKOFF_SECONDS",
        "COACH_OPENROUTER_MAX_RETRY_BACKOFF_SECONDS",
        "COACH_OPENROUTER_MAX_TOKENS",
        "_extract_text_from_openrouter_content",
        "_parse_openrouter_stream_delta",
        "_has_non_empty_reasoning_field",
        "_inspect_openrouter_stream_meta",
        "resolve_coach_openrouter_models",
        "is_retryable_coach_openrouter_error",
        "clamp_coach_openrouter_max_tokens",
    ):
        assert getattr(deps, name) is getattr(openrouter_adapter, name)


def test_coach_openrouter_adapter_reuses_constant_httpx_pool_key(monkeypatch):
    ok_line = "data: " + json.dumps(
        {
            "model": "vendor/free-nonreasoning:free",
            "choices": [{"delta": {"content": "ok"}}],
        }
    )
    recorded_client_keys: list[str] = []
    recorded_stream_timeouts: list[float | None] = []

    class _TimeoutRecordingClient(_RecordingStreamClient):
        def stream(self, method: str, url: str, json=None, **kwargs):
            recorded_stream_timeouts.append(kwargs.get("timeout"))
            return super().stream(method, url, json=json, **kwargs)

    client = _TimeoutRecordingClient(
        [
            _FakeStreamResponse(200, lines=(ok_line, "data: [DONE]")),
            _FakeStreamResponse(200, lines=(ok_line, "data: [DONE]")),
        ]
    )
    settings = SimpleNamespace(
        openrouter_api_key="synthetic-key",
        openrouter_base_url="https://provider.invalid/api/v1",
        openrouter_referer="",
        openrouter_app_title="",
        openrouter_model="openrouter/free",
        coach_openrouter_model="openrouter/free",
        coach_openrouter_fallback_models=[],
        coach_openrouter_disable_reasoning=True,
    )
    monkeypatch.setattr(deps, "get_settings", lambda: settings)

    def fake_get_client(name: str, **_kwargs):
        recorded_client_keys.append(name)
        return client

    monkeypatch.setattr(deps, "get_shared_httpx_client", fake_get_client)
    llm = deps.get_coach_llm_generator()

    async def run_calls() -> list[list[str]]:
        first = [
            chunk
            async for chunk in llm(
                [{"role": "user", "content": "first"}],
                max_tokens=512,
                empty_chunk_retry_limit=0,
                request_timeout_seconds=12.5,
            )
        ]
        second = [
            chunk
            async for chunk in llm(
                [{"role": "user", "content": "second"}],
                max_tokens=512,
                empty_chunk_retry_limit=0,
                request_timeout_seconds=37.0,
            )
        ]
        return [first, second]

    assert asyncio.run(run_calls()) == [["ok"], ["ok"]]
    assert recorded_client_keys == ["openrouter", "openrouter"]
    assert recorded_stream_timeouts == [12.5, 37.0]


def test_deps_get_coach_llm_generator_preserves_monkeypatch_seams(monkeypatch):
    ok_line = "data: " + json.dumps(
        {
            "model": "custom/model",
            "choices": [{"delta": {"content": "patched"}}],
        }
    )
    client = _RecordingStreamClient(
        [_FakeStreamResponse(200, lines=(ok_line, "data: [DONE]"))]
    )
    llm = _patch_coach_stream(monkeypatch, client)

    monkeypatch.setattr(
        deps, "resolve_coach_openrouter_models", lambda _p, _f: ["custom/model"]
    )
    monkeypatch.setattr(deps, "clamp_coach_openrouter_max_tokens", lambda _v: 777)

    async def collect() -> list[str]:
        return [
            chunk
            async for chunk in llm(
                [{"role": "user", "content": "hi"}],
                max_tokens=100,
                empty_chunk_retry_limit=0,
                request_timeout_seconds=15,
            )
        ]

    assert asyncio.run(collect()) == ["patched"]
    assert client.payloads[0]["model"] == "custom/model"
    assert client.payloads[0]["max_tokens"] == 777
