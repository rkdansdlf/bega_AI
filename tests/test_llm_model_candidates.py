from __future__ import annotations

import asyncio
import json
import logging
import sys
import warnings
from types import ModuleType, SimpleNamespace
from typing import Any

import httpx
import pytest

from app.agents import runtime_factory
from app.agents.runtime_factory import (
    build_baseball_llm_generator,
    resolve_openrouter_model_candidates,
)


def _install_fake_google_genai_sdk(
    monkeypatch,
    chunks: list[str],
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    fake_genai = ModuleType("google.genai")
    fake_types = ModuleType("google.genai.types")

    class _Part:
        @staticmethod
        def from_text(*, text: str):
            return {"text": text}

    class _Content:
        def __init__(self, *, role: str, parts: list[Any]) -> None:
            self.role = role
            self.parts = parts

    class _Config:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)

    class _Models:
        async def generate_content_stream(self, **kwargs: Any):
            calls.append(dict(kwargs))

            async def _response():
                for text in chunks:
                    yield SimpleNamespace(text=text)

            return _response()

    class _AsyncClient:
        def __init__(self) -> None:
            self.models = _Models()

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback) -> bool:
            return False

    class _Client:
        def __init__(self, *, api_key: str) -> None:
            calls.append({"api_key": api_key})
            self.aio = _AsyncClient()

        def close(self) -> None:
            calls.append({"closed": True})

    fake_genai.Client = _Client
    fake_types.Part = _Part
    fake_types.Content = _Content
    fake_types.GenerateContentConfig = _Config

    google_module = sys.modules.get("google") or ModuleType("google")
    monkeypatch.setitem(sys.modules, "google", google_module)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)
    monkeypatch.setattr(google_module, "genai", fake_genai, raising=False)

    deprecated = ModuleType("google.generativeai")
    deprecated.configure = lambda **_kwargs: None

    def _deprecated_model(*_args: Any, **_kwargs: Any):
        raise AssertionError("deprecated google.generativeai SDK was used")

    deprecated.GenerativeModel = _deprecated_model
    monkeypatch.setitem(sys.modules, "google.generativeai", deprecated)
    monkeypatch.setattr(google_module, "generativeai", deprecated, raising=False)
    return calls


@pytest.mark.asyncio
async def test_gemini_generator_uses_google_genai_async_stream(monkeypatch) -> None:
    calls = _install_fake_google_genai_sdk(monkeypatch, ["new ", "sdk"])
    generator = build_baseball_llm_generator(
        SimpleNamespace(
            llm_provider="gemini",
            gemini_api_key="test-key",
            gemini_model="gemini-2.0-flash",
            max_output_tokens=512,
        )
    )

    chunks = [
        chunk
        async for chunk in generator(
            [
                {"role": "system", "content": "Answer briefly."},
                {"role": "user", "content": "hello"},
            ]
        )
    ]

    assert chunks == ["new ", "sdk"]
    assert calls[0] == {"api_key": "test-key"}
    request = calls[1]
    assert request["model"] == "gemini-2.0-flash"
    assert request["config"].system_instruction == "Answer briefly."
    assert calls[-1] == {"closed": True}


def test_openrouter_model_candidates_include_gpt_oss_fallback() -> None:
    assert resolve_openrouter_model_candidates(
        "openrouter/free",
        ["openai/gpt-oss-120b"],
    ) == ["openrouter/free", "openai/gpt-oss-120b"]


def test_openrouter_model_candidates_skip_blocked_auto_and_dedupe() -> None:
    assert resolve_openrouter_model_candidates(
        "openrouter/auto",
        ["openai/gpt-oss-120b", "openai/gpt-oss-120b"],
    ) == ["openai/gpt-oss-120b"]


@pytest.mark.asyncio
async def test_openrouter_generator_uses_model_override_without_fallback(
    monkeypatch,
) -> None:
    attempted_models: list[str] = []
    observations: list[dict[str, object]] = []

    def observe(**payload: object) -> None:
        observations.append(dict(payload))

    class _FakeResponse:
        status_code = 200

        async def aread(self) -> bytes:
            return b""

        def raise_for_status(self) -> None:
            return None

        async def aiter_lines(self):
            yield "data: " + json.dumps(
                {"choices": [{"delta": {"content": "override response"}}]}
            )
            yield "data: [DONE]"

    class _FakeStreamContext:
        async def __aenter__(self) -> _FakeResponse:
            return _FakeResponse()

        async def __aexit__(self, exc_type, exc, traceback) -> bool:
            return False

    class _FakeClient:
        def stream(self, method: str, url: str, **kwargs: Any) -> _FakeStreamContext:
            attempted_models.append(kwargs["json"]["model"])
            return _FakeStreamContext()

    monkeypatch.setattr(
        runtime_factory,
        "get_shared_httpx_client",
        lambda *args, **kwargs: _FakeClient(),
    )
    generator = build_baseball_llm_generator(
        SimpleNamespace(
            llm_provider="openrouter",
            openrouter_api_key="test-key",
            openrouter_base_url="https://openrouter.example/api/v1",
            openrouter_referer="",
            openrouter_app_title="",
            openrouter_model="primary/free",
            openrouter_fallback_models=["openai/gpt-oss-120b"],
            max_output_tokens=512,
            chat_openrouter_empty_chunk_retries=0,
            chat_openrouter_empty_chunk_backoff_ms=50,
        )
    )

    chunks = [
        chunk
        async for chunk in generator(
            [{"role": "user", "content": "hello"}],
            model_override="openrouter/cheap-planner",
            usage_observer=observe,
        )
    ]

    assert attempted_models == ["openrouter/cheap-planner"]
    assert chunks == ["override response"]
    assert observations == [
        {
            "provider": "openrouter",
            "model": "openrouter/cheap-planner",
            "messages": [{"role": "user", "content": "hello"}],
            "output_text": "override response",
            "outcome": "success",
        }
    ]


@pytest.mark.asyncio
async def test_openrouter_empty_choices_retry_reports_each_attempt(monkeypatch) -> None:
    attempted_models: list[str] = []
    observations: list[dict[str, object]] = []

    class _FakeResponse:
        status_code = 200

        async def aread(self) -> bytes:
            return b""

        def raise_for_status(self) -> None:
            return None

        async def aiter_lines(self):
            if len(attempted_models) == 1:
                yield "data: " + json.dumps({"choices": []})
            else:
                yield "data: " + json.dumps(
                    {"choices": [{"delta": {"content": "retried response"}}]}
                )
            yield "data: [DONE]"

    class _FakeStreamContext:
        async def __aenter__(self) -> _FakeResponse:
            return _FakeResponse()

        async def __aexit__(self, exc_type, exc, traceback) -> bool:
            return False

    class _FakeClient:
        def stream(self, method: str, url: str, **kwargs: Any) -> _FakeStreamContext:
            attempted_models.append(kwargs["json"]["model"])
            return _FakeStreamContext()

    monkeypatch.setattr(
        runtime_factory,
        "get_shared_httpx_client",
        lambda *args, **kwargs: _FakeClient(),
    )
    generator = build_baseball_llm_generator(
        SimpleNamespace(
            llm_provider="openrouter",
            openrouter_api_key="test-key",
            openrouter_base_url="https://openrouter.example/api/v1",
            openrouter_referer="",
            openrouter_app_title="",
            openrouter_model="primary/free",
            openrouter_fallback_models=[],
            max_output_tokens=512,
            chat_openrouter_empty_chunk_retries=1,
            chat_openrouter_empty_chunk_backoff_ms=50,
        )
    )

    def observe(**payload: object) -> None:
        observations.append(dict(payload))

    chunks = [
        chunk
        async for chunk in generator(
            [{"role": "user", "content": "hello"}],
            usage_observer=observe,
        )
    ]

    assert attempted_models == ["primary/free", "primary/free"]
    assert chunks == ["retried response"]
    assert observations == [
        {
            "provider": "openrouter",
            "model": "primary/free",
            "messages": [{"role": "user", "content": "hello"}],
            "output_text": "",
            "outcome": "failed",
        },
        {
            "provider": "openrouter",
            "model": "primary/free",
            "messages": [{"role": "user", "content": "hello"}],
            "output_text": "retried response",
            "outcome": "success",
        },
    ]


@pytest.mark.asyncio
async def test_gemini_generator_reports_generation_attempt(monkeypatch) -> None:
    observations: list[dict[str, object]] = []
    _install_fake_google_genai_sdk(monkeypatch, ["gemini ", "response"])
    generator = build_baseball_llm_generator(
        SimpleNamespace(
            llm_provider="gemini",
            gemini_api_key="test-key",
            gemini_model="gemini-2.0-flash",
            max_output_tokens=512,
        )
    )

    chunks = [
        chunk
        async for chunk in generator(
            [{"role": "user", "content": "hello"}],
            usage_observer=lambda **payload: observations.append(dict(payload)),
        )
    ]

    assert chunks == ["gemini ", "response"]
    assert observations == [
        {
            "provider": "gemini",
            "model": "gemini-2.0-flash",
            "messages": [{"role": "user", "content": "hello"}],
            "output_text": "gemini response",
            "outcome": "success",
        }
    ]


@pytest.mark.asyncio
async def test_openrouter_429_falls_back_to_gpt_oss(monkeypatch) -> None:
    attempted_models: list[str] = []
    fallback_reasons: list[dict[str, str]] = []
    observations: list[dict[str, object]] = []

    class _FakeFallbackCounter:
        def labels(self, **labels: str) -> "_FakeFallbackCounter":
            fallback_reasons.append(labels)
            return self

        def inc(self) -> None:
            return None

    class _FakeResponse:
        def __init__(
            self,
            *,
            status_code: int,
            body: bytes = b"",
            lines: list[str] | None = None,
        ) -> None:
            self.status_code = status_code
            self._body = body
            self._lines = lines or []
            self.request = httpx.Request(
                "POST", "https://openrouter.example/chat/completions"
            )

        async def aread(self) -> bytes:
            return self._body

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                response = httpx.Response(
                    self.status_code,
                    content=self._body,
                    request=self.request,
                )
                raise httpx.HTTPStatusError(
                    f"HTTP {self.status_code}",
                    request=self.request,
                    response=response,
                )

        async def aiter_lines(self):
            for line in self._lines:
                yield line

    class _FakeStreamContext:
        def __init__(self, response: _FakeResponse) -> None:
            self._response = response

        async def __aenter__(self) -> _FakeResponse:
            return self._response

        async def __aexit__(self, exc_type, exc, traceback) -> bool:
            return False

    class _FakeClient:
        def stream(self, method: str, url: str, **kwargs: Any) -> _FakeStreamContext:
            payload = kwargs["json"]
            attempted_models.append(payload["model"])

            if payload["model"] == "primary/free":
                return _FakeStreamContext(
                    _FakeResponse(
                        status_code=429,
                        body=b'{"error":{"message":"daily limit exceeded"}}',
                    )
                )

            return _FakeStreamContext(
                _FakeResponse(
                    status_code=200,
                    lines=[
                        "data: "
                        + json.dumps(
                            {"choices": [{"delta": {"content": "fallback response"}}]}
                        ),
                        "data: [DONE]",
                    ],
                )
            )

    monkeypatch.setattr(
        runtime_factory,
        "get_shared_httpx_client",
        lambda *args, **kwargs: _FakeClient(),
    )
    monkeypatch.setattr(
        runtime_factory,
        "AI_LLM_FALLBACK_TOTAL",
        _FakeFallbackCounter(),
    )
    generator = build_baseball_llm_generator(
        SimpleNamespace(
            llm_provider="openrouter",
            openrouter_api_key="test-key",
            openrouter_base_url="https://openrouter.example/api/v1",
            openrouter_referer="",
            openrouter_app_title="",
            openrouter_model="primary/free",
            openrouter_fallback_models=["openai/gpt-oss-120b"],
            max_output_tokens=512,
            chat_openrouter_empty_chunk_retries=0,
            chat_openrouter_empty_chunk_backoff_ms=50,
        )
    )

    def failing_observer(**payload: object) -> None:
        observations.append(dict(payload))
        raise RuntimeError("observer failure")

    chunks = [
        chunk
        async for chunk in generator(
            [{"role": "user", "content": "hello"}],
            usage_observer=failing_observer,
        )
    ]

    assert attempted_models == ["primary/free", "openai/gpt-oss-120b"]
    assert fallback_reasons == [{"provider": "openrouter", "reason": "http_status_429"}]
    assert chunks == ["fallback response"]
    assert observations == [
        {
            "provider": "openrouter",
            "model": "primary/free",
            "messages": [{"role": "user", "content": "hello"}],
            "output_text": "",
            "outcome": "failed",
        },
        {
            "provider": "openrouter",
            "model": "openai/gpt-oss-120b",
            "messages": [{"role": "user", "content": "hello"}],
            "output_text": "fallback response",
            "outcome": "success",
        },
    ]


@pytest.mark.asyncio
async def test_openrouter_429_fallback_failure_raises_last_model_error(
    monkeypatch, caplog
) -> None:
    attempted_models: list[str] = []
    fallback_reasons: list[dict[str, str]] = []
    sentinel = "SYNTHETIC-OPENROUTER-4XX-BODY-7c4"

    class _FakeFallbackCounter:
        def labels(self, **labels: str) -> "_FakeFallbackCounter":
            fallback_reasons.append(labels)
            return self

        def inc(self) -> None:
            return None

    class _FakeResponse:
        def __init__(self, *, status_code: int, body: bytes) -> None:
            self.status_code = status_code
            self._body = body
            self.request = httpx.Request(
                "POST", "https://openrouter.example/chat/completions"
            )

        async def aread(self) -> bytes:
            return self._body

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                response = httpx.Response(
                    self.status_code,
                    content=self._body,
                    request=self.request,
                )
                raise httpx.HTTPStatusError(
                    f"HTTP {self.status_code}",
                    request=self.request,
                    response=response,
                )

        async def aiter_lines(self):
            for line in ():
                yield line

    class _FakeStreamContext:
        def __init__(self, response: _FakeResponse) -> None:
            self._response = response

        async def __aenter__(self) -> _FakeResponse:
            return self._response

        async def __aexit__(self, exc_type, exc, traceback) -> bool:
            return False

    class _FakeClient:
        def stream(self, method: str, url: str, **kwargs: Any) -> _FakeStreamContext:
            payload = kwargs["json"]
            attempted_models.append(payload["model"])

            if payload["model"] == "primary/free":
                return _FakeStreamContext(
                    _FakeResponse(
                        status_code=429,
                        body=b'{"error":{"message":"daily limit exceeded"}}',
                    )
                )

            return _FakeStreamContext(
                _FakeResponse(
                    status_code=401,
                    body=(
                        '{"error":{"message":"fallback unauthorized ' + sentinel + '"}}'
                    ).encode(),
                )
            )

    monkeypatch.setattr(
        runtime_factory,
        "get_shared_httpx_client",
        lambda *args, **kwargs: _FakeClient(),
    )
    monkeypatch.setattr(
        runtime_factory,
        "AI_LLM_FALLBACK_TOTAL",
        _FakeFallbackCounter(),
    )
    generator = build_baseball_llm_generator(
        SimpleNamespace(
            llm_provider="openrouter",
            openrouter_api_key="test-key",
            openrouter_base_url="https://openrouter.example/api/v1",
            openrouter_referer="",
            openrouter_app_title="",
            openrouter_model="primary/free",
            openrouter_fallback_models=["openai/gpt-oss-120b"],
            max_output_tokens=512,
            chat_openrouter_empty_chunk_retries=0,
            chat_openrouter_empty_chunk_backoff_ms=50,
        )
    )

    def failing_observer(**payload: object) -> None:
        raise RuntimeError("observer failure")

    with caplog.at_level(logging.INFO, logger="BaseballAgent"):
        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            _ = [
                chunk
                async for chunk in generator(
                    [{"role": "user", "content": "hello"}],
                    usage_observer=failing_observer,
                )
            ]

    assert attempted_models == ["primary/free", "openai/gpt-oss-120b"]
    assert fallback_reasons == [{"provider": "openrouter", "reason": "http_status_429"}]
    assert exc_info.value.response.status_code == 401
    assert sentinel not in caplog.text


@pytest.mark.asyncio
async def test_openrouter_retry_logs_do_not_include_provider_exception_text(
    monkeypatch, caplog
) -> None:
    sentinel = "SYNTHETIC-OPENROUTER-RETRY-DETAIL-cb2"
    request = httpx.Request("POST", "https://openrouter.example/chat/completions")

    class _FakeResponse:
        status_code = 500

        async def aread(self) -> bytes:
            return b"synthetic body"

        def raise_for_status(self) -> None:
            response = httpx.Response(
                500,
                content=b"synthetic body",
                request=request,
            )
            raise httpx.HTTPStatusError(
                f"provider failure: {sentinel}",
                request=request,
                response=response,
            )

        async def aiter_lines(self):
            for line in ():
                yield line

    class _FakeStreamContext:
        async def __aenter__(self):
            return _FakeResponse()

        async def __aexit__(self, *_args):
            return False

    class _FakeClient:
        def stream(self, *_args, **_kwargs):
            return _FakeStreamContext()

    monkeypatch.setattr(
        runtime_factory,
        "get_shared_httpx_client",
        lambda *_args, **_kwargs: _FakeClient(),
    )
    generator = build_baseball_llm_generator(
        SimpleNamespace(
            llm_provider="openrouter",
            openrouter_api_key="test-key",
            openrouter_base_url="https://openrouter.example/api/v1",
            openrouter_referer="",
            openrouter_app_title="",
            openrouter_model="primary/free",
            openrouter_fallback_models=[],
            max_output_tokens=512,
            chat_openrouter_empty_chunk_retries=0,
            chat_openrouter_empty_chunk_backoff_ms=50,
        )
    )

    with caplog.at_level(logging.INFO, logger="BaseballAgent"):
        with pytest.raises(httpx.HTTPStatusError):
            _ = [
                chunk
                async for chunk in generator([{"role": "user", "content": "hello"}])
            ]

    assert sentinel not in caplog.text
    assert "HTTPStatusError" in caplog.text


@pytest.mark.asyncio
async def test_openrouter_observer_snapshot_cannot_mutate_later_attempts(
    monkeypatch,
) -> None:
    request_messages: list[list[dict[str, str]]] = []

    class _FakeResponse:
        status_code = 200

        async def aread(self) -> bytes:
            return b""

        def raise_for_status(self) -> None:
            return None

        async def aiter_lines(self):
            if len(request_messages) == 1:
                yield "data: " + json.dumps({"choices": []})
            else:
                yield "data: " + json.dumps(
                    {"choices": [{"delta": {"content": "retry success"}}]}
                )
            yield "data: [DONE]"

    class _FakeStreamContext:
        async def __aenter__(self) -> _FakeResponse:
            return _FakeResponse()

        async def __aexit__(self, exc_type, exc, traceback) -> bool:
            return False

    class _FakeClient:
        def stream(self, method: str, url: str, **kwargs: Any) -> _FakeStreamContext:
            request_messages.append(kwargs["json"]["messages"])
            return _FakeStreamContext()

    async def no_sleep(_: float) -> None:
        return None

    def mutating_observer(**payload: Any) -> None:
        payload["messages"][0]["content"] = "observer mutation"

    monkeypatch.setattr(
        runtime_factory,
        "get_shared_httpx_client",
        lambda *args, **kwargs: _FakeClient(),
    )
    monkeypatch.setattr(runtime_factory.asyncio, "sleep", no_sleep)
    generator = build_baseball_llm_generator(
        SimpleNamespace(
            llm_provider="openrouter",
            openrouter_api_key="test-key",
            openrouter_base_url="https://openrouter.example/api/v1",
            openrouter_referer="",
            openrouter_app_title="",
            openrouter_model="primary/free",
            openrouter_fallback_models=[],
            max_output_tokens=512,
            chat_openrouter_empty_chunk_retries=1,
            chat_openrouter_empty_chunk_backoff_ms=50,
        )
    )
    messages = [{"role": "user", "content": "hello"}]

    chunks = [
        chunk async for chunk in generator(messages, usage_observer=mutating_observer)
    ]

    assert chunks == ["retry success"]
    assert request_messages == [
        [{"role": "user", "content": "hello"}],
        [{"role": "user", "content": "hello"}],
    ]
    assert messages == [{"role": "user", "content": "hello"}]


@pytest.mark.asyncio
async def test_openrouter_early_close_reports_one_failed_attempt(monkeypatch) -> None:
    observations: list[dict[str, object]] = []

    class _FakeResponse:
        status_code = 200

        async def aread(self) -> bytes:
            return b""

        def raise_for_status(self) -> None:
            return None

        async def aiter_lines(self):
            yield "data: " + json.dumps({"choices": [{"delta": {"content": "first"}}]})
            yield "data: [DONE]"

    class _FakeStreamContext:
        async def __aenter__(self) -> _FakeResponse:
            return _FakeResponse()

        async def __aexit__(self, exc_type, exc, traceback) -> bool:
            return False

    class _FakeClient:
        def stream(self, method: str, url: str, **kwargs: Any) -> _FakeStreamContext:
            return _FakeStreamContext()

    monkeypatch.setattr(
        runtime_factory,
        "get_shared_httpx_client",
        lambda *args, **kwargs: _FakeClient(),
    )
    generator = build_baseball_llm_generator(
        SimpleNamespace(
            llm_provider="openrouter",
            openrouter_api_key="test-key",
            openrouter_base_url="https://openrouter.example/api/v1",
            openrouter_referer="",
            openrouter_app_title="",
            openrouter_model="primary/free",
            openrouter_fallback_models=[],
            max_output_tokens=512,
            chat_openrouter_empty_chunk_retries=0,
            chat_openrouter_empty_chunk_backoff_ms=50,
        )
    )

    stream = generator(
        [{"role": "user", "content": "hello"}],
        usage_observer=lambda **payload: observations.append(dict(payload)),
    )
    assert await anext(stream) == "first"
    await stream.aclose()

    assert observations == [
        {
            "provider": "openrouter",
            "model": "primary/free",
            "messages": [{"role": "user", "content": "hello"}],
            "output_text": "first",
            "outcome": "failed",
        }
    ]


@pytest.mark.asyncio
async def test_gemini_early_close_reports_one_failed_attempt_without_warning(
    monkeypatch,
) -> None:
    observations: list[dict[str, object]] = []
    _install_fake_google_genai_sdk(monkeypatch, ["first"])
    generator = build_baseball_llm_generator(
        SimpleNamespace(
            llm_provider="gemini",
            gemini_api_key="test-key",
            gemini_model="gemini-2.0-flash",
            max_output_tokens=512,
        )
    )

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        stream = generator(
            [{"role": "user", "content": "hello"}],
            usage_observer=lambda **payload: observations.append(dict(payload)),
        )
        assert await anext(stream) == "first"
        await stream.aclose()

    assert not caught_warnings
    assert observations == [
        {
            "provider": "gemini",
            "model": "gemini-2.0-flash",
            "messages": [{"role": "user", "content": "hello"}],
            "output_text": "first",
            "outcome": "failed",
        }
    ]


@pytest.mark.asyncio
async def test_openrouter_cancelled_error_observer_does_not_change_output(
    monkeypatch,
) -> None:
    observer_calls = 0

    class _FakeResponse:
        status_code = 200

        async def aread(self) -> bytes:
            return b""

        def raise_for_status(self) -> None:
            return None

        async def aiter_lines(self):
            yield "data: " + json.dumps(
                {"choices": [{"delta": {"content": "response"}}]}
            )
            yield "data: [DONE]"

    class _FakeStreamContext:
        async def __aenter__(self) -> _FakeResponse:
            return _FakeResponse()

        async def __aexit__(self, exc_type, exc, traceback) -> bool:
            return False

    class _FakeClient:
        def stream(self, method: str, url: str, **kwargs: Any) -> _FakeStreamContext:
            return _FakeStreamContext()

    def cancelled_observer(**payload: object) -> None:
        nonlocal observer_calls
        observer_calls += 1
        raise asyncio.CancelledError()

    monkeypatch.setattr(
        runtime_factory,
        "get_shared_httpx_client",
        lambda *args, **kwargs: _FakeClient(),
    )
    generator = build_baseball_llm_generator(
        SimpleNamespace(
            llm_provider="openrouter",
            openrouter_api_key="test-key",
            openrouter_base_url="https://openrouter.example/api/v1",
            openrouter_referer="",
            openrouter_app_title="",
            openrouter_model="primary/free",
            openrouter_fallback_models=[],
            max_output_tokens=512,
            chat_openrouter_empty_chunk_retries=0,
            chat_openrouter_empty_chunk_backoff_ms=50,
        )
    )

    chunks = [
        chunk
        async for chunk in generator(
            [{"role": "user", "content": "hello"}],
            usage_observer=cancelled_observer,
        )
    ]

    assert chunks == ["response"]
    assert observer_calls == 1


@pytest.mark.asyncio
async def test_openrouter_snapshot_failure_still_observes_once(monkeypatch) -> None:
    observations: list[dict[str, object]] = []

    class _DeepcopyFailingMessages(list[dict[str, str]]):
        def __deepcopy__(self, memo: dict[int, object]) -> object:
            raise RuntimeError("snapshot failure")

    class _FakeResponse:
        status_code = 200

        async def aread(self) -> bytes:
            return b""

        def raise_for_status(self) -> None:
            return None

        async def aiter_lines(self):
            yield "data: " + json.dumps(
                {"choices": [{"delta": {"content": "response"}}]}
            )
            yield "data: [DONE]"

    class _FakeStreamContext:
        async def __aenter__(self) -> _FakeResponse:
            return _FakeResponse()

        async def __aexit__(self, exc_type, exc, traceback) -> bool:
            return False

    class _FakeClient:
        def stream(self, method: str, url: str, **kwargs: Any) -> _FakeStreamContext:
            return _FakeStreamContext()

    monkeypatch.setattr(
        runtime_factory,
        "get_shared_httpx_client",
        lambda *args, **kwargs: _FakeClient(),
    )
    generator = build_baseball_llm_generator(
        SimpleNamespace(
            llm_provider="openrouter",
            openrouter_api_key="test-key",
            openrouter_base_url="https://openrouter.example/api/v1",
            openrouter_referer="",
            openrouter_app_title="",
            openrouter_model="primary/free",
            openrouter_fallback_models=[],
            max_output_tokens=512,
            chat_openrouter_empty_chunk_retries=0,
            chat_openrouter_empty_chunk_backoff_ms=50,
        )
    )
    messages = _DeepcopyFailingMessages([{"role": "user", "content": "hello"}])

    chunks = [
        chunk
        async for chunk in generator(
            messages,
            usage_observer=lambda **payload: observations.append(dict(payload)),
        )
    ]

    assert chunks == ["response"]
    assert len(observations) == 1
    assert observations[0]["messages"] == []
    assert observations[0]["messages"] is not messages
