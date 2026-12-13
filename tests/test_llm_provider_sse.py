from __future__ import annotations

from collections.abc import AsyncIterator
import logging
from types import SimpleNamespace

import httpx
import pytest

from app.core.llm_provider import GeminiProvider, OpenRouterProvider


class _Response:
    status_code = 200

    def __init__(self, lines: list[str]) -> None:
        self._lines = lines

    async def aiter_lines(self) -> AsyncIterator[str]:
        for line in self._lines:
            yield line

    def raise_for_status(self) -> None:
        return None


class _StreamContext:
    def __init__(self, response: _Response) -> None:
        self._response = response

    async def __aenter__(self) -> _Response:
        return self._response

    async def __aexit__(self, *_args) -> None:
        return None


class _Client:
    def __init__(self, lines: list[str]) -> None:
        self._response = _Response(lines)

    def stream(self, *_args, **_kwargs) -> _StreamContext:
        return _StreamContext(self._response)


@pytest.mark.asyncio
async def test_openrouter_stream_accepts_sse_data_without_optional_space(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = OpenRouterProvider(
        SimpleNamespace(
            openrouter_api_key="synthetic",
            openrouter_model="synthetic-model",
            openrouter_base_url="https://example.invalid",
            openrouter_referer="",
            openrouter_app_title="",
            max_output_tokens=32,
        )
    )
    client = _Client(
        [
            'data:{"choices":[{"delta":{"content":"첫 청크"}}]}',
            "data:[DONE]",
            'data: {"choices":[{"delta":{"content":"늦은 청크"}}]}',
        ]
    )
    monkeypatch.setattr(provider, "_client", lambda _total: client)

    chunks = [
        chunk async for chunk in provider.stream([{"role": "user", "content": "질문"}])
    ]

    assert chunks == ["첫 청크"]


@pytest.mark.asyncio
async def test_gemini_stream_accepts_sse_data_without_optional_space(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = GeminiProvider(
        SimpleNamespace(
            gemini_api_key="synthetic",
            gemini_model="synthetic-model",
            max_output_tokens=32,
        )
    )
    client = _Client(
        ['data:{"candidates":[{"content":{"parts":[{"text":"첫 청크"}]}}]}']
    )
    monkeypatch.setattr(provider, "_client", lambda: client)

    chunks = [
        chunk async for chunk in provider.stream([{"role": "user", "content": "질문"}])
    ]

    assert chunks == ["첫 청크"]


@pytest.mark.asyncio
async def test_openrouter_stream_error_does_not_log_response_body(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    response_body = "synthetic sensitive provider error body"
    request = httpx.Request("POST", "https://example.invalid/chat/completions")
    response = httpx.Response(502, text=response_body, request=request)
    provider = OpenRouterProvider(
        SimpleNamespace(
            openrouter_api_key="synthetic",
            openrouter_model="synthetic-model",
            openrouter_base_url="https://example.invalid",
            openrouter_referer="",
            openrouter_app_title="",
            max_output_tokens=32,
        )
    )
    client = SimpleNamespace(stream=lambda *_args, **_kwargs: _StreamContext(response))
    monkeypatch.setattr(provider, "_client", lambda _total: client)

    with caplog.at_level(logging.ERROR, logger="app.core.llm_provider"):
        with pytest.raises(httpx.HTTPStatusError):
            async for _chunk in provider.stream(
                [{"role": "user", "content": "synthetic question"}]
            ):
                pass

    assert "502" in caplog.text
    assert response_body not in caplog.text


@pytest.mark.asyncio
async def test_gemini_complete_retry_log_excludes_api_key(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    api_key = "SYNTHETIC_GEMINI_API_KEY_SENTINEL"

    class _FailingClient:
        calls = 0

        async def post(self, url, *, headers, **_kwargs):
            self.calls += 1
            request = httpx.Request("POST", url, headers=headers)
            response = httpx.Response(503, request=request)
            response.raise_for_status()

    provider = GeminiProvider(
        SimpleNamespace(
            gemini_api_key=api_key,
            gemini_model="synthetic-model",
            max_output_tokens=32,
        )
    )
    client = _FailingClient()
    monkeypatch.setattr(provider, "_client", lambda: client)
    monkeypatch.setattr(GeminiProvider.complete.retry, "wait", lambda _state: 0)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")

    with caplog.at_level(logging.WARNING, logger="app.core.retry_utils"):
        with pytest.raises(httpx.HTTPStatusError):
            await provider.complete([{"role": "user", "content": "synthetic question"}])

    assert client.calls == 3
    assert "provider=gemini" in caplog.text
    assert "error_class=5xx" in caplog.text
    assert api_key not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["complete", "stream"])
async def test_gemini_api_key_is_not_in_httpx_request_url_or_info_log(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    mode: str,
) -> None:
    api_key = "SYNTHETIC_GEMINI_LOG_SENTINEL"
    requests: list[httpx.Request] = []

    async def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if mode == "stream":
            content = 'data: {"candidates":[{"content":{"parts":[{"text":"ok"}]}}]}\n\n'
            return httpx.Response(200, text=content, request=request)
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "ok"}]}}]},
            request=request,
        )

    provider = GeminiProvider(
        SimpleNamespace(
            gemini_api_key=api_key,
            gemini_model="synthetic-model",
            max_output_tokens=32,
        )
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(provider, "_client", lambda: client)
        with caplog.at_level(logging.INFO, logger="httpx"):
            if mode == "complete":
                await provider.complete(
                    [{"role": "user", "content": "synthetic question"}]
                )
            else:
                chunks = [
                    chunk
                    async for chunk in provider.stream(
                        [{"role": "user", "content": "synthetic question"}]
                    )
                ]
                assert chunks == ["ok"]

    assert len(requests) == 1
    assert "key" not in requests[0].url.params
    assert requests[0].headers["x-goog-api-key"] == api_key
    assert api_key not in caplog.text
