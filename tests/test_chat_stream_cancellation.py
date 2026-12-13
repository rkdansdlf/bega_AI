from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.routers import chat_stream


class _FakeRequest:
    def __init__(self, disconnected_sequence: list[bool] | None = None):
        self._sequence = list(disconnected_sequence or [])
        self._last = False

    async def is_disconnected(self) -> bool:
        if self._sequence:
            self._last = self._sequence.pop(0)
        return self._last


def _build_result(answer: object) -> dict[str, object]:
    return {
        "answer": answer,
        "tool_calls": [],
        "tool_results": [],
        "data_sources": [],
        "verified": True,
        "visualizations": [],
        "intent": "test",
        "error": None,
        "perf": {
            "total_ms": 10.0,
            "analysis_ms": 1.0,
            "tool_ms": 2.0,
            "answer_ms": 3.0,
            "first_token_ms": 12.5,
        },
    }


async def _collect_events(**kwargs) -> list[dict[str, str]]:
    return [event async for event in chat_stream._chat_event_generator(**kwargs)]


@pytest.mark.asyncio
async def test_chat_event_generator_stops_on_answer_cancellation_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def cancelled_answer() -> AsyncGenerator[str, None]:
        yield "첫 청크"
        raise asyncio.CancelledError()

    save_to_cache = AsyncMock()
    monkeypatch.setattr(chat_stream, "save_to_cache", save_to_cache)
    monkeypatch.setattr(chat_stream, "get_connection_pool", MagicMock())

    events = await _collect_events(
        request=_FakeRequest(),
        question="취소 테스트",
        filters=None,
        style="markdown",
        result=_build_result(cancelled_answer()),
        error_payload=None,
        cache_key="cancelled-key",
    )

    assert [event["event"] for event in events] == ["status", "message", "meta", "done"]
    assert json.loads(events[1]["data"]) == {"delta": "첫 청크"}
    meta_payload = json.loads(events[2]["data"])
    assert meta_payload["finish_reason"] == "cancelled"
    assert meta_payload["cancelled"] is True
    assert meta_payload["perf"]["first_token_ms"] == 12.5
    assert isinstance(meta_payload["perf"]["stream_first_message_ms"], (int, float))
    save_to_cache.assert_not_awaited()


@pytest.mark.asyncio
async def test_chat_event_generator_skips_terminal_events_when_client_disconnects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def one_chunk_answer() -> AsyncGenerator[str, None]:
        yield "부분 응답"

    save_to_cache = AsyncMock()
    monkeypatch.setattr(chat_stream, "save_to_cache", save_to_cache)
    monkeypatch.setattr(chat_stream, "get_connection_pool", MagicMock())

    events = await _collect_events(
        request=_FakeRequest([False, False, True]),
        question="disconnect 테스트",
        filters=None,
        style="markdown",
        result=_build_result(one_chunk_answer()),
        error_payload=None,
        cache_key="disconnect-key",
    )

    assert [event["event"] for event in events] == ["status", "message"]
    assert json.loads(events[1]["data"]) == {"delta": "부분 응답"}
    save_to_cache.assert_not_awaited()


@pytest.mark.asyncio
async def test_chat_event_generator_emits_additive_meta_on_normal_completion() -> None:
    events = await _collect_events(
        request=_FakeRequest(),
        question="정상 완료",
        filters=None,
        style="markdown",
        result=_build_result("완료 응답"),
        error_payload=None,
        cache_key=None,
    )

    assert [event["event"] for event in events] == ["status", "message", "meta", "done"]
    meta_payload = json.loads(events[2]["data"])
    assert meta_payload["finish_reason"] == "completed"
    assert meta_payload["cancelled"] is False
    assert meta_payload["perf"]["first_token_ms"] == 12.5
    assert isinstance(meta_payload["perf"]["stream_first_message_ms"], (int, float))


@pytest.mark.asyncio
async def test_chat_live_event_generator_closes_upstream_stream_on_disconnect() -> None:
    stream_closed = asyncio.Event()

    async def live_stream() -> AsyncGenerator[dict[str, str], None]:
        try:
            yield {"type": "status", "message": "조회 중"}
            await asyncio.Event().wait()
        finally:
            stream_closed.set()

    events = [
        event
        async for event in chat_stream._chat_live_event_generator(
            request=_FakeRequest([False, True, True]),
            question="disconnect cleanup 테스트",
            filters=None,
            style="markdown",
            cache_key=None,
            stream=live_stream(),
        )
    ]

    assert [event["event"] for event in events] == ["status"]
    assert stream_closed.is_set()


@pytest.mark.asyncio
async def test_chat_live_event_generator_closes_stream_on_initial_disconnect() -> None:
    stream_closed = asyncio.Event()

    class _UnstartedLiveStream:
        def __aiter__(self):
            return self

        async def __anext__(self) -> dict[str, str]:
            return {"type": "answer_chunk", "content": "응답"}

        async def aclose(self) -> None:
            stream_closed.set()

    events = [
        event
        async for event in chat_stream._chat_live_event_generator(
            request=_FakeRequest([True]),
            question="early disconnect cleanup 테스트",
            filters=None,
            style="markdown",
            cache_key=None,
            stream=_UnstartedLiveStream(),
        )
    ]

    assert events == []
    assert stream_closed.is_set()
