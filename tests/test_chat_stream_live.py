from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fastapi.responses import JSONResponse
from prometheus_client import REGISTRY

from app.core.chat_queue import InMemoryChatQueue
from app.routers import chat_stream


def _collect_sse_events(response) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    current: dict[str, Any] = {}
    for raw_line in response.iter_lines():
        line = (
            raw_line
            if isinstance(raw_line, str)
            else raw_line.decode("utf-8", errors="replace")
        )
        if line.startswith("event:"):
            current["type"] = line[6:].strip()
        elif line.startswith("data:"):
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            current["data"] = json.loads(data_str)
        elif not line and current:
            events.append(current)
            current = {}
    if current:
        events.append(current)
    return events


def _queue_event_sample(event: str) -> float:
    return (
        REGISTRY.get_sample_value("ai_chat_queue_events_total", {"event": event}) or 0.0
    )


@pytest.fixture
def stream_app(monkeypatch):
    test_app = FastAPI()
    test_app.include_router(chat_stream.router)
    test_app.dependency_overrides[chat_stream.rate_limit_chat_dependency] = lambda: None

    monkeypatch.setattr(
        "app.internal_auth.get_settings",
        lambda: SimpleNamespace(resolved_ai_internal_token="expected-token"),
    )
    monkeypatch.setattr(
        "app.internal_auth.record_security_event", lambda *args, **kwargs: None
    )

    mock_pool = MagicMock()
    mock_conn_ctx = MagicMock()
    mock_conn_ctx.__aenter__ = AsyncMock(return_value=MagicMock())
    mock_conn_ctx.__aexit__ = AsyncMock(return_value=False)
    mock_pool.connection = MagicMock(return_value=mock_conn_ctx)

    monkeypatch.setattr(
        "app.routers.chat_stream.get_connection_pool", lambda: mock_pool
    )
    monkeypatch.setattr(
        "app.routers.chat_stream.get_cached_response",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        "app.routers.chat_stream.save_to_cache",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        "app.routers.chat_stream._request_is_disconnected",
        AsyncMock(return_value=False),
    )

    return test_app


@pytest.mark.parametrize("path", ["/ai/chat/completion", "/ai/chat/stream"])
def test_chat_routes_rate_limit_before_auth_and_agent(stream_app, path: str) -> None:
    rate_limit_calls: list[str] = []
    agent_called = False

    def record_rate_limit() -> None:
        rate_limit_calls.append("rate_limit")

    async def unexpected_agent():
        nonlocal agent_called
        agent_called = True
        return object()

    stream_app.dependency_overrides[chat_stream.rate_limit_chat_dependency] = (
        record_rate_limit
    )
    stream_app.dependency_overrides[chat_stream._get_chat_agent] = unexpected_agent

    with TestClient(stream_app, raise_server_exceptions=False) as client:
        response = client.post(path, json={"question": "합성 인증 순서 확인"})

    assert response.status_code == 401
    assert rate_limit_calls == ["rate_limit"]
    assert agent_called is False


@pytest.mark.parametrize("path", ["/ai/chat/completion", "/ai/chat/stream"])
def test_chat_routes_validate_filters_after_auth_and_rate_limit(
    stream_app, path: str
) -> None:
    calls: list[str] = []
    agent_called = False

    def record_rate_limit() -> None:
        calls.append("rate_limit")

    def record_auth() -> None:
        calls.append("auth")

    async def unexpected_agent():
        nonlocal agent_called
        agent_called = True
        return object()

    stream_app.dependency_overrides[chat_stream.rate_limit_chat_dependency] = (
        record_rate_limit
    )
    stream_app.dependency_overrides[chat_stream.require_ai_internal_token] = record_auth
    stream_app.dependency_overrides[chat_stream._get_chat_agent] = unexpected_agent

    with TestClient(stream_app, raise_server_exceptions=False) as client:
        response = client.post(
            path,
            json={"question": "합성 필터 검증", "filters": [{"team_id": "HT"}]},
            headers={"X-Internal-Api-Key": "expected-token"},
        )

    assert response.status_code == 422
    assert calls == ["rate_limit", "auth"]
    assert agent_called is False


@pytest.mark.parametrize("cache_hit", [False, True], ids=["static", "cache"])
def test_stream_rate_limit_runs_on_static_and_cache_hits(
    stream_app, monkeypatch, cache_hit: bool
) -> None:
    rate_limit_calls: list[str] = []
    static_lookup = AsyncMock(
        return_value=None if cache_hit else {"answer": "정적 응답"}
    )
    monkeypatch.setattr(chat_stream, "_build_static_chat_result", static_lookup)
    monkeypatch.setattr(
        chat_stream,
        "_make_static_sse_response",
        AsyncMock(return_value=JSONResponse({"answer": "정적 응답"})),
    )
    monkeypatch.setattr(
        chat_stream,
        "_make_cached_sse_response",
        lambda *_args, **_kwargs: JSONResponse({"answer": "캐시 응답"}),
    )
    monkeypatch.setattr(
        chat_stream,
        "record_chat_token_estimate",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(chat_stream, "_record_cache_by_intent", lambda *_args: None)
    monkeypatch.setattr(chat_stream, "_async_update_hit_count", AsyncMock())

    if cache_hit:
        monkeypatch.setattr(
            chat_stream,
            "build_chat_cache_key",
            lambda **_kwargs: ("synthetic-cache-key", None),
        )
        monkeypatch.setattr(
            chat_stream,
            "get_cached_response",
            AsyncMock(
                return_value={
                    "response_text": "캐시 응답",
                    "intent": "synthetic",
                    "hit_count": 1,
                }
            ),
        )

    def record_rate_limit() -> None:
        rate_limit_calls.append("rate_limit")

    stream_app.dependency_overrides[chat_stream.rate_limit_chat_dependency] = (
        record_rate_limit
    )
    stream_app.dependency_overrides[chat_stream._get_chat_agent] = lambda: object()

    with TestClient(stream_app, raise_server_exceptions=False) as client:
        response = client.post(
            "/ai/chat/stream",
            json={"question": "정적 또는 캐시 경로 확인"},
            headers={"X-Internal-Api-Key": "expected-token"},
        )

    assert response.status_code == 200
    assert rate_limit_calls == ["rate_limit"]
    if cache_hit:
        chat_stream.get_cached_response.assert_awaited_once()
    else:
        chat_stream.get_cached_response.assert_not_awaited()


@pytest.mark.parametrize("cache_hit", [False, True], ids=["static", "cache"])
def test_stream_fast_paths_consume_chat_queue_rpm_budget(
    stream_app, monkeypatch, cache_hit: bool
) -> None:
    queue = InMemoryChatQueue(
        rpm_limit=1,
        window_seconds=60,
        max_size=0,
        max_wait_seconds=60,
        status_interval_seconds=1,
    )
    monkeypatch.setattr(chat_stream, "get_chat_queue", lambda _settings: queue)
    monkeypatch.setattr(
        chat_stream,
        "get_settings",
        lambda: SimpleNamespace(chat_queue_enabled=True),
    )
    monkeypatch.setattr(
        chat_stream,
        "_build_static_chat_result",
        AsyncMock(return_value=None if cache_hit else {"answer": "정적 응답"}),
    )
    monkeypatch.setattr(
        chat_stream,
        "_make_static_sse_response",
        AsyncMock(return_value=JSONResponse({"answer": "정적 응답"})),
    )
    monkeypatch.setattr(
        chat_stream,
        "record_chat_token_estimate",
        lambda *_args, **_kwargs: None,
    )
    if cache_hit:
        monkeypatch.setattr(
            chat_stream,
            "build_chat_cache_key",
            lambda **_kwargs: ("synthetic-cache-key", None),
        )
        monkeypatch.setattr(
            chat_stream,
            "get_cached_response",
            AsyncMock(
                return_value={
                    "response_text": "캐시 응답",
                    "intent": "synthetic",
                    "hit_count": 1,
                }
            ),
        )
        monkeypatch.setattr(chat_stream, "_record_cache_by_intent", lambda *_args: None)
        monkeypatch.setattr(chat_stream, "_async_update_hit_count", AsyncMock())
        monkeypatch.setattr(
            chat_stream,
            "_make_cached_sse_response",
            lambda *_args, **_kwargs: JSONResponse({"answer": "캐시 응답"}),
        )

    stream_app.dependency_overrides[chat_stream._get_chat_agent] = lambda: object()

    with TestClient(stream_app, raise_server_exceptions=False) as client:
        first = client.post(
            "/ai/chat/stream",
            json={"question": "제한된 정적/캐시 경로"},
            headers={"X-Internal-Api-Key": "expected-token"},
        )
        second = client.post(
            "/ai/chat/stream",
            json={"question": "제한된 정적/캐시 경로"},
            headers={"X-Internal-Api-Key": "expected-token"},
        )

    assert first.status_code == 200
    assert second.status_code == 429
    assert second.headers["retry-after"] == "60"
    assert len(queue._started_at) == 1
    assert not queue._admitted


def test_stream_static_fast_path_releases_capacity_if_response_build_fails(
    stream_app, monkeypatch
) -> None:
    queue = InMemoryChatQueue(
        rpm_limit=1,
        window_seconds=60,
        max_size=0,
        max_wait_seconds=60,
        status_interval_seconds=1,
    )
    monkeypatch.setattr(chat_stream, "get_chat_queue", lambda _settings: queue)
    monkeypatch.setattr(
        chat_stream,
        "get_settings",
        lambda: SimpleNamespace(chat_queue_enabled=True),
    )
    monkeypatch.setattr(
        chat_stream,
        "_build_static_chat_result",
        AsyncMock(return_value={"answer": "정적 응답"}),
    )
    monkeypatch.setattr(
        chat_stream,
        "_make_static_sse_response",
        AsyncMock(side_effect=RuntimeError("synthetic response build failure")),
    )
    stream_app.dependency_overrides[chat_stream._get_chat_agent] = lambda: object()

    with TestClient(stream_app, raise_server_exceptions=False) as client:
        response = client.post(
            "/ai/chat/stream",
            json={"question": "정적 응답 생성 실패"},
            headers={"X-Internal-Api-Key": "expected-token"},
        )

    assert response.status_code == 500
    assert len(queue._started_at) == 1
    assert not queue._admitted


@pytest.mark.asyncio
async def test_fast_path_releases_capacity_when_sse_body_iteration_fails() -> None:
    queue = InMemoryChatQueue(
        rpm_limit=1,
        window_seconds=60,
        max_size=0,
        max_wait_seconds=60,
        status_interval_seconds=1,
    )
    reservation = await queue.reserve()

    async def failing_body():
        yield {"event": "message", "data": "first"}
        raise RuntimeError("synthetic SSE body failure")

    response = chat_stream.EventSourceResponse(failing_body())
    chat_stream._attach_fast_path_reservation(response, reservation)
    sent_messages: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        await asyncio.Event().wait()

    async def send(message: dict[str, Any]) -> None:
        sent_messages.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/ai/chat/stream",
        "raw_path": b"/ai/chat/stream",
        "query_string": b"",
        "root_path": "",
        "headers": [],
        "server": ("testserver", 80),
        "client": ("testclient", 123),
    }

    with pytest.raises(Exception, match="synthetic SSE body failure"):
        await response(scope, receive, send)

    assert sent_messages[0]["type"] == "http.response.start"
    assert not reservation.admitted


def test_stream_static_fast_path_releases_capacity_after_body_render_failure(
    stream_app, monkeypatch
) -> None:
    queue = InMemoryChatQueue(
        rpm_limit=1,
        window_seconds=60,
        max_size=0,
        max_wait_seconds=60,
        status_interval_seconds=1,
    )
    monkeypatch.setattr(chat_stream, "get_chat_queue", lambda _settings: queue)
    monkeypatch.setattr(
        chat_stream,
        "get_settings",
        lambda: SimpleNamespace(chat_queue_enabled=True),
    )
    monkeypatch.setattr(
        chat_stream,
        "_build_static_chat_result",
        AsyncMock(return_value={"answer": "정적 응답"}),
    )
    monkeypatch.setattr(
        chat_stream,
        "_render_answer",
        AsyncMock(side_effect=RuntimeError("synthetic render failure")),
    )
    stream_app.dependency_overrides[chat_stream._get_chat_agent] = lambda: object()

    with TestClient(stream_app, raise_server_exceptions=False) as client:
        response = client.post(
            "/ai/chat/stream",
            json={"question": "본문 렌더링 실패"},
            headers={"X-Internal-Api-Key": "expected-token"},
        )

    assert response.status_code == 500
    assert not queue._admitted


def test_stream_fast_path_cancels_its_queue_reservation_when_waiting(
    stream_app, monkeypatch
) -> None:
    queue = InMemoryChatQueue(
        rpm_limit=1,
        window_seconds=60,
        max_size=1,
        max_wait_seconds=60,
        status_interval_seconds=1,
    )
    existing_reservation = asyncio.run(queue.reserve())
    monkeypatch.setattr(chat_stream, "get_chat_queue", lambda _settings: queue)
    monkeypatch.setattr(
        chat_stream,
        "get_settings",
        lambda: SimpleNamespace(chat_queue_enabled=True),
    )
    monkeypatch.setattr(
        chat_stream,
        "_build_static_chat_result",
        AsyncMock(return_value={"answer": "정적 응답"}),
    )
    stream_app.dependency_overrides[chat_stream._get_chat_agent] = lambda: object()

    with TestClient(stream_app, raise_server_exceptions=False) as client:
        response = client.post(
            "/ai/chat/stream",
            json={"question": "대기 중인 정적 경로"},
            headers={"X-Internal-Api-Key": "expected-token"},
        )

    assert response.status_code == 429
    assert response.headers["retry-after"] == "60"
    assert len(queue._waiting) == 0
    assert existing_reservation.admitted is True


def test_stream_route_emits_status_before_delayed_first_token(stream_app) -> None:
    class _DelayedStreamAgent:
        async def process_query_stream(
            self, question: str, context: dict[str, Any] | None = None
        ):
            await asyncio.sleep(0.01)
            yield {"type": "answer_chunk", "content": "첫 청크"}
            yield {
                "type": "metadata",
                "data": {
                    "tool_calls": [],
                    "tool_results": [],
                    "data_sources": [],
                    "verified": True,
                    "visualizations": [],
                    "intent": "test",
                    "planner_mode": "test",
                    "planner_cache_hit": True,
                    "tool_execution_mode": "parallel",
                    "grounding_mode": "test",
                    "source_tier": "test",
                    "answer_sources": [],
                    "as_of_date": "2026-03-19",
                    "fallback_reason": None,
                    "perf": {
                        "model": "test",
                        "planner_cache_hit": True,
                        "tool_execution_mode": "parallel",
                    },
                },
            }

    stream_app.dependency_overrides[chat_stream._get_chat_agent] = (
        lambda: _DelayedStreamAgent()
    )

    with TestClient(stream_app, raise_server_exceptions=False) as client:
        with client.stream(
            "POST",
            "/ai/chat/stream",
            json={"question": "테스트 질문"},
            headers={"X-Internal-Api-Key": "expected-token"},
        ) as response:
            events = _collect_sse_events(response)

    assert response.status_code == 200
    assert events[0]["type"] == "status"
    meta_events = [event for event in events if event["type"] == "meta"]
    assert meta_events
    meta_data = meta_events[-1]["data"]
    assert meta_data["planner_cache_hit"] is True
    assert meta_data["tool_execution_mode"] == "parallel"
    assert meta_data["perf"]["planner_cache_hit"] is True
    assert isinstance(meta_data["perf"]["first_token_ms"], (int, float))
    assert meta_data["perf"]["first_token_ms"] > 0
    assert (
        meta_data["perf"]["stream_first_message_ms"]
        == meta_data["perf"]["first_token_ms"]
    )


def test_stream_route_emits_queue_event_before_processing(
    stream_app, monkeypatch
) -> None:
    class _QueuedStreamAgent:
        async def process_query_stream(
            self, question: str, context: dict[str, Any] | None = None
        ):
            yield {"type": "answer_chunk", "content": "대기 후 응답"}
            yield {
                "type": "metadata",
                "data": {
                    "tool_calls": [],
                    "tool_results": [],
                    "data_sources": [],
                    "verified": True,
                    "visualizations": [],
                    "intent": "test",
                    "planner_mode": "test",
                    "planner_cache_hit": False,
                    "tool_execution_mode": "none",
                    "grounding_mode": "test",
                    "source_tier": "test",
                    "answer_sources": [],
                    "as_of_date": "2026-03-19",
                    "fallback_reason": None,
                    "perf": {"model": "test"},
                },
            }

    class _FakeQueueStatus:
        def __init__(self, state: str, queue_position: int, estimated_wait_time: int):
            self.state = state
            self.queue_position = queue_position
            self.estimated_wait_time = estimated_wait_time
            self.rpm_limit = 18

        def to_payload(self) -> dict[str, Any]:
            return {
                "state": self.state,
                "queuePosition": self.queue_position,
                "estimatedWaitTime": self.estimated_wait_time,
                "rpmLimit": self.rpm_limit,
            }

    class _FakeReservation:
        def __init__(self) -> None:
            self.admitted = False

        async def iter_statuses(self, disconnect_checker=None):
            yield _FakeQueueStatus("queued", 2, 7)
            self.admitted = True
            yield _FakeQueueStatus("processing", 0, 0)

        async def release(self):
            return None

    class _FakeQueue:
        async def reserve(self):
            return _FakeReservation()

    monkeypatch.setattr(
        chat_stream,
        "get_chat_queue",
        lambda settings: _FakeQueue(),
    )
    stream_app.dependency_overrides[chat_stream._get_chat_agent] = (
        lambda: _QueuedStreamAgent()
    )

    with TestClient(stream_app, raise_server_exceptions=False) as client:
        with client.stream(
            "POST",
            "/ai/chat/stream",
            json={"question": "대기열 테스트"},
            headers={"X-Internal-Api-Key": "expected-token"},
        ) as response:
            events = _collect_sse_events(response)

    assert response.status_code == 200
    assert [event["type"] for event in events[:3]] == ["queue", "queue", "status"]
    assert events[0]["data"] == {
        "state": "queued",
        "queuePosition": 2,
        "estimatedWaitTime": 7,
        "rpmLimit": 18,
    }
    assert events[1]["data"] == {
        "state": "processing",
        "queuePosition": 0,
        "estimatedWaitTime": 0,
        "rpmLimit": 18,
    }


@pytest.mark.asyncio
async def test_queued_stream_cancels_waiter_on_disconnect_before_processing() -> None:
    class _DisconnectedRequest:
        async def is_disconnected(self) -> bool:
            return True

    class _NeverCalledAgent:
        async def process_query_stream(
            self, question: str, context: dict[str, Any] | None = None
        ):
            raise AssertionError("queued request should stop before processing")

    queue = InMemoryChatQueue(
        rpm_limit=1,
        window_seconds=60,
        max_size=10,
        max_wait_seconds=180,
        status_interval_seconds=1,
        clock=lambda: 0.0,
        sleep=asyncio.sleep,
    )
    await queue.reserve()
    queued = await queue.reserve()

    events: list[dict[str, Any]] = []
    async for event in chat_stream._queued_chat_stream_event_generator(
        request=_DisconnectedRequest(),
        question="연결 종료 테스트",
        filters=None,
        style="markdown",
        history=None,
        agent=_NeverCalledAgent(),
        cache_key=None,
        reservation=queued,
    ):
        events.append(event)

    third = await queue.reserve()

    assert events == []
    assert queued.status().state == "cancelled"
    assert third.status().queue_position == 1


@pytest.mark.asyncio
async def test_live_event_generator_emits_fallback_meta_on_partial_stream_error(
    caplog,
) -> None:
    sentinel = "SYNTHETIC_STREAM_EXCEPTION_DETAIL_91"

    async def _broken_stream():
        yield {"type": "answer_chunk", "content": "부분 응답"}
        raise RuntimeError(f"stream exploded: {sentinel}")

    events: list[dict[str, Any]] = []
    async for event in chat_stream._chat_live_event_generator(
        request=None,
        question="스트림 오류 테스트",
        filters=None,
        style="markdown",
        cache_key=None,
        stream=_broken_stream(),
    ):
        parsed = {"type": event["event"]}
        if event["data"] != "[DONE]":
            parsed["data"] = json.loads(event["data"])
        events.append(parsed)

    meta_events = [event for event in events if event["type"] == "meta"]

    assert meta_events
    assert meta_events[-1]["data"]["fallback_answer_used"] is True
    assert meta_events[-1]["data"]["error"] == "temporary_generation_issue"
    assert meta_events[-1]["data"]["verified"] is False
    assert isinstance(meta_events[-1]["data"]["perf"]["first_token_ms"], (int, float))
    assert isinstance(
        meta_events[-1]["data"]["perf"]["stream_first_message_ms"], (int, float)
    )
    assert sentinel not in caplog.text
    assert "Traceback" not in caplog.text


@pytest.mark.asyncio
async def test_chat_event_generator_sanitizes_answer_exception_logs(caplog) -> None:
    sentinel = "SYNTHETIC-LEGACY-STREAM-ERROR-DETAIL-82"

    async def _broken_answer():
        yield "부분 응답"
        raise RuntimeError(f"answer failed: {sentinel}")

    result = {"answer": _broken_answer(), "tool_results": [], "tool_calls": []}
    events = [
        event
        async for event in chat_stream._chat_event_generator(
            request=None,
            question="스트림 오류 테스트",
            filters=None,
            style="markdown",
            result=result,
            error_payload=None,
            cache_key=None,
        )
    ]
    meta = json.loads(
        next(event["data"] for event in events if event["event"] == "meta")
    )

    assert meta["error"] == "temporary_generation_issue"
    assert sentinel not in caplog.text
    assert "Traceback" not in caplog.text


@pytest.mark.asyncio
async def test_live_event_generator_preserves_manual_data_required_error() -> None:
    async def _manual_stream():
        yield {
            "type": "metadata",
            "data": {"error": "MANUAL_BASEBALL_DATA_REQUIRED"},
        }

    events: list[dict[str, Any]] = []
    async for event in chat_stream._chat_live_event_generator(
        request=None,
        question="올해 시즌 기록",
        filters=None,
        style="markdown",
        cache_key=None,
        stream=_manual_stream(),
    ):
        parsed = {"type": event["event"]}
        if event["data"] != "[DONE]":
            parsed["data"] = json.loads(event["data"])
        events.append(parsed)

    meta_events = [event for event in events if event["type"] == "meta"]

    assert meta_events
    assert meta_events[-1]["data"]["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"


def test_temporary_generation_error_event_is_retryable() -> None:
    event = chat_stream._temporary_generation_error_event()

    assert event["event"] == "error"
    assert json.loads(event["data"])["retryable"] is True


@pytest.mark.asyncio
async def test_live_event_generator_emits_cancelled_meta_and_done_on_abort() -> None:
    async def _cancelled_stream():
        yield {"type": "answer_chunk", "content": "부분 응답"}
        raise asyncio.CancelledError()

    events: list[dict[str, Any]] = []
    async for event in chat_stream._chat_live_event_generator(
        request=None,
        question="스트림 취소 테스트",
        filters=None,
        style="markdown",
        cache_key=None,
        stream=_cancelled_stream(),
    ):
        parsed = {"type": event["event"]}
        if event["data"] != "[DONE]":
            parsed["data"] = json.loads(event["data"])
        events.append(parsed)

    assert [event["type"] for event in events] == ["status", "message", "meta", "done"]
    meta_events = [event for event in events if event["type"] == "meta"]
    assert meta_events
    meta_data = meta_events[-1]["data"]
    assert meta_data["finish_reason"] == "cancelled"
    assert meta_data["cancelled"] is True
    assert isinstance(meta_data["perf"]["first_token_ms"], (int, float))
    assert isinstance(meta_data["perf"]["stream_first_message_ms"], (int, float))


def test_voice_transcription_returns_text_without_logging_transcript(
    stream_app, monkeypatch, caplog
) -> None:
    transcript = "SYNTHETIC-TRANSCRIPT-DO-NOT-LOG-7f6"
    create_transcription = AsyncMock(return_value=SimpleNamespace(text=transcript))
    fake_whisper = SimpleNamespace(
        audio=SimpleNamespace(
            transcriptions=SimpleNamespace(create=create_transcription)
        )
    )
    monkeypatch.setattr(chat_stream, "_get_whisper_client", lambda: fake_whisper)
    stream_app.dependency_overrides[chat_stream.rate_limit_chat_voice_dependency] = (
        lambda: None
    )

    with caplog.at_level("INFO", logger="app.routers.chat_stream"):
        with TestClient(stream_app) as client:
            response = client.post(
                "/ai/chat/voice",
                files={"file": ("voice.webm", b"synthetic audio", "audio/webm")},
                headers={"X-Internal-Api-Key": "expected-token"},
            )

    assert response.status_code == 200
    assert response.json() == {"text": transcript}
    assert transcript not in caplog.text
    assert f"텍스트 길이: {len(transcript)}" in caplog.text
    create_transcription.assert_awaited_once()


def test_voice_transcription_failure_does_not_log_provider_details(
    stream_app, monkeypatch, caplog
) -> None:
    sentinel = "SYNTHETIC-WHISPER-ERROR-DETAIL-238a"
    create_transcription = AsyncMock(
        side_effect=RuntimeError(f"provider rejected request: {sentinel}")
    )
    fake_whisper = SimpleNamespace(
        audio=SimpleNamespace(
            transcriptions=SimpleNamespace(create=create_transcription)
        )
    )
    monkeypatch.setattr(chat_stream, "_get_whisper_client", lambda: fake_whisper)
    stream_app.dependency_overrides[chat_stream.rate_limit_chat_voice_dependency] = (
        lambda: None
    )

    with caplog.at_level("ERROR", logger="app.routers.chat_stream"):
        with TestClient(stream_app, raise_server_exceptions=False) as client:
            response = client.post(
                "/ai/chat/voice",
                files={"file": ("voice.webm", b"synthetic audio", "audio/webm")},
                headers={"X-Internal-Api-Key": "expected-token"},
            )

    assert response.status_code == 500
    assert response.json() == {
        "detail": "서버 오류가 발생했습니다. 잠시 후 다시 시도해주세요."
    }
    assert sentinel not in caplog.text
    assert "Traceback" not in caplog.text
    assert "error_type=RuntimeError" in caplog.text
    create_transcription.assert_awaited_once()


@pytest.mark.asyncio
async def test_queued_stream_cancels_waiter_when_consumer_closes_after_status() -> None:
    queue = InMemoryChatQueue(
        rpm_limit=1,
        window_seconds=60,
        max_size=10,
        max_wait_seconds=180,
        status_interval_seconds=1,
    )
    await queue.reserve()
    reservation = await queue.reserve()
    cancelled_before = _queue_event_sample("cancelled")
    recorded_events: list[str] = []
    record_event = queue._record_event_locked

    def record_event_once(event: str, amount: int = 1) -> None:
        recorded_events.extend([event] * amount)
        record_event(event, amount)

    queue._record_event_locked = record_event_once
    request = SimpleNamespace(is_disconnected=AsyncMock(return_value=False))
    stream = chat_stream._queued_chat_stream_event_generator(
        request=request,
        question="대기 중 연결 해제",
        filters=None,
        style="markdown",
        history=None,
        agent=object(),
        cache_key=None,
        reservation=reservation,
    )

    first_event = await anext(stream)
    assert first_event["event"] == "queue"
    assert reservation.status().state == "queued"

    await stream.aclose()

    assert reservation.status().state == "cancelled"
    assert recorded_events == ["cancelled"]
    assert _queue_event_sample("cancelled") - cancelled_before == 1


@pytest.mark.parametrize("queued", [False, True])
@pytest.mark.asyncio
async def test_queued_response_cleans_reservation_on_asgi_disconnect_before_body(
    queued: bool,
) -> None:
    queue = InMemoryChatQueue(
        rpm_limit=1,
        window_seconds=60,
        max_size=10,
        max_wait_seconds=180,
        status_interval_seconds=1,
    )
    if queued:
        await queue.reserve()
    reservation = await queue.reserve()
    terminal_event = "cancelled" if queued else "released"
    terminal_before = _queue_event_sample(terminal_event)
    recorded_events: list[str] = []
    record_event = queue._record_event_locked

    def record_event_once(event: str, amount: int = 1) -> None:
        recorded_events.extend([event] * amount)
        record_event(event, amount)

    queue._record_event_locked = record_event_once
    response = chat_stream._make_queued_stream_response(
        request=SimpleNamespace(is_disconnected=AsyncMock(return_value=False)),
        question="SSE 본문 전 연결 해제",
        filters=None,
        style="markdown",
        history=None,
        agent=object(),
        cache_key=None,
        reservation=reservation,
    )

    response_started = asyncio.Event()
    body_messages: list[dict[str, Any]] = []
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/ai/chat/stream",
        "raw_path": b"/ai/chat/stream",
        "query_string": b"",
        "root_path": "",
        "headers": [],
        "server": ("testserver", 80),
        "client": ("testclient", 123),
    }

    async def receive() -> dict[str, Any]:
        await response_started.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        if message["type"] == "http.response.start":
            response_started.set()
            await asyncio.Event().wait()
            return
        body_messages.append(message)

    await response(scope, receive, send)

    assert response_started.is_set()
    assert body_messages == []
    assert reservation.status().state == "cancelled"
    assert recorded_events == [terminal_event]
    assert _queue_event_sample(terminal_event) - terminal_before == 1


@pytest.mark.asyncio
async def test_queued_response_cleans_reservation_after_midstream_asgi_disconnect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = InMemoryChatQueue(
        rpm_limit=1,
        window_seconds=60,
        max_size=10,
        max_wait_seconds=180,
        status_interval_seconds=1,
    )
    reservation = await queue.reserve()
    released_before = _queue_event_sample("released")
    recorded_events: list[str] = []
    record_event = queue._record_event_locked

    def record_event_once(event: str, amount: int = 1) -> None:
        recorded_events.extend([event] * amount)
        record_event(event, amount)

    queue._record_event_locked = record_event_once
    stream_started = asyncio.Event()
    stream_cancelled = asyncio.Event()

    async def live_stream(**_kwargs):
        try:
            stream_started.set()
            yield {"event": "message", "data": json.dumps({"delta": "first"})}
            await asyncio.Event().wait()
        finally:
            stream_cancelled.set()

    monkeypatch.setattr(chat_stream, "_chat_stream_event_generator", live_stream)
    response = chat_stream._make_queued_stream_response(
        request=SimpleNamespace(is_disconnected=AsyncMock(return_value=False)),
        question="스트리밍 중 연결 해제",
        filters=None,
        style="markdown",
        history=None,
        agent=object(),
        cache_key=None,
        reservation=reservation,
    )

    first_body_sent = asyncio.Event()
    body_messages: list[dict[str, Any]] = []
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/ai/chat/stream",
        "raw_path": b"/ai/chat/stream",
        "query_string": b"",
        "root_path": "",
        "headers": [],
        "server": ("testserver", 80),
        "client": ("testclient", 123),
    }

    async def receive() -> dict[str, Any]:
        await first_body_sent.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        if message["type"] == "http.response.body" and message.get("body"):
            body_messages.append(message)
            first_body_sent.set()

    await response(scope, receive, send)

    assert stream_started.is_set()
    assert stream_cancelled.is_set()
    assert len(body_messages) == 1
    assert reservation.status().state == "cancelled"
    assert recorded_events == ["released"]
    assert _queue_event_sample("released") - released_before == 1


@pytest.mark.asyncio
async def test_queued_stream_records_one_release_after_normal_completion() -> None:
    queue = InMemoryChatQueue(
        rpm_limit=1,
        window_seconds=60,
        max_size=10,
        max_wait_seconds=180,
        status_interval_seconds=1,
    )
    reservation = await queue.reserve()
    released_before = _queue_event_sample("released")
    recorded_events: list[str] = []
    record_event = queue._record_event_locked

    def record_event_once(event: str, amount: int = 1) -> None:
        recorded_events.extend([event] * amount)
        record_event(event, amount)

    queue._record_event_locked = record_event_once

    async def completed_stream(**_kwargs):
        yield {"event": "message", "data": "complete"}

    original_stream = chat_stream._chat_stream_event_generator
    chat_stream._chat_stream_event_generator = completed_stream
    try:
        events = [
            event
            async for event in chat_stream._queued_chat_stream_event_generator(
                request=SimpleNamespace(is_disconnected=AsyncMock(return_value=False)),
                question="정상 완료",
                filters=None,
                style="markdown",
                history=None,
                agent=object(),
                cache_key=None,
                reservation=reservation,
            )
        ]
    finally:
        chat_stream._chat_stream_event_generator = original_stream

    assert events == [{"event": "message", "data": "complete"}]
    assert reservation.status().state == "cancelled"
    assert recorded_events == ["released"]
    assert _queue_event_sample("released") - released_before == 1


@pytest.mark.parametrize("queued", [False, True])
@pytest.mark.asyncio
async def test_queued_response_background_cleans_unstarted_reservation(
    queued: bool,
) -> None:
    queue = InMemoryChatQueue(
        rpm_limit=1,
        window_seconds=60,
        max_size=10,
        max_wait_seconds=180,
        status_interval_seconds=1,
    )
    if queued:
        await queue.reserve()
    reservation = await queue.reserve()
    response = chat_stream._make_queued_stream_response(
        request=SimpleNamespace(is_disconnected=AsyncMock(return_value=False)),
        question="응답 소비 전 연결 해제",
        filters=None,
        style="markdown",
        history=None,
        agent=object(),
        cache_key=None,
        reservation=reservation,
    )

    await response.body_iterator.aclose()

    assert reservation.status().state == ("queued" if queued else "processing")
    assert response.background is not None
    await response.background()

    assert reservation.status().state == "cancelled"
