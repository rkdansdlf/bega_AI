"""chat_stream_pipeline 모듈 단위 테스트."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.routers import chat_stream, chat_stream_pipeline


def _make_deps(
    *,
    disconnected: bool = False,
    save_mock: AsyncMock | None = None,
    intent_records: list | None = None,
    token_records: list | None = None,
) -> chat_stream_pipeline.StreamPipelineDeps:
    async def _is_disconnected(_req):
        return disconnected

    async def _render(result, _style):
        return str(result.get("answer") or "")

    async def _default_save(**kwargs):
        if save_mock is not None:
            await save_mock(**kwargs)

    return chat_stream_pipeline.StreamPipelineDeps(
        get_settings_fn=lambda: SimpleNamespace(
            coach_openrouter_model="test-model",
            openrouter_model="test-model",
            gemini_model="gemini-test",
        ),
        request_is_disconnected_fn=_is_disconnected,
        render_answer_fn=_render,
        build_fingerprint_fn=lambda _settings, _source: {"id": "fp-1234"},
        save_response_caches_fn=_default_save,
        record_cache_by_intent_fn=lambda intent, res: (
            intent_records.append((intent, res)) if intent_records is not None else None
        ),
        record_token_estimate_fn=lambda *args, **kwargs: (
            token_records.append(kwargs) if token_records is not None else None
        ),
        log_cancelled_stream_fn=lambda _src: None,
        finalize_perf_payload_fn=lambda raw, first_message_ms=None: {
            **(raw or {}),
            "stream_first_message_ms": first_message_ms,
        },
        public_chat_error_fn=lambda err: (
            err
            if err == "MANUAL_BASEBALL_DATA_REQUIRED"
            else "temporary_generation_issue"
        ),
        temporary_error_event_fn=lambda: {
            "event": "error",
            "data": json.dumps(
                {"message": "temporary_generation_issue", "retryable": True}
            ),
        },
        fill_answer_sources_fn=lambda *_args, **_kwargs: None,
    )


@pytest.mark.asyncio
async def test_chat_event_generator_streams_and_persists_cache():
    save_mock = AsyncMock()
    intent_records: list = []
    token_records: list = []
    deps = _make_deps(
        save_mock=save_mock,
        intent_records=intent_records,
        token_records=token_records,
    )

    events = [
        ev
        async for ev in chat_stream_pipeline.chat_event_generator(
            request=None,
            question="LG 트윈스 팀 타율 알려줘",
            filters=None,
            style="markdown",
            result={
                "answer": "LG 트윈스 팀 타율은 0.281입니다.",
                "intent": "stats_lookup",
                "verified": True,
                "planner_mode": "rag",
            },
            error_payload=None,
            cache_key="abcdef1234567890",
            deps=deps,
        )
    ]

    assert [e["event"] for e in events] == ["status", "message", "meta", "done"]
    meta = json.loads(events[2]["data"])
    assert meta["finish_reason"] == "completed"
    assert meta["cancelled"] is False
    assert meta["fingerprint"] == {"id": "fp-1234"}
    save_mock.assert_awaited_once()
    assert intent_records == [("stats_lookup", "miss")]
    assert len(token_records) == 1


@pytest.mark.asyncio
async def test_chat_live_event_generator_streams_events_and_closes_upstream():
    closed = {"flag": False}

    class _UpstreamStream:
        def __aiter__(self):
            return self

        def __init__(self):
            self._items = iter(
                [
                    {"type": "tool_start", "tool": "kbo_stats"},
                    {"type": "answer_chunk", "content": "KIA 타이거즈는 "},
                    {"type": "answer_chunk", "content": "1위입니다."},
                    {
                        "type": "metadata",
                        "data": {
                            "intent": "standings",
                            "verified": True,
                            "planner_mode": "tool",
                        },
                    },
                ]
            )

        async def __anext__(self):
            try:
                return next(self._items)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

        async def aclose(self):
            closed["flag"] = True

    save_mock = AsyncMock()
    deps = _make_deps(save_mock=save_mock)

    events = [
        ev
        async for ev in chat_stream_pipeline.chat_live_event_generator(
            request=None,
            question="KBO 1위 팀은?",
            filters=None,
            style="markdown",
            cache_key="fedcba9876543210",
            stream=_UpstreamStream(),
            deps=deps,
        )
    ]

    assert closed["flag"] is True
    assert [e["event"] for e in events] == [
        "status",
        "status",
        "message",
        "message",
        "meta",
        "done",
    ]
    assert json.loads(events[1]["data"])["message"] == "kbo_stats 조회 중"
    save_mock.assert_awaited_once()
    assert save_mock.await_args.kwargs["response_text"] == "KIA 타이거즈는 1위입니다."


def test_chat_stream_pipeline_exports_preserved():
    for attr in (
        "_chat_event_generator",
        "_chat_live_event_generator",
        "_chat_live_event_generator_body",
        "_close_live_stream_iterator",
    ):
        assert hasattr(chat_stream, attr), f"Missing attribute on chat_stream: {attr}"


@pytest.mark.asyncio
async def test_live_wrapper_closes_upstream_immediately_on_early_close():
    closed = {"flag": False}

    class _EndlessStream:
        def __aiter__(self):
            return self

        async def __anext__(self):
            return {"type": "answer_chunk", "content": "x"}

        async def aclose(self):
            closed["flag"] = True

    events = chat_stream._chat_live_event_generator(
        request=None,
        question="q",
        filters=None,
        style="markdown",
        cache_key=None,
        stream=_EndlessStream(),
    )
    await events.__anext__()
    await events.__anext__()
    await events.aclose()

    assert closed["flag"] is True
