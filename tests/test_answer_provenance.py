"""DB-backed answer source identifiers at the chat boundary."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.cache_provenance import build_cache_provenance, restore_cache_provenance
from app.routers import chat_stream

DB_TEAM_SUMMARY = {
    "source_tier": "db",
    "title": None,
    "source_name": "db.team_summary",
    "url": None,
    "published_at": None,
}
DB_STANDINGS = {**DB_TEAM_SUMMARY, "source_name": "team_standings_daily"}


def db_result(**overrides):
    return {
        "answer": "확인된 답변",
        "verified": True,
        "source_tier": "db",
        "data_sources": [
            {"tool": "db.team_summary", "verified": True, "data_points": 2},
            {"tool": "failed", "verified": False, "data_points": 0},
            {"tool": "db.team_summary", "verified": True, "data_points": 2},
        ],
        "answer_sources": [],
        **overrides,
    }


@pytest.mark.parametrize("version", ["1", "2"])
def test_db_sources_in_completion_and_stream(monkeypatch, version):
    app = FastAPI()
    app.include_router(chat_stream.router)
    app.dependency_overrides[chat_stream._get_chat_agent] = lambda: object()
    app.dependency_overrides[chat_stream.require_ai_internal_token] = lambda: None
    app.dependency_overrides[chat_stream.rate_limit_chat_dependency] = lambda: None
    monkeypatch.setattr(
        chat_stream, "_build_static_chat_result", AsyncMock(return_value=db_result())
    )
    monkeypatch.setattr(
        chat_stream, "get_settings", lambda: SimpleNamespace(chat_sse_ping_seconds=15)
    )
    monkeypatch.setattr(
        chat_stream, "build_response_fingerprint", lambda *_a, **_kw: {}
    )
    with TestClient(app) as client:
        completion = client.post("/ai/chat/completion", json={"question": "테스트"})
        assert completion.status_code == 200
        assert completion.json()["answer_sources"] == [DB_TEAM_SUMMARY]
        response = client.post(
            "/ai/chat/stream",
            json={"question": "테스트"},
            headers={"X-AI-Event-Version": version},
        )
        assert response.status_code == 200
        meta = next(
            block
            for block in response.text.replace("\r", "").split("\n\n")
            if "event: " + ("meta" if version == "1" else "chat.meta") in block
        )
        payload = json.loads(
            next(line[6:] for line in meta.splitlines() if line.startswith("data: "))
        )
        if version == "2":
            payload = payload["data"]
        assert payload["answer_sources"] == [DB_TEAM_SUMMARY]


def test_cache_roundtrip_and_no_promotion():
    from app.core.answer_provenance import fill_db_answer_sources

    result = fill_db_answer_sources(db_result())
    restored = restore_cache_provenance(build_cache_provenance(result))
    assert restored["answer_sources"] == [DB_TEAM_SUMMARY]
    assert restored["verified"] is True
    for overrides in [
        {"verified": False},
        {"source_tier": "docs"},
        {"cancelled": True},
        {"error": "temporary_generation_issue"},
        {"fallback_answer_used": True},
        {"data_sources": [{"tool": "failed", "verified": False, "data_points": 1}]},
        {"data_sources": [{"tool": "empty", "verified": True, "data_points": 0}]},
    ]:
        original = db_result(**overrides)
        result = fill_db_answer_sources(original)
        assert result["answer_sources"] == []
        assert result["verified"] is original["verified"]
    assert fill_db_answer_sources(db_result(answer_sources=["existing"]))[
        "answer_sources"
    ] == ["existing"]


@pytest.mark.parametrize("tier", ["db", "canonical_db", "database", " DATABASE "])
def test_verified_database_tier_aliases_preserve_sources(tier):
    from app.core.answer_provenance import fill_db_answer_sources

    result = fill_db_answer_sources(db_result(source_tier=tier))
    assert result["answer_sources"] == [DB_TEAM_SUMMARY]
    assert result["source_tier"] == tier


@pytest.mark.parametrize(
    "source",
    [
        {"tool": "docs", "source_tier": "docs"},
        {"tool": "web_search", "source_tier": "web"},
        {"tool": "failed", "source_tier": "failed"},
        {"tool": "markdown_docs"},
        {"tool": "web_search"},
        {"tool": "failed"},
        {"tool": "static_kbo_faq"},
        {"tool": "internal_static"},
        {"tool": "builtin_latest"},
        {"tool": "operator_data.team"},
        {"tool": "semantic_cache"},
        {"tool": "db.team_summary", "source": "web"},
        {"tool": "db.team_summary", "source": "internal_static"},
        {"tool": "db.team_summary", "source_tier": "unknown"},
    ],
)
def test_mixed_source_entries_do_not_become_db_answer_sources(source):
    from app.core.answer_provenance import fill_db_answer_sources

    result = fill_db_answer_sources(
        db_result(
            data_sources=[
                {"verified": True, "data_points": 1, **source},
                {"tool": "team_standings_daily", "verified": True, "data_points": 1},
            ]
        )
    )
    assert result["answer_sources"] == [DB_STANDINGS]


def test_live_stream_metadata_uses_verified_db_sources(monkeypatch):
    monkeypatch.setattr(chat_stream, "get_settings", lambda: SimpleNamespace())
    monkeypatch.setattr(
        chat_stream, "build_response_fingerprint", lambda *_a, **_kw: {}
    )

    async def upstream():
        yield {"type": "metadata", "data": db_result()}
        yield {"type": "answer_chunk", "content": "확인된 답변"}

    async def collect():
        return [
            event
            async for event in chat_stream._chat_live_event_generator_body(
                request=None,
                question="테스트",
                filters=None,
                style="markdown",
                cache_key=None,
                stream=upstream(),
            )
        ]

    events = asyncio.run(collect())
    meta = json.loads(
        next(event["data"] for event in events if event["event"] == "meta")
    )
    assert meta["answer_sources"] == [DB_TEAM_SUMMARY]
    assert meta["verified"] is True


def _meta_from_events(events):
    meta = json.loads(
        next(event["data"] for event in events if event["event"] == "meta")
    )
    return meta.get("data", meta) if "event" in meta else meta


def _patch_stream_dependencies(monkeypatch):
    monkeypatch.setattr(
        chat_stream,
        "get_settings",
        lambda: SimpleNamespace(
            chat_sse_ping_seconds=15,
            chat_cached_stream_chunk_size=200,
            chat_queue_enabled=False,
        ),
    )
    monkeypatch.setattr(
        chat_stream, "build_response_fingerprint", lambda *_a, **_kw: {}
    )
    monkeypatch.setattr(chat_stream, "record_chat_token_estimate", lambda *a, **k: None)
    monkeypatch.setattr(chat_stream, "_record_cache_by_intent", lambda *a, **k: None)


async def _run_generated_stream(kind, result):
    if kind == "normal":
        generator = chat_stream._chat_event_generator(
            request=None,
            question="테스트",
            filters=None,
            style="markdown",
            result=result,
            error_payload=None,
            cache_key="k" * 32,
        )
    else:

        async def upstream():
            yield {"type": "metadata", "data": result}
            yield {"type": "answer_chunk", "content": "확인된 답변"}

        generator = chat_stream._chat_live_event_generator_body(
            request=None,
            question="테스트",
            filters=None,
            style="markdown",
            cache_key="k" * 32,
            stream=upstream(),
        )
    return [event async for event in generator]


async def _cached_meta(provenance, response_text):
    response = chat_stream._make_cached_sse_response(
        {"response_text": response_text, "provenance": provenance},
        "markdown",
        "k" * 32,
    )
    async for chunk in response.body_iterator:
        if isinstance(chunk, dict) and chunk.get("event") == "meta":
            return json.loads(chunk["data"])
    raise AssertionError("cached response did not emit meta")


@pytest.mark.parametrize("kind", ["normal", "live"])
def test_stream_cache_save_and_cache_hit_keep_same_answer_sources(monkeypatch, kind):
    _patch_stream_dependencies(monkeypatch)
    saved = []

    async def fake_save(**kwargs):
        saved.append(kwargs["provenance"])

    monkeypatch.setattr(chat_stream, "_save_chat_response_caches", fake_save)

    events = asyncio.run(_run_generated_stream(kind, db_result()))
    stream_meta = _meta_from_events(events)
    assert stream_meta["answer_sources"] == [DB_TEAM_SUMMARY]

    assert len(saved) == 1, "stream should save the generated answer to cache"
    restored = restore_cache_provenance(saved[0])
    assert restored["answer_sources"] == stream_meta["answer_sources"]

    hit_meta = asyncio.run(_cached_meta(saved[0], "확인된 답변"))
    assert hit_meta["cached"] is True
    assert hit_meta["answer_sources"] == stream_meta["answer_sources"]
    assert hit_meta["answer_sources"] == [DB_TEAM_SUMMARY]


@pytest.mark.parametrize("kind", ["normal", "live"])
def test_stream_error_does_not_fill_answer_sources(monkeypatch, kind):
    _patch_stream_dependencies(monkeypatch)
    saved = []

    async def fake_save(**kwargs):
        saved.append(kwargs["provenance"])

    monkeypatch.setattr(chat_stream, "_save_chat_response_caches", fake_save)

    if kind == "normal":
        result = db_result()

        async def broken():
            yield "확인된"
            raise RuntimeError("boom")

        result["answer"] = broken()
        events = asyncio.run(_run_generated_stream(kind, result))
    else:

        async def upstream():
            yield {"type": "metadata", "data": db_result()}
            yield {"type": "answer_chunk", "content": "확인된"}
            raise RuntimeError("boom")

        async def collect():
            return [
                event
                async for event in chat_stream._chat_live_event_generator_body(
                    request=None,
                    question="테스트",
                    filters=None,
                    style="markdown",
                    cache_key="k" * 32,
                    stream=upstream(),
                )
            ]

        events = asyncio.run(collect())

    stream_meta = _meta_from_events(events)
    assert stream_meta["answer_sources"] == []
    assert saved == []
