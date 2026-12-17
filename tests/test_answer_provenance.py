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
        assert completion.json()["answer_sources"] == ["db.team_summary"]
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
        assert payload["answer_sources"] == ["db.team_summary"]


def test_cache_roundtrip_and_no_promotion():
    from app.core.answer_provenance import fill_db_answer_sources

    result = fill_db_answer_sources(db_result())
    restored = restore_cache_provenance(build_cache_provenance(result))
    assert restored["answer_sources"] == ["db.team_summary"]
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


@pytest.mark.parametrize(
    "source",
    [
        {"tool": "docs", "source_tier": "docs"},
        {"tool": "web_search", "source_tier": "web"},
        {"tool": "failed", "source_tier": "failed"},
        {"tool": "markdown_docs"},
        {"tool": "web_search"},
        {"tool": "failed"},
        {"tool": "db.team_summary", "source": "web"},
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
    assert result["answer_sources"] == ["team_standings_daily"]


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
    assert meta["answer_sources"] == ["db.team_summary"]
    assert meta["verified"] is True
