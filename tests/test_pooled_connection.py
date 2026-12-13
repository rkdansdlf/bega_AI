from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from types import SimpleNamespace

import psycopg

from app.core.exceptions import DBRetrievalError
from app.tools.document_query import DocumentQueryTool
from app.tools.pooled_connection import connection_scope
from app.tools.query_logging import (
    ACTION_SEARCH_DOCUMENTS,
    ACTION_SEARCH_REGULATION,
    DOCUMENT_QUERY_COMPONENT,
    REGULATION_QUERY_COMPONENT,
)
from app.tools.regulation_query import RegulationQueryTool


def _make_pool(*connections):
    pending_connections = iter(connections)

    class _FakePool:
        def connection(self):
            connection = next(pending_connections)

            class _Ctx:
                async def __aenter__(self_inner):
                    return connection

                async def __aexit__(self_inner, exc_type, exc, tb):
                    return False

            return _Ctx()

    return _FakePool()


def test_connection_scope_uses_pool_when_primary_connection_is_closed(monkeypatch):
    primary_conn = SimpleNamespace(closed=True)
    pooled_conn = SimpleNamespace(closed=False, label="pooled")
    monkeypatch.setattr("app.deps.get_connection_pool", lambda: _make_pool(pooled_conn))

    async def _run():
        async with connection_scope(primary_conn) as conn:
            assert conn is pooled_conn

    asyncio.run(_run())


def test_document_query_tool_retries_with_fresh_connection(monkeypatch, caplog):
    primary_conn = SimpleNamespace(closed=False, label="primary")
    first_rag_conn = SimpleNamespace(closed=False, label="first-rag")
    retry_conn = SimpleNamespace(closed=False, label="retry")
    cache_conn = SimpleNamespace(closed=False, label="cache")
    tool = DocumentQueryTool(primary_conn)
    rag_pool = _make_pool(first_rag_conn, retry_conn)
    monkeypatch.setattr("app.deps.get_rag_connection_pool", lambda: rag_pool)
    monkeypatch.setattr("app.deps.get_connection_pool", lambda: _make_pool(cache_conn))
    caplog.set_level(logging.INFO)

    calls = []
    retry_error_marker = "SYNTHETIC-PRIVATE-RETRY-ERROR-214c"

    async def _fake_search(conn, query, limit):
        calls.append((conn, query, limit))
        if conn is first_rag_conn:
            raise RuntimeError(f"connection is closed {retry_error_marker}")
        return [{"title": "규정", "content": "설명", "source_table": "markdown_docs"}]

    monkeypatch.setattr(tool, "_search_documents_once", _fake_search)

    result = asyncio.run(tool.search_documents("테스트", limit=3))

    assert (
        f"[{DOCUMENT_QUERY_COMPONENT}] event=query_start action={ACTION_SEARCH_DOCUMENTS} query_chars=3"
        in caplog.text
    )
    assert (
        f"[{DOCUMENT_QUERY_COMPONENT}] event=query_retry action={ACTION_SEARCH_DOCUMENTS} error_type=RuntimeError"
        in caplog.text
    )
    assert "테스트" not in caplog.text
    assert retry_error_marker not in caplog.text
    assert (
        f"[{DOCUMENT_QUERY_COMPONENT}] event=query_success action={ACTION_SEARCH_DOCUMENTS} count=1"
        in caplog.text
    )
    assert calls == [
        (first_rag_conn, "테스트", 3),
        (retry_conn, "테스트", 3),
    ]
    assert set(result.keys()) == {
        "query",
        "documents",
        "found",
        "error",
        "source",
        "source_tables",
    }
    assert result["found"] is True
    assert result["error"] is None
    assert result["source"] == "verified_docs"
    assert result["source_tables"] == [
        "markdown_docs",
        "kbo_definitions",
        "kbo_regulations",
    ]
    assert result["documents"][0]["title"] == "규정"


def test_document_query_tool_reuses_query_embedding_cache(monkeypatch):
    tool = DocumentQueryTool(
        SimpleNamespace(closed=False),
        settings=SimpleNamespace(embed_provider="local", embed_model="stub"),
    )
    calls = {"count": 0}

    async def _fake_embed_query(query, settings):
        calls["count"] += 1
        return [0.1, 0.2, 0.3]

    monkeypatch.setattr("app.tools.document_query.async_embed_query", _fake_embed_query)

    first = asyncio.run(tool._embed_query("  테스트 질의 "))
    second = asyncio.run(tool._embed_query("테스트   질의"))

    assert calls["count"] == 1
    assert first == second


def test_document_query_tool_uses_exact_term_fallback_on_similarity_timeout(
    monkeypatch,
):
    tool = DocumentQueryTool(
        SimpleNamespace(closed=False),
        settings=SimpleNamespace(embed_provider="local", embed_model="stub"),
    )
    similarity_calls = []

    async def _fake_embed_query(query):
        return [0.1, 0.2, 0.3]

    monkeypatch.setattr(tool, "_embed_query", _fake_embed_query)

    async def _fake_similarity_search(
        conn,
        embedding,
        *,
        limit,
        keyword=None,
        filters=None,
        settings=None,
        intent="",
        **kwargs,
    ):
        similarity_calls.append(keyword)
        raise DBRetrievalError(
            "pgvector query timed out",
            cause=psycopg.errors.QueryCanceled("statement timeout"),
        )

    monkeypatch.setattr("app.core.retrieval.similarity_search", _fake_similarity_search)

    async def _fake_exact_term(conn, query_lower, limit):
        return [
            {
                "title": "WHIP 설명",
                "content": "설명",
                "source_table": "markdown_docs",
                "source_row_id": "doc-1",
                "meta": {},
                "similarity": 1.0,
                "combined_score": 1.0,
            }
        ]

    monkeypatch.setattr(tool, "_search_exact_term_documents", _fake_exact_term)

    docs = asyncio.run(
        tool._search_documents_once(SimpleNamespace(), "WHIP 뜻이 뭐야?", limit=1)
    )

    assert similarity_calls == ["WHIP 뜻이 뭐야?", None]
    assert len(docs) == 1
    assert docs[0]["title"] == "WHIP 설명"


def test_document_similarity_timeout_does_not_log_query(monkeypatch, caplog):
    tool = DocumentQueryTool(
        SimpleNamespace(closed=False),
        settings=SimpleNamespace(embed_provider="local", embed_model="stub"),
    )
    private_query = "SYNTHETIC-PRIVATE-RAG-QUERY-31c8"
    caplog.set_level(logging.WARNING, logger="app.tools.document_query")

    async def _timeout(*args, **kwargs):
        raise DBRetrievalError(
            "pgvector query timed out",
            cause=psycopg.errors.QueryCanceled("statement timeout"),
        )

    monkeypatch.setattr(
        "app.tools.document_query.similarity_search_with_fallback", _timeout
    )

    docs = asyncio.run(
        tool._search_similarity_documents(
            SimpleNamespace(),
            [0.1, 0.2],
            query=private_query,
            limit=3,
            keyword=private_query,
        )
    )

    assert docs == []
    assert private_query not in caplog.text
    assert "similarity search timed out" in caplog.text
    assert f"query_chars={len(private_query)}" in caplog.text
    assert "hybrid=True" in caplog.text


def test_regulation_query_tool_retries_with_fresh_connection(monkeypatch, caplog):
    primary_conn = SimpleNamespace(closed=False, label="primary")
    first_rag_conn = SimpleNamespace(closed=False, label="first-rag")
    retry_conn = SimpleNamespace(closed=False, label="retry")
    cache_conn = SimpleNamespace(closed=False, label="cache")
    tool = RegulationQueryTool(primary_conn)
    rag_pool = _make_pool(first_rag_conn, retry_conn)
    monkeypatch.setattr("app.deps.get_rag_connection_pool", lambda: rag_pool)
    monkeypatch.setattr("app.deps.get_connection_pool", lambda: _make_pool(cache_conn))
    caplog.set_level(logging.INFO)

    calls = []

    async def _fake_search(conn, query, limit):
        calls.append((conn, query, limit))
        if conn is first_rag_conn:
            raise RuntimeError("connection is closed")
        return (
            [
                {
                    "id": 1,
                    "title": "FA 보상선수",
                    "content": "규정 본문",
                    "category": "player",
                }
            ],
            "FA 보상선수",
        )

    monkeypatch.setattr(tool, "_search_regulation_once", _fake_search)

    result = asyncio.run(tool.search_regulation("FA 보상선수", limit=2))

    assert (
        f"[{REGULATION_QUERY_COMPONENT}] event=query_start action={ACTION_SEARCH_REGULATION} query_chars=7"
        in caplog.text
    )
    assert (
        f"[{REGULATION_QUERY_COMPONENT}] event=query_retry action={ACTION_SEARCH_REGULATION} error_type=RuntimeError"
        in caplog.text
    )
    assert (
        f"[{REGULATION_QUERY_COMPONENT}] event=query_success action={ACTION_SEARCH_REGULATION} count=1 detail_present=true"
        in caplog.text
    )
    assert "FA 보상선수" not in caplog.text
    assert calls == [
        (first_rag_conn, "FA 보상선수", 2),
        (retry_conn, "FA 보상선수", 2),
    ]
    assert set(result.keys()) == {
        "query",
        "regulations",
        "found",
        "total_found",
        "categories",
        "error",
        "matched_query",
    }
    assert result["found"] is True
    assert result["error"] is None
    assert result["total_found"] == 1
    assert result["categories"] == ["player"]
    assert result["matched_query"] == "FA 보상선수"
    assert result["regulations"][0]["title"] == "FA 보상선수"


def test_regulation_category_search_uses_rag_pool_for_initial_and_retry_connections(
    monkeypatch,
):
    primary_conn = SimpleNamespace(closed=False, label="primary")
    first_rag_conn = SimpleNamespace(closed=False, label="first-rag")
    retry_conn = SimpleNamespace(closed=False, label="retry")
    cache_conn = SimpleNamespace(closed=False, label="cache")
    tool = RegulationQueryTool(primary_conn)
    rag_pool = _make_pool(first_rag_conn, retry_conn)
    monkeypatch.setattr("app.deps.get_rag_connection_pool", lambda: rag_pool)
    monkeypatch.setattr("app.deps.get_connection_pool", lambda: _make_pool(cache_conn))

    calls = []

    async def _fake_search(conn, category, limit):
        calls.append((conn, category, limit))
        if conn is retry_conn:
            return [{"id": 1, "title": "Synthetic rule", "category": category}]
        raise RuntimeError("connection is closed")

    monkeypatch.setattr(tool, "_get_regulation_by_category_once", _fake_search)

    result = asyncio.run(tool.get_regulation_by_category("player", limit=2))

    assert calls == [
        (first_rag_conn, "player", 2),
        (retry_conn, "player", 2),
    ]
    assert result["found"] is True
    assert result["regulations"][0]["title"] == "Synthetic rule"


def test_regulation_reference_validation_uses_rag_pool_for_initial_and_retry_connections(
    monkeypatch,
):
    primary_conn = SimpleNamespace(closed=False, label="primary")
    first_rag_conn = SimpleNamespace(closed=False, label="first-rag")
    retry_conn = SimpleNamespace(closed=False, label="retry")
    cache_conn = SimpleNamespace(closed=False, label="cache")
    tool = RegulationQueryTool(primary_conn)
    rag_pool = _make_pool(first_rag_conn, retry_conn)
    monkeypatch.setattr("app.deps.get_rag_connection_pool", lambda: rag_pool)
    monkeypatch.setattr("app.deps.get_connection_pool", lambda: _make_pool(cache_conn))

    calls = []

    async def _fake_validate(conn, regulation_code):
        calls.append((conn, regulation_code))
        if conn is retry_conn:
            return {"id": 1, "regulation_code": regulation_code}
        raise RuntimeError("connection is closed")

    monkeypatch.setattr(tool, "_validate_regulation_reference_once", _fake_validate)

    result = asyncio.run(tool.validate_regulation_reference("01-1"))

    assert calls == [
        (first_rag_conn, "01-1"),
        (retry_conn, "01-1"),
    ]
    assert result["exists"] is True
    assert result["regulation"]["regulation_code"] == "01-1"


_EXACT_SEARCH_NOW = datetime(2026, 10, 19, tzinfo=timezone.utc)


class _ExactTermCursor:
    def __init__(self, connection):
        self.connection = connection

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    async def execute(self, query, params):
        self.connection.last_query = query
        self.connection.last_params = params

    async def fetchall(self):
        query = self.connection.last_query.lower()
        lifecycle_query = query.replace("r.", "")
        rows = list(self.connection.rows)
        if "coalesce(is_active, true) = true" in lifecycle_query:
            rows = [row for row in rows if row["is_active"] is not False]
        if "(expires_at is null or expires_at > now())" in lifecycle_query:
            rows = [
                row
                for row in rows
                if row["expires_at"] is None or row["expires_at"] > _EXACT_SEARCH_NOW
            ]
        if "(valid_from is null or valid_from <= now())" in lifecycle_query:
            rows = [
                row
                for row in rows
                if row["valid_from"] is None or row["valid_from"] <= _EXACT_SEARCH_NOW
            ]
        if "(valid_to is null or valid_to > now())" in lifecycle_query:
            rows = [
                row
                for row in rows
                if row["valid_to"] is None or row["valid_to"] > _EXACT_SEARCH_NOW
            ]
        return rows


class _ExactTermConnection:
    def __init__(self, rows):
        self.rows = rows
        self.last_query = ""
        self.last_params = ()

    def cursor(self, **_kwargs):
        return _ExactTermCursor(self)


def _exact_term_row(row_id, **overrides):
    row = {
        "id": row_id,
        "title": "synthetic exact match",
        "content": "synthetic exact match",
        "source_table": "kbo_regulations",
        "source_row_id": f"synthetic-{row_id}",
        "meta": {},
        "is_active": True,
        "expires_at": None,
        "valid_from": None,
        "valid_to": None,
    }
    row.update(overrides)
    return row


def test_document_exact_term_search_excludes_inactive_and_out_of_window_rows():
    connection = _ExactTermConnection(
        [
            _exact_term_row(1),
            _exact_term_row(2, is_active=False),
            _exact_term_row(3, expires_at=datetime(2026, 10, 18, tzinfo=timezone.utc)),
            _exact_term_row(4, valid_from=datetime(2026, 10, 20, tzinfo=timezone.utc)),
            _exact_term_row(5, valid_to=datetime(2026, 10, 18, tzinfo=timezone.utc)),
        ]
    )
    tool = DocumentQueryTool(
        connection,
        settings=SimpleNamespace(),
    )

    rows = asyncio.run(
        tool._search_exact_term_documents(connection, "synthetic exact match", limit=10)
    )

    assert [row["id"] for row in rows] == [1]
    query = connection.last_query.lower()
    assert "coalesce(is_active, true) = true" in query
    assert "(expires_at is null or expires_at > now())" in query
    assert "(valid_from is null or valid_from <= now())" in query
    assert "(valid_to is null or valid_to > now())" in query


def test_document_exact_term_search_does_not_bypass_lifecycle_filter_when_disabled():
    connection = _ExactTermConnection(
        [
            _exact_term_row(1),
            _exact_term_row(2, is_active=False),
            _exact_term_row(3, expires_at=datetime(2026, 10, 18, tzinfo=timezone.utc)),
        ]
    )
    tool = DocumentQueryTool(
        connection,
        settings=SimpleNamespace(rag_retrieval_active_filter_enabled=False),
    )

    rows = asyncio.run(
        tool._search_exact_term_documents(connection, "synthetic exact match", limit=10)
    )

    assert [row["id"] for row in rows] == [1]
    query = connection.last_query.lower()
    assert "coalesce(is_active, true) = true" in query
    assert "(expires_at is null or expires_at > now())" in query
    assert "(valid_from is null or valid_from <= now())" in query
    assert "(valid_to is null or valid_to > now())" in query


def test_document_exact_term_search_respects_inline_active_generation(
    monkeypatch,
):
    async def active_generation(*_args, **_kwargs):
        return SimpleNamespace(
            generation_id="active-synthetic-v2",
            signature=("synthetic-model-v2", 3, 2),
        )

    monkeypatch.setattr("app.core.retrieval.get_active_generation", active_generation)
    connection = _ExactTermConnection([_exact_term_row(1)])
    tool = DocumentQueryTool(
        connection,
        settings=SimpleNamespace(
            rag_embedding_store="inline",
            rag_generation_gate_enabled=True,
            rag_generation_cache_ttl_s=0,
            rag_retrieval_active_filter_enabled=True,
        ),
    )

    rows = asyncio.run(
        tool._search_exact_term_documents(connection, "synthetic exact match", limit=10)
    )

    assert [row["id"] for row in rows] == [1]
    query = connection.last_query.lower()
    assert "embedding_model = %s" in query
    assert "embedding_dim = %s" in query
    assert "embedding_version = %s" in query
    assert connection.last_params[1:4] == ["synthetic-model-v2", 3, 2]


def test_document_exact_term_search_joins_active_physical_generation(
    monkeypatch,
):
    async def active_generation(*_args, **_kwargs):
        return SimpleNamespace(
            generation_id="active-synthetic-v2",
            signature=("synthetic-model-v2", 3, 2),
            embedding_dim=3,
            index_ready=True,
        )

    monkeypatch.setattr("app.core.retrieval.get_active_generation", active_generation)
    connection = _ExactTermConnection(
        [
            _exact_term_row(1),
            _exact_term_row(2, is_active=False),
            _exact_term_row(3, expires_at=datetime(2026, 10, 18, tzinfo=timezone.utc)),
            _exact_term_row(4, valid_from=datetime(2026, 10, 20, tzinfo=timezone.utc)),
            _exact_term_row(5, valid_to=datetime(2026, 10, 18, tzinfo=timezone.utc)),
        ]
    )
    tool = DocumentQueryTool(
        connection,
        settings=SimpleNamespace(
            rag_embedding_store="generations",
            rag_generation_gate_enabled=False,
            rag_generation_cache_ttl_s=0,
            rag_retrieval_active_filter_enabled=True,
        ),
    )

    rows = asyncio.run(
        tool._search_exact_term_documents(connection, "synthetic exact match", limit=10)
    )

    assert [row["id"] for row in rows] == [1]
    query = connection.last_query.lower()
    assert "join rag_chunk_embeddings e" in query
    assert "e.generation_id = %s" in query
    assert "e.content_hash is not distinct from r.content_hash" in query
    assert "coalesce(r.is_active, true) = true" in query
    assert "(r.expires_at is null or r.expires_at > now())" in query
    assert "(r.valid_from is null or r.valid_from <= now())" in query
    assert "(r.valid_to is null or r.valid_to > now())" in query
    assert connection.last_params[:2] == [
        "active-synthetic-v2",
        ["markdown_docs", "kbo_definitions", "kbo_regulations"],
    ]
