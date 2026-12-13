from __future__ import annotations

import asyncio

import logging
from types import SimpleNamespace
from typing import Any

from app.tools.query_logging import (
    ACTION_GET_REGULATION_BY_CATEGORY,
    ACTION_VALIDATE_REGULATION_REFERENCE,
    REGULATION_QUERY_COMPONENT,
    log_query_empty,
    log_query_error,
    log_query_retry,
    log_query_start,
    log_query_success,
)
from app.tools.regulation_query import RegulationQueryTool


def test_query_logging_redacts_values_details_and_errors(caplog) -> None:
    marker = "SYNTHETIC-PRIVATE-QUERY-8a92"
    logger = logging.getLogger("test.query_logging.redaction")
    caplog.set_level(logging.INFO, logger=logger.name)

    log_query_start(logger, component="C", action="search", value=marker)
    log_query_empty(logger, component="C", action="search", value=marker)
    log_query_retry(logger, component="C", action="search", reason=marker)
    log_query_success(
        logger,
        component="C",
        action="search",
        count=1,
        detail=f"matched_query={marker}",
    )
    log_query_error(logger, component="C", action="search", error=marker)

    assert marker not in caplog.text
    assert "query_chars=" in caplog.text
    assert "reason_chars=" in caplog.text
    assert "detail_present=true" in caplog.text
    assert "error_chars=" in caplog.text


class _FakeCursor:
    def __init__(
        self,
        *,
        fetchone_results: list[Any] | None = None,
        fetchall_results: list[list[dict[str, Any]]] | None = None,
    ) -> None:
        self._fetchone_results = list(fetchone_results or [])
        self._fetchall_results = list(fetchall_results or [])
        self.executed: list[tuple[str, Any]] = []

    async def execute(self, query: str, params: Any = None) -> None:
        self.executed.append((str(query), params))

    async def fetchone(self) -> Any:
        if self._fetchone_results:
            return self._fetchone_results.pop(0)
        return None

    async def fetchall(self) -> list[dict[str, Any]]:
        if self._fetchall_results:
            return self._fetchall_results.pop(0)
        return []

    def close(self) -> None:
        return None

    async def __aenter__(self) -> "_FakeCursor":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        return False


class _FakeConnection:
    def __init__(self, cursors: list[_FakeCursor]) -> None:
        self._cursors = list(cursors)
        self.closed = False

    def cursor(self, row_factory=None):  # noqa: ANN001
        if self._cursors:
            return self._cursors.pop(0)
        return _FakeCursor()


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


def test_row_truthy_value_supports_mapping_and_sequence_rows() -> None:
    tool = RegulationQueryTool(_FakeConnection([]))

    assert tool._row_truthy_value({"present": True}) is True
    assert tool._row_truthy_value({"exists": False}) is False
    assert tool._row_truthy_value((True,)) is True
    assert tool._row_truthy_value(None) is False


def test_get_regulation_by_category_accepts_dict_style_exists_row(monkeypatch) -> None:
    exists_cursor = _FakeCursor(fetchone_results=[{"present": True}])
    search_cursor = _FakeCursor(
        fetchall_results=[
            [
                {
                    "id": 1,
                    "title": "FA 보상선수",
                    "content": "관련 규정",
                    "source_table": "kbo_regulations",
                    "document_type": "rule",
                    "category": "player",
                    "regulation_code": "01-1",
                }
            ]
        ]
    )
    connection = _FakeConnection([exists_cursor, search_cursor])
    tool = RegulationQueryTool(connection)
    monkeypatch.setattr(
        "app.deps.get_rag_connection_pool", lambda: _make_pool(connection)
    )
    monkeypatch.setattr(
        "app.deps.get_connection_pool", lambda: _make_pool(_FakeConnection([]))
    )

    result = asyncio.run(tool.get_regulation_by_category("player", limit=3))

    assert set(result.keys()) == {
        "category",
        "regulations",
        "found",
        "total_found",
        "error",
    }
    assert result["found"] is True
    assert result["error"] is None
    assert result["total_found"] == 1
    assert result["regulations"][0]["title"] == "FA 보상선수"


def test_get_regulation_by_category_returns_error_when_rag_chunks_missing(
    monkeypatch,
    caplog,
) -> None:
    exists_cursor = _FakeCursor(fetchone_results=[{"present": False}])
    connection = _FakeConnection([exists_cursor])
    tool = RegulationQueryTool(connection)
    monkeypatch.setattr(
        "app.deps.get_rag_connection_pool", lambda: _make_pool(connection)
    )
    monkeypatch.setattr(
        "app.deps.get_connection_pool", lambda: _make_pool(_FakeConnection([]))
    )
    caplog.set_level(logging.WARNING)

    result = asyncio.run(tool.get_regulation_by_category("player", limit=3))

    assert (
        f"[{REGULATION_QUERY_COMPONENT}] event=dependency_missing action={ACTION_GET_REGULATION_BY_CATEGORY} dependency=rag_chunks"
        in caplog.text
    )
    assert result["found"] is False
    assert result["error"] == "검색 인덱스(rag_chunks)가 준비되지 않았습니다."


def test_get_regulation_by_category_retries_with_fresh_connection(monkeypatch) -> None:
    primary_conn = SimpleNamespace(closed=False, label="primary")
    first_rag_conn = SimpleNamespace(closed=False, label="first-rag")
    retry_conn = SimpleNamespace(closed=False, label="retry")
    tool = RegulationQueryTool(primary_conn)
    rag_pool = _make_pool(first_rag_conn, retry_conn)
    monkeypatch.setattr("app.deps.get_rag_connection_pool", lambda: rag_pool)
    monkeypatch.setattr(
        "app.deps.get_connection_pool",
        lambda: _make_pool(SimpleNamespace(closed=False, label="cache")),
    )

    calls = []

    async def _fake_lookup(conn, category, limit):
        calls.append((conn, category, limit))
        if conn is first_rag_conn:
            raise RuntimeError("connection is closed")
        return [
            {
                "id": 1,
                "title": "FA 보상선수",
                "content": "관련 규정",
                "source_table": "kbo_regulations",
                "document_type": "rule",
                "category": "player",
                "regulation_code": "01-1",
            }
        ]

    monkeypatch.setattr(tool, "_get_regulation_by_category_once", _fake_lookup)

    result = asyncio.run(tool.get_regulation_by_category("player", limit=2))

    assert calls == [
        (first_rag_conn, "player", 2),
        (retry_conn, "player", 2),
    ]
    assert result["found"] is True
    assert result["regulations"][0]["title"] == "FA 보상선수"


def test_validate_regulation_reference_retries_with_fresh_connection(
    monkeypatch, caplog
) -> None:
    primary_conn = SimpleNamespace(closed=False, label="primary")
    first_rag_conn = SimpleNamespace(closed=False, label="first-rag")
    retry_conn = SimpleNamespace(closed=False, label="retry")
    tool = RegulationQueryTool(primary_conn)
    rag_pool = _make_pool(first_rag_conn, retry_conn)
    monkeypatch.setattr("app.deps.get_rag_connection_pool", lambda: rag_pool)
    monkeypatch.setattr(
        "app.deps.get_connection_pool",
        lambda: _make_pool(SimpleNamespace(closed=False, label="cache")),
    )
    caplog.set_level(logging.INFO)

    calls = []

    async def _fake_validate(conn, regulation_code):
        calls.append((conn, regulation_code))
        if conn is first_rag_conn:
            raise RuntimeError("connection is closed")
        return {
            "id": 7,
            "title": "FA 보상선수",
            "content": "관련 규정",
            "regulation_code": regulation_code,
            "category": "player",
        }

    monkeypatch.setattr(tool, "_validate_regulation_reference_once", _fake_validate)

    result = asyncio.run(tool.validate_regulation_reference("01-1"))

    assert (
        f"[{REGULATION_QUERY_COMPONENT}] event=query_start action={ACTION_VALIDATE_REGULATION_REFERENCE} query_chars=4"
        in caplog.text
    )
    assert (
        f"[{REGULATION_QUERY_COMPONENT}] event=query_retry action={ACTION_VALIDATE_REGULATION_REFERENCE} error_type=RuntimeError"
        in caplog.text
    )
    assert (
        f"[{REGULATION_QUERY_COMPONENT}] event=query_success action={ACTION_VALIDATE_REGULATION_REFERENCE} count=1 detail_present=true"
        in caplog.text
    )
    assert "01-1" not in caplog.text
    assert calls == [
        (first_rag_conn, "01-1"),
        (retry_conn, "01-1"),
    ]
    assert set(result.keys()) == {
        "regulation_code",
        "error",
        "exists",
        "regulation",
    }
    assert result["error"] is None
    assert result["exists"] is True
    assert result["regulation"]["regulation_code"] == "01-1"


def _assert_postgres_lifecycle_filters(query: str) -> None:
    assert "COALESCE(is_active, true) = true" in query
    assert "(expires_at IS NULL OR expires_at > now())" in query
    assert "(valid_from IS NULL OR valid_from <= now())" in query
    assert "(valid_to IS NULL OR valid_to > now())" in query


def test_search_regulation_excludes_inactive_and_out_of_window_chunks() -> None:
    exists_cursor = _FakeCursor(fetchone_results=[{"present": True}])
    search_cursor = _FakeCursor(
        fetchall_results=[
            [
                {
                    "id": 2,
                    "title": "Synthetic regulation",
                    "content": "Synthetic current rule",
                    "source_table": "kbo_regulations",
                    "document_type": "rule",
                }
            ]
        ]
    )
    connection = _FakeConnection([exists_cursor, search_cursor])
    tool = RegulationQueryTool(connection)

    rows, matched_term = asyncio.run(
        tool._search_regulation_once(connection, "synthetic regulation", limit=3)
    )

    assert rows and rows[0]["id"] == 2
    assert matched_term == "synthetic regulation"
    query, params = search_cursor.executed[0]
    _assert_postgres_lifecycle_filters(query)
    assert list(params[0:4]) == ["%synthetic regulation%"] * 4
    assert params[-1] == 3


def test_category_regulations_excludes_inactive_and_out_of_window_chunks() -> None:
    exists_cursor = _FakeCursor(fetchone_results=[{"present": True}])
    search_cursor = _FakeCursor(
        fetchall_results=[
            [
                {
                    "id": 3,
                    "title": "Synthetic category rule",
                    "content": "Synthetic current category rule",
                    "source_table": "kbo_regulations",
                }
            ]
        ]
    )
    connection = _FakeConnection([exists_cursor, search_cursor])
    tool = RegulationQueryTool(connection)

    rows = asyncio.run(
        tool._get_regulation_by_category_once(connection, "basic", limit=4)
    )

    assert rows and rows[0]["id"] == 3
    query, params = search_cursor.executed[0]
    _assert_postgres_lifecycle_filters(query)
    assert len(params) == len(tool.regulation_categories["basic"]) + 1
    assert params[-1] == 4
