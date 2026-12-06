"""Unit and behavioral regression tests for the RAG retrieval lifecycle contract.

Verifies that every PostgreSQL retrieval path in ``bega_AI`` (vector search,
hybrid RRF vector+keyword search, document exact-term fallback, and all three
regulation queries) enforces the exact same allowlist lifecycle policy shared
with ``KBO_playwright``'s ``rag_index_lifecycle`` contract.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import pytest

from app.core import retrieval
from app.core.retrieval_policy import (
    RETRIEVABLE_INDEX_STATUSES,
    active_chunk_visibility_clauses,
    filter_retrievable_chunks,
    is_chunk_row_retrievable,
)
from app.tools.document_query import DocumentQueryTool
from app.tools.regulation_query import RegulationQueryTool


def _eval_sql_visibility(
    sql: str,
    rows: list[dict[str, Any]],
    *,
    now: datetime,
    has_index_status: bool = True,
) -> list[dict[str, Any]]:
    """Simulate PostgreSQL WHERE evaluation for lifecycle predicates in unit tests."""
    normalized = " ".join(sql.split())
    checks_active = "COALESCE(is_active, true) = true" in normalized
    checks_expires = "(expires_at IS NULL OR expires_at > now())" in normalized
    checks_valid_from = "(valid_from IS NULL OR valid_from <= now())" in normalized
    checks_valid_to = "(valid_to IS NULL OR valid_to > now())" in normalized
    checks_tombstone = (
        "COALESCE(LOWER(meta->>'kbo_cleanup_tombstoned'), 'false') <> 'true'"
        in normalized
    )
    checks_index_status = (
        "COALESCE(index_status, 'ACTIVE') IN ('ACTIVE', 'INDEXED')" in normalized
    )

    out: list[dict[str, Any]] = []
    for row in rows:
        if checks_active and row.get("is_active") is False:
            continue
        if (
            checks_expires
            and row.get("expires_at") is not None
            and not (row["expires_at"] > now)
        ):
            continue
        if (
            checks_valid_from
            and row.get("valid_from") is not None
            and not (row["valid_from"] <= now)
        ):
            continue
        if (
            checks_valid_to
            and row.get("valid_to") is not None
            and not (row["valid_to"] > now)
        ):
            continue
        if checks_tombstone:
            meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
            if str(meta.get("kbo_cleanup_tombstoned", "false")).lower() == "true":
                continue
        if has_index_status and checks_index_status:
            status = row.get("index_status")
            effective_status = "ACTIVE" if status is None else status
            if effective_status not in RETRIEVABLE_INDEX_STATUSES:
                continue
        out.append(dict(row))
    return out


class _LifecycleSimCursor:
    def __init__(
        self,
        rows: list[dict[str, Any]],
        *,
        now: datetime,
        has_index_status: bool = True,
    ) -> None:
        self._rows = rows
        self._now = now
        self._has_index_status = has_index_status
        self.executed: list[tuple[str, Any]] = []
        self._last_sql = ""

    async def __aenter__(self) -> "_LifecycleSimCursor":
        return self

    async def __aexit__(self, *_args: Any) -> bool:
        return False

    async def execute(self, sql: str, params: Any = None) -> None:
        self._last_sql = str(sql)
        self.executed.append((self._last_sql, params))

    async def fetchone(self) -> Any:
        if (
            "information_schema.tables" in self._last_sql
            and "rag_chunks" in self._last_sql
        ):
            if "has_index_status" in self._last_sql:
                return {"present": True, "has_index_status": self._has_index_status}
            return {"present": True}
        if (
            "pg_catalog.pg_attribute" in self._last_sql
            and "index_status" in self._last_sql
        ):
            return (self._has_index_status,)
        matched = _eval_sql_visibility(
            self._last_sql,
            self._rows,
            now=self._now,
            has_index_status=self._has_index_status,
        )
        return matched[0] if matched else None

    async def fetchall(self) -> list[dict[str, Any]]:
        return _eval_sql_visibility(
            self._last_sql,
            self._rows,
            now=self._now,
            has_index_status=self._has_index_status,
        )


class _LifecycleSimConnection:
    backend = "postgres"

    def __init__(
        self,
        rows: list[dict[str, Any]],
        *,
        now: datetime,
        has_index_status: bool = True,
    ) -> None:
        self._rows = rows
        self._now = now
        self._has_index_status = has_index_status
        self.cursors: list[_LifecycleSimCursor] = []
        self.closed = False

    def cursor(self, **_kwargs: Any) -> _LifecycleSimCursor:
        cur = _LifecycleSimCursor(
            self._rows,
            now=self._now,
            has_index_status=self._has_index_status,
        )
        self.cursors.append(cur)
        return cur


def _build_lifecycle_fixture(now: datetime) -> list[dict[str, Any]]:
    base = {
        "source_table": "kbo_regulations",
        "title": "FA 보상 규정",
        "content": "FA 보상선수 규정은 다음과 같습니다.",
        "meta": {"regulation_code": "01-1", "category": "player"},
        "similarity": 0.9,
        "combined_score": 0.9,
        "index_status": "ACTIVE",
        "is_active": True,
        "valid_from": None,
        "valid_to": None,
        "expires_at": None,
    }
    return [
        {**base, "id": 1, "source_row_id": "ok-active", "index_status": "ACTIVE"},
        {**base, "id": 2, "source_row_id": "ok-indexed", "index_status": "INDEXED"},
        {
            **base,
            "id": 3,
            "source_row_id": "ok-legacy-null",
            "index_status": None,
            "is_active": None,
        },
        {
            **base,
            "id": 4,
            "source_row_id": "ok-boundary-valid-from-eq",
            "valid_from": now,
            "valid_to": now + timedelta(seconds=60),
            "expires_at": now + timedelta(seconds=60),
        },
        {**base, "id": 10, "source_row_id": "blk-pending", "index_status": "PENDING"},
        {**base, "id": 11, "source_row_id": "blk-deleted", "index_status": "DELETED"},
        {**base, "id": 12, "source_row_id": "blk-purged", "index_status": "PURGED"},
        {
            **base,
            "id": 13,
            "source_row_id": "blk-tombstoned",
            "index_status": "TOMBSTONED",
        },
        {
            **base,
            "id": 14,
            "source_row_id": "blk-delete-pending",
            "index_status": "DELETE_PENDING",
        },
        {**base, "id": 15, "source_row_id": "blk-stale", "index_status": "STALE"},
        {
            **base,
            "id": 16,
            "source_row_id": "blk-reindex",
            "index_status": "REINDEX_REQUIRED",
        },
        {**base, "id": 17, "source_row_id": "blk-inactive", "is_active": False},
        {
            **base,
            "id": 18,
            "source_row_id": "blk-valid-to-expired",
            "valid_to": now - timedelta(seconds=1),
        },
        {
            **base,
            "id": 19,
            "source_row_id": "blk-valid-to-boundary-eq",
            "valid_to": now,
        },
        {
            **base,
            "id": 20,
            "source_row_id": "blk-expires-at-expired",
            "expires_at": now - timedelta(seconds=1),
        },
        {
            **base,
            "id": 21,
            "source_row_id": "blk-expires-at-boundary-eq",
            "expires_at": now,
        },
        {
            **base,
            "id": 22,
            "source_row_id": "blk-valid-from-future",
            "valid_from": now + timedelta(seconds=1),
        },
        {
            **base,
            "id": 23,
            "source_row_id": "blk-partial-tombstone-meta",
            "index_status": "ACTIVE",
            "is_active": True,
            "meta": {
                "regulation_code": "01-1",
                "kbo_cleanup_tombstoned": True,
            },
        },
    ]


EXPECTED_VISIBLE_IDS = [1, 2, 3, 4]


@pytest.fixture(autouse=True)
def _reset_retrieval_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(retrieval, "_rag_chunks_table_exists", True)
    if hasattr(retrieval, "_rag_chunks_index_status_exists"):
        monkeypatch.setattr(retrieval, "_rag_chunks_index_status_exists", None)
    if hasattr(retrieval, "_rag_chunks_index_status_checked_at"):
        monkeypatch.setattr(retrieval, "_rag_chunks_index_status_checked_at", 0.0)
    if hasattr(retrieval, "_rag_chunks_index_status_check_failed_until"):
        monkeypatch.setattr(
            retrieval, "_rag_chunks_index_status_check_failed_until", 0.0
        )


def test_shared_visibility_policy_defines_allowlist_and_temporal_clauses() -> None:
    assert RETRIEVABLE_INDEX_STATUSES == ("ACTIVE", "INDEXED")
    clauses = active_chunk_visibility_clauses(include_index_status=True)
    assert "COALESCE(is_active, true) = true" in clauses
    assert "(expires_at IS NULL OR expires_at > now())" in clauses
    assert "(valid_from IS NULL OR valid_from <= now())" in clauses
    assert "(valid_to IS NULL OR valid_to > now())" in clauses
    assert "COALESCE(index_status, 'ACTIVE') IN ('ACTIVE', 'INDEXED')" in clauses
    assert (
        "COALESCE(LOWER(meta->>'kbo_cleanup_tombstoned'), 'false') <> 'true'" in clauses
    )


def test_python_eligibility_guard_enforces_all_lifecycle_and_boundary_rules() -> None:
    now = datetime(2026, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
    rows = _build_lifecycle_fixture(now)

    eligible = filter_retrievable_chunks(rows, now=now)
    assert [row["id"] for row in eligible] == EXPECTED_VISIBLE_IDS

    # Reactivated row becomes eligible again once status/flags/tombstone are cleared.
    reactivated = {
        "id": 99,
        "index_status": "ACTIVE",
        "is_active": True,
        "valid_from": now - timedelta(minutes=5),
        "valid_to": None,
        "expires_at": None,
        "meta": {"kbo_cleanup_tombstoned": False},
    }
    assert is_chunk_row_retrievable(reactivated, now=now) is True


@pytest.mark.parametrize("keyword", [None, "FA 보상"])
@pytest.mark.asyncio
async def test_similarity_search_vector_and_hybrid_enforce_full_lifecycle(
    keyword: str | None,
) -> None:
    now = datetime.now(timezone.utc)
    rows = _build_lifecycle_fixture(now)
    conn = _LifecycleSimConnection(rows, now=now, has_index_status=True)

    results = await retrieval.similarity_search(
        conn,
        [0.1, 0.2, 0.3],
        limit=20,
        keyword=keyword,
    )

    assert [row["id"] for row in results] == EXPECTED_VISIBLE_IDS
    query_sql = conn.cursors[-1].executed[-1][0]
    for clause in active_chunk_visibility_clauses(include_index_status=True):
        assert clause in query_sql


@pytest.mark.asyncio
async def test_document_exact_search_enforces_same_lifecycle_policy() -> None:
    now = datetime.now(timezone.utc)
    rows = _build_lifecycle_fixture(now)
    conn = _LifecycleSimConnection(rows, now=now, has_index_status=True)
    tool = DocumentQueryTool(
        conn,  # type: ignore[arg-type]
        settings=SimpleNamespace(embed_provider="local"),  # type: ignore[arg-type]
    )

    results = await tool._search_exact_term_documents(
        conn,  # type: ignore[arg-type]
        "fa 보상 규정",
        limit=20,
    )

    assert [row["id"] for row in results] == EXPECTED_VISIBLE_IDS
    query_sql = conn.cursors[-1].executed[-1][0]
    for clause in active_chunk_visibility_clauses(include_index_status=True):
        assert clause in query_sql


@pytest.mark.asyncio
async def test_regulation_search_category_and_validate_enforce_same_lifecycle_policy() -> (
    None
):
    # 1) search_regulation
    now = datetime.now(timezone.utc)
    rows = _build_lifecycle_fixture(now)
    conn_search = _LifecycleSimConnection(rows, now=now, has_index_status=True)
    reg_tool = RegulationQueryTool(conn_search)  # type: ignore[arg-type]
    found_rows, _term = await reg_tool._search_regulation_once(
        conn_search, "FA 보상", limit=20  # type: ignore[arg-type]
    )
    assert found_rows is not None
    assert [row["id"] for row in found_rows] == EXPECTED_VISIBLE_IDS
    for clause in active_chunk_visibility_clauses(include_index_status=True):
        assert clause in conn_search.cursors[-1].executed[-1][0]

    # 2) get_regulation_by_category
    conn_cat = _LifecycleSimConnection(rows, now=now, has_index_status=True)
    reg_tool_cat = RegulationQueryTool(conn_cat)  # type: ignore[arg-type]
    cat_rows = await reg_tool_cat._get_regulation_by_category_once(
        conn_cat, "player", limit=20  # type: ignore[arg-type]
    )
    assert cat_rows is not None
    assert [row["id"] for row in cat_rows] == EXPECTED_VISIBLE_IDS
    for clause in active_chunk_visibility_clauses(include_index_status=True):
        assert clause in conn_cat.cursors[-1].executed[-1][0]

    # 3) validate_regulation_reference — must NOT validate a DELETED/PENDING/expired row
    non_retrievable_only = [r for r in rows if r["id"] not in EXPECTED_VISIBLE_IDS]
    conn_val_blocked = _LifecycleSimConnection(
        non_retrievable_only, now=now, has_index_status=True
    )
    reg_tool_val = RegulationQueryTool(conn_val_blocked)  # type: ignore[arg-type]
    validated = await reg_tool_val._validate_regulation_reference_once(
        conn_val_blocked, "01-1"  # type: ignore[arg-type]
    )
    assert validated is None
    for clause in active_chunk_visibility_clauses(include_index_status=True):
        assert clause in conn_val_blocked.cursors[-1].executed[-1][0]

    conn_val_ok = _LifecycleSimConnection(rows, now=now, has_index_status=True)
    validated_ok = await reg_tool_val._validate_regulation_reference_once(
        conn_val_ok, "01-1"  # type: ignore[arg-type]
    )
    assert validated_ok is not None
    assert validated_ok["id"] == 1


@pytest.mark.asyncio
async def test_pre_010_schema_without_index_status_still_enforces_activity_and_temporal_guards() -> (
    None
):
    now = datetime.now(timezone.utc)
    rows = [
        r
        for r in _build_lifecycle_fixture(now)
        if r["id"] in {1, 3, 4, 17, 18, 19, 20, 21, 22, 23}
    ]
    conn = _LifecycleSimConnection(rows, now=now, has_index_status=False)
    tool = DocumentQueryTool(
        conn,  # type: ignore[arg-type]
        settings=SimpleNamespace(embed_provider="local"),  # type: ignore[arg-type]
    )

    results = await tool._search_exact_term_documents(
        conn,  # type: ignore[arg-type]
        "fa 보상 규정",
        limit=20,
    )

    assert [row["id"] for row in results] == [1, 3, 4]
    query_sql = conn.cursors[-1].executed[-1][0]
    assert "index_status" not in query_sql
    for clause in active_chunk_visibility_clauses(include_index_status=False):
        assert clause in query_sql


@pytest.mark.asyncio
async def test_undefined_column_fallback_strips_only_index_status_and_keeps_other_guards() -> (
    None
):
    from psycopg.errors import UndefinedColumn
    import psycopg

    class _MissingColumnCursor:
        def __init__(self) -> None:
            self.executed: list[str] = []

        async def execute(self, sql: str, params: Any = None) -> None:
            del params
            self.executed.append(str(sql))
            if len(self.executed) == 1:
                raise UndefinedColumn('column "index_status" does not exist')

    conn = SimpleNamespace(
        info=SimpleNamespace(transaction_status=psycopg.pq.TransactionStatus.IDLE)
    )
    cursor = _MissingColumnCursor()
    clauses = active_chunk_visibility_clauses(include_index_status=True)
    sql = "SELECT id FROM rag_chunks WHERE TRUE AND " + " AND ".join(clauses)

    await retrieval.execute_with_index_status_fallback(
        conn, cursor, sql, (), filtered=True
    )

    assert len(cursor.executed) == 2
    retried_sql = cursor.executed[1]
    assert "index_status" not in retried_sql
    for clause in active_chunk_visibility_clauses(include_index_status=False):
        assert clause in retried_sql
    assert retrieval._rag_chunks_index_status_exists is False


@pytest.mark.asyncio
async def test_index_status_column_check_error_fails_closed() -> None:
    class _FailingCursor:
        async def __aenter__(self) -> "_FailingCursor":
            return self

        async def __aexit__(self, *_args: Any) -> bool:
            return False

        async def execute(self, *_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError("transient catalog error")

    class _FailingConn:
        def cursor(self, **_kwargs: Any) -> _FailingCursor:
            return _FailingCursor()

    assert await retrieval.rag_chunks_has_index_status(_FailingConn()) is True
    assert retrieval._rag_chunks_index_status_exists is None
