import asyncio
import json

import pytest

import app.deps
import scripts.cleanup_expired_cache as cleanup_module
from scripts.cleanup_expired_cache import (
    build_where_clause,
    cleanup_expired_cache,
    parse_teams_csv,
    parse_years_csv,
)
from app.tools.team_code_resolver import TeamCodeResolver


def test_parse_years_csv():
    assert parse_years_csv("2025,2024,2025") == [2024, 2025]


def test_parse_teams_csv_resolves_canonical():
    resolver = TeamCodeResolver()
    teams = parse_teams_csv("SSG,sk,두산,OB", resolver)
    assert teams == ["SSG", "DB"]


def test_build_where_clause_includes_filters():
    where, params = build_where_clause(7, [2025], ["SSG", "DB"])
    assert "updated_at < now() - make_interval(days => %s)" in where
    assert "year = ANY(%s)" in where
    assert "UPPER(team_id) = ANY(%s)" in where
    assert params == [7, [2025], ["SSG", "DB"]]


class _FakeCursor:
    def __init__(self, rows=None, rowcount=0):
        self._rows = rows or []
        self.rowcount = rowcount

    async def fetchall(self):
        return list(self._rows)


class _FakeAsyncConnection:
    def __init__(self, rows):
        self.rows = rows
        self.executed = []
        self.commits = 0

    async def execute(self, sql, params=None):
        self.executed.append((sql, params))
        upper = sql.lstrip().upper()
        if upper.startswith("SELECT") or "RETURNING" in upper:
            return _FakeCursor(rows=self.rows, rowcount=len(self.rows))
        return _FakeCursor(rowcount=len(self.rows))

    async def commit(self):
        self.commits += 1


def _make_async_pool(connection):
    """psycopg_pool.AsyncConnectionPool 처럼 open/close 및 connection()을 제공하는 fake."""

    class _FakePool:
        def __init__(self):
            self.connection_instance = connection
            self.open_calls = []
            self.close_calls = 0

        async def open(self, *args, **kwargs):
            self.open_calls.append({"args": args, "kwargs": kwargs})

        async def close(self):
            self.close_calls += 1

        def connection(self):
            class _Ctx:
                async def __aenter__(self_inner):
                    return self.connection_instance

                async def __aexit__(self_inner, exc_type, exc, tb):
                    return False

            return _Ctx()

    return _FakePool()


_FAKE_EXPIRED_ROWS = [
    ("key-1", "SSG", 2025, "COMPLETED", "2025-01-01T00:00:00"),
    ("key-2", "DB", 2025, "FAILED", "2025-01-02T00:00:00"),
]


def test_cleanup_expired_cache_blocks_global_without_allow(monkeypatch):
    pool = _make_async_pool(_FakeAsyncConnection([]))
    monkeypatch.setattr(cleanup_module, "get_connection_pool", lambda: pool)
    monkeypatch.setattr(app.deps, "_connection_pool", pool)

    with pytest.raises(ValueError, match="global cleanup is blocked by default"):
        asyncio.run(
            cleanup_expired_cache(
                retention_days=7,
                dry_run=True,
                years=None,
                teams=None,
                allow_global=False,
            )
        )

    # Global guard must reject before any pool access
    assert len(pool.open_calls) == 0
    assert pool.close_calls == 0
    assert app.deps._connection_pool is pool


def test_cleanup_expired_cache_dry_run_uses_async_pool(monkeypatch):
    conn = _FakeAsyncConnection(_FAKE_EXPIRED_ROWS)
    pool = _make_async_pool(conn)
    monkeypatch.setattr(cleanup_module, "get_connection_pool", lambda: pool)
    monkeypatch.setattr(app.deps, "_connection_pool", pool)

    result = asyncio.run(
        cleanup_expired_cache(retention_days=7, dry_run=True, years=[2025])
    )

    assert result["dry_run"] is True
    assert result["would_delete"] == 2
    assert result["deleted"] == 0
    assert result["scope"]["years"] == [2025]
    # dry-run: SELECT만 실행되고 DELETE는 없어야 한다.
    assert len(conn.executed) == 1
    assert conn.executed[0][0].lstrip().upper().startswith("SELECT")
    assert conn.executed[0][1] == (
        7,
        list(cleanup_module.DEFAULT_EXCLUDED_PROMPT_VERSIONS),
        [2025],
    )
    assert not any(
        sql.lstrip().upper().startswith("DELETE") for sql, _ in conn.executed
    )

    assert len(pool.open_calls) == 1
    assert pool.open_calls[0]["kwargs"] == {"wait": True, "timeout": 10.0}
    assert pool.close_calls == 1
    assert app.deps._connection_pool is None


def test_cleanup_expired_cache_execute_deletes_and_commits(monkeypatch):
    conn = _FakeAsyncConnection(_FAKE_EXPIRED_ROWS)
    pool = _make_async_pool(conn)
    monkeypatch.setattr(cleanup_module, "get_connection_pool", lambda: pool)
    monkeypatch.setattr(app.deps, "_connection_pool", pool)

    result = asyncio.run(
        cleanup_expired_cache(retention_days=7, dry_run=False, years=[2025])
    )

    assert result["dry_run"] is False
    assert result["would_delete"] == 2
    assert result["deleted"] == 2
    # 실제 삭제는 DELETE ... RETURNING 단일 문장이다(SELECT 선조회 없음).
    assert len(conn.executed) == 1
    assert conn.executed[0][0].lstrip().upper().startswith("DELETE")
    assert "RETURNING" in conn.executed[0][0].upper()
    assert result["deleted_keys"] == ["key-1", "key-2"]

    assert len(pool.open_calls) == 1
    assert pool.open_calls[0]["kwargs"] == {"wait": True, "timeout": 10.0}
    assert pool.close_calls == 1
    assert app.deps._connection_pool is None


def test_cleanup_expired_cache_error_propagates_and_closes_pool(monkeypatch):
    class _FailingAsyncConnection:
        async def execute(self, sql, params=None):
            raise RuntimeError("Database query failure")

    conn = _FailingAsyncConnection()
    pool = _make_async_pool(conn)
    monkeypatch.setattr(cleanup_module, "get_connection_pool", lambda: pool)
    monkeypatch.setattr(app.deps, "_connection_pool", pool)

    with pytest.raises(RuntimeError, match="Database query failure"):
        asyncio.run(
            cleanup_expired_cache(retention_days=7, dry_run=False, years=[2025])
        )

    assert len(pool.open_calls) == 1
    assert pool.open_calls[0]["kwargs"] == {"wait": True, "timeout": 10.0}
    assert pool.close_calls == 1
    assert app.deps._connection_pool is None


def test_cleanup_expired_cache_no_expired_rows(monkeypatch):
    conn = _FakeAsyncConnection([])
    pool = _make_async_pool(conn)
    monkeypatch.setattr(cleanup_module, "get_connection_pool", lambda: pool)
    monkeypatch.setattr(app.deps, "_connection_pool", pool)

    result = asyncio.run(
        cleanup_expired_cache(retention_days=7, dry_run=False, years=[2025])
    )

    assert result["deleted"] == 0
    assert result["would_delete"] == 0
    assert len(pool.open_calls) == 1
    assert pool.open_calls[0]["kwargs"] == {"wait": True, "timeout": 10.0}
    assert pool.close_calls == 1
    assert app.deps._connection_pool is None


def test_main_dry_run_writes_output_and_exits_zero(monkeypatch, tmp_path):
    conn = _FakeAsyncConnection(_FAKE_EXPIRED_ROWS)
    pool = _make_async_pool(conn)
    monkeypatch.setattr(cleanup_module, "get_connection_pool", lambda: pool)
    monkeypatch.setattr(app.deps, "_connection_pool", pool)
    output = tmp_path / "out.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "cleanup_expired_cache.py",
            "--days",
            "7",
            "--years",
            "2025",
            "--dry-run",
            "--output",
            str(output),
        ],
    )

    assert cleanup_module.main() == 0

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["status"] == "PASS"
    assert payload["fatal_error"] is None
    assert payload["result"]["would_delete"] == 2
    assert payload["years"] == [2025]
    assert len(pool.open_calls) == 1
    assert pool.open_calls[0]["kwargs"] == {"wait": True, "timeout": 10.0}
    assert pool.close_calls == 1
    assert app.deps._connection_pool is None
