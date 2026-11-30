import asyncio

import pytest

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


def test_cleanup_expired_cache_blocks_global_without_allow():
    with pytest.raises(ValueError):
        asyncio.run(
            cleanup_expired_cache(
                retention_days=7,
                dry_run=True,
                years=None,
                teams=None,
                allow_global=False,
            )
        )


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
        if sql.lstrip().upper().startswith("SELECT"):
            return _FakeCursor(rows=self.rows)
        return _FakeCursor(rowcount=len(self.rows))

    async def commit(self):
        self.commits += 1


def _make_async_pool(connection):
    """psycopg_pool.AsyncConnectionPool 처럼 connection()이 async CM을 반환하는 fake."""

    class _FakePool:
        def connection(self):
            class _Ctx:
                async def __aenter__(self_inner):
                    return connection

                async def __aexit__(self_inner, exc_type, exc, tb):
                    return False

            return _Ctx()

    return _FakePool()


_FAKE_EXPIRED_ROWS = [
    ("key-1", "SSG", 2025, "COMPLETED", "2025-01-01T00:00:00"),
    ("key-2", "DB", 2025, "FAILED", "2025-01-02T00:00:00"),
]


def test_cleanup_expired_cache_dry_run_uses_async_pool(monkeypatch):
    conn = _FakeAsyncConnection(_FAKE_EXPIRED_ROWS)
    monkeypatch.setattr(
        cleanup_module, "get_connection_pool", lambda: _make_async_pool(conn)
    )

    result = asyncio.run(
        cleanup_expired_cache(retention_days=7, dry_run=True, years=[2025])
    )

    assert result["dry_run"] is True
    assert result["would_delete"] == 2
    assert result["deleted"] == 0
    assert result["scope"]["years"] == [2025]
    # dry-run: SELECT만 실행되고 DELETE/commit 은 없어야 한다.
    assert len(conn.executed) == 1
    assert conn.executed[0][0].lstrip().upper().startswith("SELECT")
    assert conn.executed[0][1] == (7, [2025])
    assert conn.commits == 0


def test_cleanup_expired_cache_execute_deletes_and_commits(monkeypatch):
    conn = _FakeAsyncConnection(_FAKE_EXPIRED_ROWS)
    monkeypatch.setattr(
        cleanup_module, "get_connection_pool", lambda: _make_async_pool(conn)
    )

    result = asyncio.run(
        cleanup_expired_cache(retention_days=7, dry_run=False, years=[2025])
    )

    assert result["dry_run"] is False
    assert result["would_delete"] == 2
    assert result["deleted"] == 2
    assert conn.commits == 1
    assert conn.executed[1][0].lstrip().upper().startswith("DELETE")


def test_sync_with_on_async_pool_raises_ci_error():
    pool = _make_async_pool(_FakeAsyncConnection([]))
    with pytest.raises(
        TypeError, match="does not support the context manager protocol"
    ):
        with pool.connection():  # CI 실패(회귀) 재현: sync with 는 사용할 수 없다.
            pass


def test_main_dry_run_writes_output_and_exits_zero(monkeypatch, tmp_path):
    conn = _FakeAsyncConnection(_FAKE_EXPIRED_ROWS)
    monkeypatch.setattr(
        cleanup_module, "get_connection_pool", lambda: _make_async_pool(conn)
    )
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

    import json

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["status"] == "PASS"
    assert payload["fatal_error"] is None
    assert payload["result"]["would_delete"] == 2
    assert payload["years"] == [2025]
