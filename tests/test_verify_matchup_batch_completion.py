import asyncio
from typing import Any, Dict

import pytest

import app.deps
from scripts import verify_matchup_batch_completion as vm


class _FakeCursor:
    def __init__(self, rows=None):
        self._rows = rows or []

    async def fetchall(self):
        return list(self._rows)


class _FakeAsyncConnection:
    def __init__(self, rows):
        self.rows = rows
        self.executed = []

    async def execute(self, sql, params=None):
        self.executed.append((sql, params))
        return _FakeCursor(rows=self.rows)


def _make_async_pool(connection):
    """psycopg_pool.AsyncConnectionPool 처럼 open/close/connection()을 제공하는 fake."""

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


def _install_pool(monkeypatch, pool):
    monkeypatch.setattr(vm, "get_connection_pool", lambda: pool)
    monkeypatch.setattr(app.deps, "_connection_pool", pool)


def _assert_pool_opened_and_closed(pool):
    assert len(pool.open_calls) == 1
    assert pool.open_calls[0]["kwargs"] == {"wait": True, "timeout": 10.0}
    assert pool.close_calls == 1
    assert app.deps._connection_pool is None


def _async_return(value: Any):
    async def _fake(keys):
        return value

    return _fake


def test_matchup_completion_pass(monkeypatch: Any) -> None:
    report: Dict[str, Any] = {
        "summary": {
            "cases": 1,
            "success": 1,
            "generated": 1,
            "generated_success_count": 1,
            "skipped": 0,
            "skipped_count": 0,
            "failed": 0,
            "in_progress": 0,
            "warning_rate": 0.0,
            "critical_over_limit_rate": 0.0,
            "cache_invalid_year_count": 0,
            "legacy_residual_total": 0,
            "coverage_rate": 1.0,
            "target_years": [2025],
            "game_type": "REGULAR",
        },
        "options": {
            "years": [2025],
        },
        "details": [
            {
                "cache_key": "k1",
                "home_team_id": "SSG",
                "away_team_id": "HH",
                "game_type": "REGULAR",
                "status": "generated",
            }
        ],
    }

    monkeypatch.setattr(
        vm,
        "_collect_db_rows",
        _async_return(
            {
                "k1": {
                    "team_id": "SSG",
                    "year": 2025,
                    "status": "COMPLETED",
                    "prompt_version": "v5_focus",
                    "error_message": "",
                }
            }
        ),
    )

    result = asyncio.run(
        vm._check_report(
            report,
            required_generated_success=1,
            required_years={2025},
            required_game_type="REGULAR",
            required_prompt_version="v5_focus",
            strict_game_type_check=True,
        )
    )

    assert result["status"] == "PASS"


def test_matchup_completion_fail_on_missing_done_event(monkeypatch: Any) -> None:
    report: Dict[str, Any] = {
        "summary": {
            "cases": 1,
            "success": 0,
            "generated": 0,
            "generated_success_count": 0,
            "skipped": 0,
            "skipped_count": 0,
            "failed": 1,
            "in_progress": 0,
            "warning_rate": 0.0,
            "critical_over_limit_rate": 0.0,
            "cache_invalid_year_count": 0,
            "legacy_residual_total": 0,
            "coverage_rate": 0.0,
            "target_years": [2025],
            "game_type": "REGULAR",
        },
        "options": {"years": [2025]},
        "details": [
            {
                "cache_key": "k1",
                "home_team_id": "SSG",
                "away_team_id": "HH",
                "game_type": "REGULAR",
                "status": "failed",
                "reason": "missing_done_event",
            }
        ],
    }

    monkeypatch.setattr(vm, "_collect_db_rows", _async_return({}))
    result = asyncio.run(
        vm._check_report(
            report,
            required_generated_success=1,
            required_years={2025},
            required_game_type="REGULAR",
            required_prompt_version="v5_focus",
            strict_game_type_check=True,
        )
    )

    assert result["status"] == "FAIL"
    assert "runtime:missing_done_event" in result["failure_codes"]


def test_collect_db_rows_opens_queries_and_closes_pool(monkeypatch: Any) -> None:
    conn = _FakeAsyncConnection(
        [("k1", "SSG", 2025, "COMPLETED", "v5_focus", None)],
    )
    pool = _make_async_pool(conn)
    _install_pool(monkeypatch, pool)

    records = asyncio.run(vm._collect_db_rows(["k1", "k2"]))

    assert records == {
        "k1": {
            "team_id": "SSG",
            "year": 2025,
            "status": "COMPLETED",
            "prompt_version": "v5_focus",
            "error_message": "",
        }
    }
    assert len(conn.executed) == 1
    sql, params = conn.executed[0]
    assert sql.lstrip().upper().startswith("SELECT")
    assert "coach_analysis_cache" in sql
    assert params == (["k1", "k2"],)
    _assert_pool_opened_and_closed(pool)


def test_collect_db_rows_empty_keys_does_not_touch_pool(monkeypatch: Any) -> None:
    pool = _make_async_pool(_FakeAsyncConnection([]))
    _install_pool(monkeypatch, pool)

    assert asyncio.run(vm._collect_db_rows([])) == {}

    assert pool.open_calls == []
    assert pool.close_calls == 0


def test_collect_db_rows_error_still_closes_pool(monkeypatch: Any) -> None:
    class _FailingAsyncConnection:
        async def execute(self, sql, params=None):
            raise RuntimeError("Database query failure")

    pool = _make_async_pool(_FailingAsyncConnection())
    _install_pool(monkeypatch, pool)

    with pytest.raises(RuntimeError, match="Database query failure"):
        asyncio.run(vm._collect_db_rows(["k1"]))

    _assert_pool_opened_and_closed(pool)
