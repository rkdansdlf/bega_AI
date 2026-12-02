import asyncio

import pytest

import app.deps
import scripts.apply_manual_starters as starters_module
from scripts.apply_manual_starters import (
    GameStarterSnapshot,
    StarterUpdatePlan,
    _apply_updates,
    _fetch_existing_games,
    build_update_plan,
    parse_manual_starter_inputs,
)


class _FakeAsyncCursor:
    def __init__(self, conn, rows=None, fail=False):
        self._conn = conn
        self._rows = rows or []
        self._fail = fail
        self.rowcount = 0

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def execute(self, sql, params=None):
        self._conn.executed.append((sql, params))
        if self._fail:
            raise RuntimeError("Database query failure")
        self.rowcount = 1

    async def fetchall(self):
        return list(self._rows)


class _FakeAsyncConnection:
    def __init__(self, rows=None, fail=False):
        self.rows = rows or []
        self.fail = fail
        self.executed = []
        self.cursor_kwargs = []
        self.commits = 0

    def cursor(self, *args, **kwargs):
        self.cursor_kwargs.append(kwargs)
        return _FakeAsyncCursor(self, rows=self.rows, fail=self.fail)

    async def commit(self):
        self.commits += 1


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
    # The script imports get_connection_pool lazily from app.deps inside each helper.
    monkeypatch.setattr(app.deps, "get_connection_pool", lambda: pool)
    monkeypatch.setattr(app.deps, "_connection_pool", pool)


def _assert_pool_opened_and_closed(pool):
    assert len(pool.open_calls) == 1
    assert pool.open_calls[0]["kwargs"] == {"wait": True, "timeout": 10.0}
    assert pool.close_calls == 1
    assert app.deps._connection_pool is None


def _plan(game_id="20260424KTSK0", changed=True):
    return StarterUpdatePlan(
        row_number=2,
        game_id=game_id,
        game_date="2026-04-24",
        home_team_id="SSG",
        away_team_id="KT",
        current_home_pitcher="",
        current_away_pitcher="",
        new_home_pitcher="김광현",
        new_away_pitcher="쿠에바스",
        changed=changed,
    )


def _existing(**overrides):
    base = {
        "game_id": "20260424KTSK0",
        "game_date": "2026-04-24",
        "game_status": "SCHEDULED",
        "home_team_id": "SSG",
        "away_team_id": "KT",
        "home_pitcher": "",
        "away_pitcher": "",
    }
    base.update(overrides)
    return GameStarterSnapshot(**base)


def test_parse_manual_starter_inputs_skips_empty_template_row():
    inputs, issues = parse_manual_starter_inputs(
        [
            {
                "game_id": "20260424KTSK0",
                "home_pitcher": "",
                "away_pitcher": "",
            }
        ]
    )

    assert inputs == []
    assert [(item.severity, item.code) for item in issues] == [
        ("warning", "empty_starter_pair")
    ]


def test_parse_manual_starter_inputs_rejects_incomplete_pair():
    inputs, issues = parse_manual_starter_inputs(
        [
            {
                "game_id": "20260424KTSK0",
                "home_pitcher": "김광현",
                "away_pitcher": "",
            }
        ]
    )

    assert inputs == []
    assert [(item.severity, item.code) for item in issues] == [
        ("error", "incomplete_starter_pair")
    ]


def test_build_update_plan_for_missing_scheduled_starters():
    inputs, parse_issues = parse_manual_starter_inputs(
        [
            {
                "game_id": "20260424KTSK0",
                "game_date": "2026-04-24",
                "home_team_id": "SSG",
                "away_team_id": "KT",
                "home_pitcher": "김광현",
                "away_pitcher": "고영표",
            }
        ]
    )
    plans, plan_issues = build_update_plan(
        inputs,
        {"20260424KTSK0": _existing()},
    )

    assert parse_issues == []
    assert plan_issues == []
    assert len(plans) == 1
    assert plans[0].changed is True
    assert plans[0].new_home_pitcher == "김광현"
    assert plans[0].new_away_pitcher == "고영표"


def test_build_update_plan_rejects_team_mismatch():
    inputs, _issues = parse_manual_starter_inputs(
        [
            {
                "game_id": "20260424KTSK0",
                "home_team_id": "HH",
                "away_team_id": "KT",
                "home_pitcher": "김광현",
                "away_pitcher": "고영표",
            }
        ]
    )
    plans, issues = build_update_plan(
        inputs,
        {"20260424KTSK0": _existing()},
    )

    assert plans == []
    assert [(item.severity, item.code) for item in issues] == [
        ("error", "home_team_mismatch")
    ]


def test_build_update_plan_requires_overwrite_flag():
    inputs, _issues = parse_manual_starter_inputs(
        [
            {
                "game_id": "20260424KTSK0",
                "home_team_id": "SSG",
                "away_team_id": "KT",
                "home_pitcher": "김광현",
                "away_pitcher": "고영표",
            }
        ]
    )
    plans, issues = build_update_plan(
        inputs,
        {
            "20260424KTSK0": _existing(
                home_pitcher="다른선발",
                away_pitcher="고영표",
            )
        },
    )

    assert plans == []
    assert [(item.severity, item.code) for item in issues] == [
        ("error", "starter_overwrite_requires_flag")
    ]


def test_build_update_plan_allows_overwrite_with_flag():
    inputs, _issues = parse_manual_starter_inputs(
        [
            {
                "game_id": "20260424KTSK0",
                "home_team_id": "SSG",
                "away_team_id": "KT",
                "home_pitcher": "김광현",
                "away_pitcher": "고영표",
            }
        ]
    )
    plans, issues = build_update_plan(
        inputs,
        {
            "20260424KTSK0": _existing(
                home_pitcher="다른선발",
                away_pitcher="고영표",
            )
        },
        allow_overwrite=True,
    )

    assert issues == []
    assert len(plans) == 1
    assert plans[0].changed is True


def test_fetch_existing_games_opens_queries_and_closes_pool(monkeypatch):
    conn = _FakeAsyncConnection(
        rows=[
            {
                "game_id": "20260424KTSK0",
                "game_date": "2026-04-24",
                "game_status": "scheduled",
                "home_team": "SSG",
                "away_team": "KT",
                "home_pitcher": None,
                "away_pitcher": "",
            }
        ]
    )
    pool = _make_async_pool(conn)
    _install_pool(monkeypatch, pool)

    snapshots = asyncio.run(_fetch_existing_games(["20260424KTSK0"]))

    assert snapshots == {
        "20260424KTSK0": GameStarterSnapshot(
            game_id="20260424KTSK0",
            game_date="2026-04-24",
            game_status="SCHEDULED",
            home_team_id="SSG",
            away_team_id="KT",
            home_pitcher="",
            away_pitcher="",
        )
    }
    assert len(conn.executed) == 1
    sql, params = conn.executed[0]
    assert sql.lstrip().upper().startswith("SELECT")
    assert params == (["20260424KTSK0"],)
    _assert_pool_opened_and_closed(pool)


def test_fetch_existing_games_empty_ids_does_not_touch_pool(monkeypatch):
    pool = _make_async_pool(_FakeAsyncConnection())
    _install_pool(monkeypatch, pool)

    assert asyncio.run(_fetch_existing_games([])) == {}

    assert pool.open_calls == []
    assert pool.close_calls == 0


def test_fetch_existing_games_error_still_closes_pool(monkeypatch):
    pool = _make_async_pool(_FakeAsyncConnection(fail=True))
    _install_pool(monkeypatch, pool)

    with pytest.raises(RuntimeError, match="Database query failure"):
        asyncio.run(_fetch_existing_games(["20260424KTSK0"]))

    _assert_pool_opened_and_closed(pool)


def test_apply_updates_runs_update_sql_for_changed_plans(monkeypatch):
    conn = _FakeAsyncConnection()
    pool = _make_async_pool(conn)
    _install_pool(monkeypatch, pool)

    applied = asyncio.run(
        _apply_updates(
            [
                _plan("20260424KTSK0"),
                _plan("20260425KTSK0", changed=False),
                _plan("20260426KTSK0"),
            ]
        )
    )

    assert applied == 2
    assert len(conn.executed) == 2
    for sql, _params in conn.executed:
        assert sql.lstrip().upper().startswith("UPDATE GAME")
    assert [params for _sql, params in conn.executed] == [
        ("김광현", "쿠에바스", "20260424KTSK0"),
        ("김광현", "쿠에바스", "20260426KTSK0"),
    ]
    _assert_pool_opened_and_closed(pool)


def test_apply_updates_without_changes_does_not_touch_pool(monkeypatch):
    pool = _make_async_pool(_FakeAsyncConnection())
    _install_pool(monkeypatch, pool)

    assert asyncio.run(_apply_updates([_plan(changed=False)])) == 0

    assert pool.open_calls == []
    assert pool.close_calls == 0


def test_apply_updates_error_still_closes_pool(monkeypatch):
    pool = _make_async_pool(_FakeAsyncConnection(fail=True))
    _install_pool(monkeypatch, pool)

    with pytest.raises(RuntimeError, match="Database query failure"):
        asyncio.run(_apply_updates([_plan()]))

    _assert_pool_opened_and_closed(pool)


def test_main_dry_run_does_not_apply(monkeypatch, tmp_path):
    csv_path = tmp_path / "starters.csv"
    csv_path.write_text(
        "game_id,home_pitcher,away_pitcher\n20260424KTSK0,김광현,쿠에바스\n",
        encoding="utf-8",
    )

    async def _fake_fetch(game_ids):
        return {
            "20260424KTSK0": GameStarterSnapshot(
                game_id="20260424KTSK0",
                game_date="2026-04-24",
                game_status="SCHEDULED",
                home_team_id="SSG",
                away_team_id="KT",
                home_pitcher="",
                away_pitcher="",
            )
        }

    apply_calls = []

    async def _fake_apply(plans):
        apply_calls.append(plans)
        return len(plans)

    monkeypatch.setattr(starters_module, "_fetch_existing_games", _fake_fetch)
    monkeypatch.setattr(starters_module, "_apply_updates", _fake_apply)

    rc = starters_module.main([str(csv_path), "--output-dir", str(tmp_path / "out")])

    assert rc == 0
    assert apply_calls == []
