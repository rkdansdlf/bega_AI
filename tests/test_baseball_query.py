"""Synthetic coverage for the PostgreSQL/Oracle baseball query boundary."""

from types import SimpleNamespace

import pytest

from app.core.baseball_query import fetch_baseball_one


class _FakeCursor:
    def __init__(self, rows, columns, error=None) -> None:
        self.rows = list(rows)
        self.description = [SimpleNamespace(name=name) for name in columns]
        self.error = error
        self.executed = []
        self.closed = False

    async def execute(self, sql, params=None) -> None:
        self.executed.append((sql, params))
        if self.error is not None:
            raise self.error

    async def fetchone(self):
        return self.rows[0] if self.rows else None

    async def fetchall(self):
        return self.rows

    async def close(self) -> None:
        self.closed = True

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args) -> None:
        await self.close()


class _FakeOracleConnection:
    backend = "oracle"

    def __init__(self, cursor: _FakeCursor) -> None:
        self.cursor_instance = cursor

    def cursor(self):
        return self.cursor_instance


class _FakePostgresConnection:
    def __init__(self, cursor: _FakeCursor) -> None:
        self.cursor_instance = cursor
        self.row_factory = None

    def cursor(self, *, row_factory=None):
        self.row_factory = row_factory
        return self.cursor_instance


@pytest.mark.asyncio
async def test_oracle_query_translates_placeholders_limit_and_row_names() -> None:
    cursor = _FakeCursor([("p-1", "Team A")], ["PLAYER_ID", "TEAM_NAME"])
    connection = _FakeOracleConnection(cursor)

    row = await fetch_baseball_one(
        connection,
        "SELECT player_id, team_name FROM players WHERE name = %s AND season = %s LIMIT %s",
        ("SYNTHETIC_PLAYER", 2026, 1),
    )

    sql, params = cursor.executed[0]
    assert row == {"player_id": "p-1", "team_name": "Team A"}
    assert ":p1" in sql and ":p2" in sql and "FETCH FIRST :p3 ROWS ONLY" in sql
    assert "%s" not in sql and " LIMIT " not in sql
    assert params == {"p1": "SYNTHETIC_PLAYER", "p2": 2026, "p3": 1}
    assert cursor.closed is True


@pytest.mark.asyncio
async def test_oracle_query_propagates_execution_failure_and_closes_cursor() -> None:
    cursor = _FakeCursor([], [], error=RuntimeError("synthetic query failure"))

    with pytest.raises(RuntimeError, match="synthetic query failure"):
        await fetch_baseball_one(
            _FakeOracleConnection(cursor), "SELECT player_id FROM players", ()
        )

    assert cursor.closed is True


@pytest.mark.asyncio
async def test_postgres_query_keeps_positional_binds_and_dict_rows() -> None:
    cursor = _FakeCursor([{"player_id": "p-1"}], [])
    connection = _FakePostgresConnection(cursor)

    row = await fetch_baseball_one(
        connection, "SELECT player_id FROM players WHERE player_id = %s", ("p-1",)
    )

    assert row == {"player_id": "p-1"}
    assert cursor.executed == [
        ("SELECT player_id FROM players WHERE player_id = %s", ("p-1",))
    ]
    assert connection.row_factory is not None
