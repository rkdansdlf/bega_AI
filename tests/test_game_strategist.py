"""Synthetic coverage for bullpen reads against Oracle-shaped rows."""

from datetime import date, datetime
import logging
from types import SimpleNamespace

import pytest

from app.core.game_strategist import GameStrategist


class _FakeOracleCursor:
    def __init__(self, rows, columns, error=None) -> None:
        self.rows = list(rows)
        self.description = [SimpleNamespace(name=name) for name in columns]
        self.error = error
        self.executed = []

    async def execute(self, sql, params=None) -> None:
        self.executed.append((sql, params))
        if self.error is not None:
            raise self.error

    async def fetchone(self):
        return self.rows[0] if self.rows else None

    async def fetchall(self):
        return self.rows

    async def close(self) -> None:
        return None


class _FakeOracleConnection:
    backend = "oracle"

    def __init__(self, cursors) -> None:
        self.cursors = list(cursors)

    def cursor(self):
        return self.cursors.pop(0)


@pytest.mark.asyncio
async def test_bullpen_oracle_query_maps_rows_and_date_values() -> None:
    team_cursor = _FakeOracleCursor([("TEAM-A",)], ["TEAM_ID"])
    pitching_cursor = _FakeOracleCursor(
        [("Synthetic Pitcher", "p-1", datetime(2025, 4, 3), 2, 1, 30)],
        ["NAME", "PLAYER_ID", "GAME_DATE", "IP", "ER", "ESTIMATED_PITCH_COUNT"],
    )
    strategist = GameStrategist(_FakeOracleConnection([team_cursor, pitching_cursor]))

    result = await strategist.check_bullpen_availability("Team A", "2025-04-04")

    assert result["bullpen_status"][0]["name"] == "Synthetic Pitcher"
    assert result["bullpen_status"][0]["status"] == "Warning"
    assert result["bullpen_status"][0]["details"]["days_rest"] == 1
    team_sql, team_params = team_cursor.executed[0]
    bullpen_sql, bullpen_params = pitching_cursor.executed[0]
    assert "FETCH FIRST 1 ROWS ONLY" in team_sql
    assert team_params == {"p1": "Team A"}
    assert "%s" not in bullpen_sql
    assert bullpen_params == {
        "p1": "TEAM-A",
        "p2": date(2025, 4, 1),
        "p3": date(2025, 4, 4),
        "p4": date(2025, 4, 4),
    }


@pytest.mark.asyncio
async def test_bullpen_query_failure_is_not_reported_as_an_empty_roster(caplog) -> None:
    sentinel = "SYNTHETIC_PRIVATE_ORACLE_FAILURE"
    failed_cursor = _FakeOracleCursor([], [], error=RuntimeError(sentinel))
    strategist = GameStrategist(_FakeOracleConnection([failed_cursor]))

    with caplog.at_level(logging.ERROR, logger="app.core.game_strategist"):
        result = await strategist.check_bullpen_availability("Team A", "2025-04-04")

    assert "error" in result
    assert result["error"]
    assert "bullpen_status" not in result
    assert "RuntimeError" in caplog.text
    assert sentinel not in caplog.text


@pytest.mark.asyncio
async def test_bullpen_successful_no_match_remains_an_empty_result() -> None:
    team_cursor = _FakeOracleCursor([], ["TEAM_ID"])
    pitching_cursor = _FakeOracleCursor([], ["NAME", "PLAYER_ID"])
    strategist = GameStrategist(_FakeOracleConnection([team_cursor, pitching_cursor]))

    result = await strategist.check_bullpen_availability("TEAM-A", "2025-04-04")

    assert result["bullpen_status"] == []
    assert "error" not in result
