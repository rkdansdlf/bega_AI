"""Synthetic coverage for bounded team-form inputs and database results."""

import re
import sqlite3
from datetime import date, timedelta

import pytest

from app.tools.database_query import DatabaseQueryTool


class _SQLiteCursor:
    def __init__(self, connection: "_SQLiteConnection") -> None:
        self.connection = connection
        self.cursor = None

    async def execute(self, query, params=None) -> None:
        sql = re.sub(r"%s", "?", query)
        self.cursor = self.connection.raw.cursor()
        self.cursor.execute(sql, params or ())

    async def fetchall(self):
        rows = [dict(row) for row in self.cursor.fetchall()]
        self.connection.fetch_sizes.append(len(rows))
        return rows

    async def close(self) -> None:
        if self.cursor is not None:
            self.cursor.close()


class _SQLiteConnection:
    def __init__(self, raw: sqlite3.Connection) -> None:
        self.raw = raw
        self.fetch_sizes: list[int] = []

    def cursor(self, **_kwargs) -> _SQLiteCursor:
        return _SQLiteCursor(self)


class _NoQueryConnection:
    def __init__(self) -> None:
        self.cursor_calls = 0

    def cursor(self, **_kwargs):
        self.cursor_calls += 1
        raise AssertionError("invalid limits must be rejected before DB access")


def _build_tool() -> tuple[DatabaseQueryTool, _SQLiteConnection]:
    raw = sqlite3.connect(":memory:")
    raw.row_factory = sqlite3.Row
    raw.executescript("""
        CREATE TABLE kbo_seasons(
            season_id INTEGER PRIMARY KEY,
            season_year INTEGER NOT NULL,
            league_type_code INTEGER NOT NULL
        );
        CREATE TABLE game(
            game_id INTEGER PRIMARY KEY,
            season_id INTEGER NOT NULL,
            game_date TEXT NOT NULL,
            home_team TEXT NOT NULL,
            away_team TEXT NOT NULL,
            home_score INTEGER NOT NULL,
            away_score INTEGER NOT NULL,
            winning_team TEXT,
            game_status TEXT NOT NULL
        );
        INSERT INTO kbo_seasons VALUES (1, 2025, 0);
        """)

    first_day = date(2025, 1, 1)
    games = []
    for game_id in range(1, 601):
        lg_wins = game_id > 200
        games.append(
            (
                game_id,
                1,
                (first_day + timedelta(days=game_id - 1)).isoformat(),
                "LG",
                "KT",
                3 if lg_wins else 1,
                1 if lg_wins else 3,
                "LG" if lg_wins else "KT",
                "COMPLETED",
            )
        )
    raw.executemany("INSERT INTO game VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", games)
    raw.commit()

    connection = _SQLiteConnection(raw)
    tool = DatabaseQueryTool(connection)
    tool._mapping_load_pending = False
    return tool, connection


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("limit", 0),
        ("limit", 101),
        ("limit", True),
        ("limit", 1.5),
        ("recent_limit", 0),
        ("recent_limit", 101),
        ("recent_limit", False),
        ("recent_limit", 1.5),
    ],
)
@pytest.mark.asyncio
async def test_team_form_rejects_out_of_range_or_non_integer_limits_before_query(
    field, value
):
    connection = _NoQueryConnection()
    tool = DatabaseQueryTool(connection)
    tool._mapping_load_pending = False
    kwargs = {field: value}

    result = await tool.get_team_form_table(2025, **kwargs)

    assert result["error"] == "invalid_limit"
    assert connection.cursor_calls == 0


@pytest.mark.asyncio
async def test_team_form_returns_bounded_rows_with_full_season_aggregates():
    tool, connection = _build_tool()
    try:
        result = await tool.get_team_form_table(
            2025, form_type="home_away", recent_limit=100, limit=1
        )

        assert result["error"] is None
        assert result["found"] is True
        assert len(result["form_rows"]) == 1
        lg = result["form_rows"][0]
        assert lg["team_code"] == "LG"
        assert lg["games"] == 100
        assert lg["wins"] == 100
        assert lg["home_games"] == 600
        assert lg["home_wins"] == 400
        assert lg["home_losses"] == 200
        assert lg["streak_type"] == "win"
        assert lg["streak_count"] == 400
        assert len(lg["recent_games"]) == 3
        assert connection.fetch_sizes == [3]

        connection.fetch_sizes.clear()
        all_teams = await tool.get_team_form_table(
            2025, form_type="home_away", recent_limit=1, limit=100
        )

        assert all_teams["error"] is None
        assert all_teams["found"] is True
        assert {row["team_code"] for row in all_teams["form_rows"]} == {"LG", "KT"}
        assert all(len(row["recent_games"]) == 1 for row in all_teams["form_rows"])
        assert connection.fetch_sizes == [2]
    finally:
        connection.raw.close()


@pytest.mark.asyncio
async def test_team_form_requires_manual_data_for_inconsistent_full_season_game():
    tool, connection = _build_tool()
    try:
        connection.raw.execute("UPDATE game SET winning_team = NULL WHERE game_id = 1")
        connection.raw.commit()

        result = await tool.get_team_form_table(
            2025, form_type="recent", recent_limit=1, limit=1
        )

        assert result["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
        assert result["data_quality_issue_count"] == 1
        assert result["manual_data_required"]["required_fields"] == (
            "game_id, game_date, home_team, away_team, home_score, "
            "away_score, winning_team, game_status"
        )
        assert result["form_rows"] == []
        assert connection.fetch_sizes == [1, 2]
    finally:
        connection.raw.close()


@pytest.mark.parametrize("winning_team", [None, "KT"])
@pytest.mark.asyncio
async def test_team_form_never_reports_streak_for_inconsistent_latest_result(
    winning_team,
):
    tool, connection = _build_tool()
    try:
        connection.raw.execute(
            "UPDATE game SET winning_team = ? WHERE game_id = 600",
            (winning_team,),
        )
        connection.raw.commit()

        result = await tool.get_team_form_table(
            2025, form_type="streak", recent_limit=1, limit=1
        )

        assert result["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
        assert result["found"] is False
        assert result["form_rows"] == []
        assert result["data_quality_issue_count"] == 1
    finally:
        connection.raw.close()
