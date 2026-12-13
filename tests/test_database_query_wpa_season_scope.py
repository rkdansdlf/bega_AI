from __future__ import annotations

import sqlite3
from collections.abc import Iterator

import pytest

from app.tools.database_query import DatabaseQueryTool, _coach_cache


class _SQLiteCursor:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self._cursor = connection.cursor()
        self._rows: list[dict[str, object]] = []

    async def execute(self, query: str, params: tuple[object, ...] = ()) -> None:
        self._cursor.execute(query.replace("%s", "?"), params)
        self._rows = [dict(row) for row in self._cursor.fetchall()]

    async def fetchone(self) -> dict[str, object] | None:
        return self._rows.pop(0) if self._rows else None

    async def fetchall(self) -> list[dict[str, object]]:
        rows, self._rows = self._rows, []
        return rows

    async def close(self) -> None:
        self._cursor.close()


class _SQLiteConnection:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection

    def cursor(self, **_kwargs: object) -> _SQLiteCursor:
        return _SQLiteCursor(self._connection)


def _database_tool(connection: sqlite3.Connection) -> DatabaseQueryTool:
    tool = DatabaseQueryTool.__new__(DatabaseQueryTool)
    tool.connection = _SQLiteConnection(connection)

    async def _ensure_team_mappings_loaded() -> None:
        return None

    tool._ensure_team_mappings_loaded = _ensure_team_mappings_loaded
    tool.get_team_name = lambda team_code, year=None: team_code
    return tool


def _wpa_database() -> sqlite3.Connection:
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    connection.executescript("""
        CREATE TABLE kbo_seasons (
            season_id INTEGER PRIMARY KEY,
            season_year INTEGER NOT NULL,
            league_type_code INTEGER NOT NULL
        );
        CREATE TABLE game (
            game_id TEXT PRIMARY KEY,
            season_id INTEGER NOT NULL,
            game_date TEXT NOT NULL,
            home_score INTEGER,
            away_score INTEGER
        );
        CREATE TABLE game_events (
            game_id TEXT NOT NULL,
            batter_id INTEGER,
            pitcher_id INTEGER,
            wpa REAL
        );
        CREATE TABLE player_basic (
            player_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL
        );
        CREATE TABLE player_season_batting (
            player_id INTEGER NOT NULL,
            season INTEGER NOT NULL,
            league TEXT NOT NULL,
            team_code TEXT
        );
        INSERT INTO kbo_seasons VALUES (2501, 2025, 0), (2502, 2025, 2);
        INSERT INTO game VALUES
            ('regular-leader', 2501, '2025-09-01', 3, 2),
            ('boosted-regular', 2501, '2025-09-02', 3, 2),
            ('boosted-postseason', 2502, '2025-10-01', 4, 2);
        INSERT INTO player_basic VALUES
            (1, 'REGULAR LEADER'),
            (2, 'POSTSEASON BOOSTED');
        INSERT INTO player_season_batting VALUES
            (1, 2025, 'REGULAR', 'LG'),
            (2, 2025, 'REGULAR', 'KT');
        INSERT INTO game_events VALUES
            ('regular-leader', 1, NULL, 0.3),
            ('boosted-regular', 2, NULL, 0.1),
            ('boosted-postseason', 2, NULL, 0.6);
        """)
    return connection


@pytest.fixture(autouse=True)
def _clear_coach_cache() -> Iterator[None]:
    _coach_cache.clear()
    yield
    _coach_cache.clear()


@pytest.mark.asyncio
async def test_player_wpa_stats_excludes_postseason_from_totals_and_recent_window() -> (
    None
):
    connection = _wpa_database()
    connection.execute("INSERT INTO player_basic VALUES (?, ?)", (3, "WPA PLAYER"))
    connection.execute(
        "INSERT INTO game VALUES (?, ?, ?, ?, ?)",
        ("wpa-regular", 2501, "2025-09-20", 2, 1),
    )
    connection.execute(
        "INSERT INTO game VALUES (?, ?, ?, ?, ?)",
        ("wpa-postseason", 2502, "2025-10-20", 4, 1),
    )
    connection.executemany(
        "INSERT INTO game_events VALUES (?, ?, ?, ?)",
        [
            ("wpa-regular", 3, None, 0.2),
            ("wpa-postseason", 3, None, 0.5),
        ],
    )
    connection.commit()

    result = await _database_tool(connection).get_player_wpa_stats(
        "WPA PLAYER", 2025, recent_games=1
    )

    assert result["found"] is True
    assert result["batting"]["season_wpa"] == 0.2
    assert result["batting"]["recent_wpa"] == 0.2
    assert result["batting"]["recent_games"] == 1


@pytest.mark.asyncio
async def test_player_wpa_leaderboard_ranks_regular_season_wpa_only() -> None:
    connection = _wpa_database()

    result = await _database_tool(connection).get_player_wpa_leaders(2025, limit=2)

    assert result["found"] is True
    assert [leader["player_name"] for leader in result["leaders"]] == [
        "REGULAR LEADER",
        "POSTSEASON BOOSTED",
    ]
    assert [leader["wpa"] for leader in result["leaders"]] == [0.3, 0.1]
