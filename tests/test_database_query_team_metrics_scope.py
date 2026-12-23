"""Synthetic scope coverage for team advanced metrics and role leaderboards."""

import re
import sqlite3
from types import SimpleNamespace

import pytest

from app.tools.database_query import DatabaseQueryTool, get_coach_cache


class _SQLiteCursor:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection
        self.cursor = None

    async def execute(self, query, params=None) -> None:
        bound_params = []
        for value in params or ():
            if isinstance(value, (list, tuple)):
                placeholders = ", ".join("?" for _ in value) or "NULL"
                query, count = re.subn(
                    r"=\s*ANY\(%s\)",
                    f"IN ({placeholders})",
                    query,
                    count=1,
                    flags=re.IGNORECASE,
                )
                if count:
                    bound_params.extend(value)
                    continue
            bound_params.append(value)

        sql = query.replace("::numeric", "").replace("%s", "?")
        self.cursor = self.connection.cursor()
        self.cursor.execute(sql, bound_params)

    async def fetchone(self):
        row = self.cursor.fetchone()
        return dict(row) if row is not None else None

    async def fetchall(self):
        return [dict(row) for row in self.cursor.fetchall()]

    async def close(self) -> None:
        if self.cursor is not None:
            self.cursor.close()


class _SQLiteConnection:
    def __init__(self, raw: sqlite3.Connection) -> None:
        self.raw = raw

    def cursor(self, row_factory=None) -> _SQLiteCursor:
        return _SQLiteCursor(self.raw)


def _build_tool() -> tuple[DatabaseQueryTool, sqlite3.Connection]:
    raw = sqlite3.connect(":memory:")
    raw.row_factory = sqlite3.Row
    raw.executescript("""
        CREATE TABLE player_season_batting(
            player_id INTEGER,
            team_code TEXT, season INTEGER, league TEXT, level TEXT,
            plate_appearances INTEGER, avg REAL, ops REAL,
            home_runs INTEGER, rbi INTEGER
        );
        CREATE TABLE player_season_pitching(
            player_id INTEGER,
            team_code TEXT, season INTEGER, league TEXT, level TEXT,
            games INTEGER, games_started INTEGER, quality_starts INTEGER,
            innings_pitched REAL, earned_runs INTEGER, era REAL
        );
        """)
    raw.executemany(
        "INSERT INTO player_season_batting VALUES (1, ?, 2025, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("LG", "REGULAR", "KBO1", 150, 0.280, 0.700, 10, 40),
            ("LG", "REGULAR", "KBO1", 60, 0.500, 1.200, 1, 5),
            ("LG", "POSTSEASON", "KBO1", 300, 0.400, 1.100, 30, 80),
            ("LG", "REGULAR", "KBO2", 300, 0.410, 1.200, 20, 70),
            ("KT", "REGULAR", "KBO1", 150, 0.300, 0.800, 15, 50),
            ("KT", "POSTSEASON", "KBO1", 200, 0.500, 1.500, 50, 100),
        ],
    )
    raw.executemany(
        "INSERT INTO player_season_pitching VALUES (1, ?, 2025, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("LG", "REGULAR", "KBO1", 10, 10, 5, 40.0, 14, 3.15),
            ("LG", "REGULAR", "KBO1", 10, 0, 0, 10.0, 4, 3.60),
            ("LG", "REGULAR", "KBO2", 10, 0, 0, 100.0, 100, 9.00),
            ("LG", "POSTSEASON", "KBO1", 100, 0, 0, 100.0, 100, 9.00),
            ("KT", "REGULAR", "KBO1", 10, 10, 5, 40.0, 20, 4.50),
            ("KT", "REGULAR", "KBO1", 10, 0, 0, 10.0, 5, 4.50),
        ],
    )
    # Fabricated players must not change any expected metric below.
    raw.execute(
        "INSERT INTO player_season_batting VALUES "
        "(199001, 'LG', 2025, 'REGULAR', 'KBO1', 400, 0.315, 1.5, 15, 70)"
    )
    raw.execute(
        "INSERT INTO player_season_pitching VALUES "
        "(199011, 'LG', 2025, 'REGULAR', 'KBO1', 30, 0, 0, 200.0, 0, 0.0)"
    )
    raw.commit()

    tool = DatabaseQueryTool(_SQLiteConnection(raw))
    tool._mapping_load_pending = False
    tool._is_regular_analysis_team = lambda _team_name: True
    tool.get_team_code = lambda team_name, *_args: team_name
    tool.get_team_variants = lambda team_name, *_args: [team_name]
    tool.get_team_name = lambda team_code, *_args: team_code
    tool._canonical_team_expr = lambda column: column
    tool._record_team_query_result = lambda *_args, **_kwargs: None
    tool.team_resolver = SimpleNamespace(
        query_mode="synthetic", resolve_canonical=lambda team_name: team_name
    )
    get_coach_cache().clear()
    return tool, raw


@pytest.mark.asyncio
async def test_team_advanced_metrics_uses_regular_kbo1_population():
    tool, raw = _build_tool()
    try:
        result = await tool.get_team_advanced_metrics("LG", 2025)

        assert result["error"] is None
        assert result["found"] is True
        assert result["metrics"]["batting"]["ops"] == 0.7
        assert result["metrics"]["batting"]["avg"] == 0.28
        assert result["metrics"]["batting"]["total_hr"] == 11
        assert result["rankings"]["batting_ops"] == "2위"
        assert result["metrics"]["pitching"]["avg_era"] == 3.15
        assert result["metrics"]["pitching"]["era_rank"] == "1위"
        assert result["fatigue_index"]["bullpen_share"] == "20.0%"
        assert result["league_averages"]["era"] == 3.83
    finally:
        get_coach_cache().clear()
        raw.close()


@pytest.mark.asyncio
async def test_pitching_role_leaderboard_excludes_other_leagues_and_levels():
    tool, raw = _build_tool()
    try:
        result = await tool._get_team_pitching_role_metric_leaderboard(
            metric_key="bullpen_share",
            metric_name="불펜 이닝 비중",
            year=2025,
            limit=10,
        )

        entries = result["team_metric_leaderboard"]
        assert result["found"] is True
        assert [entry["team_code"] for entry in entries] == ["KT", "LG"]
        assert [entry["stat_value"] for entry in entries] == [20.0, 20.0]
    finally:
        get_coach_cache().clear()
        raw.close()
