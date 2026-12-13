"""Synthetic identity-boundary coverage for individual season statistics."""

import sqlite3
from datetime import date

import pytest

import app.agents.baseball_agent as baseball_agent_module
from app.agents.baseball_agent import BaseballStatisticsAgent
from app.tools.database_query import DatabaseQueryTool


class _SQLiteCursor:
    def __init__(self, raw: sqlite3.Connection) -> None:
        self.raw = raw
        self.cursor = None

    async def execute(self, query, params=None) -> None:
        self.cursor = self.raw.cursor()
        self.cursor.execute(
            query.replace("::numeric", "").replace("%s", "?"),
            params or (),
        )

    async def fetchone(self):
        row = self.cursor.fetchone()
        return dict(row) if row is not None else None

    async def fetchall(self):
        return [dict(row) for row in self.cursor.fetchall()]

    async def close(self) -> None:
        if self.cursor is not None:
            self.cursor.close()


class _SQLiteConnection:
    backend = "postgresql"

    def __init__(self, raw: sqlite3.Connection) -> None:
        self.raw = raw

    def cursor(self, row_factory=None) -> _SQLiteCursor:
        return _SQLiteCursor(self.raw)


def _build_database() -> sqlite3.Connection:
    raw = sqlite3.connect(":memory:")
    raw.row_factory = sqlite3.Row
    raw.executescript("""
        CREATE TABLE player_basic(player_id INTEGER, name TEXT);
        CREATE TABLE teams(team_id TEXT, team_name TEXT);
        CREATE TABLE player_season_batting(
            player_id INTEGER, team_code TEXT, season INTEGER, league TEXT,
            plate_appearances INTEGER, at_bats INTEGER, hits INTEGER,
            doubles INTEGER, triples INTEGER, home_runs INTEGER, rbi INTEGER,
            runs INTEGER, walks INTEGER, strikeouts INTEGER, stolen_bases INTEGER,
            caught_stealing INTEGER, avg REAL, obp REAL, slg REAL, ops REAL,
            babip REAL
        );
        CREATE TABLE player_season_pitching(
            player_id INTEGER, team_code TEXT, season INTEGER, league TEXT,
            games INTEGER, games_started INTEGER, wins INTEGER, losses INTEGER,
            saves INTEGER, holds INTEGER, innings_pitched REAL,
            hits_allowed INTEGER, runs_allowed INTEGER, earned_runs INTEGER,
            home_runs_allowed INTEGER, walks_allowed INTEGER, strikeouts INTEGER,
            era REAL, whip REAL
        );
        """)
    raw.executemany(
        "INSERT INTO teams VALUES (?, ?)",
        [("A", "Synthetic A"), ("B", "Synthetic B")],
    )
    return raw


def _add_player(raw, player_id: int, name: str) -> None:
    raw.execute("INSERT INTO player_basic VALUES (?, ?)", (player_id, name))


def _add_batting(raw, player_id: int, team_code: str, pa: int) -> None:
    raw.execute(
        """INSERT INTO player_season_batting VALUES (
            ?, ?, 2025, 'REGULAR', ?, 100, 30, 5, 1, 4, 15, 12, 10,
            20, 2, 1, .300, .360, .500, .860, .310
        )""",
        (player_id, team_code, pa),
    )


def _add_pitching(raw, player_id: int, team_code: str, innings: float) -> None:
    raw.execute(
        """INSERT INTO player_season_pitching VALUES (
            ?, ?, 2025, 'REGULAR', 10, 8, 4, 2, 0, 1, ?,
            40, 20, 18, 4, 12, 30, 3.60, 1.20
        )""",
        (player_id, team_code, innings),
    )


def _tool(raw: sqlite3.Connection) -> DatabaseQueryTool:
    tool = DatabaseQueryTool(_SQLiteConnection(raw))
    tool._mapping_load_pending = False
    return tool


def _build_advanced_stats_database() -> sqlite3.Connection:
    raw = sqlite3.connect(":memory:")
    raw.row_factory = sqlite3.Row
    raw.executescript("""
        CREATE TABLE player_basic(player_id INTEGER, name TEXT);
        CREATE TABLE teams(team_id TEXT, team_name TEXT);
        CREATE TABLE player_season_batting(
            player_id INTEGER, team_code TEXT, season INTEGER, league TEXT,
            level TEXT DEFAULT 'KBO1',
            plate_appearances INTEGER, at_bats INTEGER, hits INTEGER,
            doubles INTEGER, triples INTEGER, home_runs INTEGER, rbi INTEGER,
            runs INTEGER, walks INTEGER, strikeouts INTEGER, stolen_bases INTEGER,
            caught_stealing INTEGER, avg REAL, obp REAL, slg REAL, ops REAL,
            babip REAL, iso REAL
        );
        CREATE TABLE player_season_pitching(
            player_id INTEGER, team_code TEXT, season INTEGER, league TEXT,
            level TEXT DEFAULT 'KBO1',
            games INTEGER, games_started INTEGER, wins INTEGER, losses INTEGER,
            saves INTEGER, holds INTEGER, innings_pitched REAL,
            hits_allowed INTEGER, runs_allowed INTEGER, earned_runs INTEGER,
            home_runs_allowed INTEGER, walks_allowed INTEGER, strikeouts INTEGER,
            era REAL, whip REAL, fip REAL, quality_starts INTEGER
        );
        CREATE TABLE player_season_fielding(
            player_id INTEGER, year INTEGER, position_id TEXT,
            games INTEGER, innings REAL
        );
        """)
    raw.executemany(
        "INSERT INTO teams VALUES (?, ?)",
        [("A", "Synthetic A"), ("B", "Synthetic B")],
    )
    return raw


def _add_advanced_batting(
    raw: sqlite3.Connection, player_id: int, team_code: str, pa: int, ops: float
) -> None:
    raw.execute(
        """INSERT INTO player_season_batting (
            player_id, team_code, season, league, plate_appearances, at_bats,
            hits, doubles, triples, home_runs, rbi, runs, walks, strikeouts,
            stolen_bases, caught_stealing, avg, obp, slg, ops, babip, iso
        ) VALUES (?, ?, 2025, 'REGULAR', ?, 100, 30, 5, 1, 4, 15, 12, 10,
                  20, 2, 1, .300, .360, .500, ?, .310, .200)""",
        (player_id, team_code, pa, ops),
    )


def _add_advanced_pitching(
    raw: sqlite3.Connection, player_id: int, team_code: str, innings: float, era: float
) -> None:
    raw.execute(
        """INSERT INTO player_season_pitching (
            player_id, team_code, season, league, games, games_started, wins,
            losses, saves, holds, innings_pitched, hits_allowed, runs_allowed,
            earned_runs, home_runs_allowed, walks_allowed, strikeouts, era, whip,
            fip, quality_starts
        ) VALUES (?, ?, 2025, 'REGULAR', 10, 8, 4, 2, 0, 1, ?, 40, 20,
                  18, 4, 12, 30, ?, 1.20, 3.50, 5)""",
        (player_id, team_code, innings, era),
    )


@pytest.mark.asyncio
async def test_exact_name_wins_over_higher_workload_partial_match_for_both_roles():
    raw = _build_database()
    _add_player(raw, 1, "SYNTHETIC_PLAYER")
    _add_player(raw, 2, "SYNTHETIC_PLAYER JR")
    _add_batting(raw, 1, "A", 100)
    _add_batting(raw, 2, "B", 800)
    _add_pitching(raw, 1, "A", 20.0)
    _add_pitching(raw, 2, "B", 100.0)

    result = await _tool(raw).get_player_season_stats(
        "SYNTHETIC_PLAYER", 2025, position="both"
    )

    assert result["error"] is None
    assert result["batting_stats"]["player_id"] == 1
    assert result["batting_stats"]["team_code"] == "A"
    assert result["pitching_stats"]["player_id"] == 1
    assert result["pitching_stats"]["team_code"] == "A"


@pytest.mark.asyncio
async def test_exact_player_without_season_rows_never_falls_back_to_partial_match():
    raw = _build_database()
    _add_player(raw, 1, "SYNTHETIC_PLAYER")
    _add_player(raw, 2, "SYNTHETIC_PLAYER JR")
    _add_batting(raw, 2, "B", 800)

    result = await _tool(raw).get_player_season_stats(
        "SYNTHETIC_PLAYER", 2025, position="batting"
    )

    assert result["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert result["found"] is False
    assert result["batting_stats"] is None
    assert {candidate["player_id"] for candidate in result["identity_candidates"]} == {
        1,
        2,
    }
    assert result["manual_data_required"]["required_fields"] == (
        "player_id, player_name, team_code, requested position, season"
    )


@pytest.mark.asyncio
async def test_unique_partial_name_uses_one_identity_for_both_roles():
    raw = _build_database()
    _add_player(raw, 1, "SYNTHETIC_PLAYER JR")
    _add_batting(raw, 1, "A", 100)
    _add_pitching(raw, 1, "A", 20.0)

    result = await _tool(raw).get_player_season_stats("JR", 2025, "both")

    assert result["error"] is None
    assert result["found"] is True
    assert result["batting_stats"]["player_id"] == 1
    assert result["pitching_stats"]["player_id"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("query_name", ["SYNTHETIC_PLAYER", "SYNTHETIC%PLAYER"])
async def test_like_wildcards_in_player_name_do_not_select_a_different_identity(
    query_name,
):
    raw = _build_database()
    _add_player(raw, 1, "SYNTHETICXPLAYER")
    _add_batting(raw, 1, "A", 100)

    result = await _tool(raw).get_player_season_stats(query_name, 2025, "batting")

    assert result["found"] is False
    assert result["batting_stats"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query_name,stored_name",
    [
        ("SYNTHETIC_", "SYNTHETIC_PLAYER JR"),
        ("SYNTHETIC%", "SYNTHETIC%PLAYER JR"),
        ("SYNTHETIC!", "SYNTHETIC!PLAYER JR"),
    ],
)
async def test_literal_like_metacharacters_still_match_their_internal_player_name(
    query_name, stored_name
):
    raw = _build_database()
    _add_player(raw, 1, stored_name)
    _add_batting(raw, 1, "A", 100)

    result = await _tool(raw).get_player_season_stats(query_name, 2025, "batting")

    assert result["error"] is None
    assert result["found"] is True
    assert result["batting_stats"]["player_id"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("query_name", ["", "   "])
async def test_blank_player_name_requires_identity_instead_of_selecting_a_player(
    query_name,
):
    raw = _build_database()
    _add_player(raw, 1, "SYNTHETIC_PLAYER")
    _add_batting(raw, 1, "A", 100)

    result = await _tool(raw).get_player_season_stats(query_name, 2025, "batting")

    assert result["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert result["found"] is False
    assert "player_name" in result["manual_data_required"]["required_fields"]


@pytest.mark.asyncio
@pytest.mark.parametrize("position", ["batting", "pitching"])
async def test_ambiguous_partial_name_requires_manual_player_identity(position):
    raw = _build_database()
    _add_player(raw, 1, "SYNTHETIC_PLAYER")
    _add_player(raw, 2, "SYNTHETIC_PLAYER JR")
    if position == "batting":
        _add_batting(raw, 1, "A", 100)
        _add_batting(raw, 2, "B", 800)
    else:
        _add_pitching(raw, 1, "A", 20.0)
        _add_pitching(raw, 2, "B", 100.0)

    result = await _tool(raw).get_player_season_stats("SYNTHETIC", 2025, position)

    assert result["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert result["manual_data_required"]["required_fields"] == (
        "player_id, player_name, team_code, requested position, season"
    )
    assert {candidate["player_id"] for candidate in result["identity_candidates"]} == {
        1,
        2,
    }


@pytest.mark.asyncio
async def test_duplicate_exact_names_with_different_player_ids_require_manual_identity():
    raw = _build_database()
    _add_player(raw, 1, "SYNTHETIC_PLAYER")
    _add_player(raw, 2, "SYNTHETIC_PLAYER")
    _add_batting(raw, 1, "A", 100)
    _add_batting(raw, 2, "B", 800)

    result = await _tool(raw).get_player_season_stats(
        "SYNTHETIC_PLAYER", 2025, "batting"
    )

    assert result["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert {candidate["player_id"] for candidate in result["identity_candidates"]} == {
        1,
        2,
    }


@pytest.mark.asyncio
async def test_multiple_team_rows_for_one_player_require_team_scope():
    raw = _build_database()
    _add_player(raw, 1, "SYNTHETIC_PLAYER")
    _add_batting(raw, 1, "A", 100)
    _add_batting(raw, 1, "B", 200)

    result = await _tool(raw).get_player_season_stats(
        "SYNTHETIC_PLAYER", 2025, "batting"
    )

    assert result["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert {
        (candidate["player_id"], candidate["team_code"])
        for candidate in result["identity_candidates"]
    } == {(1, "A"), (1, "B")}


@pytest.mark.asyncio
async def test_batting_and_pitching_rows_cannot_resolve_to_different_players():
    raw = _build_database()
    _add_player(raw, 1, "SYNTHETIC_PLAYER")
    _add_player(raw, 2, "SYNTHETIC_PLAYER JR")
    _add_batting(raw, 1, "A", 100)
    _add_pitching(raw, 2, "B", 100.0)

    result = await _tool(raw).get_player_season_stats("SYNTHETIC_PLAYER", 2025, "both")

    assert result["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert {candidate["player_id"] for candidate in result["identity_candidates"]} == {
        1,
        2,
    }


@pytest.mark.asyncio
async def test_batting_and_pitching_rows_for_different_teams_require_team_scope():
    raw = _build_database()
    _add_player(raw, 1, "SYNTHETIC_PLAYER")
    _add_batting(raw, 1, "A", 100)
    _add_pitching(raw, 1, "B", 20.0)

    result = await _tool(raw).get_player_season_stats("SYNTHETIC_PLAYER", 2025, "both")

    assert result["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert {
        (candidate["player_id"], candidate["team_code"])
        for candidate in result["identity_candidates"]
    } == {(1, "A"), (1, "B")}


@pytest.mark.asyncio
async def test_tool_wrapper_preserves_manual_identity_contract():
    raw = _build_database()
    _add_player(raw, 1, "SYNTHETIC_PLAYER")
    _add_player(raw, 2, "SYNTHETIC_PLAYER JR")
    _add_batting(raw, 1, "A", 100)
    _add_batting(raw, 2, "B", 800)
    agent = object.__new__(BaseballStatisticsAgent)
    agent.db_query_tool = _tool(raw)

    result = await agent._tool_get_player_stats("SYNTHETIC", 2025, "batting")

    assert result.success is False
    assert result.data["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert "MANUAL_BASEBALL_DATA_REQUIRED" in result.message


@pytest.mark.asyncio
async def test_advanced_stats_prefers_exact_player_identity_for_batting_and_pitching():
    raw = _build_advanced_stats_database()
    raw.executemany(
        "INSERT INTO player_basic VALUES (?, ?)",
        [(2, "SYNTHETIC_PLAYER JR"), (1, "SYNTHETIC_PLAYER")],
    )
    _add_advanced_batting(raw, 2, "B", 800, 0.500)
    _add_advanced_batting(raw, 1, "A", 100, 0.900)
    _add_advanced_pitching(raw, 2, "B", 100.0, 5.00)
    _add_advanced_pitching(raw, 1, "A", 30.0, 2.50)

    result = await _tool(raw).get_advanced_stats(
        "SYNTHETIC_PLAYER", 2025, position="both"
    )

    assert result.get("error") is None
    assert result["found"] is True
    assert result["batting_advanced"]["player_id"] == 1
    assert result["batting_advanced"]["team_code"] == "A"
    assert result["pitching_advanced"]["player_id"] == 1
    assert result["pitching_advanced"]["team_code"] == "A"


@pytest.mark.asyncio
async def test_advanced_stats_benchmarks_only_regular_kbo1_records():
    raw = _build_advanced_stats_database()
    raw.executemany(
        "INSERT INTO player_basic VALUES (?, ?)",
        [
            (1, "SYNTHETIC_PLAYER"),
            (2, "SYNTHETIC_PEER"),
            (3, "SYNTHETIC_KBO2"),
            (4, "SYNTHETIC_POSTSEASON"),
        ],
    )
    _add_advanced_batting(raw, 1, "A", 100, 0.900)
    _add_advanced_batting(raw, 2, "B", 100, 0.500)
    _add_advanced_pitching(raw, 1, "A", 30.0, 2.50)
    _add_advanced_pitching(raw, 2, "B", 30.0, 5.00)
    raw.execute("""INSERT INTO player_season_batting (
            player_id, team_code, season, league, level, plate_appearances,
            avg, obp, slg, ops
        ) VALUES (3, 'B', 2025, 'REGULAR', 'KBO2', 5000, .900, .950, 1.000, 1.950)""")
    raw.execute(
        """INSERT INTO player_season_batting (
            player_id, team_code, season, league, level, plate_appearances,
            avg, obp, slg, ops
        ) VALUES (4, 'B', 2025, 'POSTSEASON', 'KBO1', 5000, .800, .900, 1.000, 1.900)"""
    )
    raw.execute("""INSERT INTO player_season_pitching (
            player_id, team_code, season, league, level, innings_pitched,
            earned_runs, era
        ) VALUES (3, 'B', 2025, 'REGULAR', 'KBO2', 100, 100, 9.00)""")
    raw.execute("""INSERT INTO player_season_pitching (
            player_id, team_code, season, league, level, innings_pitched,
            earned_runs, era
        ) VALUES (4, 'B', 2025, 'POSTSEASON', 'KBO1', 100, 100, 9.00)""")

    result = await _tool(raw).get_advanced_stats(
        "SYNTHETIC_PLAYER", 2025, position="both"
    )

    assert result.get("error") is None
    assert result["batting_advanced"]["ops"] == 0.900
    assert result["batting_advanced"]["ops_plus"] == 128.6
    assert result["league_averages"]["lg_ops"] == 0.700
    assert result["pitching_advanced"]["era"] == 2.50
    assert result["pitching_advanced"]["era_plus"] == 216.0
    assert result["league_averages"]["lg_era"] == 5.4


@pytest.mark.asyncio
async def test_advanced_stats_rejects_ambiguous_partial_player_identity():
    raw = _build_advanced_stats_database()
    raw.executemany(
        "INSERT INTO player_basic VALUES (?, ?)",
        [(1, "SYNTHETIC_PLAYER"), (2, "SYNTHETIC_PLAYER JR")],
    )
    _add_advanced_batting(raw, 1, "A", 100, 0.700)
    _add_advanced_batting(raw, 2, "B", 800, 0.900)

    result = await _tool(raw).get_advanced_stats("SYNTHETIC", 2025, position="batting")

    assert result.get("error") == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert result["found"] is False
    assert {candidate["player_id"] for candidate in result["identity_candidates"]} == {
        1,
        2,
    }
    assert "player_id" in result["manual_data_required"]["required_fields"]


@pytest.mark.asyncio
async def test_advanced_stats_wrapper_surfaces_missing_current_season_data(monkeypatch):
    monkeypatch.setattr(
        baseball_agent_module,
        "kst_today",
        lambda: date(2026, 10, 27),
    )
    raw = _build_advanced_stats_database()
    agent = object.__new__(BaseballStatisticsAgent)
    agent.db_query_tool = _tool(raw)

    result = await agent._tool_get_advanced_stats(
        "SYNTHETIC_PLAYER", 2026, position="batting"
    )

    assert result.success is False
    assert result.data["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert "MANUAL_BASEBALL_DATA_REQUIRED" in result.message


@pytest.mark.asyncio
async def test_position_comparison_prefers_exact_name_over_higher_workload_partial():
    raw = _build_advanced_stats_database()
    raw.executemany(
        "INSERT INTO player_basic VALUES (?, ?)",
        [(2, "SYNTHETIC_PLAYER JR"), (1, "SYNTHETIC_PLAYER")],
    )
    _add_advanced_batting(raw, 2, "B", 800, 0.500)
    _add_advanced_batting(raw, 1, "A", 100, 0.900)
    raw.executemany(
        "INSERT INTO player_season_fielding VALUES (?, 2025, '1B', ?, ?)",
        [(2, 100, 900.0), (1, 80, 700.0)],
    )

    result = await _tool(raw).get_player_position_average_comparison(
        "SYNTHETIC_PLAYER", 2025
    )

    assert result["error"] is None
    assert result["found"] is True
    assert result["target"]["player_name"] == "SYNTHETIC_PLAYER"
    assert result["target"]["team_name"] == "Synthetic A"


@pytest.mark.asyncio
async def test_position_comparison_rejects_ambiguous_partial_player_identity():
    raw = _build_advanced_stats_database()
    raw.executemany(
        "INSERT INTO player_basic VALUES (?, ?)",
        [(1, "SYNTHETIC_PLAYER"), (2, "SYNTHETIC_PLAYER JR")],
    )
    _add_advanced_batting(raw, 1, "A", 100, 0.700)
    _add_advanced_batting(raw, 2, "B", 800, 0.900)

    result = await _tool(raw).get_player_position_average_comparison("SYNTHETIC", 2025)

    assert result["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert result["found"] is False
    assert {candidate["player_id"] for candidate in result["identity_candidates"]} == {
        1,
        2,
    }


@pytest.mark.asyncio
async def test_position_comparison_uses_regular_kbo1_rows_only():
    raw = _build_advanced_stats_database()
    raw.executemany(
        "INSERT INTO player_basic VALUES (?, ?)",
        [(1, "SYNTHETIC_TARGET"), (2, "SYNTHETIC_PEER")],
    )
    _add_advanced_batting(raw, 1, "A", 100, 0.800)
    _add_advanced_batting(raw, 2, "B", 100, 0.600)
    raw.execute("""INSERT INTO player_season_batting (
            player_id, team_code, season, league, level, plate_appearances,
            at_bats, hits, doubles, triples, home_runs, rbi, runs, walks,
            strikeouts, stolen_bases, caught_stealing, avg, obp, slg, ops,
            babip, iso
        ) VALUES (2, 'B', 2025, 'POSTSEASON', 'KBO1', 1000, 100, 70, 20,
                  2, 15, 80, 50, 90, 100, 0, 0, .700, .800, .900, 1.700,
                  .700, .200)""")
    raw.execute("""INSERT INTO player_season_batting (
            player_id, team_code, season, league, level, plate_appearances,
            at_bats, hits, doubles, triples, home_runs, rbi, runs, walks,
            strikeouts, stolen_bases, caught_stealing, avg, obp, slg, ops,
            babip, iso
        ) VALUES (2, 'B', 2025, 'REGULAR', 'KBO2', 1000, 100, 70, 20,
                  2, 15, 80, 50, 90, 100, 0, 0, .700, .800, .900, 1.700,
                  .700, .200)""")
    raw.executemany(
        "INSERT INTO player_season_fielding VALUES (?, 2025, '1B', 80, 700.0)",
        [(1,), (2,)],
    )

    result = await _tool(raw).get_player_position_average_comparison(
        "SYNTHETIC_TARGET", 2025
    )

    assert result["error"] is None
    assert result["sample_size"] == 2
    assert result["position_average"]["ops"] == 0.700


@pytest.mark.asyncio
async def test_position_comparison_requires_manual_data_for_duplicate_eligible_player_rows():
    raw = _build_advanced_stats_database()
    raw.executemany(
        "INSERT INTO player_basic VALUES (?, ?)",
        [(1, "SYNTHETIC_TARGET"), (2, "SYNTHETIC_PEER")],
    )
    _add_advanced_batting(raw, 1, "A", 100, 0.800)
    _add_advanced_batting(raw, 2, "B", 100, 0.600)
    _add_advanced_batting(raw, 2, "C", 100, 0.700)
    raw.executemany(
        "INSERT INTO player_season_fielding VALUES (?, 2025, '1B', 80, 700.0)",
        [(1,), (2,)],
    )

    result = await _tool(raw).get_player_position_average_comparison(
        "SYNTHETIC_TARGET", 2025
    )

    assert result["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert result["found"] is False
    assert result["manual_data_required"]["ambiguous_player_rows"] == [
        {"player_id": 2, "row_count": 2}
    ]


@pytest.mark.asyncio
async def test_position_comparison_wrapper_surfaces_duplicate_population_manual_contract():
    raw = _build_advanced_stats_database()
    raw.executemany(
        "INSERT INTO player_basic VALUES (?, ?)",
        [(1, "SYNTHETIC_TARGET"), (2, "SYNTHETIC_PEER")],
    )
    _add_advanced_batting(raw, 1, "A", 100, 0.800)
    _add_advanced_batting(raw, 2, "B", 100, 0.600)
    _add_advanced_batting(raw, 2, "C", 100, 0.700)
    raw.executemany(
        "INSERT INTO player_season_fielding VALUES (?, 2025, '1B', 80, 700.0)",
        [(1,), (2,)],
    )
    agent = object.__new__(BaseballStatisticsAgent)
    agent.db_query_tool = _tool(raw)

    result = await agent._tool_get_player_position_average_comparison(
        "SYNTHETIC_TARGET", 2025
    )

    assert result.success is False
    assert result.data["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert "MANUAL_BASEBALL_DATA_REQUIRED" in result.message


@pytest.mark.asyncio
async def test_position_comparison_wrapper_surfaces_missing_current_season_data(
    monkeypatch,
):
    monkeypatch.setattr(
        baseball_agent_module,
        "kst_today",
        lambda: date(2026, 10, 27),
    )
    raw = _build_advanced_stats_database()
    agent = object.__new__(BaseballStatisticsAgent)
    agent.db_query_tool = _tool(raw)

    result = await agent._tool_get_player_position_average_comparison(
        "SYNTHETIC_PLAYER", 2026
    )

    assert result.success is False
    assert result.data["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert "MANUAL_BASEBALL_DATA_REQUIRED" in result.message
