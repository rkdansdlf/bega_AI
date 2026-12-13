"""Synthetic regression coverage for regular-season career statistics."""

import sqlite3

import pytest

from app.agents.baseball_agent import BaseballStatisticsAgent
from app.tools.database_query import DatabaseQueryTool


class _SQLiteCursor:
    def __init__(self, raw: sqlite3.Connection) -> None:
        self.raw = raw
        self.cursor = None

    async def execute(self, query, params=None) -> None:
        sqlite_query = query.replace("::decimal", " * 1.0").replace("::numeric", "")
        self.cursor = self.raw.cursor()
        self.cursor.execute(sqlite_query.replace("%s", "?"), params or ())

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
        CREATE TABLE kbo_seasons(
            season_id INTEGER, season_year INTEGER, league_type_code INTEGER
        );
        CREATE TABLE player_season_batting(
            player_id INTEGER, season INTEGER, league TEXT, games INTEGER,
            plate_appearances INTEGER, at_bats INTEGER, hits INTEGER,
            doubles INTEGER, triples INTEGER, home_runs INTEGER, rbi INTEGER,
            runs INTEGER, walks INTEGER, strikeouts INTEGER,
            stolen_bases INTEGER, hbp INTEGER, sacrifice_flies INTEGER
        );
        CREATE TABLE player_season_pitching(
            player_id INTEGER, season INTEGER, league TEXT, games INTEGER,
            games_started INTEGER, wins INTEGER, losses INTEGER, saves INTEGER,
            holds INTEGER, innings_pitched REAL, strikeouts INTEGER,
            walks_allowed INTEGER, hits_allowed INTEGER,
            home_runs_allowed INTEGER, earned_runs INTEGER
        );
        INSERT INTO player_basic VALUES (1, 'SYNTHETIC_PLAYER');
        INSERT INTO kbo_seasons VALUES (100, 2025, 0);
        INSERT INTO player_season_batting VALUES
            (1, 2025, 'REGULAR', 20, 100, 90, 30, 5, 1, 4, 15, 12, 10, 20, 2, 2, 3),
            (1, 2025, 'POSTSEASON', 6, 30, 25, 10, 2, 0, 2, 6, 5, 4, 8, 0, 1, 1);
        INSERT INTO player_season_pitching VALUES
            (1, 2025, 'REGULAR', 10, 8, 4, 2, 0, 1, 20.0, 30, 6, 18, 4, 8),
            (1, 2025, 'POSTSEASON', 4, 3, 2, 1, 0, 0, 10.0, 12, 3, 9, 2, 5);
        """)
    raw.executescript("""
        ALTER TABLE player_season_batting ADD COLUMN team_code TEXT;
        ALTER TABLE player_season_batting ADD COLUMN id INTEGER;
        ALTER TABLE player_season_batting ADD COLUMN updated_at TEXT;
        UPDATE player_season_batting
        SET team_code = 'KIA', id = rowid, updated_at = '2025-01-01T00:00:00';
        ALTER TABLE player_season_pitching ADD COLUMN team_code TEXT;
        ALTER TABLE player_season_pitching ADD COLUMN id INTEGER;
        ALTER TABLE player_season_pitching ADD COLUMN updated_at TEXT;
        UPDATE player_season_pitching
        SET team_code = 'KIA', id = rowid, updated_at = '2025-01-01T00:00:00';
        """)
    return raw


def _add_higher_workload_partial_match(raw: sqlite3.Connection) -> None:
    raw.executescript("""
        INSERT INTO player_basic VALUES (2, 'SYNTHETIC_PLAYER JR');
        INSERT INTO player_season_batting (
            player_id, season, league, games, plate_appearances, at_bats, hits,
            doubles, triples, home_runs, rbi, runs, walks, strikeouts,
            stolen_bases, hbp, sacrifice_flies, team_code, id, updated_at
        ) VALUES
            (2, 2025, 'REGULAR', 100, 300, 270, 120, 20, 2, 30, 90, 80,
             25, 60, 5, 5, 5, 'DB', 2001, '2025-02-01T00:00:00'),
            (2, 2025, 'POSTSEASON', 10, 40, 35, 15, 3, 1, 5, 12, 10,
             4, 8, 1, 1, 1, 'DB', 2002, '2025-02-01T00:00:00');
        INSERT INTO player_season_pitching (
            player_id, season, league, games, games_started, wins, losses,
            saves, holds, innings_pitched, strikeouts, walks_allowed,
            hits_allowed, home_runs_allowed, earned_runs, team_code, id, updated_at
        ) VALUES
            (2, 2025, 'REGULAR', 50, 40, 25, 5, 0, 0, 200.0, 200, 30,
             150, 20, 50, 'DB', 3001, '2025-02-01T00:00:00'),
            (2, 2025, 'POSTSEASON', 5, 5, 4, 0, 0, 0, 30.0, 30, 4,
             20, 3, 8, 'DB', 3002, '2025-02-01T00:00:00');
        """)


def _add_canonical_career_rows(
    raw: sqlite3.Connection, position: str, rows: tuple[tuple, tuple]
) -> None:
    raw.execute("INSERT INTO player_basic VALUES (56632, 'SYNTHETIC_DUPLICATE')")
    raw.execute("INSERT INTO player_basic VALUES (59359, 'SYNTHETIC_DUPLICATE')")

    if position == "batting":
        raw.executemany(
            """INSERT INTO player_season_batting (
                player_id, season, league, games, plate_appearances, at_bats,
                hits, team_code, id, updated_at
            ) VALUES (56632, 2025, 'REGULAR', 1, ?, ?, ?, 'KIA', ?, ?)""",
            [
                (workload, workload, value, row_id, updated_at)
                for workload, value, row_id, updated_at in rows
            ],
        )
        return

    raw.executemany(
        """INSERT INTO player_season_pitching (
            player_id, season, league, games, games_started, wins,
            innings_pitched, earned_runs, walks_allowed, hits_allowed,
            team_code, id, updated_at
        ) VALUES (56632, 2025, 'REGULAR', 1, 1, ?, ?, 1, 1, 1, 'KIA', ?, ?)""",
        [
            (value, workload, row_id, updated_at)
            for workload, value, row_id, updated_at in rows
        ],
    )


@pytest.mark.asyncio
async def test_career_batting_and_pitching_totals_exclude_postseason_rows():
    raw = _build_database()
    tool = DatabaseQueryTool(_SQLiteConnection(raw))
    tool._mapping_load_pending = False

    result = await tool.get_player_career_stats("SYNTHETIC_PLAYER", "both")

    assert result["error"] is None
    assert result["found"] is True
    assert result["batting_stats"]["total_pa"] == 100
    assert result["batting_stats"]["total_hits"] == 30
    assert result["batting_stats"]["career_avg"] == 0.333
    assert result["batting_stats"]["career_obp"] == 0.4
    assert result["batting_stats"]["career_slg"] == 0.544
    assert result["batting_stats"]["career_ops"] == 0.944
    assert result["pitching_stats"]["total_wins"] == 4
    assert result["pitching_stats"]["total_innings_pitched"] == 20.0
    assert result["pitching_stats"]["career_era"] == 3.6
    assert result["pitching_stats"]["career_whip"] == 1.2


@pytest.mark.asyncio
async def test_career_batting_rates_treat_nullable_count_components_as_zero():
    raw = _build_database()
    raw.execute("""UPDATE player_season_batting
           SET hits = NULL, hbp = NULL, sacrifice_flies = NULL
           WHERE player_id = 1 AND league = 'REGULAR'""")
    tool = DatabaseQueryTool(_SQLiteConnection(raw))
    tool._mapping_load_pending = False

    result = await tool.get_player_career_stats("SYNTHETIC_PLAYER", "batting")

    assert result["error"] is None
    assert result["batting_stats"]["career_avg"] == 0.0
    assert result["batting_stats"]["career_obp"] == 0.1
    assert result["batting_stats"]["career_slg"] == 0.211
    assert result["batting_stats"]["career_ops"] == 0.311


@pytest.mark.asyncio
async def test_career_obp_preserves_hits_when_hbp_and_sacrifice_flies_are_null():
    raw = _build_database()
    raw.execute("""UPDATE player_season_batting
           SET hbp = NULL, sacrifice_flies = NULL
           WHERE player_id = 1 AND league = 'REGULAR'""")
    tool = DatabaseQueryTool(_SQLiteConnection(raw))
    tool._mapping_load_pending = False

    result = await tool.get_player_career_stats("SYNTHETIC_PLAYER", "batting")

    assert result["error"] is None
    assert result["batting_stats"]["total_ab"] == 90
    assert result["batting_stats"]["total_hits"] == 30
    assert result["batting_stats"]["career_avg"] == 0.333
    assert result["batting_stats"]["career_obp"] == 0.4
    assert result["batting_stats"]["career_slg"] == 0.544
    assert result["batting_stats"]["career_ops"] == 0.944


@pytest.mark.asyncio
async def test_career_rates_treat_nullable_walk_and_extra_base_counts_as_zero():
    raw = _build_database()
    raw.execute("""UPDATE player_season_batting
           SET walks = NULL, doubles = NULL, triples = NULL, home_runs = NULL
           WHERE player_id = 1 AND league = 'REGULAR'""")
    tool = DatabaseQueryTool(_SQLiteConnection(raw))
    tool._mapping_load_pending = False

    result = await tool.get_player_career_stats("SYNTHETIC_PLAYER", "batting")

    assert result["error"] is None
    assert result["batting_stats"]["career_avg"] == 0.333
    assert result["batting_stats"]["career_obp"] == 0.337
    assert result["batting_stats"]["career_slg"] == 0.333
    assert result["batting_stats"]["career_ops"] == 0.67


@pytest.mark.asyncio
async def test_career_obp_keeps_walks_from_row_with_null_at_bats():
    raw = _build_database()
    raw.execute("INSERT INTO kbo_seasons VALUES (99, 2024, 0)")
    raw.execute("""INSERT INTO player_season_batting (
            player_id, season, league, games, plate_appearances, at_bats, hits,
            doubles, triples, home_runs, rbi, runs, walks, strikeouts,
            stolen_bases, hbp, sacrifice_flies, team_code, id, updated_at
        ) VALUES (1, 2024, 'REGULAR', 1, 10, NULL, NULL, NULL, NULL, NULL,
                  0, 0, 5, 1, 0, 1, 1, 'SSG', 3001, '2024-01-01')""")
    tool = DatabaseQueryTool(_SQLiteConnection(raw))
    tool._mapping_load_pending = False

    result = await tool.get_player_career_stats("SYNTHETIC_PLAYER", "batting")

    assert result["error"] is None
    assert result["batting_stats"]["total_ab"] == 90
    assert result["batting_stats"]["total_hits"] == 30
    assert result["batting_stats"]["career_avg"] == 0.333
    assert result["batting_stats"]["career_obp"] == 0.429
    assert result["batting_stats"]["career_slg"] == 0.544
    assert result["batting_stats"]["career_ops"] == 0.973


@pytest.mark.asyncio
async def test_exact_name_pins_batting_and_pitching_career_to_one_player_id():
    raw = _build_database()
    _add_higher_workload_partial_match(raw)
    tool = DatabaseQueryTool(_SQLiteConnection(raw))
    tool._mapping_load_pending = False

    result = await tool.get_player_career_stats("SYNTHETIC_PLAYER", "both")

    assert result["error"] is None
    assert result["found"] is True
    assert result["batting_stats"]["player_name"] == "SYNTHETIC_PLAYER"
    assert result["batting_stats"]["total_pa"] == 100
    assert result["batting_stats"]["total_hits"] == 30
    assert result["pitching_stats"]["player_name"] == "SYNTHETIC_PLAYER"
    assert result["pitching_stats"]["total_wins"] == 4


@pytest.mark.asyncio
async def test_unique_partial_career_name_resolves_to_single_player_id():
    raw = _build_database()
    _add_higher_workload_partial_match(raw)
    tool = DatabaseQueryTool(_SQLiteConnection(raw))
    tool._mapping_load_pending = False

    result = await tool.get_player_career_stats("JR", "both")

    assert result["error"] is None
    assert result["found"] is True
    assert result["player_id"] == 2
    assert result["batting_stats"]["player_id"] == 2
    assert result["pitching_stats"]["player_id"] == 2
    assert result["batting_stats"]["total_pa"] == 300
    assert result["pitching_stats"]["total_wins"] == 25


@pytest.mark.asyncio
async def test_ambiguous_partial_career_name_requires_manual_player_identity():
    raw = _build_database()
    _add_higher_workload_partial_match(raw)
    tool = DatabaseQueryTool(_SQLiteConnection(raw))
    tool._mapping_load_pending = False

    result = await tool.get_player_career_stats("SYNTHETIC", "both")

    assert result["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert result["found"] is False
    assert "MANUAL_BASEBALL_DATA_REQUIRED" in result["message"]
    assert {candidate["player_id"] for candidate in result["identity_candidates"]} == {
        1,
        2,
    }
    assert result["manual_data_required"]["required_fields"] == (
        "player_id, player_name"
    )


@pytest.mark.asyncio
async def test_duplicate_exact_career_names_require_manual_player_identity():
    raw = _build_database()
    raw.execute("INSERT INTO player_basic VALUES (2, 'SYNTHETIC_PLAYER')")
    tool = DatabaseQueryTool(_SQLiteConnection(raw))
    tool._mapping_load_pending = False

    result = await tool.get_player_career_stats("SYNTHETIC_PLAYER", "both")

    assert result["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert {candidate["player_id"] for candidate in result["identity_candidates"]} == {
        1,
        2,
    }


@pytest.mark.asyncio
async def test_known_duplicate_player_ids_canonicalize_and_deduplicate_career_rows():
    raw = _build_database()
    raw.execute("INSERT INTO player_basic VALUES (56632, 'SYNTHETIC_DUPLICATE')")
    raw.execute("INSERT INTO player_basic VALUES (59359, 'SYNTHETIC_DUPLICATE')")
    raw.execute("""INSERT INTO player_season_batting (
            player_id, season, league, games, plate_appearances, at_bats, hits,
            doubles, triples, home_runs, rbi, runs, walks, strikeouts,
            stolen_bases, hbp, sacrifice_flies, team_code, id, updated_at
        ) VALUES (56632, 2025, 'REGULAR', 20, 100, 90, 30, 5, 1, 4,
                  15, 12, 10, 20, 2, 2, 3, 'KIA', 4001, '2025-01-01')""")
    raw.execute("""INSERT INTO player_season_batting (
            player_id, season, league, games, plate_appearances, at_bats, hits,
            doubles, triples, home_runs, rbi, runs, walks, strikeouts,
            stolen_bases, hbp, sacrifice_flies, team_code, id, updated_at
        ) VALUES (59359, 2025, 'REGULAR', 100, 300, 270, 120, 20, 2, 30,
                  90, 80, 25, 60, 5, 5, 5, 'KIA', 4002, '2025-02-01')""")
    raw.execute("""INSERT INTO player_season_pitching (
            player_id, season, league, games, games_started, wins, losses,
            saves, holds, innings_pitched, strikeouts, walks_allowed,
            hits_allowed, home_runs_allowed, earned_runs, team_code, id, updated_at
        ) VALUES (56632, 2025, 'REGULAR', 10, 8, 4, 2, 0, 1, 20.0,
                  30, 6, 18, 4, 8, 'KIA', 5001, '2025-01-01')""")
    raw.execute("""INSERT INTO player_season_pitching (
            player_id, season, league, games, games_started, wins, losses,
            saves, holds, innings_pitched, strikeouts, walks_allowed,
            hits_allowed, home_runs_allowed, earned_runs, team_code, id, updated_at
        ) VALUES (59359, 2025, 'REGULAR', 50, 40, 25, 5, 0, 0, 200.0,
                  200, 30, 150, 20, 50, 'KIA', 5002, '2025-02-01')""")
    tool = DatabaseQueryTool(_SQLiteConnection(raw))
    tool._mapping_load_pending = False

    result = await tool.get_player_career_stats("SYNTHETIC_DUPLICATE", "both")

    assert result["error"] is None
    assert result["found"] is True
    assert result["player_id"] == 56632
    assert result["batting_stats"]["player_id"] == 56632
    assert result["batting_stats"]["total_pa"] == 100
    assert result["batting_stats"]["total_hits"] == 30
    assert result["pitching_stats"]["player_id"] == 56632
    assert result["pitching_stats"]["total_wins"] == 4
    assert result["pitching_stats"]["total_innings_pitched"] == 20.0


@pytest.mark.asyncio
async def test_career_alias_dedup_preserves_distinct_team_rows_in_same_season():
    raw = _build_database()
    raw.execute("INSERT INTO player_basic VALUES (56632, 'SYNTHETIC_DUPLICATE')")
    raw.execute("INSERT INTO player_basic VALUES (59359, 'SYNTHETIC_DUPLICATE')")
    raw.execute("""INSERT INTO player_season_batting (
            player_id, season, league, games, plate_appearances, at_bats, hits,
            doubles, triples, home_runs, rbi, runs, walks, strikeouts,
            stolen_bases, hbp, sacrifice_flies, team_code, id, updated_at
        ) VALUES (56632, 2025, 'REGULAR', 20, 100, 90, 30, 5, 1, 4,
                  15, 12, 10, 20, 2, 2, 3, 'KIA', 6001, '2025-01-01')""")
    raw.execute("""INSERT INTO player_season_batting (
            player_id, season, league, games, plate_appearances, at_bats, hits,
            doubles, triples, home_runs, rbi, runs, walks, strikeouts,
            stolen_bases, hbp, sacrifice_flies, team_code, id, updated_at
        ) VALUES (59359, 2025, 'REGULAR', 30, 200, 180, 60, 10, 2, 8,
                  30, 24, 20, 40, 4, 4, 6, 'DB', 6002, '2025-02-01')""")
    raw.execute("""INSERT INTO player_season_pitching (
            player_id, season, league, games, games_started, wins, losses,
            saves, holds, innings_pitched, strikeouts, walks_allowed,
            hits_allowed, home_runs_allowed, earned_runs, team_code, id, updated_at
        ) VALUES (56632, 2025, 'REGULAR', 10, 8, 4, 2, 0, 1, 20.0,
                  30, 6, 18, 4, 8, 'KIA', 7001, '2025-01-01')""")
    raw.execute("""INSERT INTO player_season_pitching (
            player_id, season, league, games, games_started, wins, losses,
            saves, holds, innings_pitched, strikeouts, walks_allowed,
            hits_allowed, home_runs_allowed, earned_runs, team_code, id, updated_at
        ) VALUES (59359, 2025, 'REGULAR', 12, 10, 6, 3, 0, 0, 30.0,
                  45, 9, 27, 6, 12, 'DB', 7002, '2025-02-01')""")
    tool = DatabaseQueryTool(_SQLiteConnection(raw))
    tool._mapping_load_pending = False

    result = await tool.get_player_career_stats("SYNTHETIC_DUPLICATE", "both")

    assert result["error"] is None
    assert result["player_id"] == 56632
    assert result["batting_stats"]["total_pa"] == 300
    assert result["batting_stats"]["total_hits"] == 90
    assert result["pitching_stats"]["total_wins"] == 10
    assert result["pitching_stats"]["total_innings_pitched"] == 50.0


@pytest.mark.parametrize(
    "position,rows,expected_value",
    [
        (
            "batting",
            ((100, 10, 9002, "2025-03-01"), (200, 55, 9001, "2025-01-01")),
            55,
        ),
        (
            "batting",
            ((100, 10, 9002, "2025-01-01"), (100, 55, 9001, "2025-02-01")),
            55,
        ),
        (
            "batting",
            ((100, 10, 9002, "2025-01-01"), (100, 55, 9003, "2025-01-01")),
            55,
        ),
        (
            "pitching",
            ((20.0, 2, 9002, "2025-03-01"), (30.0, 9, 9001, "2025-01-01")),
            9,
        ),
        (
            "pitching",
            ((20.0, 2, 9002, "2025-01-01"), (20.0, 9, 9001, "2025-02-01")),
            9,
        ),
        (
            "pitching",
            ((20.0, 2, 9002, "2025-01-01"), (20.0, 9, 9003, "2025-01-01")),
            9,
        ),
    ],
    ids=[
        "batting-workload",
        "batting-updated-at",
        "batting-row-id",
        "pitching-workload",
        "pitching-updated-at",
        "pitching-row-id",
    ],
)
@pytest.mark.asyncio
async def test_career_duplicate_row_tie_breaks_are_stable(
    position: str, rows: tuple[tuple, tuple], expected_value: int
):
    raw = _build_database()
    _add_canonical_career_rows(raw, position, rows)
    tool = DatabaseQueryTool(_SQLiteConnection(raw))
    tool._mapping_load_pending = False

    result = await tool.get_player_career_stats("SYNTHETIC_DUPLICATE", position)

    assert result["error"] is None
    assert result["player_id"] == 56632
    stats_key = "batting_stats" if position == "batting" else "pitching_stats"
    metric_key = "total_hits" if position == "batting" else "total_wins"
    assert result[stats_key][metric_key] == expected_value


@pytest.mark.asyncio
async def test_career_tool_wrapper_preserves_manual_identity_contract():
    raw = _build_database()
    _add_higher_workload_partial_match(raw)
    agent = object.__new__(BaseballStatisticsAgent)
    agent.db_query_tool = DatabaseQueryTool(_SQLiteConnection(raw))
    agent.db_query_tool._mapping_load_pending = False

    result = await agent._tool_get_career_stats("SYNTHETIC", "both")

    assert result.success is False
    assert result.data["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert "MANUAL_BASEBALL_DATA_REQUIRED" in result.message
    assert "player_id, player_name" in result.message


@pytest.mark.asyncio
async def test_player_comparison_promotes_manual_identity_contract_to_top_level():
    raw = _build_database()
    _add_higher_workload_partial_match(raw)
    agent = object.__new__(BaseballStatisticsAgent)
    agent.db_query_tool = DatabaseQueryTool(_SQLiteConnection(raw))
    agent.db_query_tool._mapping_load_pending = False

    result = await agent._tool_compare_players("SYNTHETIC", "UNKNOWN_PLAYER")

    assert result.success is False
    assert result.data["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert result.data["manual_data_required"]["required_fields"] == (
        "player_id, player_name"
    )
    assert result.data["player1_result"]["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert "MANUAL_BASEBALL_DATA_REQUIRED" in result.message

    answer = await agent._generate_verified_answer("compare players", [result])

    assert answer["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert "MANUAL_BASEBALL_DATA_REQUIRED" in answer["answer"]
