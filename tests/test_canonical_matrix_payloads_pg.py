"""Compare actual guard query payloads on a disposable PostgreSQL database."""

import copy
import os
from contextlib import asynccontextmanager
from uuid import uuid4

import pytest
import pytest_asyncio

psycopg = pytest.importorskip("psycopg")
from psycopg import sql  # noqa: E402

from scripts import verify_canonical_transition as guard  # noqa: E402
from app.tools import team_mapping_loader  # noqa: E402
from app.tools.ttl_cache import clear_coach_cache  # noqa: E402

URL = os.getenv("TEST_PGVECTOR_URL")
pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(not URL, reason="TEST_PGVECTOR_URL must be disposable"),
]


@pytest_asyncio.fixture
async def matrix_connections():
    schema = "test_matrix_" + uuid4().hex
    identifier = sql.Identifier(schema)
    async with await psycopg.AsyncConnection.connect(URL, autocommit=True) as setup:
        await setup.execute(sql.SQL("CREATE SCHEMA {}").format(identifier))
        try:
            await setup.execute(sql.SQL("SET search_path TO {}").format(identifier))
            # All rows are synthetic test data, not historical baseball records.
            await setup.execute("""
                CREATE TABLE team_franchises(id int, current_code text);
                CREATE TABLE teams(team_id text, team_name text, franchise_id int,
                    founded_year int, is_active boolean);
                CREATE TABLE player_basic(player_id int, name text);
                CREATE TABLE player_season_batting(player_id int, team_code text,
                    season int, league text, level text, avg numeric, obp numeric,
                    slg numeric, ops numeric, home_runs int, rbi int, plate_appearances int);
                CREATE TABLE player_season_pitching(player_id int, team_code text,
                    season int, league text, level text, era numeric, whip numeric,
                    wins int, losses int, saves int, holds int, innings_pitched numeric,
                    strikeouts int, games_started int, quality_starts int, games int);
                CREATE TABLE kbo_seasons(season_id int, season_year int, league_type_code int);
                CREATE TABLE game(game_id text, game_date date, home_team text, away_team text,
                    home_score int, away_score int, game_status text, stadium text, season_id int);
                INSERT INTO kbo_seasons VALUES (1, 2022, 0);
                INSERT INTO game VALUES
                    ('test-1', '2022-07-01', 'SSG', 'KT', 2, 1, 'COMPLETED', 'test', 1),
                    ('test-2', '2022-07-02', 'LG', 'SSG', 1, 2, 'COMPLETED', 'test', 1);
            """)
            for i, team in enumerate(("SSG", "KT", "LG"), 1):
                await setup.execute(
                    "INSERT INTO team_franchises VALUES (%s, %s)", (i, team)
                )
                await setup.execute(
                    "INSERT INTO teams VALUES (%s, %s, %s, 2000, true)",
                    (team, "test-" + team, i),
                )
                await setup.execute(
                    "INSERT INTO player_basic VALUES (%s, %s), (%s, %s)",
                    (90000 + i, "test-b" + str(i), 91000 + i, "test-p" + str(i)),
                )
                await setup.execute(
                    """INSERT INTO player_season_batting VALUES
                    (%s, %s, 2022, 'REGULAR', 'KBO1', 0.25, 0.33, 0.42, 0.75, 10, 30, 450)""",
                    (90000 + i, team),
                )
                await setup.execute(
                    """INSERT INTO player_season_pitching VALUES
                    (%s, %s, 2022, 'REGULAR', 'KBO1', 3.5, 1.2, 5, 3, 0, 0, 90, 70, 15, 3, 15)""",
                    (91000 + i, team),
                )

            @asynccontextmanager
            async def connection():
                async with await psycopg.AsyncConnection.connect(
                    URL, autocommit=True
                ) as conn:
                    await conn.execute(
                        sql.SQL("SET search_path TO {}").format(identifier)
                    )
                    await conn.execute("SET default_transaction_read_only = on")
                    yield conn

            yield connection
        finally:
            clear_coach_cache()
            # Only the uniquely named schema created by this disposable test is removed.
            await setup.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(identifier))


@pytest.mark.parametrize("mode", ["dual", "canonical_only"])
async def test_parallel_guard_preserves_full_payloads(
    matrix_connections, monkeypatch, mode
):
    monkeypatch.setattr(team_mapping_loader, "_team_mapping_cache_rows", None)
    monkeypatch.setattr(team_mapping_loader, "_team_mapping_cache_loaded_at", 0.0)
    captured = {}
    db_tool, game_tool = guard.DatabaseQueryTool, guard.GameQueryTool

    class CaptureDatabase(db_tool):
        async def get_team_summary(self, team, year):
            result = await super().get_team_summary(team, year)
            captured[(year, team, "summary")] = copy.deepcopy(result)
            return result

        async def get_team_advanced_metrics(self, team, year):
            result = await super().get_team_advanced_metrics(team, year)
            captured[(year, team, "advanced")] = copy.deepcopy(result)
            return result

    class CaptureGame(game_tool):
        async def get_team_last_game_date(self, team, year, league_type):
            result = await super().get_team_last_game_date(team, year, league_type)
            captured[(year, team, "last_game")] = copy.deepcopy(result)
            return result

    monkeypatch.setattr(guard, "DatabaseQueryTool", CaptureDatabase)
    monkeypatch.setattr(guard, "GameQueryTool", CaptureGame)
    outcomes = []
    with guard.temporary_team_code_env(
        read_mode=mode, window_start=2021, window_end=2025, outside_mode="dual"
    ):
        for workers in (1, 4):
            captured.clear()
            async with matrix_connections() as conn:
                rows = await guard._run_matrix(
                    conn,
                    teams=["SSG", "KT", "LG", "NC"],
                    years=[2022],
                    profile_samples=guard._new_operation_profile(),
                    profile_calls=[],
                    phase=mode,
                    connection_factory=matrix_connections,
                    workers=workers,
                )
            outcomes.append((list(rows.items()), copy.deepcopy(captured)))
    assert outcomes[0] == outcomes[1]
    assert len(outcomes[0][1]) == 12
    assert all(not payload.get("error") for payload in outcomes[0][1].values())
    assert sum(bool(payload.get("found")) for payload in outcomes[0][1].values()) == 9
