from contextlib import asynccontextmanager
from datetime import date
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.routers.coach import (
    GameEvidence,
    MANUAL_BASEBALL_DATA_REQUIRED_CODE,
    _build_manual_data_request,
    _collect_game_evidence,
    _fetch_series_state,
    _lookup_stage_start_date,
    _resolve_year_from_game_context,
    _resolve_year_from_season_id,
)

_ORACLE_RESULT_COLUMNS = {
    "game": (
        "game_id",
        "game_date",
        "game_status",
        "home_team",
        "away_team",
        "home_pitcher",
        "away_pitcher",
        "season_id",
        "home_score",
        "away_score",
        "season_year",
        "league_type_code",
        "stadium_name",
        "start_time",
        "weather",
    ),
    "lineups": ("team_code", "player_name", "batting_order", "is_starter"),
    "summary": ("summary_type", "player_name", "detail_text"),
    "season_year": ("season_year",),
    "season_start": ("start_date",),
    "game_year": ("season_year",),
    "series": (
        "game_id",
        "game_date",
        "home_team_code",
        "away_team_code",
        "home_score",
        "away_score",
    ),
}


class _SyntheticOracleCursor:
    def __init__(self, connection) -> None:
        self.connection = connection
        self.rows = []
        self.description = None
        self.executed = []
        self.closed = False

    async def execute(self, sql, params=None) -> None:
        self.executed.append((sql, params))
        normalized = sql.lower()
        if "left join game_metadata" in normalized:
            response_key = "game"
        elif "from game_lineups" in normalized:
            response_key = "lineups"
        elif "from game_summary" in normalized:
            response_key = "summary"
        elif "select season_year" in normalized and "from kbo_seasons" in normalized:
            response_key = "season_year"
        elif "from kbo_seasons" in normalized:
            response_key = "season_start"
        elif "select coalesce(ks.season_year" in normalized:
            response_key = "game_year"
        elif "from game g" in normalized:
            response_key = "series"
        else:
            raise AssertionError(f"Unexpected synthetic Oracle query: {sql}")
        self.rows = self.connection.responses.get(response_key, [])
        if self.connection.tuple_rows:
            columns = _ORACLE_RESULT_COLUMNS[response_key]
            self.description = [(column.upper(),) for column in columns]
            self.rows = [
                (
                    tuple(row[column] for column in columns)
                    if isinstance(row, dict)
                    else row
                )
                for row in self.rows
            ]

    async def fetchone(self):
        return self.rows[0] if self.rows else None

    async def fetchall(self):
        return list(self.rows)

    async def close(self) -> None:
        self.closed = True


class _SyntheticOracleConnection:
    backend = "oracle"

    def __init__(self, responses, *, tuple_rows=False) -> None:
        self.responses = responses
        self.tuple_rows = tuple_rows
        self.cursors = []

    def cursor(self):
        cursor = _SyntheticOracleCursor(self)
        self.cursors.append(cursor)
        return cursor


class _SyntheticPool:
    def __init__(self, connection) -> None:
        self.oracle_connection = connection

    @asynccontextmanager
    async def connection(self):
        yield self.oracle_connection


class _SyntheticTeamResolver:
    def resolve_canonical(self, team_code, _year):
        return team_code

    def display_name(self, team_code):
        return team_code


@pytest.mark.asyncio
async def test_collect_game_evidence_reads_oracle_connection_without_psycopg_cursor_options():
    connection = _SyntheticOracleConnection(
        {
            "game": [
                {
                    "game_id": "synthetic-game",
                    "game_date": date(2099, 4, 1),
                    "game_status": "SCHEDULED",
                    "home_team": "LG",
                    "away_team": "KT",
                    "home_pitcher": None,
                    "away_pitcher": None,
                    "season_id": 2099,
                    "home_score": None,
                    "away_score": None,
                    "season_year": 2099,
                    "league_type_code": 0,
                    "stadium_name": None,
                    "start_time": None,
                    "weather": None,
                }
            ],
            "lineups": [
                {
                    "team_code": "LG",
                    "player_name": "Synthetic Starter",
                    "batting_order": 1,
                    "is_starter": True,
                },
                {
                    "team_code": "LG",
                    "player_name": "Synthetic Substitute",
                    "batting_order": 10,
                    "is_starter": 0,
                },
                {
                    "team_code": "LG",
                    "player_name": "Synthetic Legacy Starter",
                    "batting_order": 2,
                    "is_starter": None,
                },
            ],
            "summary": [],
        },
        tuple_rows=True,
    )
    evidence = await _collect_game_evidence(
        _SyntheticPool(connection),
        SimpleNamespace(game_id="synthetic-game", league_context={}),
        year=2099,
        home_team_code="LG",
        away_team_code="KT",
        home_team_name="LG",
        away_team_name="KT",
        team_resolver=_SyntheticTeamResolver(),
    )

    assert evidence.game_row_found is True
    assert evidence.game_date == "2099-04-01"
    assert evidence.home_lineup == ["Synthetic Starter", "Synthetic Legacy Starter"]
    assert len(connection.cursors) == 3
    assert all(cursor.closed for cursor in connection.cursors)
    game_sql = connection.cursors[0].executed[0][0]
    assert "::int" not in game_sql.lower()
    assert "fetch first 1 rows only" in game_sql.lower()
    lineup_sql = connection.cursors[1].executed[0][0]
    assert "coalesce(is_starter, true)" not in lineup_sql.lower()


@pytest.mark.asyncio
async def test_missing_game_row_still_returns_manual_data_request():
    pool = _SyntheticPool(_SyntheticOracleConnection({"game": []}))
    payload = SimpleNamespace(game_id="synthetic-game", league_context={})
    evidence = await _collect_game_evidence(
        pool,
        payload,
        year=2099,
        home_team_code="LG",
        away_team_code="KT",
        home_team_name="LG",
        away_team_name="KT",
        team_resolver=_SyntheticTeamResolver(),
    )

    request = await _build_manual_data_request(
        pool,
        payload,
        evidence,
        SimpleNamespace(
            home_pitcher_present=False,
            away_pitcher_present=False,
            lineup_announced=False,
        ),
    )

    assert evidence.game_row_found is False
    assert request is not None
    assert request["code"] == MANUAL_BASEBALL_DATA_REQUIRED_CODE


@pytest.mark.asyncio
async def test_lookup_stage_start_date_uses_oracle_query_adapter():
    connection = _SyntheticOracleConnection(
        {"season_start": [{"start_date": date(2099, 3, 20)}]},
        tuple_rows=True,
    )

    result = await _lookup_stage_start_date(
        _SyntheticPool(connection), season_year=2099, league_type_code=5
    )

    assert result == date(2099, 3, 20)
    sql, params = connection.cursors[0].executed[0]
    assert "fetch first 1 rows only" in sql.lower()
    assert "::int" not in sql.lower()
    assert params == {"p1": 2099, "p2": 5}
    assert connection.cursors[0].closed is True


@pytest.mark.asyncio
async def test_lookup_stage_start_date_propagates_database_failures():
    class FailingPool:
        @asynccontextmanager
        async def connection(self):
            raise TimeoutError("synthetic Oracle connection failure")
            yield None

    with pytest.raises(HTTPException) as exc:
        await _lookup_stage_start_date(
            FailingPool(), season_year=2099, league_type_code=5
        )

    assert exc.value.status_code == 503
    assert "synthetic Oracle connection failure" not in str(exc.value.detail)


@pytest.mark.asyncio
async def test_resolve_year_from_season_id_uses_oracle_query_adapter():
    connection = _SyntheticOracleConnection(
        {"season_year": [{"season_year": 2099}]},
        tuple_rows=True,
    )

    result = await _resolve_year_from_season_id(
        _SyntheticPool(connection), season_id="2099"
    )

    assert result == 2099
    sql, params = connection.cursors[0].executed[0]
    assert "fetch first 1 rows only" in sql.lower()
    assert params == {"p1": 2099}
    assert connection.cursors[0].closed is True


@pytest.mark.asyncio
async def test_resolve_year_from_game_context_uses_oracle_query_adapter():
    connection = _SyntheticOracleConnection(
        {"game_year": [{"season_year": 2099}]},
        tuple_rows=True,
    )

    result = await _resolve_year_from_game_context(
        _SyntheticPool(connection), game_id="synthetic-game", game_date=None
    )

    assert result == 2099
    sql, params = connection.cursors[0].executed[0]
    assert "::int" not in sql.lower()
    assert "fetch first 1 rows only" in sql.lower()
    assert params == {"p1": "synthetic-game"}
    assert connection.cursors[0].closed is True


@pytest.mark.asyncio
async def test_fetch_series_state_uses_oracle_query_adapter_and_mapping_rows():
    connection = _SyntheticOracleConnection(
        {
            "series": [
                {
                    "game_id": "synthetic-prior-1",
                    "game_date": date(2099, 10, 8),
                    "home_team_code": "LG",
                    "away_team_code": "KT",
                    "home_score": 2,
                    "away_score": 1,
                },
                {
                    "game_id": "synthetic-prior-2",
                    "game_date": date(2099, 10, 9),
                    "home_team_code": "KT",
                    "away_team_code": "LG",
                    "home_score": 1,
                    "away_score": 3,
                },
            ]
        },
        tuple_rows=True,
    )
    evidence = GameEvidence(
        season_year=2099,
        home_team_code="LG",
        away_team_code="KT",
        home_team_name="LG",
        away_team_name="KT",
        game_id="synthetic-current",
        game_date="2099-10-10",
        league_type_code=5,
        stage_label="KS",
    )

    result = await _fetch_series_state(connection, evidence)

    assert result is not None
    assert result.game_no == 3
    assert result.previous_games == 2
    assert result.home_team_wins == 2
    assert result.away_team_wins == 0
    assert connection.cursors[0].closed is True
    sql, params = connection.cursors[0].executed[0]
    assert "::int" not in sql.lower()
    assert ":p1" in sql and params["p1"] == 2099
