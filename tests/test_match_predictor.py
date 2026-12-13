"""Regression coverage for recent-game matchup aggregation."""

import asyncio
import sqlite3

import pytest

from app.core.match_predictor import MatchPredictor


class _SQLiteAsyncCursor:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection
        self.cursor = None

    async def __aenter__(self) -> "_SQLiteAsyncCursor":
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        del exc_type, exc, traceback
        if self.cursor is not None:
            self.cursor.close()

    async def execute(self, query: str, params: tuple) -> None:
        self.cursor = self.connection.execute(query.replace("%s", "?"), params)

    async def fetchone(self):
        return self.cursor.fetchone() if self.cursor is not None else None

    async def fetchall(self):
        return self.cursor.fetchall() if self.cursor is not None else []


class _SQLiteAsyncConnection:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection

    def cursor(self, *, row_factory=None) -> _SQLiteAsyncCursor:
        del row_factory
        return _SQLiteAsyncCursor(self.connection)


def _build_recent_game_database() -> sqlite3.Connection:
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    connection.executescript("""
        CREATE TABLE game (
            game_id INTEGER PRIMARY KEY,
            game_date TEXT
        );
        CREATE TABLE game_batting_stats (
            game_id INTEGER,
            player_id TEXT,
            hits INTEGER,
            at_bats INTEGER,
            home_runs INTEGER,
            rbi INTEGER
        );
        CREATE TABLE game_pitching_stats (
            game_id INTEGER,
            player_id TEXT,
            innings_pitched REAL,
            earned_runs INTEGER,
            strikeouts INTEGER,
            wins INTEGER
        );
        """)

    for game_id in range(1, 7):
        connection.execute(
            "INSERT INTO game (game_id, game_date) VALUES (?, ?)",
            (game_id, f"2025-04-{game_id:02d}"),
        )
        connection.execute(
            """
            INSERT INTO game_batting_stats
                (game_id, player_id, hits, at_bats, home_runs, rbi)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (game_id, "batter-1", game_id, 10, game_id % 2, game_id * 2),
        )
        connection.execute(
            """
            INSERT INTO game_pitching_stats
                (game_id, player_id, innings_pitched, earned_runs, strikeouts, wins)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (game_id, "pitcher-1", 1.0, game_id, game_id, 1),
        )

    connection.commit()
    return connection


@pytest.mark.parametrize(
    "role, player_id, expected",
    [
        (
            "batter",
            "batter-1",
            {"games": 5, "hits": 20, "ab": 50, "hr": 2, "rbi": 40},
        ),
        (
            "pitcher",
            "pitcher-1",
            {"games": 5, "ip": 5.0, "er": 20, "k": 20, "w": 5},
        ),
    ],
)
def test_recent_form_aggregates_only_the_latest_limited_games(
    role: str, player_id: str, expected: dict
) -> None:
    database = _build_recent_game_database()
    try:
        predictor = MatchPredictor(_SQLiteAsyncConnection(database))
        recent_form = asyncio.run(predictor._get_recent_form(player_id, role, limit=5))
    finally:
        database.close()

    assert recent_form == expected


def test_predict_resolves_same_name_players_by_requested_role() -> None:
    database = sqlite3.connect(":memory:")
    database.row_factory = sqlite3.Row
    database.executescript("""
        CREATE TABLE player_basic (player_id TEXT, name TEXT);
        CREATE TABLE teams (team_id TEXT, team_name TEXT);
        CREATE TABLE player_season_pitching (
            player_id TEXT, team_code TEXT, season INTEGER
        );
        CREATE TABLE player_season_batting (
            player_id TEXT, team_code TEXT, season INTEGER
        );
        CREATE TABLE game (game_id INTEGER, game_date TEXT);
        CREATE TABLE game_batting_stats (
            game_id INTEGER, player_id TEXT, hits INTEGER, at_bats INTEGER,
            home_runs INTEGER, rbi INTEGER
        );
        CREATE TABLE game_pitching_stats (
            game_id INTEGER, player_id TEXT, innings_pitched REAL,
            earned_runs INTEGER, strikeouts INTEGER, wins INTEGER
        );
        CREATE TABLE game_events (
            pitcher_id TEXT, batter_id TEXT, result_type TEXT
        );
        INSERT INTO player_basic VALUES ('pitcher-1', 'SYNTHETIC_DUPLICATE_NAME');
        INSERT INTO player_basic VALUES ('batter-1', 'SYNTHETIC_DUPLICATE_NAME');
        INSERT INTO teams VALUES ('A', 'Team A');
        INSERT INTO teams VALUES ('B', 'Team B');
        INSERT INTO player_season_pitching VALUES ('pitcher-1', 'A', 2025);
        INSERT INTO player_season_batting VALUES ('batter-1', 'B', 2025);
        """)

    try:
        predictor = MatchPredictor(_SQLiteAsyncConnection(database))
        result = asyncio.run(
            predictor.predict(
                "SYNTHETIC_DUPLICATE_NAME", "SYNTHETIC_DUPLICATE_NAME", 2025
            )
        )
    finally:
        database.close()

    assert result.get("result") != "Same Team"
    assert "predicted_winner" in result


@pytest.mark.parametrize("role", ["pitcher", "batter"])
def test_predict_requires_manual_identity_for_same_role_name_ambiguity(
    role: str,
) -> None:
    def run_with_order(reverse: bool) -> dict:
        database = sqlite3.connect(":memory:")
        database.row_factory = sqlite3.Row
        database.executescript("""
            CREATE TABLE player_basic (player_id TEXT, name TEXT);
            CREATE TABLE player_season_pitching (
                player_id TEXT, team_code TEXT, season INTEGER
            );
            CREATE TABLE player_season_batting (
                player_id TEXT, team_code TEXT, season INTEGER
            );
            """)
        ambiguous_players = [
            ("ambiguous-a", "TEAM_A"),
            ("ambiguous-b", "TEAM_B"),
        ]
        if reverse:
            ambiguous_players.reverse()

        if role == "pitcher":
            database.execute(
                "INSERT INTO player_basic VALUES (?, ?)",
                ("unique-batter", "SYNTHETIC_UNIQUE_BATTER"),
            )
            database.execute(
                "INSERT INTO player_season_batting VALUES (?, ?, ?)",
                ("unique-batter", "TEAM_C", 2025),
            )
            ambiguous_table = "player_season_pitching"
            pitcher_name = "SYNTHETIC_AMBIGUOUS"
            batter_name = "SYNTHETIC_UNIQUE_BATTER"
        else:
            database.execute(
                "INSERT INTO player_basic VALUES (?, ?)",
                ("unique-pitcher", "SYNTHETIC_UNIQUE_PITCHER"),
            )
            database.execute(
                "INSERT INTO player_season_pitching VALUES (?, ?, ?)",
                ("unique-pitcher", "TEAM_C", 2025),
            )
            ambiguous_table = "player_season_batting"
            pitcher_name = "SYNTHETIC_UNIQUE_PITCHER"
            batter_name = "SYNTHETIC_AMBIGUOUS"

        for player_id, team_code in ambiguous_players:
            database.execute(
                "INSERT INTO player_basic VALUES (?, ?)",
                (player_id, "SYNTHETIC_AMBIGUOUS"),
            )
            database.execute(
                f"INSERT INTO {ambiguous_table} VALUES (?, ?, ?)",
                (player_id, team_code, 2025),
            )

        try:
            predictor = MatchPredictor(_SQLiteAsyncConnection(database))
            return asyncio.run(predictor.predict(pitcher_name, batter_name, 2025))
        finally:
            database.close()

    forward_result = run_with_order(reverse=False)
    reverse_result = run_with_order(reverse=True)

    assert forward_result == reverse_result
    assert forward_result["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    manual_request = forward_result["manual_data_required"]
    assert manual_request["scope"] == "match_predictor.player_identity"
    assert manual_request["blocking"] is True
    assert manual_request["role"] == role
    assert manual_request["year"] == 2025
    assert {item["key"] for item in manual_request["missing_items"]} == {
        "player_id",
        "team_code",
    }
    assert manual_request["expected_source"] == (
        "trusted_internal_database_or_approved_internal_sync"
    )
    assert "MANUAL_BASEBALL_DATA_REQUIRED" in forward_result["message"]


def test_predict_requires_manual_team_code_when_unique_player_team_is_missing() -> None:
    database = sqlite3.connect(":memory:")
    database.row_factory = sqlite3.Row
    database.executescript("""
        CREATE TABLE player_basic (player_id TEXT, name TEXT);
        CREATE TABLE player_season_pitching (
            player_id TEXT, team_code TEXT, season INTEGER
        );
        CREATE TABLE player_season_batting (
            player_id TEXT, team_code TEXT, season INTEGER
        );
        INSERT INTO player_basic VALUES ('pitcher-1', 'SYNTHETIC_NO_TEAM');
        INSERT INTO player_season_pitching VALUES ('pitcher-1', NULL, 2025);
        """)

    try:
        predictor = MatchPredictor(_SQLiteAsyncConnection(database))
        result = asyncio.run(
            predictor.predict("SYNTHETIC_NO_TEAM", "SYNTHETIC_NO_TEAM", 2025)
        )
    finally:
        database.close()

    assert result["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert result["manual_data_required"]["missing_items"]
    assert any(
        item["key"] == "team_code"
        for item in result["manual_data_required"]["missing_items"]
    )


def test_matchup_tool_surfaces_manual_identity_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from app.agents.baseball_agent import BaseballStatisticsAgent

    manual_message = "MANUAL_BASEBALL_DATA_REQUIRED: 신뢰된 내부 DB에서 player_id와 team_code를 확인해 주세요."
    predictor_result = {
        "error": "MANUAL_BASEBALL_DATA_REQUIRED",
        "message": manual_message,
        "manual_data_required": {"scope": "match_predictor.player_identity"},
    }

    class _ManualPredictor:
        async def predict(self, *_args):
            return predictor_result

    agent = object.__new__(BaseballStatisticsAgent)
    monkeypatch.setattr(
        agent,
        "_current_request_context",
        lambda: SimpleNamespace(match_predictor=_ManualPredictor()),
    )

    result = asyncio.run(
        agent._tool_predict_matchup("SYNTHETIC_PITCHER", "SYNTHETIC_BATTER", 2025)
    )

    assert result.success is False
    assert result.data == predictor_result
    assert result.message == manual_message


def test_predict_does_not_use_pitcher_record_for_missing_batter_role() -> None:
    database = sqlite3.connect(":memory:")
    database.row_factory = sqlite3.Row
    database.executescript("""
        CREATE TABLE player_basic (player_id TEXT, name TEXT);
        CREATE TABLE teams (team_id TEXT, team_name TEXT);
        CREATE TABLE player_season_pitching (
            player_id TEXT, team_code TEXT, season INTEGER
        );
        CREATE TABLE player_season_batting (
            player_id TEXT, team_code TEXT, season INTEGER
        );
        INSERT INTO player_basic VALUES ('pitcher-only-1', 'SYNTHETIC_PITCHER_ONLY');
        INSERT INTO teams VALUES ('A', 'Team A');
        INSERT INTO player_season_pitching VALUES ('pitcher-only-1', 'A', 2025);
        """)

    try:
        predictor = MatchPredictor(_SQLiteAsyncConnection(database))
        result = asyncio.run(
            predictor.predict("SYNTHETIC_PITCHER_ONLY", "SYNTHETIC_PITCHER_ONLY", 2025)
        )
    finally:
        database.close()

    assert result == {"error": "Batter 'SYNTHETIC_PITCHER_ONLY' not found."}


def test_predict_does_not_use_batter_record_for_missing_pitcher_role() -> None:
    database = sqlite3.connect(":memory:")
    database.row_factory = sqlite3.Row
    database.executescript("""
        CREATE TABLE player_basic (player_id TEXT, name TEXT);
        CREATE TABLE teams (team_id TEXT, team_name TEXT);
        CREATE TABLE player_season_pitching (
            player_id TEXT, team_code TEXT, season INTEGER
        );
        CREATE TABLE player_season_batting (
            player_id TEXT, team_code TEXT, season INTEGER
        );
        INSERT INTO player_basic VALUES ('batter-only-1', 'SYNTHETIC_BATTER_ONLY');
        INSERT INTO teams VALUES ('B', 'Team B');
        INSERT INTO player_season_batting VALUES ('batter-only-1', 'B', 2025);
        """)

    try:
        predictor = MatchPredictor(_SQLiteAsyncConnection(database))
        result = asyncio.run(
            predictor.predict("SYNTHETIC_BATTER_ONLY", "SYNTHETIC_BATTER_ONLY", 2025)
        )
    finally:
        database.close()

    assert result == {"error": "Pitcher 'SYNTHETIC_BATTER_ONLY' not found."}


def test_agent_request_context_routes_baseball_tools_to_baseball_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.agents import baseball_agent
    from app.core import game_strategist, match_predictor

    class _CapturedTool:
        def __init__(self, connection, **_kwargs) -> None:
            self.connection = connection

    monkeypatch.setattr(baseball_agent, "DatabaseQueryTool", _CapturedTool)
    monkeypatch.setattr(baseball_agent, "RegulationQueryTool", _CapturedTool)
    monkeypatch.setattr(baseball_agent, "GameQueryTool", _CapturedTool)
    monkeypatch.setattr(baseball_agent, "DocumentQueryTool", _CapturedTool)
    monkeypatch.setattr(game_strategist, "GameStrategist", _CapturedTool)
    monkeypatch.setattr(match_predictor, "MatchPredictor", _CapturedTool)

    general_connection = object()
    baseball_connection = object()
    context = baseball_agent.AgentRequestContext.create(
        runtime_id=1,
        connection=general_connection,
        settings=None,
        baseball_connection=baseball_connection,
    )

    assert context.game_query_tool.connection is baseball_connection
    assert context.game_strategist.connection is baseball_connection
    assert context.match_predictor.connection is baseball_connection
    assert context.db_query_tool.connection is baseball_connection
    assert context.regulation_query_tool.connection is general_connection
    assert context.document_query_tool.connection is general_connection

    fallback_context = baseball_agent.AgentRequestContext.create(
        runtime_id=2,
        connection=general_connection,
        settings=None,
    )
    assert fallback_context.db_query_tool.connection is general_connection
    assert fallback_context.game_query_tool.connection is general_connection


def test_predict_surfaces_query_failure_instead_of_player_not_found() -> None:
    class _FailingCursor:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args) -> None:
            return None

        async def execute(self, *_args) -> None:
            raise RuntimeError("synthetic query failure")

    class _FailingConnection:
        def cursor(self, **_kwargs):
            return _FailingCursor()

    predictor = MatchPredictor(_FailingConnection())
    result = asyncio.run(
        predictor.predict("SYNTHETIC_PITCHER", "SYNTHETIC_BATTER", 2025)
    )

    assert "error" in result
    assert "BASEBALL_QUERY_FAILED" in result["error"]
    assert "not found" not in result["error"]


def test_player_lookup_uses_oracle_named_binds_and_normalizes_columns() -> None:
    class _OracleCursor:
        description = [("PLAYER_ID",), ("TEAM_CODE",)]

        def __init__(self) -> None:
            self.executed = []

        async def execute(self, query, params=None) -> None:
            self.executed.append((query, params))

        async def fetchone(self):
            return ("pitcher-1", "TEAM_A")

        async def fetchall(self):
            return [("pitcher-1", "TEAM_A")]

        async def close(self) -> None:
            return None

    class _OracleConnection:
        backend = "oracle"

        def __init__(self) -> None:
            self.cursor_instance = _OracleCursor()

        def cursor(self):
            return self.cursor_instance

    connection = _OracleConnection()
    predictor = MatchPredictor(connection)
    result = asyncio.run(
        predictor._get_player_id_and_team("SYNTHETIC_PLAYER", 2025, "pitcher")
    )

    assert result == ("pitcher-1", "TEAM_A", "pitcher")
    query, params = connection.cursor_instance.executed[0]
    assert "WHERE pb.name = :p1 AND psp.season = :p2" in query
    assert "SELECT DISTINCT pb.player_id, psp.team_code" in query
    assert "FETCH FIRST 2 ROWS ONLY" in query
    assert "%s" not in query and " LIMIT " not in query
    assert params == {"p1": "SYNTHETIC_PLAYER", "p2": 2025}


@pytest.mark.parametrize(
    ("role", "columns", "row", "expected"),
    [
        (
            "batter",
            ["GAMES", "HITS", "AB", "HR", "RBI"],
            (5, 20, 50, 2, 40),
            {"games": 5, "hits": 20, "ab": 50, "hr": 2, "rbi": 40},
        ),
        (
            "pitcher",
            ["GAMES", "IP", "ER", "K", "W"],
            (5, 25.0, 4, 20, 2),
            {"games": 5, "ip": 25.0, "er": 4, "k": 20, "w": 2},
        ),
    ],
)
def test_recent_form_queries_use_oracle_limit_and_normalize_rows(
    role: str, columns: list[str], row: tuple, expected: dict
) -> None:
    from types import SimpleNamespace

    class _OracleCursor:
        description = [SimpleNamespace(name=name) for name in columns]

        def __init__(self) -> None:
            self.executed = []

        async def execute(self, query, params=None) -> None:
            self.executed.append((query, params))

        async def fetchone(self):
            return row

        async def close(self) -> None:
            return None

    class _OracleConnection:
        backend = "oracle"

        def __init__(self) -> None:
            self.cursor_instance = _OracleCursor()

        def cursor(self):
            return self.cursor_instance

    connection = _OracleConnection()
    predictor = MatchPredictor(connection)
    result = asyncio.run(predictor._get_recent_form("synthetic-player", role))

    assert result == expected
    query, params = connection.cursor_instance.executed[0]
    assert "ORDER BY g.game_date DESC NULLS LAST, g.game_id DESC" in query
    assert "FETCH FIRST :p2 ROWS ONLY" in query
    assert "%s" not in query and " LIMIT " not in query
    assert params == {"p1": "synthetic-player", "p2": 5}


def test_head_to_head_query_maps_oracle_aggregate_row() -> None:
    from types import SimpleNamespace

    class _OracleCursor:
        description = [
            SimpleNamespace(name=name) for name in ("PA", "HITS", "HR", "K", "BB")
        ]

        def __init__(self) -> None:
            self.executed = []

        async def execute(self, query, params=None) -> None:
            self.executed.append((query, params))

        async def fetchone(self):
            return (3, 2, 1, 0, 1)

        async def close(self) -> None:
            return None

    class _OracleConnection:
        backend = "oracle"

        def __init__(self) -> None:
            self.cursor_instance = _OracleCursor()

        def cursor(self):
            return self.cursor_instance

    connection = _OracleConnection()
    predictor = MatchPredictor(connection)
    result = asyncio.run(predictor._get_head_to_head("pitcher-1", "batter-1"))

    assert result == {"pa": 3, "hits": 2, "hr": 1, "k": 0, "bb": 1, "avg": 1.0}
    query, params = connection.cursor_instance.executed[0]
    assert "WHERE pitcher_id = :p1 AND batter_id = :p2" in query
    assert "%s" not in query and " LIMIT " not in query
    assert params == {"p1": "pitcher-1", "p2": "batter-1"}


def test_predict_surfaces_oracle_failure_after_successful_player_lookups() -> None:
    from types import SimpleNamespace

    class _OracleCursor:
        def __init__(self, row, columns, error=None) -> None:
            self.row = row
            self.description = [SimpleNamespace(name=name) for name in columns]
            self.error = error

        async def execute(self, *_args) -> None:
            if self.error is not None:
                raise self.error

        async def fetchone(self):
            return self.row

        async def fetchall(self):
            return [] if self.row is None else [self.row]

        async def close(self) -> None:
            return None

    class _OracleConnection:
        backend = "oracle"

        def __init__(self) -> None:
            player_columns = ["PLAYER_ID", "TEAM_CODE"]
            self.cursors = [
                _OracleCursor(("p-1", "TEAM_A"), player_columns),
                _OracleCursor(("b-1", "TEAM_B"), player_columns),
                _OracleCursor(None, [], RuntimeError("synthetic H2H failure")),
            ]

        def cursor(self):
            return self.cursors.pop(0)

    predictor = MatchPredictor(_OracleConnection())
    result = asyncio.run(
        predictor.predict("SYNTHETIC_PITCHER", "SYNTHETIC_BATTER", 2025)
    )

    assert result == {"error": "BASEBALL_QUERY_FAILED: baseball data query failed."}
