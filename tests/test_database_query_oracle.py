"""Strict synthetic coverage for DatabaseQueryTool's Oracle read boundary."""

from datetime import date
from types import SimpleNamespace
import logging

import pytest

from app.agents.baseball_agent import AgentRequestContext
from app.core.baseball_query import adapt_baseball_connection
from app.tools.database_query import DatabaseQueryTool
from app.tools import team_mapping_loader
from app.tools.team_mapping_loader import (
    fetch_team_mapping_rows,
    load_team_mappings_with_retry,
)


class _StrictOracleCursor:
    def __init__(self, rows=(), columns=(), error=None) -> None:
        self.rows = list(rows)
        self.description = [SimpleNamespace(name=column) for column in columns]
        self.error = error
        self.executed = []
        self.closed = False

    async def execute(self, sql, params=None) -> None:
        oracle_sql = sql.lower()
        if any(
            token in oracle_sql
            for token in (
                "%s",
                " limit ",
                "any(",
                "::",
                "ilike",
                "make_date(",
                "information_schema",
                "distinct on",
                "true",
                "false",
            )
        ):
            raise AssertionError(f"PostgreSQL-only SQL reached Oracle: {sql}")
        if params is not None and not isinstance(params, dict):
            raise AssertionError("Oracle binds must be named")
        self.executed.append((sql, params))
        if self.error is not None:
            raise self.error
        if "FROM dual" in sql and "AS available" in sql:
            self.rows = [(0,)]
            self.description = [SimpleNamespace(name="AVAILABLE")]
        elif "user_tab_columns" in sql:
            self.rows = [("AWARD_YEAR",), ("AWARD_TYPE",)]
            self.description = [SimpleNamespace(name="COLUMN_NAME")]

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


class _StrictOracleConnection:
    backend = "oracle"

    def __init__(self, cursor_factory=None) -> None:
        self.cursor_factory = cursor_factory or (lambda: _StrictOracleCursor())
        self.cursors = []

    def cursor(self):
        cursor = self.cursor_factory()
        self.cursors.append(cursor)
        return cursor


class _ScriptedOracleCursor(_StrictOracleCursor):
    async def execute(self, sql, params=None) -> None:
        self.rows = []
        self.description = []
        await super().execute(sql, params)
        lowered = sql.lower()
        if (
            "from player_basic" in lowered
            and "player_id" in lowered
            and "name" in lowered
        ):
            self.rows = [(700001, "SYNTHETIC_PLAYER")]
            self.description = [
                SimpleNamespace(name="PLAYER_ID"),
                SimpleNamespace(name="NAME"),
            ]
        elif "select distinct name from player_basic" in lowered:
            self.rows = [("SYNTHETIC_PLAYER",)]
            self.description = [SimpleNamespace(name="NAME")]
        elif "from teams t" in lowered and "team_franchises" in lowered:
            self.rows = [("SYNTHETIC_TEAM", "Synthetic Team", 700, 2025, 1, "SYN")]
            self.description = [
                SimpleNamespace(name="TEAM_ID"),
                SimpleNamespace(name="TEAM_NAME"),
                SimpleNamespace(name="FRANCHISE_ID"),
                SimpleNamespace(name="FOUNDED_YEAR"),
                SimpleNamespace(name="IS_ACTIVE"),
                SimpleNamespace(name="CURRENT_CODE"),
            ]


class _CareerStatsOracleCursor(_ScriptedOracleCursor):
    async def execute(self, sql, params=None) -> None:
        await super().execute(sql, params)
        lowered = sql.lower()
        if "exact_match_order" in lowered and "from player_basic" in lowered:
            self.rows = [(700001, "SYNTHETIC_PLAYER", 0, 0)]
            self.description = [
                SimpleNamespace(name="PLAYER_ID"),
                SimpleNamespace(name="NAME"),
                SimpleNamespace(name="EXACT_MATCH_ORDER"),
                SimpleNamespace(name="CANONICAL_MATCH_ORDER"),
            ]
        elif "from player_season_batting psb" in lowered:
            self.rows = [(700001, "SYNTHETIC_PLAYER", 100, 0.4, 0.544)]
            self.description = [
                SimpleNamespace(name="PLAYER_ID"),
                SimpleNamespace(name="PLAYER_NAME"),
                SimpleNamespace(name="TOTAL_PA"),
                SimpleNamespace(name="CAREER_OBP"),
                SimpleNamespace(name="CAREER_SLG"),
            ]
        elif "from player_season_pitching psp" in lowered:
            self.rows = [(700001, "SYNTHETIC_PLAYER", 4)]
            self.description = [
                SimpleNamespace(name="PLAYER_ID"),
                SimpleNamespace(name="PLAYER_NAME"),
                SimpleNamespace(name="TOTAL_WINS"),
            ]


class _PositionComparisonOracleCursor(_ScriptedOracleCursor):
    async def execute(self, sql, params=None) -> None:
        await super().execute(sql, params)
        lowered = sql.lower()
        if (
            "from player_season_fielding" in lowered
            and "with primary_positions" not in lowered
        ):
            self.rows = [("1B", 100, 900.0)]
            self.description = [
                SimpleNamespace(name="POSITION_ID"),
                SimpleNamespace(name="GAMES"),
                SimpleNamespace(name="INNINGS"),
            ]
        elif "having count(*) > 1" in lowered:
            self.rows = []
            self.description = [
                SimpleNamespace(name="PLAYER_ID"),
                SimpleNamespace(name="ROW_COUNT"),
            ]
        elif "with primary_positions" in lowered:
            self.rows = [(2, 400.0, 110.0, 12.0, 60.0, 0.280, 0.350, 0.430, 0.780)]
            self.description = [
                SimpleNamespace(name="SAMPLE_SIZE"),
                SimpleNamespace(name="PLATE_APPEARANCES"),
                SimpleNamespace(name="HITS"),
                SimpleNamespace(name="HOME_RUNS"),
                SimpleNamespace(name="RBI"),
                SimpleNamespace(name="AVG"),
                SimpleNamespace(name="OBP"),
                SimpleNamespace(name="SLG"),
                SimpleNamespace(name="OPS"),
            ]


def _tool_with_oracle_connection():
    connection = _StrictOracleConnection(_ScriptedOracleCursor)
    tool = DatabaseQueryTool(connection)
    tool._mapping_load_pending = False
    return connection, tool


@pytest.mark.asyncio
async def test_home_win_rate_leaderboard_uses_named_rows_and_oracle_season_schema():
    raw_cursor = _StrictOracleCursor(
        rows=[("LG 트윈스", 0.667, 4, 2, 1)],
        columns=["TEAM_NAME", "WIN_RATE", "GAMES", "WINS", "TOTAL_QUALIFIED_TEAMS"],
    )
    connection = _StrictOracleConnection(lambda: raw_cursor)
    tool = DatabaseQueryTool(connection)
    tool._mapping_load_pending = False
    tool.get_team_variants = lambda *_args, **_kwargs: ["LG", "LG_TWINS"]

    result = await tool.get_team_leaderboard(
        "home_win_rate", 2026, "batting", team_filter="LG", limit=10
    )

    assert result["error"] is None
    assert result["found"] is True
    assert result["total_qualified_players"] == 1
    assert result["leaderboard"] == [
        {
            "team_name": "LG 트윈스",
            "stat_value": 0.667,
            "details": {"games": 4, "wins": 2, "type": "team_home_win_rate"},
        }
    ]
    query, binds = raw_cursor.executed[0]
    normalized_query = " ".join(query.lower().split())
    assert "left join kbo_seasons ks on g.season_id = ks.season_id" in normalized_query
    assert "coalesce(" in normalized_query and "ks.season_year" in normalized_query
    assert "extract(year from g.game_date)" in normalized_query
    assert "ks.league_type_code, 0) = 0" in normalized_query
    assert "= :p1" in normalized_query
    assert "upper(trim(coalesce(g.game_status, ''))) in (" in normalized_query
    assert (
        "'completed', 'draw', 'final', 'finished', 'done', 'end', 'e', 'f', 'tie', 'd'"
        in normalized_query
    )
    assert "nvl(g.is_dummy, 0) = 0" in normalized_query
    assert "g.game_id not like 'mock%'" in normalized_query
    assert "count(*) over() as total_qualified_teams" in normalized_query
    assert "g.season =" not in normalized_query
    assert "g.status in" not in normalized_query
    assert "t.team_id in (:p2, :p3)" in normalized_query
    assert "fetch first :p4 rows only" in normalized_query
    assert binds == {"p1": 2026, "p2": "LG", "p3": "LG_TWINS", "p4": 10}


@pytest.mark.asyncio
async def test_oracle_cursor_uses_named_binds_expands_team_filters_and_normalizes_rows():
    raw_cursor = _StrictOracleCursor(
        rows=[("SYNTHETIC_TEAM_A",)], columns=["TEAM_CODE"]
    )
    connection = adapt_baseball_connection(_StrictOracleConnection(lambda: raw_cursor))

    async with connection.cursor(row_factory=object()) as cursor:
        await cursor.execute(
            "SELECT team_code FROM teams WHERE team_code = ANY(%s) LIMIT %s",
            (["SYNTHETIC_TEAM_A", "SYNTHETIC_TEAM_B"], 3),
        )
        row = await cursor.fetchone()

    sql, binds = raw_cursor.executed[0]
    assert "team_code IN (:p1_1, :p1_2)" in sql
    assert "FETCH FIRST :p2 ROWS ONLY" in sql
    assert binds == {
        "p1_1": "SYNTHETIC_TEAM_A",
        "p1_2": "SYNTHETIC_TEAM_B",
        "p2": 3,
    }
    assert row == {"team_code": "SYNTHETIC_TEAM_A"}
    assert raw_cursor.closed


@pytest.mark.asyncio
async def test_oracle_cursor_handles_empty_team_filter_and_null_casts():
    raw_cursor = _StrictOracleCursor(rows=[(None,)], columns=["POSITION"])
    connection = adapt_baseball_connection(_StrictOracleConnection(lambda: raw_cursor))

    async with connection.cursor() as cursor:
        await cursor.execute(
            "SELECT NULL::text AS position FROM players WHERE team_code = ANY(%s)",
            ([],),
        )
        row = await cursor.fetchone()

    sql, binds = raw_cursor.executed[0]
    assert "CAST(NULL AS VARCHAR2(4000)) AS position" in sql
    assert "1 = 0" in sql
    assert binds == {}
    assert row == {"position": None}


@pytest.mark.asyncio
async def test_oracle_table_column_probe_uses_user_tab_columns():
    raw_cursor = _StrictOracleCursor()
    connection = adapt_baseball_connection(_StrictOracleConnection(lambda: raw_cursor))

    async with connection.cursor() as cursor:
        await cursor.execute(
            """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = %s
            """,
            ("awards",),
        )
        rows = await cursor.fetchall()

    sql, binds = raw_cursor.executed[0]
    assert "user_tab_columns" in sql
    assert "information_schema" not in sql
    assert binds == {"p1": "AWARDS"}
    assert rows == [
        {"column_name": "AWARD_YEAR"},
        {"column_name": "AWARD_TYPE"},
    ]


@pytest.mark.asyncio
async def test_oracle_scalar_rewrites_keep_ordered_named_binds():
    raw_cursor = _StrictOracleCursor(rows=[(None,)], columns=["LABEL"])
    connection = adapt_baseball_connection(_StrictOracleConnection(lambda: raw_cursor))

    async with connection.cursor() as cursor:
        await cursor.execute(
            """
            SELECT NULL::text AS label,
                   (1::double precision / 2::numeric) AS ratio
            FROM synthetic_rows
            WHERE event_date >= make_date(%s, 1, 1)
              AND event_label ILIKE %s
            ORDER BY event_id
            LIMIT %s
            """,
            (2026, "SYNTHETIC%", 5),
        )

    sql, binds = raw_cursor.executed[0]
    normalized_sql = " ".join(sql.lower().split())
    assert "cast(null as varchar2(4000)) as label" in normalized_sql
    assert "(1 / 2) as ratio" in normalized_sql
    assert "to_date(to_char(:p1, 'fm0000') || '-01-01', 'yyyy-mm-dd')" in normalized_sql
    assert "lower(event_label) like lower(:p2)" in normalized_sql
    assert "fetch first :p3 rows only" in normalized_sql
    assert binds == {"p1": 2026, "p2": "SYNTHETIC%", "p3": 5}


@pytest.mark.asyncio
async def test_database_query_tool_preserves_successful_empty_season_result():
    connection = _StrictOracleConnection()
    tool = DatabaseQueryTool(connection)
    tool._mapping_load_pending = False

    result = await tool.get_player_season_stats(
        "SYNTHETIC_PLAYER", 2026, position="both"
    )

    assert result["found"] is False
    assert result["error"] is None
    assert result["season_data_available"] is False
    assert len(connection.cursors) == 1
    assert len(connection.cursors[0].executed) == 5


@pytest.mark.asyncio
async def test_oracle_query_failure_is_not_converted_to_an_empty_result():
    connection = _StrictOracleConnection(
        lambda: _StrictOracleCursor(error=RuntimeError("synthetic Oracle failure"))
    )
    tool = DatabaseQueryTool(connection)
    tool._mapping_load_pending = False

    result = await tool.get_player_season_stats(
        "SYNTHETIC_PLAYER", 2026, position="batting"
    )

    assert result["found"] is False
    assert "synthetic Oracle failure" in result["error"]
    assert connection.cursors[0].closed


@pytest.mark.asyncio
async def test_request_context_runs_statistics_only_on_the_baseball_connection():
    baseball_connection = _StrictOracleConnection(_ScriptedOracleCursor)
    general_connection = object()
    context = AgentRequestContext.create(
        runtime_id=11,
        connection=general_connection,
        settings=None,
        baseball_connection=baseball_connection,
    )
    context.db_query_tool._mapping_load_pending = False

    result = await context.db_query_tool.get_player_season_stats(
        "SYNTHETIC_PLAYER", 2026, position="batting"
    )

    assert result["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert context.db_query_tool.connection.raw_connection is baseball_connection
    assert baseball_connection.cursors
    assert context.regulation_query_tool.connection is general_connection
    assert context.document_query_tool.connection is general_connection
    assert context.game_query_tool.connection is baseball_connection
    assert context.game_strategist.connection is baseball_connection
    assert context.match_predictor.connection is baseball_connection


def test_request_context_preserves_general_connection_when_baseball_is_unconfigured():
    general_connection = object()

    context = AgentRequestContext.create(
        runtime_id=12,
        connection=general_connection,
        settings=None,
    )

    assert context.db_query_tool.connection is general_connection
    assert context.regulation_query_tool.connection is general_connection
    assert context.document_query_tool.connection is general_connection
    assert context.game_query_tool.connection is general_connection
    assert context.game_strategist.connection is general_connection
    assert context.match_predictor.connection is general_connection


@pytest.mark.asyncio
async def test_oracle_recent_pitcher_window_uses_numeric_boolean_filter():
    connection, tool = _tool_with_oracle_connection()
    cursor = tool.connection.cursor()

    await tool._fetch_recent_pitcher_window(
        cursor,
        player_id=700001,
        year=2025,
        is_starter=False,
        recent_games=5,
    )

    sql, binds = connection.cursors[0].executed[0]
    assert "COALESCE(gps.is_starting, 0) = :p3" in sql
    assert binds == {"p1": 700001, "p2": 2025, "p3": 0, "p4": 5}
    await cursor.close()


@pytest.mark.asyncio
async def test_registered_database_query_families_emit_oracle_sql():
    cases = (
        (
            "player season statistics",
            lambda tool: tool.get_player_season_stats(
                "SYNTHETIC_PLAYER", 2026, position="batting"
            ),
            ("player_season_batting", "lower(", "escape '!'"),
        ),
        (
            "player career",
            lambda tool: tool.get_player_career_stats("SYNTHETIC_PLAYER"),
            ("row_number() over", "fetch first 1 rows only"),
        ),
        (
            "batched player statistics",
            lambda tool: tool.get_player_season_stats_batch(["SYNTHETIC_PLAYER"], 2026),
            ("requested(player_order, requested_name) as", "from dual"),
        ),
        (
            "batting leaderboard",
            lambda tool: tool.get_team_leaderboard(
                "home_runs", 2026, "batting", team_filter="LG"
            ),
            ("canonical_row_number", " in (:p2_1"),
        ),
        (
            "pitching leaderboard",
            lambda tool: tool.get_team_leaderboard(
                "era", 2026, "pitching", team_filter="LG"
            ),
            ("normalized_pitching", " in (:p2_1"),
        ),
        (
            "player validation",
            lambda tool: tool.validate_player_exists("SYNTHETIC_PLAYER", 2026),
            ("join player_basic", "union", "lower(pb.name) like lower(:p1)"),
        ),
        (
            "team rank",
            # team_standings_daily 경로는 진행 중인 시즌에만 실행된다.
            lambda tool: tool.get_team_season_rank("LG", date.today().year),
            ("to_date(to_char(:p1", " in (:p3_1"),
        ),
        (
            "team at rank",
            lambda tool: tool.get_team_by_season_rank(2025, 1),
            ("ranked_teams", "fetch first 1 rows only"),
        ),
        (
            "team standings",
            lambda tool: tool.get_team_standings(2026, "2026-06-01"),
            ("to_date(to_char(:p1", "standings_date <= :p3"),
        ),
        (
            "awards",
            lambda tool: tool.get_award_winners(2025),
            ("user_tab_columns", "from awards"),
        ),
        (
            "team summary",
            lambda tool: tool.get_team_summary("LG", 2025),
            ("from player_season_batting", " in (:p1_1"),
        ),
        (
            "team metric leaderboard",
            lambda tool: tool.get_team_metric_leaderboard("runs_per_game", 2025),
            ("team_season_batting", "fetch first"),
        ),
        (
            "team fielding metric leaderboard",
            lambda tool: tool.get_team_metric_leaderboard("errors", 2025),
            ("team_season_fielding", "and 1 = 1"),
        ),
        (
            "team form table",
            lambda tool: tool.get_team_form_table(2025, team_name="LG"),
            ("from game", " in (:p"),
        ),
        (
            "team comparison",
            lambda tool: tool.get_team_comparison("LG", "KIA", 2025),
            ("with all_games", "with team_batting"),
        ),
        (
            "team advanced metrics",
            lambda tool: tool.get_team_advanced_metrics("LG", 2024),
            ("with team_batting", "with team_pitching_raw"),
        ),
        (
            "team fielding errors",
            lambda tool: tool.get_team_fielding_error_games("LG", 2025),
            ("game_summary", " in (:p"),
        ),
        (
            "team tough matchups",
            lambda tool: tool.get_team_tough_matchups("LG", 2025),
            ("from game", " in (:p"),
        ),
        (
            "advanced statistics",
            lambda tool: tool.get_advanced_stats("SYNTHETIC_PLAYER", 2025),
            ("player_season_batting", "fetch first"),
        ),
        (
            "position average comparison",
            lambda tool: tool.get_player_position_average_comparison(
                "SYNTHETIC_PLAYER", 2025
            ),
            ("player_season_batting", "player_basic"),
        ),
        (
            "WPA leaders",
            lambda tool: tool.get_player_wpa_leaders(2025, team_name="LG"),
            ("from game_events", " in (:p2_1"),
        ),
        (
            "WPA player windows",
            lambda tool: tool.get_player_wpa_stats("SYNTHETIC_PLAYER", 2025),
            ("player_game_wpa", "fetch first :p3 rows only"),
        ),
        (
            "clutch moments",
            lambda tool: tool.get_clutch_moments("SYNTHETIC_GAME"),
            ("from game_events", "fetch first"),
        ),
    )

    for family, invoke, required_sql in cases:
        connection, tool = _tool_with_oracle_connection()
        result = await invoke(tool)
        result_rows = result if isinstance(result, list) else [result]
        assert result_rows, family
        for result_row in result_rows:
            assert isinstance(result_row, dict), (family, result_row)
            if family in {
                "player season statistics",
                "advanced statistics",
                "position average comparison",
            }:
                assert result_row.get("error") == "MANUAL_BASEBALL_DATA_REQUIRED"
            else:
                assert result_row.get("error") is None, (family, result_row)
        executed_sql = "\n".join(
            sql.lower()
            for cursor in connection.cursors
            for sql, _binds in cursor.executed
        )
        assert executed_sql, family
        assert all(fragment in executed_sql for fragment in required_sql), family
        for postgres_only in ("%s", " limit ", "any(", "::", "distinct on"):
            assert postgres_only not in executed_sql, (family, postgres_only)
        assert all(
            isinstance(binds, dict)
            for cursor in connection.cursors
            for _sql, binds in cursor.executed
        ), family


@pytest.mark.asyncio
async def test_career_batting_and_pitching_queries_bind_the_same_resolved_player_id():
    connection = _StrictOracleConnection(_CareerStatsOracleCursor)
    tool = DatabaseQueryTool(connection)
    tool._mapping_load_pending = False

    result = await tool.get_player_career_stats("SYNTHETIC_PLAYER", "both")

    assert result["error"] is None
    assert result["found"] is True
    assert result["batting_stats"]["player_id"] == 700001
    assert result["batting_stats"]["total_pa"] == 100
    assert result["pitching_stats"]["player_id"] == 700001
    assert result["pitching_stats"]["total_wins"] == 4

    queries = [query for cursor in connection.cursors for query in cursor.executed]
    batting_sql, batting_binds = next(
        (sql, binds)
        for sql, binds in queries
        if "from player_season_batting psb" in sql.lower()
    )
    pitching_sql, pitching_binds = next(
        (sql, binds)
        for sql, binds in queries
        if "from player_season_pitching psp" in sql.lower()
    )
    assert (
        "(case psb.player_id when 59359 then 56632 else psb.player_id end) = :p1"
        in batting_sql.lower()
    )
    assert (
        "(case psp.player_id when 59359 then 56632 else psp.player_id end) = :p1"
        in pitching_sql.lower()
    )
    assert batting_binds["p1"] == pitching_binds["p1"] == 700001
    assert batting_binds["p2"] == pitching_binds["p2"] == 0
    assert "psb.league = 'regular'" in batting_sql.lower()
    assert "psp.league = 'regular'" in pitching_sql.lower()


@pytest.mark.asyncio
async def test_team_mapping_load_uses_oracle_cursor_and_normalized_rows():
    connection = _StrictOracleConnection(_ScriptedOracleCursor)

    rows = await fetch_team_mapping_rows(connection)

    assert rows == [
        {
            "team_id": "SYNTHETIC_TEAM",
            "team_name": "Synthetic Team",
            "franchise_id": 700,
            "founded_year": 2025,
            "is_active": 1,
            "current_code": "SYN",
        }
    ]
    assert connection.cursors[0].closed
    assert "information_schema" not in connection.cursors[0].executed[0][0].lower()
    assert not connection.cursors[0].executed[0][0].rstrip().endswith(";")


@pytest.mark.asyncio
async def test_oracle_team_mapping_primary_failure_retries_on_baseball_pool(
    monkeypatch,
):
    primary = _StrictOracleConnection(
        lambda: _StrictOracleCursor(error=RuntimeError("synthetic primary failure"))
    )
    retry = _StrictOracleConnection(_ScriptedOracleCursor)

    class _RetryPool:
        def connection(self):
            class _Context:
                async def __aenter__(self):
                    return retry

                async def __aexit__(self, *_args):
                    return False

            return _Context()

    monkeypatch.setattr("app.deps.get_baseball_connection_pool", lambda: _RetryPool())
    applied = []
    snapshots = []

    result = await load_team_mappings_with_retry(
        connection=primary,
        fetch_rows=fetch_team_mapping_rows,
        apply_rows=lambda rows, source: applied.append((rows, source)),
        apply_snapshot_rows=lambda rows: snapshots.append(rows),
        load_snapshot=lambda: None,
        logger=logging.getLogger(__name__),
        primary_source="synthetic primary",
        primary_failure_message="primary failed: %s",
        retry_source="synthetic retry",
        retry_failure_message="retry failed: %s",
        snapshot_warning_message="using snapshot with %s rows",
        defaults_warning_message="using default team mappings",
    )

    assert result.degraded is True
    assert result.reason == "oci_retry_recovered"
    assert applied[0][1] == "synthetic retry"
    assert applied[0][0][0]["team_id"] == "SYNTHETIC_TEAM"
    assert snapshots == []
    assert primary.cursors[0].closed
    assert retry.cursors[0].closed


@pytest.mark.asyncio
async def test_oracle_successful_empty_mapping_result_does_not_trigger_retry(
    monkeypatch,
):
    primary = _StrictOracleConnection()
    monkeypatch.setattr(
        "app.deps.get_baseball_connection_pool",
        lambda: pytest.fail("empty success must not trigger retry"),
    )
    applied = []

    result = await load_team_mappings_with_retry(
        connection=primary,
        fetch_rows=fetch_team_mapping_rows,
        apply_rows=lambda rows, source: applied.append((rows, source)),
        apply_snapshot_rows=lambda _rows: pytest.fail("no snapshot expected"),
        load_snapshot=lambda: None,
        logger=logging.getLogger(__name__),
        primary_source="synthetic primary",
        primary_failure_message="primary failed: %s",
        retry_source="synthetic retry",
        retry_failure_message="retry failed: %s",
        snapshot_warning_message="using snapshot with %s rows",
        defaults_warning_message="using default team mappings",
    )

    assert result.degraded is False
    assert result.reason is None
    assert applied == []
    assert primary.cursors[0].closed


@pytest.mark.parametrize(
    ("snapshot_rows", "expected_reason"),
    [
        ([{"team_id": "SYNTHETIC_TEAM"}], "last_good_snapshot"),
        (None, "defaults"),
    ],
)
@pytest.mark.asyncio
async def test_oracle_team_mapping_retry_preserves_snapshot_and_default_recovery(
    monkeypatch, snapshot_rows, expected_reason
):
    primary = _StrictOracleConnection(
        lambda: _StrictOracleCursor(error=RuntimeError("synthetic primary failure"))
    )
    retry = _StrictOracleConnection(
        lambda: _StrictOracleCursor(error=RuntimeError("synthetic retry failure"))
    )

    class _RetryPool:
        def connection(self):
            class _Context:
                async def __aenter__(self):
                    return retry

                async def __aexit__(self, *_args):
                    return False

            return _Context()

    monkeypatch.setattr("app.deps.get_baseball_connection_pool", lambda: _RetryPool())
    applied_snapshots = []

    result = await load_team_mappings_with_retry(
        connection=primary,
        fetch_rows=fetch_team_mapping_rows,
        apply_rows=lambda *_args: pytest.fail("no database rows expected"),
        apply_snapshot_rows=lambda rows: applied_snapshots.append(rows),
        load_snapshot=lambda: snapshot_rows,
        logger=logging.getLogger(__name__),
        primary_source="synthetic primary",
        primary_failure_message="primary failed: %s",
        retry_source="synthetic retry",
        retry_failure_message="retry failed: %s",
        snapshot_warning_message="using snapshot with %s rows",
        defaults_warning_message="using default team mappings",
    )

    assert result.degraded is True
    assert result.reason == expected_reason
    if snapshot_rows:
        assert applied_snapshots == [snapshot_rows]
    else:
        assert applied_snapshots == []
    assert primary.cursors[0].closed
    assert retry.cursors[0].closed


def test_team_mapping_shared_cache_remains_cold_then_warm(monkeypatch):
    monkeypatch.setattr(team_mapping_loader, "_team_mapping_cache_rows", None)
    monkeypatch.setattr(team_mapping_loader, "_team_mapping_cache_loaded_at", 0.0)

    assert team_mapping_loader.load_cached_team_mapping_rows() is None
    rows = [{"team_id": "SYNTHETIC_TEAM", "current_code": "SYN"}]
    team_mapping_loader.update_cached_team_mapping_rows(rows)

    rows[0]["team_id"] = "MUTATED_COPY"
    assert team_mapping_loader.load_cached_team_mapping_rows() == [
        {"team_id": "SYNTHETIC_TEAM", "current_code": "SYN"}
    ]


@pytest.mark.asyncio
async def test_award_column_probe_failure_remains_an_explicit_error():
    connection = _StrictOracleConnection(
        lambda: _StrictOracleCursor(error=RuntimeError("synthetic metadata failure"))
    )
    tool = DatabaseQueryTool(connection)
    tool._mapping_load_pending = False

    result = await tool.get_award_winners(2025)

    assert result["found"] is False
    assert "synthetic metadata failure" in result["error"]
    assert len(connection.cursors[0].executed) == 1
    assert connection.cursors[0].closed


@pytest.mark.asyncio
async def test_current_standings_driver_failure_is_not_treated_as_empty():
    connection = _StrictOracleConnection(
        lambda: _StrictOracleCursor(error=RuntimeError("synthetic standings failure"))
    )
    tool = DatabaseQueryTool(connection)
    tool._mapping_load_pending = False

    result = await tool.get_team_season_rank("LG", 2026)

    assert result["found"] is False
    assert "synthetic standings failure" in result["error"]
    assert len(connection.cursors) == 1
    assert connection.cursors[0].closed


@pytest.mark.asyncio
async def test_advanced_statistics_sql_uses_oracle_binds_after_identity_resolution():
    connection, tool = _tool_with_oracle_connection()

    async def resolved_player_stats(_player_name, _year, _position):
        return {
            "error": None,
            "found": True,
            "season_data_available": True,
            "batting_stats": {
                "player_id": 700001,
                "team_code": "SYNTHETIC_TEAM",
            },
            "pitching_stats": {
                "player_id": 700001,
                "team_code": "SYNTHETIC_TEAM",
            },
        }

    tool.get_player_season_stats = resolved_player_stats

    result = await tool.get_advanced_stats("SYNTHETIC_PLAYER", 2025)

    assert result.get("error") is None
    executed_sql = "\n".join(
        sql.lower() for cursor in connection.cursors for sql, _binds in cursor.executed
    )
    assert "psb.player_id = :p1" in executed_sql
    assert "psp.player_id = :p1" in executed_sql
    assert "fetch first 1 rows only" in executed_sql
    for postgres_only in ("%s", " limit ", "::", "any(", "ilike"):
        assert postgres_only not in executed_sql
    assert all(
        isinstance(binds, dict)
        for cursor in connection.cursors
        for _sql, binds in cursor.executed
    )


@pytest.mark.asyncio
async def test_award_metadata_probe_failure_is_not_cached_and_same_instance_recovers():
    state = {"metadata_calls": 0}

    class _SequencedCursor:
        def __init__(self) -> None:
            self.rows = []
            self.is_metadata_query = False
            self.closed = False

        async def execute(self, query, _params=None) -> None:
            self.is_metadata_query = "information_schema.columns" in query.lower()
            if self.is_metadata_query:
                state["metadata_calls"] += 1
                if state["metadata_calls"] == 1:
                    raise RuntimeError("synthetic transient metadata failure")
                self.rows = [
                    {"column_name": "award_year"},
                    {"column_name": "position"},
                    {"column_name": "team_name"},
                ]
                return

            self.rows = [
                {
                    "player_name": "Synthetic Player",
                    "award_type": "MVP",
                    "award_year": 2025,
                    "position": "P",
                    "team_name": None,
                }
            ]

        async def fetchall(self):
            return self.rows

        async def close(self) -> None:
            self.closed = True

    class _SequencedConnection:
        def __init__(self) -> None:
            self.cursors = []

        def cursor(self, **_kwargs):
            cursor = _SequencedCursor()
            self.cursors.append(cursor)
            return cursor

    connection = _SequencedConnection()
    tool = DatabaseQueryTool(connection)
    tool._mapping_load_pending = False

    first = await tool.get_award_winners(2025)
    second = await tool.get_award_winners(2025)

    assert first["found"] is False
    assert first["error"] == "synthetic transient metadata failure"
    assert second["found"] is True
    assert second["awards"][0]["player_name"] == "Synthetic Player"
    assert state["metadata_calls"] == 2
    assert len(connection.cursors) == 3
    assert all(cursor.closed for cursor in connection.cursors)


@pytest.mark.asyncio
async def test_team_form_binds_as_of_date_as_native_date_for_oracle() -> None:
    raw_cursor = _StrictOracleCursor()
    connection = _StrictOracleConnection(lambda: raw_cursor)
    tool = DatabaseQueryTool(connection)
    tool._mapping_load_pending = False

    result = await tool.get_team_form_table(
        2026, as_of_date="2026-04-01", recent_limit=1, limit=1
    )

    assert result["error"] is None
    query, binds = raw_cursor.executed[0]
    assert "game_date <= :p5" in query
    assert binds["p5"] == date(2026, 4, 1)


@pytest.mark.asyncio
async def test_position_comparison_sql_uses_oracle_binds_after_identity_resolution():
    connection = _StrictOracleConnection(_PositionComparisonOracleCursor)
    tool = DatabaseQueryTool(connection)
    tool._mapping_load_pending = False

    async def resolved_player_stats(_player_name, _year, position):
        assert position == "batting"
        return {
            "error": None,
            "found": True,
            "season_data_available": True,
            "batting_stats": {
                "player_id": 700001,
                "player_name": "SYNTHETIC_PLAYER",
                "team_name": "Synthetic Team",
                "team_code": "SYNTHETIC_TEAM",
                "plate_appearances": 150,
                "hits": 45,
                "home_runs": 10,
                "rbi": 40,
                "avg": 0.300,
                "obp": 0.380,
                "slg": 0.500,
                "ops": 0.880,
            },
        }

    tool.get_player_season_stats = resolved_player_stats

    result = await tool.get_player_position_average_comparison("SYNTHETIC_PLAYER", 2025)

    assert result.get("error") is None
    assert result["found"] is True
    executed_sql = "\n".join(
        sql.lower() for cursor in connection.cursors for sql, _binds in cursor.executed
    )
    assert "from player_season_fielding" in executed_sql
    assert "with primary_positions" in executed_sql
    assert "fetch first 1 rows only" in executed_sql
    for postgres_only in ("%s", " limit ", "::", "any(", "ilike"):
        assert postgres_only not in executed_sql
    assert all(
        isinstance(binds, dict)
        for cursor in connection.cursors
        for _sql, binds in cursor.executed
    )
