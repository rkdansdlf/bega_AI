from datetime import date
import asyncio
import sqlite3
from unittest.mock import AsyncMock, Mock
import pytest

from app.core.match_predictor import MatchPredictor
from app.tools.database_query import DatabaseQueryTool


def _run(coro):
    return asyncio.run(coro)


def _async_cursor():
    cur = Mock()
    cur.execute = AsyncMock()
    cur.fetchone = AsyncMock(return_value=None)
    cur.fetchall = AsyncMock(return_value=[])
    cur.close = AsyncMock()
    return cur


def _tool_with_connection(connection: Mock) -> DatabaseQueryTool:
    tool = DatabaseQueryTool.__new__(DatabaseQueryTool)
    tool.connection = connection
    tool._record_team_query_result = lambda *_args, **_kwargs: None
    return tool


@pytest.mark.parametrize(
    "stat_name",
    ["득점권 타율", "scoring_position_avg", "RISP batting average"],
)
def test_unsupported_scoring_position_leaderboard_stops_before_database_access(
    stat_name: str,
) -> None:
    connection = Mock()
    tool = _tool_with_connection(connection)

    result = _run(tool.get_team_leaderboard(stat_name, 2025, "batting"))

    assert result["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert "MANUAL_BASEBALL_DATA_REQUIRED" in result["message"]
    assert result["manual_data_required"]["year"] == 2025
    connection.cursor.assert_not_called()


class _AsyncSQLiteCursor:
    def __init__(
        self,
        connection: sqlite3.Connection,
        query_log: list[str],
        fetched_row_counts: list[int] | None = None,
    ) -> None:
        self._cursor = connection.cursor()
        self._query_log = query_log
        self._fetched_row_counts = fetched_row_counts

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        self._cursor.close()

    async def execute(self, query: str, params: tuple) -> None:
        self._query_log.append(query)
        sqlite_query = (
            query.replace("%s", "?")
            .replace("%%", "%")
            .replace(
                "EXTRACT(YEAR FROM g.game_date)",
                "CAST(SUBSTR(g.game_date, 1, 4) AS INTEGER)",
            )
        )
        self._cursor.execute(sqlite_query, params)

    async def fetchone(self):
        row = self._cursor.fetchone()
        if row is None:
            return None
        columns = [column[0] for column in self._cursor.description]
        return dict(zip(columns, row))

    async def fetchall(self):
        rows = self._cursor.fetchall()
        if self._fetched_row_counts is not None:
            self._fetched_row_counts.append(len(rows))
        columns = [column[0] for column in self._cursor.description]
        return [dict(zip(columns, row)) for row in rows]

    async def close(self):
        self._cursor.close()


class _AsyncSQLiteConnection:
    def __init__(self) -> None:
        self._connection = sqlite3.connect(":memory:")
        self._connection.execute(
            "CREATE TABLE game (game_id INTEGER PRIMARY KEY, game_date TEXT)"
        )
        self._connection.execute("""CREATE TABLE game_batting_stats (
                game_id INTEGER NOT NULL,
                player_id TEXT NOT NULL,
                hits INTEGER,
                at_bats INTEGER,
                home_runs INTEGER,
                rbi INTEGER
            )""")
        self._connection.execute("""CREATE TABLE game_pitching_stats (
                game_id INTEGER NOT NULL,
                player_id TEXT NOT NULL,
                innings_pitched REAL,
                earned_runs INTEGER,
                strikeouts INTEGER,
                wins INTEGER
            )""")
        for game_id in range(1, 8):
            self._connection.execute(
                "INSERT INTO game VALUES (?, ?)",
                (game_id, f"2025-04-{game_id:02d}"),
            )
            self._connection.execute(
                "INSERT INTO game_batting_stats VALUES (?, ?, ?, ?, ?, ?)",
                (game_id, "batter-1", game_id, 10, 0, game_id),
            )
            self._connection.execute(
                "INSERT INTO game_pitching_stats VALUES (?, ?, ?, ?, ?, ?)",
                (game_id, "pitcher-1", 1.0, game_id, game_id, 0),
            )
        self._connection.execute("INSERT INTO game VALUES (?, ?)", (8, None))
        self._connection.execute(
            "INSERT INTO game_batting_stats VALUES (?, ?, ?, ?, ?, ?)",
            (8, "batter-1", 100, 100, 10, 100),
        )
        self._connection.execute(
            "INSERT INTO game_pitching_stats VALUES (?, ?, ?, ?, ?, ?)",
            (8, "pitcher-1", 10.0, 100, 100, 10),
        )
        self._connection.commit()
        self.executed_queries: list[str] = []

    def cursor(self, **kwargs) -> _AsyncSQLiteCursor:
        return _AsyncSQLiteCursor(self._connection, self.executed_queries)

    def close(self) -> None:
        self._connection.close()


class _HomeWinRateSQLiteConnection:
    def __init__(self) -> None:
        self._connection = sqlite3.connect(":memory:")
        self._connection.executescript("""
            CREATE TABLE kbo_seasons (
                season_id INTEGER PRIMARY KEY,
                season_year INTEGER NOT NULL,
                league_type_code INTEGER NOT NULL
            );
            CREATE TABLE teams (
                team_id TEXT PRIMARY KEY,
                team_name TEXT NOT NULL,
                franchise_id INTEGER
            );
            CREATE TABLE game (
                game_id TEXT PRIMARY KEY,
                season_id INTEGER,
                home_team TEXT NOT NULL,
                home_score INTEGER,
                away_score INTEGER,
                game_status TEXT,
                is_dummy INTEGER,
                game_date DATE DEFAULT '2026-01-01'
            );
            """)
        self._connection.executemany(
            "INSERT INTO kbo_seasons VALUES (?, ?, ?)",
            [(601, 2026, 0), (602, 2026, 1), (600, 2025, 0)],
        )
        self._connection.executemany(
            "INSERT INTO teams VALUES (?, ?, ?)",
            [("LG", "LG 트윈스", 1), ("KT", "KT 위즈", 2), ("SSG", "SSG 랜더스", 3)],
        )
        self._connection.executemany(
            """INSERT INTO game (
                game_id, season_id, home_team, home_score, away_score,
                game_status, is_dummy
            ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
            [
                ("lg-win-1", 601, "LG", 5, 2, "COMPLETED", 0),
                ("lg-loss", 601, "LG", 1, 4, "COMPLETED", 0),
                ("lg-draw", 601, "LG", 2, 2, "DRAW", 0),
                ("lg-win-2", 601, "LG", 3, 1, "COMPLETED", 0),
                ("lg-final", 601, "LG", 4, 1, "FINAL", 0),
                ("lg-finished", 601, "LG", 3, 1, " finished ", 0),
                ("lg-done", 601, "LG", 2, 1, "done", 0),
                ("lg-end", 601, "LG", 2, 1, "END", 0),
                ("lg-e", 601, "LG", 2, 1, "E", 0),
                ("lg-f", 601, "LG", 2, 1, "f", 0),
                ("lg-completed-spaced", 601, "LG", 2, 1, " completed ", 0),
                ("lg-no-season-id", None, "LG", 2, 1, "COMPLETED", 0),
                ("lg-scheduled", 601, "LG", None, None, "SCHEDULED", 0),
                ("lg-postseason", 602, "LG", 9, 1, "COMPLETED", 0),
                ("lg-prior-season", 600, "LG", 9, 0, "COMPLETED", 0),
                ("kt-win", 601, "KT", 2, 0, "COMPLETED", 0),
                ("kt-loss", 601, "KT", 0, 1, "COMPLETED", 0),
                ("ssg-draw", 601, "SSG", 1, 1, "DRAW", 0),
                ("lg-dummy", 601, "LG", 10, 0, "COMPLETED", 1),
                ("MOCK-lg-loss", 601, "LG", 0, 10, "COMPLETED", 0),
            ],
        )
        self._connection.commit()
        self.executed_queries: list[str] = []

    def cursor(self, **kwargs) -> _AsyncSQLiteCursor:
        del kwargs
        return _AsyncSQLiteCursor(self._connection, self.executed_queries)

    def close(self) -> None:
        self._connection.close()


def test_match_predictor_recent_form_aggregates_only_the_latest_games() -> None:
    connection = _AsyncSQLiteConnection()
    predictor = MatchPredictor(connection)
    try:
        batter = _run(predictor._get_recent_form("batter-1", "batter", limit=5))
        pitcher = _run(predictor._get_recent_form("pitcher-1", "pitcher", limit=5))

        assert batter["games"] == 5
        assert batter["hits"] == 25
        assert batter["ab"] == 50
        assert batter["rbi"] == 25
        assert pitcher["games"] == 5
        assert pitcher["ip"] == 5
        assert pitcher["er"] == 25
        assert pitcher["k"] == 25
        assert len(connection.executed_queries) == 2
        assert all(
            "ORDER BY g.game_date DESC NULLS LAST, g.game_id DESC" in query
            for query in connection.executed_queries
        )
    finally:
        connection.close()


def test_get_team_tough_matchups_sorts_lowest_win_rate_first() -> None:
    tool = _tool_with_connection(Mock())
    tool.get_team_matchup_stats = AsyncMock(
        return_value={
            "team_name": "LG 트윈스",
            "year": 2026,
            "matchups": {
                "KT 위즈": {"games": 6, "wins": 1, "losses": 5, "draws": 0},
                "두산 베어스": {"games": 6, "wins": 3, "losses": 3, "draws": 0},
                "KIA 타이거즈": {"games": 5, "wins": 0, "losses": 5, "draws": 0},
            },
            "found": True,
            "error": None,
        }
    )

    result = _run(tool.get_team_tough_matchups("LG", 2026, limit=2))

    assert result["found"] is True
    assert [row["opponent"] for row in result["tough_matchups"]] == [
        "KIA 타이거즈",
        "KT 위즈",
    ]
    assert result["tough_matchups"][0]["win_rate"] == 0.0


def test_current_team_rank_prefers_latest_standings_daily() -> None:
    connection = Mock()
    cursor = _async_cursor()
    connection.cursor.return_value = cursor
    cursor.fetchone.return_value = {
        "team_code": "LG",
        "games_played": 51,
        "wins": 31,
        "losses": 20,
        "draws": 0,
        "win_pct": 0.6078431372549019,
        "games_behind": 0.0,
        "standings_date": date(date.today().year, 5, 28),
        "season_rank": 2,
    }
    tool = _tool_with_connection(connection)
    tool.get_team_variants = lambda *_args, **_kwargs: ["LG"]
    tool.get_team_name = lambda *_args, **_kwargs: "LG 트윈스"

    result = _run(
        tool._get_current_team_rank_from_standings_daily("LG 트윈스", date.today().year)
    )

    assert result is not None
    assert result["found"] is True
    assert result["source"] == "team_standings_daily"
    assert result["rank"] == 2
    assert result["wins"] == 31
    query, params = cursor.execute.call_args[0]
    assert "team_standings_daily" in query
    assert params[2] == ["LG"]


def test_home_run_leaderboard_uses_counting_stat_without_pa_floor_and_canonical_id() -> (
    None
):
    connection = Mock()
    cursor = _async_cursor()
    connection.cursor.return_value = cursor
    cursor.fetchall.return_value = [
        {
            "player_id": 51868,
            "player_name": "고명준",
            "team_code": "SSG",
            "stat_value": 6,
            "plate_appearances": 88,
            "avg": 0.270,
            "obp": 0.320,
            "slg": 0.510,
            "ops": 0.830,
            "home_runs": 6,
            "rbi": 18,
            "total_qualified_players": 120,
        }
    ]
    tool = _tool_with_connection(connection)
    tool.get_team_name = lambda *_args, **_kwargs: "SSG 랜더스"

    result = _run(tool.get_team_leaderboard("home_runs", 2026, "batting", limit=10))

    assert result["found"] is True
    assert result["leaderboard"][0]["player_id"] == 51868
    assert result["leaderboard"][0]["stat_value"] == 6
    query, params = cursor.execute.call_args[0]
    assert "canonical_player_id" in query
    assert "WHEN 59359 THEN 56632" in query
    assert "psb.league = 'REGULAR'" in query
    assert params == [2026, 0, 10]


def test_home_win_rate_leaderboard_uses_season_schema_and_counts_decided_games() -> (
    None
):
    connection = _HomeWinRateSQLiteConnection()
    tool = _tool_with_connection(connection)

    try:
        result = _run(
            tool.get_team_leaderboard("home_win_rate", 2026, "batting", limit=10)
        )

        assert result["error"] is None
        assert result["found"] is True
        assert [row["team_name"] for row in result["leaderboard"]] == [
            "LG 트윈스",
            "KT 위즈",
            "SSG 랜더스",
        ]
        assert [row["stat_value"] for row in result["leaderboard"]] == [
            0.909,
            0.5,
            0.0,
        ]
        assert result["leaderboard"][0]["details"] == {
            "games": 12,
            "wins": 10,
            "type": "team_home_win_rate",
        }
        assert result["total_qualified_players"] == 3
        query = connection.executed_queries[0]
        compact_query = " ".join(query.split())
        assert "LEFT JOIN kbo_seasons ks ON g.season_id = ks.season_id" in compact_query
        assert (
            "COALESCE( ks.season_year, EXTRACT(YEAR FROM g.game_date) ) = %s"
            in compact_query
        )
        assert "COALESCE(ks.league_type_code, 0) = 0" in compact_query
        assert "UPPER(TRIM(COALESCE(g.game_status, ''))) IN (" in compact_query
        assert (
            "'COMPLETED', 'DRAW', 'FINAL', 'FINISHED', 'DONE', 'END', 'E', 'F', 'TIE', 'D'"
            in compact_query
        )
        assert "g.is_dummy IS NOT TRUE" in compact_query
        assert "g.game_id NOT LIKE 'MOCK%%'" in compact_query
        assert "COUNT(*) OVER() AS total_qualified_teams" in compact_query
        assert "g.season =" not in compact_query
        assert "g.status IN" not in compact_query

        limited_result = _run(
            tool.get_team_leaderboard("home_win_rate", 2026, "batting", limit=2)
        )
        assert len(limited_result["leaderboard"]) == 2
        assert limited_result["total_qualified_players"] == 3

        tool.get_team_variants = lambda *_args, **_kwargs: ["LG"]
        filtered_result = _run(
            tool.get_team_leaderboard(
                "home_win_rate", 2026, "batting", team_filter="LG", limit=10
            )
        )
        assert [row["team_name"] for row in filtered_result["leaderboard"]] == [
            "LG 트윈스"
        ]
        assert filtered_result["total_qualified_players"] == 1

        tool.get_team_variants = lambda *_args, **_kwargs: ["UNKNOWN_TEAM"]
        no_match_result = _run(
            tool.get_team_leaderboard(
                "home_win_rate", 2026, "batting", team_filter="미확인팀", limit=10
            )
        )
        assert no_match_result["found"] is False
        assert no_match_result["leaderboard"] == []
        assert no_match_result["season_data_available"] is True
        assert "team_id IN" not in connection.executed_queries[-1]
    finally:
        connection.close()


def test_team_metric_leaderboard_uses_team_aggregate_table() -> None:
    connection = Mock()
    cursor = _async_cursor()
    connection.cursor.return_value = cursor
    cursor.fetchall.return_value = [
        {"team_code": "LG", "stat_value": 42, "games": 30},
        {"team_code": "KT", "stat_value": 38, "games": 30},
    ]
    tool = _tool_with_connection(connection)
    tool.get_team_name = lambda team_code, *_args, **_kwargs: {
        "LG": "LG 트윈스",
        "KT": "KT 위즈",
    }[team_code]

    result = _run(tool.get_team_metric_leaderboard("home_runs", 2026, limit=10))

    assert result["found"] is True
    assert result["metric_label"] == "홈런"
    assert result["team_metric_leaderboard"][0]["team_name"] == "LG 트윈스"
    query, params = cursor.execute.call_args[0]
    assert "FROM team_season_batting" in query
    assert "home_runs AS stat_value" in query
    assert params == (2026, 10)


def test_team_metric_fielding_leaderboard_does_not_require_games_column() -> None:
    connection = Mock()
    cursor = _async_cursor()
    connection.cursor.return_value = cursor
    cursor.fetchall.return_value = [
        {"team_code": "LG", "stat_value": 12, "games": None}
    ]
    tool = _tool_with_connection(connection)
    tool.get_team_name = lambda *_args, **_kwargs: "LG 트윈스"

    result = _run(tool.get_team_metric_leaderboard("errors", 2026, limit=10))

    assert result["found"] is True
    query, _params = cursor.execute.call_args[0]
    assert "FROM team_season_fielding" in query
    assert "NULL::integer AS games" in query
    assert "ORDER BY stat_value ASC" in query


def test_team_form_table_builds_recent_home_away_and_streak_payload() -> None:
    connection = Mock()
    cursor = _async_cursor()
    connection.cursor.return_value = cursor
    cursor.fetchall.return_value = [
        {
            "team": "LG",
            "recent_rank": 1,
            "games": 2,
            "wins": 2,
            "losses": 0,
            "draws": 0,
            "win_pct": 1.0,
            "home_games": 1,
            "home_wins": 1,
            "home_losses": 0,
            "home_draws": 0,
            "home_win_pct": 1.0,
            "away_games": 1,
            "away_wins": 1,
            "away_losses": 0,
            "away_draws": 0,
            "away_win_pct": 1.0,
            "streak_type": "win",
            "streak_count": 2,
            "recent_game_id": "20260430KTLG0",
            "recent_game_date": date(2026, 4, 30),
            "recent_opponent": "KT",
            "recent_result": "win",
            "recent_team_score": 5,
            "recent_opponent_score": 3,
            "quality_issue_count": 0,
        },
        {
            "team": "LG",
            "recent_rank": 2,
            "games": 2,
            "wins": 2,
            "losses": 0,
            "draws": 0,
            "win_pct": 1.0,
            "home_games": 1,
            "home_wins": 1,
            "home_losses": 0,
            "home_draws": 0,
            "home_win_pct": 1.0,
            "away_games": 1,
            "away_wins": 1,
            "away_losses": 0,
            "away_draws": 0,
            "away_win_pct": 1.0,
            "streak_type": "win",
            "streak_count": 2,
            "recent_game_id": "20260429LGHT0",
            "recent_game_date": date(2026, 4, 29),
            "recent_opponent": "KIA",
            "recent_result": "win",
            "recent_team_score": 4,
            "recent_opponent_score": 1,
            "quality_issue_count": 0,
        },
        {
            "team": "KT",
            "recent_rank": 1,
            "games": 1,
            "wins": 0,
            "losses": 1,
            "draws": 0,
            "win_pct": 0.0,
            "home_games": 0,
            "home_wins": 0,
            "home_losses": 0,
            "home_draws": 0,
            "home_win_pct": None,
            "away_games": 1,
            "away_wins": 0,
            "away_losses": 1,
            "away_draws": 0,
            "away_win_pct": 0.0,
            "streak_type": "loss",
            "streak_count": 1,
            "recent_game_id": "20260430KTLG0",
            "recent_game_date": date(2026, 4, 30),
            "recent_opponent": "LG",
            "recent_result": "loss",
            "recent_team_score": 3,
            "recent_opponent_score": 5,
            "quality_issue_count": 0,
        },
    ]
    tool = _tool_with_connection(connection)
    tool.get_team_name = lambda team_code, *_args, **_kwargs: {
        "LG": "LG 트윈스",
        "KT": "KT 위즈",
        "KIA": "KIA 타이거즈",
    }.get(team_code, team_code)

    result = _run(
        tool.get_team_form_table(2026, form_type="recent", recent_limit=10, limit=10)
    )

    assert result["found"] is True
    assert result["form_rows"][0]["team_name"] == "LG 트윈스"
    assert result["form_rows"][0]["wins"] == 2
    assert result["form_rows"][0]["streak_type"] == "win"
    assert result["form_rows"][0]["streak_count"] == 2
    query, params = cursor.execute.call_args[0]
    assert "UNION ALL" in query
    assert "kbo_seasons" in query
    assert "ROW_NUMBER() OVER" in query
    assert "GROUP BY team" in query
    assert "output_rank <= %s" in query
    assert params[:4] == [2026, 0, 2026, 0]


class _TeamFormSQLiteConnection:
    def __init__(self, latest_winner: str | None) -> None:
        self._connection = sqlite3.connect(":memory:")
        self._connection.executescript("""
            CREATE TABLE kbo_seasons (
                season_id INTEGER PRIMARY KEY,
                season_year INTEGER NOT NULL,
                league_type_code INTEGER NOT NULL
            );
            CREATE TABLE game (
                game_id TEXT PRIMARY KEY,
                season_id INTEGER NOT NULL,
                home_team TEXT NOT NULL,
                away_team TEXT NOT NULL,
                winning_team TEXT,
                game_date DATE NOT NULL,
                home_score INTEGER,
                away_score INTEGER,
                game_status TEXT NOT NULL
            );
            """)
        self._connection.execute("INSERT INTO kbo_seasons VALUES (2601, 2026, 0)")
        self._connection.executemany(
            "INSERT INTO game VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    "latest-unknown",
                    2601,
                    "LG",
                    "KT",
                    latest_winner,
                    "2026-04-30",
                    2,
                    5,
                    "COMPLETED",
                ),
                (
                    "prior-win-1",
                    2601,
                    "LG",
                    "KT",
                    "LG",
                    "2026-04-29",
                    4,
                    1,
                    "COMPLETED",
                ),
                (
                    "prior-win-2",
                    2601,
                    "LG",
                    "KIA",
                    "LG",
                    "2026-04-28",
                    3,
                    0,
                    "COMPLETED",
                ),
            ],
        )
        self._connection.commit()
        self.executed_queries: list[str] = []
        self.fetched_row_counts: list[int] = []

    def cursor(self, **kwargs) -> _AsyncSQLiteCursor:
        del kwargs
        return _AsyncSQLiteCursor(
            self._connection, self.executed_queries, self.fetched_row_counts
        )

    def close(self) -> None:
        self._connection.close()


def test_team_form_stops_with_manual_data_contract_for_unknown_or_conflicting_result() -> (
    None
):
    cases = (
        (None, "missing_winning_team"),
        ("LG", "winning_team_score_mismatch"),
    )
    for latest_winner, expected_reason in cases:
        connection = _TeamFormSQLiteConnection(latest_winner)
        tool = _tool_with_connection(connection)
        tool.get_team_name = lambda team_code, *_args, **_kwargs: team_code

        try:
            result = _run(
                tool.get_team_form_table(
                    2026, form_type="streak", recent_limit=1, limit=1
                )
            )

            assert result["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
            assert result["found"] is False
            assert result["form_rows"] == []
            assert result["manual_data_required"]["year"] == 2026
            assert "winning_team" in result["manual_data_required"]["required_fields"]
            issue = result["data_quality_issues"][0]
            assert issue["game_id"] == "latest-unknown"
            assert issue["reason"] == expected_reason
            assert issue["recorded_winning_team"] == latest_winner
            assert issue["home_score"] == 2
            assert issue["away_score"] == 5
            query = " ".join(connection.executed_queries[0].split())
            assert (
                "WHEN winning_team = team AND team_score > opponent_score THEN 'win'"
                in query
            )
            assert (
                "WHEN winning_team = opponent AND team_score < opponent_score THEN 'loss'"
                in query
            )
        finally:
            connection.close()


def test_team_form_rejects_out_of_range_limits_before_database_access() -> None:
    for parameter_name, value in (
        ("limit", 0),
        ("limit", 101),
        ("limit", 1.0),
        ("limit", 1.5),
        ("recent_limit", 0),
        ("recent_limit", 101),
        ("recent_limit", True),
    ):
        connection = Mock()
        tool = _tool_with_connection(connection)
        kwargs = {parameter_name: value}

        result = _run(tool.get_team_form_table(2026, **kwargs))

        assert result["error"] == "invalid_limit"
        assert "1 and 100" in result["message"]
        connection.cursor.assert_not_called()


@pytest.mark.parametrize("as_of_date", ["2026-99-99", "2026-2-05"])
def test_team_form_rejects_invalid_as_of_date_before_database_access(
    as_of_date: str,
) -> None:
    connection = Mock()
    connection.cursor.return_value = _async_cursor()
    tool = _tool_with_connection(connection)
    tool._ensure_team_mappings_loaded = AsyncMock()
    tool.get_team_name = lambda team_code, *_args, **_kwargs: team_code

    result = _run(tool.get_team_form_table(2026, as_of_date=as_of_date))

    assert result["error"] == "invalid_as_of_date"
    connection.cursor.assert_not_called()


def test_team_form_aggregates_full_season_and_fetches_only_selected_recent_games() -> (
    None
):
    connection = _TeamFormSQLiteConnection(latest_winner="LG")
    connection._connection.execute("DELETE FROM game")
    connection._connection.executemany(
        "INSERT INTO game VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                f"synthetic-{index:02d}",
                2601,
                "LG",
                "KT",
                "LG",
                f"2026-04-{index:02d}",
                5,
                2,
                "COMPLETED",
            )
            for index in range(1, 21)
        ],
    )
    connection._connection.commit()
    tool = _tool_with_connection(connection)
    tool.get_team_name = lambda team_code, *_args, **_kwargs: team_code

    try:
        result = _run(
            tool.get_team_form_table(
                2026, form_type="home_away", recent_limit=3, limit=1
            )
        )

        assert result["error"] is None
        assert len(result["form_rows"]) == 1
        lg_row = result["form_rows"][0]
        assert lg_row["team_code"] == "LG"
        assert lg_row["games"] == 3
        assert lg_row["wins"] == 3
        assert lg_row["home_games"] == 20
        assert lg_row["home_wins"] == 20
        assert lg_row["streak_count"] == 20
        assert len(lg_row["recent_games"]) == 3
        assert connection.fetched_row_counts == [3]
        query = " ".join(connection.executed_queries[0].split())
        assert "GROUP BY team" in query
        assert "ROW_NUMBER() OVER" in query
        assert "output_rank <= %s" in query
        assert "recent_rank <= 3" in query
    finally:
        connection.close()


def test_team_form_uses_display_name_as_sql_tiebreak_before_applying_team_limit() -> (
    None
):
    connection = _TeamFormSQLiteConnection(latest_winner="LG")
    connection._connection.execute("DELETE FROM game")
    connection._connection.executemany(
        "INSERT INTO game VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("tie-lg", 2601, "LG", "KIA", "LG", "2026-04-30", 5, 2, "FINAL"),
            ("tie-kt", 2601, "KT", "SSG", "KT", "2026-04-29", 4, 1, "DONE"),
        ],
    )
    connection._connection.commit()
    tool = _tool_with_connection(connection)
    tool.get_team_name = lambda team_code, *_args, **_kwargs: {
        "KT": "A-Team",
        "LG": "Z-Team",
    }.get(team_code, team_code)

    try:
        result = _run(tool.get_team_form_table(2026, recent_limit=1, limit=1))

        assert result["error"] is None
        assert [row["team_code"] for row in result["form_rows"]] == ["KT"]
        assert result["form_rows"][0]["team_name"] == "A-Team"
        assert connection.fetched_row_counts == [1]
    finally:
        connection.close()


def test_team_form_bounds_quality_issue_samples_but_preserves_manual_data_signal() -> (
    None
):
    connection = _TeamFormSQLiteConnection(latest_winner=None)
    connection._connection.execute("DELETE FROM game")
    connection._connection.executemany(
        "INSERT INTO game VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                f"bad-synthetic-{index:03d}",
                2601,
                "LG",
                "KT",
                None,
                f"2026-04-{(index % 28) + 1:02d}",
                5,
                2,
                "COMPLETED",
            )
            for index in range(120)
        ],
    )
    connection._connection.commit()
    tool = _tool_with_connection(connection)
    tool.get_team_name = lambda team_code, *_args, **_kwargs: team_code

    try:
        result = _run(
            tool.get_team_form_table(2026, form_type="streak", recent_limit=1, limit=1)
        )

        assert result["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
        assert result["found"] is False
        assert result["data_quality_issue_count"] == 120
        assert len(result["data_quality_issues"]) == 100
        assert result["data_quality_issues_truncated"] is True
        assert connection.fetched_row_counts[0] == 1
        assert connection.fetched_row_counts[1] <= 200
    finally:
        connection.close()


def test_team_form_includes_all_internal_completed_game_statuses() -> None:
    connection = _TeamFormSQLiteConnection(latest_winner=None)
    connection._connection.execute(
        "UPDATE game SET game_status = 'DRAW', home_score = 2, away_score = 2 "
        "WHERE game_id = 'latest-unknown'"
    )
    connection._connection.execute(
        "UPDATE game SET game_status = 'FINAL' WHERE game_id = 'prior-win-1'"
    )
    connection._connection.execute(
        "UPDATE game SET game_status = 'FINISHED' WHERE game_id = 'prior-win-2'"
    )
    connection._connection.executemany(
        "INSERT INTO game VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("done-win", 2601, "LG", "KT", "LG", "2026-04-27", 4, 2, "DONE"),
            ("end-loss", 2601, "KIA", "LG", "KIA", "2026-04-26", 2, 1, "END"),
            ("e-win", 2601, "LG", "SSG", "LG", "2026-04-25", 3, 1, "E"),
            ("f-win", 2601, "LG", "NC", "LG", "2026-04-24", 5, 2, "F"),
            (
                "completed-win",
                2601,
                "LG",
                "KT",
                "LG",
                "2026-04-22",
                2,
                1,
                "COMPLETED",
            ),
            ("tie-draw", 2601, "LG", "KT", None, "2026-04-21", 2, 2, "TIE"),
            ("d-draw", 2601, "LG", "KT", None, "2026-04-20", 1, 1, "D"),
            (
                "in-progress",
                2601,
                "LG",
                "KT",
                "LG",
                "2026-04-23",
                9,
                0,
                "IN_PROGRESS",
            ),
        ],
    )
    connection._connection.commit()
    tool = _tool_with_connection(connection)
    tool.get_team_name = lambda team_code, *_args, **_kwargs: team_code

    try:
        result = _run(
            tool.get_team_form_table(
                2026, form_type="home_away", recent_limit=100, limit=100
            )
        )

        assert result["error"] is None
        lg_row = next(row for row in result["form_rows"] if row["team_code"] == "LG")
        assert lg_row["games"] == 10
        assert lg_row["wins"] == 6
        assert lg_row["losses"] == 1
        assert lg_row["draws"] == 3
        assert lg_row["home_games"] == 9
        assert lg_row["away_games"] == 1
        assert lg_row["away_losses"] == 1
        assert lg_row["recent_games"][0]["game_id"] == "latest-unknown"
        assert len(lg_row["recent_games"]) == 3
        assert (
            connection.executed_queries[0].count("UPPER(TRIM(COALESCE(g.game_status")
            == 2
        )
        assert connection.executed_queries[0].count("'TIE'") == 2
        assert connection.executed_queries[0].count("'D'") == 2
    finally:
        connection.close()


def test_team_comparison_propagates_manual_team_form_data_error() -> None:
    tool = _tool_with_connection(Mock())
    form_error = {
        "error": "MANUAL_BASEBALL_DATA_REQUIRED",
        "message": "MANUAL_BASEBALL_DATA_REQUIRED: team form is inconsistent",
        "manual_data_required": {"required_fields": "winning_team, scores"},
        "data_quality_issues": [{"game_id": "synthetic-game"}],
        "form_rows": [],
    }
    tool.get_team_form_table = AsyncMock(return_value=form_error)
    tool.get_team_season_rank = AsyncMock()
    tool.get_team_advanced_metrics = AsyncMock()

    result = _run(tool.get_team_comparison("LG", "KT", 2026))

    assert result["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert result["manual_data_required"] == form_error["manual_data_required"]
    assert result["data_quality_issues"] == form_error["data_quality_issues"]
    tool.get_team_season_rank.assert_not_awaited()
    tool.get_team_advanced_metrics.assert_not_awaited()


def test_get_team_fielding_error_games_builds_game_payload() -> None:
    connection = Mock()
    cursor = _async_cursor()
    connection.cursor.return_value = cursor
    cursor.fetchall.return_value = [
        {
            "game_id": "20260401KTLG0",
            "game_date": date(2026, 4, 1),
            "home_team": "LG",
            "away_team": "KT",
            "home_team_name": "LG 트윈스",
            "away_team_name": "KT 위즈",
            "home_score": 3,
            "away_score": 5,
            "winning_team": "KT",
            "summary_type": "실책",
            "player_name": "문보경",
            "detail_text": "6회말 실책 이후 결승점 허용",
        }
    ]
    tool = _tool_with_connection(connection)
    tool._is_regular_analysis_team = lambda *_args, **_kwargs: True
    tool.get_team_code = lambda *_args, **_kwargs: "LG"
    tool.get_team_variants = lambda *_args, **_kwargs: ["LG"]
    tool.get_team_name = lambda *_args, **_kwargs: "LG 트윈스"

    result = _run(tool.get_team_fielding_error_games("LG", 2026, limit=5))

    assert result["found"] is True
    assert result["team_name"] == "LG 트윈스"
    assert result["fielding_error_games"][0] == {
        "game_id": "20260401KTLG0",
        "game_date": "2026-04-01",
        "opponent": "KT 위즈",
        "score": "3:5",
        "result": "Loss",
        "summary_type": "실책",
        "player_name": "문보경",
        "detail_text": "6회말 실책 이후 결승점 허용",
    }
    query, params = cursor.execute.call_args[0]
    assert "game_summary" in query
    assert params[0] == ["LG"]


def test_get_player_position_average_comparison_returns_deltas() -> None:
    connection = Mock()
    cursor = _async_cursor()
    connection.cursor.return_value = cursor
    cursor.fetchone.side_effect = [
        {"position_id": "3B", "games": 50, "innings": 420},
        {
            "sample_size": 9,
            "plate_appearances": 185.0,
            "hits": 45.0,
            "home_runs": 6.0,
            "rbi": 25.0,
            "avg": 0.281,
            "obp": 0.348,
            "slg": 0.431,
            "ops": 0.779,
        },
    ]
    tool = _tool_with_connection(connection)
    tool.get_player_season_stats = AsyncMock(
        return_value={
            "error": None,
            "season_data_available": True,
            "found": True,
            "batting_stats": {
                "player_id": "50666",
                "player_name": "김도영",
                "team_name": "KIA 타이거즈",
                "team_code": "KIA",
                "season_year": 2026,
                "plate_appearances": 210,
                "at_bats": 180,
                "hits": 58,
                "home_runs": 12,
                "rbi": 37,
                "avg": 0.322,
                "obp": 0.397,
                "slg": 0.561,
                "ops": 0.958,
            },
        }
    )

    result = _run(tool.get_player_position_average_comparison("김도영", 2026))

    tool.get_player_season_stats.assert_awaited_once_with(
        "김도영", 2026, position="batting"
    )
    assert result["found"] is True
    assert result["position_name"] == "3루수"
    assert result["sample_size"] == 9
    assert result["target"]["player_name"] == "김도영"
    assert result["position_average"]["ops"] == 0.779
    assert result["deltas"]["ops"] == 0.179
    assert result["deltas"]["home_runs"] == 6.0
