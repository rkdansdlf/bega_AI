"""Regression tests for the cross-repository KBO game_status contract in bega_AI.

Covers:
- Removal of legacy ``IN ('S', 'E')`` and broken ``g.status`` / ``g.season`` SQL
- Inclusion of canonical completed + draw games (``COMPLETED``, ``DRAW``) and
  legacy completed aliases in win-rate / standings / form / H2H / recent-game queries
- Exclusion of ``SCHEDULED``, ``LIVE``, ``CANCELLED``, ``POSTPONED``, and
  ``UNRESOLVED_MISSING`` from completed-game aggregations
- Explicit handling of ``UNRESOLVED_MISSING`` vs non-existent games across
  ``DatabaseQueryTool``, ``GameQueryTool``, ``coach`` router, and ``BaseballStatisticsAgent``
"""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace
from typing import Any

import pytest

from app.agents.baseball_agent import BaseballStatisticsAgent
from app.core.game_status import (
    COMPLETED_GAME_STATUSES,
    completed_game_status_sql,
)
from app.routers.coach import (
    _get_unavailable_game_status_message,
    _normalize_game_status_bucket,
)
from app.tools.database_query import DatabaseQueryTool
from app.tools.game_query import GameQueryTool
from app.tools.team_code_resolver import TeamCodeResolver


class _GameStatusFakeCursor:
    def __init__(
        self,
        *,
        fetchone_queue: list[Any] | None = None,
        fetchall_queue: list[list[dict[str, Any]]] | None = None,
    ) -> None:
        self._fetchone_queue = list(fetchone_queue or [])
        self._fetchall_queue = list(fetchall_queue or [])
        self.executed: list[tuple[str, Any]] = []
        self.closed = False

    async def execute(self, sql: str, params: Any = None) -> None:
        self.executed.append((" ".join(str(sql).split()), params))

    async def fetchone(self) -> Any:
        return self._fetchone_queue.pop(0) if self._fetchone_queue else None

    async def fetchall(self) -> list[dict[str, Any]]:
        return self._fetchall_queue.pop(0) if self._fetchall_queue else []

    async def close(self) -> None:
        self.closed = True


class _GameStatusFakeConn:
    def __init__(self, cursor: _GameStatusFakeCursor) -> None:
        self._cursor = cursor

    def cursor(self, **_kwargs: Any) -> _GameStatusFakeCursor:
        return self._cursor


async def _noop() -> None:
    return None


def _make_db_tool(cursor: _GameStatusFakeCursor) -> DatabaseQueryTool:
    tool = DatabaseQueryTool.__new__(DatabaseQueryTool)
    tool.connection = _GameStatusFakeConn(cursor)
    tool.team_resolver = TeamCodeResolver()
    tool._ensure_team_mappings_loaded = _noop  # type: ignore[assignment]
    tool.get_team_name = lambda code, _year=None: str(code)  # type: ignore[assignment]
    tool.get_team_variants = lambda team, _year=None: [team]  # type: ignore[assignment]
    tool.get_game_team_code = lambda team, _year=None: team  # type: ignore[assignment]
    tool._canonical_team_expr = lambda col: col  # type: ignore[assignment]
    tool._is_regular_analysis_team = lambda _team: True  # type: ignore[assignment]
    tool._record_team_query_result = lambda *_a, **_k: None  # type: ignore[assignment]
    return tool


def _make_game_tool(cursor: _GameStatusFakeCursor) -> GameQueryTool:
    tool = GameQueryTool.__new__(GameQueryTool)
    tool.connection = _GameStatusFakeConn(cursor)
    tool._is_oracle = False
    tool._mapping_load_pending = False
    tool.team_resolver = SimpleNamespace(query_mode="postgres")
    tool._ensure_team_mappings_loaded = _noop  # type: ignore[assignment]
    tool._normalize_team_name = lambda team, _year=None: team  # type: ignore[assignment]
    tool.get_team_name = lambda code, _year=None: str(code)  # type: ignore[assignment]
    tool.get_team_variants = lambda team, _year=None: [team]  # type: ignore[assignment]
    return tool


def test_completed_status_contract_includes_completed_and_draw_and_excludes_scheduled_and_unresolved() -> (
    None
):
    assert "COMPLETED" in COMPLETED_GAME_STATUSES
    assert "DRAW" in COMPLETED_GAME_STATUSES
    for excluded in (
        "S",
        "SCHEDULED",
        "LIVE",
        "DELAYED",
        "SUSPENDED",
        "CANCELLED",
        "POSTPONED",
        "UNRESOLVED_MISSING",
    ):
        assert excluded not in COMPLETED_GAME_STATUSES

    predicate = completed_game_status_sql("g")
    assert "'COMPLETED'" in predicate
    assert "'DRAW'" in predicate
    assert "'S'" not in predicate
    assert "UNRESOLVED_MISSING" not in predicate


@pytest.mark.asyncio
async def test_pitcher_starting_win_rate_replaces_legacy_s_e_and_computes_completed_and_draw() -> (
    None
):
    cursor = _GameStatusFakeCursor(
        fetchone_queue=[{"player_id": "P001", "name": "류현진", "team_id": "HH"}],
        fetchall_queue=[
            [
                {
                    "game_id": "20260401HHLG0",
                    "game_date": date(2026, 4, 1),
                    "home_team": "HH",
                    "away_team": "LG",
                    "home_score": 5,
                    "away_score": 2,
                    "winning_team": "HH",
                    "pitcher_team": "HH",
                    "pitcher_side": "home",
                },
                {
                    "game_id": "20260407HHLG0",
                    "game_date": date(2026, 4, 7),
                    "home_team": "HH",
                    "away_team": "LG",
                    "home_score": 3,
                    "away_score": 3,
                    "winning_team": None,
                    "pitcher_team": "HH",
                    "pitcher_side": "home",
                },
                {
                    "game_id": "20260413LGHH0",
                    "game_date": date(2026, 4, 13),
                    "home_team": "LG",
                    "away_team": "HH",
                    "home_score": 4,
                    "away_score": 1,
                    "winning_team": "LG",
                    "pitcher_team": "HH",
                    "pitcher_side": "away",
                },
            ]
        ],
    )
    tool = _make_db_tool(cursor)

    result = await tool.get_pitcher_starting_win_rate("류현진", 2026)

    assert result["found"] is True
    assert result["error"] is None
    assert result["stats"]["total_starts"] == 3
    assert result["stats"]["team_wins"] == 1
    assert result["stats"]["team_losses"] == 1
    assert result["stats"]["no_decision"] == 1
    assert len(cursor.executed) == 2
    games_sql, _params = cursor.executed[1]
    assert "IN ('S', 'E')" not in games_sql
    assert "'COMPLETED'" in games_sql
    assert "'DRAW'" in games_sql
    assert "g.home_score IS NOT NULL" in games_sql
    assert "g.away_score IS NOT NULL" in games_sql
    assert "kbo_seasons" in games_sql


@pytest.mark.asyncio
async def test_home_win_rate_leaderboard_uses_game_status_and_dict_row_safely() -> None:
    cursor = _GameStatusFakeCursor(
        fetchall_queue=[
            [
                {
                    "team_name": "LG 트윈스",
                    "win_rate": 0.667,
                    "games": 3,
                    "wins": 2,
                }
            ]
        ]
    )
    tool = _make_db_tool(cursor)

    result = await tool.get_team_leaderboard("home_win_rate", 2026, "batting", limit=5)

    assert result["error"] is None
    assert result["found"] is True
    assert result["leaderboard"][0]["team_name"] == "LG 트윈스"
    assert result["leaderboard"][0]["stat_value"] == pytest.approx(0.667)
    sql, _params = cursor.executed[0]
    assert "g.status" not in sql
    assert "g.season =" not in sql
    assert "IN ('S', 'E')" not in sql
    assert "'COMPLETED'" in sql
    assert "'DRAW'" in sql


@pytest.mark.asyncio
async def test_team_season_rank_and_game_queries_include_draw_and_exclude_unresolved() -> (
    None
):
    rank_cursor = _GameStatusFakeCursor(
        fetchall_queue=[
            [{"team": "LG", "wins": 10, "losses": 5, "draws": 1, "rank": 1}]
        ]
    )
    db_tool = _make_db_tool(rank_cursor)
    rank_res = await db_tool.get_team_season_rank("LG", 2026)
    assert rank_res["found"] is True
    assert rank_res["draws"] == 1
    rank_sql = rank_cursor.executed[-1][0]
    assert "g.game_status = 'COMPLETED'" not in rank_sql
    assert "'DRAW'" in rank_sql

    h2h_cursor = _GameStatusFakeCursor(fetchall_queue=[[]])
    game_tool = _make_game_tool(h2h_cursor)
    await game_tool.get_head_to_head("LG", "KT", year=2026)
    h2h_sql = h2h_cursor.executed[0][0]
    assert "g.game_status = 'COMPLETED'" not in h2h_sql
    assert "'DRAW'" in h2h_sql


@pytest.mark.asyncio
async def test_validate_game_exists_distinguishes_missing_from_unresolved_missing() -> (
    None
):
    missing_cursor = _GameStatusFakeCursor(fetchall_queue=[[]])
    missing_res = await _make_game_tool(missing_cursor).validate_game_exists(
        game_id="20260401NONEX0"
    )
    assert missing_res["exists"] is False
    assert missing_res["game_count"] == 0

    unresolved_cursor = _GameStatusFakeCursor(
        fetchall_queue=[
            [
                {
                    "game_id": "20260401LGKT0",
                    "game_date": date(2026, 4, 1),
                    "home_team": "LG",
                    "away_team": "KT",
                    "game_status": "UNRESOLVED_MISSING",
                }
            ]
        ]
    )
    unresolved_res = await _make_game_tool(unresolved_cursor).validate_game_exists(
        game_id="20260401LGKT0"
    )
    assert unresolved_res["exists"] is True
    assert unresolved_res["games"][0]["game_status"] == "UNRESOLVED_MISSING"


def test_coach_and_agent_format_unresolved_missing_and_draw_consistently() -> None:
    assert _normalize_game_status_bucket("UNRESOLVED_MISSING") == "UNKNOWN"
    assert _normalize_game_status_bucket("DRAW") == "COMPLETED"
    msg = _get_unavailable_game_status_message("UNRESOLVED_MISSING")
    assert msg is not None and "확정되지" in msg

    agent = BaseballStatisticsAgent.__new__(BaseballStatisticsAgent)
    assert agent._format_game_status_to_korean("UNRESOLVED_MISSING") == "결과 확인 중"
    assert agent._format_game_status_to_korean("DRAW") == "무승부"
    assert agent._format_game_status_to_korean("DELAYED") == "지연됨"
    assert agent._format_game_status_to_korean("SUSPENDED") == "중단됨"
    assert agent._format_game_status_to_korean("COMPLETED") is None
