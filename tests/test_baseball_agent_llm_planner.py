import asyncio
import json
import logging
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import pytest

from app.config import get_settings
from app.agents.baseball_agent import (
    BaseballAgentRuntime,
    BaseballStatisticsAgent,
    SERIAL_DB_TOOL_NAMES,
)
from app.agents.chat_intent_router import ChatIntent, IntentDecision
from app.agents.tool_caller import ToolCall, ToolResult
from app.core.entity_extractor import (
    extract_entities_from_query,
    extract_player_name_with_fuzzy_matching,
    extract_player_names,
)
from app.tools.database_query import DatabaseQueryTool
from app.tools.game_query import GameQueryTool


def _build_agent() -> BaseballStatisticsAgent:
    agent = BaseballStatisticsAgent.__new__(BaseballStatisticsAgent)
    agent.settings = None
    agent.fast_path_tool_cap = 2
    agent.chat_dynamic_token_enabled = True
    agent.chat_analysis_max_tokens = 350
    agent.chat_planner_timeout_seconds = 30.0
    agent.chat_compact_planner_timeout_seconds = 24.0
    agent.chat_first_token_watchdog_seconds = 20.0
    agent.chat_first_token_retry_max_attempts = 1
    agent.chat_stream_first_token_watchdog_seconds = 10.0
    agent.chat_stream_first_token_retry_max_attempts = 0
    agent.chat_tool_parallel_enabled = True
    agent.chat_tool_parallel_split_batch_enabled = True
    agent.chat_tool_parallel_serial_tools = set(SERIAL_DB_TOOL_NAMES)
    agent.chat_tool_parallel_max_concurrency = 2
    agent.chat_planner_cache_ttl_seconds = 60
    agent.chat_planner_cache_history_ttl_seconds = 60
    agent.chat_planner_cache_max_entries = 512
    agent.chat_planner_model_name = None
    agent.chat_answer_model_name = None
    agent._is_team_analysis_query = (
        lambda query, entity_filter: bool(getattr(entity_filter, "team_id", None))
        and "분석" in query
    )
    return agent


def _freeze_kst_current_year(monkeypatch) -> None:
    from app.agents import baseball_agent as baseball_agent_module
    from app.core import entity_extractor

    now = datetime(2026, 2, 15, 12, 0, tzinfo=ZoneInfo("Asia/Seoul"))
    monkeypatch.setattr(baseball_agent_module, "kst_now", lambda: now)
    monkeypatch.setattr(entity_extractor, "kst_today", lambda: now.date())


class _SeasonAvailabilityCursor:
    def __init__(
        self,
        *,
        available: bool = False,
        availability_by_table: dict[str, bool] | None = None,
    ) -> None:
        self.available = available
        self.availability_by_table = availability_by_table or {}
        self.pending_row = None
        self.queries: list[tuple[str, tuple | None]] = []

    async def execute(self, query: str, params: tuple | None = None) -> None:
        self.queries.append((query, params))
        if "SELECT EXISTS" not in query:
            self.pending_row = None
            return
        table_name = next(
            table
            for table in (
                "player_season_batting",
                "player_season_pitching",
            )
            if table in query
        )
        self.pending_row = {
            "available": self.availability_by_table.get(table_name, self.available)
        }

    async def fetchone(self):
        row, self.pending_row = self.pending_row, None
        return row

    async def fetchall(self):
        return []

    async def close(self) -> None:
        return None


class _SeasonAvailabilityConnection:
    def __init__(self, cursor: _SeasonAvailabilityCursor) -> None:
        self.cursor_instance = cursor

    def cursor(self, **_kwargs):
        return self.cursor_instance


def _season_availability_tool(
    cursor: _SeasonAvailabilityCursor,
) -> DatabaseQueryTool:
    tool = DatabaseQueryTool.__new__(DatabaseQueryTool)
    tool.connection = _SeasonAvailabilityConnection(cursor)
    return tool


@pytest.mark.asyncio
async def test_player_name_miss_reports_internal_season_data_presence() -> None:
    cursor = _SeasonAvailabilityCursor(available=True)
    tool = _season_availability_tool(cursor)

    result = await tool.get_player_season_stats("Unknown Player", 2026, "batting")

    assert result["found"] is False
    assert result["season_data_available"] is True
    assert any("player_season_batting" in query for query, _ in cursor.queries)


@pytest.mark.asyncio
async def test_empty_leaderboard_reports_internal_season_data_presence() -> None:
    cursor = _SeasonAvailabilityCursor(available=True)
    tool = _season_availability_tool(cursor)

    result = await tool.get_team_leaderboard("avg", 2026, "batting")

    assert result["found"] is False
    assert result["leaderboard"] == []
    assert result["season_data_available"] is True


@pytest.mark.asyncio
async def test_missing_season_data_checks_fixed_stat_tables_only() -> None:
    cursor = _SeasonAvailabilityCursor(available=False)
    tool = _season_availability_tool(cursor)

    available = await tool._season_player_stats_available(cursor, 2026, "both")

    assert available is False
    assert ["player_season_batting" in query for query, _ in cursor.queries] == [
        True,
        False,
    ]
    assert ["player_season_pitching" in query for query, _ in cursor.queries] == [
        False,
        True,
    ]


@pytest.mark.asyncio
async def test_both_position_requires_batting_and_pitching_season_sources() -> None:
    cursor = _SeasonAvailabilityCursor(
        availability_by_table={
            "player_season_batting": True,
            "player_season_pitching": False,
        }
    )
    tool = _season_availability_tool(cursor)

    available = await tool._season_player_stats_available(cursor, 2026, "both")

    assert available is False
    assert len(cursor.queries) == 2


@pytest.mark.asyncio
async def test_partial_player_result_still_requires_missing_season_source(
    monkeypatch,
) -> None:
    from app.agents import baseball_agent as baseball_agent_module

    monkeypatch.setattr(baseball_agent_module, "kst_today", lambda: date(2026, 2, 15))
    cursor = _SeasonAvailabilityCursor(
        availability_by_table={
            "player_season_batting": True,
            "player_season_pitching": False,
        }
    )
    agent = _build_agent()
    agent.db_query_tool = _season_availability_tool(cursor)

    result = await agent._tool_get_player_stats("Known Batter", 2026, "both")

    assert result.success is False
    assert result.data["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"


@pytest.mark.asyncio
async def test_found_player_result_does_not_hide_missing_requested_stat_source(
    monkeypatch,
) -> None:
    from app.agents import baseball_agent as baseball_agent_module

    monkeypatch.setattr(baseball_agent_module, "kst_today", lambda: date(2026, 2, 15))
    agent = _build_agent()

    class _PartialPlayerStats:
        async def get_player_season_stats(self, *_args):
            return {
                "player_name": "Known Batter",
                "year": 2026,
                "found": True,
                "batting_stats": {"player_name": "Known Batter"},
                "pitching_stats": None,
                "error": None,
                "season_data_available": False,
            }

    agent.db_query_tool = _PartialPlayerStats()

    result = await agent._tool_get_player_stats("Known Batter", 2026, "both")

    assert result.success is False
    assert result.data["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"


@pytest.mark.asyncio
async def test_partial_team_summary_still_requires_missing_season_source(
    monkeypatch,
) -> None:
    from app.agents import baseball_agent as baseball_agent_module

    monkeypatch.setattr(baseball_agent_module, "kst_today", lambda: date(2026, 2, 15))
    agent = _build_agent()

    class _PartialTeamSummary:
        async def get_team_summary(self, team_name, year):
            return {
                "team_name": team_name,
                "year": year,
                "found": True,
                "top_batters": [{"player_name": "Known Batter"}],
                "top_pitchers": [],
                "error": None,
                "season_data_available": False,
            }

    agent.db_query_tool = _PartialTeamSummary()

    result = await agent._tool_get_team_summary("한화", 2026)

    assert result.success is False
    assert result.data["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"


def test_reference_year_keeps_current_year_during_preseason(monkeypatch) -> None:
    _freeze_kst_current_year(monkeypatch)
    agent = _build_agent()

    assert (
        agent._resolve_reference_year("올해 KBO 타율 기록", SimpleNamespace()) == 2026
    )
    assert agent._resolve_reference_year("KBO 타율 기록", SimpleNamespace()) == 2025
    assert agent._resolve_reference_year("최신 KBO 타율", SimpleNamespace()) == 2025


def test_json_planner_preserves_current_season_year_during_preseason(
    monkeypatch,
) -> None:
    _freeze_kst_current_year(monkeypatch)
    agent = _build_agent()

    async def _fake_llm(messages, max_tokens=None):
        del messages, max_tokens
        yield json.dumps(
            {
                "analysis": "올해 타율 리더보드 조회",
                "tool_calls": [
                    {
                        "tool_name": "get_leaderboard",
                        "parameters": {
                            "stat_name": "avg",
                            "year": 2026,
                            "position": "batting",
                            "limit": 10,
                        },
                    }
                ],
                "expected_result": "올해 타율 리더보드",
            }
        )

    agent.llm_generator = _fake_llm
    plan = asyncio.run(agent._analyze_query_with_llm("올해 KBO 타율 기록", {}))

    assert plan["tool_calls"][0].parameters["year"] == 2026


def test_json_planner_uses_latest_completed_season_for_unqualified_preseason_query(
    monkeypatch,
) -> None:
    _freeze_kst_current_year(monkeypatch)
    agent = _build_agent()

    async def _fake_llm(messages, max_tokens=None):
        del messages, max_tokens
        yield json.dumps(
            {
                "analysis": "타율 리더보드 조회",
                "tool_calls": [
                    {
                        "tool_name": "get_leaderboard",
                        "parameters": {
                            "stat_name": "avg",
                            "year": 2026,
                            "position": "batting",
                            "limit": 10,
                        },
                    }
                ],
                "expected_result": "최신 완료 시즌 타율 리더보드",
            }
        )

    agent.llm_generator = _fake_llm
    plan = asyncio.run(agent._analyze_query_with_llm("KBO 타율 기록", {}))

    assert plan["tool_calls"][0].parameters["year"] == 2025


def test_non_json_planner_fallback_keeps_current_season_year(monkeypatch) -> None:
    _freeze_kst_current_year(monkeypatch)
    agent = _build_agent()

    async def _fake_llm(messages, max_tokens=None):
        del messages, max_tokens
        yield "계획 JSON 대신 일반 문장"

    agent.llm_generator = _fake_llm
    plan = asyncio.run(agent._analyze_query_with_llm("올해 KBO 타율 기록", {}))

    assert plan["tool_calls"][0].parameters["year"] == 2026


def test_non_json_planner_fallback_uses_latest_completed_season(monkeypatch) -> None:
    _freeze_kst_current_year(monkeypatch)
    agent = _build_agent()

    async def _fake_llm(messages, max_tokens=None):
        del messages, max_tokens
        yield "계획 JSON 대신 일반 문장"

    agent.llm_generator = _fake_llm
    plan = asyncio.run(agent._analyze_query_with_llm("KBO 타율 기록", {}))

    assert plan["tool_calls"][0].parameters["year"] == 2025


@pytest.mark.asyncio
async def test_missing_current_season_leaderboard_requires_operator_data(
    monkeypatch,
) -> None:
    from app.agents import baseball_agent as baseball_agent_module

    monkeypatch.setattr(baseball_agent_module, "kst_today", lambda: date(2026, 2, 15))
    agent = _build_agent()

    class _MissingLeaderboardData:
        async def get_team_leaderboard(self, *args):
            del args
            return {
                "stat_name": "avg",
                "year": 2026,
                "position": "batting",
                "leaderboard": [],
                "found": False,
                "error": None,
                "season_data_available": False,
            }

    agent.db_query_tool = _MissingLeaderboardData()
    result = await agent._tool_get_leaderboard("avg", 2026, "batting")

    assert result.success is False
    assert result.data["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert result.data["year"] == 2026
    assert "MANUAL_BASEBALL_DATA_REQUIRED" in result.message
    assert "신뢰된 내부 DB" in result.message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stat_name", "position"),
    [
        ("home_runs", "batting"),
        ("strikeouts", "pitching"),
        ("home_win_rate", "batting"),
    ],
)
@pytest.mark.parametrize("limit", [0, -1, 101, 1_000_000, True, 1.5, "10", None])
async def test_leaderboard_rejects_invalid_limit_before_database_call(
    stat_name: str, position: str, limit: object
) -> None:
    agent = _build_agent()
    leaderboard_query = AsyncMock(
        return_value={"error": None, "found": True, "leaderboard": [{"stat_value": 1}]}
    )
    agent.db_query_tool = SimpleNamespace(get_team_leaderboard=leaderboard_query)

    result = await agent._tool_get_leaderboard(stat_name, 2026, position, limit=limit)

    assert result.success is False
    assert result.data["error"] == "INVALID_LEADERBOARD_LIMIT"
    assert "1~100" in result.message
    leaderboard_query.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stat_name", "position"),
    [
        ("home_runs", "batting"),
        ("strikeouts", "pitching"),
        ("home_win_rate", "batting"),
    ],
)
@pytest.mark.parametrize("limit", [1, 100])
async def test_leaderboard_accepts_limit_boundaries_for_supported_branches(
    stat_name: str, position: str, limit: int
) -> None:
    agent = _build_agent()
    leaderboard_query = AsyncMock(
        return_value={"error": None, "found": True, "leaderboard": [{"stat_value": 1}]}
    )
    agent.db_query_tool = SimpleNamespace(get_team_leaderboard=leaderboard_query)

    result = await agent._tool_get_leaderboard(stat_name, 2026, position, limit=limit)

    assert result.success is True
    leaderboard_query.assert_awaited_once_with(stat_name, 2026, position, None, limit)


def test_home_win_rate_answer_formats_teams_and_full_team_count() -> None:
    agent = _build_agent()
    answer = agent._build_leaderboard_answer(
        {
            "stat_name": "home_win_rate",
            "year": 2026,
            "position": "batting",
            "team_filter": None,
            "total_qualified_players": 10,
            "leaderboard": [
                {
                    "team_name": "LG 트윈스",
                    "stat_value": 0.667,
                    "details": {
                        "games": 144,
                        "wins": 80,
                        "type": "team_home_win_rate",
                    },
                }
            ],
        }
    )

    assert answer is not None
    assert "2026년 정규시즌 팀 홈 승률" in answer
    assert "전체 대상 팀은 10개 팀입니다." in answer
    assert "| 순위 | 팀 | 홈 승률 | 홈 경기 | 홈 승리 |" in answer
    assert "| 1위 | LG 트윈스 | 0.667 | 144 | 80 |" in answer
    assert "전체 적격 인원" not in answer
    assert "LG 트윈스 | LG 트윈스" not in answer


@pytest.mark.asyncio
async def test_home_win_rate_tool_message_uses_qualified_team_count() -> None:
    agent = _build_agent()
    agent.db_query_tool = SimpleNamespace(
        get_team_leaderboard=AsyncMock(
            return_value={
                "error": None,
                "found": True,
                "stat_name": "home_win_rate",
                "year": 2026,
                "position": "batting",
                "total_qualified_players": 8,
                "leaderboard": [
                    {
                        "team_name": "LG 트윈스",
                        "stat_value": 0.9,
                        "details": {"type": "team_home_win_rate"},
                    }
                ],
            }
        )
    )

    result = await agent._tool_get_leaderboard(
        "home_win_rate", 2026, "batting", limit=1
    )

    assert result.success is True
    assert "총 8개 팀" in result.message
    assert "1명" not in result.message


@pytest.mark.asyncio
async def test_team_form_tool_surfaces_manual_data_error_details() -> None:
    agent = _build_agent()
    manual_result = {
        "error": "MANUAL_BASEBALL_DATA_REQUIRED",
        "message": "MANUAL_BASEBALL_DATA_REQUIRED: 신뢰된 내부 DB에서 결과를 보완해 주세요.",
        "manual_data_required": {"required_fields": "winning_team, scores"},
        "data_quality_issues": [{"game_id": "synthetic-game"}],
    }
    agent.db_query_tool = SimpleNamespace(
        get_team_form_table=AsyncMock(return_value=manual_result)
    )

    result = await agent._tool_get_team_form_table(2026, form_type="streak")

    assert result.success is False
    assert result.data["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert result.data["data_quality_issues"] == manual_result["data_quality_issues"]
    assert "신뢰된 내부 DB" in result.message


@pytest.mark.asyncio
async def test_team_comparison_tool_surfaces_manual_data_error_details() -> None:
    agent = _build_agent()
    manual_result = {
        "error": "MANUAL_BASEBALL_DATA_REQUIRED",
        "message": "MANUAL_BASEBALL_DATA_REQUIRED: 신뢰된 내부 DB에서 결과를 보완해 주세요.",
        "manual_data_required": {"required_fields": "winning_team, scores"},
        "data_quality_issues": [{"game_id": "synthetic-game"}],
    }
    agent.db_query_tool = SimpleNamespace(
        get_team_comparison=AsyncMock(return_value=manual_result)
    )

    result = await agent._tool_get_team_comparison("LG", "KT", 2026)

    assert result.success is False
    assert result.data["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert result.data["data_quality_issues"] == manual_result["data_quality_issues"]
    assert "신뢰된 내부 DB" in result.message


@pytest.mark.asyncio
async def test_missing_current_season_player_stats_requires_operator_data(
    monkeypatch,
) -> None:
    from app.agents import baseball_agent as baseball_agent_module

    monkeypatch.setattr(baseball_agent_module, "kst_today", lambda: date(2026, 2, 15))
    agent = _build_agent()

    class _MissingPlayerData:
        async def get_player_season_stats(self, *args):
            del args
            return {
                "player_name": "Synthetic Player",
                "year": 2026,
                "batting_stats": None,
                "pitching_stats": None,
                "found": False,
                "error": None,
                "season_data_available": False,
            }

    agent.db_query_tool = _MissingPlayerData()
    result = await agent._tool_get_player_stats("Synthetic Player", 2026)

    assert result.success is False
    assert result.data["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert result.data["manual_data_required"]["year"] == 2026
    assert result.data["manual_data_required"]["required_fields"]
    assert result.data["manual_data_required"]["expected_source"] == (
        "trusted_internal_database_or_approved_internal_sync"
    )


@pytest.mark.asyncio
async def test_missing_current_season_team_summary_requires_operator_data(
    monkeypatch,
) -> None:
    from app.agents import baseball_agent as baseball_agent_module

    monkeypatch.setattr(baseball_agent_module, "kst_today", lambda: date(2026, 2, 15))
    agent = _build_agent()

    class _MissingTeamData:
        async def get_team_summary(self, team_name, year):
            return {
                "team_name": team_name,
                "year": year,
                "found": False,
                "error": None,
                "season_data_available": False,
            }

    agent.db_query_tool = _MissingTeamData()
    result = await agent._tool_get_team_summary("한화", 2026)

    assert result.success is False
    assert result.data["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"


@pytest.mark.asyncio
async def test_missing_current_season_team_rank_requires_operator_data(
    monkeypatch,
) -> None:
    from app.agents import baseball_agent as baseball_agent_module

    monkeypatch.setattr(baseball_agent_module, "kst_today", lambda: date(2026, 2, 15))
    agent = _build_agent()

    class _AsyncCursor:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

    class _MissingRankData:
        async def get_team_season_rank(self, team_name, year):
            return {
                "team_name": team_name,
                "year": year,
                "found": False,
                "season_data_available": False,
            }

    agent._current_request_context = lambda: SimpleNamespace(
        connection=SimpleNamespace(cursor=_AsyncCursor)
    )
    agent.db_query_tool = _MissingRankData()
    result = await agent._tool_get_team_rank("한화", 2026)

    assert result.success is False
    assert result.data["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"


@pytest.mark.asyncio
async def test_missing_historical_leaderboard_keeps_not_found_response(
    monkeypatch,
) -> None:
    from app.agents import baseball_agent as baseball_agent_module

    monkeypatch.setattr(baseball_agent_module, "kst_today", lambda: date(2026, 2, 15))
    agent = _build_agent()

    class _MissingHistoricalData:
        async def get_team_leaderboard(self, *args):
            del args
            return {
                "stat_name": "avg",
                "year": 2025,
                "position": "batting",
                "leaderboard": [],
                "found": False,
                "error": None,
            }

    agent.db_query_tool = _MissingHistoricalData()
    result = await agent._tool_get_leaderboard("avg", 2025, "batting")

    assert result.success is True
    assert result.data["error"] is None
    assert "MANUAL_BASEBALL_DATA_REQUIRED" not in result.message


@pytest.mark.asyncio
async def test_current_season_unqualified_leaderboard_is_not_manual_data_request(
    monkeypatch,
) -> None:
    from app.agents import baseball_agent as baseball_agent_module

    monkeypatch.setattr(baseball_agent_module, "kst_today", lambda: date(2026, 2, 15))
    agent = _build_agent()

    class _QualifiedPlayersMissing:
        async def get_team_leaderboard(self, *args):
            del args
            return {
                "stat_name": "avg",
                "year": 2026,
                "position": "batting",
                "leaderboard": [],
                "found": False,
                "error": None,
                "season_data_available": True,
            }

    agent.db_query_tool = _QualifiedPlayersMissing()
    result = await agent._tool_get_leaderboard("avg", 2026, "batting")

    assert result.success is True
    assert result.data["error"] is None
    assert "MANUAL_BASEBALL_DATA_REQUIRED" not in result.message


@pytest.mark.asyncio
async def test_missing_current_season_player_name_is_not_manual_data_request(
    monkeypatch,
) -> None:
    from app.agents import baseball_agent as baseball_agent_module

    monkeypatch.setattr(baseball_agent_module, "kst_today", lambda: date(2026, 2, 15))
    agent = _build_agent()

    class _PlayerNotFoundButSeasonPresent:
        async def get_player_season_stats(self, *args):
            del args
            return {
                "player_name": "Unknown Player",
                "year": 2026,
                "found": False,
                "error": None,
                "season_data_available": True,
            }

    agent.db_query_tool = _PlayerNotFoundButSeasonPresent()
    result = await agent._tool_get_player_stats("Unknown Player", 2026)

    assert result.success is True
    assert result.data["error"] is None
    assert "MANUAL_BASEBALL_DATA_REQUIRED" not in result.message


@pytest.mark.asyncio
async def test_unsupported_current_season_team_rank_keeps_domain_error(
    monkeypatch,
) -> None:
    from app.agents import baseball_agent as baseball_agent_module

    monkeypatch.setattr(baseball_agent_module, "kst_today", lambda: date(2026, 2, 15))
    agent = _build_agent()

    class _AsyncCursor:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

    class _UnsupportedTeamRank:
        async def get_team_season_rank(self, team_name, year):
            return {
                "team_name": team_name,
                "year": year,
                "found": False,
                "error": "unsupported_team_for_regular_analysis",
            }

    agent._current_request_context = lambda: SimpleNamespace(
        connection=SimpleNamespace(cursor=_AsyncCursor)
    )
    agent.db_query_tool = _UnsupportedTeamRank()
    result = await agent._tool_get_team_rank("unmapped", 2026)

    assert result.success is False
    assert result.data["error"] == "unsupported_team_for_regular_analysis"


def test_process_query_stream_preserves_manual_data_error_in_metadata(
    monkeypatch,
) -> None:
    agent = _build_agent()
    agent._is_chitchat = lambda _query: False
    agent._generate_visualizations = lambda _results: []
    agent._resolve_tool_execution_mode = lambda _calls: "sequential"
    agent._build_stats_lookup_followup_tool_call = lambda *_args: None
    agent._build_low_grounding_fallback_plan = lambda *_args: []
    agent._resolve_grounding_mode = lambda *_args: "structured_kbo"
    agent._source_tier_from_tool_results = lambda *_args: "database"
    agent._build_answer_sources = lambda _results: []
    agent._resolve_as_of_date = lambda _results: None

    async def _plan(_query, _context):
        return {
            "analysis": "current season lookup",
            "tool_calls": [ToolCall("get_leaderboard", {"year": 2026})],
            "expected_result": "current season leaderboard",
            "error": None,
            "planner_mode": "default_llm_planner",
        }

    async def _tool_results(_calls):
        return [
            ToolResult(
                success=False,
                data={"error": "MANUAL_BASEBALL_DATA_REQUIRED"},
                message="MANUAL_BASEBALL_DATA_REQUIRED: operator data required",
            )
        ]

    async def _manual_answer(_query, _tool_results, _context):
        return {
            "answer": "MANUAL_BASEBALL_DATA_REQUIRED: operator data required",
            "verified": False,
            "data_sources": [],
            "error": "MANUAL_BASEBALL_DATA_REQUIRED",
        }

    agent._analyze_query_and_plan_tools = _plan
    agent._execute_tool_batch_async = _tool_results
    agent._generate_verified_answer = _manual_answer
    monkeypatch.setattr(
        "app.ml.intent_router.predict_intent", lambda _query: "freeform"
    )

    async def _collect():
        return [
            event
            async for event in agent.process_query_stream("올해 KBO 타율 기록", {})
        ]

    events = asyncio.run(_collect())
    metadata = next(event["data"] for event in events if event["type"] == "metadata")

    assert metadata["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"


def test_verified_answer_surfaces_manual_data_contract_without_llm() -> None:
    agent = _build_agent()
    message = (
        "MANUAL_BASEBALL_DATA_REQUIRED: 2026년 정규시즌 batting avg 리더보드를 내부 DB에서 "
        "확인할 수 없습니다."
    )

    async def _unexpected_llm(*_args, **_kwargs):
        raise AssertionError("manual data contract must not be rewritten by the LLM")

    agent.llm_generator = _unexpected_llm
    result = asyncio.run(
        agent._generate_verified_answer(
            "올해 KBO 타율 기록",
            [
                ToolResult(
                    success=False,
                    data={"error": "MANUAL_BASEBALL_DATA_REQUIRED"},
                    message=message,
                )
            ],
            {},
        )
    )

    assert result["answer"] == message
    assert result["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert result["verified"] is False


@pytest.mark.asyncio
async def test_schedule_tool_reports_truncated_results_to_the_caller() -> None:
    agent = _build_agent()

    class _TruncatedScheduleTool:
        async def get_schedule(self, start_date: str, end_date: str, team: str | None):
            return {
                "start_date": start_date,
                "end_date": end_date,
                "team_filter": team,
                "games": [{}] * 500,
                "found": True,
                "total_games": 500,
                "truncated": True,
                "error": None,
            }

    agent.game_query_tool = _TruncatedScheduleTool()

    result = await agent._tool_get_schedule("2026-07-01", "2026-07-31")

    assert result.success is True
    assert result.data["truncated"] is True
    assert "500건까지만 표시" in result.message


def test_schedule_answer_discloses_when_result_count_is_truncated() -> None:
    agent = _build_agent()
    data = {
        "start_date": "2026-07-01",
        "end_date": "2026-07-31",
        "team_filter": None,
        "games": [{}] * 500,
        "total_games": 500,
        "truncated": True,
    }

    answer = agent._build_schedule_range_chat_answer(data)

    assert answer is not None
    assert "500건까지만 반환됐고" in answer
    assert "전체 건수는 확인되지 않습니다" in answer
    assert "총 500경기" not in answer
    assert "추가 일정은 결과 상한으로 생략됐습니다" in answer


def test_schedule_answer_keeps_exact_count_when_results_are_complete() -> None:
    agent = _build_agent()
    data = {
        "start_date": "2026-07-01",
        "end_date": "2026-07-31",
        "team_filter": None,
        "games": [{}] * 6,
        "total_games": 6,
        "truncated": False,
    }

    answer = agent._build_schedule_range_chat_answer(data)

    assert answer is not None
    assert "총 6경기 잡혀 있습니다" in answer
    assert "나머지 1경기도 같은 기간 일정에 포함돼 있습니다" in answer


@pytest.mark.parametrize("player_name", ["안현민", "synthetic-player"])
def test_player_performance_tool_requires_operator_data(player_name: str) -> None:
    agent = _build_agent()
    agent.game_query_tool = GameQueryTool.__new__(GameQueryTool)

    result = agent._tool_get_player_game_performance(
        player_name, date="2024-01-01", recent_games=1
    )

    assert result.success is False
    assert result.data["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert result.data["player_name"] == player_name
    assert result.data["date_filter"] == "2024-01-01"
    assert result.data["performances"] == []
    assert result.data["total_games"] == 0
    assert result.data["is_in_lineup_today"] is None
    assert "MANUAL_BASEBALL_DATA_REQUIRED" in result.message
    assert len(result.message) <= 120
    prompt_failure_summary = result.message[:120]
    for required_field in (
        "신뢰된 내부 데이터",
        "선수 ID 또는 명확한 선수명",
        "경기 ID와 기준일",
        "조회 기간",
        "타격·투구 기록",
        "라인업 기준일",
    ):
        assert required_field in prompt_failure_summary


class _RequestContextTool:
    def __init__(self, connection, settings=None):
        self.connection = connection
        self.settings = settings


def _build_model_usage_runtime(monkeypatch) -> BaseballAgentRuntime:
    from app.agents import baseball_agent as agent_module

    monkeypatch.setattr(agent_module, "DatabaseQueryTool", _RequestContextTool)
    monkeypatch.setattr(agent_module, "RegulationQueryTool", _RequestContextTool)
    monkeypatch.setattr(agent_module, "GameQueryTool", _RequestContextTool)
    monkeypatch.setattr(agent_module, "DocumentQueryTool", _RequestContextTool)

    async def _fake_llm(
        messages,
        max_tokens=None,
        model_override=None,
        usage_observer=None,
    ):
        del max_tokens, model_override
        assert usage_observer is not None
        is_planner = "tool_calls" in messages[0]["content"]
        output_text = (
            '{"analysis":"계획","tool_calls":[],"expected_result":"답변"}'
            if is_planner
            else "검증된 답변"
        )
        usage_observer(
            provider="openrouter",
            model="vendor/model",
            messages=messages,
            output_text=output_text,
            outcome="success",
        )
        yield output_text

    return BaseballAgentRuntime(
        llm_generator=_fake_llm,
        settings=SimpleNamespace(
            llm_provider="openrouter",
            openrouter_model="vendor/model",
            chat_model_pricing_json=(
                '{"openrouter":{"vendor/model":'
                '{"input_usd_per_1m_tokens":"1.00",'
                '"output_usd_per_1m_tokens":"2.00"}}}'
            ),
        ),
    )


def _build_legacy_model_usage_runtime(
    monkeypatch, llm_generator
) -> BaseballAgentRuntime:
    from app.agents import baseball_agent as agent_module

    monkeypatch.setattr(agent_module, "DatabaseQueryTool", _RequestContextTool)
    monkeypatch.setattr(agent_module, "RegulationQueryTool", _RequestContextTool)
    monkeypatch.setattr(agent_module, "GameQueryTool", _RequestContextTool)
    monkeypatch.setattr(agent_module, "DocumentQueryTool", _RequestContextTool)

    return BaseballAgentRuntime(
        llm_generator=llm_generator,
        settings=SimpleNamespace(
            llm_provider="openrouter",
            openrouter_model="default/model",
            chat_model_pricing_json=(
                '{"openrouter":{"default/model":'
                '{"input_usd_per_1m_tokens":"1.00",'
                '"output_usd_per_1m_tokens":"2.00"},'
                '"override/model":'
                '{"input_usd_per_1m_tokens":"3.00",'
                '"output_usd_per_1m_tokens":"4.00"}}}'
            ),
        ),
    )


def test_legacy_llm_with_model_override_records_accepted_override(monkeypatch) -> None:
    received_model_overrides: list[str | None] = []

    async def _legacy_llm(messages, max_tokens=None, model_override=None):
        del messages, max_tokens
        received_model_overrides.append(model_override)
        yield "legacy "
        yield "output"

    runtime = _build_legacy_model_usage_runtime(monkeypatch, _legacy_llm)

    async def _run():
        with runtime.request_context(
            SimpleNamespace(label="legacy")
        ) as request_context:
            output = [
                chunk
                async for chunk in runtime.shared_agent._call_llm_stream(
                    [{"role": "user", "content": "hello"}],
                    max_tokens=32,
                    model_override="override/model",
                    usage_role="planner",
                )
            ]
            return output, request_context.model_usage_records

    output, records = asyncio.run(_run())

    assert output == ["legacy ", "output"]
    assert received_model_overrides == ["override/model"]
    assert len(records) == 1
    assert (records[0].role, records[0].provider, records[0].model) == (
        "planner",
        "openrouter",
        "override/model",
    )
    assert records[0].pricing_source == "model_catalog"
    assert records[0].output_chars == len("legacy output")


def test_legacy_llm_without_model_override_records_default_model(monkeypatch) -> None:
    calls: list[int | None] = []

    async def _legacy_llm(messages, max_tokens=None):
        del messages
        calls.append(max_tokens)
        yield "default output"

    runtime = _build_legacy_model_usage_runtime(monkeypatch, _legacy_llm)

    async def _run():
        with runtime.request_context(
            SimpleNamespace(label="legacy")
        ) as request_context:
            output = [
                chunk
                async for chunk in runtime.shared_agent._call_llm_stream(
                    [{"role": "user", "content": "hello"}],
                    max_tokens=32,
                    model_override="override/model",
                    usage_role="answer",
                )
            ]
            return output, request_context.model_usage_records

    output, records = asyncio.run(_run())

    assert output == ["default output"]
    assert calls == [32]
    assert len(records) == 1
    assert (records[0].role, records[0].provider, records[0].model) == (
        "answer",
        "openrouter",
        "default/model",
    )
    assert records[0].pricing_source == "model_catalog"
    assert records[0].output_chars == len("default output")


def test_model_usage_collects_planner_and_answer_attempts(monkeypatch) -> None:
    runtime = _build_model_usage_runtime(monkeypatch)

    async def _run():
        with runtime.request_context(SimpleNamespace(label="usage")) as request_context:
            await runtime.shared_agent._analyze_query_with_llm("일반 질문", {})
            return request_context

    request_context = asyncio.run(_run())

    assert [record.role for record in request_context.model_usage_records] == [
        "planner"
    ]
    assert all(
        record.pricing_source == "model_catalog"
        for record in request_context.model_usage_records
    )


def test_model_usage_keeps_answer_retry_costs(monkeypatch) -> None:
    runtime = _build_model_usage_runtime(monkeypatch)
    agent = runtime.shared_agent
    agent._build_structured_deterministic_answer = lambda query, results: None
    tool_results = [
        ToolResult(
            success=True,
            data={"found": True, "source": "database", "value": "verified"},
            message="verified",
        )
    ]

    async def _run():
        with runtime.request_context(SimpleNamespace(label="usage")) as request_context:
            await agent._analyze_query_with_llm("일반 질문", {})
            for _ in range(2):
                result = await agent._generate_verified_answer(
                    "일반 질문", tool_results, {}
                )
                _ = [chunk async for chunk in result["answer"]]
            return request_context

    request_context = asyncio.run(_run())

    assert [record.role for record in request_context.model_usage_records] == [
        "planner",
        "answer",
        "answer",
    ]
    assert all(
        record.pricing_source == "model_catalog"
        for record in request_context.model_usage_records
    )


def test_deferred_answer_usage_survives_request_context_exit(monkeypatch) -> None:
    runtime = _build_model_usage_runtime(monkeypatch)
    agent = runtime.shared_agent
    agent._build_structured_deterministic_answer = lambda query, results: None
    tool_results = [
        ToolResult(
            success=True,
            data={"found": True, "source": "database", "value": "verified"},
            message="verified",
        )
    ]

    async def _create_deferred_answer():
        with runtime.request_context(
            SimpleNamespace(label="origin")
        ) as request_context:
            result = await agent._generate_verified_answer(
                "일반 질문", tool_results, {}
            )
            return result["answer"], request_context.model_usage_records

    answer, origin_records = asyncio.run(_create_deferred_answer())

    async def _consume_deferred_answer():
        with runtime.request_context(SimpleNamespace(label="other")) as request_context:
            output = [chunk async for chunk in answer]
            return output, request_context.model_usage_records

    output, other_records = asyncio.run(_consume_deferred_answer())

    assert output == ["검증된 답변"]
    assert [record.role for record in origin_records] == ["answer"]
    assert other_records == []


def test_select_llm_planner_prompt_uses_team_mode_for_team_analysis() -> None:
    agent = _build_agent()
    query = "LG 팀 분석해줘"
    entity_filter = extract_entities_from_query(query)

    prompt, planner_mode = agent._select_llm_planner_prompt(
        query_text=query,
        query=query,
        entity_filter=entity_filter,
        current_date="2026년 03월 12일",
        current_year=2026,
        entity_context="",
    )

    assert planner_mode == "team_llm_planner"
    assert (
        "허용 도구: get_team_summary, get_team_advanced_metrics, get_team_rank, get_team_last_game"
        in prompt
    )


def test_select_llm_planner_prompt_uses_player_mode_for_player_analysis() -> None:
    agent = _build_agent()
    query = "김현수 분석해줘"
    entity_filter = extract_entities_from_query(query)

    prompt, planner_mode = agent._select_llm_planner_prompt(
        query_text=query,
        query=query,
        entity_filter=entity_filter,
        current_date="2026년 03월 12일",
        current_year=2026,
        entity_context="",
    )

    assert planner_mode == "player_llm_planner"
    assert "허용 도구: validate_player, get_player_stats, get_career_stats" in prompt
    assert "JSON 한 줄만 출력한다." in prompt
    assert (
        "analysis와 expected_result는 12자 이내로 짧게 쓰고 설명문은 금지한다."
        in prompt
    )


def test_select_llm_planner_prompt_prioritizes_career_tool_for_career_queries() -> None:
    agent = _build_agent()
    query = "김현수 통산 분석해줘"
    entity_filter = extract_entities_from_query(query)

    prompt, planner_mode = agent._select_llm_planner_prompt(
        query_text=query,
        query=query,
        entity_filter=entity_filter,
        current_date="2026년 03월 12일",
        current_year=2026,
        entity_context="",
    )

    assert planner_mode == "player_llm_planner"
    assert "우선순위: get_career_stats, get_player_stats" in prompt


def test_extract_player_names_preserves_multi_player_query_order() -> None:
    query = (
        "김도영, 문보경, 노시환을 묶어서 보면 타석 접근법을 각각 어떻게 설명할 수 있어?"
    )

    assert extract_player_names(query, limit=3) == ["김도영", "문보경", "노시환"]


def test_extract_player_names_does_not_treat_role_word_as_player() -> None:
    query = "2026년 KBO 타율 1위 타자는 누구야?"

    assert extract_player_names(query, limit=3) == []


def test_extract_player_names_ignores_same_position_noise() -> None:
    query = "2026년 김도영를 같은 포지션 선수와 비교하면 어때?"

    assert extract_player_names(query, limit=4) == ["김도영"]


def test_extract_player_names_ignores_data_keyword_noise() -> None:
    query = "2026년 양의지의 강점과 약점을 데이터 기준으로 정리해줘."

    assert extract_player_names(query, limit=4) == ["양의지"]


def test_extract_llm_planner_player_names_normalizes_suffixes_and_order() -> None:
    agent = _build_agent()
    query = "안현민, 윤도현, 김도영처럼 젊은 타자를 볼 때 성장 신호 순서를 설명해줘"
    entity_filter = extract_entities_from_query(query)

    assert agent._extract_llm_planner_player_names(query, entity_filter) == [
        "안현민",
        "윤도현",
        "김도영",
    ]


def test_select_llm_planner_prompt_includes_multi_player_scope() -> None:
    agent = _build_agent()
    agent._resolve_reference_year = lambda query, entity_filter: 2025
    query = "김도영, 문보경, 노시환을 같이 보면 어떤 유형의 타자인지 설명해줘"
    entity_filter = extract_entities_from_query(query)

    prompt, planner_mode = agent._select_llm_planner_prompt(
        query_text=query,
        query=query,
        entity_filter=entity_filter,
        current_date="2026년 03월 12일",
        current_year=2026,
        entity_context="",
    )

    assert planner_mode == "player_llm_planner"
    assert "기본 시즌 연도: 2025" in prompt
    assert "tool_calls 최대 3개." in prompt
    assert "질문 등장 선수: 김도영, 문보경, 노시환." in prompt
    assert "player_names 배열은 금지" in prompt


def test_soft_filter_llm_tool_calls_limits_team_planner_scope() -> None:
    agent = _build_agent()
    query = "LG 팀 분석해줘"
    entity_filter = extract_entities_from_query(query)

    filtered = agent._soft_filter_llm_tool_calls(
        [
            ToolCall(
                tool_name="get_team_last_game",
                parameters={"team_name": "LG", "year": 2025},
            ),
            ToolCall(
                tool_name="get_player_stats",
                parameters={"player_name": "김현수", "year": 2025},
            ),
            ToolCall(
                tool_name="get_team_summary",
                parameters={"team_name": "LG", "year": 2025},
            ),
            ToolCall(
                tool_name="get_team_rank",
                parameters={"team_name": "LG", "year": 2025},
            ),
        ],
        query=query,
        entity_filter=entity_filter,
        planner_mode="team_llm_planner",
    )

    assert [call.tool_name for call in filtered] == [
        "get_team_summary",
        "get_team_rank",
    ]


def test_soft_filter_llm_tool_calls_prioritizes_player_stats_for_player_planner() -> (
    None
):
    agent = _build_agent()
    query = "김현수 통산 분석해줘"
    entity_filter = extract_entities_from_query(query)

    filtered = agent._soft_filter_llm_tool_calls(
        [
            ToolCall(
                tool_name="get_team_summary",
                parameters={"team_name": "LG", "year": 2025},
            ),
            ToolCall(
                tool_name="get_player_stats",
                parameters={
                    "player_name": "김현수",
                    "year": 2025,
                    "position": "both",
                },
            ),
            ToolCall(
                tool_name="get_career_stats",
                parameters={"player_name": "김현수", "position": "both"},
            ),
        ],
        query=query,
        entity_filter=entity_filter,
        planner_mode="player_llm_planner",
    )

    assert [call.tool_name for call in filtered] == [
        "get_career_stats",
        "get_player_stats",
    ]


def test_soft_filter_llm_tool_calls_expands_multi_player_batch_for_player_planner(
    monkeypatch,
) -> None:
    from app.agents import baseball_agent as baseball_agent_module

    # 입력의 2026 이 "올해"일 때만 기준 연도로 치환되므로 시계를 고정한다.
    monkeypatch.setattr(baseball_agent_module, "kst_today", lambda: date(2026, 2, 15))
    agent = _build_agent()
    agent._resolve_reference_year = lambda query, entity_filter: 2025
    query = "김도영, 문보경, 노시환을 묶어서 보면 타석 접근법을 각각 어떤 유형의 타자로 설명할 수 있어?"
    entity_filter = extract_entities_from_query(query)

    filtered = agent._soft_filter_llm_tool_calls(
        [
            {
                "tool_name": "get_player_stats",
                "parameters": {
                    "player_names": ["김도영", "문보경", "노시환"],
                    "year": 2026,
                },
            },
            {
                "tool_name": "get_career_stats",
                "parameters": {
                    "player_names": ["김도영", "문보경", "노시환"],
                },
            },
        ],
        query=query,
        entity_filter=entity_filter,
        planner_mode="player_llm_planner",
    )

    assert [call.tool_name for call in filtered] == [
        "get_player_stats",
        "get_player_stats",
        "get_player_stats",
    ]
    assert [call.parameters["player_name"] for call in filtered] == [
        "김도영",
        "문보경",
        "노시환",
    ]
    assert all(call.parameters["year"] == 2025 for call in filtered)


def test_soft_filter_llm_tool_calls_supplements_missing_multi_player_names(
    monkeypatch,
) -> None:
    from app.agents import baseball_agent as baseball_agent_module

    # 입력의 2026 이 "올해"일 때만 기준 연도로 치환되므로 시계를 고정한다.
    monkeypatch.setattr(baseball_agent_module, "kst_today", lambda: date(2026, 2, 15))
    agent = _build_agent()
    agent._resolve_reference_year = lambda query, entity_filter: 2025
    query = "김도영, 문보경, 노시환을 묶어서 보면 타석 접근법을 각각 어떤 유형의 타자로 설명할 수 있어?"
    entity_filter = extract_entities_from_query(query)

    filtered = agent._soft_filter_llm_tool_calls(
        [
            ToolCall(
                tool_name="get_player_stats",
                parameters={"player_name": "김도영", "year": 2026, "position": "both"},
            ),
            ToolCall(
                tool_name="get_player_stats",
                parameters={"player_name": "문보경", "year": 2026, "position": "both"},
            ),
        ],
        query=query,
        entity_filter=entity_filter,
        planner_mode="player_llm_planner",
    )

    assert [call.tool_name for call in filtered] == [
        "get_player_stats",
        "get_player_stats",
        "get_player_stats",
    ]
    assert [call.parameters["player_name"] for call in filtered] == [
        "김도영",
        "문보경",
        "노시환",
    ]
    assert all(call.parameters["year"] == 2025 for call in filtered)


def test_soft_filter_llm_tool_calls_applies_reference_year_to_missing_player_year() -> (
    None
):
    agent = _build_agent()
    agent._resolve_reference_year = lambda query, entity_filter: 2025
    query = "김현수 분석해줘"
    entity_filter = extract_entities_from_query(query)

    filtered = agent._soft_filter_llm_tool_calls(
        [
            ToolCall(
                tool_name="get_player_stats",
                parameters={"player_name": "김현수", "position": "both"},
            )
        ],
        query=query,
        entity_filter=entity_filter,
        planner_mode="player_llm_planner",
    )

    assert filtered[0].parameters["year"] == 2025


def test_soft_filter_replaces_out_of_range_generated_year_with_explicit_query_year() -> (
    None
):
    agent = _build_agent()
    agent._resolve_reference_year = (
        lambda query, entity_filter: entity_filter.season_year
    )
    query = "2026년 홈런 순위"
    entity_filter = extract_entities_from_query(query)

    filtered = agent._soft_filter_llm_tool_calls(
        [
            ToolCall(
                tool_name="get_leaderboard",
                parameters={
                    "stat_name": "home_runs",
                    "year": 2099,
                    "position": "batting",
                    "limit": 10,
                },
            )
        ],
        query=query,
        entity_filter=entity_filter,
    )

    assert len(filtered) == 1
    assert filtered[0].parameters["year"] == 2026


def test_analyze_query_plan_corrects_out_of_range_llm_tool_year(monkeypatch) -> None:
    _freeze_kst_current_year(monkeypatch)
    agent = _build_agent()
    agent._build_fast_path_plan = lambda *_args, **_kwargs: None
    agent._get_cached_planner_plan = lambda *_args, **_kwargs: None
    agent._store_planner_plan_cache = lambda *_args, **_kwargs: None

    async def _fake_analyze_query_with_llm(query, context):
        del query, context
        return {
            "analysis": "홈런 리더보드 조회",
            "tool_calls": [
                ToolCall(
                    tool_name="get_leaderboard",
                    parameters={
                        "stat_name": "home_runs",
                        "year": 2099,
                        "position": "batting",
                        "limit": 10,
                    },
                )
            ],
            "error": None,
        }

    agent._analyze_query_with_llm = _fake_analyze_query_with_llm

    plan = asyncio.run(agent._analyze_query_and_plan_tools("2026년 홈런 순위"))

    assert len(plan["tool_calls"]) == 1
    assert plan["tool_calls"][0].parameters["year"] == 2026


@pytest.mark.parametrize(
    "query, invalid_year",
    [
        ("2099년 KBO 타율", 2099),
        ("20299년 KBO 타율", 20299),
    ],
)
def test_analyze_query_and_plan_tools_clarifies_invalid_explicit_season_year(
    query: str, invalid_year: int
) -> None:
    agent = _build_agent()

    plan = asyncio.run(agent._analyze_query_and_plan_tools(query))

    assert plan["tool_calls"] == []
    assert plan["verified"] is False
    assert str(invalid_year) in plan["direct_answer"]


def test_planner_rejects_unsupported_year_even_when_another_year_is_valid() -> None:
    agent = _build_agent()

    plan = asyncio.run(
        agent._analyze_query_and_plan_tools("2024년과 2099년 KBO 타율 비교")
    )

    assert plan["tool_calls"] == []
    assert "2099" in plan["direct_answer"]


def test_planner_rejects_unsupported_year_regardless_of_year_order() -> None:
    agent = _build_agent()

    plan = asyncio.run(
        agent._analyze_query_and_plan_tools("2099년과 2024년 KBO 타율 비교")
    )

    assert plan["tool_calls"] == []
    assert "2099" in plan["direct_answer"]


def test_planner_rejects_unsupported_year_in_punctuation_delimited_range() -> None:
    agent = _build_agent()

    plan = asyncio.run(agent._analyze_query_and_plan_tools("2099~2024년 KBO 타율 비교"))

    assert plan["tool_calls"] == []
    assert "2099" in plan["direct_answer"]


def test_process_query_stream_surfaces_invalid_year_clarification(monkeypatch) -> None:
    from app.ml import intent_router

    monkeypatch.setattr(intent_router, "predict_intent", lambda _query: "unknown")
    agent = _build_agent()
    agent._is_chitchat = lambda _query: False

    async def _collect():
        return [event async for event in agent.process_query_stream("2099년 KBO 타율")]

    events = asyncio.run(_collect())

    assert not any(event["type"] == "tool_start" for event in events)
    assert events[1]["type"] == "answer_chunk"
    assert "2099" in events[1]["content"]
    metadata = events[-1]["data"]
    assert metadata["tool_calls"] == []
    assert metadata["verified"] is False


def test_analyze_query_with_llm_stops_before_planning_invalid_explicit_year() -> None:
    agent = _build_agent()

    plan = asyncio.run(agent._analyze_query_with_llm("1800년 KBO 타율"))

    assert plan["tool_calls"] == []
    assert "1800" in plan["direct_answer"]


def test_analyze_query_and_plan_tools_uses_player_fast_path_for_multi_player_explainer() -> (
    None
):
    agent = _build_agent()
    agent._resolve_chat_intent = lambda query, entity_filter: SimpleNamespace(
        intent=ChatIntent.UNKNOWN
    )
    agent._resolve_reference_year = lambda query, entity_filter: 2025

    llm_calls = {"count": 0}

    async def _fake_llm(query, context):
        llm_calls["count"] += 1
        return {
            "analysis": "llm plan",
            "tool_calls": [],
            "planner_mode": "player_llm_planner",
            "error": None,
        }

    agent._analyze_query_with_llm = _fake_llm

    async def _run():
        return await agent._analyze_query_and_plan_tools(
            "박동원, 양의지, 유강남을 타격형 포수 묶음으로 볼 때 경기 전개 속에서 각자의 가치가 커지는 장면을 풀어줘.",
            {},
        )

    plan = asyncio.run(_run())

    assert llm_calls["count"] == 0
    assert plan["planner_mode"] == "player_fast_path"
    assert [call.tool_name for call in plan["tool_calls"]] == [
        "get_player_stats",
        "get_player_stats",
        "get_player_stats",
    ]
    assert [call.parameters["player_name"] for call in plan["tool_calls"]] == [
        "박동원",
        "양의지",
        "유강남",
    ]
    assert all(call.parameters["year"] == 2025 for call in plan["tool_calls"])


def test_analyze_query_and_plan_tools_uses_player_fast_path_when_ranking_phrase_is_negated() -> (
    None
):
    agent = _build_agent()
    agent._resolve_chat_intent = lambda query, entity_filter: SimpleNamespace(
        intent=ChatIntent.UNKNOWN
    )
    agent._resolve_reference_year = lambda query, entity_filter: 2025

    llm_calls = {"count": 0}

    async def _fake_llm(query, context):
        del query, context
        llm_calls["count"] += 1
        return {
            "analysis": "llm plan",
            "tool_calls": [],
            "planner_mode": "player_llm_planner",
            "error": None,
        }

    agent._analyze_query_with_llm = _fake_llm

    async def _run():
        return await agent._analyze_query_and_plan_tools(
            "김도영, 문보경, 노시환을 묶어서 보면 타석 접근법을 각각 어떤 유형의 타자로 설명할 수 있어? 단순 순위나 랭킹 말고 서사적으로 풀어줘.",
            {},
        )

    plan = asyncio.run(_run())

    assert llm_calls["count"] == 0
    assert plan["planner_mode"] == "player_fast_path"
    assert all(call.parameters["position"] == "batting" for call in plan["tool_calls"])


def test_build_reference_fast_path_plan_skips_player_fast_path_for_multi_player_ranking_query() -> (
    None
):
    agent = _build_agent()
    agent._resolve_chat_intent = lambda query, entity_filter: SimpleNamespace(
        intent=ChatIntent.UNKNOWN
    )
    agent._resolve_reference_year = lambda query, entity_filter: 2025
    query = "김도영, 문보경, 노시환 홈런 순위와 리더보드 판도를 설명해줘"

    plan = agent._build_reference_fast_path_plan(
        query,
        extract_entities_from_query(query),
    )

    assert plan is not None
    assert plan["planner_mode"] != "player_fast_path"


def test_analyze_query_and_plan_tools_uses_cached_llm_plan(monkeypatch) -> None:
    agent = _build_agent()
    agent.chat_planner_cache_ttl_seconds = 30
    agent.chat_planner_cache_max_entries = 16
    agent._build_fast_path_plan = lambda query, entity_filter, context=None: None

    llm_calls = {"count": 0}

    async def _fake_llm(query, context):
        llm_calls["count"] += 1
        return {
            "analysis": "llm plan",
            "tool_calls": [
                ToolCall(
                    tool_name="get_leaderboard",
                    parameters={
                        "stat_name": "ops",
                        "year": 2025,
                        "position": "batting",
                        "limit": 10,
                    },
                )
            ],
            "planner_mode": "default_llm_planner",
            "error": None,
        }

    agent._analyze_query_with_llm = _fake_llm

    async def _run():
        first = await agent._analyze_query_and_plan_tools("김도영 순위 알려줘", {})
        second = await agent._analyze_query_and_plan_tools("김도영 순위 알려줘", {})
        return first, second

    import asyncio

    first_plan, second_plan = asyncio.run(_run())

    assert llm_calls["count"] == 1
    assert first_plan["tool_calls"][0].tool_name == "get_leaderboard"
    assert second_plan["planner_cache_hit"] is True
    assert second_plan["tool_calls"][0].tool_name == "get_leaderboard"


def test_analyze_query_and_plan_tools_keeps_cache_alive_for_completion_stream_gap(
    monkeypatch,
) -> None:
    agent = _build_agent()
    agent.chat_planner_cache_ttl_seconds = 60
    agent.chat_planner_cache_max_entries = 16
    agent._build_fast_path_plan = lambda query, entity_filter, context=None: None

    llm_calls = {"count": 0}
    monotonic_now = {"value": 100.0}

    async def _fake_llm(query, context):
        llm_calls["count"] += 1
        return {
            "analysis": "llm plan",
            "tool_calls": [
                ToolCall(
                    tool_name="get_player_stats",
                    parameters={"player_name": "강민호", "year": 2025},
                )
            ],
            "planner_mode": "player_llm_planner",
            "error": None,
        }

    monkeypatch.setattr(
        "app.agents.baseball_agent.time.monotonic", lambda: monotonic_now["value"]
    )
    agent._analyze_query_with_llm = _fake_llm

    async def _run():
        first = await agent._analyze_query_and_plan_tools(
            "강민호, 양의지, 박동원 비교해줘", {}
        )
        monotonic_now["value"] = 124.0
        second = await agent._analyze_query_and_plan_tools(
            "강민호, 양의지, 박동원 비교해줘", {}
        )
        return first, second

    first_plan, second_plan = asyncio.run(_run())

    assert llm_calls["count"] == 1
    assert first_plan["planner_mode"] == "player_llm_planner"
    assert second_plan["planner_cache_hit"] is True
    assert second_plan["planner_cache_age_ms"] == 24000.0


def test_planner_cache_key_includes_history_signature() -> None:
    agent = _build_agent()

    first_key = agent._build_planner_cache_key(
        "그 팀 흐름은 어때?",
        {"history": [{"role": "user", "content": "LG 팀 분석해줘"}]},
    )
    second_key = agent._build_planner_cache_key(
        "그 팀 흐름은 어때?",
        {"history": [{"role": "user", "content": "KIA 팀 분석해줘"}]},
    )

    assert first_key != second_key
    assert "|context=" in first_key


def test_planner_cache_uses_shorter_ttl_for_history_context(monkeypatch) -> None:
    agent = _build_agent()
    agent.chat_planner_cache_ttl_seconds = 300
    agent.chat_planner_cache_history_ttl_seconds = 10
    agent.chat_planner_cache_max_entries = 16
    agent._build_fast_path_plan = lambda query, entity_filter, context=None: None

    llm_calls = {"count": 0}
    monotonic_now = {"value": 100.0}

    async def _fake_llm(query, context):
        llm_calls["count"] += 1
        return {
            "analysis": "llm plan",
            "tool_calls": [
                ToolCall(
                    tool_name="get_player_stats",
                    parameters={"player_name": "강민호", "year": 2025},
                )
            ],
            "planner_mode": "player_llm_planner",
            "error": None,
        }

    monkeypatch.setattr(
        "app.agents.baseball_agent.time.monotonic", lambda: monotonic_now["value"]
    )
    agent._analyze_query_with_llm = _fake_llm
    history_context = {"history": [{"role": "user", "content": "강민호 분석해줘"}]}

    async def _run():
        first = await agent._analyze_query_and_plan_tools(
            "그 선수 최근 흐름은?", history_context
        )
        monotonic_now["value"] = 115.0
        second = await agent._analyze_query_and_plan_tools(
            "그 선수 최근 흐름은?", history_context
        )
        return first, second

    first_plan, second_plan = asyncio.run(_run())

    assert llm_calls["count"] == 2
    assert first_plan["planner_mode"] == "player_llm_planner"
    assert second_plan.get("planner_cache_hit") is not True


def test_process_query_stream_preserves_attempted_planner_mode_on_analysis_error(
    monkeypatch,
) -> None:
    agent = _build_agent()
    agent._is_chitchat = lambda query: False
    agent._analyze_query_and_plan_tools = lambda query, context: _analysis_error_plan()
    agent._build_known_explainer_answer = lambda *args, **kwargs: None
    agent._build_known_latest_answer = lambda *args, **kwargs: None
    agent._resolve_tool_execution_mode = lambda tool_calls: "none"

    monkeypatch.setattr("app.ml.intent_router.predict_intent", lambda query: "freeform")

    async def _run():
        return [
            event
            async for event in agent.process_query_stream(
                "양의지와 박동원을 비교해줘", {}
            )
        ]

    async def _analysis_error_plan():
        return {
            "analysis": "",
            "tool_calls": [],
            "expected_result": "",
            "error": "질문 분석 오류: provider empty chunk",
            "planner_mode": "player_llm_planner",
        }

    import asyncio

    events = asyncio.run(_run())
    metadata = next(event["data"] for event in events if event["type"] == "metadata")

    assert metadata["planner_mode"] == "player_llm_planner"
    assert metadata["planner_status"] == "analysis_error"
    assert metadata["error"] == "analysis_temporarily_unavailable"


def test_process_query_stream_emits_fast_path_answer_before_metadata_for_stream(
    monkeypatch,
) -> None:
    agent = _build_agent()
    agent._is_chitchat = lambda query: False
    agent.fast_path_fallback_on_empty = False
    agent._generate_visualizations = lambda tool_results: []
    agent._resolve_tool_execution_mode = lambda tool_calls: "sequential"
    agent._build_stats_lookup_followup_tool_call = (
        lambda query, analysis_result, tool_results: None
    )
    agent._build_low_grounding_fallback_plan = (
        lambda query, analysis_result, tool_results: []
    )
    agent._resolve_grounding_mode = (
        lambda intent, analysis_result, tool_results: "structured_kbo"
    )
    agent._source_tier_from_tool_results = (
        lambda tool_results, default_tier=None: default_tier or "database"
    )
    agent._build_answer_sources = lambda tool_results: []
    agent._resolve_as_of_date = lambda tool_results: None
    agent._resolve_perf_model_name = lambda: "test-model"

    async def _fast_path_plan():
        return {
            "analysis": "ok",
            "tool_calls": [],
            "expected_result": "",
            "error": None,
            "planner_mode": "fast_path",
            "intent": "team_analysis",
            "source_tier": "database",
        }

    async def _empty_results():
        return []

    async def _fast_answer(query, tool_results, context):
        del query, tool_results, context
        return {
            "answer": "빠른 응답",
            "verified": True,
            "data_sources": [{"tool": "database", "verified": True}],
            "error": None,
        }

    agent._analyze_query_and_plan_tools = lambda query, context: _fast_path_plan()
    agent._execute_tool_batch_async = lambda tool_calls: _empty_results()
    agent._generate_verified_answer = _fast_answer

    monkeypatch.setattr(
        "app.ml.intent_router.predict_intent", lambda query: "team_analysis"
    )

    async def _run():
        return [
            event
            async for event in agent.process_query_stream(
                "LG 흐름 정리해줘", {"request_mode": "stream"}
            )
        ]

    events = asyncio.run(_run())
    event_types = [event["type"] for event in events]

    assert event_types.index("answer_chunk") < event_types.index("metadata")


def test_process_query_stream_preserves_metadata_before_answer_for_completion_fast_path(
    monkeypatch,
) -> None:
    agent = _build_agent()
    agent._is_chitchat = lambda query: False
    agent.fast_path_fallback_on_empty = False
    agent._generate_visualizations = lambda tool_results: []
    agent._resolve_tool_execution_mode = lambda tool_calls: "sequential"
    agent._build_stats_lookup_followup_tool_call = (
        lambda query, analysis_result, tool_results: None
    )
    agent._build_low_grounding_fallback_plan = (
        lambda query, analysis_result, tool_results: []
    )
    agent._resolve_grounding_mode = (
        lambda intent, analysis_result, tool_results: "structured_kbo"
    )
    agent._source_tier_from_tool_results = (
        lambda tool_results, default_tier=None: default_tier or "database"
    )
    agent._build_answer_sources = lambda tool_results: []
    agent._resolve_as_of_date = lambda tool_results: None
    agent._resolve_perf_model_name = lambda: "test-model"

    async def _fast_path_plan():
        return {
            "analysis": "ok",
            "tool_calls": [],
            "expected_result": "",
            "error": None,
            "planner_mode": "fast_path",
            "intent": "team_analysis",
            "source_tier": "database",
        }

    async def _empty_results():
        return []

    async def _fast_answer(query, tool_results, context):
        del query, tool_results, context
        return {
            "answer": "빠른 응답",
            "verified": True,
            "data_sources": [{"tool": "database", "verified": True}],
            "error": None,
        }

    agent._analyze_query_and_plan_tools = lambda query, context: _fast_path_plan()
    agent._execute_tool_batch_async = lambda tool_calls: _empty_results()
    agent._generate_verified_answer = _fast_answer

    monkeypatch.setattr(
        "app.ml.intent_router.predict_intent", lambda query: "team_analysis"
    )

    async def _run():
        return [
            event
            async for event in agent.process_query_stream(
                "LG 흐름 정리해줘", {"request_mode": "completion"}
            )
        ]

    events = asyncio.run(_run())
    event_types = [event["type"] for event in events]

    assert event_types.index("metadata") < event_types.index("answer_chunk")


def test_process_query_stream_emits_player_fast_path_answer_before_metadata_for_stream(
    monkeypatch,
) -> None:
    agent = _build_agent()
    agent._is_chitchat = lambda query: False
    agent.fast_path_fallback_on_empty = False
    agent._generate_visualizations = lambda tool_results: []
    agent._resolve_tool_execution_mode = lambda tool_calls: "sequential"
    agent._build_stats_lookup_followup_tool_call = (
        lambda query, analysis_result, tool_results: None
    )
    agent._build_low_grounding_fallback_plan = (
        lambda query, analysis_result, tool_results: []
    )
    agent._resolve_grounding_mode = (
        lambda intent, analysis_result, tool_results: "structured_kbo"
    )
    agent._source_tier_from_tool_results = (
        lambda tool_results, default_tier=None: default_tier or "database"
    )
    agent._build_answer_sources = lambda tool_results: []
    agent._resolve_as_of_date = lambda tool_results: None
    agent._resolve_perf_model_name = lambda: "test-model"

    async def _player_fast_path_plan():
        return {
            "analysis": "ok",
            "tool_calls": [],
            "expected_result": "",
            "error": None,
            "planner_mode": "player_fast_path",
            "intent": "freeform",
            "source_tier": "database",
            "grounding_mode": "structured_kbo",
        }

    async def _empty_results():
        return []

    async def _fast_answer(query, tool_results, context):
        del query, tool_results, context
        return {
            "answer": "빠른 선수 응답",
            "verified": True,
            "data_sources": [{"tool": "database", "verified": True}],
            "error": None,
        }

    agent._analyze_query_and_plan_tools = (
        lambda query, context: _player_fast_path_plan()
    )
    agent._execute_tool_batch_async = lambda tool_calls: _empty_results()
    agent._generate_verified_answer = _fast_answer

    monkeypatch.setattr("app.ml.intent_router.predict_intent", lambda query: "freeform")

    async def _run():
        return [
            event
            async for event in agent.process_query_stream(
                "박동원, 양의지, 유강남 해석해줘",
                {"request_mode": "stream"},
            )
        ]

    events = asyncio.run(_run())
    event_types = [event["type"] for event in events]

    assert event_types.index("answer_chunk") < event_types.index("metadata")


def test_resolve_llm_planner_max_tokens_caps_compact_player_and_team_modes() -> None:
    agent = _build_agent()

    assert agent._resolve_llm_planner_max_tokens("player_llm_planner") == 128
    assert agent._resolve_llm_planner_max_tokens("team_llm_planner") == 128
    assert agent._resolve_llm_planner_max_tokens("default_llm_planner") == 350


def test_resolve_llm_planner_timeout_seconds_caps_compact_player_and_team_modes() -> (
    None
):
    agent = _build_agent()

    assert agent._resolve_llm_planner_timeout_seconds("player_llm_planner") == 24.0
    assert agent._resolve_llm_planner_timeout_seconds("team_llm_planner") == 24.0
    assert agent._resolve_llm_planner_timeout_seconds("default_llm_planner") == 30.0


def test_resolve_tool_execution_mode_forces_sequential_for_db_backed_batches() -> None:
    agent = _build_agent()

    assert (
        agent._resolve_tool_execution_mode(
            [
                ToolCall("get_player_stats", {"player_name": "김현수", "year": 2025}),
                ToolCall("get_career_stats", {"player_name": "김현수"}),
            ]
        )
        == "sequential"
    )
    assert (
        agent._resolve_tool_execution_mode(
            [
                ToolCall("get_current_datetime", {}),
                ToolCall("get_baseball_season_info", {}),
            ]
        )
        == "parallel"
    )


def test_resolve_tool_execution_mode_returns_mixed_for_split_batches() -> None:
    agent = _build_agent()

    assert (
        agent._resolve_tool_execution_mode(
            [
                ToolCall("get_current_datetime", {}),
                ToolCall("get_player_stats", {"player_name": "김현수", "year": 2025}),
            ]
        )
        == "mixed"
    )


def test_resolve_tool_execution_mode_falls_back_to_sequential_when_split_disabled() -> (
    None
):
    agent = _build_agent()
    agent.chat_tool_parallel_split_batch_enabled = False

    assert (
        agent._resolve_tool_execution_mode(
            [
                ToolCall("get_current_datetime", {}),
                ToolCall("get_player_stats", {"player_name": "김현수", "year": 2025}),
            ]
        )
        == "sequential"
    )


def test_execute_tool_batch_async_mixed_mode_preserves_original_order() -> None:
    agent = _build_agent()
    agent.tool_caller = SimpleNamespace()

    async def _serial_execute(tool_call: ToolCall) -> ToolResult:
        return ToolResult(
            success=True,
            data={"tool": tool_call.tool_name, "mode": "serial"},
            message="ok",
        )

    async def _parallel_execute(tool_calls, max_concurrency=None):
        del max_concurrency
        return [
            ToolResult(
                success=True,
                data={"tool": tool_call.tool_name, "mode": "parallel"},
                message="ok",
            )
            for tool_call in tool_calls
        ]

    agent._execute_tool_call_async = AsyncMock(side_effect=_serial_execute)
    agent.tool_caller.execute_multiple_tools_parallel = _parallel_execute

    results = asyncio.run(
        agent._execute_tool_batch_async(
            [
                ToolCall("get_current_datetime", {}),
                ToolCall("get_player_stats", {"player_name": "김현수", "year": 2025}),
                ToolCall("get_baseball_season_info", {}),
            ]
        )
    )

    assert [result.data["tool"] for result in results] == [
        "get_current_datetime",
        "get_player_stats",
        "get_baseball_season_info",
    ]
    assert [result.data["mode"] for result in results] == [
        "parallel",
        "serial",
        "parallel",
    ]
    assert agent._execute_tool_call_async.await_count == 1


def test_execute_tool_batch_async_uses_batched_player_stats_lookup() -> None:
    agent = _build_agent()
    agent.db_query_tool = SimpleNamespace(
        get_player_season_stats_batch=AsyncMock(
            side_effect=lambda player_names, year, position: [
                {
                    "requested_player_name": "안현민",
                    "player_name": "안현민",
                    "resolved_player_name": "안현민",
                    "year": year,
                    "batting_stats": {
                        "player_name": "안현민",
                        "team_name": "KT",
                        "obp": 0.392,
                        "slg": 0.522,
                        "home_runs": 16,
                    },
                    "pitching_stats": None,
                    "found": True,
                    "error": None,
                    "batch_lookup": True,
                },
                {
                    "requested_player_name": "윤도현",
                    "player_name": "윤도현",
                    "resolved_player_name": "윤도현",
                    "year": year,
                    "batting_stats": {
                        "player_name": "윤도현",
                        "team_name": "KIA",
                        "obp": 0.355,
                        "slg": 0.441,
                        "home_runs": 8,
                    },
                    "pitching_stats": None,
                    "found": True,
                    "error": None,
                    "batch_lookup": True,
                },
                {
                    "requested_player_name": "김도영",
                    "player_name": "김도영",
                    "resolved_player_name": None,
                    "year": year,
                    "batting_stats": None,
                    "pitching_stats": None,
                    "found": False,
                    "error": None,
                    "batch_lookup": True,
                },
            ]
        )
    )
    agent._execute_tool_call_async = AsyncMock(
        side_effect=AssertionError("individual tool execution should not run")
    )

    results = asyncio.run(
        agent._execute_tool_batch_async(
            [
                ToolCall(
                    "get_player_stats",
                    {"player_name": "안현민", "year": 2025, "position": "batting"},
                ),
                ToolCall(
                    "get_player_stats",
                    {"player_name": "윤도현", "year": 2025, "position": "batting"},
                ),
                ToolCall(
                    "get_player_stats",
                    {"player_name": "김도영", "year": 2025, "position": "batting"},
                ),
            ]
        )
    )

    assert [result.success for result in results] == [True, True, True]
    assert results[0].data["resolved_player_name"] == "안현민"
    assert results[1].data["resolved_player_name"] == "윤도현"
    assert results[2].data["found"] is False
    assert "찾을 수 없습니다" in results[2].message


def test_batched_player_lookup_does_not_log_exception_text(caplog) -> None:
    agent = _build_agent()
    marker = "SYNTHETIC-PRIVATE-BATCH-ERROR-6d20"
    batch_lookup = AsyncMock(side_effect=RuntimeError(marker))
    agent.db_query_tool = SimpleNamespace(get_player_season_stats_batch=batch_lookup)
    caplog.set_level(logging.WARNING, logger="app.agents.baseball_agent")
    tool_calls = [
        ToolCall(
            "get_player_stats",
            {"player_name": "SYNTHETIC_PLAYER_A", "year": 2025, "position": "batting"},
        ),
        ToolCall(
            "get_player_stats",
            {"player_name": "SYNTHETIC_PLAYER_B", "year": 2025, "position": "batting"},
        ),
    ]

    results = asyncio.run(
        agent._execute_batched_player_stats_tool_calls_async(tool_calls)
    )

    assert results is None
    batch_lookup.assert_awaited_once()
    assert marker not in caplog.text
    assert "error_type=RuntimeError" in caplog.text


def test_build_player_fast_path_tool_calls_infers_pitching_from_query() -> None:
    agent = _build_agent()

    tool_calls = agent._build_player_fast_path_tool_calls(
        "문동주, 김택연, 곽빈을 강한 구위 축으로 묶었을 때 어떤 하위 유형으로 나뉘는지 설명해줘.",
        ["문동주", "김택연", "곽빈"],
        2025,
        SimpleNamespace(position_type=None),
    )

    assert [call.parameters["position"] for call in tool_calls] == [
        "pitching",
        "pitching",
        "pitching",
    ]


def test_build_structured_deterministic_answer_for_multi_player_batter_narrative() -> (
    None
):
    agent = _build_agent()

    answer = agent._build_structured_deterministic_answer(
        "안현민, 윤도현, 김도영처럼 젊은 타자를 볼 때 표본이 적어도 먼저 읽어야 할 성장 신호의 순서를 설명해줘.",
        [
            ToolResult(
                success=True,
                data={
                    "requested_player_name": "안현민",
                    "player_name": "안현민",
                    "resolved_player_name": "안현민",
                    "year": 2025,
                    "batting_stats": {
                        "player_name": "안현민",
                        "team_name": "KT",
                        "plate_appearances": 210,
                        "avg": 0.311,
                        "obp": 0.392,
                        "slg": 0.551,
                        "ops": 0.943,
                        "home_runs": 13,
                        "doubles": 12,
                        "walks": 24,
                        "strikeouts": 39,
                    },
                    "pitching_stats": None,
                    "found": True,
                    "error": None,
                    "batch_lookup": True,
                },
                message="ok",
            ),
            ToolResult(
                success=True,
                data={
                    "requested_player_name": "윤도현",
                    "player_name": "윤도현",
                    "resolved_player_name": "윤도현",
                    "year": 2025,
                    "batting_stats": {
                        "player_name": "윤도현",
                        "team_name": "KIA",
                        "plate_appearances": 188,
                        "avg": 0.287,
                        "obp": 0.349,
                        "slg": 0.448,
                        "ops": 0.797,
                        "home_runs": 7,
                        "doubles": 14,
                        "walks": 18,
                        "strikeouts": 41,
                    },
                    "pitching_stats": None,
                    "found": True,
                    "error": None,
                    "batch_lookup": True,
                },
                message="ok",
            ),
            ToolResult(
                success=True,
                data={
                    "requested_player_name": "김도영",
                    "player_name": "김도영",
                    "resolved_player_name": "김도영",
                    "year": 2025,
                    "batting_stats": {
                        "player_name": "김도영",
                        "team_name": "KIA",
                        "plate_appearances": 240,
                        "avg": 0.334,
                        "obp": 0.409,
                        "slg": 0.603,
                        "ops": 1.012,
                        "home_runs": 18,
                        "doubles": 16,
                        "walks": 30,
                        "strikeouts": 35,
                    },
                    "pitching_stats": None,
                    "found": True,
                    "error": None,
                    "batch_lookup": True,
                },
                message="ok",
            ),
        ],
    )

    assert answer is not None
    assert "타석 접근 안정감" in answer
    assert "안현민" in answer
    assert "윤도현" in answer
    assert "김도영" in answer
    assert "출처: DB 조회 결과" in answer


def test_build_chat_reference_answer_for_multi_player_pitcher_narrative_mentions_missing_player() -> (
    None
):
    agent = _build_agent()

    answer = agent._build_chat_reference_answer(
        "문동주, 김택연, 곽빈을 강한 구위 축으로 묶었을 때 파워형 투수 안에서도 어떤 하위 유형으로 나눠볼 수 있어?",
        [
            ToolResult(
                success=True,
                data={
                    "requested_player_name": "문동주",
                    "player_name": "문동주",
                    "resolved_player_name": "문동주",
                    "year": 2025,
                    "batting_stats": None,
                    "pitching_stats": {
                        "player_name": "문동주",
                        "team_name": "한화",
                        "games_started": 18,
                        "innings_pitched": 112.2,
                        "strikeouts": 128,
                        "era": 3.41,
                        "whip": 1.18,
                    },
                    "found": True,
                    "error": None,
                    "batch_lookup": True,
                },
                message="ok",
            ),
            ToolResult(
                success=True,
                data={
                    "requested_player_name": "김택연",
                    "player_name": "김택연",
                    "resolved_player_name": "김택연",
                    "year": 2025,
                    "batting_stats": None,
                    "pitching_stats": {
                        "player_name": "김택연",
                        "team_name": "두산",
                        "games_started": 0,
                        "innings_pitched": 58.1,
                        "strikeouts": 76,
                        "saves": 12,
                        "holds": 10,
                        "era": 2.91,
                        "whip": 1.05,
                    },
                    "found": True,
                    "error": None,
                    "batch_lookup": True,
                },
                message="ok",
            ),
            ToolResult(
                success=True,
                data={
                    "requested_player_name": "곽빈",
                    "player_name": "곽빈",
                    "resolved_player_name": None,
                    "year": 2025,
                    "batting_stats": None,
                    "pitching_stats": None,
                    "found": False,
                    "error": None,
                    "batch_lookup": True,
                },
                message="miss",
            ),
        ],
    )

    assert answer is not None
    assert "문동주" in answer
    assert "김택연" in answer
    assert "곽빈" in answer
    assert "제외" in answer or "빠진 선수" in answer


def test_build_structured_deterministic_answer_returns_none_when_multi_player_usable_count_is_low() -> (
    None
):
    agent = _build_agent()

    answer = agent._build_structured_deterministic_answer(
        "안현민, 윤도현, 김도영처럼 젊은 타자를 볼 때 성장 신호 순서를 설명해줘",
        [
            ToolResult(
                success=True,
                data={
                    "requested_player_name": "안현민",
                    "player_name": "안현민",
                    "resolved_player_name": "안현민",
                    "year": 2025,
                    "batting_stats": {
                        "player_name": "안현민",
                        "team_name": "KT",
                        "obp": 0.392,
                        "slg": 0.522,
                        "home_runs": 16,
                    },
                    "pitching_stats": None,
                    "found": True,
                    "error": None,
                    "batch_lookup": True,
                },
                message="ok",
            ),
            ToolResult(
                success=True,
                data={
                    "requested_player_name": "윤도현",
                    "player_name": "윤도현",
                    "resolved_player_name": None,
                    "year": 2025,
                    "batting_stats": None,
                    "pitching_stats": None,
                    "found": False,
                    "error": None,
                    "batch_lookup": True,
                },
                message="miss",
            ),
        ],
    )

    assert answer is None


def test_analyze_query_with_llm_uses_compact_player_planner_token_cap() -> None:
    agent = _build_agent()
    captured = {}

    async def _fake_llm(messages, max_tokens=None):
        captured["prompt"] = messages[0]["content"]
        captured["max_tokens"] = max_tokens
        yield '{"analysis":"짧게","tool_calls":[],"expected_result":"짧게"}'

    agent.llm_generator = _fake_llm

    async def _run():
        return await agent._analyze_query_with_llm("김현수 분석해줘", {})

    import asyncio

    result = asyncio.run(_run())

    assert result["planner_mode"] == "player_llm_planner"
    assert captured["max_tokens"] == 128
    assert "JSON 한 줄만 출력한다." in captured["prompt"]


def test_analyze_query_with_llm_returns_analysis_error_on_planner_timeout() -> None:
    agent = _build_agent()
    agent.chat_planner_timeout_seconds = 0.01
    agent.chat_compact_planner_timeout_seconds = 0.01

    async def _slow_llm(messages, max_tokens=None):
        del messages, max_tokens
        import asyncio

        await asyncio.sleep(0.2)
        yield '{"analysis":"짧게","tool_calls":[],"expected_result":"짧게"}'

    agent.llm_generator = _slow_llm

    async def _run():
        return await agent._analyze_query_with_llm("김현수 분석해줘", {})

    import asyncio

    result = asyncio.run(_run())

    assert result["planner_mode"] == "player_llm_planner"
    assert result["tool_calls"] == []
    assert result["error"] == "질문 분석 오류: planner timeout"


def test_process_query_stream_retries_once_on_answer_prefetch_error_for_completion(
    monkeypatch,
) -> None:
    agent = _build_agent()
    agent._is_chitchat = lambda query: False
    agent._generate_visualizations = lambda tool_results: []
    agent._execute_tool_batch_async = lambda tool_calls: _empty_results()
    agent._resolve_tool_execution_mode = lambda tool_calls: "none"
    agent._analyze_query_and_plan_tools = lambda query, context: _basic_plan()

    attempt_counter = {"count": 0}

    async def _broken_answer():
        raise RuntimeError("provider empty chunk")
        yield ""

    async def _good_answer():
        yield "정상 복구 답변"

    async def _fake_generate_verified_answer(query, tool_results, context):
        del query, tool_results, context
        attempt_counter["count"] += 1
        if attempt_counter["count"] == 1:
            return {
                "answer": _broken_answer(),
                "verified": False,
                "data_sources": [],
                "error": None,
            }
        return {
            "answer": _good_answer(),
            "verified": True,
            "data_sources": [{"tool": "database", "verified": True}],
            "error": None,
        }

    async def _basic_plan():
        return {
            "analysis": "ok",
            "tool_calls": [],
            "expected_result": "",
            "error": None,
            "planner_mode": "default_llm_planner",
        }

    async def _empty_results():
        return []

    agent._generate_verified_answer = _fake_generate_verified_answer
    monkeypatch.setattr("app.ml.intent_router.predict_intent", lambda query: "freeform")

    async def _run():
        return [
            event
            async for event in agent.process_query_stream(
                "김현수 분석해줘", {"request_mode": "completion"}
            )
        ]

    import asyncio

    events = asyncio.run(_run())
    metadata = next(event["data"] for event in events if event["type"] == "metadata")
    answer_chunks = [
        event["content"] for event in events if event["type"] == "answer_chunk"
    ]

    assert answer_chunks == ["정상 복구 답변"]
    assert metadata["error"] is None
    assert metadata["fallback_answer_used"] is False
    assert metadata["perf"]["answer_retry_count"] == 1


def test_process_query_stream_recovers_with_deterministic_answer_on_prefetch_error(
    monkeypatch,
) -> None:
    agent = _build_agent()
    agent._is_chitchat = lambda query: False
    agent.chat_first_token_retry_max_attempts = 0
    agent._generate_visualizations = lambda tool_results: []
    agent._resolve_tool_execution_mode = lambda tool_calls: "sequential"
    agent._analyze_query_and_plan_tools = lambda query, context: _player_plan()
    agent._execute_tool_batch_async = lambda tool_calls: _player_results()

    async def _broken_answer():
        raise RuntimeError("provider empty chunk")
        yield ""

    async def _fake_generate_verified_answer(query, tool_results, context):
        del query, tool_results, context
        return {
            "answer": _broken_answer(),
            "verified": False,
            "data_sources": [{"tool": "database", "verified": True}],
            "error": None,
        }

    async def _player_plan():
        return {
            "analysis": "ok",
            "tool_calls": [
                ToolCall(
                    "get_player_stats",
                    {"player_name": "김현수", "year": 2025, "position": "both"},
                )
            ],
            "expected_result": "",
            "error": None,
            "planner_mode": "player_llm_planner",
        }

    async def _player_results():
        return [
            ToolResult(
                success=True,
                data={
                    "player_name": "김현수",
                    "year": 2025,
                    "batting_stats": {
                        "player_name": "김현수",
                        "team_name": "LG",
                        "avg": 0.321,
                        "ops": 0.912,
                        "home_runs": 22,
                        "rbi": 88,
                    },
                    "pitching_stats": None,
                    "found": True,
                },
                message="2025년 김현수 선수 통계를 성공적으로 조회했습니다.",
            )
        ]

    agent._generate_verified_answer = _fake_generate_verified_answer
    monkeypatch.setattr("app.ml.intent_router.predict_intent", lambda query: "freeform")

    async def _run():
        return [
            event
            async for event in agent.process_query_stream(
                "김현수 분석해줘", {"request_mode": "completion"}
            )
        ]

    import asyncio

    events = asyncio.run(_run())
    metadata = next(event["data"] for event in events if event["type"] == "metadata")
    answer_chunks = [
        event["content"] for event in events if event["type"] == "answer_chunk"
    ]

    assert metadata["error"] is None
    assert metadata["fallback_answer_used"] is True
    assert metadata["fallback_reason"] == "answer_generation_recovery"
    assert metadata["verified"] is True
    assert "김현수" in "".join(answer_chunks)


def test_process_query_stream_propagates_terminal_answer_iterator_error(
    monkeypatch,
) -> None:
    agent = _build_agent()
    agent._is_chitchat = lambda query: False
    agent._generate_visualizations = lambda tool_results: []
    agent._execute_tool_batch_async = lambda tool_calls: _empty_results()
    agent._resolve_tool_execution_mode = lambda tool_calls: "none"
    agent._analyze_query_and_plan_tools = lambda query, context: _basic_plan()

    async def _terminally_broken_answer():
        yield "partial"
        raise RuntimeError("terminal answer failure")

    async def _fake_generate_verified_answer(query, tool_results, context):
        del query, tool_results, context
        return {
            "answer": _terminally_broken_answer(),
            "verified": True,
            "data_sources": [],
            "error": None,
        }

    async def _basic_plan():
        return {
            "analysis": "ok",
            "tool_calls": [],
            "expected_result": "",
            "error": None,
            "planner_mode": "default_llm_planner",
        }

    async def _empty_results():
        return []

    agent._generate_verified_answer = _fake_generate_verified_answer
    monkeypatch.setattr("app.ml.intent_router.predict_intent", lambda query: "freeform")

    async def _run():
        events = []
        with pytest.raises(RuntimeError, match="terminal answer failure"):
            async for event in agent.process_query_stream(
                "김현수 분석해줘", {"request_mode": "completion"}
            ):
                events.append(event)
        return events

    import asyncio

    events = asyncio.run(_run())

    assert any(event["type"] == "metadata" for event in events)
    assert [
        event["content"] for event in events if event["type"] == "answer_chunk"
    ] == ["partial"]


@pytest.mark.parametrize(
    ("query", "expected_date"),
    [
        ("그저께 경기 일정", "2026-12-29"),
        ("내일 경기 일정", "2027-01-01"),
        ("모레 경기 일정", "2027-01-02"),
        ("내일 모레 경기 일정", "2027-01-02"),
        ("내일모레 경기 일정", "2027-01-02"),
    ],
)
def test_chat_intent_router_relative_schedule_dates_use_kst_boundaries(
    query: str, expected_date: str
) -> None:
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from app.agents.chat_intent_router import ChatIntentRouter
    from app.core.entity_extractor import EntityFilter

    now = datetime(2026, 12, 31, 12, 0, tzinfo=ZoneInfo("Asia/Seoul"))
    router = ChatIntentRouter(
        resolve_reference_year=lambda _query, _entity_filter: now.year,
        detect_team_alias=lambda _query: None,
        resolve_award_query_type=lambda _query, _entity_filter: None,
        build_team_tool_calls=lambda *_args: [],
        fast_path_enabled=True,
        fast_path_scope="team",
    )
    router._now = lambda: now

    decision = router.resolve(query, EntityFilter())

    assert decision.intent is ChatIntent.SCHEDULE_LOOKUP
    assert len(decision.tool_calls) == 1
    assert decision.tool_calls[0].tool_name == "get_games_by_date"
    assert decision.tool_calls[0].parameters == {"date": expected_date}


def test_home_win_rate_query_routes_to_internal_team_leaderboard() -> None:
    from app.agents.chat_intent_router import ChatIntentRouter
    from app.core.entity_extractor import extract_entities_from_query

    query = "홈경기 승률 알려줘"
    router = ChatIntentRouter(
        resolve_reference_year=lambda _query, entity_filter: (
            entity_filter.season_year or 2026
        ),
        detect_team_alias=lambda _query: None,
        resolve_award_query_type=lambda _query, _entity_filter: None,
        build_team_tool_calls=lambda *_args: [],
        fast_path_enabled=True,
        fast_path_scope="team",
    )

    decision = router.resolve(query, extract_entities_from_query(query))

    assert decision.intent is ChatIntent.LEADERBOARD_LOOKUP
    assert decision.planner_mode == "fast_path"
    assert len(decision.tool_calls) == 1
    assert decision.tool_calls[0].tool_name == "get_leaderboard"
    assert decision.tool_calls[0].parameters == {
        "stat_name": "home_win_rate",
        "year": 2026,
        "position": "batting",
        "limit": 5,
    }


@pytest.mark.parametrize(
    "planner_response",
    [
        "{invalid",
        "팀 순위표는 다음과 같습니다.",
        "[]",
        '{"tool_calls":"invalid"}',
    ],
)
def test_all_team_standings_bypass_planner_and_use_internal_tool(
    planner_response: str,
) -> None:
    agent = _build_agent()
    query = "2025년 KBO 전체 팀 순위"
    agent._build_fast_path_plan = lambda *_args, **_kwargs: None
    agent._get_cached_planner_plan = lambda *_args, **_kwargs: None
    agent._store_planner_plan_cache = lambda *_args, **_kwargs: None
    planner_call_count = 0

    async def _malformed_planner_response(*_args, **_kwargs):
        nonlocal planner_call_count
        planner_call_count += 1
        yield planner_response

    agent._call_llm_stream = _malformed_planner_response

    plan = asyncio.run(agent._analyze_query_and_plan_tools(query))

    assert len(plan["tool_calls"]) == 1
    assert plan["tool_calls"][0].tool_name == "get_team_standings"
    assert plan["tool_calls"][0].parameters == {"year": 2025}
    assert planner_call_count == 0


def test_entity_extraction_does_not_log_query_or_extracted_values(
    monkeypatch, caplog
) -> None:
    marker = "SYNTHETIC-PRIVATE-ENTITY-3f5a"
    monkeypatch.setattr(
        "app.core.entity_extractor.extract_player_name", lambda _query: marker
    )

    with caplog.at_level(logging.INFO, logger="app.core.entity_extractor"):
        extract_entities_from_query(marker)

    assert marker not in caplog.text
    assert "Extracted entity fields" in caplog.text


def test_fuzzy_player_match_does_not_log_candidate_names(monkeypatch, caplog) -> None:
    marker = "SYNTHETIC-PRIVATE-PLAYER-4f69"
    candidate = f"{marker}-candidate"
    monkeypatch.setattr(
        "app.core.entity_extractor.extract_player_name", lambda _query: marker
    )
    monkeypatch.setattr(
        "app.core.entity_extractor.find_similar_player_names",
        lambda *_args, **_kwargs: [(candidate, 0.95)],
    )

    with caplog.at_level(logging.INFO, logger="app.core.entity_extractor"):
        result = extract_player_name_with_fuzzy_matching(marker, [candidate])

    assert result == candidate
    assert marker not in caplog.text
    assert candidate not in caplog.text
    assert "similarity: 0.950" not in caplog.text


@pytest.mark.asyncio
async def test_planner_does_not_log_query_or_malformed_provider_response(
    caplog,
) -> None:
    marker = "SYNTHETIC-PRIVATE-PLANNER-39c4"
    runtime = BaseballAgentRuntime(
        llm_generator=object(),
        settings=get_settings(),
        tool_definitions=(),
        tool_description_text="",
    )
    agent = runtime.shared_agent
    raw_response = f'{{"analysis":"{marker}'

    async def fake_stream(*_args, **_kwargs):
        yield raw_response

    agent._call_llm_stream = fake_stream

    with caplog.at_level(logging.INFO, logger="app.agents.baseball_agent"):
        await agent._analyze_query_with_llm(marker)

    assert marker not in caplog.text
    assert "Raw LLM response" not in caplog.text
    assert "response_chars" in caplog.text


@pytest.mark.asyncio
async def test_agent_stream_entry_does_not_log_query_text(caplog) -> None:
    marker = "SYNTHETIC-PRIVATE-STREAM-53ad"
    runtime = BaseballAgentRuntime(
        llm_generator=object(),
        settings=get_settings(),
        tool_definitions=(),
        tool_description_text="",
    )
    agent = runtime.shared_agent
    agent._is_chitchat = lambda _query: True
    agent._get_chitchat_response = lambda _query: "synthetic response"

    with caplog.at_level(logging.INFO, logger="app.agents.baseball_agent"):
        events = [event async for event in agent.process_query_stream(marker)]

    assert len(events) == 2
    assert marker not in caplog.text
