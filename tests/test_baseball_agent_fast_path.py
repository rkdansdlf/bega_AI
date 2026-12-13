from app.agents.baseball_agent import BaseballStatisticsAgent
import asyncio
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo
from app.agents.chat_intent_router import ChatIntent, ChatIntentRouter, IntentDecision
from app.agents.tool_caller import ToolCall, ToolResult
from app.core.entity_extractor import extract_entities_from_query, extract_player_names
from app.tools.database_query import DatabaseQueryTool
from app.tools.game_query import GameQueryTool


def _build_agent_for_fast_path(
    *, fast_path_scope: str = "all"
) -> BaseballStatisticsAgent:
    agent = BaseballStatisticsAgent.__new__(BaseballStatisticsAgent)
    agent._resolve_award_query_type = lambda query, entity_filter: None
    agent._detect_team_alias_from_query = lambda query: (
        "LG" if "LG" in query else ("KT" if "KT" in query else None)
    )
    agent.fast_path_tool_cap = 2
    agent._team_name_cache = {}
    agent._convert_team_id_to_name = lambda team_id: team_id
    agent.chat_intent_router = ChatIntentRouter(
        resolve_reference_year=agent._resolve_reference_year,
        detect_team_alias=agent._detect_team_alias_from_query,
        resolve_award_query_type=agent._resolve_award_query_type,
        build_team_tool_calls=lambda query, team_name, season_year: [],
        fast_path_enabled=True,
        fast_path_scope=fast_path_scope,
    )
    return agent


def test_box_score_query_prefers_sql_fast_path() -> None:
    agent = _build_agent_for_fast_path()
    query = "2025년 5월 1일 경기 박스스코어 알려줘"

    plan = agent._build_reference_fast_path_plan(
        query,
        extract_entities_from_query(query),
    )

    assert plan is not None
    assert plan["tool_calls"][0].tool_name == "get_game_box_score"
    assert plan["tool_calls"][0].parameters == {"date": "2025-05-01"}


def test_team_bundle_query_uses_deterministic_bundle_fast_path() -> None:
    agent = _build_agent_for_fast_path(fast_path_scope="team")
    query = "LG 최근 5경기 흐름이랑 불펜 상태 같이 봐줘"

    plan = agent._build_reference_fast_path_plan(
        query,
        extract_entities_from_query(query),
    )

    assert plan is not None
    assert plan["planner_mode"] == "fast_path_bundle"
    assert [call.tool_name for call in plan["tool_calls"]] == [
        "get_team_summary",
        "get_team_advanced_metrics",
        "get_recent_games_by_team",
    ]
    assert plan["tool_calls"][2].parameters["limit"] == 5


def test_schedule_bundle_query_uses_schedule_lineup_box_score_bundle() -> None:
    agent = _build_agent_for_fast_path()
    query = "2025년 5월 1일 LG 경기 일정이랑 라인업, 박스스코어 같이 보여줘"

    plan = agent._build_reference_fast_path_plan(
        query,
        extract_entities_from_query(query),
    )

    assert plan is not None
    assert plan["planner_mode"] == "fast_path_bundle"
    assert [call.tool_name for call in plan["tool_calls"]] == [
        "get_games_by_date",
        "get_game_lineup",
        "get_game_box_score",
    ]


def test_reversed_schedule_range_does_not_route_as_a_valid_range() -> None:
    agent = _build_agent_for_fast_path()
    query = "2026년 8월 2일부터 8월 1일까지 KBO 경기표 보여줘."

    plan = agent._build_reference_fast_path_plan(
        query,
        extract_entities_from_query(query),
    )

    assert plan is not None
    assert plan["tool_calls"] == []
    assert plan["fallback_reason"] == "invalid_schedule_range"
    assert "31일" in plan["direct_answer"]


def test_32_calendar_day_schedule_range_does_not_route_to_get_schedule() -> None:
    agent = _build_agent_for_fast_path()
    query = "2026년 1월 1일부터 2월 1일까지 KBO 경기표 보여줘."

    plan = agent._build_reference_fast_path_plan(
        query,
        extract_entities_from_query(query),
    )

    assert plan is not None
    assert plan["tool_calls"] == []
    assert plan["fallback_reason"] == "invalid_schedule_range"
    assert "31일" in plan["direct_answer"]


def test_invalid_calendar_date_in_schedule_range_does_not_query_one_day() -> None:
    agent = _build_agent_for_fast_path()
    query = "2026년 2월 30일부터 3월 1일까지 KBO 경기표 보여줘."

    plan = agent._build_reference_fast_path_plan(
        query,
        extract_entities_from_query(query),
    )

    assert plan is not None
    assert plan["tool_calls"] == []
    assert plan["fallback_reason"] == "invalid_schedule_range"


def test_invalid_single_calendar_date_does_not_route_to_games_by_date() -> None:
    agent = _build_agent_for_fast_path()
    query = "2026년 2월 30일 KBO 경기 결과 알려줘."

    plan = agent._build_reference_fast_path_plan(
        query,
        extract_entities_from_query(query),
    )

    assert plan is not None
    assert plan["tool_calls"] == []
    assert plan["fallback_reason"] == "invalid_game_date"
    assert "유효한 날짜" in plan["direct_answer"]


def test_noncanonical_iso_date_requests_clarification_before_game_lookup() -> None:
    agent = _build_agent_for_fast_path()
    query = "2026-2-03 KBO 경기 결과 알려줘."

    plan = agent._build_reference_fast_path_plan(
        query,
        extract_entities_from_query(query),
    )

    assert plan is not None
    assert plan["tool_calls"] == []
    assert plan["fallback_reason"] == "invalid_game_date"
    assert "유효한 날짜" in plan["direct_answer"]


def test_noncanonical_iso_schedule_range_is_rejected_before_lookup() -> None:
    agent = _build_agent_for_fast_path()
    query = "2026-2-03부터 2026-02-05까지 KBO 경기표 보여줘."

    plan = agent._build_reference_fast_path_plan(
        query,
        extract_entities_from_query(query),
    )

    assert plan is not None
    assert plan["tool_calls"] == []
    assert plan["fallback_reason"] == "invalid_schedule_range"


def test_31_calendar_day_schedule_range_routes_to_get_schedule() -> None:
    agent = _build_agent_for_fast_path()
    query = "2026년 1월 1일부터 1월 31일까지 KBO 경기표 보여줘."

    plan = agent._build_reference_fast_path_plan(
        query,
        extract_entities_from_query(query),
    )

    assert plan is not None
    assert plan["tool_calls"][0].tool_name == "get_schedule"
    assert plan["tool_calls"][0].parameters["start_date"] == "2026-01-01"
    assert plan["tool_calls"][0].parameters["end_date"] == "2026-01-31"


def test_iso_schedule_range_adjacent_to_korean_particle_routes_correctly() -> None:
    agent = _build_agent_for_fast_path()
    query = "2026-01-01부터 2026-01-31까지 KBO 경기표 보여줘."

    plan = agent._build_reference_fast_path_plan(
        query,
        extract_entities_from_query(query),
    )

    assert plan is not None
    assert plan["tool_calls"][0].tool_name == "get_schedule"
    assert plan["tool_calls"][0].parameters["start_date"] == "2026-01-01"
    assert plan["tool_calls"][0].parameters["end_date"] == "2026-01-31"


def test_relative_schedule_phrases_use_the_correct_day_offset() -> None:
    agent = _build_agent_for_fast_path()
    now = datetime(2026, 9, 20, 12, 0, tzinfo=ZoneInfo("Asia/Seoul"))
    agent.chat_intent_router._now = lambda: now

    for query, expected_date in (
        ("내일 경기 일정 알려줘", "2026-09-21"),
        ("모레 경기 일정 알려줘", "2026-09-22"),
        ("내일 모레 경기 일정 알려줘", "2026-09-22"),
    ):
        plan = agent._build_reference_fast_path_plan(
            query,
            extract_entities_from_query(query),
        )

        assert plan is not None
        assert plan["tool_calls"][0].tool_name == "get_games_by_date"
        assert plan["tool_calls"][0].parameters["date"] == expected_date


def test_reversed_iso_schedule_range_adjacent_to_korean_particle_is_rejected() -> None:
    agent = _build_agent_for_fast_path()
    query = "2026-08-02부터 2026-08-01까지 KBO 경기표 보여줘."

    plan = agent._build_reference_fast_path_plan(
        query,
        extract_entities_from_query(query),
    )

    assert plan is not None
    assert plan["tool_calls"] == []
    assert plan["fallback_reason"] == "invalid_schedule_range"


def test_player_bundle_query_uses_validate_stats_leaderboard_bundle() -> None:
    agent = _build_agent_for_fast_path()
    query = "김도영 2025 홈런 몇 위고 시즌 기록 어때?"

    plan = agent._build_reference_fast_path_plan(
        query,
        extract_entities_from_query(query),
    )

    assert plan is not None
    assert plan["planner_mode"] == "fast_path_bundle"
    assert [call.tool_name for call in plan["tool_calls"]] == [
        "validate_player",
        "get_player_stats",
        "get_leaderboard",
    ]


def test_team_last_game_does_not_infer_competition_from_rank() -> None:
    agent = BaseballStatisticsAgent.__new__(BaseballStatisticsAgent)
    agent._tool_get_team_rank = AsyncMock(
        return_value=ToolResult(success=True, data={"team_rank": 1}, message="rank")
    )
    agent.game_query_tool = SimpleNamespace(
        get_team_last_game_date=AsyncMock(
            return_value={
                "team_id": "LG",
                "year": 2025,
                "last_game_date": "2025-11-02",
                "resolved_league_type": "all",
                "league_type_code": 3,
                "found": True,
                "error": None,
                "game": {
                    "game_id": "synthetic-game-1",
                    "game_date": "2025-11-02",
                    "league_type_code": 3,
                },
            }
        )
    )

    result = asyncio.run(agent._tool_get_team_last_game("LG", 2025))

    agent._tool_get_team_rank.assert_not_awaited()
    agent.game_query_tool.get_team_last_game_date.assert_awaited_once_with(
        "LG", 2025, "all"
    )
    assert result.success is True
    assert result.data["league_type_code"] == 3
    assert result.data["resolved_league_type"] == "all"
    assert result.data["competition_name"] == "대회 코드 3"
    assert "대회 코드 3" in result.message


def test_team_last_game_without_internal_match_requires_manual_data() -> None:
    agent = BaseballStatisticsAgent.__new__(BaseballStatisticsAgent)
    agent.game_query_tool = SimpleNamespace(
        get_team_last_game_date=AsyncMock(
            return_value={
                "team_id": "LG",
                "year": 2025,
                "last_game_date": None,
                "resolved_league_type": "all",
                "found": False,
                "error": None,
                "game": None,
            }
        )
    )

    result = asyncio.run(agent._tool_get_team_last_game("LG", 2025))

    agent.game_query_tool.get_team_last_game_date.assert_awaited_once_with(
        "LG", 2025, "all"
    )
    assert result.success is False
    assert result.data["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert result.data["manual_data_required"]["expected_source"] == (
        "trusted_internal_database_or_approved_internal_sync"
    )
    assert "MANUAL_BASEBALL_DATA_REQUIRED" in result.message


def test_team_last_game_queries_latest_completed_team_game_across_competitions(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "app.tools.game_query.load_cached_team_mapping_rows", lambda: []
    )

    class _Cursor:
        query = None
        params = None

        async def execute(self, query, params):
            self.query = query
            self.params = params

        async def fetchone(self):
            return {
                "game_id": "synthetic-game-1",
                "game_date": "2025-11-02",
                "home_team": "LG",
                "away_team": "KT",
                "home_score": 3,
                "away_score": 2,
                "game_status": "FINAL",
                "stadium": "synthetic stadium",
                "league_type_code": 3,
            }

        async def close(self):
            return None

    cursor = _Cursor()

    class _Connection:
        def cursor(self, **_kwargs):
            return cursor

    tool = GameQueryTool(_Connection())

    async def _skip_mapping_load():
        return None

    tool._ensure_team_mappings_loaded = _skip_mapping_load
    result = asyncio.run(tool.get_team_last_game_date("LG", 2025, "all"))

    assert result["found"] is True
    assert result["last_game_date"] == "2025-11-02"
    assert result["resolved_league_type"] == "all"
    assert result["league_type_code"] == 3
    assert result["game"]["game_id"] == "synthetic-game-1"
    assert "ks.season_year = %s" in cursor.query
    assert "ks.league_type_code =" not in cursor.query
    assert "UPPER(TRIM(COALESCE(g.game_status, ''))) IN" in cursor.query
    for completed_status in (
        "COMPLETED",
        "DRAW",
        "TIE",
        "D",
        "FINAL",
        "FINISHED",
        "DONE",
        "END",
        "E",
        "F",
    ):
        assert f"'{completed_status}'" in cursor.query
    assert "g.home_team = ANY(%s)" in cursor.query
    assert "g.away_team = ANY(%s)" in cursor.query
    assert "ORDER BY g.game_date DESC, g.game_id DESC" in cursor.query
    assert cursor.params[0] == 2025
    assert cursor.params[-1] == 1


def test_scoring_position_average_leaderboard_requires_manual_data() -> None:
    agent = _build_agent_for_fast_path()
    for query in (
        "득점권 타율 순위",
        "득점권타율 순위",
        "RISP batting average leaderboard",
        "RISP avg leaderboard",
    ):
        entity_filter = extract_entities_from_query(query)
        decision = agent.chat_intent_router.resolve(query, entity_filter)

        assert entity_filter.player_name is None
        assert decision.intent == ChatIntent.UNSUPPORTED
        assert decision.tool_calls == []
        assert decision.metric_policy == "manual_baseball_data_required"
        assert decision.grounding_mode == "manual_data_request"
        assert decision.source_tier == "none"
        assert decision.fallback_reason == "manual_baseball_data_required"
        assert decision.direct_answer is not None
        assert "MANUAL_BASEBALL_DATA_REQUIRED" in decision.direct_answer

        plan = agent._build_fast_path_plan(query, entity_filter)
        assert plan is not None
        assert plan["tool_calls"] == []
        assert plan["direct_answer"] == decision.direct_answer
        assert plan["fallback_reason"] == "manual_baseball_data_required"

    assert not agent.chat_intent_router._is_scoring_position_average_query(
        "crispy batting average"
    )


def test_direct_scoring_position_leaderboard_tool_requires_manual_data() -> None:
    agent = _build_agent_for_fast_path()
    leaderboard_query = AsyncMock()
    agent.db_query_tool = SimpleNamespace(get_team_leaderboard=leaderboard_query)

    result = asyncio.run(
        agent._tool_get_leaderboard("scoring_position_avg", 2025, "batting")
    )

    assert result.success is False
    assert result.data["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert "MANUAL_BASEBALL_DATA_REQUIRED" in result.message
    assert result.data["manual_data_required"]["year"] == 2025
    leaderboard_query.assert_not_awaited()


def test_supported_runs_and_average_leaderboards_keep_their_metrics() -> None:
    agent = _build_agent_for_fast_path()

    for query, expected_stat in (("득점 순위", "runs"), ("타율 순위", "avg")):
        decision = agent.chat_intent_router.resolve(
            query, extract_entities_from_query(query)
        )

        assert decision.intent == ChatIntent.LEADERBOARD_LOOKUP
        assert decision.tool_calls[0].tool_name == "get_leaderboard"
        assert decision.tool_calls[0].parameters["stat_name"] == expected_stat


def test_home_game_win_rate_routes_to_internal_home_win_leaderboard() -> None:
    agent = _build_agent_for_fast_path()

    for query in ("홈경기 승률 알려줘", "홈 경기 승률 알려줘", "홈 승률 알려줘"):
        entity_filter = extract_entities_from_query(query)
        decision = agent.chat_intent_router.resolve(query, entity_filter)
        plan = agent._build_reference_fast_path_plan(query, entity_filter)

        assert decision.intent == ChatIntent.LEADERBOARD_LOOKUP
        assert len(decision.tool_calls) == 1
        assert decision.tool_calls[0].tool_name == "get_leaderboard"
        assert decision.tool_calls[0].parameters["stat_name"] == "home_win_rate"
        assert decision.tool_calls[0].parameters["position"] == "batting"
        assert plan is not None
        assert plan["tool_calls"][0].tool_name == "get_leaderboard"
        assert plan["tool_calls"][0].parameters["stat_name"] == "home_win_rate"


def test_away_win_rate_keeps_existing_home_away_form_route() -> None:
    agent = _build_agent_for_fast_path()
    query = "원정 승률 알려줘"

    decision = agent.chat_intent_router.resolve(
        query, extract_entities_from_query(query)
    )

    assert decision.intent == ChatIntent.TEAM_ANALYSIS
    assert decision.tool_calls[0].tool_name == "get_team_form_table"
    assert decision.tool_calls[0].parameters["form_type"] == "home_away"


def test_all_team_standings_phrase_uses_internal_standings_tool() -> None:
    agent = _build_agent_for_fast_path()
    query = "2025년 KBO 전체 팀 순위"
    entity_filter = extract_entities_from_query(query)

    decision = agent.chat_intent_router.resolve(query, entity_filter)
    plan = agent._build_fast_path_plan(query, entity_filter)

    assert entity_filter.player_name is None
    assert decision.intent == ChatIntent.SEASON_RESULT_LOOKUP
    assert len(decision.tool_calls) == 1
    assert decision.tool_calls[0].tool_name == "get_team_standings"
    assert decision.tool_calls[0].parameters == {"year": 2025}
    assert plan is not None
    assert plan["tool_calls"][0].tool_name == "get_team_standings"
    assert plan["tool_calls"][0].parameters == {"year": 2025}


def test_player_name_extractor_rejects_generic_terms_and_midword_fragments() -> None:
    for query in (
        "이번 주 KBO 경기 일정",
        "다음 주 LG 경기 일정",
        "이번 시즌 일정 알려줘",
        "홈경기 승률 알려줘",
        "원정 승률 알려줘",
        "KBO 승률은 어떻게 계산해?",
        "득점권 타율 순위",
        "득점권타율 순위",
        "KBO에서 통계를 알려줘",
        "시즌 중에는 어떤 선수가 좋아?",
        "경기 중 상황별 타율",
        "수비에서 실점 흐름",
        "팀 타격 생산성",
        "공격에서 득점 흐름",
        "2차 지명 타자 기록",
        "2차 지명 기록",
        "주루에서 실수",
        "불펜에서 잘 던진 투수",
        "지금 경기 일정",
        "이닝별 기록 순위",
        "월별 성적 순위",
        "주자 있을 때 타율",
        "주자가 있을 때 타율 순위",
        "역대 득점권 타율 순위",
        "타격별 기록",
        "시즌별 OPS 순위",
        "연도별 선수 성적 비교",
        "존재하지않는선수",
        "2025년 KBO 전체 팀 순위",
        "2026년 KBO 타점 1위는 누구야?",
        "2026년 KBO 평균자책점 1위 투수는 누구야?",
        "투수 교체는 언제 해야 돼?",
        "다음 경기에서 KIA가 이길 가능성은?",
        "수비 실책이 많은 팀 알려줘",
        "외국인 선수 등록 규정",
        "시즌 초반에 좋은 투수를 찾는 법",
        "이닝별로 볼넷이 얼마나 많은지",
        "투수들이 잘 던지려면 뭐가 중요해?",
        "팀들의 최근 경기 흐름 알려줘",
        "KBO에서 타이 브레이커 규칙은 뭐야?",
        "투수 교체 타이밍 알려줘",
        "타석에서 타자는 무엇을 해야 하나",
        "정규시즌 경기 수가 몇 경기야?",
        "외야 수비 위치를 알려줘",
        "볼넷과 사구 차이 알려줘",
        "올해 신인왕 후보 조건",
        "홈런이 나왔을 때 주루 규칙",
        "번트 성공률은 어떻게 계산해?",
        "연속 안타 기록의 기준",
        "우천 취소와 서스펜디드 경기 차이",
        "1군 등록 말소 기준",
        "포스트시즌 진출 조건",
        "선발투수 휴식일 어떻게 돼?",
        "야구 용어 정리해줘",
        "기록지의 타자 순서 의미",
        "클러치 상황 지표가 뭐야",
        "주자 견제 규칙 설명",
        "내야 플라이 선언 시 주자 행동",
        "FA 등급 제도",
        "ABS 판정 기준이 어떻게?",
        "KBO 퓨처스리그 운영",
        "신인 드래프트 절차",
        "국가대표 선발 기준",
        "팀별 잔여 경기 일정",
        "2026 스프링캠프 일정",
        "어린이 야구 규칙",
        "심판 수신호 뜻",
        "타이밍 조절법",
    ):
        assert extract_player_names(query) == []
        assert extract_entities_from_query(query).player_name is None

    assert extract_player_names("김현수의 타율 순위와 디아즈의 홈런") == [
        "김현수",
        "디아즈",
    ]
    assert extract_player_names("김현수와 이순신 비교") == ["김현수", "이순신"]
    assert extract_player_names("무니에 OPS") == ["무니에"]
    assert extract_player_names("무니에 OPS와 무니에 타율") == ["무니에"]


def test_common_query_terms_do_not_trigger_player_lookup() -> None:
    agent = _build_agent_for_fast_path()
    for query in (
        "이번 주 KBO 경기 일정",
        "다음 주 LG 경기 일정",
        "이번 시즌 일정 알려줘",
        "내년 경기 일정",
        "지난 경기 결과",
        "지난 주 순위",
        "전반기 팀 순위",
        "후반기 승률",
        "요즘 KBO 순위",
        "정규 시즌 일정",
        "포스트 시즌 일정",
        "다음주 일정",
        "이번주 일정",
        "지난주 경기",
        "이번주말 경기",
        "다음주말 경기",
        "다음달 경기",
        "이번달 경기",
        "지난달 일정",
        "내후년 KBO 일정",
        "가을야구 일정",
        "개막전 일정",
        "올스타전 일정",
        "오늘자 경기 결과",
        "내일자 일정",
        "직전 경기 결과",
        "모레 경기 일정",
        "주말 경기 일정",
        "평일 경기 일정",
        "월요일 경기 일정",
        "화요일 경기 일정",
        "수요일 경기 일정",
        "목요일 경기 일정",
        "금요일 경기 일정",
        "토요일 경기 일정",
        "일요일 경기 일정",
        "연휴 경기 일정",
        "올해 남은 경기 일정",
        "프로야구 순위",
        "상반기 순위",
        "하반기 순위",
        "금주 경기 일정",
        "KBO 팀별 득점 순위",
        "한국 야구 팀 순위",
        "한국시리즈 상대팀",
        "가장 많이 이긴 팀",
        "우천 취소 경기",
        "오늘 선발 라인업",
        "홈런이 가장 많은 선수",
        "예정된 경기 일정",
        "예측 결과 비교",
        "수비 지표 순위",
        "리그별 우승 횟수",
        "상대 전적 타율",
        "선발 로테이션",
        "마무리 투수 기록",
        "시즌 후반부 순위",
        "팀 순위는 어떻게 정해?",
        "누가 가장 잘했어?",
        "득점권 타율이 뭐야",
        "가장 낮은 승률 팀",
        "어떤 팀이 제일 강해?",
        "누가 이겼어?",
        "선수 이름이 뭐야",
        "팀 이름 알려줘",
        "야구 용어를 설명해줘",
        "선발은 누가 나와?",
        "올 시즌 남은 경기 몇 개야",
        "정규 시즌 몇 경기야",
        "홈런왕이 누구야",
        "좋은 투수 추천해줘",
        "승률 계산 방식 설명",
        "이번 경기 누가 이길까",
        "투수 교체는 언제 해야 돼?",
        "다음 경기에서 KIA가 이길 가능성은?",
        "수비 실책이 많은 팀 알려줘",
        "외국인 선수 등록 규정",
        "시즌 초반에 좋은 투수를 찾는 법",
        "이닝별로 볼넷이 얼마나 많은지",
        "투수들이 잘 던지려면 뭐가 중요해?",
        "팀들의 최근 경기 흐름 알려줘",
        "볼넷은 어떤 경우에 기록돼?",
        "야구에서 병살타는 어떻게 기록돼?",
        "야구장 크기에 따라 홈런이 달라져?",
        "파울은 어떤 경우에 기록돼?",
        "타순별 성적은 어떻게 봐?",
        "야구장 홈런 기록은 구장 크기에 따라 달라져?",
        "점수는 어떻게 기록돼?",
        "포스트시즌 기록은 정규시즌과 달라?",
        "구장별 홈런 수 차이가 궁금해",
        "타순은 어떤 기준으로 정하고 성적은 어떻게 비교해?",
        "희생플라이 기록은 언제 인정돼?",
        "볼넷과 고의사구 기록 차이",
        "경우별 홈런 성적을 비교해줘",
        "리드 폭에 따라 도루 성적이 달라져?",
        "경기장 크기와 홈런 수의 관계",
        "타격 자세와 타율의 관계",
        "비디오 판독 기록은 어디에 남아?",
        "투수 교체가 기록에 반영되는 방식",
        "팀 성적과 선수 성적 구분 방법",
        "야구장별 홈런 기록 알려줘",
        "경우에 따라 볼넷 기록이 다른가?",
        "수비 시프트는 타율 기록에 영향을 줘?",
        "병살타 기록 기준과 실책 기준 차이",
        "야구 점수 기록법: 자책점과 비자책점",
        "우천 취소 기록은 어떻게 처리돼?",
        "타율 산식 설명",
        "포수 블로킹 관련 기록",
        "투수 승리투수 요건과 기록",
        "투수 기록에서 폭투와 포일 차이",
        "경기에서 홈런 취소되는 경우",
        "주자 진루 기록 기준",
        "대타와 대주자 기록 처리",
        "KBO 퓨처스 리그 기록 차이",
        "타점 인정 기준이 뭐야?",
        "출루율이랑 OPS 차이",
        "연속 경기 출루 기록 기준",
        "끝내기 안타 기록 방법",
        "타점과 득점 차이",
        "경기 출전 기록 집계 방식",
        "연속 이닝 무실점 기준",
        "고의사구와 자동 고의사구 차이",
        "보크 기록 여부",
        "삼진 낫아웃 규칙 설명",
        "인필드 플라이 기록 기준",
        "희생번트는 타수에서 제외돼?",
        "콜드게임 기록 처리",
        "퀄리티 스타트 조건 설명",
        "타율 계산법 알려줘",
        "주루방해 기록은 어떻게 돼?",
        "타격방해 기록 처리",
        "세이브 요건과 홀드 조건 차이",
        "병살타 성립 기준",
        "대주자 기록은 어떻게 처리해?",
        "실책으로 출루하면 타율 계산은?",
    ):
        entity_filter = extract_entities_from_query(query)
        decision = agent.chat_intent_router.resolve(query, entity_filter)

        assert entity_filter.player_name is None, query
        assert decision.intent != ChatIntent.PLAYER_LOOKUP, query
        assert all(
            call.tool_name not in {"validate_player", "get_player_stats"}
            for call in decision.tool_calls
        )


def test_foreign_player_name_is_not_split_into_a_partial_player() -> None:
    agent = _build_agent_for_fast_path()
    query = "2026년 무니에 OPS는?"
    entity_filter = extract_entities_from_query(query)

    decision = agent.chat_intent_router.resolve(query, entity_filter)

    assert entity_filter.player_name == "무니에"
    assert decision.intent == ChatIntent.PLAYER_LOOKUP
    assert [call.tool_name for call in decision.tool_calls] == ["get_player_stats"]
    assert decision.tool_calls[0].parameters["player_name"] == "무니에"


def test_second_round_designation_phrase_does_not_trigger_fake_player_lookup() -> None:
    agent = _build_agent_for_fast_path()
    query = "2차 지명 타자 기록"
    entity_filter = extract_entities_from_query(query)

    decision = agent.chat_intent_router.resolve(query, entity_filter)

    assert entity_filter.player_name is None
    assert decision.intent != ChatIntent.PLAYER_LOOKUP
    assert all(call.tool_name != "get_player_stats" for call in decision.tool_calls)


def test_player_comparison_query_uses_compare_players_fast_path() -> None:
    agent = _build_agent_for_fast_path()
    query = "2025년 김도영과 문보경을 비교할 때 타석 접근법과 장타 생산 방식 차이를 설명해줘"

    plan = agent._build_reference_fast_path_plan(
        query,
        extract_entities_from_query(query),
    )

    assert plan is not None
    assert plan["planner_mode"] == "fast_path"
    assert [call.tool_name for call in plan["tool_calls"]] == ["compare_players"]
    assert plan["tool_calls"][0].parameters == {
        "player1": "김도영",
        "player2": "문보경",
        "comparison_type": "season",
        "position": "batting",
        "year": 2025,
    }


def test_named_team_comparison_query_uses_team_comparison_fast_path() -> None:
    agent = _build_agent_for_fast_path()
    query = "2026년 LG와 KT를 비교해줘?"

    plan = agent._build_reference_fast_path_plan(
        query,
        extract_entities_from_query(query),
    )

    assert plan is not None
    assert plan["planner_mode"] == "fast_path"
    assert [call.tool_name for call in plan["tool_calls"]] == ["get_team_comparison"]
    assert plan["tool_calls"][0].parameters == {
        "team1": "LG",
        "team2": "KT",
        "year": 2026,
        "recent_limit": 10,
    }


def test_db_fast_path_candidate_team_metric_queries_route_to_expected_metrics() -> None:
    agent = _build_agent_for_fast_path()
    cases = {
        "2026년 도루가 많은 팀은 어디야?": ("stolen_bases", "DESC"),
        "2026년 실책이 적은 팀은 어디야?": ("errors", "ASC"),
        "2026년 팀별 ERA는?": ("era", "ASC"),
        "2026년 팀별 경기당 평균 득점은?": ("runs_per_game", "DESC"),
        "2026년 팀별 경기당 평균 실점은?": ("runs_allowed_per_game", "ASC"),
        "2026년 타선 비교해줘.": ("ops", "DESC"),
        "2026년 수비 비교해줘.": ("fielding_pct", "DESC"),
        "2026년 주루 비교해줘.": ("stolen_bases", "DESC"),
        "2026년 가장 기복이 큰 팀은?": ("run_margin_volatility", "DESC"),
        "2026년 불펜 소모가 많은 팀은 어디야?": ("bullpen_share", "DESC"),
        "2026년 불펜 비교해줘.": ("bullpen_era", "ASC"),
        "2026년 선발진 비교해줘.": ("starter_qs_rate", "DESC"),
    }

    for query, (metric_name, sort_order) in cases.items():
        plan = agent._build_reference_fast_path_plan(
            query,
            extract_entities_from_query(query),
        )

        assert plan is not None, query
        assert [call.tool_name for call in plan["tool_calls"]] == [
            "get_team_metric_leaderboard"
        ]
        assert plan["tool_calls"][0].parameters["metric_name"] == metric_name
        assert plan["tool_calls"][0].parameters["sort_order"] == sort_order


def test_recent_flow_comparison_routes_to_team_form_table() -> None:
    agent = _build_agent_for_fast_path()
    query = "2026년 최근 흐름 비교해줘."

    plan = agent._build_reference_fast_path_plan(
        query,
        extract_entities_from_query(query),
    )

    assert plan is not None
    assert [call.tool_name for call in plan["tool_calls"]] == ["get_team_form_table"]
    assert plan["tool_calls"][0].parameters["form_type"] == "recent"


def test_get_team_comparison_combines_rank_metrics_and_recent_form() -> None:
    tool = DatabaseQueryTool.__new__(DatabaseQueryTool)
    tool.get_team_code = lambda team, year=None: team
    tool.get_team_name = lambda team, year=None: (
        f"{team} 트윈스" if team == "LG" else f"{team} 위즈"
    )
    tool.get_team_variants = lambda team, year=None: [team]
    tool.get_team_form_table = AsyncMock(
        return_value={
            "form_rows": [
                {
                    "team_code": "LG",
                    "games": 10,
                    "wins": 6,
                    "losses": 4,
                    "draws": 0,
                    "win_pct": 0.6,
                },
                {
                    "team_code": "KT",
                    "games": 10,
                    "wins": 5,
                    "losses": 5,
                    "draws": 0,
                    "win_pct": 0.5,
                },
            ]
        }
    )

    async def _stub_season_rank(team, year):
        return {
            "found": True,
            "rank": 1 if team == "LG" else 2,
            "wins": 30,
            "losses": 20,
            "draws": 1,
            "win_pct": 0.6,
            "as_of_date": "2026-05-31",
        }

    tool.get_team_season_rank = _stub_season_rank
    tool.get_team_advanced_metrics = AsyncMock(
        return_value={
            "found": True,
            "metrics": {
                "batting": {"ops": 0.755, "avg": 0.274, "total_hr": 52},
                "pitching": {"avg_era": 3.71, "era_rank": "1위", "qs_rate": "52.0%"},
            },
            "fatigue_index": {
                "bullpen_share": "38.1%",
                "bullpen_load_rank": "4위 (높을수록 과부하)",
            },
        }
    )

    result = asyncio.run(tool.get_team_comparison("LG", "KT", 2026))

    assert result["found"] is True
    assert len(result["teams"]) == 2
    assert result["teams"][0]["rank"] == 1
    assert result["teams"][0]["ops"] == 0.755
    assert result["teams"][0]["recent"]["wins"] == 6
    assert result["teams"][1]["team_code"] == "KT"


def test_team_comparison_renderer_mentions_db_basis_and_core_metrics() -> None:
    agent = _build_agent_for_fast_path()

    answer = agent._build_team_comparison_chat_answer(
        {
            "year": 2026,
            "team1": "LG",
            "team2": "KT",
            "teams": [
                {
                    "team_name": "LG 트윈스",
                    "rank": 1,
                    "wins": 30,
                    "losses": 20,
                    "draws": 1,
                    "win_pct": 0.6,
                    "ops": 0.755,
                    "era": 3.71,
                    "qs_rate": "52.0%",
                    "bullpen_share": "38.1%",
                    "recent": {
                        "games": 10,
                        "wins": 6,
                        "losses": 4,
                        "draws": 0,
                        "win_pct": 0.6,
                    },
                },
                {
                    "team_name": "KT 위즈",
                    "rank": 2,
                    "wins": 29,
                    "losses": 21,
                    "draws": 1,
                    "win_pct": 0.58,
                    "ops": 0.732,
                    "era": 3.95,
                    "qs_rate": "49.0%",
                    "bullpen_share": "40.0%",
                    "recent": {
                        "games": 10,
                        "wins": 5,
                        "losses": 5,
                        "draws": 0,
                        "win_pct": 0.5,
                    },
                },
            ],
        }
    )

    assert answer is not None
    assert "DB 기준" in answer
    assert "LG 트윈스" in answer
    assert "KT 위즈" in answer
    assert "OPS" in answer
    assert "불펜 비중" in answer


def test_latest_info_query_returns_manual_data_request_answer() -> None:
    agent = _build_agent_for_fast_path()
    query = "오늘 선발 변경된 팀 있어?"

    decision = agent.chat_intent_router.resolve(
        query,
        extract_entities_from_query(query),
        agent=agent,
    )

    assert decision.intent == ChatIntent.LATEST_INFO
    assert decision.tool_calls == []
    assert decision.metric_policy == "manual_data_request"
    assert decision.grounding_mode == "manual_data_request"
    assert decision.source_tier == "none"
    assert decision.fallback_reason == "manual_baseball_data_required"
    assert decision.direct_answer is not None
    assert "외부 야구 웹 조회는 사용하지 않습니다." in decision.direct_answer


def test_fast_path_bundle_dedupes_and_caps_to_three_tools() -> None:
    agent = _build_agent_for_fast_path()

    plan = agent._intent_decision_to_plan(
        IntentDecision(
            intent=ChatIntent.PLAYER_LOOKUP,
            planner_mode="fast_path_bundle",
            tool_calls=[
                ToolCall("validate_player", {"player_name": "김도영", "year": 2025}),
                ToolCall("validate_player", {"player_name": "김도영", "year": 2025}),
                ToolCall("get_player_stats", {"player_name": "김도영", "year": 2025}),
                ToolCall(
                    "get_leaderboard",
                    {
                        "stat_name": "home_runs",
                        "year": 2025,
                        "position": "batting",
                        "limit": 5,
                    },
                ),
                ToolCall("get_career_stats", {"player_name": "김도영"}),
            ],
        )
    )

    assert plan is not None
    assert [call.tool_name for call in plan["tool_calls"]] == [
        "validate_player",
        "get_player_stats",
        "get_leaderboard",
    ]


def test_player_bundle_answer_mentions_stats_and_rank() -> None:
    agent = _build_agent_for_fast_path()

    answer = agent._build_bundle_reference_answer(
        "김도영 2025 홈런 몇 위고 시즌 기록 어때?",
        [
            ToolResult(
                success=True,
                data={
                    "player_name": "김도영",
                    "year": 2025,
                    "exists": True,
                    "found_players": [
                        {
                            "player_name": "김도영",
                            "team_name": "KIA 타이거즈",
                            "position_type": "batting",
                        }
                    ],
                },
                message="ok",
            ),
            ToolResult(
                success=True,
                data={
                    "player_name": "김도영",
                    "year": 2025,
                    "batting_stats": {
                        "player_name": "김도영",
                        "avg": 0.312,
                        "ops": 0.955,
                        "home_runs": 16,
                        "rbi": 48,
                    },
                },
                message="ok",
            ),
            ToolResult(
                success=True,
                data={
                    "stat_name": "home_runs",
                    "year": 2025,
                    "leaderboard": [
                        {"player_name": "김도영", "home_runs": 16},
                        {"player_name": "오스틴", "home_runs": 15},
                    ],
                },
                message="ok",
            ),
        ],
        chat_mode=True,
    )

    assert answer is not None
    assert "김도영 기록은 현재 이렇게 보입니다." in answer
    assert "리그 홈런 리더보드에서는 현재 1위" in answer


def test_team_metric_leaderboard_answer_is_natural_chat() -> None:
    agent = _build_agent_for_fast_path()

    answer = agent._build_team_metric_leaderboard_chat_answer(
        {
            "year": 2026,
            "metric_name": "home_runs",
            "metric_label": "홈런",
            "sort_order": "DESC",
            "team_metric_leaderboard": [
                {"team_name": "LG", "stat_value": 42, "details": {"games": 30}},
                {"team_name": "KT", "stat_value": 38, "details": {"games": 30}},
            ],
        }
    )

    assert answer is not None
    assert "2026년 팀별 홈런" in answer
    assert "1위 LG" in answer
    assert "MANUAL_BASEBALL_DATA_REQUIRED" not in answer


def test_team_form_table_answer_renders_home_away_split() -> None:
    agent = _build_agent_for_fast_path()

    answer = agent._build_team_form_table_chat_answer(
        {
            "year": 2026,
            "form_type": "home_away",
            "form_rows": [
                {
                    "team_name": "LG",
                    "home_win_pct": 0.667,
                    "away_win_pct": 0.571,
                }
            ],
        }
    )

    assert answer is not None
    assert "홈/원정 승률" in answer
    assert "홈 승률 0.667" in answer
    assert "원정 승률 0.571" in answer


def test_player_comparison_answer_mentions_approach_and_power() -> None:
    agent = _build_agent_for_fast_path()

    answer = agent._build_player_comparison_answer(
        "김도영과 문보경을 비교할 때 타석 접근법과 장타 생산 방식 차이를 설명해줘",
        [
            ToolResult(
                success=True,
                data={
                    "comparison_type": "2025년 시즌",
                    "player1": {
                        "name": "김도영",
                        "data": {
                            "batting_stats": {
                                "player_name": "김도영",
                                "plate_appearances": 520,
                                "walks": 62,
                                "strikeouts": 88,
                                "obp": 0.401,
                                "slg": 0.571,
                                "ops": 0.972,
                                "home_runs": 28,
                                "doubles": 24,
                            }
                        },
                    },
                    "player2": {
                        "name": "문보경",
                        "data": {
                            "batting_stats": {
                                "player_name": "문보경",
                                "plate_appearances": 540,
                                "walks": 48,
                                "strikeouts": 104,
                                "obp": 0.367,
                                "slg": 0.522,
                                "ops": 0.889,
                                "home_runs": 22,
                                "doubles": 31,
                            }
                        },
                    },
                    "analysis": {
                        "summary": "선수1이 4개 지표에서 우세, 선수2가 1개 지표에서 우세"
                    },
                },
                message="ok",
            )
        ],
        chat_mode=True,
    )

    assert answer is not None
    assert "타석 접근" in answer
    assert "장타 생산" in answer
    assert "홈런 생산" in answer


def test_games_by_date_query_still_uses_schedule_fast_path() -> None:
    agent = _build_agent_for_fast_path()
    query = "2025년 5월 1일 경기 일정 알려줘"

    plan = agent._build_reference_fast_path_plan(
        query,
        extract_entities_from_query(query),
    )

    assert plan is not None
    assert plan["tool_calls"][0].tool_name == "get_games_by_date"
    assert plan["tool_calls"][0].parameters == {"date": "2025-05-01"}


def test_player_stats_fast_path_renders_without_llm() -> None:
    agent = _build_agent_for_fast_path()

    answer = agent._build_fast_path_answer(
        "2026년 구자욱 시즌 성적 핵심만 알려줘.",
        [
            ToolResult(
                success=True,
                data={
                    "player_name": "구자욱",
                    "year": 2026,
                    "batting_stats": {
                        "team_name": "삼성 라이온즈",
                        "avg": 0.333,
                        "ops": 0.705,
                        "home_runs": 0,
                        "rbi": 25,
                    },
                    "pitching_stats": None,
                    "found": True,
                },
                message="ok",
            )
        ],
        chat_mode=True,
    )

    assert answer is not None
    assert "2026년" in answer
    assert "구자욱" in answer
    assert "타율 0.333" in answer
    assert "출처" not in answer
    assert "다른 출처" not in answer


def test_big_game_team_fast_path_avoids_audit_failure_fallback_phrase() -> None:
    agent = _build_agent_for_fast_path()

    answer = agent._build_fast_path_answer(
        "LG 큰 경기만 가면 흔들리는 구간이 어디인지 콕 집어줘.",
        [
            ToolResult(
                success=True,
                data={
                    "team_name": "LG",
                    "year": 2026,
                    "top_batters": [
                        {
                            "player_name": "오스틴",
                            "ops": 0.931,
                            "home_runs": 12,
                        }
                    ],
                    "top_pitchers": [],
                },
                message="ok",
            ),
            ToolResult(
                success=True,
                data={
                    "team_name": "LG",
                    "year": 2026,
                    "metrics": {
                        "batting": {
                            "ops": 0.781,
                            "avg": 0.281,
                            "total_hr": 39,
                        },
                        "pitching": {
                            "avg_era": 3.86,
                            "qs_rate": 0.54,
                            "era_rank": "3위",
                        },
                    },
                    "rankings": {"batting_ops": "2위"},
                    "fatigue_index": {
                        "bullpen_share": "41.2%",
                        "bullpen_load_rank": "4위",
                    },
                    "league_averages": {"bullpen_share": "39.0%"},
                },
                message="ok",
            ),
        ],
        chat_mode=True,
    )

    assert answer is not None
    assert "클러치/큰 경기" in answer
    assert "최근 흐름·선발·불펜·타선 지표 중심" in answer
    assert "단정하기 어렵" not in answer
    assert "자료만으로는" not in answer
    assert "현재 연결된 자료" not in answer


def test_game_flow_query_does_not_collapse_to_schedule_fast_path() -> None:
    agent = _build_agent_for_fast_path()
    query = "2025년 5월 1일 경기 흐름 요약해줘"

    plan = agent._build_reference_fast_path_plan(
        query,
        extract_entities_from_query(query),
    )

    assert plan is not None
    assert plan["tool_calls"][0].tool_name == "get_game_box_score"
    assert plan["tool_calls"][0].parameters == {"date": "2025-05-01"}


def test_team_scoped_game_flow_query_uses_game_box_score_fast_path() -> None:
    agent = _build_agent_for_fast_path()
    agent._detect_team_alias_from_query = lambda query: "KT" if "KT" in query else None
    agent.chat_intent_router = ChatIntentRouter(
        resolve_reference_year=agent._resolve_reference_year,
        detect_team_alias=agent._detect_team_alias_from_query,
        resolve_award_query_type=agent._resolve_award_query_type,
        build_team_tool_calls=lambda query, team_name, season_year: [],
        fast_path_enabled=True,
        fast_path_scope="all",
    )
    query = "2025년 5월 1일 KT 경기 흐름 요약해줘"

    plan = agent._build_reference_fast_path_plan(
        query,
        extract_entities_from_query(query),
    )

    assert plan is not None
    assert plan["tool_calls"][0].tool_name == "get_game_box_score"
    assert plan["tool_calls"][0].parameters == {"date": "2025-05-01"}
