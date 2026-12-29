from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

from ..core.entity_extractor import extract_entities_from_query, extract_team
from .chat_intent_router_builders import ChatIntentBuildersMixin
from .chat_intent_router_classifiers import ChatIntentClassifiersMixin
from .chat_intent_router_specs import ChatIntentSpecsMixin
from .tool_caller import ToolCall


class ChatIntent(str, Enum):
    TEAM_ANALYSIS = "team_analysis"
    SCHEDULE_LOOKUP = "schedule_lookup"
    PLAYER_LOOKUP = "player_lookup"
    LEADERBOARD_LOOKUP = "leaderboard_lookup"
    REGULATION_LOOKUP = "regulation_lookup"
    SEASON_RESULT_LOOKUP = "season_result_lookup"
    SEASON_STANDING_LOOKUP_BY_RANK = "season_standing_lookup_by_rank"
    AMBIGUOUS_SUPERLATIVE = "ambiguous_superlative"
    FOLLOWUP_CONTINUATION = "followup_continuation"
    LOW_DATA_RECOVERY = "low_data_recovery"
    BASEBALL_EXPLAINER = "baseball_explainer"
    LATEST_INFO = "latest_info"
    LONG_TAIL_ENTITY = "long_tail_entity"
    UNSUPPORTED = "unsupported"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class IntentDecision:
    intent: ChatIntent
    planner_mode: str = "llm"
    tool_calls: list[ToolCall] = field(default_factory=list)
    subject_type: Optional[str] = None
    season_year: Optional[int] = None
    metric_policy: Optional[str] = None
    confidence: float = 0.0
    analysis: str = ""
    resolved_intent: Optional[ChatIntent] = None
    followup_source_question: Optional[str] = None
    direct_answer: Optional[str] = None
    grounding_mode: str = "structured_kbo"
    source_tier: str = "db"
    fallback_reason: Optional[str] = None


class ChatIntentRouter(
    ChatIntentClassifiersMixin,
    ChatIntentSpecsMixin,
    ChatIntentBuildersMixin,
):
    def __init__(
        self,
        *,
        resolve_reference_year=None,
        detect_team_alias=None,
        resolve_award_query_type=None,
        build_team_tool_calls=None,
        fast_path_enabled: bool,
        fast_path_scope: str,
    ) -> None:
        self._resolve_reference_year = resolve_reference_year
        self._detect_team_alias = detect_team_alias
        self._resolve_award_query_type = resolve_award_query_type
        self._build_team_tool_calls = build_team_tool_calls
        self._fast_path_enabled = fast_path_enabled
        self._fast_path_scope = fast_path_scope

    def bind(self, agent: Any) -> "_BoundChatIntentRouter":
        return _BoundChatIntentRouter(router=self, agent=agent)

    def resolve(
        self,
        query: str,
        entity_filter: Any,
        context: Optional[dict[str, Any]] = None,
        *,
        agent: Any = None,
    ) -> IntentDecision:
        resolve_reference_year = (
            agent._resolve_reference_year
            if agent is not None
            else self._resolve_reference_year
        )
        detect_team_alias = (
            agent._detect_team_alias_from_query
            if agent is not None
            else self._detect_team_alias
        )
        resolve_award_query_type = (
            agent._resolve_award_query_type
            if agent is not None
            else self._resolve_award_query_type
        )
        build_team_tool_calls = (
            agent._build_team_fast_path_tool_calls
            if agent is not None
            else self._build_team_tool_calls
        )

        query_lower = query.lower()
        season_year = resolve_reference_year(query, entity_filter)
        if self._is_vague_followup_query(query_lower):
            previous_query = self._find_previous_user_question(context, query)
            if previous_query:
                previous_entity_filter = extract_entities_from_query(previous_query)
                delegated = self.resolve(
                    previous_query,
                    previous_entity_filter,
                    None,
                    agent=agent,
                )
                delegated_intent = delegated.resolved_intent or delegated.intent
                if delegated_intent != ChatIntent.UNKNOWN:
                    return IntentDecision(
                        intent=ChatIntent.FOLLOWUP_CONTINUATION,
                        planner_mode=delegated.planner_mode,
                        tool_calls=delegated.tool_calls,
                        subject_type=delegated.subject_type,
                        season_year=delegated.season_year,
                        metric_policy=delegated.metric_policy,
                        confidence=delegated.confidence,
                        analysis=f"후속 발화로 판단되어 직전 질문 '{previous_query}'의 의도를 이어받습니다.",
                        resolved_intent=delegated_intent,
                        followup_source_question=previous_query,
                        direct_answer=delegated.direct_answer,
                        grounding_mode=delegated.grounding_mode,
                        source_tier=delegated.source_tier,
                        fallback_reason=delegated.fallback_reason,
                    )
            return IntentDecision(
                intent=ChatIntent.FOLLOWUP_CONTINUATION,
                planner_mode="fast_path",
                tool_calls=[],
                subject_type="clarification",
                season_year=season_year,
                metric_policy="clarification_only",
                confidence=0.95,
                analysis="맥락 없는 후속 발화로 판단되어 clarification 응답을 반환합니다.",
                direct_answer="어떤 질문을 이어서 답하면 되는지 한 번만 더 적어주세요.",
                grounding_mode="unsupported",
                source_tier="none",
                fallback_reason="missing_followup_context",
            )

        team_name = (
            getattr(entity_filter, "team_id", None)
            or extract_team(query)
            or detect_team_alias(query)
        )
        player_name = (
            getattr(entity_filter, "player_name", None)
            or getattr(entity_filter, "person_name", None)
            or getattr(entity_filter, "name", None)
        )
        game_id_match = re.search(r"\b\d{8}[A-Z]{4}\d\b", query)
        extracted_date = self._extract_date(query, query_lower)
        if (
            extracted_date is None
            and self._contains_date_expression(query_lower)
            and not self._is_schedule_range_query(query_lower)
            and any(
                token in query_lower
                for token in (
                    "경기",
                    "일정",
                    "라인업",
                    "박스스코어",
                    "결과",
                    "점수",
                    "중계",
                    "몇 시",
                    "몇시",
                )
            )
        ):
            return IntentDecision(
                intent=ChatIntent.SCHEDULE_LOOKUP,
                planner_mode="fast_path",
                tool_calls=[],
                subject_type="date_clarification",
                season_year=season_year,
                metric_policy="game_date_validation",
                confidence=0.99,
                analysis="달력상 유효하지 않은 경기 날짜로 판단되어 DB 조회를 중단합니다.",
                direct_answer=(
                    "요청하신 날짜는 유효한 날짜가 아닙니다. 달력에서 날짜를 확인해 "
                    "연도·월·일을 다시 알려주세요."
                ),
                grounding_mode="clarification_required",
                source_tier="none",
                fallback_reason="invalid_game_date",
            )
        if self._is_scoring_position_average_query(query_lower):
            return IntentDecision(
                intent=ChatIntent.UNSUPPORTED,
                planner_mode="fast_path",
                tool_calls=[],
                subject_type="leaderboard",
                season_year=season_year,
                metric_policy="manual_baseball_data_required",
                confidence=0.99,
                analysis=(
                    "득점권 타율은 내부 리더보드에서 지원되지 않아 조회를 중단하고 "
                    "운영자 제공 데이터를 요청합니다."
                ),
                direct_answer=(
                    "MANUAL_BASEBALL_DATA_REQUIRED: 득점권 타율 리더보드는 현재 "
                    "내부 DB에서 지원되지 않습니다. 필요 자료: 선수 식별자, 시즌·리그 "
                    "범위, 득점권 타수와 안타. 자료는 신뢰된 내부 DB 또는 승인된 내부 "
                    "동기화 경로로 제공해 주세요."
                ),
                grounding_mode="manual_data_request",
                source_tier="none",
                fallback_reason="manual_baseball_data_required",
            )

        explicit_metric = self._resolve_leaderboard_spec(query_lower)
        clarification_answer = self._build_clarification_answer(
            query_lower=query_lower,
            team_name=team_name,
            player_name=player_name,
            game_id=game_id_match.group(0) if game_id_match else None,
            extracted_date=extracted_date,
        )
        if clarification_answer:
            return IntentDecision(
                intent=ChatIntent.UNKNOWN,
                planner_mode="fast_path",
                tool_calls=[],
                subject_type="clarification",
                season_year=season_year,
                metric_policy="clarification_required",
                confidence=0.92,
                analysis="질문 주체가 부족해 DB 조회 전에 필요한 식별자를 요청합니다.",
                direct_answer=clarification_answer,
                grounding_mode="clarification_required",
                source_tier="none",
                fallback_reason="clarification_required",
            )

        team_comparison_pair = self._extract_team_comparison_pair(query)
        if team_comparison_pair:
            team1, team2 = team_comparison_pair
            return IntentDecision(
                intent=ChatIntent.TEAM_ANALYSIS,
                planner_mode="fast_path",
                tool_calls=[
                    ToolCall(
                        "get_team_comparison",
                        {
                            "team1": team1,
                            "team2": team2,
                            "year": season_year,
                            "recent_limit": 10,
                        },
                    )
                ],
                subject_type="team_comparison",
                season_year=season_year,
                metric_policy="team_comparison",
                confidence=0.96,
                analysis="두 팀명이 명시된 비교 질문으로 판단되어 team comparison fast-path를 사용합니다.",
            )

        # stat_leader 체크 — get_leaderboard fast path (최우선 라우팅).
        # 홈런왕/다승왕/평균자책점 1위/홈런 가장 많이 등 통계 리더 키워드는
        # player_bundle, comparison, award 체크보다 먼저 처리해야 합니다:
        # - entity_extractor가 일부 단어("많이" 등)를 player_name으로 오인 추출하여
        #   player_bundle 경로로 잘못 라우팅될 수 있음
        # - awards 테이블이 아닌 player_season_batting/pitching 테이블에서 응답해야 함
        _stat_leader = getattr(entity_filter, "stat_leader", None)
        if _stat_leader:
            return IntentDecision(
                intent=ChatIntent.LEADERBOARD_LOOKUP,
                planner_mode="fast_path",
                tool_calls=[
                    ToolCall(
                        "get_leaderboard",
                        {
                            "stat_name": _stat_leader["stat_name"],
                            "year": season_year,
                            "position": _stat_leader["position"],
                            "limit": 10,
                        },
                    )
                ],
                subject_type=(
                    "pitcher" if _stat_leader["position"] == "pitching" else "batter"
                ),
                season_year=season_year,
                metric_policy=f"stat_leader_{_stat_leader['stat_name']}",
                confidence=0.97,
                analysis=f"stat_leader_fast_path:{_stat_leader['stat_name']}",
            )

        if team_name and self._is_team_rank_flow_query(query_lower):
            return IntentDecision(
                intent=ChatIntent.TEAM_ANALYSIS,
                planner_mode="fast_path_bundle",
                tool_calls=[
                    ToolCall(
                        "get_team_rank",
                        {"team_name": team_name, "year": season_year},
                    ),
                    ToolCall(
                        "get_recent_games_by_team",
                        {"team_name": team_name, "year": season_year, "limit": 10},
                    ),
                ],
                subject_type="team_rank_form",
                season_year=season_year,
                metric_policy="team_rank_win_rate_flow",
                confidence=0.97,
                analysis="팀 순위와 승률 흐름을 함께 묻는 질의로 판단되어 rank+recent fast-path를 사용합니다.",
            )

        if team_name and self._is_team_tough_matchup_query(query_lower):
            return IntentDecision(
                intent=ChatIntent.TEAM_ANALYSIS,
                planner_mode="fast_path",
                tool_calls=[
                    ToolCall(
                        "get_team_tough_matchups",
                        {"team_name": team_name, "year": season_year, "limit": 3},
                    )
                ],
                subject_type="team_tough_matchup",
                season_year=season_year,
                metric_policy="team_tough_matchup",
                confidence=0.97,
                analysis="까다로운 상대전적 팀을 묻는 질의로 판단되어 matchup fast-path를 사용합니다.",
            )

        if team_name and self._is_team_fielding_error_query(query_lower):
            return IntentDecision(
                intent=ChatIntent.TEAM_ANALYSIS,
                planner_mode="fast_path",
                tool_calls=[
                    ToolCall(
                        "get_team_fielding_error_games",
                        {"team_name": team_name, "year": season_year, "limit": 5},
                    )
                ],
                subject_type="team_fielding_error_games",
                season_year=season_year,
                metric_policy="team_fielding_error_games",
                confidence=0.97,
                analysis="수비 실책 기반 경기 질의로 판단되어 fielding-error fast-path를 사용합니다.",
            )

        if player_name and self._is_same_position_comparison_query(query_lower):
            return IntentDecision(
                intent=ChatIntent.PLAYER_LOOKUP,
                planner_mode="fast_path",
                tool_calls=[
                    ToolCall(
                        "get_player_position_average_comparison",
                        {"player_name": player_name, "year": season_year},
                    )
                ],
                subject_type="position_average_comparison",
                season_year=season_year,
                metric_policy="player_position_average_comparison",
                confidence=0.97,
                analysis="단일 선수를 같은 포지션 평균과 비교하는 질의로 판단되어 position-average fast-path를 사용합니다.",
            )

        comparison_tool_calls = self._build_player_comparison_tool_calls(
            query=query,
            query_lower=query_lower,
            season_year=season_year,
        )
        if comparison_tool_calls:
            comparison_type = str(
                comparison_tool_calls[0].parameters.get("comparison_type") or "season"
            )
            metric_policy = (
                "player_comparison_career"
                if comparison_type == "career"
                else "player_comparison_season"
            )
            return IntentDecision(
                intent=ChatIntent.PLAYER_LOOKUP,
                planner_mode="fast_path",
                tool_calls=comparison_tool_calls,
                subject_type="player_comparison",
                season_year=season_year,
                metric_policy=metric_policy,
                confidence=0.97,
                analysis="두 선수 비교 질의로 판단되어 compare_players fast-path를 사용합니다.",
            )

        raw_date_range = self._extract_raw_date_range(query_lower)
        if raw_date_range and self._is_schedule_range_query(query_lower):
            date_range = self._normalize_date_range(*raw_date_range)
            if date_range is None:
                return IntentDecision(
                    intent=ChatIntent.SCHEDULE_LOOKUP,
                    planner_mode="fast_path",
                    tool_calls=[],
                    subject_type="clarification",
                    season_year=season_year,
                    metric_policy="schedule_range_validation",
                    confidence=0.99,
                    analysis="잘못된 경기 일정 날짜 범위로 판단되어 DB 조회를 중단합니다.",
                    direct_answer=(
                        "유효한 날짜를 사용하고 시작일이 종료일보다 늦지 않도록 해 주세요. "
                        "조회 기간은 시작일과 종료일을 포함해 최대 31일입니다. "
                        "날짜 범위를 확인해 다시 알려주세요."
                    ),
                    grounding_mode="clarification_required",
                    source_tier="none",
                    fallback_reason="invalid_schedule_range",
                )
            start_date, end_date = date_range
            parameters: dict[str, Any] = {
                "start_date": start_date,
                "end_date": end_date,
            }
            if team_name:
                parameters["team"] = team_name
            return IntentDecision(
                intent=ChatIntent.SCHEDULE_LOOKUP,
                planner_mode="fast_path",
                tool_calls=[ToolCall("get_schedule", parameters)],
                subject_type="schedule_range",
                season_year=season_year,
                metric_policy="schedule_range",
                confidence=0.95,
                analysis="날짜 범위 경기표 질문으로 판단되어 경기 일정 범위 fast-path를 사용합니다.",
            )

        if self._is_team_standings_table_query(query_lower):
            parameters = {"year": season_year}
            if extracted_date:
                parameters["as_of_date"] = extracted_date
            return IntentDecision(
                intent=ChatIntent.SEASON_RESULT_LOOKUP,
                planner_mode="fast_path",
                tool_calls=[ToolCall("get_team_standings", parameters)],
                subject_type="team_standings",
                season_year=season_year,
                metric_policy="team_standings_table",
                confidence=0.95,
                analysis="팀별 순위/승패/승률/승차 질문으로 판단되어 standings fast-path를 사용합니다.",
            )

        team_metric_spec = self._resolve_team_metric_spec(query_lower)
        if team_metric_spec:
            metric_name, sort_order = team_metric_spec
            return IntentDecision(
                intent=ChatIntent.TEAM_ANALYSIS,
                planner_mode="fast_path",
                tool_calls=[
                    ToolCall(
                        "get_team_metric_leaderboard",
                        {
                            "metric_name": metric_name,
                            "year": season_year,
                            "limit": 10,
                            "sort_order": sort_order,
                        },
                    )
                ],
                subject_type="team_metric_leaderboard",
                season_year=season_year,
                metric_policy=f"team_metric_{metric_name}",
                confidence=0.95,
                analysis="팀 단위 지표 비교 질문으로 판단되어 team metric leaderboard fast-path를 사용합니다.",
            )

        schedule_bundle_tool_calls = self._build_schedule_bundle_tool_calls(
            query_lower=query_lower,
            extracted_date=extracted_date,
            game_id=game_id_match.group(0) if game_id_match else None,
            team_name=team_name,
        )
        if schedule_bundle_tool_calls:
            return IntentDecision(
                intent=ChatIntent.SCHEDULE_LOOKUP,
                planner_mode="fast_path_bundle",
                tool_calls=schedule_bundle_tool_calls,
                subject_type="schedule_bundle",
                season_year=season_year,
                metric_policy="schedule_lineup_box_score_bundle",
                confidence=0.97,
                analysis="일정/라인업/박스스코어 복합 질의로 판단되어 deterministic bundle fast-path를 사용합니다.",
            )

        team_bundle_tool_calls = self._build_team_analysis_bundle_tool_calls(
            query_lower=query_lower,
            team_name=team_name,
            extracted_date=extracted_date,
            season_year=season_year,
        )
        if team_bundle_tool_calls:
            return IntentDecision(
                intent=ChatIntent.TEAM_ANALYSIS,
                planner_mode="fast_path_bundle",
                tool_calls=team_bundle_tool_calls,
                subject_type="team_bundle",
                season_year=season_year,
                metric_policy="team_recent_bullpen_bundle",
                confidence=0.97,
                analysis=f"{team_name} 팀의 최근 흐름/불펜 복합 질의로 판단되어 deterministic bundle fast-path를 사용합니다.",
            )

        team_form_spec = self._resolve_team_form_spec(query_lower)
        if team_form_spec:
            form_type, recent_limit = team_form_spec
            parameters: dict[str, Any] = {
                "year": season_year,
                "form_type": form_type,
                "recent_limit": recent_limit,
                "limit": 10,
            }
            if team_name:
                parameters["team_name"] = team_name
            if extracted_date:
                parameters["as_of_date"] = extracted_date
            return IntentDecision(
                intent=ChatIntent.TEAM_ANALYSIS,
                planner_mode="fast_path",
                tool_calls=[ToolCall("get_team_form_table", parameters)],
                subject_type="team_form_table",
                season_year=season_year,
                metric_policy=f"team_form_{form_type}",
                confidence=0.95,
                analysis="팀 흐름/홈원정/연승연패 질문으로 판단되어 team form fast-path를 사용합니다.",
            )

        player_bundle_tool_calls = self._build_player_validation_bundle_tool_calls(
            query_lower=query_lower,
            player_name=player_name,
            season_year=season_year,
            explicit_metric=explicit_metric,
        )
        if player_bundle_tool_calls:
            position = self._resolve_player_lookup_position(query_lower)
            return IntentDecision(
                intent=ChatIntent.PLAYER_LOOKUP,
                planner_mode="fast_path_bundle",
                tool_calls=player_bundle_tool_calls,
                subject_type="player_bundle",
                season_year=season_year,
                metric_policy=f"player_validation_bundle_{position}",
                confidence=0.96,
                analysis="선수 검증/기록/리더보드가 함께 필요한 복합 질의로 판단되어 deterministic bundle fast-path를 사용합니다.",
            )

        if self._is_game_flow_narrative_query(query_lower) and (
            game_id_match or extracted_date
        ):
            parameters: dict[str, Any] = {}
            if game_id_match:
                parameters["game_id"] = game_id_match.group(0)
            elif extracted_date:
                parameters["date"] = extracted_date
            return IntentDecision(
                intent=ChatIntent.SCHEDULE_LOOKUP,
                planner_mode="fast_path",
                tool_calls=[ToolCall("get_game_box_score", parameters)],
                subject_type="game_flow",
                season_year=season_year,
                metric_policy="game_flow_lookup",
                confidence=0.95,
                analysis="경기 흐름 질문으로 판단되어 박스스코어 기반 game-flow fast-path를 사용합니다.",
            )

        if self._is_team_analysis_query(query_lower, team_name, extracted_date):
            return IntentDecision(
                intent=ChatIntent.TEAM_ANALYSIS,
                planner_mode="fast_path",
                tool_calls=build_team_tool_calls(
                    query,
                    team_name,
                    season_year,
                ),
                subject_type="team",
                season_year=season_year,
                metric_policy="team_fast_path",
                confidence=0.96,
                analysis=f"{team_name} 팀 분석 질문으로 판단되어 fast-path를 사용합니다.",
            )

        if self._is_regulation_query(query_lower):
            return IntentDecision(
                intent=ChatIntent.REGULATION_LOOKUP,
                planner_mode="fast_path",
                tool_calls=[ToolCall("search_regulations", {"query": query})],
                subject_type="regulation",
                season_year=season_year,
                metric_policy="regulation_lookup",
                confidence=0.95,
                analysis="규정성 질문으로 판단되어 규정 검색 fast-path를 사용합니다.",
            )

        award_type = resolve_award_query_type(query, entity_filter)
        if award_type:
            parameters: dict[str, Any] = {"year": season_year}
            if award_type != "any":
                parameters["award_type"] = award_type
            return IntentDecision(
                intent=ChatIntent.SEASON_RESULT_LOOKUP,
                planner_mode="fast_path",
                tool_calls=[ToolCall("get_award_winners", parameters)],
                subject_type="award",
                season_year=season_year,
                metric_policy="award_lookup",
                confidence=0.95,
                analysis="수상 질문으로 판단되어 awards fast-path를 사용합니다.",
            )

        if self._is_runner_up_query(query_lower):
            return IntentDecision(
                intent=ChatIntent.SEASON_RESULT_LOOKUP,
                planner_mode="fast_path",
                tool_calls=[
                    ToolCall("get_korean_series_winner", {"year": season_year})
                ],
                subject_type="runner_up",
                season_year=season_year,
                metric_policy="runner_up_lookup",
                confidence=0.95,
                analysis="준우승 질문으로 판단되어 한국시리즈 결과 fast-path를 사용합니다.",
            )

        if self._is_champion_query(query_lower):
            return IntentDecision(
                intent=ChatIntent.SEASON_RESULT_LOOKUP,
                planner_mode="fast_path",
                tool_calls=[
                    ToolCall("get_korean_series_winner", {"year": season_year})
                ],
                subject_type="champion",
                season_year=season_year,
                metric_policy="champion_lookup",
                confidence=0.95,
                analysis="우승팀 질문으로 판단되어 한국시리즈 우승팀 fast-path를 사용합니다.",
            )

        rank_lookup = self._extract_rank_lookup(query_lower)
        if rank_lookup:
            rank, season_phase = rank_lookup
            return IntentDecision(
                intent=ChatIntent.SEASON_STANDING_LOOKUP_BY_RANK,
                planner_mode="fast_path",
                tool_calls=[
                    ToolCall(
                        "get_team_by_rank",
                        {
                            "year": season_year,
                            "rank": rank,
                            "season_phase": season_phase,
                        },
                    )
                ],
                subject_type="season_rank_team",
                season_year=season_year,
                metric_policy=f"{season_phase}_rank_lookup",
                confidence=0.95,
                analysis=f"{season_year}년 {season_phase} 순위 역질의로 판단되어 순위 기반 팀 조회 fast-path를 사용합니다.",
            )

        if self._is_team_metric_query(query_lower, team_name, player_name):
            return IntentDecision(
                intent=ChatIntent.TEAM_ANALYSIS,
                planner_mode="fast_path",
                tool_calls=build_team_tool_calls(
                    query,
                    team_name,
                    season_year,
                ),
                subject_type="team_metric",
                season_year=season_year,
                metric_policy="team_metric_lookup",
                confidence=0.96,
                analysis=f"{team_name} 팀 지표 질문으로 판단되어 team fast-path를 사용합니다.",
            )

        if explicit_metric and not player_name:
            position, stat_name = explicit_metric
            return IntentDecision(
                intent=ChatIntent.LEADERBOARD_LOOKUP,
                planner_mode="fast_path",
                tool_calls=[
                    ToolCall(
                        "get_leaderboard",
                        {
                            "stat_name": stat_name,
                            "year": season_year,
                            "position": position,
                            "limit": 5,
                        },
                    )
                ],
                subject_type="pitcher" if position == "pitching" else "batter",
                season_year=season_year,
                metric_policy=f"{position}_{stat_name}",
                confidence=0.94,
                analysis="리더보드 질문으로 판단되어 leaderboard fast-path를 사용합니다.",
            )

        if self._is_ambiguous_superlative_query(query_lower):
            subject_type = self._resolve_subject_type(query_lower)
            if subject_type == "pitcher":
                return IntentDecision(
                    intent=ChatIntent.AMBIGUOUS_SUPERLATIVE,
                    planner_mode="fast_path",
                    tool_calls=[
                        ToolCall(
                            "get_leaderboard",
                            {
                                "stat_name": "era",
                                "year": season_year,
                                "position": "pitching",
                                "limit": 5,
                            },
                        )
                    ],
                    subject_type="pitcher",
                    season_year=season_year,
                    metric_policy="pitcher_quick3",
                    confidence=0.93,
                    analysis="모호한 최고 투수 질문으로 판단되어 quick-3 leaderboard fast-path를 사용합니다.",
                )
            if subject_type == "batter":
                return IntentDecision(
                    intent=ChatIntent.AMBIGUOUS_SUPERLATIVE,
                    planner_mode="fast_path",
                    tool_calls=[
                        ToolCall(
                            "get_leaderboard",
                            {
                                "stat_name": "ops",
                                "year": season_year,
                                "position": "batting",
                                "limit": 5,
                            },
                        )
                    ],
                    subject_type="batter",
                    season_year=season_year,
                    metric_policy="batter_quick3",
                    confidence=0.93,
                    analysis="모호한 최고 타자 질문으로 판단되어 quick-3 leaderboard fast-path를 사용합니다.",
                )

        if self._is_box_score_query(query_lower) and (game_id_match or extracted_date):
            parameters: dict[str, Any] = {}
            if game_id_match:
                parameters["game_id"] = game_id_match.group(0)
            elif extracted_date:
                parameters["date"] = extracted_date
            return IntentDecision(
                intent=ChatIntent.SCHEDULE_LOOKUP,
                planner_mode="fast_path",
                tool_calls=[ToolCall("get_game_box_score", parameters)],
                subject_type="game_box_score",
                season_year=season_year,
                metric_policy="box_score_lookup",
                confidence=0.94,
                analysis="박스스코어/이닝 질문으로 판단되어 경기 조회 fast-path를 사용합니다.",
            )

        if extracted_date and not self._is_game_flow_narrative_query(query_lower):
            parameters = {"date": extracted_date}
            if team_name:
                parameters["team"] = team_name
            return IntentDecision(
                intent=ChatIntent.SCHEDULE_LOOKUP,
                planner_mode="fast_path",
                tool_calls=[ToolCall("get_games_by_date", parameters)],
                subject_type="schedule",
                season_year=season_year,
                metric_policy="games_by_date",
                confidence=0.94,
                analysis="날짜/일정 질문으로 판단되어 경기 일정 fast-path를 사용합니다.",
            )

        if team_name and self._is_team_last_game_query(query_lower):
            return IntentDecision(
                intent=ChatIntent.SEASON_RESULT_LOOKUP,
                planner_mode="fast_path",
                tool_calls=[
                    ToolCall(
                        "get_team_last_game",
                        {"team_name": team_name, "year": season_year},
                    )
                ],
                subject_type="team_last_game",
                season_year=season_year,
                metric_policy="team_last_game",
                confidence=0.94,
                analysis="팀 마지막 경기 질문으로 판단되어 마지막 경기 fast-path를 사용합니다.",
            )

        if team_name and self._is_team_rank_query(query_lower):
            return IntentDecision(
                intent=ChatIntent.SEASON_RESULT_LOOKUP,
                planner_mode="fast_path",
                tool_calls=[
                    ToolCall(
                        "get_team_rank", {"team_name": team_name, "year": season_year}
                    )
                ],
                subject_type="team_rank",
                season_year=season_year,
                metric_policy="team_rank",
                confidence=0.94,
                analysis="팀 순위 질문으로 판단되어 팀 순위 fast-path를 사용합니다.",
            )

        if self._is_latest_info_query(query_lower):
            return IntentDecision(
                intent=ChatIntent.LATEST_INFO,
                planner_mode="fast_path",
                tool_calls=[],
                subject_type="latest_info",
                season_year=season_year,
                metric_policy="manual_data_request",
                confidence=0.9,
                analysis="최신성 질문으로 판단되지만 외부 웹 조회가 비활성화되어 수동 데이터 요청으로 전환합니다.",
                direct_answer=(
                    "외부 야구 웹 조회는 사용하지 않습니다.\n\n"
                    "다음 야구 데이터가 필요합니다: "
                    "질문 기준 날짜, 경기 ID 또는 팀명, 경기 상태, 점수, 선발 정보, 라인업, 시즌/리그 구분."
                ),
                grounding_mode="manual_data_request",
                source_tier="none",
                fallback_reason="manual_baseball_data_required",
            )

        if self._is_long_tail_entity_query(query_lower):
            return IntentDecision(
                intent=ChatIntent.LONG_TAIL_ENTITY,
                planner_mode="fast_path",
                tool_calls=[ToolCall("search_documents", {"query": query, "limit": 5})],
                subject_type="long_tail_entity",
                season_year=season_year,
                metric_policy="document_long_tail",
                confidence=0.91,
                analysis="구단/구장/팬문화/역사 계열 질문으로 판단되어 문서 검색 fast-path를 사용합니다.",
                grounding_mode="long_tail_entity",
                source_tier="docs",
            )

        if self._is_baseball_explainer_query(query_lower):
            return IntentDecision(
                intent=ChatIntent.BASEBALL_EXPLAINER,
                planner_mode="fast_path",
                tool_calls=[ToolCall("search_documents", {"query": query, "limit": 5})],
                subject_type="baseball_explainer",
                season_year=season_year,
                metric_policy="document_explainer",
                confidence=0.9,
                analysis="설명형 야구 질문으로 판단되어 문서 검색 fast-path를 사용합니다.",
                grounding_mode="baseball_explainer",
                source_tier="docs",
            )

        if player_name and self._is_player_lookup_query(query_lower):
            position = self._resolve_player_lookup_position(query_lower)
            return IntentDecision(
                intent=ChatIntent.PLAYER_LOOKUP,
                planner_mode="fast_path",
                tool_calls=[
                    ToolCall(
                        "get_player_stats",
                        {
                            "player_name": player_name,
                            "year": season_year,
                            "position": position,
                        },
                    )
                ],
                subject_type="player",
                season_year=season_year,
                metric_policy="player_stats",
                confidence=0.93,
                analysis="선수 기록 질문으로 판단되어 player stats fast-path를 사용합니다.",
            )

        if not self._is_baseball_domain_query(query_lower, team_name, player_name):
            return IntentDecision(
                intent=ChatIntent.UNSUPPORTED,
                planner_mode="fast_path",
                tool_calls=[],
                subject_type="unsupported",
                season_year=season_year,
                metric_policy="out_of_domain",
                confidence=0.82,
                analysis="야구 도메인과 무관한 질문으로 판단되어 범위를 안내합니다.",
                direct_answer="야구 관련 질문이라면 KBO 기록, 규정, 구단/선수 이야기, 구장/팬문화, 최신 소식까지 도와드릴 수 있습니다. 질문을 야구 쪽으로 조금만 좁혀주세요.",
                grounding_mode="unsupported",
                source_tier="none",
                fallback_reason="out_of_domain",
            )

        return IntentDecision(
            intent=ChatIntent.UNKNOWN,
            planner_mode="llm",
            tool_calls=[],
            season_year=season_year,
            confidence=0.0,
            analysis="기존 LLM planner 경로를 유지합니다.",
        )


class _BoundChatIntentRouter:
    def __init__(self, *, router: ChatIntentRouter, agent: Any) -> None:
        self._router = router
        self._agent = agent

    def resolve(
        self,
        query: str,
        entity_filter: Any,
        context: Optional[dict[str, Any]] = None,
    ) -> IntentDecision:
        return self._router.resolve(
            query,
            entity_filter,
            context,
            agent=self._agent,
        )
