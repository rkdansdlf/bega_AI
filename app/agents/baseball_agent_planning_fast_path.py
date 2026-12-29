"""Fast-path planning and multi-player narrative helper mixin extracted from `baseball_agent_planning.py`."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

from ..core.entity_extractor import (
    extract_entities_from_query,
    extract_team,
    is_supported_season_year,
)
from ..tools.game_query import parse_strict_iso_date
from .chat_intent_router import ChatIntent
from .planner_prompts import PLAYER_LLM_MULTI_NAME_CAP
from .tool_caller import ToolCall, ToolResult

logger = logging.getLogger("app.agents.baseball_agent")


def _agent_module():
    from . import baseball_agent as _ba

    return _ba


class BaseballAgentPlanningFastPathMixin:
    def _build_team_fast_path_tool_calls(
        self, query: str, team_name: str, year: int
    ) -> List[ToolCall]:
        query_lower = query.lower()
        tool_calls: List[ToolCall] = [
            ToolCall(
                tool_name="get_team_summary",
                parameters={"team_name": team_name, "year": year},
            )
        ]
        advanced_needed_keywords = [
            "불펜",
            "리스크",
            "강점",
            "약점",
            "전력",
            "가을야구",
            "플레이오프",
            "플옵",
            "페이스",
            "흐름",
            "득점",
            "타선",
            "선발",
            "선발진",
            "수비",
            "상대 전적",
            "상대전적",
            "최근",
            "5경기",
            "10경기",
            "살아난",
            "식은",
            "올라오는",
            "내려가는",
            "믿고",
            "팀 타율",
            "타율",
            "팀 ops",
            "ops",
            "평균자책",
            "평균 자책",
            "평균자책점",
            "방어율",
            "era",
            "홈런",
            "타점",
        ]
        if any(keyword in query_lower for keyword in advanced_needed_keywords):
            tool_calls.append(
                ToolCall(
                    tool_name="get_team_advanced_metrics",
                    parameters={"team_name": team_name, "year": year},
                )
            )
        return self._prioritize_and_cap_tool_calls(tool_calls)

    def _build_player_fast_path_tool_calls(
        self,
        query: str,
        player_names: List[str],
        year: int,
        entity_filter: Any,
    ) -> List[ToolCall]:
        query_lower = query.lower()
        position = getattr(entity_filter, "position_type", None) or "both"
        if any(
            token in query_lower
            for token in [
                "투수",
                "선발",
                "불펜",
                "마무리",
                "로테이션",
                "구위",
                "에이스",
            ]
        ):
            position = "pitching"
        elif any(
            token in query_lower
            for token in [
                "타자",
                "타선",
                "장타",
                "포수",
                "내야",
                "클린업",
                "출루",
                "컨택",
                "홈런",
            ]
        ):
            position = "batting"
        tool_calls = [
            ToolCall(
                tool_name="get_player_stats",
                parameters={
                    "player_name": self._normalize_player_name_candidate(player_name),
                    "year": year,
                    "position": position,
                },
            )
            for player_name in player_names
            if self._normalize_player_name_candidate(player_name)
        ]
        return self._prioritize_and_cap_tool_calls(
            tool_calls,
            limit=max(2, len(tool_calls)),
            preserve_input_order=True,
        )

    def _is_player_fast_path_blocked_keyword(
        self, query_lower: str, keyword: str
    ) -> bool:
        start_index = query_lower.find(keyword)
        while start_index != -1:
            trailing_window = query_lower[start_index : start_index + len(keyword) + 18]
            if "말고" not in trailing_window and "제외" not in trailing_window:
                return True
            start_index = query_lower.find(keyword, start_index + len(keyword))
        return False

    def _collect_multi_player_stats_payloads(
        self, tool_results: List[ToolResult]
    ) -> List[Dict[str, Any]]:
        entries: List[Dict[str, Any]] = []
        seen_requested: set[str] = set()

        for result in tool_results:
            if not result.success or not isinstance(result.data, dict):
                continue
            data = result.data
            is_player_stats_payload = (
                "batting_stats" in data
                or "pitching_stats" in data
                or data.get("batch_lookup") is True
                or (
                    "found" in data
                    and "year" in data
                    and "player_name" in data
                    and "found_players" not in data
                )
            )
            if not is_player_stats_payload:
                continue

            requested_name = self._normalize_player_name_candidate(
                data.get("requested_player_name") or data.get("player_name")
            )
            if len(requested_name) < 2 or requested_name in seen_requested:
                continue

            batting_stats = (
                data.get("batting_stats")
                if isinstance(data.get("batting_stats"), dict)
                else None
            )
            pitching_stats = (
                data.get("pitching_stats")
                if isinstance(data.get("pitching_stats"), dict)
                else None
            )
            resolved_name = self._normalize_player_name_candidate(
                data.get("resolved_player_name")
                or (batting_stats or {}).get("player_name")
                or (pitching_stats or {}).get("player_name")
                or requested_name
            )
            team_name = (batting_stats or {}).get("team_name") or (
                pitching_stats or {}
            ).get("team_name")

            entries.append(
                {
                    "requested_name": requested_name,
                    "player_name": resolved_name or requested_name,
                    "team_name": team_name,
                    "found": bool(data.get("found")),
                    "batting_stats": batting_stats,
                    "pitching_stats": pitching_stats,
                }
            )
            seen_requested.add(requested_name)

        return entries

    def _classify_multi_player_narrative_query(
        self, query: str, *, pitcher_mode: bool
    ) -> str:
        query_lower = query.lower()
        if any(token in query_lower for token in ["성장 신호", "성장", "젊은", "표본"]):
            return "growth_signals"
        if any(token in query_lower for token in ["안정감", "폭발력", "균형"]):
            return "stability_vs_explosiveness"
        if pitcher_mode and any(
            token in query_lower
            for token in ["로테이션", "구위", "압박", "하위 유형", "유형", "선발 운영"]
        ):
            return "pitcher_archetype"
        if any(token in query_lower for token in ["장타", "파워", "홈런", "장타 생산"]):
            return "power_profile"
        if any(
            token in query_lower
            for token in ["흐름", "연결축", "리더", "포수", "리드", "역할", "가치"]
        ):
            return "game_context_role"
        return "generic_grouping"

    def _multi_player_entry_metric(
        self, entry: Dict[str, Any], keys: List[str]
    ) -> Optional[Any]:
        batting = entry.get("batting_stats") or {}
        pitching = entry.get("pitching_stats") or {}
        for source in (batting, pitching):
            value = self._pick_metric_value(source, keys)
            if value is not None:
                return value
        return None

    def _multi_player_batter_style_line(self, entry: Dict[str, Any]) -> str:
        batting = entry.get("batting_stats") or {}
        player_name = entry.get("player_name") or entry.get("requested_name") or "선수"
        avg = self._pick_metric_value(batting, ["avg", "batting_avg"])
        obp = self._pick_metric_value(batting, ["obp"])
        slg = self._pick_metric_value(batting, ["slg"])
        ops = self._pick_metric_value(batting, ["ops"])
        home_runs = self._pick_metric_value(batting, ["home_runs", "hr"])
        doubles = self._pick_metric_value(batting, ["doubles"])
        walks = self._pick_metric_value(batting, ["walks"])
        strikeouts = self._pick_metric_value(batting, ["strikeouts"])
        plate_appearances = self._pick_metric_value(
            batting, ["plate_appearances", "pa"]
        )

        try:
            obp_value = float(obp) if obp is not None else None
        except (TypeError, ValueError):
            obp_value = None
        try:
            slg_value = float(slg) if slg is not None else None
        except (TypeError, ValueError):
            slg_value = None
        try:
            avg_value = float(avg) if avg is not None else None
        except (TypeError, ValueError):
            avg_value = None

        traits: List[str] = []
        if obp_value is not None and obp_value >= 0.37:
            traits.append("출루 안정감")
        if slg_value is not None and slg_value >= 0.5:
            traits.append("장타 폭발력")
        if avg_value is not None and avg_value >= 0.3:
            traits.append("정교한 컨택")
        if doubles not in (None, "", 0):
            traits.append("갭파워")
        if not traits:
            traits.append("균형형")

        metrics: List[str] = []
        for label, value in (
            ("AVG", avg),
            ("OBP", obp),
            ("SLG", slg),
            ("OPS", ops),
            ("HR", home_runs),
            ("2루타", doubles),
            ("BB", walks),
            ("K", strikeouts),
            ("PA", plate_appearances),
        ):
            if value not in (None, ""):
                metrics.append(f"{label} {self._format_deterministic_metric(value)}")
            if len(metrics) >= 4:
                break

        metrics_text = ", ".join(metrics) if metrics else "표면 지표 확인"
        team_name = self._format_deterministic_metric(entry.get("team_name"))
        team_prefix = "" if team_name == "확인 불가" else f"{team_name} "
        return (
            f"{team_prefix}{player_name}은 {', '.join(traits[:2])} 쪽이 먼저 읽히고, "
            f"확인된 수치는 {metrics_text}입니다."
        )

    def _multi_player_pitcher_style_line(self, entry: Dict[str, Any]) -> str:
        pitching = entry.get("pitching_stats") or {}
        player_name = entry.get("player_name") or entry.get("requested_name") or "선수"
        era = self._pick_metric_value(pitching, ["era"])
        whip = self._pick_metric_value(pitching, ["whip"])
        strikeouts = self._pick_metric_value(pitching, ["strikeouts", "so", "k"])
        innings = self._pick_metric_value(
            pitching, ["innings_pitched", "ip", "innings"]
        )
        games_started = self._pick_metric_value(pitching, ["games_started", "gs"])
        saves = self._pick_metric_value(pitching, ["saves", "save"])
        holds = self._pick_metric_value(pitching, ["holds", "hold"])

        try:
            innings_value = float(innings) if innings is not None else None
            strikeout_value = float(strikeouts) if strikeouts is not None else None
            games_started_value = (
                float(games_started) if games_started is not None else None
            )
            saves_value = float(saves) if saves is not None else 0.0
            holds_value = float(holds) if holds is not None else 0.0
        except (TypeError, ValueError):
            innings_value = strikeout_value = games_started_value = None
            saves_value = holds_value = 0.0

        traits: List[str] = []
        if saves_value + holds_value >= 8 and (games_started_value or 0) < 5:
            traits.append("불펜 압박형")
        if (
            innings_value is not None
            and innings_value >= 100
            or games_started_value is not None
            and games_started_value >= 16
        ):
            traits.append("선발 소화형")
        if (
            strikeout_value is not None
            and innings_value not in (None, 0)
            and strikeout_value / innings_value >= 1.0
        ):
            traits.append("구위 압박형")
        if not traits:
            traits.append("운영형")
        traits = list(dict.fromkeys(traits))

        metrics: List[str] = []
        for label, value in (
            ("ERA", era),
            ("WHIP", whip),
            ("K", strikeouts),
            ("IP", innings),
            ("GS", games_started),
            ("SV", saves),
            ("HLD", holds),
        ):
            if value not in (None, ""):
                metrics.append(f"{label} {self._format_deterministic_metric(value)}")
            if len(metrics) >= 4:
                break

        metrics_text = ", ".join(metrics) if metrics else "표면 지표 확인"
        team_name = self._format_deterministic_metric(entry.get("team_name"))
        team_prefix = "" if team_name == "확인 불가" else f"{team_name} "
        return (
            f"{team_prefix}{player_name}은 {', '.join(traits[:2])} 쪽으로 읽히고, "
            f"확인된 수치는 {metrics_text}입니다."
        )

    def _should_defer_incomplete_multi_player_answer(
        self, query: str, tool_results: List[ToolResult]
    ) -> bool:
        query_player_names = self._extract_llm_planner_player_names(
            query, extract_entities_from_query(query)
        )
        if len(query_player_names) < 2:
            return False

        entries = self._collect_multi_player_stats_payloads(tool_results)
        if not entries:
            return False

        usable_entries = [
            entry
            for entry in entries
            if entry.get("found")
            and (entry.get("batting_stats") or entry.get("pitching_stats"))
        ]
        return len(usable_entries) < 2

    def _build_reference_fast_path_plan(
        self, query: str, entity_filter: Any
    ) -> Optional[Dict[str, Any]]:
        decision = self._resolve_chat_intent(query, entity_filter)
        if decision.intent != ChatIntent.UNKNOWN:
            return self._intent_decision_to_plan(decision)

        query_lower = query.lower()
        year = self._resolve_reference_year(query, entity_filter)
        team_name = (
            getattr(entity_filter, "team_id", None)
            or extract_team(query)
            or self._detect_team_alias_from_query(query)
        )
        query_player_names = self._extract_llm_planner_player_names(
            query, entity_filter
        )
        player_name = (
            getattr(entity_filter, "player_name", None)
            or getattr(entity_filter, "person_name", None)
            or getattr(entity_filter, "name", None)
        )

        regulation_keywords = [
            "규정",
            "규칙",
            "판정",
            "스트라이크존",
            "fa",
            "보상선수",
            "보상 선수",
            "등록일수",
            "선수 등록",
            "드래프트",
            "엔트리",
            "로스터",
            "외국인 선수",
            "외국인선수",
            "부상자",
            "il",
            "육성선수",
            "육성 선수",
            "군보류",
            "임의해지",
            "특수 신분",
        ]
        if any(keyword in query_lower for keyword in regulation_keywords):
            return {
                "analysis": "규정성 질문으로 판단되어 규정 검색 fast-path를 사용합니다.",
                "tool_calls": [ToolCall("search_regulations", {"query": query})],
                "confidence": 0.95,
                "intent": "regulation_lookup",
                "planner_mode": "fast_path",
                "search_keywords": [],
                "error": None,
            }

        award_type = self._resolve_award_query_type(query, entity_filter)
        if award_type:
            award_parameters: Dict[str, Any] = {"year": year}
            if award_type != "any":
                award_parameters["award_type"] = award_type
            return {
                "analysis": "수상 질문으로 판단되어 awards fast-path를 사용합니다.",
                "tool_calls": [ToolCall("get_award_winners", award_parameters)],
                "confidence": 0.95,
                "intent": "award_lookup",
                "planner_mode": "fast_path",
                "search_keywords": [],
                "error": None,
            }

        champion_keywords = [
            "우승팀",
            "챔피언",
            "한국시리즈 우승",
            "코시 우승",
            "우승한 팀",
        ]
        champion_future_keywords = [
            "가능성",
            "할까",
            "할 수",
            "예상",
            "예측",
            "후보",
        ]
        if any(keyword in query_lower for keyword in champion_keywords) and not any(
            keyword in query_lower for keyword in champion_future_keywords
        ):
            return {
                "analysis": "우승팀 질문으로 판단되어 한국시리즈 우승팀 fast-path를 사용합니다.",
                "tool_calls": [ToolCall("get_korean_series_winner", {"year": year})],
                "confidence": 0.95,
                "intent": "champion_lookup",
                "planner_mode": "fast_path",
                "search_keywords": [],
                "error": None,
            }

        extracted_date = None
        if "오늘" in query_lower and any(
            keyword in query_lower
            for keyword in ["경기", "일정", "중계", "몇 시", "몇시"]
        ):
            extracted_date = _agent_module().kst_today().isoformat()
        else:
            date_patterns = [
                r"(\d{4})년\s*(\d{1,2})월\s*(\d{1,2})일",
                r"(\d{4})-(\d{2})-(\d{2})",
            ]
            for pattern in date_patterns:
                match = re.search(pattern, query)
                if match:
                    year_str, month_str, day_str = match.groups()
                    extracted_date = (
                        f"{year_str}-{month_str.zfill(2)}-{day_str.zfill(2)}"
                    )
                    break
        if extracted_date and parse_strict_iso_date(extracted_date) is None:
            extracted_date = None

        game_id_match = re.search(r"\b\d{8}[A-Z]{4}\d\b", query)
        game_flow_narrative_keywords = [
            "경기 흐름",
            "흐름 요약",
            "승부처",
            "언제 갈렸어",
            "언제 갈렸",
            "역전",
            "동점 흐름",
            "초중후반 득점",
            "득점 양상",
        ]
        is_game_flow_narrative = any(
            keyword in query_lower for keyword in game_flow_narrative_keywords
        )
        box_score_keywords = [
            "박스스코어",
            "box score",
            "이닝별",
            "이닝별 득점",
            "몇 점",
            "7회",
            "8회",
            "9회",
            "연장",
        ]
        if any(keyword in query_lower for keyword in box_score_keywords):
            box_score_parameters: Dict[str, Any] = {}
            if game_id_match:
                box_score_parameters["game_id"] = game_id_match.group(0)
            elif extracted_date:
                box_score_parameters["date"] = extracted_date

            if box_score_parameters:
                return {
                    "analysis": "박스스코어/이닝 질문으로 판단되어 SQL 경기 조회 fast-path를 사용합니다.",
                    "tool_calls": [
                        ToolCall("get_game_box_score", box_score_parameters)
                    ],
                    "confidence": 0.94,
                    "intent": "game_lookup",
                    "planner_mode": "fast_path",
                    "search_keywords": [],
                    "error": None,
                }

        if extracted_date and is_game_flow_narrative:
            return None

        if extracted_date:
            game_parameters: Dict[str, Any] = {"date": extracted_date}
            if team_name:
                game_parameters["team"] = team_name
            return {
                "analysis": "날짜/일정 질문으로 판단되어 경기 일정 fast-path를 사용합니다.",
                "tool_calls": [ToolCall("get_games_by_date", game_parameters)],
                "confidence": 0.93,
                "intent": "games_by_date_lookup",
                "planner_mode": "fast_path",
                "search_keywords": [],
                "error": None,
            }

        leaderboard_trigger_keywords = [
            "리더보드",
            "랭킹",
            "순위",
            "1위",
            "top",
            "탑",
        ]
        leaderboard_stat_map = [
            ("홈런", ("home_runs", "batting")),
            ("타율", ("avg", "batting")),
            ("ops", ("ops", "batting")),
            ("타점", ("rbi", "batting")),
            ("도루", ("stolen_bases", "batting")),
            ("era", ("era", "pitching")),
            ("평균자책", ("era", "pitching")),
            ("whip", ("whip", "pitching")),
            ("세이브", ("saves", "pitching")),
            ("홀드", ("holds", "pitching")),
            ("탈삼진", ("strikeouts", "pitching")),
        ]
        if any(keyword in query_lower for keyword in leaderboard_trigger_keywords):
            for keyword, (stat_name, position) in leaderboard_stat_map:
                if keyword in query_lower:
                    return {
                        "analysis": "리더보드 질문으로 판단되어 순위 fast-path를 사용합니다.",
                        "tool_calls": [
                            ToolCall(
                                "get_leaderboard",
                                {
                                    "stat_name": stat_name,
                                    "year": year,
                                    "position": position,
                                    "limit": 10,
                                },
                            )
                        ],
                        "confidence": 0.92,
                        "intent": "leaderboard_lookup",
                        "planner_mode": "fast_path",
                        "search_keywords": [],
                        "error": None,
                    }

        if team_name:
            rank_keywords = [
                "순위",
                "몇 위",
                "몇위",
                "승률",
                "승패",
            ]
            if any(keyword in query_lower for keyword in rank_keywords):
                return {
                    "analysis": "팀 순위/성적 질문으로 판단되어 팀 순위 fast-path를 사용합니다.",
                    "tool_calls": [
                        ToolCall(
                            "get_team_rank",
                            {"team_name": team_name, "year": year},
                        )
                    ],
                    "confidence": 0.94,
                    "intent": "team_rank_lookup",
                    "planner_mode": "fast_path",
                    "search_keywords": [],
                    "error": None,
                }

            last_game_keywords = [
                "마지막 경기",
                "최근 경기 언제",
                "마지막으로 경기",
                "언제 마지막으로",
                "최종전",
            ]
            if any(keyword in query_lower for keyword in last_game_keywords):
                return {
                    "analysis": "마지막 경기 날짜 질문으로 판단되어 팀 마지막 경기 fast-path를 사용합니다.",
                    "tool_calls": [
                        ToolCall(
                            "get_team_last_game",
                            {"team_name": team_name, "year": year},
                        )
                    ],
                    "confidence": 0.93,
                    "intent": "team_last_game_lookup",
                    "planner_mode": "fast_path",
                    "search_keywords": [],
                    "error": None,
                }

        player_fast_path_block_keywords = [
            "맞대결",
            "상대전적",
            "승부",
            "예측",
            "누가 이길",
            "누가 유리",
            "수상",
            "순위",
            "랭킹",
            "리더보드",
            "규정",
            "판정",
            "일정",
            "박스스코어",
        ]
        if len(query_player_names) >= 2 and not any(
            self._is_player_fast_path_blocked_keyword(query_lower, keyword)
            for keyword in player_fast_path_block_keywords
        ):
            player_tool_calls = self._build_player_fast_path_tool_calls(
                query,
                query_player_names,
                year,
                entity_filter,
            )
            if player_tool_calls:
                return {
                    "analysis": "복수 선수 설명형 질문으로 판단되어 선수 fast-path를 사용합니다.",
                    "tool_calls": player_tool_calls,
                    "confidence": 0.94,
                    "intent": "freeform",
                    "planner_mode": "player_fast_path",
                    "grounding_mode": "structured_kbo",
                    "source_tier": "database",
                    "search_keywords": [],
                    "error": None,
                }

        if isinstance(player_name, str) and player_name.strip():
            player_stat_keywords = [
                "성적",
                "기록",
                "타율",
                "ops",
                "출루율",
                "장타율",
                "홈런",
                "타점",
                "도루",
                "war",
                "era",
                "whip",
                "세이브",
                "홀드",
                "강점",
                "약점",
                "핵심",
                "데이터",
                "비교",
            ]
            if any(keyword in query_lower for keyword in player_stat_keywords):
                return {
                    "analysis": "선수 기록 질문으로 판단되어 선수 성적 fast-path를 사용합니다.",
                    "tool_calls": [
                        ToolCall(
                            "get_player_stats",
                            {"player_name": player_name, "year": year},
                        )
                    ],
                    "confidence": 0.94,
                    "intent": "player_stats_lookup",
                    "planner_mode": "fast_path",
                    "search_keywords": [],
                    "error": None,
                }

        return None

    def _build_fast_path_plan(
        self, query: str, entity_filter: Any, context: Optional[Dict[str, Any]] = None
    ) -> Optional[Dict[str, Any]]:
        decision = self._resolve_chat_intent(query, entity_filter)
        if decision.intent != ChatIntent.TEAM_ANALYSIS:
            return self._build_reference_fast_path_plan(query, entity_filter)

        messages = context.get("messages") if isinstance(context, dict) else None
        history = context.get("history") if isinstance(context, dict) else None
        message_count = 0
        if isinstance(messages, list):
            message_count = len(messages)
        elif isinstance(history, list):
            message_count = len(history)
        if message_count < self.fast_path_min_messages:
            explicit_team = self._detect_team_alias_from_query(query)
            if explicit_team:
                logger.info(
                    "[PlannerDecision] fast_path_gate_override explicit_team=%s message_count=%d",
                    explicit_team,
                    message_count,
                )
            else:
                logger.info(
                    "[PlannerDecision] mode=llm reason=insufficient_messages_for_fast_path count=%s min_required=%d",
                    message_count,
                    self.fast_path_min_messages,
                )
                return None

        planned_team_path = self._intent_decision_to_plan(decision)
        if planned_team_path:
            return planned_team_path

        team_name = (
            getattr(entity_filter, "team_id", None)
            or extract_team(query)
            or self._detect_team_alias_from_query(query)
        )
        if not team_name:
            return self._build_reference_fast_path_plan(query, entity_filter)
        year = self._resolve_reference_year(query, entity_filter)
        tool_calls = self._build_team_fast_path_tool_calls(query, team_name, year)
        if not tool_calls:
            return self._build_reference_fast_path_plan(query, entity_filter)

        return {
            "analysis": f"{team_name} 팀 분석 질문으로 판단되어 fast-path를 사용합니다.",
            "tool_calls": tool_calls,
            "confidence": 0.96,
            "intent": "team_analysis",
            "planner_mode": "fast_path",
            "search_keywords": [],
            "error": None,
        }
