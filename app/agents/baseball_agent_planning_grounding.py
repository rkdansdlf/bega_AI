"""Grounding, source-tier, and document-fallback helper mixin extracted from `baseball_agent_planning.py`."""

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


class BaseballAgentPlanningGroundingMixin:
    def _is_meaningful_tool_data(self, data: Any) -> bool:
        if data is None:
            return False
        if isinstance(data, list):
            return len(data) > 0
        if isinstance(data, dict):
            if "exists" in data and "found_players" in data:
                if data.get("exists") is False:
                    found_players = data.get("found_players") or []
                    return len(found_players) > 0
                return True
            found = data.get("found")
            if found is not False:
                return True
            core_list_keys = [
                "top_batters",
                "top_pitchers",
                "leaderboard",
                "games",
                "results",
                "items",
            ]
            return any(
                isinstance(data.get(key), list) and len(data.get(key, [])) > 0
                for key in core_list_keys
            )
        return bool(data)

    def _has_meaningful_tool_results(self, tool_results: List[ToolResult]) -> bool:
        for result in tool_results:
            if not result.success:
                continue
            if self._is_meaningful_tool_data(result.data):
                return True
        return False

    def _build_stats_lookup_followup_tool_call(
        self,
        query: str,
        analysis_result: Dict[str, Any],
        tool_results: List[ToolResult],
    ) -> Optional[ToolCall]:
        query_lower = query.lower()
        stat_tokens = [
            "평균자책",
            "평균 자책",
            "era",
            "whip",
            "ops",
            "타율",
            "홈런",
            "타점",
            "세이브",
            "save",
            "홀드",
            "hold",
            "탈삼진",
            "삼진",
            "안타",
            "출루율",
            "장타율",
            "승리",
            "다승",
            "wins",
            "war",
            "기록",
            "성적",
        ]
        if not any(token in query_lower for token in stat_tokens):
            return None

        original_tool_calls = analysis_result.get("tool_calls") or []
        if any(
            getattr(tool_call, "tool_name", "") == "get_player_stats"
            for tool_call in original_tool_calls
        ):
            return None

        if any(
            isinstance(result.data, dict)
            and (
                result.data.get("batting_stats") is not None
                or result.data.get("pitching_stats") is not None
            )
            for result in tool_results
            if result.success
        ):
            return None

        validate_result: Optional[ToolResult] = None
        for tool_call, result in zip(original_tool_calls, tool_results):
            if getattr(tool_call, "tool_name", "") == "validate_player":
                validate_result = result
                break

        if (
            validate_result is None
            or not validate_result.success
            or not isinstance(validate_result.data, dict)
        ):
            return None

        validate_data = validate_result.data
        if not validate_data.get("exists"):
            return None

        found_players = validate_data.get("found_players") or []
        if len(found_players) != 1 or not isinstance(found_players[0], dict):
            return None

        player_info = found_players[0]
        player_name = str(player_info.get("player_name") or "").strip()
        if not player_name:
            return None

        year = validate_data.get("year")
        if not isinstance(year, int):
            return None

        raw_position = str(player_info.get("position_type") or "").strip().lower()
        if raw_position == "pitching":
            position = "pitching"
        elif raw_position == "batting":
            position = "batting"
        else:
            position = "both"

        return ToolCall(
            "get_player_stats",
            {
                "player_name": player_name,
                "year": year,
                "position": position,
            },
        )

    def _tool_results_have_source_tier(
        self, tool_results: List[ToolResult], source_tier: str
    ) -> bool:
        target_tier = self._normalize_source_tier(source_tier)
        for result in tool_results:
            if not isinstance(result.data, dict):
                continue
            result_tier = self._normalize_source_tier(
                str(result.data.get("source") or result.data.get("source_tier") or "")
            )
            if result_tier == target_tier:
                return True
        return False

    @staticmethod
    def _analysis_tool_names(analysis_result: Dict[str, Any]) -> List[str]:
        tool_names: List[str] = []
        for tool_call in analysis_result.get("tool_calls") or []:
            tool_name = getattr(tool_call, "tool_name", "")
            if not tool_name and isinstance(tool_call, dict):
                tool_name = str(
                    tool_call.get("tool_name") or tool_call.get("name") or ""
                )
            tool_name = str(tool_name or "").strip()
            if tool_name:
                tool_names.append(tool_name)
        return tool_names

    def _should_use_document_fallback(
        self,
        query: str,
        analysis_result: Dict[str, Any],
        tool_results: List[ToolResult],
    ) -> bool:
        if self._has_meaningful_tool_results(tool_results):
            return False
        if self._tool_results_have_source_tier(tool_results, "docs"):
            return False

        intent = str(analysis_result.get("intent") or "").lower()
        grounding_mode = str(analysis_result.get("grounding_mode") or "").lower()
        if intent == "latest_info" or grounding_mode == "latest_info":
            return False
        if intent in {
            "player_lookup",
            "leaderboard_lookup",
            "team_analysis",
            "schedule_lookup",
            "season_standing_lookup_by_rank",
        }:
            return False

        query_lower = query.lower()
        explicit_document_tokens = [
            "뜻",
            "의미",
            "원리",
            "규정",
            "룰",
            "규칙",
            "abs",
            "whip",
            "wrc+",
            "war",
            "ops",
            "fip",
            "babip",
            "qs",
            "피치클락",
            "전술",
            "전략",
            "플래툰",
            "번트",
            "히트앤런",
            "마스코트",
            "응원",
            "팬 문화",
            "구장",
            "홈구장",
            "역사",
            "전통",
        ]
        structured_lookup_tools = {
            "validate_player",
            "get_player_stats",
            "get_career_stats",
            "get_leaderboard",
            "get_team_summary",
            "get_team_advanced_metrics",
            "get_team_rank",
            "get_team_last_game",
            "get_team_by_rank",
            "get_games_by_date",
            "get_schedule",
            "get_team_standings",
            "get_award_winners",
            "get_korean_series_winner",
        }
        analysis_tool_names = self._analysis_tool_names(analysis_result)
        if any(
            tool_name in structured_lookup_tools for tool_name in analysis_tool_names
        ) and not any(token in query_lower for token in explicit_document_tokens):
            return False

        document_fallback_tokens = [
            "뜻",
            "의미",
            "설명",
            "해설",
            "원리",
            "규정",
            "룰",
            "규칙",
            "abs",
            "whip",
            "wrc+",
            "war",
            "ops",
            "fip",
            "babip",
            "qs",
            "피치클락",
            "전술",
            "전략",
            "플래툰",
            "번트",
            "히트앤런",
            "마스코트",
            "응원",
            "팬 문화",
            "구장",
            "홈구장",
            "역사",
            "전통",
            "우승",
            "우승팀",
            "한국시리즈",
            "플레이오프",
            "포스트시즌",
            "최종전",
            "마지막 경기",
            "몇 위",
            "몇등",
            "순위",
            "리더보드",
            "랭킹",
            "다승",
            "홈런",
            "타율",
            "ops",
            "era",
            "세이브",
            "홀드",
            "탈삼진",
            "mvp",
            "신인왕",
            "골든글러브",
            "수상",
        ]
        if any(token in query_lower for token in document_fallback_tokens):
            return True

        return grounding_mode in {
            "baseball_explainer",
            "long_tail_entity",
        } or intent in {
            "baseball_explainer",
            "long_tail_entity",
            "season_result_lookup",
        }

    def _build_low_grounding_fallback_plan(
        self,
        query: str,
        analysis_result: Dict[str, Any],
        tool_results: List[ToolResult],
    ) -> List[Dict[str, Any]]:
        fallback_plan: List[Dict[str, Any]] = []

        if self._should_use_document_fallback(query, analysis_result, tool_results):
            fallback_plan.append(
                {
                    "tool_call": ToolCall(
                        "search_documents",
                        {"query": query, "limit": 5},
                    ),
                    "grounding_mode": "baseball_explainer",
                    "source_tier": "docs",
                    "fallback_reason": "internal_lookup_returned_no_results",
                }
            )

        return fallback_plan

    def _normalize_source_tier(self, raw_source: str) -> str:
        normalized = (raw_source or "").strip().lower()
        if normalized in {"web_search", "web", "news", "official_api"}:
            return "web"
        if normalized in {
            "verified_docs",
            "markdown_docs",
            "kbo_definitions",
            "kbo_regulations",
            "document",
            "docs",
        }:
            return "docs"
        if normalized in {"predefined", "none", "cache", "mixed"}:
            return normalized
        return "db"

    def _source_tier_from_tool_results(
        self,
        tool_results: List[ToolResult],
        explicit_source_tier: Optional[str] = None,
    ) -> str:
        tiers: List[str] = []
        if explicit_source_tier:
            tiers.append(self._normalize_source_tier(explicit_source_tier))
        for result in tool_results:
            if not result.success or not isinstance(result.data, dict):
                continue
            tiers.append(
                self._normalize_source_tier(
                    str(
                        result.data.get("source")
                        or result.data.get("source_tier")
                        or "database"
                    )
                )
            )
        unique_tiers = [tier for tier in dict.fromkeys(tiers) if tier]
        if not unique_tiers:
            return "db"
        if len(unique_tiers) == 1:
            return unique_tiers[0]
        if "web" in unique_tiers or "docs" in unique_tiers:
            return "mixed"
        return unique_tiers[0]

    def _resolve_grounding_mode(
        self,
        predicted_intent: str,
        analysis_result: Dict[str, Any],
        tool_results: List[ToolResult],
    ) -> str:
        explicit_mode = analysis_result.get("grounding_mode")
        if explicit_mode:
            return str(explicit_mode)
        if predicted_intent in {
            "baseball_explainer",
            "latest_info",
            "long_tail_entity",
            "unsupported",
        }:
            return predicted_intent
        for result in tool_results:
            if not result.success or not isinstance(result.data, dict):
                continue
            source_tier = self._normalize_source_tier(
                str(result.data.get("source") or result.data.get("source_tier") or "")
            )
            if source_tier == "web":
                return "latest_info"
            if source_tier == "docs":
                return "baseball_explainer"
        return "structured_kbo"

    def _build_answer_sources(
        self, tool_results: List[ToolResult]
    ) -> List[Dict[str, Any]]:
        answer_sources: List[Dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for result in tool_results:
            if not result.success or not isinstance(result.data, dict):
                continue
            source_tier = self._normalize_source_tier(
                str(result.data.get("source") or result.data.get("source_tier") or "")
            )
            raw_items = result.data.get("results")
            items: List[Dict[str, Any]] = []
            if isinstance(raw_items, list):
                items = [item for item in raw_items if isinstance(item, dict)]
            elif isinstance(result.data.get("documents"), list):
                items = [
                    item
                    for item in result.data.get("documents", [])
                    if isinstance(item, dict)
                ]

            for item in items:
                meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
                source_name = (
                    item.get("source_name")
                    or meta.get("source_file")
                    or item.get("source_table")
                    or result.data.get("source")
                )
                ref = str(
                    item.get("url")
                    or item.get("source_row_id")
                    or item.get("title")
                    or source_name
                )
                dedupe_key = (source_tier, ref)
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)
                answer_sources.append(
                    {
                        "source_tier": source_tier,
                        "title": item.get("title"),
                        "source_name": source_name,
                        "url": item.get("url"),
                        "published_at": item.get("published_at"),
                    }
                )
                if len(answer_sources) >= 5:
                    return answer_sources
        return answer_sources

    def _resolve_as_of_date(self, tool_results: List[ToolResult]) -> str:
        for result in tool_results:
            if not result.success or not isinstance(result.data, dict):
                continue
            if result.data.get("as_of_date"):
                return str(result.data.get("as_of_date"))
        return _agent_module().kst_today().isoformat()
