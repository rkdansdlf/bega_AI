"""Query planning, fast-path routing, and grounding helpers mixin for BaseballStatisticsAgent.

Extracted from `app/agents/baseball_agent.py` (5th split) to isolate LLM planner
prompt selection, tool-call coercion/filtering, fast-path plan builders, and
grounding/source helpers while preserving 100% API and monkeypatch compatibility
via mixin inheritance.
"""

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
from ..core.prompts import SYSTEM_PROMPT
from ..tools.game_query import parse_strict_iso_date
from .chat_intent_router import ChatIntent
from .planner_prompts import PLAYER_LLM_MULTI_NAME_CAP
from .tool_caller import ToolCall, ToolResult

logger = logging.getLogger("app.agents.baseball_agent")


def _agent_module():
    from . import baseball_agent as _ba

    return _ba


from .baseball_agent_planning_fast_path import BaseballAgentPlanningFastPathMixin
from .baseball_agent_planning_grounding import BaseballAgentPlanningGroundingMixin


class BaseballAgentPlanningMixin(
    BaseballAgentPlanningFastPathMixin,
    BaseballAgentPlanningGroundingMixin,
):
    def _select_llm_planner_prompt(
        self,
        *,
        query_text: str,
        query: str,
        entity_filter: Any,
        current_date: str,
        current_year: int,
        entity_context: str,
    ) -> tuple[str, str]:
        is_team_query = self._is_team_analysis_query(query_text, entity_filter)
        detected_team = (
            getattr(entity_filter, "team_id", None)
            or extract_team(query_text)
            or self._detect_team_alias_from_query(query_text)
        )
        query_player_names = self._extract_llm_planner_player_names(
            query_text, entity_filter
        )
        reference_year = self._resolve_reference_year(query_text, entity_filter)
        if is_team_query and detected_team:
            return (
                self._build_team_llm_planner_prompt(
                    query_text=query_text,
                    current_date=current_date,
                    current_year=reference_year,
                    team_name=detected_team,
                    entity_context=entity_context,
                ),
                "team_llm_planner",
            )

        if (
            self._has_explicit_player_name(entity_filter)
            or len(query_player_names) >= 2
        ):
            player_name = (
                query_player_names[0]
                if query_player_names
                else self._extract_llm_planner_player_name(entity_filter)
            )
            return (
                self._build_player_llm_planner_prompt(
                    query_text=query_text,
                    current_date=current_date,
                    current_year=reference_year,
                    player_name=player_name,
                    player_names=query_player_names or [player_name],
                    entity_context=entity_context,
                ),
                "player_llm_planner",
            )

        return (
            SYSTEM_PROMPT.format(
                current_date=current_date,
                current_year=current_year,
                last_year=current_year - 1,
                two_years_ago=current_year - 2,
                query_text=query_text,
                query=query,
            ),
            "default_llm_planner",
        )

    def _coerce_tool_call(self, raw_call: Any) -> Optional[ToolCall]:
        if isinstance(raw_call, ToolCall):
            return raw_call
        if not isinstance(raw_call, dict):
            return None

        tool_name = raw_call.get("tool_name")
        parameters = raw_call.get("parameters", {})

        if not isinstance(tool_name, str) or not tool_name.strip():
            return None
        if not isinstance(parameters, dict):
            return None

        return ToolCall(tool_name=tool_name, parameters=parameters)

    def _coerce_tool_calls(self, raw_call: Any) -> List[ToolCall]:
        call = self._coerce_tool_call(raw_call)
        if call is None:
            return []

        if call.tool_name not in _agent_module().MULTI_PLAYER_EXPANDABLE_TOOLS:
            return [call]

        player_name = str(call.parameters.get("player_name") or "").strip()
        if player_name:
            return [call]

        player_names = self._extract_player_name_batch(call.parameters)
        if not player_names:
            return [call]

        expanded_calls: List[ToolCall] = []
        for name in player_names:
            expanded_parameters = {
                key: value
                for key, value in call.parameters.items()
                if key != "player_names"
            }
            expanded_parameters["player_name"] = name
            expanded_calls.append(
                ToolCall(tool_name=call.tool_name, parameters=expanded_parameters)
            )

        logger.info(
            "[Planner] expand multi-player tool_call tool=%s count=%d",
            call.tool_name,
            len(expanded_calls),
        )
        return expanded_calls

    def _supplement_missing_player_tool_calls(
        self,
        filtered: List[ToolCall],
        *,
        query: str,
        entity_filter: Any,
        query_player_names: List[str],
        is_career_query: bool,
        tool_cap: int,
    ) -> List[ToolCall]:
        if len(query_player_names) < 2 or tool_cap <= 0:
            return filtered

        preferred_tool_name = (
            "get_career_stats" if is_career_query else "get_player_stats"
        )
        alternate_tool_name = (
            "get_player_stats" if is_career_query else "get_career_stats"
        )

        template_parameters: Optional[Dict[str, Any]] = None
        covered_names: set[str] = set()
        for tool_name in (preferred_tool_name, alternate_tool_name):
            for call in filtered:
                if call.tool_name != tool_name:
                    continue
                template_parameters = dict(call.parameters)
                preferred_tool_name = tool_name
                break
            if template_parameters is not None:
                break

        if template_parameters is None:
            template_parameters = {
                "position": getattr(entity_filter, "position_type", None) or "both",
            }
            if preferred_tool_name == "get_player_stats":
                template_parameters["year"] = self._resolve_reference_year(
                    query, entity_filter
                )

        for call in filtered:
            if call.tool_name != preferred_tool_name:
                continue
            player_name = str(call.parameters.get("player_name") or "").strip()
            if player_name:
                covered_names.add(player_name)

        supplemented = list(filtered)
        appended = 0
        for player_name in query_player_names:
            if len(covered_names) >= tool_cap:
                break
            if player_name in covered_names:
                continue
            parameters = {
                key: value
                for key, value in template_parameters.items()
                if key != "player_names"
            }
            parameters["player_name"] = player_name
            supplemented.append(
                ToolCall(tool_name=preferred_tool_name, parameters=parameters)
            )
            covered_names.add(player_name)
            appended += 1

        if appended:
            logger.info(
                "[Planner] supplemented multi-player tool_calls added=%d covered=%d",
                appended,
                len(covered_names),
            )

        return supplemented

    def _apply_reference_year_default(
        self, call: ToolCall, *, query: str, entity_filter: Any
    ) -> ToolCall:
        if call.tool_name not in _agent_module().REFERENCE_YEAR_DEFAULT_TOOLS:
            return call

        year = call.parameters.get("year")
        reference_year = self._resolve_reference_year(query, entity_filter)
        current_year = _agent_module().kst_today().year
        normalized_year = year
        if isinstance(normalized_year, str):
            match = re.search(r"\d{4}", normalized_year)
            if match:
                normalized_year = int(match.group(0))

        if normalized_year not in (None, ""):
            if isinstance(normalized_year, int) and not is_supported_season_year(
                normalized_year
            ):
                normalized_parameters = dict(call.parameters)
                normalized_parameters["year"] = reference_year
                return ToolCall(
                    tool_name=call.tool_name, parameters=normalized_parameters
                )
            if (
                isinstance(normalized_year, int)
                and reference_year < current_year
                and normalized_year == current_year
            ):
                normalized_parameters = dict(call.parameters)
                normalized_parameters["year"] = reference_year
                return ToolCall(
                    tool_name=call.tool_name, parameters=normalized_parameters
                )
            return call

        normalized_parameters = dict(call.parameters)
        normalized_parameters["year"] = reference_year
        return ToolCall(tool_name=call.tool_name, parameters=normalized_parameters)

    def _prioritize_and_cap_tool_calls(
        self,
        tool_calls: List[Any],
        *,
        limit: Optional[int] = None,
        preferred_order: Optional[List[str]] = None,
        preserve_input_order: bool = False,
    ) -> List[ToolCall]:
        if not tool_calls:
            return []

        preferred_order = preferred_order or [
            "get_team_summary",
            "get_team_advanced_metrics",
        ]
        preferred_rank = {name: idx for idx, name in enumerate(preferred_order)}

        deduped: List[ToolCall] = []
        seen = set()
        for raw_call in tool_calls:
            coerced_calls = self._coerce_tool_calls(raw_call)
            if not coerced_calls:
                logger.warning(
                    "[Planner] skip invalid tool_call format call_chars=%d",
                    len(str(raw_call)),
                )
                continue
            for call in coerced_calls:
                key = (
                    call.tool_name,
                    json.dumps(call.parameters, ensure_ascii=False, sort_keys=True),
                )
                if key in seen:
                    continue
                seen.add(key)
                deduped.append(call)

        if not preserve_input_order:
            deduped.sort(
                key=lambda c: (
                    preferred_rank.get(c.tool_name, len(preferred_order)),
                    c.tool_name,
                )
            )
        effective_limit = max(1, int(limit or self.fast_path_tool_cap))
        return deduped[:effective_limit]

    def _soft_filter_llm_tool_calls(
        self,
        tool_calls: List[Any],
        *,
        query: str,
        entity_filter: Any,
        planner_mode: str = "default_llm_planner",
    ) -> List[ToolCall]:
        if not tool_calls:
            return []

        filtered: List[ToolCall] = []
        seen = set()
        team_metric_query = self._is_team_metric_query_text(query)
        team_query = (
            self._is_team_analysis_query(query, entity_filter) or team_metric_query
        )
        low_value_for_team = {"get_current_datetime", "get_baseball_season_info"}
        player_focused_tools = {
            "get_career_stats",
            "get_player_stats",
            "get_defensive_stats",
            "get_velocity_data",
            "get_advanced_stats",
            "validate_player",
        }
        team_core_tools = {
            "get_team_summary",
            "get_team_advanced_metrics",
            "get_team_rank",
            "get_team_last_game",
        }
        query_player_names = self._extract_llm_planner_player_names(
            query, entity_filter
        )
        player_name = (
            query_player_names[0]
            if query_player_names
            else self._extract_llm_planner_player_name(entity_filter)
        )
        has_valid_player = bool(query_player_names)
        multi_player_batch_size = 0
        for raw_call in tool_calls:
            if isinstance(raw_call, ToolCall):
                parameters = raw_call.parameters
            elif isinstance(raw_call, dict):
                parameters = raw_call.get("parameters", {})
            else:
                parameters = {}
            if isinstance(parameters, dict):
                multi_player_batch_size = max(
                    multi_player_batch_size,
                    len(self._extract_player_name_batch(parameters)),
                )
        no_explicit_player = not has_valid_player and multi_player_batch_size == 0
        is_career_query = any(
            token in query.lower() for token in ["통산", "커리어", "총"]
        )
        allowed_tools: Optional[set[str]] = None
        preferred_order: List[str] = []
        tool_cap: Optional[int] = None

        if planner_mode == "team_llm_planner":
            allowed_tools = _agent_module().TEAM_LLM_ALLOWED_TOOLS
            preferred_order = [
                "get_team_summary",
                "get_team_advanced_metrics",
                "get_team_rank",
                "get_team_last_game",
            ]
            tool_cap = 2
        elif planner_mode == "player_llm_planner":
            allowed_tools = _agent_module().PLAYER_LLM_ALLOWED_TOOLS
            preferred_order = (
                ["get_career_stats", "get_player_stats", "validate_player"]
                if is_career_query
                else ["get_player_stats", "get_career_stats", "validate_player"]
            )
            tool_cap = max(
                2,
                min(
                    PLAYER_LLM_MULTI_NAME_CAP,
                    max(len(query_player_names), multi_player_batch_size, 1),
                ),
            )

        for raw_call in tool_calls:
            coerced_calls = self._coerce_tool_calls(raw_call)
            if not coerced_calls:
                logger.warning(
                    "[Planner] skip invalid llm tool_call format call_chars=%d",
                    len(str(raw_call)),
                )
                continue
            for call in coerced_calls:
                call = self._apply_reference_year_default(
                    call, query=query, entity_filter=entity_filter
                )
                if allowed_tools is not None and call.tool_name not in allowed_tools:
                    logger.info(
                        "[Planner] drop tool_call outside planner scope mode=%s tool=%s",
                        planner_mode,
                        call.tool_name,
                    )
                    continue
                if team_query and call.tool_name in low_value_for_team:
                    logger.info(
                        "[Planner] drop low-value team tool_call: %s", call.tool_name
                    )
                    continue
                if team_metric_query and call.tool_name == "get_leaderboard":
                    logger.info(
                        "[Planner] drop leaderboard tool_call for team metric query: %s",
                        call.tool_name,
                    )
                    continue
                if (
                    team_query
                    and no_explicit_player
                    and call.tool_name in player_focused_tools
                ):
                    logger.info(
                        "[Planner] drop player-focused tool_call for team query: %s",
                        call.tool_name,
                    )
                    continue
                if (
                    planner_mode == "player_llm_planner"
                    and no_explicit_player
                    and call.tool_name != "validate_player"
                ):
                    logger.info(
                        "[Planner] drop player tool_call without validated player: %s",
                        call.tool_name,
                    )
                    continue

                key = (
                    call.tool_name,
                    json.dumps(call.parameters, ensure_ascii=False, sort_keys=True),
                )
                if key in seen:
                    continue
                seen.add(key)
                filtered.append(call)

        if team_query:
            has_team_core = any(call.tool_name in team_core_tools for call in filtered)
            if not has_team_core:
                team_name = (
                    getattr(entity_filter, "team_id", None)
                    or extract_team(query)
                    or self._detect_team_alias_from_query(query)
                )
                if team_name:
                    year = self._resolve_reference_year(query, entity_filter)
                    fallback_team_calls = self._build_team_fast_path_tool_calls(
                        query, team_name, year
                    )
                    logger.info(
                        "[Planner] replace llm tool_calls with team fallback tools count=%d",
                        len(fallback_team_calls),
                    )
                    return fallback_team_calls

        if planner_mode == "player_llm_planner" and filtered:
            filtered = self._supplement_missing_player_tool_calls(
                filtered,
                query=query,
                entity_filter=entity_filter,
                query_player_names=query_player_names,
                is_career_query=is_career_query,
                tool_cap=tool_cap or 2,
            )

        if planner_mode == "player_llm_planner" and not filtered and query_player_names:
            fallback_tool_name = (
                "get_career_stats" if is_career_query else "get_player_stats"
            )
            fallback_names = query_player_names[: max(1, tool_cap or 2)]
            filtered = []
            for fallback_name in fallback_names:
                fallback_parameters: Dict[str, Any] = {
                    "player_name": fallback_name,
                    "position": getattr(entity_filter, "position_type", None) or "both",
                }
                if fallback_tool_name == "get_player_stats":
                    fallback_parameters["year"] = self._resolve_reference_year(
                        query, entity_filter
                    )
                filtered.append(
                    ToolCall(
                        tool_name=fallback_tool_name,
                        parameters=fallback_parameters,
                    )
                )

        if preferred_order and filtered:
            preferred_rank = {
                tool_name: idx for idx, tool_name in enumerate(preferred_order)
            }
            filtered.sort(
                key=lambda call: (
                    preferred_rank.get(call.tool_name, len(preferred_order)),
                    call.tool_name,
                )
            )
        if tool_cap is not None:
            filtered = filtered[:tool_cap]

        return filtered
