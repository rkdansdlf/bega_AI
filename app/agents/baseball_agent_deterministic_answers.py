"""Deterministic and chat answer builder mixin for BaseballStatisticsAgent.

Extracted from `app/agents/baseball_agent.py` (3rd split) to isolate structured
deterministic answer formatters and chat-mode answer builders while preserving
100% API and monkeypatch compatibility via mixin inheritance.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional

from ..core.entity_extractor import extract_entities_from_query
from ..tools.team_display import replace_team_codes
from .tool_caller import ToolResult

logger = logging.getLogger("app.agents.baseball_agent")


# 개수형 지표는 리더보드 상위권에 0 이 나오면 정상이 아니라 집계 결함일 가능성이 높다.
# 비율형 지표(avg, era 등)와 오름차순 조회는 0 이 정상일 수 있으므로 검사하지 않는다.
_COUNTING_LEADERBOARD_STATS = frozenset(
    {
        "home_runs",
        "hits",
        "rbi",
        "runs",
        "stolen_bases",
        "wins",
        "saves",
        "holds",
        "strikeouts",
    }
)
_LEADERBOARD_QUALITY_TOP_N = 5


def _leaderboard_data_quality_issue(data: Dict[str, Any]) -> Optional[str]:
    """상위 기록이 집계 결함으로 의심되면 사유를 돌려준다. 정상이면 None."""
    stat = str(data.get("stat_name") or "").lower()
    if stat not in _COUNTING_LEADERBOARD_STATS:
        return None
    if str(data.get("sort_order") or "DESC").upper() != "DESC":
        return None
    rows = data.get("leaderboard") or data.get("leaders") or []
    top = rows[:_LEADERBOARD_QUALITY_TOP_N]
    if len(top) < _LEADERBOARD_QUALITY_TOP_N:
        return None
    zero_count = 0
    for row in top:
        try:
            if float(row.get("stat_value")) == 0:
                zero_count += 1
        except (TypeError, ValueError, AttributeError):
            continue
    if zero_count:
        return (
            f"상위 {len(top)}명 중 {zero_count}명의 {stat} 값이 0으로 기록되어 있습니다"
        )
    return None


from .baseball_agent_deterministic_chat_teams import (
    BaseballAgentDeterministicChatTeamsMixin,
)
from .baseball_agent_deterministic_stats import (
    BaseballAgentDeterministicStatsMixin,
)


class BaseballAgentDeterministicAnswerMixin(
    BaseballAgentDeterministicChatTeamsMixin,
    BaseballAgentDeterministicStatsMixin,
):
    def _format_deterministic_metric(self, value: Any) -> str:
        if value is None or value == "":
            return "확인 불가"
        if isinstance(value, float):
            text = f"{value:.3f}"
            if "." in text:
                text = text.rstrip("0").rstrip(".")
            return text
        return str(value)

    def _pick_metric_value(
        self, data: Dict[str, Any], candidate_keys: List[str]
    ) -> Optional[Any]:
        for key in candidate_keys:
            value = data.get(key)
            if value is not None and value != "":
                return value
        return None

    def _shorten_chat_excerpt(self, text: Any, limit: int = 90) -> str:
        raw = str(text or "").strip()
        if not raw:
            return "확인 가능한 내용이 아직 충분히 잡히지 않았습니다."
        normalized = " ".join(raw.split())
        if len(normalized) <= limit:
            return normalized
        return f"{normalized[: limit - 1].rstrip()}…"

    def _format_team_display_name(self, team_value: Any) -> str:
        return self._format_deterministic_metric(
            replace_team_codes(
                team_value,
                team_name_resolver=self._convert_team_id_to_name,
            )
        )

    def _format_win_pct(self, value: Any) -> str:
        try:
            return f"{float(value):.3f}"
        except (TypeError, ValueError):
            return self._format_deterministic_metric(value)

    def _build_chat_reference_answer(
        self, query: str, tool_results: List[ToolResult]
    ) -> Optional[str]:
        bundle_answer = self._build_bundle_reference_answer(
            query,
            tool_results,
            chat_mode=True,
        )
        if bundle_answer:
            return bundle_answer

        comparison_answer = self._build_player_comparison_answer(
            query,
            tool_results,
            chat_mode=True,
        )
        if comparison_answer:
            return comparison_answer

        multi_player_answer = self._build_multi_player_narrative_answer(
            query,
            tool_results,
            chat_mode=True,
        )
        if multi_player_answer:
            logger.info(
                "[BaseballAgent] Using multi-player narrative renderer query_chars=%d",
                len(query),
            )
            return multi_player_answer
        if self._should_defer_incomplete_multi_player_answer(query, tool_results):
            return None

        decision = self._resolve_chat_intent(query, extract_entities_from_query(query))
        registry_answer = self.chat_renderer_registry.render_reference(
            query, tool_results, decision
        )
        if registry_answer:
            return registry_answer

        for result in tool_results:
            if not result.success or not isinstance(result.data, dict):
                continue

            data = result.data

            if "tough_matchups" in data:
                answer = self._build_team_tough_matchup_answer(data, chat_mode=True)
                if answer:
                    return answer

            if "fielding_error_games" in data:
                answer = self._build_team_fielding_error_games_answer(
                    data, chat_mode=True
                )
                if answer:
                    return answer

            if "position_average" in data and "target" in data:
                answer = self._build_position_average_comparison_answer(
                    data, chat_mode=True
                )
                if answer:
                    return answer

            if "batting_stats" in data or "pitching_stats" in data:
                answer = self._build_player_stats_chat_answer(data)
                if answer:
                    return answer

            if "awards" in data:
                answer = self._build_award_chat_answer(data)
                if answer:
                    return answer

            if "leaderboard" in data:
                answer = self._build_leaderboard_chat_answer(query, data)
                if answer:
                    return answer

            if "teams" in data and "team1" in data and "team2" in data:
                answer = self._build_team_comparison_chat_answer(data)
                if answer:
                    return answer

            if "team_metric_leaderboard" in data:
                answer = self._build_team_metric_leaderboard_chat_answer(data)
                if answer:
                    return answer

            if "form_rows" in data:
                answer = self._build_team_form_table_chat_answer(data)
                if answer:
                    return answer

            if "regulations" in data:
                answer = self._build_regulation_chat_answer(query, data)
                if answer:
                    return answer

            if "standings" in data:
                answer = self._build_team_standings_chat_answer(data)
                if answer:
                    return answer

            if "games" in data and "start_date" in data and "end_date" in data:
                answer = self._build_schedule_range_chat_answer(data)
                if answer:
                    return answer

            if "games" in data and "date" in data:
                answer = self._build_games_by_date_chat_answer(data)
                if answer:
                    return answer

            if "team_name" in data and (
                data.get("team_rank") is not None or data.get("season_rank") is not None
            ):
                answer = self._build_team_rank_chat_answer(data)
                if answer:
                    return answer

            if data.get("found") is False:
                continue

            if "winner_team_name" in data and "series_type" in data:
                answer = self._build_korean_series_winner_chat_answer(data)
                if answer:
                    return answer

            if "last_game_date" in data or "final_date" in data:
                answer = self._build_team_last_game_date_chat_answer(data)
                if answer:
                    return answer

        return None

    def _build_chat_low_data_answer(
        self, query: str, tool_results: List[ToolResult]
    ) -> str:
        decision = self._resolve_chat_intent(query, extract_entities_from_query(query))
        return self.chat_renderer_registry.render_low_data(
            query, tool_results, decision
        )

    def _build_structured_deterministic_answer(
        self, query: str, tool_results: List[ToolResult]
    ) -> Optional[str]:
        bundle_answer = self._build_bundle_reference_answer(
            query,
            tool_results,
            chat_mode=False,
        )
        if bundle_answer:
            return bundle_answer

        comparison_answer = self._build_player_comparison_answer(
            query,
            tool_results,
            chat_mode=False,
        )
        if comparison_answer:
            return comparison_answer

        multi_player_answer = self._build_multi_player_narrative_answer(
            query,
            tool_results,
            chat_mode=False,
        )
        if multi_player_answer:
            return multi_player_answer
        if self._should_defer_incomplete_multi_player_answer(query, tool_results):
            return None

        for result in tool_results:
            if not result.success or not isinstance(result.data, dict):
                continue

            data = result.data

            if "tough_matchups" in data:
                answer = self._build_team_tough_matchup_answer(data, chat_mode=False)
                if answer:
                    return answer

            if "fielding_error_games" in data:
                answer = self._build_team_fielding_error_games_answer(
                    data, chat_mode=False
                )
                if answer:
                    return answer

            if "position_average" in data and "target" in data:
                answer = self._build_position_average_comparison_answer(
                    data, chat_mode=False
                )
                if answer:
                    return answer

            if "batting_stats" in data or "pitching_stats" in data:
                answer = self._build_player_stats_answer(data)
                if answer:
                    return answer

            if "awards" in data:
                answer = self._build_award_answer(data)
                if answer:
                    return answer

            if "leaderboard" in data:
                answer = self._build_leaderboard_answer(data)
                if answer:
                    return answer

            if "team_metric_leaderboard" in data:
                answer = self._build_team_metric_leaderboard_chat_answer(data)
                if answer:
                    return answer

            if "teams" in data and "team1" in data and "team2" in data:
                answer = self._build_team_comparison_chat_answer(data)
                if answer:
                    return answer

            if "form_rows" in data:
                answer = self._build_team_form_table_chat_answer(data)
                if answer:
                    return answer

            if "regulations" in data:
                answer = self._build_regulation_answer(data)
                if answer:
                    return answer

            if "standings" in data:
                answer = self._build_team_standings_chat_answer(data)
                if answer:
                    return answer

            if "games" in data and "start_date" in data and "end_date" in data:
                answer = self._build_schedule_range_chat_answer(data)
                if answer:
                    return answer

            if "games" in data and "date" in data:
                answer = self._build_games_by_date_answer(data)
                if answer:
                    return answer

            if "team_name" in data and (
                data.get("team_rank") is not None or data.get("season_rank") is not None
            ):
                answer = self._build_team_rank_answer(data)
                if answer:
                    return answer

            if data.get("found") is False:
                continue

            if "last_game_date" in data:
                answer = self._build_team_last_game_date_answer(data)
                if answer:
                    return answer

        return None

    def _build_answer_generation_recovery_answer(
        self,
        query: str,
        tool_results: List[ToolResult],
        context: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        persona = context.get("persona") if isinstance(context, dict) else None
        planner_mode = (
            str(context.get("planner_mode", "")) if isinstance(context, dict) else ""
        )

        if planner_mode == "fast_path":
            fast_path_answer = self._build_fast_path_answer(
                query,
                tool_results,
                chat_mode=(persona == "chat"),
            )
            if fast_path_answer:
                if persona == "chat":
                    fast_path_answer = self._normalize_chatbot_answer_text(
                        fast_path_answer
                    )
                return {"answer": fast_path_answer, "verified": True}

        if persona == "chat":
            chat_reference_answer = self._build_chat_reference_answer(
                query, tool_results
            )
            if chat_reference_answer:
                return {"answer": chat_reference_answer, "verified": True}

        deterministic_answer = self._build_structured_deterministic_answer(
            query, tool_results
        )
        if deterministic_answer:
            if persona == "chat":
                deterministic_answer = self._normalize_chatbot_answer_text(
                    deterministic_answer
                )
            return {"answer": deterministic_answer, "verified": True}

        if not self._has_meaningful_tool_results(tool_results):
            if persona == "chat":
                return {
                    "answer": self._build_chat_low_data_answer(query, tool_results),
                    "verified": False,
                }
            return {
                "answer": (
                    "현재 연결된 자료만으로는 질문에 대해 확인된 답을 만들지 못했습니다.\n\n"
                    "추정하지 않고 확인된 범위에서만 말씀드리겠습니다."
                ),
                "verified": False,
            }

        return None

    def _build_direct_leaderboard_answer(
        self,
        query: str,
        tool_results: List[ToolResult],
        context: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """채팅 응답에서 리더보드 도구 결과가 있으면 결정적 렌더링 답변을 돌려준다."""
        if not isinstance(context, dict) or context.get("persona") != "chat":
            return None
        for result in tool_results:
            if not result.success or not isinstance(result.data, dict):
                continue
            if "leaderboard" not in result.data:
                continue
            answer = self._build_leaderboard_chat_answer(query, result.data)
            if answer:
                return answer
        return None
