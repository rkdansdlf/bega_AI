"""ChatIntentRouter 분석·일정·선수 검증/비교 도구 호출 번들 빌더 믹스인."""

from __future__ import annotations

from typing import Any, Optional

from .tool_caller import ToolCall


class ChatIntentBuildersMixin:
    def _build_team_analysis_bundle_tool_calls(
        self,
        *,
        query_lower: str,
        team_name: Optional[str],
        extracted_date: Optional[str],
        season_year: int,
    ) -> list[ToolCall]:
        if not team_name:
            return []
        if not self._is_team_analysis_query(query_lower, team_name, extracted_date):
            return []

        has_recent_scope = any(
            token in query_lower
            for token in [
                "최근",
                "5경기",
                "10경기",
                "흐름",
                "페이스",
                "폼",
                "요즘",
                "살아난",
                "식은",
                "올라오는",
                "내려가는",
            ]
        )
        has_bullpen_scope = any(
            token in query_lower for token in ["불펜", "필승조", "갈아", "퍼진"]
        )
        if not (has_recent_scope and has_bullpen_scope):
            return []

        recent_limit = 10 if "10경기" in query_lower else 5
        return [
            ToolCall(
                "get_team_summary",
                {"team_name": team_name, "year": season_year},
            ),
            ToolCall(
                "get_team_advanced_metrics",
                {"team_name": team_name, "year": season_year},
            ),
            ToolCall(
                "get_recent_games_by_team",
                {
                    "team_name": team_name,
                    "year": season_year,
                    "limit": recent_limit,
                },
            ),
        ]

    def _build_schedule_bundle_tool_calls(
        self,
        *,
        query_lower: str,
        extracted_date: Optional[str],
        game_id: Optional[str],
        team_name: Optional[str],
    ) -> list[ToolCall]:
        if not extracted_date and not game_id:
            return []

        wants_schedule = any(
            token in query_lower for token in ["경기", "일정", "몇 시", "몇시"]
        )
        wants_lineup = any(
            token in query_lower for token in ["라인업", "선발", "스타팅", "타순"]
        )
        wants_box_score = (
            self._is_box_score_query(query_lower)
            or self._is_game_flow_narrative_query(query_lower)
            or any(token in query_lower for token in ["스코어", "점수", "결과"])
        )

        if not wants_lineup or not (wants_schedule or wants_box_score):
            return []

        tool_calls: list[ToolCall] = []
        if extracted_date:
            schedule_params: dict[str, Any] = {"date": extracted_date}
            if team_name:
                schedule_params["team"] = team_name
            tool_calls.append(ToolCall("get_games_by_date", schedule_params))

        lineup_params: dict[str, Any] = {}
        if game_id:
            lineup_params["game_id"] = game_id
        elif extracted_date:
            lineup_params["date"] = extracted_date
            if team_name:
                lineup_params["team_name"] = team_name
        tool_calls.append(ToolCall("get_game_lineup", lineup_params))

        box_score_params: dict[str, Any] = {}
        if game_id:
            box_score_params["game_id"] = game_id
        elif extracted_date:
            box_score_params["date"] = extracted_date
        tool_calls.append(ToolCall("get_game_box_score", box_score_params))
        return tool_calls

    def _build_player_validation_bundle_tool_calls(
        self,
        *,
        query_lower: str,
        player_name: Optional[str],
        season_year: int,
        explicit_metric: Optional[tuple[str, str]],
    ) -> list[ToolCall]:
        if not player_name or not explicit_metric:
            return []
        if not self._is_player_lookup_query(query_lower):
            return []
        if not any(
            token in query_lower
            for token in ["순위", "몇 위", "몇위", "랭킹", "리더보드"]
        ):
            return []

        position, stat_name = explicit_metric
        return [
            ToolCall(
                "validate_player",
                {"player_name": player_name, "year": season_year},
            ),
            ToolCall(
                "get_player_stats",
                {
                    "player_name": player_name,
                    "year": season_year,
                    "position": position,
                },
            ),
            ToolCall(
                "get_leaderboard",
                {
                    "stat_name": stat_name,
                    "year": season_year,
                    "position": position,
                    "limit": 5,
                },
            ),
        ]

    def _build_player_comparison_tool_calls(
        self,
        *,
        query: str,
        query_lower: str,
        season_year: int,
    ) -> list[ToolCall]:
        if not self._is_player_comparison_query(query_lower):
            return []

        compared_players = self._extract_player_comparison_names(query)
        if not compared_players:
            return []

        player1, player2 = compared_players
        comparison_type = (
            "career"
            if any(token in query_lower for token in ["통산", "커리어", "career"])
            else "season"
        )
        parameters: dict[str, Any] = {
            "player1": player1,
            "player2": player2,
            "comparison_type": comparison_type,
            "position": self._resolve_player_lookup_position(query_lower),
        }
        if comparison_type == "season":
            parameters["year"] = season_year
        return [ToolCall("compare_players", parameters)]
