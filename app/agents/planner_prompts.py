"""LLM planner prompt builders for BaseballStatisticsAgent."""

from __future__ import annotations

from typing import List

PLAYER_LLM_MULTI_NAME_CAP = 4


class PlannerPromptMixin:
    def _build_team_llm_planner_prompt(
        self,
        *,
        query_text: str,
        current_date: str,
        current_year: int,
        team_name: str,
        entity_context: str,
    ) -> str:
        return (
            "너는 KBO 도구 라우터다. JSON 한 줄만 출력한다.\n"
            "목표: 팀 분석 질문에 필요한 최소 도구만 계획한다.\n"
            "규칙: "
            "tool_calls 최대 2개. "
            "허용 도구: get_team_summary, get_team_advanced_metrics, get_team_rank, get_team_last_game. "
            "우선순위: get_team_summary, get_team_advanced_metrics. "
            "선수명이 없으면 선수 도구 금지. "
            "parameters.year는 질문 연도 없으면 기본 시즌 연도 사용.\n"
            "출력: "
            '{"analysis":"짧게","tool_calls":[{"tool_name":"...","parameters":{}}],"expected_result":"짧게"}'
            "\n"
            "analysis와 expected_result는 12자 이내로 짧게 쓰고 설명문은 금지한다.\n"
            f"현재 날짜: {current_date}\n"
            f"기본 시즌 연도: {current_year}\n"
            f"팀: {team_name}\n"
            f"질문: {query_text}{entity_context}\n"
        )

    def _build_player_llm_planner_prompt(
        self,
        *,
        query_text: str,
        current_date: str,
        current_year: int,
        player_name: str,
        player_names: List[str],
        entity_context: str,
    ) -> str:
        prefers_career = any(
            token in query_text.lower() for token in ["통산", "커리어", "총"]
        )
        primary_tool = "get_career_stats" if prefers_career else "get_player_stats"
        secondary_tool = "get_player_stats" if prefers_career else "get_career_stats"
        tool_call_cap = max(2, min(PLAYER_LLM_MULTI_NAME_CAP, len(player_names or [])))
        multi_player_rules = ""
        player_scope_line = f"선수: {player_name}\n"
        if len(player_names) >= 2:
            joined_player_names = ", ".join(player_names)
            multi_player_rules = (
                f"질문 등장 선수: {joined_player_names}. "
                "여러 선수 질문이면 각 선수마다 별도 tool_call을 만든다. "
                "player_names 배열은 금지하고 각 tool_call에는 player_name 하나만 넣는다. "
                "질문에 나온 선수명을 누락하지 마라. "
            )
            player_scope_line = f"선수들: {joined_player_names}\n"
        return (
            "너는 KBO 도구 라우터다. JSON 한 줄만 출력한다.\n"
            "목표: 선수 분석 질문에 필요한 최소 도구만 계획한다.\n"
            "규칙: "
            f"tool_calls 최대 {tool_call_cap}개. "
            "허용 도구: validate_player, get_player_stats, get_career_stats. "
            f"우선순위: {primary_tool}, {secondary_tool}. "
            "이름이 불확실할 때만 validate_player 사용. "
            "통산/커리어/총 질문이면 get_career_stats 우선. "
            "그 외에는 get_player_stats 우선, year는 질문 연도 없으면 기본 시즌 연도 사용. "
            "팀/리더보드/규정/문서 검색 도구는 금지. "
            f"{multi_player_rules}\n"
            "출력: "
            '{"analysis":"짧게","tool_calls":[{"tool_name":"...","parameters":{}}],"expected_result":"짧게"}'
            "\n"
            "analysis와 expected_result는 12자 이내로 짧게 쓰고 설명문은 금지한다.\n"
            f"현재 날짜: {current_date}\n"
            f"기본 시즌 연도: {current_year}\n"
            f"{player_scope_line}"
            f"질문: {query_text}{entity_context}\n"
        )
