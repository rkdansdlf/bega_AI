"""Query helpers, intent-to-plan mapping, presentation, and WPA tool wrappers mixin for BaseballStatisticsAgent.

Extracted from `app/agents/baseball_agent.py` (Phase 1 / 6th split) to isolate:
- Chitchat detection and responses
- Team alias and team metric query detection
- Reference year resolution and intent-to-plan conversion
- Visualization payloads, answer token resolution, and invalid season year plan
- WPA leader/clutch/player tool wrapper methods

Clock calls (`kst_now`, `kst_today`) are always resolved through `baseball_agent`
so `tests/test_baseball_agent_mixin_clock.py` and test clock freezing continue to work.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional

from ..core.entity_extractor import (
    build_invalid_season_year_message,
    extract_entities_from_query,
    extract_team,
)
from .chat_intent_router import ChatIntent, IntentDecision
from .tool_caller import ToolResult

logger = logging.getLogger("app.agents.baseball_agent")


def _agent_module():
    from . import baseball_agent as _ba

    return _ba


class BaseballAgentQueryHelpersMixin:
    def _is_chitchat(self, query: str) -> bool:
        """간단한 일상 대화인지 키워드 기반으로 확인합니다."""
        query_lower = query.lower().strip()

        # 야구 관련 키워드가 있으면 일상 대화 아님
        baseball_keywords = [
            "우승",
            "챔피언",
            "선수",
            "팀",
            "경기",
            "시즌",
            "년",
            "성적",
            "기록",
            "통산",
            "타율",
            "홈런",
            "투수",
            "타자",
        ]

        if any(keyword in query_lower for keyword in baseball_keywords):
            return False

        # 선수 관련 질문 패턴 ("김도영이 누구야" 같은 질문)
        import re

        if re.search(r"[가-힣]{2,4}(이가|이는|이)?\s*(누구|뭐)", query_lower):
            return False

        # 일상 대화 키워드
        chitchat_keywords = ["안녕", "고마워", "반가워", "도움", "기능"]

        return any(keyword in query_lower for keyword in chitchat_keywords)

    def _get_chitchat_response(self, query: str) -> Optional[str]:
        """미리 정의된 일상 대화 응답을 반환합니다."""
        query_lower = query.lower()
        if "안녕" in query_lower:
            return "안녕하세요! 저는 KBO 리그 데이터 분석가 BEGA입니다. 야구에 대해 궁금한 점이 있으시면 무엇이든 물어보세요!"
        if "누구" in query_lower or "이름이" in query_lower:
            return "저는 KBO 리그 전문 데이터 분석가 'BEGA'입니다. 선수 기록, 경기 결과, 리그 규정 등 야구에 대한 모든 것을 알려드릴 수 있습니다."
        if "고마워" in query_lower:
            return "천만에요! 더 궁금한 점이 있으시면 언제든지 다시 물어보세요."
        if "도움" in query_lower or "기능" in query_lower:
            return """저는 KBO 리그와 관련된 다양한 질문에 답변할 수 있어요. 예를 들어, 다음과 같이 질문해보세요.
- "어제 LG 경기 결과 알려줘"
- "김도영 2024년 성적은 어땠어?"
- "ABS 규정에 대해 설명해줘"
"""
        return None

    def _detect_team_alias_from_query(self, query: str) -> Optional[str]:
        query_upper = (query or "").upper()
        if "KIA" in query_upper or "기아" in query:
            return "KIA"
        if "LG" in query_upper:
            return "LG"
        if "SSG" in query_upper:
            return "SSG"
        if "KT" in query_upper:
            return "KT"
        if "NC" in query_upper:
            return "NC"
        if "키움" in query:
            return "키움"
        if "두산" in query:
            return "두산"
        if "한화" in query:
            return "한화"
        if "롯데" in query:
            return "롯데"
        if "삼성" in query:
            return "삼성"
        return None

    def _is_team_analysis_query(self, query: str, entity_filter: Any) -> bool:
        decision = self._resolve_chat_intent(query, entity_filter)
        return decision.intent == ChatIntent.TEAM_ANALYSIS

    def _is_team_metric_query_text(self, query: str) -> bool:
        query_lower = query.lower()
        team_name = extract_team(query) or self._detect_team_alias_from_query(query)
        if not team_name:
            return False
        if any(token in query_lower for token in ["팀 내", "팀내"]):
            return False
        if any(
            token in query_lower
            for token in [
                "1위",
                "2위",
                "3위",
                "상위",
                "리더",
                "누가",
                "누구",
                "최고",
                "제일",
                "가장",
            ]
        ):
            return False
        return any(token in query_lower for token in ["팀", "구단"]) and any(
            token in query_lower
            for token in [
                "타율",
                "ops",
                "평균자책",
                "평균 자책",
                "평균자책점",
                "방어율",
                "era",
                "홈런",
                "타점",
            ]
        )

    def _resolve_reference_year(self, query: str, entity_filter: Any) -> int:
        now = _agent_module().kst_now()
        current_year = now.year

        extracted_year = getattr(entity_filter, "season_year", None)
        if isinstance(extracted_year, int):
            return extracted_year

        query_lower = query.lower()
        if "재작년" in query_lower:
            return current_year - 2
        if "작년" in query_lower:
            return current_year - 1

        if any(word in query_lower for word in ["올해", "이번 시즌"]):
            return current_year

        if now.month <= 3:
            return current_year - 1
        return current_year

    def _resolve_chat_intent(self, query: str, entity_filter: Any) -> IntentDecision:
        return self.chat_intent_router.resolve(query, entity_filter)

    def _intent_decision_to_plan(
        self, decision: IntentDecision
    ) -> Optional[Dict[str, Any]]:
        tool_calls = self._prioritize_and_cap_tool_calls(
            decision.tool_calls,
            limit=3 if decision.planner_mode == "fast_path_bundle" else None,
            preserve_input_order=decision.planner_mode == "fast_path_bundle",
        )
        if decision.direct_answer:
            return {
                "analysis": decision.analysis,
                "tool_calls": tool_calls,
                "confidence": decision.confidence,
                "intent": decision.intent.value,
                "planner_mode": decision.planner_mode,
                "search_keywords": [],
                "error": None,
                "direct_answer": decision.direct_answer,
                "grounding_mode": decision.grounding_mode,
                "source_tier": decision.source_tier,
                "fallback_reason": decision.fallback_reason,
            }
        if not tool_calls or decision.intent == ChatIntent.UNKNOWN:
            return None
        return {
            "analysis": decision.analysis,
            "tool_calls": tool_calls,
            "confidence": decision.confidence,
            "intent": decision.intent.value,
            "planner_mode": decision.planner_mode,
            "search_keywords": [],
            "error": None,
            "grounding_mode": decision.grounding_mode,
            "source_tier": decision.source_tier,
            "fallback_reason": decision.fallback_reason,
        }

    def _generate_visualizations(
        self, tool_results: List[ToolResult]
    ) -> List[Dict[str, Any]]:
        """도구 실행 결과를 바탕으로 프론트엔드용 시각화 데이터를 생성합니다."""
        viz_list = []

        for res in tool_results:
            if not res.success or not res.data:
                continue

            # 1. 승부 예측 (Match Prediction) -> 확률형 차트
            if "win_probability" in res.data and "predicted_winner" in res.data:
                viz_list.append(
                    {
                        "type": "match_prediction",
                        "title": "승부 예측 결과",
                        "data": {
                            "winner": res.data.get("predicted_winner"),
                            "probability": res.data.get("win_probability"),
                            "pitcher": res.data.get("pitcher"),
                            "batter": res.data.get("batter"),
                            "history": res.data.get("head_to_head_summary"),
                        },
                    }
                )

            # 2. 불펜 현황 (Bullpen Status) -> 상태 리스트/게이지
            if "bullpen_status" in res.data:
                viz_list.append(
                    {
                        "type": "bullpen_status",
                        "title": f"{res.data.get('team', '')} 불펜 가용성",
                        "data": {
                            "team": res.data.get("team"),
                            "status_list": res.data.get("bullpen_status"),
                        },
                    }
                )

            # 3. WPA (Win Probability) -> 게이지/텍스트
            if "predicted_winner" in res.data and "win_probability" in res.data:
                pass
            elif "win_probability" in res.data and isinstance(
                res.data.get("percent"), str
            ):
                viz_list.append(
                    {
                        "type": "wpa_gauge",
                        "title": "승리 확률",
                        "data": {
                            "probability": res.data.get("win_probability"),
                            "label": res.data.get("percent"),
                        },
                    }
                )

        return viz_list

    def _resolve_answer_max_tokens(
        self, query: str, tool_results: List[ToolResult]
    ) -> Optional[int]:
        """최종 답변 max_tokens를 질문 유형별로 동적 계산합니다."""
        if not self.chat_dynamic_token_enabled:
            return None

        entity_filter = extract_entities_from_query(query)
        if self._is_team_analysis_query(query, entity_filter):
            return self.chat_answer_max_tokens_team

        has_heavy_rows = False
        for result in tool_results:
            if not result.success or not isinstance(result.data, dict):
                continue
            for key in ("results", "players", "games", "rows", "leaders"):
                value = result.data.get(key)
                if isinstance(value, list) and len(value) > 4:
                    has_heavy_rows = True
                    break
            if has_heavy_rows:
                break

        long_keywords = ("상세", "자세히", "비교", "분석", "리포트", "전체", "추세")
        if has_heavy_rows or len(query) > 45 or any(k in query for k in long_keywords):
            return self.chat_answer_max_tokens_long
        return self.chat_answer_max_tokens_short

    @staticmethod
    def _build_invalid_season_year_plan(year: int) -> Dict[str, Any]:
        answer = build_invalid_season_year_message(year)
        return {
            "analysis": answer,
            "direct_answer": answer,
            "tool_calls": [],
            "expected_result": "",
            "error": None,
            "verified": False,
            "planner_mode": "invalid_explicit_season_year",
            "grounding_mode": "unsupported",
            "source_tier": "none",
            "fallback_reason": "invalid_explicit_season_year",
        }

    async def _tool_get_player_wpa_leaders(
        self, year: int = None, limit: int = 10, team_name: str = None
    ) -> ToolResult:
        """WPA 순위 조회 도구 wrapper"""
        if year is None:
            import datetime

            year = _agent_module().kst_today().year

        try:
            result = await self.db_query_tool.get_player_wpa_leaders(
                year=year, limit=limit, team_name=team_name
            )
            return ToolResult(
                success=True,
                data=result,
                message=f"{year}년 WPA 순위를 성공적으로 조회했습니다.",
            )
        except Exception as e:
            logger.error(
                "Error in _tool_get_player_wpa_leaders: error_type=%s", type(e).__name__
            )
            return ToolResult(
                success=False, data={}, message=f"WPA 순위 조회 실패: {e}"
            )

    async def _tool_get_clutch_moments(
        self, game_id: str, limit: int = 5
    ) -> ToolResult:
        """승부처 조회 도구 wrapper"""
        try:
            result = await self.db_query_tool.get_clutch_moments(
                game_id=game_id, limit=limit
            )
            return ToolResult(
                success=True,
                data=result,
                message=f"경기 {game_id}의 결정적 순간들을 성공적으로 조회했습니다.",
            )
        except Exception as e:
            logger.error(
                "Error in _tool_get_clutch_moments: error_type=%s", type(e).__name__
            )
            return ToolResult(success=False, data={}, message=f"승부처 조회 실패: {e}")

    async def _tool_get_player_wpa_stats(
        self, player_name: str, year: int = None
    ) -> ToolResult:
        """선수별 WPA 통계 조회 도구 wrapper"""
        if year is None:
            import datetime

            year = _agent_module().kst_today().year

        try:
            result = await self.db_query_tool.get_player_wpa_stats(
                player_name=player_name, year=year
            )
            return ToolResult(
                success=True,
                data=result,
                message=f"{year}년 {player_name} 선수의 WPA 통계를 성공적으로 조회했습니다.",
            )
        except Exception as e:
            logger.error(
                "Error in _tool_get_player_wpa_stats: error_type=%s", type(e).__name__
            )
            return ToolResult(
                success=False, data={}, message=f"선수 WPA 통계 조회 실패: {e}"
            )
