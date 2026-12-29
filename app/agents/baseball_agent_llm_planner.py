"""LLM query planning and tool-call orchestration mixin for BaseballStatisticsAgent.

Extracted from `app/agents/baseball_agent.py` (Phase 2 / 7th split) to isolate
`_analyze_query_and_plan_tools` and `_analyze_query_with_llm` while preserving
100% API, clock-freeze, and monkeypatch compatibility via mixin inheritance.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import datetime
from typing import Any, Dict

from ..core.entity_extractor import extract_entities_from_query
from ..tools.game_query import parse_strict_iso_date
from .chat_intent_router import ChatIntentRouter
from .tool_caller import ToolCall

logger = logging.getLogger("app.agents.baseball_agent")


def _agent_module():
    from . import baseball_agent as _ba

    return _ba


class BaseballAgentLlmPlannerMixin:
    async def _analyze_query_and_plan_tools(
        self, query: str, context: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        질문 분석 진입점.
        - 팀 분석 패턴이면 Fast-Path(규칙 기반) 적용
        - 그 외에는 기존 LLM 분석 경로 사용
        """
        if context is None:
            context = {}
        elif not isinstance(context, dict):
            context = {}

        entity_filter = extract_entities_from_query(query)
        if entity_filter.invalid_season_year is not None:
            return self._build_invalid_season_year_plan(
                entity_filter.invalid_season_year
            )

        fast_path_plan = self._build_fast_path_plan(query, entity_filter, context)
        if fast_path_plan:
            logger.info(
                "[PlannerDecision] mode=%s team_query=%s tool_count=%d",
                fast_path_plan.get("planner_mode", "fast_path"),
                self._is_team_analysis_query(query, entity_filter),
                len(fast_path_plan.get("tool_calls", [])),
            )
            return fast_path_plan

        cached_plan = self._get_cached_planner_plan(query, context)
        if cached_plan is not None:
            logger.info(
                "[PlannerDecision] mode=%s cache_hit=true tool_count=%d",
                cached_plan.get("planner_mode", "default_llm_planner"),
                len(cached_plan.get("tool_calls", [])),
            )
            return cached_plan

        llm_analysis_started = datetime.now()
        llm_plan = await self._analyze_query_with_llm(query, context)
        analysis_ms = round(
            (datetime.now() - llm_analysis_started).total_seconds() * 1000, 2
        )
        if "planner_mode" not in llm_plan:
            llm_plan["planner_mode"] = "default_llm_planner"
        llm_plan["analysis_ms"] = analysis_ms
        original_count = len(llm_plan.get("tool_calls", []))
        llm_plan["tool_calls"] = self._soft_filter_llm_tool_calls(
            llm_plan.get("tool_calls", []),
            query=query,
            entity_filter=entity_filter,
            planner_mode=llm_plan["planner_mode"],
        )
        logger.info(
            "[PlannerDecision] mode=%s team_query=%s tool_count=%d->%d",
            llm_plan["planner_mode"],
            self._is_team_analysis_query(query, entity_filter),
            original_count,
            len(llm_plan.get("tool_calls", [])),
        )
        self._store_planner_plan_cache(query, context, llm_plan)
        return llm_plan

    async def _analyze_query_with_llm(
        self, query: str, context: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        사용자 질문을 분석하고 필요한 도구 호출을 계획합니다.
        '작년', '올해' 등 상대적인 시간 표현을 미리 처리합니다.
        """
        logger.info(
            "[BaseballAgent] Analyzing query for tool planning query_chars=%d",
            len(query),
        )

        # 시간 표현 전처리
        now = _agent_module().kst_now()
        current_year = now.year
        current_date = now.strftime("%Y년 %m월 %d일")
        # 시간 표현 전처리 (프롬프트에서 처리하므로 파이썬 측 치환 로직 제거)
        processed_query = query

        # LLM을 사용하여 질문을 분석하고 도구 사용 계획 수립

        # 0. 엔티티 추출 (LLM 호출 전)
        from ..core.entity_extractor import extract_entities_from_query

        entity_filter = extract_entities_from_query(processed_query)
        if entity_filter.invalid_season_year is not None:
            return self._build_invalid_season_year_plan(
                entity_filter.invalid_season_year
            )

        if ChatIntentRouter._is_team_standings_table_query(processed_query.lower()):
            standings_year = self._resolve_reference_year(
                processed_query, entity_filter
            )
            return {
                "analysis": "전체 팀 순위표 질문으로 판단되어 standings fast-path를 사용합니다.",
                "tool_calls": [
                    ToolCall(
                        "get_team_standings",
                        {"year": standings_year},
                    )
                ],
                "expected_result": "팀별 순위, 승패, 승률, 승차",
                "error": None,
                "planner_mode": "fast_path",
            }

        # 추출된 엔티티를 프롬프트에 제공할 컨텍스트로 포맷팅
        entity_context_parts = []
        if entity_filter.season_year:
            entity_context_parts.append(f"- 연도: {entity_filter.season_year}년")
        query_player_names = self._extract_llm_planner_player_names(
            processed_query, entity_filter
        )
        if len(query_player_names) >= 2:
            entity_context_parts.append(
                f"- 선수명 목록: {', '.join(query_player_names)}"
            )
        elif entity_filter.player_name:
            entity_context_parts.append(f"- 선수명: {entity_filter.player_name}")
        if entity_filter.team_id:
            entity_context_parts.append(f"- 팀명: {entity_filter.team_id}")
        if entity_filter.stat_type:
            entity_context_parts.append(f"- 통계 지표: {entity_filter.stat_type}")
        if entity_filter.league_type:
            entity_context_parts.append(f"- 리그 타입: {entity_filter.league_type}")

        entity_context = ""
        if entity_context_parts:
            entity_context = "\n힌트: " + ", ".join(entity_context_parts)

        query_text = processed_query  # 전처리된 쿼리 사용
        analysis_prompt, planner_mode = self._select_llm_planner_prompt(
            query_text=query_text,
            query=query,
            entity_filter=entity_filter,
            current_date=current_date,
            current_year=current_year,
            entity_context=entity_context,
        )
        logger.info(
            "[Planner] selected llm planner mode=%s query_chars=%d",
            planner_mode,
            len(query_text),
        )

        try:
            # LLM 호출하여 분석 결과 받기
            analysis_messages = [{"role": "user", "content": analysis_prompt}]
            analysis_max_tokens = self._resolve_llm_planner_max_tokens(planner_mode)
            analysis_timeout_seconds = self._resolve_llm_planner_timeout_seconds(
                planner_mode
            )
            planner_model_override = self._resolve_planner_model_override(planner_mode)
            logger.info(
                "[Planner] mode=%s prompt_chars=%d max_tokens=%s timeout=%.1fs model=%s",
                planner_mode,
                len(analysis_prompt),
                analysis_max_tokens,
                analysis_timeout_seconds,
                planner_model_override or "default",
            )

            # 스트리밍 API인 경우 전체 응답을 모아서 처리
            raw_response = ""
            try:
                async with asyncio.timeout(analysis_timeout_seconds):
                    async for chunk in self._call_llm_stream(
                        analysis_messages,
                        max_tokens=analysis_max_tokens,
                        model_override=planner_model_override,
                        usage_role="planner",
                    ):
                        if chunk:
                            raw_response += chunk
            except TimeoutError:
                logger.warning(
                    "[Planner] timeout mode=%s timeout=%.1fs query_chars=%d",
                    planner_mode,
                    analysis_timeout_seconds,
                    len(query_text),
                )
                return {
                    "analysis": "",
                    "tool_calls": [],
                    "expected_result": "",
                    "error": "질문 분석 오류: planner timeout",
                    "planner_mode": planner_mode,
                }

            logger.info(
                "[BaseballAgent] Planner response received response_chars=%d",
                len(raw_response),
            )

            # JSON 블록 추출 (```json ... ``` 형태인 경우)
            if "```json" in raw_response:
                start = raw_response.find("```json") + 7
                end = raw_response.find("```", start)
                json_content = (
                    raw_response[start:end].strip()
                    if end != -1
                    else raw_response[start:].strip()
                )
            elif raw_response.strip().startswith("{"):
                json_content = raw_response.strip()
            else:
                # JSON이 아닌 응답인 경우 기본 분석 제공
                logger.warning(
                    f"[BaseballAgent] Non-JSON response, providing fallback analysis"
                )
                return {
                    "analysis": f"'{query}' 질문을 리더보드로 분석",
                    "tool_calls": [
                        ToolCall(
                            tool_name="get_leaderboard",
                            parameters={
                                "stat_name": "ops",
                                "year": self._resolve_reference_year(
                                    query, entity_filter
                                ),
                                "position": "batting",
                                "limit": 10,
                            },
                        )
                    ],
                    "expected_result": "상위 타자 순위",
                    "error": None,
                    "planner_mode": planner_mode,
                }

            # JSON 파싱
            try:
                cleaned_json = _agent_module().clean_json_response(json_content)
                analysis_data = json.loads(cleaned_json)

                # --- Year Correction Logic ---
                try:
                    from ..core.entity_extractor import extract_entities_from_query

                    entity_filter = extract_entities_from_query(query)
                    now = _agent_module().kst_now()
                    current_year = now.year

                    # 작년 등 추출된 과거 연도를 planner가 현재 연도로 바꾸는 경우를 보정합니다.
                    if entity_filter.season_year:
                        extracted_year = entity_filter.season_year
                        for call_data in analysis_data.get("tool_calls", []):
                            params = call_data.get("parameters", {})
                            if "year" in params:
                                llm_year = params["year"]
                                if isinstance(llm_year, str) and llm_year.isdigit():
                                    llm_year = int(llm_year)
                                    params["year"] = llm_year
                                if (
                                    isinstance(llm_year, int)
                                    and llm_year >= current_year
                                    and extracted_year < current_year
                                ):
                                    logger.info(
                                        f"[BaseballAgent] Correcting year {llm_year} -> {extracted_year} based on entity extraction"
                                    )
                                    params["year"] = extracted_year
                                elif (
                                    isinstance(llm_year, int)
                                    and llm_year == current_year
                                    and now.month <= 3
                                    and call_data.get("tool_name")
                                    in {
                                        "get_leaderboard",
                                        "get_player_stats",
                                        "get_team_summary",
                                        "get_team_rank",
                                    }
                                    and extracted_year == current_year
                                    and not any(
                                        word in query
                                        for word in [
                                            "내년",
                                            "다가오는",
                                            "올해",
                                            "이번 시즌",
                                            str(current_year),
                                        ]
                                    )
                                ):
                                    logger.info(
                                        "[BaseballAgent] Using the latest completed season %s for an unqualified preseason query",
                                        current_year - 1,
                                    )
                                    params["year"] = current_year - 1

                    elif now.month <= 3:
                        # 연도 표현이 없는 시즌 통계 질문은 완료된 최신 시즌을 기본으로 합니다.
                        for call_data in analysis_data.get("tool_calls", []):
                            params = call_data.get("parameters", {})
                            llm_year = params.get("year")
                            if isinstance(llm_year, str) and llm_year.isdigit():
                                llm_year = int(llm_year)
                            if (
                                llm_year == current_year
                                and call_data.get("tool_name")
                                in {
                                    "get_leaderboard",
                                    "get_player_stats",
                                    "get_team_summary",
                                    "get_team_rank",
                                }
                                and not any(
                                    word in query
                                    for word in [
                                        "내년",
                                        "다가오는",
                                        "올해",
                                        "이번 시즌",
                                        str(current_year),
                                    ]
                                )
                            ):
                                params["year"] = current_year - 1
                except Exception as e:
                    logger.warning(
                        "[BaseballAgent] Year correction failed error_type=%s",
                        type(e).__name__,
                    )
                # -----------------------------
            except json.JSONDecodeError as e:
                logger.error(
                    "[BaseballAgent] Planner JSON parsing error line=%d column=%d",
                    e.lineno,
                    e.colno,
                )
                raise

            # ToolCall 객체들로 변환
            tool_calls = []
            for call_data in analysis_data.get("tool_calls", []):
                tool_call = ToolCall(
                    tool_name=call_data["tool_name"], parameters=call_data["parameters"]
                )
                tool_calls.append(tool_call)

            return {
                "analysis": analysis_data.get("analysis", ""),
                "tool_calls": tool_calls,
                "expected_result": analysis_data.get("expected_result", ""),
                "error": None,
                "planner_mode": planner_mode,
            }

        except json.JSONDecodeError as e:
            logger.error(
                "[BaseballAgent] JSON parsing error in query analysis line=%d column=%d response_chars=%d",
                e.lineno,
                e.colno,
                len(raw_response),
            )

            # 현재 연도 계산 및 엔티티 추출
            from ..core.entity_extractor import extract_entities_from_query

            current_year = _agent_module().kst_today().year
            entity_filter = extract_entities_from_query(query)
            if entity_filter.invalid_season_year is not None:
                return self._build_invalid_season_year_plan(
                    entity_filter.invalid_season_year
                )

            # 질문 유형에 따른 스마트 폴백
            query_lower = query.lower()

            # 선수명 추출 시도
            from ..core.entity_extractor import TEAM_MAPPING

            potential_player_name = entity_filter.player_name

            if not potential_player_name:
                import re

                words = re.findall(r"[가-힣]{2,4}", query)
                # 공통 용어 및 팀명 제외
                from ..core.entity_extractor import extract_player_name

                # extract_player_name의 내부 로직을 활용하거나 직접 필터링
                common_terms = {
                    "순위",
                    "성적",
                    "기록",
                    "랭킹",
                    "정규시즌",
                    "데이터",
                    "확인",
                    "투수",
                    "타자",
                    "선수",
                    "팀명",
                    "구단",
                    "홈런",
                    "안타",
                    "타점",
                    "알려줘",
                    "설명해줘",
                    "보여줘",
                    "부탁해",
                    "어딨어",
                    "누구야",
                    "작년",
                    "올해",
                    "재작년",
                    "내년",
                    "승률",
                    "몇승",
                    "몇패",
                    "상대",
                    "특정",
                    "결과",
                    "대결",
                    "승부",
                    "위가",
                    "경기",
                    "어떤",
                    "무슨",
                }

                for word in words:
                    # 팀 이름 매핑 키 필터링
                    if word not in common_terms and word not in TEAM_MAPPING:
                        potential_player_name = word
                        break

            # 질문에서 추출된 값들 사용
            extracted_year = entity_filter.season_year or current_year
            extracted_stat = entity_filter.stat_type or "ops"
            extracted_position = entity_filter.position_type or "both"
            resolved_award_type = self._resolve_award_query_type(query, entity_filter)
            fallback_tool = None
            analysis = "LLM 응답 분석 실패로 인한 규칙 기반 Fallback 도구 선택"

            if resolved_award_type:
                award_parameters = {"year": extracted_year}
                if resolved_award_type != "any":
                    award_parameters["award_type"] = resolved_award_type
                fallback_tool = ToolCall(
                    tool_name="get_award_winners",
                    parameters=award_parameters,
                )
                analysis = (
                    f"{extracted_year}년 "
                    f"{self._display_award_type(resolved_award_type)} 수상 조회"
                )

            # 규정/규칙 질문 감지
            regulation_keywords = [
                "규정",
                "규칙",
                "제도",
                "요건",
                "자격",
                "기준",
                "공식",
                "FA",
                "연봉",
                "드래프트",
                "엔트리",
                "피치클락",
                "ABS",
                "로봇심판",
                "베이스",
                "시프트",
            ]
            if fallback_tool is None and any(
                keyword in query for keyword in regulation_keywords
            ):
                fallback_tool = ToolCall(
                    tool_name="search_regulations", parameters={"query": query}
                )
                analysis = f"규정/규칙 관련 질문: '{query}'"

            # 팀 순위 질문 감지
            elif (
                fallback_tool is None
                and entity_filter.team_id
                and any(
                    word in query_lower
                    for word in ["순위", "성적", "기록", "랭킹", "정규시즌"]
                )
            ):
                fallback_tool = ToolCall(
                    tool_name="get_team_rank",
                    parameters={
                        "team_name": entity_filter.team_id,
                        "year": extracted_year,
                    },
                )
                analysis = (
                    f"'{entity_filter.team_id}' 팀의 {extracted_year}년 성적 조회"
                )

            # 선수 성적 질문 감지
            elif fallback_tool is None and potential_player_name:
                # 통산/커리어 질문 감지
                if any(
                    word in query_lower for word in ["통산", "커리어", "총", "kbo 리그"]
                ):
                    fallback_tool = ToolCall(
                        tool_name="get_career_stats",
                        parameters={
                            "player_name": potential_player_name,
                            "position": "both",
                        },
                    )
                    analysis = f"{potential_player_name} 선수의 통산 기록 조회"
                else:
                    fallback_tool = ToolCall(
                        tool_name="get_leaderboard",
                        parameters={
                            "stat_name": extracted_stat,
                            "year": extracted_year,
                            "position": extracted_position,
                            "limit": 10,
                        },
                    )
                    analysis = (
                        f"통산 기록 관련 질문으로 판단하여 상위 {extracted_stat} 조회"
                    )

            # 경기 일정/결과 질문 감지
            elif fallback_tool is None and any(
                word in query_lower
                for word in [
                    "경기",
                    "일정",
                    "결과",
                    "어린이날",
                    "한국시리즈",
                    "시범경기",
                    "언제부터",
                    "우승",
                ]
            ):
                # 날짜 추출 시도
                import re

                date_patterns = [
                    r"(\d{4})년\s*(\d{1,2})월\s*(\d{1,2})일",  # 2025년 5월 5일
                    r"(\d{4})-(\d{2})-(\d{2})",  # 2025-05-05
                ]
                extracted_date = None
                for pattern in date_patterns:
                    match = re.search(pattern, query)
                    if match:
                        year, month, day = match.groups()
                        extracted_date = f"{year}-{month.zfill(2)}-{day.zfill(2)}"
                        break
                if extracted_date and parse_strict_iso_date(extracted_date) is None:
                    extracted_date = None
                if extracted_date:
                    fallback_tool = ToolCall(
                        tool_name="get_games_by_date",
                        parameters={"date": extracted_date},
                    )
                    analysis = f"{extracted_date} 날짜의 경기 일정/결과 조회"

            # --- 고도화된 Fallback 로직 시작 ---

            # 1. 한국시리즈/우승팀 질문 (get_korean_series_winner)
            if fallback_tool is None and any(
                word in query_lower
                for word in ["우승", "한국시리즈", "코리안시리즈", "결승"]
            ):
                fallback_tool = ToolCall(
                    tool_name="get_korean_series_winner",
                    parameters={"year": extracted_year},
                )
                analysis = f"{extracted_year}년 한국시리즈/우승팀 정보 조회 (Fallback)"

            # 2. 팀 순위/성적 질문 (get_team_rank)
            elif fallback_tool is None and any(
                word in query_lower
                for word in ["순위", "성적", "기록", "랭킹", "승률", "몇승", "몇패"]
            ):
                # 팀이 명시되었거나 "팀별"인 경우
                team_name = (
                    potential_player_name
                    if potential_player_name
                    and any(
                        t in query_lower
                        for t in [
                            "기아",
                            "삼성",
                            "엘지",
                            "두산",
                            "롯데",
                            "키움",
                            "한화",
                            "엔씨",
                            "에스에스지",
                            "케이티",
                        ]
                    )
                    else entity_filter.team_id
                )

                if team_name:
                    fallback_tool = ToolCall(
                        tool_name="get_team_rank",
                        parameters={"team_name": team_name, "year": extracted_year},
                    )
                    analysis = (
                        f"{extracted_year}년 {team_name} 팀 성적/순위 조회 (Fallback)"
                    )
                else:
                    # 팀이 명시되지 않은 전체 순위 질문이면 리더보드로 (정규시즌 순위 개념)
                    fallback_tool = ToolCall(
                        tool_name="get_leaderboard",
                        parameters={
                            "stat_name": "ops",  # 팀 순위 대용 (정규시즌 리더보드)
                            "year": extracted_year,
                            "position": "batting",
                            "limit": 10,
                        },
                    )
                    analysis = (
                        f"{extracted_year}년 전체 팀 순위/리더보드 조회 (Fallback)"
                    )

            # 3. 선수 개인 기록 질문
            elif (
                fallback_tool is None
                and potential_player_name
                and not any(
                    word in query_lower for word in ["순위", "리더보드", "랭킹"]
                )
            ):
                fallback_tool = ToolCall(
                    tool_name="get_career_stats",
                    parameters={
                        "player_name": potential_player_name,
                        "position": entity_filter.position_type or "both",
                    },
                )
                analysis = f"{potential_player_name} 선수의 통계 조회 (Fallback)"

            # 4. 특정 통계 리더보드 질문
            elif fallback_tool is None and entity_filter.stat_type:
                pos = entity_filter.position_type
                if not pos:
                    # 지표로 포지션 추측
                    if entity_filter.stat_type in [
                        "era",
                        "whip",
                        "wins",
                        "saves",
                        "strikeouts",
                        "innings_pitched",
                    ]:
                        pos = "pitching"
                    else:
                        pos = "batting"

                fallback_tool = ToolCall(
                    tool_name="get_leaderboard",
                    parameters={
                        "stat_name": entity_filter.stat_type,
                        "year": extracted_year,
                        "position": pos,
                        "limit": 10,
                    },
                )
                analysis = f"{extracted_year}년 {entity_filter.stat_type} 리더보드 조회 (Fallback)"

            # 5. 최후의 보루 (OPS 리더보드)
            if not fallback_tool:
                fallback_tool = ToolCall(
                    tool_name="get_leaderboard",
                    parameters={
                        "stat_name": "ops",
                        "year": extracted_year,
                        "position": "batting",
                        "limit": 10,
                    },
                )
                analysis = "질문 의도 파악이 어려워 기본 리더보드(OPS) 조회 (Fallback)"

            return {
                "analysis": analysis,
                "tool_calls": [fallback_tool],
                "expected_result": "조회 결과",
                "error": None,
                "planner_mode": planner_mode,
            }
        except Exception as e:
            logger.error(
                "[BaseballAgent] Error in query analysis error_type=%s",
                type(e).__name__,
            )
            return {
                "analysis": "",
                "tool_calls": [],
                "expected_result": "",
                "error": f"질문 분석 오류: {e}",
                "planner_mode": planner_mode,
            }
