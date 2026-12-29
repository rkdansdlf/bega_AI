"""Verified answer synthesis pipeline mixin for BaseballStatisticsAgent.

Extracted from `app/agents/baseball_agent.py` (Phase 2 / 7th split) to isolate
`_generate_verified_answer` while preserving 100% API, clock-freeze, and
monkeypatch compatibility via mixin inheritance.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from ..core.entity_extractor import extract_entities_from_query
from ..core.prompts import (
    COACH_PROMPT,
    DEFAULT_ANSWER_PROMPT,
    EXPLAINER_ANSWER_PROMPT,
    LATEST_ANSWER_PROMPT,
)
from .tool_caller import ToolResult

logger = logging.getLogger("app.agents.baseball_agent")


def _agent_module():
    from . import baseball_agent as _ba

    return _ba


class BaseballAgentAnswerPipelineMixin:
    async def _generate_verified_answer(
        self,
        query: str,
        tool_results: List[ToolResult],
        context: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        """
        도구 실행 결과를 바탕으로 검증된 답변을 생성합니다.
        """
        logger.info(
            f"[BaseballAgent] Generating verified answer with {len(tool_results)} tool results"
        )

        manual_data_result = next(
            (
                result
                for result in tool_results
                if not result.success
                and isinstance(result.data, dict)
                and result.data.get("error") == "MANUAL_BASEBALL_DATA_REQUIRED"
            ),
            None,
        )
        if manual_data_result is not None:
            return {
                "answer": manual_data_result.message,
                "verified": False,
                "data_sources": [
                    {
                        "tool": "failed",
                        "verified": False,
                        "error": manual_data_result.message,
                    }
                ],
                "error": "MANUAL_BASEBALL_DATA_REQUIRED",
            }

        # 시간 컨텍스트 생성
        now = _agent_module().kst_now()
        current_year = now.year
        is_team_query = self._is_team_analysis_query(
            query, extract_entities_from_query(query)
        )
        planner_mode = (
            str(context.get("planner_mode", "")) if isinstance(context, dict) else ""
        )
        grounding_mode = (
            str(context.get("grounding_mode", "")) if isinstance(context, dict) else ""
        )
        explicit_source_tier = (
            str(context.get("source_tier", "")) if isinstance(context, dict) else ""
        )
        as_of_date = (
            str(context.get("as_of_date", "")) if isinstance(context, dict) else ""
        )
        is_fast_path_answer = planner_mode == "fast_path"
        request_mode = (
            str(context.get("request_mode", "stream"))
            if isinstance(context, dict)
            else "stream"
        )
        source_tier = self._source_tier_from_tool_results(
            tool_results, explicit_source_tier or None
        )
        if not grounding_mode:
            if source_tier == "web":
                grounding_mode = "latest_info"
            elif source_tier == "docs":
                grounding_mode = "baseball_explainer"
            else:
                grounding_mode = "structured_kbo"
        if not as_of_date:
            as_of_date = self._resolve_as_of_date(tool_results)

        time_context = ""
        if "재작년" in query:
            actual_year = current_year - 2
            time_context = f"\n\n**중요**: 사용자가 '재작년'이라고 했고, 현재가 {current_year}년이므로 조회된 데이터는 {actual_year}년입니다. 답변할 때 '{actual_year}년'으로 명시하세요."
        elif "작년" in query:
            actual_year = current_year - 1
            time_context = f"\n\n**중요**: 사용자가 '작년'이라고 했고, 현재가 {current_year}년이므로 조회된 데이터는 {actual_year}년입니다. 답변할 때 '{actual_year}년'으로 명시하세요."
        elif "올해" in query:
            time_context = f"\n\n**중요**: 사용자가 '올해'라고 했고, 현재는 {current_year}년입니다."

        # 도구 실행 결과를 텍스트로 변환
        tool_data_summary = []
        data_sources = []
        failed_tool_messages: List[str] = []

        for i, result in enumerate(tool_results):
            # result는 이제 dict 형태 (ToolResult.to_dict() 결과)
            if result.success:
                tool_data_summary.append(f"도구 {i + 1} 결과: {result.message}")
                result_data = result.data if result.data else {}
                try:
                    prompt_data = (
                        self._summarize_team_tool_data_for_prompt(result_data)
                        if is_team_query
                        else result_data
                    )
                    if is_team_query:
                        prompt_data = self._optimize_team_prompt_payload(prompt_data)
                    else:
                        prompt_data = self._prepare_tool_data_for_answer_prompt(
                            query,
                            prompt_data,
                            grounding_mode=grounding_mode,
                            source_tier=source_tier,
                        )
                    data_json = self._serialize_tool_data_for_prompt(prompt_data)
                    tool_data_summary.append(f"데이터: {data_json}")
                except Exception as e:
                    logger.error(
                        "[BaseballAgent] JSON serialization error: error_type=%s",
                        type(e).__name__,
                    )
                    tool_data_summary.append(f"데이터: (직렬화 실패)")

                found_flag = (
                    result_data.get("found") if isinstance(result_data, dict) else None
                )
                data_sources.append(
                    {
                        "tool": (
                            result_data.get("source", "database")
                            if isinstance(result_data, dict)
                            else "database"
                        ),
                        "verified": True,
                        "data_points": (
                            len(result_data)
                            if isinstance(result_data, list)
                            else (0 if found_flag is False else 1)
                        ),
                    }
                )
            else:
                failed_tool_messages.append(str(result.message))
                data_sources.append(
                    {"tool": "failed", "verified": False, "error": result.message}
                )

        if failed_tool_messages:
            sampled_failures = "; ".join(msg[:120] for msg in failed_tool_messages[:2])
            tool_data_summary.append(
                f"참고: 일부 도구 조회가 실패했습니다(총 {len(failed_tool_messages)}건). 실패 요약: {sampled_failures}"
            )

        for result in tool_results:
            if not result.success or not isinstance(result.data, dict):
                continue
            result_data = result.data
            metrics = result_data.get("metrics") or {}
            if not metrics or not result_data.get("team_name"):
                continue
            direct_metric_answer = self._build_team_metric_fast_path_answer(
                query,
                result_data.get("team_name"),
                result_data.get("year"),
                metrics.get("batting") or {},
                metrics.get("pitching") or {},
                result_data.get("rankings") or {},
            )
            if direct_metric_answer:
                return {
                    "answer": direct_metric_answer,
                    "verified": True,
                    "data_sources": data_sources,
                    "error": None,
                }

        direct_explainer_answer = self._build_known_explainer_answer(
            query,
            grounding_mode=grounding_mode,
            source_tier=source_tier,
        )
        if direct_explainer_answer:
            return {
                "answer": direct_explainer_answer,
                "verified": True,
                "data_sources": data_sources,
                "error": None,
            }

        direct_latest_answer = self._build_known_latest_answer(
            query,
            grounding_mode=grounding_mode,
            source_tier=source_tier,
            as_of_date=as_of_date,
        )
        if direct_latest_answer:
            return {
                "answer": direct_latest_answer,
                "verified": True,
                "data_sources": data_sources,
                "error": None,
            }

        # 리더보드 조회는 LLM 이 표의 값을 옮기다 틀릴 수 있어 도구 결과를 그대로 렌더링한다.
        direct_leaderboard_answer = self._build_direct_leaderboard_answer(
            query, tool_results, context=context
        )
        if direct_leaderboard_answer:
            return {
                "answer": direct_leaderboard_answer,
                "verified": True,
                "data_sources": data_sources,
                "error": None,
            }

        # 프롬프트 선택 로직
        persona = context.get("persona") if context else None
        prompt_override = context.get("prompt_override") if context else None

        tool_data_text = chr(10).join(tool_data_summary)
        if is_fast_path_answer:
            team_context_cap = 560 if request_mode == "completion" else 420
        else:
            team_context_cap = 850 if request_mode == "completion" else 720
        if is_team_query and len(tool_data_text) > team_context_cap:
            tool_data_text = (
                f"{tool_data_text[:team_context_cap]}...(team-context-truncated)"
            )

        if prompt_override:
            # 프롬프트 오버라이드 사용
            answer_prompt = prompt_override.format(
                question=f"{query}{time_context}", context=tool_data_text
            )
        elif persona == "coach":
            # 코치 페르소나 사용
            answer_prompt = COACH_PROMPT.format(
                question=f"{query}{time_context}", context=tool_data_text
            )
        elif grounding_mode == "latest_info" or source_tier == "web":
            answer_prompt = LATEST_ANSWER_PROMPT.format(
                question=f"{query}{time_context}",
                context=tool_data_text,
                as_of_date=as_of_date,
            )
        elif grounding_mode in {"baseball_explainer", "long_tail_entity"}:
            answer_prompt = EXPLAINER_ANSWER_PROMPT.format(
                question=f"{query}{time_context}",
                context=tool_data_text,
            )
        elif persona == "chat":
            answer_prompt = (
                "당신은 KBO 챗봇 BEGA입니다.\n"
                "아래 검증된 검색 결과만 사용해 자연스럽고 짧은 채팅처럼 답하세요.\n"
                "제목, 섹션명, 표, '출처:' 문장, 브리핑체 표현은 쓰지 마세요.\n"
                "없는 정보는 솔직하게 확인이 어렵다고 말하고, 아는 척하지 마세요.\n"
                "답변은 2~5문장 안팎으로 간결하게 마무리하세요.\n"
                "팬이 묻는 말투에 맞춰 부드럽고 직설적으로 답하세요.\n\n"
                "### 사용자 질문\n"
                f"{query}{time_context}\n\n"
                "### 검증된 검색 결과\n"
                f"{tool_data_text}"
            )
        elif is_fast_path_answer:
            answer_prompt = (
                "당신은 KBO 분석가 BEGA입니다.\n"
                "아래 DB 결과만 사용해 짧고 정확하게 답하세요.\n"
                "없는 정보는 '확인 불가'라고 쓰세요.\n"
                "출력 형식은 반드시 아래 순서를 지키세요.\n"
                "## 요약\n"
                "- 결론 1~2문장\n"
                "## 상세 내역\n"
                "- bullet 2~3개\n"
                "## 핵심 지표\n"
                "- 표 1개 필수, 최대 3행\n"
                "## 인사이트\n"
                "- bullet 2개\n"
                "- 마지막 줄은 반드시 `출처: DB 조회 결과`\n"
                "길이는 430자 안팎으로 짧게 유지하세요.\n\n"
                "### 사용자 질문\n"
                f"{query}{time_context}\n\n"
                "### DB 검색 결과\n"
                f"{tool_data_text}"
            )
        elif is_team_query:
            answer_prompt = (
                "당신은 KBO 전문 분석가 BEGA입니다.\n"
                "아래 DB 결과만 사용해 정확하고 읽기 쉬운 답변을 작성하세요.\n"
                "DB 결과에 없는 수치/선수/순위는 추정하지 말고 '확인 불가'로 표시하세요.\n"
                "출력 형식은 아래 순서를 반드시 지키세요:\n"
                "## 요약\n"
                "- 질문에 대한 직접 결론 1~2문장 (팀명/연도/핵심 수치 포함)\n\n"
                "## 상세 내역\n"
                "- 핵심 근거 bullet 2~4개\n\n"
                "## 핵심 지표\n"
                "- 마크다운 표 1개 이상 필수\n"
                "- 표 컬럼 예시: 항목 | 수치 | 해석\n\n"
                "## 인사이트\n"
                "- 데이터 해석 bullet 2~4개\n"
                "- 마지막 bullet은 다음 경기 관전 포인트 1개\n\n"
                "## 길이 제한\n"
                "- 답변은 650자 내외, bullet 최대 5개, 표는 최대 4행으로 간결하게 작성\n\n"
                "### 사용자 질문\n"
                f"{query}{time_context}\n\n"
                "### DB 검색 결과\n"
                f"{tool_data_text}"
            )
        else:
            # 기본 BEGA 페르소나 (기존 로직 유지)
            answer_prompt = DEFAULT_ANSWER_PROMPT.format(
                question=f"{query}{time_context}", context=tool_data_text
            )

        has_meaningful_data = self._has_meaningful_tool_results(tool_results)
        if not has_meaningful_data:
            logger.info(
                "[AnswerQuality] insufficient_data_fallback query_chars=%d tool_count=%d",
                len(query),
                len(tool_results),
            )
            intent = (
                str(context.get("intent") or "").strip().lower()
                if isinstance(context, dict)
                else ""
            )
            if intent == "match_prediction":
                return {
                    "answer": (
                        "맞대결 예측에 필요한 내부 기록을 확인하지 못해 예측을 보류합니다.\n\n"
                        "승률이나 우열을 추정하지 않겠습니다. 조회 오류라면 잠시 후 다시 시도해 주세요. "
                        "내부 기록 누락이 확인되면 `MANUAL_BASEBALL_DATA_REQUIRED`에 따라 "
                        "신뢰된 내부 자료를 보완해 주세요."
                    ),
                    "verified": False,
                    "data_sources": data_sources,
                    "error": None,
                }

            query_lower = query.lower()
            team_tokens = [
                "lg",
                "엘지",
                "트윈스",
                "kt",
                "케이티",
                "위즈",
                "ssg",
                "랜더스",
                "기아",
                "kia",
                "타이거즈",
                "두산",
                "베어스",
                "롯데",
                "자이언츠",
                "한화",
                "이글스",
                "삼성",
                "라이온즈",
                "nc",
                "엔씨",
                "다이노스",
                "키움",
                "히어로즈",
            ]
            contains_team_token = any(token in query_lower for token in team_tokens)

            summary_line = (
                "지금 잡힌 기록만으로 여기서 딱 잘라 말하면 좀 무리입니다.\n"
                "괜히 아는 척하지 않고, 확인된 것만 팬 눈높이로 정리해드릴게요."
            )
            detail_lines = [
                "- 조회는 돌렸는데, 지금 손에 잡힌 값만으로는 답을 시원하게 못 박기 어렵습니다.",
                "- 팀, 선수, 시즌 중 하나만 더 콕 집어주시면 답변이 훨씬 또렷해집니다.",
            ]
            table_rows = [
                ("질문 유형", "일반 조회"),
                ("조회 도구 수", str(len(tool_results))),
                ("유효 데이터 건수", "0"),
                ("다음 액션", "시점 또는 대상을 더 구체화"),
            ]
            insight_lines = [
                "- 질문을 `대상 + 시즌 + 지표`로 던지면 바로 써먹을 만한 답이 나올 확률이 높습니다.",
                "- 같은 질문도 잠깐 뒤에 다시 보내면 조회가 풀리는 경우가 있습니다.",
            ]

            if any(
                keyword in query_lower
                for keyword in [
                    "규정",
                    "규칙",
                    "fa",
                    "드래프트",
                    "엔트리",
                    "로스터",
                    "판정",
                ]
            ):
                summary_line = (
                    "규정은 설명할 수 있는데, 지금 잡힌 조항만으로 핵심을 딱 잘라 말하기엔 살짝 모자랍니다.\n"
                    "헷갈릴 만한 부분은 빼고, 확인된 선에서만 정리해드릴게요."
                )
                detail_lines = [
                    "- 규정 검색은 들어갔지만, 질문 범위가 넓어서 바로 핵심으로 꽂히는 조항이 덜 모였습니다.",
                    "- `FA 보상선수`, `등록일수`, `1군 엔트리`처럼 주제를 좁혀주시면 훨씬 또렷하게 풀어드릴 수 있습니다.",
                ]
                table_rows = [
                    ("질문 유형", "규정/제도"),
                    ("조회 도구 수", str(len(tool_results))),
                    ("확인 상태", "규정 근거 부족"),
                    ("추천 재질문", "예: FA 보상선수 규정 알려줘"),
                ]
                insight_lines = [
                    "- 규정 질문은 키워드가 넓으면 안 봐도 될 조항까지 같이 딸려옵니다.",
                    "- 제도명 하나만 정확히 찍어주셔도 답변 선명도가 확 올라갑니다.",
                ]
            elif any(
                keyword in query_lower
                for keyword in ["마지막 경기", "최근 경기 언제", "최종전"]
            ):
                summary_line = (
                    "현재 연결된 자료에서는 마지막 경기 날짜를 확정하지 못했습니다.\n"
                    "확인되지 않은 날짜를 추정해서 답하지는 않겠습니다."
                )
                detail_lines = [
                    "- 마지막 경기 조회는 수행했지만, 시즌 범위나 경기 유형까지 확정할 값이 비어 있었습니다.",
                    "- 현재 자료만으로는 정규시즌/포스트시즌 여부를 함께 확정하기 어렵습니다.",
                ]
                table_rows = [
                    ("질문 유형", "팀 마지막 경기"),
                    ("조회 도구 수", str(len(tool_results))),
                    ("확인 상태", "마지막 경기 기록 부족"),
                    ("추천 재질문", "예: 2025 LG 마지막 경기 날짜"),
                ]
                insight_lines = [
                    "- 마지막 경기 질문은 정규시즌인지 포스트시즌인지 빠지면 빈값이 나오기 쉽습니다.",
                    "- 시즌 연도와 경기 범위를 같이 주는 방식이 제일 안정적입니다.",
                ]
            elif any(
                keyword in query_lower
                for keyword in ["오늘", "일정", "중계", "몇 시", "몇시"]
            ):
                summary_line = (
                    "현재 연결된 일정 자료에서는 질문에 맞는 경기 정보를 확정하지 못했습니다.\n"
                    "없는 경기를 있는 것처럼 답하지는 않겠습니다."
                )
                detail_lines = [
                    "- 날짜 기준 일정 조회는 수행했지만, 질문에 맞는 경기 데이터가 충분히 모이지 않았습니다.",
                    "- 현재 자료만으로는 경기 존재 여부와 시각을 함께 확정하기 어렵습니다.",
                ]
                table_rows = [
                    ("질문 유형", "경기 일정"),
                    ("조회 도구 수", str(len(tool_results))),
                    ("확인 상태", "일정 데이터 부족"),
                    ("추천 재질문", "예: 오늘 LG 경기 일정 알려줘"),
                ]
                insight_lines = [
                    "- 일정 질문은 날짜만 있어도 되지만 팀까지 같이 주면 잡음이 확 줄어듭니다.",
                    "- 비시즌이거나 경기 없는 날이면 빈 결과가 정상일 수 있습니다.",
                ]
            elif contains_team_token and any(
                keyword in query_lower
                for keyword in ["순위", "몇 위", "몇위", "승률", "승패"]
            ):
                summary_line = (
                    "당장 몇 위인지 딱 찍고 싶은데, 지금 붙은 순위표로는 그 말을 자신 있게 못 하겠습니다.\n"
                    "괜히 헛짚지 않고 확인된 범위만 말씀드릴게요."
                )
                detail_lines = [
                    "- 팀 순위 조회는 수행됐지만, 해당 시즌 순위 레코드가 비어 있거나 덜 채워진 상태였습니다.",
                    "- `2025 LG 순위 알려줘`처럼 시즌 연도를 같이 주시면 같은 질문도 훨씬 안정적으로 답할 수 있습니다.",
                ]
                table_rows = [
                    ("질문 유형", "팀 순위"),
                    ("조회 도구 수", str(len(tool_results))),
                    ("확인 상태", "순위 데이터 부족"),
                    ("추천 재질문", "예: 2025 LG 순위 알려줘"),
                ]
                insight_lines = [
                    "- 개막 직후나 비시즌에는 순위표가 비어 있는 경우가 제법 있습니다.",
                    "- 팀 질문은 시즌 연도 하나 붙여주는 것만으로 품질 차이가 크게 납니다.",
                ]
            elif not contains_team_token and any(
                keyword in query_lower
                for keyword in [
                    "리더보드",
                    "랭킹",
                    "홈런",
                    "타율",
                    "ops",
                    "era",
                    "세이브",
                    "홀드",
                    "탈삼진",
                ]
            ):
                summary_line = (
                    "순위표 바로 펼치고 싶은데, 지금 모인 값만으로는 랭킹을 자신 있게 세우기 어렵습니다.\n"
                    "빈칸을 추정으로 메우지 않고 확인된 것만 남기겠습니다."
                )
                detail_lines = [
                    "- 리더보드 조회는 들어갔지만, 질문 지표에 맞는 유효 순위 데이터가 충분히 모이지 않았습니다.",
                    "- `2025 홈런 랭킹`, `2025 평균자책 순위`처럼 연도와 지표를 같이 주시면 바로 또렷해집니다.",
                ]
                table_rows = [
                    ("질문 유형", "리더보드"),
                    ("조회 도구 수", str(len(tool_results))),
                    ("확인 상태", "순위표 데이터 부족"),
                    ("추천 재질문", "예: 2025 홈런 랭킹 보여줘"),
                ]
                insight_lines = [
                    "- 리더보드는 연도와 타격/투수 지표가 같이 있어야 정확도가 안정적입니다.",
                    "- 지표 이름을 구체적으로 적을수록 바로 써먹을 수 있는 답으로 바뀝니다.",
                ]
            elif any(
                keyword in query_lower
                for keyword in [
                    "성적",
                    "기록",
                    "타율",
                    "ops",
                    "홈런",
                    "타점",
                    "era",
                    "whip",
                    "세이브",
                    "홀드",
                ]
            ):
                summary_line = (
                    "선수 기록 바로 꺼내고 싶은데, 이번 조회에선 선수명이나 시즌 매칭이 흐릿합니다.\n"
                    "없는 기록을 지어내진 않고 확인된 범위만 말씀드릴게요."
                )
                detail_lines = [
                    "- 선수 기록 조회는 수행됐지만, 선수명 매칭이나 시즌 데이터가 충분히 잡히지 않았습니다.",
                    "- `오스틴 2025 홈런 몇 개야?`, `문보경 2025 OPS 알려줘`처럼 시즌과 지표를 같이 주시면 정확도가 더 올라갑니다.",
                ]
                table_rows = [
                    ("질문 유형", "선수 기록"),
                    ("조회 도구 수", str(len(tool_results))),
                    ("확인 상태", "선수/시즌 데이터 부족"),
                    ("추천 재질문", "예: 오스틴 2025 기록 알려줘"),
                ]
                insight_lines = [
                    "- 선수 질문은 동명이인, 영문명, 시즌 누락 때문에 빈 결과가 자주 납니다.",
                    "- 선수명 + 시즌 + 지표 조합이 제일 안정적인 질문 형태입니다.",
                ]

            table_text = "\n".join(
                f"| {label} | {value} |" for label, value in table_rows
            )
            low_data_answer = (
                "## 요약\n"
                f"{summary_line}\n\n"
                "## 상세 내역\n" + "\n".join(detail_lines) + "\n\n## 핵심 지표\n"
                "| 항목 | 상태 |\n"
                "| --- | --- |\n"
                f"{table_text}\n\n"
                "## 인사이트\n" + "\n".join(insight_lines) + "\n\n출처: DB 조회 결과"
            )
            if persona == "chat":
                low_data_answer = self._build_chat_low_data_answer(query, tool_results)
            return {
                "answer": low_data_answer,
                "verified": False,
                "data_sources": data_sources,
                "error": None,
            }

        if is_fast_path_answer:
            fast_path_answer = self._build_fast_path_answer(
                query,
                tool_results,
                chat_mode=(persona == "chat"),
            )
            if fast_path_answer:
                if persona == "chat" and (
                    "## " in fast_path_answer or "출처:" in fast_path_answer
                ):
                    fast_path_answer = self._normalize_chatbot_answer_text(
                        fast_path_answer
                    )
                logger.info(
                    "[BaseballAgent] Using deterministic fast-path answer renderer query_chars=%d",
                    len(query),
                )
                return {
                    "answer": fast_path_answer,
                    "verified": True,
                    "data_sources": data_sources,
                    "error": None,
                }

        deterministic_answer = self._build_structured_deterministic_answer(
            query, tool_results
        )
        if persona == "chat":
            chat_reference_answer = self._build_chat_reference_answer(
                query, tool_results
            )
            if chat_reference_answer:
                logger.info(
                    "[BaseballAgent] Using chat reference answer renderer query_chars=%d planner_mode=%s",
                    len(query),
                    planner_mode or "unknown",
                )
                return {
                    "answer": chat_reference_answer,
                    "verified": True,
                    "data_sources": data_sources,
                    "error": None,
                }
        if deterministic_answer:
            if persona == "chat":
                deterministic_answer = self._normalize_chatbot_answer_text(
                    deterministic_answer
                )
            logger.info(
                "[BaseballAgent] Using structured deterministic answer renderer query_chars=%d planner_mode=%s",
                len(query),
                planner_mode or "unknown",
            )
            return {
                "answer": deterministic_answer,
                "verified": True,
                "data_sources": data_sources,
                "error": None,
            }

        try:
            # 검증된 데이터 기반 답변 생성
            logger.info(
                "[BaseballAgent] Final answer prompt prepared prompt_chars=%d",
                len(answer_prompt),
            )
            answer_messages = [{"role": "user", "content": answer_prompt}]
            answer_max_tokens = self._resolve_answer_max_tokens(query, tool_results)
            if (
                self.chat_dynamic_token_enabled
                and is_team_query
                and isinstance(answer_max_tokens, int)
            ):
                team_cap = self._settings_int("chat_team_answer_cap_base", 520)
                if len(tool_results) > 2:
                    team_cap = self._settings_int("chat_team_answer_cap_heavy", 650)
                compact_query = query.replace(" ", "")
                brief_query = len(compact_query) <= 24
                low_complexity_markers = (
                    "요약",
                    "흐름",
                    "상태",
                    "분위기",
                    "폼",
                    "부진",
                    "좋아",
                )
                high_complexity_markers = (
                    "비교",
                    "세부",
                    "상세",
                    "리포트",
                    "심층",
                    "자세히",
                )
                if is_fast_path_answer:
                    if request_mode == "stream":
                        team_cap = self._settings_int(
                            "chat_team_answer_cap_fast_path_stream", 360
                        )
                    else:
                        team_cap = self._settings_int(
                            "chat_team_answer_cap_fast_path_completion", 460
                        )
                if brief_query and any(m in query for m in low_complexity_markers):
                    team_cap = min(
                        team_cap,
                        self._settings_int("chat_team_answer_cap_brief", 460),
                    )
                if any(m in query for m in high_complexity_markers):
                    team_cap = max(
                        team_cap,
                        self._settings_int("chat_team_answer_cap_high_complexity", 600),
                    )
                if request_mode == "stream":
                    team_cap = min(
                        team_cap,
                        self._settings_int("chat_team_answer_cap_stream", 420),
                    )
                if is_fast_path_answer and request_mode == "stream":
                    team_cap = min(
                        team_cap,
                        self._settings_int(
                            "chat_team_answer_cap_fast_path_stream", 360
                        ),
                    )
                if is_fast_path_answer and request_mode == "completion":
                    team_cap = min(
                        team_cap,
                        self._settings_int(
                            "chat_team_answer_cap_fast_path_completion", 460
                        ),
                    )
                answer_max_tokens = min(answer_max_tokens, team_cap)
            if (
                self.chat_dynamic_token_enabled
                and request_mode == "completion"
                and isinstance(answer_max_tokens, int)
            ):
                completion_cap = self._settings_int(
                    (
                        "chat_completion_answer_cap_team"
                        if is_team_query
                        else "chat_completion_answer_cap_general"
                    ),
                    880 if is_team_query else 1200,
                )
                answer_max_tokens = min(answer_max_tokens, completion_cap)
            logger.info(
                "[AnswerBudget] max_tokens=%s dynamic=%s query_len=%d tool_count=%d team_query=%s mode=%s",
                answer_max_tokens,
                self.chat_dynamic_token_enabled,
                len(query),
                len(tool_results),
                is_team_query,
                request_mode,
            )
            # 스트리밍을 위해 await 제거하고 제너레이터 반환
            answer_model_override = self._resolve_answer_model_override(
                query, tool_results
            )
            if answer_model_override:
                logger.info("[ModelRouting] answer_model=%s", answer_model_override)
            answer = self._call_llm_stream(
                answer_messages,
                max_tokens=answer_max_tokens,
                model_override=answer_model_override,
                usage_role="answer",
            )

            # 의미 있는 데이터가 확인된 경우만 verified 처리
            has_verified_data = has_meaningful_data

            return {
                "answer": answer,
                "verified": has_verified_data,
                "data_sources": data_sources,
                "error": None,
            }

        except Exception as e:
            logger.error(
                "[BaseballAgent] Error generating verified answer: error_type=%s",
                type(e).__name__,
            )
            error_answer = (
                "## 요약\n"
                "방금 답변 생성 타이밍이 흔들려서 정식 분석 문장을 완성하지 못했습니다.\n\n"
                "## 상세 내역\n"
                "- 내부 생성 단계에서 일시 오류가 발생했습니다.\n"
                "- DB 조회 파이프라인과는 분리된 생성 단계 이슈일 수 있습니다.\n\n"
                "## 핵심 지표\n"
                "| 항목 | 상태 |\n"
                "| --- | --- |\n"
                "| 답변 생성 | 일시 오류 |\n"
                "| 재시도 권장 | 예 |\n\n"
                "## 인사이트\n"
                "- 동일 질문 재요청 시 정상 복구되는 경우가 많습니다.\n"
                "- 반복 시 모델/네트워크 상태를 점검하겠습니다.\n"
            )
            if persona == "chat":
                error_answer = (
                    "방금 답변 문장을 만드는 타이밍이 잠깐 꼬였습니다. "
                    "같은 질문을 한 번 더 보내주시면 바로 다시 이어서 볼게요."
                )
            return {
                "answer": error_answer,
                "verified": False,
                "data_sources": [],
                "error": f"답변 생성 오류: {e}",
            }
