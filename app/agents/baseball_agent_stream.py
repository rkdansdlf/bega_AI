"""Streaming and non-streaming query orchestration mixin for BaseballStatisticsAgent.

Extracted from `app/agents/baseball_agent.py` (Phase 3 / 8th split) to isolate
`process_query_stream` and `process_query` while preserving 100% API,
clock-freeze, and monkeypatch compatibility via mixin inheritance.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Any, AsyncGenerator, Dict, List, Optional

from .tool_caller import ToolCall, ToolResult

logger = logging.getLogger("app.agents.baseball_agent")


def _agent_module():
    from . import baseball_agent as _ba

    return _ba


class BaseballAgentStreamMixin:
    async def process_query_stream(
        self, query: str, context: Dict[str, Any] = None
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        통계 질문을 처리하고 진행 상황(이벤트)을 스트리밍합니다.
        """
        logger.info(
            "[BaseballAgent] Processing query stream query_chars=%d", len(query)
        )
        if context is None:
            context = {}
        elif not isinstance(context, dict):
            context = {}
        request_mode = str(context.get("request_mode", "stream"))
        process_started_at = time.perf_counter()
        analysis_started_at = process_started_at

        # --- 신규 추가: 일상 대화 처리기 ---
        if self._is_chitchat(query):
            response = self._get_chitchat_response(query)
            if response:
                yield {"type": "answer_chunk", "content": response}
                yield {
                    "type": "metadata",
                    "data": {
                        "tool_calls": [],
                        "tool_results": [],
                        "verified": True,
                        "data_sources": ["predefined"],
                        "intent": "general_conversation",
                        "planner_mode": "predefined",
                        "grounding_mode": "predefined",
                        "source_tier": "predefined",
                        "answer_sources": [],
                        "as_of_date": _agent_module().kst_today().isoformat(),
                        "fallback_reason": None,
                    },
                }
                return

        # 1. 의도 파악
        from ..ml.intent_router import predict_intent

        intent = predict_intent(query)

        if intent == "match_prediction":
            disclaimer = "\n\n[주의] 이 예측은 과거 데이터를 기반으로 한 확률적 추정일 뿐이며, 실제 경기 결과와 다를 수 있습니다. 도박이나 금전적 베팅의 근거로 사용할 수 없습니다."
            context["prompt_override"] = (
                "당신은 KBO 승부 예측 AI입니다. 다음 도구 실행 결과(데이터)를 바탕으로 승부를 예측하세요.\n"
                "분석 결과와 승리 확률을 명확히 제시하고, 그 근거(최근 성적, 상대 전적 등)를 설명하세요.\n"
                f"답변의 마지막에는 반드시 다음 면책 조항을 포함하세요: {disclaimer}\n\n"
                "질문: {question}\n\n데이터:\n{context}"
            )
        elif intent == "game_analysis":
            context["prompt_override"] = (
                "당신은 KBO 전문 데이터 분석가입니다. 제공된 WPA(승리 확률 기여도)나 클러치 데이터를 바탕으로 심층적인 분석을 제공하세요.\n"
                "단순한 수치 나열보다는, 그 수치가 의미하는 경기 상황의 중요도나 선수의 해결사 능력을 설명하는 데 집중하세요.\n\n"
                "질문: {question}\n\n데이터:\n{context}"
            )

        # 1단계: 도구 계획
        yield {"type": "status", "message": "질문 의도를 분석하고 있습니다..."}
        analysis_result = await self._analyze_query_and_plan_tools(query, context)
        analysis_ms = round((time.perf_counter() - analysis_started_at) * 1000, 2)
        planner_mode = analysis_result.get("planner_mode", "default_llm_planner")
        fallback_triggered = False
        intent = analysis_result.get("intent") or intent

        if analysis_result.get("direct_answer"):
            direct_answer = str(analysis_result.get("direct_answer", "")).strip()
            planner_cache_hit = bool(analysis_result.get("planner_cache_hit", False))
            yield {"type": "answer_chunk", "content": direct_answer}
            yield {
                "type": "metadata",
                "data": {
                    "tool_calls": [],
                    "tool_results": [],
                    "visualizations": [],
                    "verified": bool(analysis_result.get("verified", True)),
                    "data_sources": [],
                    "intent": intent,
                    "error": analysis_result.get("error"),
                    "planner_mode": planner_mode,
                    "planner_cache_hit": planner_cache_hit,
                    "tool_execution_mode": "none",
                    "grounding_mode": analysis_result.get(
                        "grounding_mode", "unsupported"
                    ),
                    "source_tier": analysis_result.get("source_tier", "none"),
                    "answer_sources": [],
                    "as_of_date": _agent_module().kst_today().isoformat(),
                    "fallback_reason": analysis_result.get("fallback_reason"),
                },
            }
            return

        if analysis_result["error"]:
            internal_error = str(analysis_result["error"])
            logger.warning(
                "[BaseballAgent] Analysis failed query_chars=%d error_present=%s",
                len(query),
                bool(internal_error),
            )
            heuristic_answer = self._build_known_explainer_answer(
                query,
                grounding_mode="unsupported",
                source_tier="none",
            )
            heuristic_verified = False
            heuristic_tool_calls: List[ToolCall] = []
            heuristic_tool_results: List[ToolResult] = []
            heuristic_data_sources = [
                {
                    "tool": "analysis",
                    "verified": False,
                    "error": "analysis_temporarily_unavailable",
                }
            ]

            if heuristic_answer:
                heuristic_verified = True
                heuristic_data_sources = [
                    {"tool": "builtin_knowledge", "verified": True}
                ]

            if not heuristic_answer:
                heuristic_answer = self._build_known_latest_answer(
                    query,
                    grounding_mode="latest_info",
                    source_tier="web",
                    as_of_date=_agent_module().kst_today().isoformat(),
                )
                if heuristic_answer:
                    heuristic_verified = True
                    heuristic_data_sources = [
                        {"tool": "builtin_latest", "verified": True}
                    ]

            if not heuristic_answer:
                query_lower = query.lower()
                if any(token in query_lower for token in ["팀", "구단"]) and any(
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
                ):
                    team_name = self._detect_team_alias_from_query(query)
                    year_match = re.search(r"(20\d{2})년", query)
                    year = (
                        int(year_match.group(1))
                        if year_match
                        else _agent_module().kst_today().year
                    )
                    if team_name:
                        heuristic_tool_calls = self._build_team_fast_path_tool_calls(
                            query, team_name, year
                        )
                        heuristic_tool_results = await self._execute_tool_batch_async(
                            heuristic_tool_calls
                        )
                        heuristic_answer = self._build_fast_path_answer(
                            query, heuristic_tool_results, chat_mode=True
                        )
                        if heuristic_answer:
                            heuristic_verified = True
                            heuristic_data_sources = [
                                {
                                    "tool": (
                                        result.data.get("source", "database")
                                        if isinstance(result.data, dict)
                                        else "database"
                                    ),
                                    "verified": bool(result.success),
                                }
                                for result in heuristic_tool_results
                            ]

            structured_error_answer = heuristic_answer or (
                "지금은 질문 분석 단계가 잠시 불안정해서 정확한 답변을 만들지 못했습니다.\n\n"
                "같은 질문을 한 번 더 보내주시면 대부분 바로 복구됩니다."
            )
            heuristic_tool_execution_mode = self._resolve_tool_execution_mode(
                heuristic_tool_calls
            )
            planner_status = (
                "analysis_error_fallback" if heuristic_verified else "analysis_error"
            )
            yield {
                "type": "answer_chunk",
                "content": structured_error_answer,
            }
            yield {
                "type": "metadata",
                "data": {
                    "tool_calls": [
                        {
                            "tool_name": tool_call.tool_name,
                            "parameters": tool_call.parameters,
                        }
                        for tool_call in heuristic_tool_calls
                    ],
                    "tool_results": [
                        {
                            "success": result.success,
                            "data": result.data,
                            "message": result.message,
                        }
                        for result in heuristic_tool_results
                    ],
                    "visualizations": [],
                    "verified": heuristic_verified,
                    "data_sources": heuristic_data_sources,
                    "intent": intent,
                    "error": (
                        None
                        if heuristic_verified
                        else "analysis_temporarily_unavailable"
                    ),
                    "planner_mode": planner_mode,
                    "planner_status": planner_status,
                    "planner_cache_hit": False,
                    "tool_execution_mode": heuristic_tool_execution_mode,
                    "grounding_mode": (
                        (
                            "structured_kbo"
                            if heuristic_tool_results
                            else "baseball_explainer"
                        )
                        if heuristic_verified
                        else "unsupported"
                    ),
                    "source_tier": (
                        ("database" if heuristic_tool_results else "builtin")
                        if heuristic_verified
                        else "none"
                    ),
                    "answer_sources": [],
                    "as_of_date": _agent_module().kst_today().isoformat(),
                    "fallback_reason": (
                        (
                            "analysis_error_fast_path_recovery"
                            if heuristic_tool_results
                            else "analysis_error_builtin_recovery"
                        )
                        if heuristic_verified
                        else "analysis_temporarily_unavailable"
                    ),
                },
            }
            return

        logger.info(
            "[Planner] mode=%s fallback_triggered=%s tool_count=%d analysis_ms=%s",
            planner_mode,
            fallback_triggered,
            len(analysis_result.get("tool_calls", [])),
            analysis_result.get("analysis_ms"),
        )

        # 2단계: 도구 실행
        tool_results = []
        tool_started_at = time.perf_counter()
        for tool_call in analysis_result["tool_calls"]:
            yield {
                "type": "tool_start",
                "tool": tool_call.tool_name,
                "params": tool_call.parameters,
            }

        tool_results = await self._execute_tool_batch_async(
            analysis_result.get("tool_calls", [])
        )
        tool_execution_mode = self._resolve_tool_execution_mode(
            analysis_result.get("tool_calls", [])
        )
        for tool_call, result in zip(analysis_result["tool_calls"], tool_results):
            yield {
                "type": "tool_result",
                "tool": tool_call.tool_name,
                "success": result.success,
                "message": result.message,
            }

        stats_followup_tool_call = self._build_stats_lookup_followup_tool_call(
            query, analysis_result, tool_results
        )
        if stats_followup_tool_call is not None:
            yield {
                "type": "tool_start",
                "tool": stats_followup_tool_call.tool_name,
                "params": stats_followup_tool_call.parameters,
            }
            followup_result = await self._execute_tool_call_async(
                stats_followup_tool_call
            )
            tool_results.append(followup_result)
            yield {
                "type": "tool_result",
                "tool": stats_followup_tool_call.tool_name,
                "success": followup_result.success,
                "message": followup_result.message,
            }

        # Fast-Path 품질 방어: 데이터가 빈약하면 LLM 분석 경로로 1회 폴백
        if (
            planner_mode == "fast_path"
            and analysis_result.get("intent") == "team_analysis"
            and self.fast_path_fallback_on_empty
            and request_mode != "completion"
            and not self._has_meaningful_tool_results(tool_results)
        ):
            fallback_triggered = True
            logger.info(
                "[Planner] mode=%s fallback_triggered=%s reason=insufficient_tool_data request_mode=%s",
                planner_mode,
                fallback_triggered,
                request_mode,
            )
            llm_fallback_plan = await self._analyze_query_with_llm(query, context)
            if not llm_fallback_plan.get("error"):
                fallback_tool_calls = self._prioritize_and_cap_tool_calls(
                    llm_fallback_plan.get("tool_calls", [])
                )

                fallback_results: List[ToolResult] = []
                for tool_call in fallback_tool_calls:
                    yield {
                        "type": "tool_start",
                        "tool": tool_call.tool_name,
                        "params": tool_call.parameters,
                    }
                fallback_results = await self._execute_tool_batch_async(
                    fallback_tool_calls
                )
                for tool_call, fallback_result in zip(
                    fallback_tool_calls, fallback_results
                ):
                    yield {
                        "type": "tool_result",
                        "tool": tool_call.tool_name,
                        "success": fallback_result.success,
                        "message": fallback_result.message,
                    }

                if self._has_meaningful_tool_results(fallback_results):
                    analysis_result = llm_fallback_plan
                    analysis_result["planner_mode"] = llm_fallback_plan.get(
                        "planner_mode", "default_llm_planner"
                    )
                    tool_results = fallback_results
                    planner_mode = analysis_result["planner_mode"]

        fallback_plan = self._build_low_grounding_fallback_plan(
            query, analysis_result, tool_results
        )
        for fallback_step in fallback_plan:
            fallback_tool_call = fallback_step["tool_call"]
            yield {
                "type": "tool_start",
                "tool": fallback_tool_call.tool_name,
                "params": fallback_tool_call.parameters,
            }
            fallback_result = await self._execute_tool_call_async(fallback_tool_call)
            tool_results.append(fallback_result)
            yield {
                "type": "tool_result",
                "tool": fallback_tool_call.tool_name,
                "success": fallback_result.success,
                "message": fallback_result.message,
            }
            if self._has_meaningful_tool_results([fallback_result]):
                fallback_triggered = True
                analysis_result["grounding_mode"] = fallback_step["grounding_mode"]
                analysis_result["source_tier"] = fallback_step["source_tier"]
                analysis_result["fallback_reason"] = fallback_step["fallback_reason"]
                break
        tool_ms = round((time.perf_counter() - tool_started_at) * 1000, 2)

        # 3단계: 답변 생성
        yield {
            "type": "status",
            "message": "분석된 데이터를 바탕으로 답변을 생성하고 있습니다...",
        }
        context["planner_mode"] = planner_mode
        grounding_mode = self._resolve_grounding_mode(
            intent, analysis_result, tool_results
        )
        source_tier = self._source_tier_from_tool_results(
            tool_results, analysis_result.get("source_tier")
        )
        answer_sources = self._build_answer_sources(tool_results)
        as_of_date = self._resolve_as_of_date(tool_results)
        fallback_reason = analysis_result.get("fallback_reason")
        context["grounding_mode"] = grounding_mode
        context["source_tier"] = source_tier
        context["as_of_date"] = as_of_date
        context["fallback_reason"] = fallback_reason
        answer_started_at = time.perf_counter()

        answer_error = None
        answer_verified = False
        answer_data_sources = []
        first_token_timeout_reason: Optional[str] = None
        fallback_answer_used = False

        def _build_safe_stream_error_answer(reason: str) -> str:
            del reason
            return (
                "답변 생성 중 연결이 잠시 불안정해 응답이 중단되었습니다.\n\n"
                "같은 질문을 다시 보내주시면 이어서 확인하겠습니다."
            )

        answer_attempt = 0
        prefetched_chunks: List[str] = []
        answer_iterator: Optional[AsyncGenerator[str, None]] = None
        if request_mode == "completion":
            effective_watchdog_seconds = self.chat_first_token_watchdog_seconds
            if planner_mode == "fast_path":
                effective_watchdog_seconds = max(
                    effective_watchdog_seconds,
                    30.0,
                )
            effective_retry_max_attempts = self.chat_first_token_retry_max_attempts
        elif request_mode == "stream":
            effective_watchdog_seconds = self.chat_stream_first_token_watchdog_seconds
            effective_retry_max_attempts = (
                self.chat_stream_first_token_retry_max_attempts
            )
        else:
            effective_watchdog_seconds = self.chat_first_token_watchdog_seconds
            effective_retry_max_attempts = self.chat_first_token_retry_max_attempts

        answer_context = dict(context or {})
        answer_context["planner_mode"] = planner_mode
        answer_context["intent"] = intent
        answer_context["grounding_mode"] = grounding_mode
        answer_context["source_tier"] = source_tier
        answer_context["as_of_date"] = as_of_date

        while True:
            answer_result = await self._generate_verified_answer(
                query, tool_results, answer_context
            )
            answer_error = answer_result.get("error")
            answer_verified = answer_result["verified"]
            answer_data_sources = answer_result.get("data_sources", [])
            prefetched_chunks = []
            answer_iterator = None

            retry_triggered = False
            answer_content = answer_result["answer"]
            if hasattr(answer_content, "__aiter__"):
                answer_iterator = answer_content.__aiter__()
                try:
                    async with asyncio.timeout(effective_watchdog_seconds):
                        first_chunk = await answer_iterator.__anext__()
                    if first_chunk:
                        prefetched_chunks.append(first_chunk)
                except TimeoutError:
                    if answer_attempt < effective_retry_max_attempts:
                        answer_attempt += 1
                        retry_triggered = True
                        logger.warning(
                            "[AnswerWatchdog] first_token_timeout retry=%d/%d timeout=%.1fs mode=%s",
                            answer_attempt,
                            effective_retry_max_attempts,
                            effective_watchdog_seconds,
                            request_mode,
                        )
                    else:
                        recovery = self._build_answer_generation_recovery_answer(
                            query,
                            tool_results,
                            answer_context,
                        )
                        if recovery:
                            logger.warning(
                                "[AnswerWatchdog] timeout_recovered query_chars=%d",
                                len(query),
                            )
                            first_token_timeout_reason = "first_token_timeout_recovered"
                            answer_error = None
                            answer_verified = bool(recovery.get("verified", False))
                            answer_iterator = None
                            fallback_answer_used = True
                            fallback_reason = (
                                fallback_reason or "answer_generation_recovery"
                            )
                            prefetched_chunks = [str(recovery.get("answer") or "")]
                        else:
                            timeout_message = (
                                "답변 첫 토큰 지연으로 재시도 한도를 초과했습니다."
                            )
                            logger.warning(
                                "[AnswerWatchdog] timeout_exhausted query_chars=%d",
                                len(query),
                            )
                            first_token_timeout_reason = "first_token_timeout_exhausted"
                            answer_error = "temporary_generation_issue"
                            answer_verified = False
                            answer_iterator = None
                            fallback_answer_used = True
                            prefetched_chunks = [
                                _build_safe_stream_error_answer(timeout_message)
                            ]
                except StopAsyncIteration:
                    answer_iterator = None
                except asyncio.CancelledError:
                    logger.info(
                        "[BaseballAgent] Answer stream prefetch cancelled query_chars=%d",
                        len(query),
                    )
                    raise
                except Exception as exc:
                    if answer_attempt < effective_retry_max_attempts:
                        answer_attempt += 1
                        retry_triggered = True
                        logger.warning(
                            "[AnswerWatchdog] first_token_error retry=%d/%d error_type=%s mode=%s",
                            answer_attempt,
                            effective_retry_max_attempts,
                            type(exc).__name__,
                            request_mode,
                        )
                    else:
                        logger.error(
                            "[BaseballAgent] Answer stream prefetch failed error_type=%s",
                            type(exc).__name__,
                        )
                        recovery = self._build_answer_generation_recovery_answer(
                            query,
                            tool_results,
                            answer_context,
                        )
                        if recovery:
                            answer_error = None
                            answer_verified = bool(recovery.get("verified", False))
                            answer_iterator = None
                            fallback_answer_used = True
                            fallback_reason = (
                                fallback_reason or "answer_generation_recovery"
                            )
                            prefetched_chunks = [str(recovery.get("answer") or "")]
                        else:
                            answer_error = "temporary_generation_issue"
                            answer_verified = False
                            answer_iterator = None
                            fallback_answer_used = True
                            prefetched_chunks = [
                                _build_safe_stream_error_answer(str(exc))
                            ]
            else:
                prefetched_chunks = [str(answer_content)]

            if retry_triggered:
                continue
            break
        first_token_ms = (
            round((time.perf_counter() - answer_started_at) * 1000, 2)
            if prefetched_chunks
            else None
        )
        answer_ms = round((time.perf_counter() - answer_started_at) * 1000, 2)
        total_ms = round((time.perf_counter() - process_started_at) * 1000, 2)

        public_answer_error = None
        if answer_error:
            logger.warning(
                "[BaseballAgent] user_error_hidden query_chars=%d error_code=%s",
                len(query),
                (
                    answer_error
                    if answer_error == "MANUAL_BASEBALL_DATA_REQUIRED"
                    else "temporary_generation_issue"
                ),
            )
            public_answer_error = (
                "MANUAL_BASEBALL_DATA_REQUIRED"
                if answer_error == "MANUAL_BASEBALL_DATA_REQUIRED"
                else "temporary_generation_issue"
            )

        def _build_metadata() -> Dict[str, Any]:
            request_context = self._maybe_current_request_context()
            model_usage_records = (
                request_context.model_usage_records
                if request_context is not None
                else []
            )
            serialized_tool_calls = []
            for call in analysis_result.get("tool_calls", []):
                if isinstance(call, ToolCall):
                    serialized_tool_calls.append(
                        {"tool_name": call.tool_name, "parameters": call.parameters}
                    )
                elif isinstance(call, dict):
                    serialized_tool_calls.append(call)

            serialized_tool_results = []
            for result in tool_results:
                if isinstance(result, ToolResult):
                    serialized_tool_results.append(
                        {
                            "success": result.success,
                            "data": result.data,
                            "message": result.message,
                        }
                    )
                elif isinstance(result, dict):
                    serialized_tool_results.append(result)

            return {
                "tool_calls": serialized_tool_calls,
                "tool_results": serialized_tool_results,
                "visualizations": self._generate_visualizations(tool_results),
                "verified": answer_verified,
                "data_sources": answer_data_sources,
                "intent": intent,
                "error": public_answer_error,
                "planner_mode": planner_mode,
                "planner_cache_hit": bool(
                    analysis_result.get("planner_cache_hit", False)
                ),
                "tool_execution_mode": tool_execution_mode,
                "fallback_triggered": fallback_triggered,
                "fallback_answer_used": fallback_answer_used,
                "grounding_mode": grounding_mode,
                "source_tier": source_tier,
                "answer_sources": answer_sources,
                "as_of_date": as_of_date,
                "fallback_reason": fallback_reason,
                "model_usage": model_usage_records,
                "perf": {
                    "total_ms": total_ms,
                    "analysis_ms": analysis_ms,
                    "tool_ms": tool_ms,
                    "answer_ms": answer_ms,
                    "first_token_ms": first_token_ms,
                    "tool_count": len(analysis_result.get("tool_calls", [])),
                    "tool_execution_mode": tool_execution_mode,
                    "planner_cache_hit": bool(
                        analysis_result.get("planner_cache_hit", False)
                    ),
                    "answer_retry_count": answer_attempt,
                    "request_mode": request_mode,
                    "first_token_watchdog_seconds": effective_watchdog_seconds,
                    "first_token_retry_max_attempts": effective_retry_max_attempts,
                    "first_token_timeout_reason": first_token_timeout_reason,
                    "planner_mode": planner_mode,
                    "model": self._resolve_perf_model_name(),
                },
            }

        emit_answer_before_metadata = (
            request_mode == "stream"
            and planner_mode in {"fast_path", "player_fast_path"}
            and any(bool(chunk) for chunk in prefetched_chunks)
        )

        if emit_answer_before_metadata:
            for chunk in prefetched_chunks:
                if chunk:
                    yield {"type": "answer_chunk", "content": chunk}
            yield {"type": "metadata", "data": _build_metadata()}
        else:
            yield {"type": "metadata", "data": _build_metadata()}
            for chunk in prefetched_chunks:
                if chunk:
                    yield {"type": "answer_chunk", "content": chunk}

        if answer_iterator is not None:
            try:
                async for chunk in answer_iterator:
                    yield {"type": "answer_chunk", "content": chunk}
            except asyncio.CancelledError:
                logger.info(
                    "[BaseballAgent] Answer stream iteration cancelled query_chars=%d",
                    len(query),
                )
                raise
            except Exception as exc:
                logger.error(
                    "[BaseballAgent] Answer stream iteration failed error_type=%s",
                    type(exc).__name__,
                )
                raise

    async def process_query(
        self, query: str, context: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Legacy wrapper for process_query_stream.
        """
        metadata = {}
        stream = self.process_query_stream(query, context)
        answer_chunks_buffer = []

        # Consume stream until metadata
        async for event in stream:
            if event["type"] == "metadata":
                metadata.update(event["data"])
                break
            elif event["type"] == "answer_chunk":
                answer_chunks_buffer.append(event["content"])

        async def combined_answer_generator():
            for chunk in answer_chunks_buffer:
                yield chunk
            async for event in stream:
                if event["type"] == "answer_chunk":
                    yield event["content"]

        return {"answer": combined_answer_generator(), **metadata}
