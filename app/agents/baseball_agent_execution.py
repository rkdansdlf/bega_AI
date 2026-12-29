"""Planner cache, tool batching/execution, and LLM stream telemetry mixin for BaseballStatisticsAgent.

Extracted from `app/agents/baseball_agent.py` (Phase 1 / 6th split) to isolate:
- Planner cache key/TTL/LRU storage
- Hallucinated parameter checks and serial/parallel/batched tool execution
- LLM stream wrapping, timeout/token resolution, and model usage observation

All shared state (`_PLANNER_CACHE`, `_PLANNER_CACHE_LOCK`) and monkeypatchable
constants/functions are resolved through `baseball_agent` to preserve 100%
runtime and test compatibility.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import re
import time
from copy import deepcopy
from typing import Any, AsyncGenerator, Dict, List, Optional

from ..core.chat_model_usage import ModelUsageEstimate
from ..observability.tracing import span
from .planner_prompts import PLAYER_LLM_MULTI_NAME_CAP
from .tool_caller import ToolCall, ToolResult

logger = logging.getLogger("app.agents.baseball_agent")


def _agent_module():
    from . import baseball_agent as _ba

    return _ba


class BaseballAgentExecutionMixin:
    @staticmethod
    def _normalize_planner_query(query: str) -> str:
        return re.sub(r"\s+", " ", str(query or "")).strip().casefold()

    @classmethod
    def _build_planner_context_signature(cls, context: Optional[Dict[str, Any]]) -> str:
        if not isinstance(context, dict):
            return "none"

        raw_items = context.get("history") or context.get("messages")
        if not isinstance(raw_items, list) or not raw_items:
            return "none"

        normalized_items: List[Dict[str, str]] = []
        for item in raw_items[-4:]:
            if not isinstance(item, dict):
                continue
            role = cls._normalize_planner_query(str(item.get("role", "")))[:24]
            content = cls._normalize_planner_query(str(item.get("content", "")))[:240]
            if not role and not content:
                continue
            normalized_items.append({"role": role, "content": content})

        if not normalized_items:
            return "none"

        digest = hashlib.sha256(
            json.dumps(
                normalized_items,
                ensure_ascii=False,
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        return digest[:16]

    def _resolve_planner_cache_ttl_seconds(
        self, context: Optional[Dict[str, Any]]
    ) -> int:
        if self._build_planner_context_signature(context) != "none":
            return int(
                getattr(
                    self,
                    "chat_planner_cache_history_ttl_seconds",
                    min(self.chat_planner_cache_ttl_seconds, 60),
                )
            )
        return int(self.chat_planner_cache_ttl_seconds)

    def _build_planner_cache_key(
        self, query: str, context: Optional[Dict[str, Any]]
    ) -> str:
        normalized_query = self._normalize_planner_query(query)
        context_signature = self._build_planner_context_signature(context)
        return f"{normalized_query}|context={context_signature}"

    def _get_cached_planner_plan(
        self, query: str, context: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        ttl_seconds = self._resolve_planner_cache_ttl_seconds(context)
        if ttl_seconds <= 0:
            return None

        cache_key = self._build_planner_cache_key(query, context)
        now = time.monotonic()
        agent_mod = _agent_module()
        with agent_mod._PLANNER_CACHE_LOCK:
            cached_entry = agent_mod._PLANNER_CACHE.get(cache_key)
            if cached_entry is None:
                return None
            cached_at, cached_plan = cached_entry
            age_seconds = now - cached_at
            if age_seconds > ttl_seconds:
                agent_mod._PLANNER_CACHE.pop(cache_key, None)
                return None
            agent_mod._PLANNER_CACHE.move_to_end(cache_key)

        plan = deepcopy(cached_plan)
        plan["planner_cache_hit"] = True
        plan["planner_cache_age_ms"] = round(age_seconds * 1000, 2)
        if "analysis_ms" not in plan:
            plan["analysis_ms"] = 0.0
        return plan

    def _store_planner_plan_cache(
        self,
        query: str,
        context: Optional[Dict[str, Any]],
        plan: Dict[str, Any],
    ) -> None:
        ttl_seconds = self._resolve_planner_cache_ttl_seconds(context)
        if ttl_seconds <= 0 or plan.get("error"):
            return

        cache_key = self._build_planner_cache_key(query, context)
        cached_plan = deepcopy(plan)
        cached_plan.pop("planner_cache_hit", None)
        cached_plan.pop("planner_cache_age_ms", None)

        agent_mod = _agent_module()
        with agent_mod._PLANNER_CACHE_LOCK:
            agent_mod._PLANNER_CACHE[cache_key] = (time.monotonic(), cached_plan)
            agent_mod._PLANNER_CACHE.move_to_end(cache_key)
            while len(agent_mod._PLANNER_CACHE) > self.chat_planner_cache_max_entries:
                agent_mod._PLANNER_CACHE.popitem(last=False)

    @staticmethod
    def _has_hallucinated_tool_parameters(parameters: Dict[str, Any]) -> bool:
        hallucination_indicators = [
            "DATE_FROM_STEP",
            "YEAR_FROM_CONTEXT",
            "STEP",
            "FROM",
            "{{",
            "}}",
            "추출된 날짜",
            "추출된 선수명",
            "확인된 선수명",
            "DATE_FROM_",
            "YEAR_FROM_",
        ]
        for param_val in parameters.values():
            if isinstance(param_val, str) and any(
                indicator in param_val.upper() for indicator in hallucination_indicators
            ):
                return True
        return False

    def _eligible_player_stats_batch_spec(
        self, tool_calls: List[ToolCall]
    ) -> Optional[Dict[str, Any]]:
        if not 2 <= len(tool_calls) <= PLAYER_LLM_MULTI_NAME_CAP:
            return None
        if any(call.tool_name != "get_player_stats" for call in tool_calls):
            return None

        player_names: List[str] = []
        years: set[int] = set()
        positions: set[str] = set()

        for call in tool_calls:
            player_name = self._normalize_player_name_candidate(
                call.parameters.get("player_name")
            )
            year = call.parameters.get("year")
            position = str(call.parameters.get("position") or "both").strip() or "both"
            if len(player_name) < 2 or not isinstance(year, int):
                return None
            player_names.append(player_name)
            years.add(year)
            positions.add(position)

        if len(years) != 1 or len(positions) != 1:
            return None

        return {
            "player_names": player_names,
            "year": next(iter(years)),
            "position": next(iter(positions)),
        }

    async def _execute_batched_player_stats_tool_calls_async(
        self, tool_calls: List[ToolCall]
    ) -> Optional[List[ToolResult]]:
        batch_spec = self._eligible_player_stats_batch_spec(tool_calls)
        db_query_tool = getattr(self, "db_query_tool", None)
        if batch_spec is None or not hasattr(
            db_query_tool, "get_player_season_stats_batch"
        ):
            return None

        try:
            raw_results = await db_query_tool.get_player_season_stats_batch(
                batch_spec["player_names"],
                batch_spec["year"],
                batch_spec["position"],
            )
        except Exception as exc:
            logger.warning(
                "[PlayerBatchLookup] used=false reason=execution_error error_type=%s",
                type(exc).__name__,
            )
            return None

        if not isinstance(raw_results, list) or len(raw_results) != len(tool_calls):
            logger.warning(
                "[PlayerBatchLookup] used=false reason=invalid_result_shape count=%s expected=%d",
                len(raw_results) if isinstance(raw_results, list) else "n/a",
                len(tool_calls),
            )
            return None

        logger.info(
            "[PlayerBatchLookup] used=true count=%d year=%s position=%s",
            len(tool_calls),
            batch_spec["year"],
            batch_spec["position"],
        )

        tool_results: List[ToolResult] = []
        for tool_call, raw_result in zip(tool_calls, raw_results):
            if not isinstance(raw_result, dict):
                return None

            requested_name = (
                self._normalize_player_name_candidate(
                    tool_call.parameters.get("player_name")
                )
                or str(tool_call.parameters.get("player_name") or "").strip()
            )
            if raw_result.get("error"):
                tool_results.append(
                    ToolResult(
                        success=False,
                        data=raw_result,
                        message=f"DB 조회 오류: {raw_result['error']}",
                    )
                )
                continue

            if not raw_result.get("found"):
                tool_results.append(
                    ToolResult(
                        success=True,
                        data=raw_result,
                        message=(
                            f"{batch_spec['year']}년 '{requested_name}' 선수의 기록을 찾을 수 없습니다. "
                            "선수명 확인이나 다른 연도를 시도해보세요."
                        ),
                    )
                )
                continue

            tool_results.append(
                ToolResult(
                    success=True,
                    data=raw_result,
                    message=(
                        f"{batch_spec['year']}년 {requested_name} 선수 통계를 성공적으로 조회했습니다."
                    ),
                )
            )

        return tool_results

    async def _execute_tool_call_async(self, tool_call: ToolCall) -> ToolResult:
        if self._has_hallucinated_tool_parameters(tool_call.parameters):
            return ToolResult(
                success=False,
                data={},
                message=f"매개변수 오류: {tool_call.tool_name}",
            )
        with span("tool", tool_call.tool_name):
            return await self.tool_caller.execute_tool_async(tool_call)

    async def _execute_tool_batch_async(
        self, tool_calls: List[ToolCall]
    ) -> List[ToolResult]:
        if not tool_calls:
            return []

        batched_player_results = (
            await self._execute_batched_player_stats_tool_calls_async(tool_calls)
        )
        if batched_player_results is not None:
            return batched_player_results

        execution_mode = self._resolve_tool_execution_mode(tool_calls)
        if execution_mode == "sequential":
            return [
                await self._execute_tool_call_async(tool_call)
                for tool_call in tool_calls
            ]
        if execution_mode == "mixed":
            return await self._execute_tool_batch_mixed_async(tool_calls)

        return await self._execute_parallel_tool_batch_async(tool_calls)

    async def _execute_parallel_tool_batch_async(
        self, tool_calls: List[ToolCall]
    ) -> List[ToolResult]:
        executable_calls: List[ToolCall] = []
        executable_indexes: List[int] = []
        results: List[Optional[ToolResult]] = [None] * len(tool_calls)

        for index, tool_call in enumerate(tool_calls):
            if self._has_hallucinated_tool_parameters(tool_call.parameters):
                results[index] = ToolResult(
                    success=False,
                    data={},
                    message=f"매개변수 오류: {tool_call.tool_name}",
                )
            else:
                executable_calls.append(tool_call)
                executable_indexes.append(index)

        parallel_results = await self.tool_caller.execute_multiple_tools_parallel(
            executable_calls,
            max_concurrency=self.chat_tool_parallel_max_concurrency,
        )
        for index, result in zip(executable_indexes, parallel_results):
            results[index] = result

        return [
            (
                result
                if result is not None
                else ToolResult(success=False, data={}, message="도구 실행 중 오류")
            )
            for result in results
        ]

    async def _execute_tool_batch_mixed_async(
        self, tool_calls: List[ToolCall]
    ) -> List[ToolResult]:
        results: List[Optional[ToolResult]] = [None] * len(tool_calls)
        parallel_calls: List[ToolCall] = []
        parallel_indexes: List[int] = []

        for index, tool_call in enumerate(tool_calls):
            if self._has_hallucinated_tool_parameters(tool_call.parameters):
                results[index] = ToolResult(
                    success=False,
                    data={},
                    message=f"매개변수 오류: {tool_call.tool_name}",
                )
                continue

            if self._is_serial_tool_call(tool_call):
                results[index] = await self._execute_tool_call_async(tool_call)
                continue

            parallel_calls.append(tool_call)
            parallel_indexes.append(index)

        if parallel_calls:
            parallel_results = await self.tool_caller.execute_multiple_tools_parallel(
                parallel_calls,
                max_concurrency=self.chat_tool_parallel_max_concurrency,
            )
            for index, result in zip(parallel_indexes, parallel_results):
                results[index] = result

        return [
            (
                result
                if result is not None
                else ToolResult(success=False, data={}, message="도구 실행 중 오류")
            )
            for result in results
        ]

    def _is_serial_tool_call(self, tool_call: ToolCall) -> bool:
        serial_tools = getattr(
            self,
            "chat_tool_parallel_serial_tools",
            _agent_module().SERIAL_DB_TOOL_NAMES,
        )
        return tool_call.tool_name in serial_tools

    def _resolve_tool_execution_mode(self, tool_calls: List[ToolCall]) -> str:
        if not tool_calls:
            return "none"
        if len(tool_calls) == 1 or not self.chat_tool_parallel_enabled:
            return "sequential"
        has_serial_tool = any(self._is_serial_tool_call(call) for call in tool_calls)
        has_parallel_safe_tool = any(
            not self._is_serial_tool_call(call) for call in tool_calls
        )
        if has_serial_tool and has_parallel_safe_tool:
            if getattr(self, "chat_tool_parallel_split_batch_enabled", True):
                return "mixed"
            return "sequential"
        if has_serial_tool:
            return "sequential"
        return "parallel"

    def _resolve_llm_planner_max_tokens(self, planner_mode: str) -> Optional[int]:
        analysis_max_tokens = (
            self.chat_analysis_max_tokens if self.chat_dynamic_token_enabled else None
        )
        if not isinstance(analysis_max_tokens, int):
            return analysis_max_tokens
        if planner_mode in {"team_llm_planner", "player_llm_planner"}:
            return min(
                _agent_module().COMPACT_LLM_PLANNER_TOKEN_CAP, analysis_max_tokens
            )
        return analysis_max_tokens

    def _observe_model_attempt(
        self,
        *,
        model_usage_records: list[ModelUsageEstimate] | None,
        usage_role: str,
        provider: str,
        model: str,
        messages: Any,
        output_text: str,
        outcome: str,
    ) -> None:
        if model_usage_records is None:
            return

        agent_mod = _agent_module()
        record = agent_mod.estimate_model_usage(
            self.model_pricing_catalog,
            role=usage_role,
            provider=provider,
            model=model,
            messages=messages,
            output_text=output_text,
            outcome=outcome,
        )
        model_usage_records.append(record)
        try:
            agent_mod.record_model_usage_estimate(record)
        except Exception as exc:  # noqa: BLE001
            logger.debug(
                "[ModelRouting] usage metric recording failed error_type=%s",
                type(exc).__name__,
            )

    @staticmethod
    def _generator_supports_keyword(generator: Any, keyword: str) -> bool:
        try:
            parameters = inspect.signature(generator).parameters.values()
        except (TypeError, ValueError):
            return False
        return any(
            parameter.name == keyword or parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in parameters
        )

    def _configured_model_usage_identity(
        self, model_override: Optional[str]
    ) -> tuple[str, str]:
        if self.settings is None:
            return "openrouter", "unknown"
        if getattr(self.settings, "llm_provider", None) == "gemini":
            return "gemini", str(
                model_override or getattr(self.settings, "gemini_model", "unknown")
            )
        return "openrouter", str(
            model_override or getattr(self.settings, "openrouter_model", "unknown")
        )

    def _observe_legacy_llm_stream(
        self,
        stream: AsyncGenerator[str, None],
        *,
        messages: List[Dict[str, str]],
        model_override: Optional[str],
        usage_role: str,
        model_usage_records: list[ModelUsageEstimate] | None,
    ) -> AsyncGenerator[str, None]:
        provider, model = self._configured_model_usage_identity(model_override)

        async def _stream_with_observation() -> AsyncGenerator[str, None]:
            chunks: list[str] = []
            outcome = "failed"
            try:
                async for chunk in stream:
                    if chunk:
                        chunks.append(str(chunk))
                    yield chunk
                outcome = "success"
            finally:
                self._observe_model_attempt(
                    model_usage_records=model_usage_records,
                    usage_role=usage_role,
                    provider=provider,
                    model=model,
                    messages=messages,
                    output_text="".join(chunks),
                    outcome=outcome,
                )

        return _stream_with_observation()

    def _call_llm_stream(
        self,
        messages: List[Dict[str, str]],
        *,
        max_tokens: Optional[int],
        model_override: Optional[str] = None,
        usage_role: str,
    ):
        request_context = self._maybe_current_request_context()
        model_usage_records = (
            request_context.model_usage_records if request_context is not None else None
        )
        supports_usage_observer = self._generator_supports_keyword(
            self.llm_generator, "usage_observer"
        )
        usage_observer = None
        if supports_usage_observer:
            usage_observer = lambda **payload: self._observe_model_attempt(
                model_usage_records=model_usage_records,
                usage_role=usage_role,
                **payload,
            )

        call_kwargs: Dict[str, Any] = {"max_tokens": max_tokens}
        if usage_observer is not None:
            call_kwargs["usage_observer"] = usage_observer
        accepted_model_override = model_override
        if model_override:
            try:
                stream = self.llm_generator(
                    messages,
                    model_override=model_override,
                    **call_kwargs,
                )
            except TypeError:
                logger.warning(
                    "[ModelRouting] llm_generator does not support model_override; using default model"
                )
                accepted_model_override = None
                stream = self.llm_generator(messages, **call_kwargs)
        else:
            stream = self.llm_generator(messages, **call_kwargs)
        if supports_usage_observer:
            return stream
        return self._observe_legacy_llm_stream(
            stream,
            messages=messages,
            model_override=accepted_model_override,
            usage_role=usage_role,
            model_usage_records=model_usage_records,
        )

    def _resolve_planner_model_override(self, planner_mode: str) -> Optional[str]:
        del planner_mode
        return getattr(self, "chat_planner_model_name", None) or None

    def _resolve_answer_model_override(
        self, query: str, tool_results: List[ToolResult]
    ) -> Optional[str]:
        del query, tool_results
        return getattr(self, "chat_answer_model_name", None) or None

    def _resolve_llm_planner_timeout_seconds(self, planner_mode: str) -> float:
        default_timeout = max(
            0.1,
            float(
                getattr(
                    self,
                    "chat_planner_timeout_seconds",
                    _agent_module().DEFAULT_LLM_PLANNER_TIMEOUT_SECONDS,
                )
            ),
        )
        compact_timeout = max(
            0.1,
            float(
                getattr(
                    self,
                    "chat_compact_planner_timeout_seconds",
                    _agent_module().COMPACT_LLM_PLANNER_TIMEOUT_SECONDS,
                )
            ),
        )
        if planner_mode in {"team_llm_planner", "player_llm_planner"}:
            return min(default_timeout, compact_timeout)
        return default_timeout
