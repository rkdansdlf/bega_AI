"""
야구 통계/지식 응답용 에이전트입니다.

이 에이전트는 환각을 줄이기 위해 실제 DB, 검증된 문서, 최신 검색 결과를
우선 순위에 따라 사용합니다.
"""

import re
import json
import hashlib
import logging
import asyncio
import time
import inspect
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
from threading import RLock
from typing import Dict, List, Any, Optional, Union, AsyncGenerator
import psycopg
from decimal import Decimal
from datetime import date, datetime

from ..tools.database_query import DatabaseQueryTool
from ..tools.regulation_query import RegulationQueryTool
from ..tools.game_query import GameQueryTool, parse_strict_iso_date
from ..tools.document_query import DocumentQueryTool
from ..tools.team_display import replace_team_codes
from ..core.tools.datetime_tool import (
    get_current_datetime,
    get_baseball_season_info,
)  # 신규 도구 임포트
from ..core.chat_model_usage import (
    ModelPricingCatalog,
    ModelUsageEstimate,
    estimate_model_usage,
)
from ..core.chat_cost_metrics import record_model_usage_estimate
from ..core.time import kst_now, kst_today
from .chat_intent_router import ChatIntent, ChatIntentRouter, IntentDecision
from .chat_renderers import ChatRendererRegistry
from .tool_caller import ToolCaller, ToolCall, ToolDefinition, ToolResult
from .baseball_agent_bundle_answers import (
    BaseballAgentBundleAnswerMixin,
    DateTimeEncoder,
)

from ..observability.tracing import span

logger = logging.getLogger(__name__)
_PLANNER_CACHE_LOCK = RLock()
_PLANNER_CACHE: "OrderedDict[str, tuple[float, Dict[str, Any]]]" = OrderedDict()
_AGENT_RUNTIME_LOCK = RLock()
_AGENT_RUNTIME_COUNTER = 0
_TOOL_DEFINITION_LOCK = RLock()
_DEFAULT_TOOL_DEFINITIONS: tuple["ToolDefinition", ...] | None = None
_REQUEST_CONTEXT: ContextVar["AgentRequestContext | None"] = ContextVar(
    "baseball_agent_request_context",
    default=None,
)
_REQUEST_RESOURCE_ATTRS = frozenset(
    {
        "connection",
        "db_query_tool",
        "regulation_query_tool",
        "game_query_tool",
        "document_query_tool",
        "game_strategist",
        "match_predictor",
    }
)

from ..core.prompts import (
    FOLLOWUP_PROMPT,
    COACH_PROMPT,
    DEFAULT_ANSWER_PROMPT,
    EXPLAINER_ANSWER_PROMPT,
    LATEST_ANSWER_PROMPT,
)  # SYSTEM_PROMPT 임포트
from ..core.entity_extractor import (
    build_invalid_season_year_message,
    extract_entities_from_query,
    extract_team,
)  # 엔티티 추출 임포트
from ..config import Settings
from .planner_prompts import PlannerPromptMixin, PLAYER_LLM_MULTI_NAME_CAP
from .player_name_normalization import PlayerNameNormalizationMixin
from .answer_text import ChatbotAnswerTextMixin
from .baseball_agent_answers import BaseballAgentAnswerMixin
from .baseball_agent_planning import BaseballAgentPlanningMixin
from .baseball_agent_tools import (
    BaseballAgentToolsMixin,
    TEAM_CODE_TO_NAME,
    _LEADERBOARD_LIMIT_MAX,
    _LEADERBOARD_LIMIT_MIN,
)
from .baseball_agent_deterministic_answers import (
    BaseballAgentDeterministicAnswerMixin,
    _COUNTING_LEADERBOARD_STATS,
    _LEADERBOARD_QUALITY_TOP_N,
    _leaderboard_data_quality_issue,
)
from .baseball_agent_execution import BaseballAgentExecutionMixin
from .baseball_agent_query_helpers import BaseballAgentQueryHelpersMixin
from .baseball_agent_llm_planner import BaseballAgentLlmPlannerMixin
from .baseball_agent_answer_pipeline import BaseballAgentAnswerPipelineMixin


@dataclass(slots=True)
class AgentRequestContext:
    runtime_id: int
    connection: psycopg.AsyncConnection
    db_query_tool: DatabaseQueryTool
    regulation_query_tool: RegulationQueryTool
    game_query_tool: GameQueryTool
    document_query_tool: DocumentQueryTool
    game_strategist: Any
    match_predictor: Any
    model_usage_records: list[ModelUsageEstimate] = field(default_factory=list)

    @classmethod
    def create(
        cls,
        *,
        runtime_id: int,
        connection: psycopg.AsyncConnection,
        settings: Optional[Settings],
        baseball_connection: Optional[Any] = None,
    ) -> "AgentRequestContext":
        from ..core.game_strategist import GameStrategist
        from ..core.match_predictor import MatchPredictor

        baseball_data_connection = (
            baseball_connection if baseball_connection is not None else connection
        )
        return cls(
            runtime_id=runtime_id,
            connection=connection,
            db_query_tool=DatabaseQueryTool(baseball_data_connection),
            regulation_query_tool=RegulationQueryTool(connection),
            game_query_tool=GameQueryTool(baseball_data_connection),
            document_query_tool=DocumentQueryTool(
                connection,
                settings=settings,
            ),
            game_strategist=GameStrategist(baseball_data_connection),
            match_predictor=MatchPredictor(baseball_data_connection),
        )


@dataclass(slots=True)
class AgentRequestContextHandle:
    request_context: AgentRequestContext
    previous_request_context: AgentRequestContext | None
    context_count: int


class BaseballAgentRuntime:
    """Shared runtime for a singleton baseball agent plus request-bound contexts."""

    def __init__(
        self,
        *,
        llm_generator,
        settings: Optional[Settings] = None,
        fast_path_enabled: bool = True,
        fast_path_scope: str = "team",
        fast_path_min_messages: int = 1,
        fast_path_tool_cap: int = 2,
        fast_path_fallback_on_empty: bool = True,
        chat_dynamic_token_enabled: bool = True,
        chat_analysis_max_tokens: int = 350,
        chat_answer_max_tokens_short: int = 1400,
        chat_answer_max_tokens_long: int = 2600,
        chat_answer_max_tokens_team: int = 900,
        chat_tool_result_max_chars: int = 2200,
        chat_tool_result_max_items: int = 8,
        chat_first_token_watchdog_seconds: float = 20.0,
        chat_first_token_retry_max_attempts: int = 1,
        chat_stream_first_token_watchdog_seconds: float = 10.0,
        chat_stream_first_token_retry_max_attempts: int = 0,
        tool_definitions: tuple[ToolDefinition, ...] | None = None,
        tool_description_text: str | None = None,
        latest_baseball_tool: Any = None,
    ) -> None:
        global _AGENT_RUNTIME_COUNTER

        with _AGENT_RUNTIME_LOCK:
            _AGENT_RUNTIME_COUNTER += 1
            self.runtime_id = _AGENT_RUNTIME_COUNTER

        self._lock = RLock()
        self._request_context_count = 0
        self._team_name_cache: Dict[str, str] | None = None
        self.llm_generator = llm_generator
        self.settings = settings
        self.model_pricing_catalog = ModelPricingCatalog.from_json(
            getattr(settings, "chat_model_pricing_json", None)
            if settings is not None
            else None
        )
        self.fast_path_enabled = fast_path_enabled
        self.fast_path_scope = fast_path_scope
        self.fast_path_min_messages = max(0, int(fast_path_min_messages))
        self.fast_path_tool_cap = max(1, int(fast_path_tool_cap))
        self.fast_path_fallback_on_empty = fast_path_fallback_on_empty
        self.chat_dynamic_token_enabled = chat_dynamic_token_enabled
        self.chat_analysis_max_tokens = max(64, int(chat_analysis_max_tokens))
        self.chat_answer_max_tokens_short = max(256, int(chat_answer_max_tokens_short))
        self.chat_answer_max_tokens_long = max(
            self.chat_answer_max_tokens_short, int(chat_answer_max_tokens_long)
        )
        requested_team_tokens = int(chat_answer_max_tokens_team)
        self.chat_answer_max_tokens_team = max(
            256,
            min(self.chat_answer_max_tokens_short, requested_team_tokens),
        )
        self.chat_tool_result_max_chars = max(400, int(chat_tool_result_max_chars))
        self.chat_tool_result_max_items = max(1, int(chat_tool_result_max_items))
        self.chat_planner_timeout_seconds = max(
            0.1,
            float(
                getattr(
                    self.settings,
                    "chat_planner_timeout_seconds",
                    DEFAULT_LLM_PLANNER_TIMEOUT_SECONDS,
                )
            ),
        )
        self.chat_compact_planner_timeout_seconds = max(
            0.1,
            float(
                getattr(
                    self.settings,
                    "chat_compact_planner_timeout_seconds",
                    COMPACT_LLM_PLANNER_TIMEOUT_SECONDS,
                )
            ),
        )
        self.chat_first_token_watchdog_seconds = max(
            1.0, float(chat_first_token_watchdog_seconds)
        )
        self.chat_first_token_retry_max_attempts = max(
            0, int(chat_first_token_retry_max_attempts)
        )
        self.chat_stream_first_token_watchdog_seconds = max(
            1.0, float(chat_stream_first_token_watchdog_seconds)
        )
        self.chat_stream_first_token_retry_max_attempts = max(
            0, int(chat_stream_first_token_retry_max_attempts)
        )
        self.chat_tool_parallel_enabled = bool(
            getattr(self.settings, "chat_tool_parallel_enabled", True)
        )
        self.chat_tool_parallel_split_batch_enabled = bool(
            getattr(self.settings, "chat_tool_parallel_split_batch_enabled", True)
        )
        configured_serial_tools = list(
            getattr(self.settings, "chat_tool_parallel_serial_tools", [])
        )
        if configured_serial_tools:
            self.chat_tool_parallel_serial_tools = {
                str(tool_name).strip()
                for tool_name in configured_serial_tools
                if str(tool_name).strip()
            }
        else:
            self.chat_tool_parallel_serial_tools = set(SERIAL_DB_TOOL_NAMES)
        self.chat_tool_parallel_max_concurrency = max(
            1, int(getattr(self.settings, "chat_tool_parallel_max_concurrency", 2))
        )
        self.chat_planner_cache_ttl_seconds = max(
            0, int(getattr(self.settings, "chat_planner_cache_ttl_seconds", 60))
        )
        self.chat_planner_cache_history_ttl_seconds = max(
            0,
            int(
                getattr(
                    self.settings,
                    "chat_planner_cache_history_ttl_seconds",
                    min(self.chat_planner_cache_ttl_seconds, 60),
                )
            ),
        )
        self.chat_planner_cache_max_entries = max(
            32, int(getattr(self.settings, "chat_planner_cache_max_entries", 512))
        )
        self.chat_planner_model_name = self._settings_optional_str(
            "chat_planner_model_name"
        )
        self.chat_answer_model_name = self._settings_optional_str(
            "chat_answer_model_name"
        )
        self.tool_definitions = tool_definitions or _get_default_tool_definitions()
        self.tool_description_text = (
            tool_description_text
            if tool_description_text is not None
            else ToolCaller.describe_definitions(self.tool_definitions)
        )
        self.latest_baseball_tool = latest_baseball_tool
        self.chat_intent_router = ChatIntentRouter(
            fast_path_enabled=self.fast_path_enabled,
            fast_path_scope=self.fast_path_scope,
        )
        self.chat_renderer_registry = ChatRendererRegistry()
        self.tool_caller_factory = ToolCaller.from_definitions(
            self.tool_definitions,
            tool_descriptions=self.tool_description_text,
        )
        self.shared_agent = BaseballStatisticsAgent.__new__(BaseballStatisticsAgent)
        self.shared_agent._apply_shared_runtime(self)

        logger.info(
            "[AgentRuntime] event=created runtime_id=%d provider=%s model=%s",
            self.runtime_id,
            getattr(self.settings, "llm_provider", "unknown"),
            self._resolve_perf_model_name(),
        )
        if self.chat_answer_max_tokens_team != requested_team_tokens:
            logger.info(
                "[AnswerConfig] team_tokens_requested=%d clamped_to=%d short_cap=%d",
                requested_team_tokens,
                self.chat_answer_max_tokens_team,
                self.chat_answer_max_tokens_short,
            )
        logger.info(
            "[PlannerConfig] fast_path_enabled=%s scope=%s min_messages=%d tool_cap=%d fallback_on_empty=%s",
            self.fast_path_enabled,
            self.fast_path_scope,
            self.fast_path_min_messages,
            self.fast_path_tool_cap,
            self.fast_path_fallback_on_empty,
        )
        logger.info(
            "[AnswerConfig] dynamic_token=%s analysis_max=%d answer_short=%d answer_team=%d answer_long=%d tool_chars=%d tool_items=%d",
            self.chat_dynamic_token_enabled,
            self.chat_analysis_max_tokens,
            self.chat_answer_max_tokens_short,
            self.chat_answer_max_tokens_team,
            self.chat_answer_max_tokens_long,
            self.chat_tool_result_max_chars,
            self.chat_tool_result_max_items,
        )
        logger.info(
            "[AnswerWatchdog] default_watchdog_seconds=%.1f default_retry_max_attempts=%d stream_watchdog_seconds=%.1f stream_retry_max_attempts=%d",
            self.chat_first_token_watchdog_seconds,
            self.chat_first_token_retry_max_attempts,
            self.chat_stream_first_token_watchdog_seconds,
            self.chat_stream_first_token_retry_max_attempts,
        )
        logger.info(
            "[ExecutionConfig] tool_parallel_enabled=%s split_batch=%s tool_parallel_max_concurrency=%d serial_tool_count=%d planner_cache_ttl_seconds=%d planner_cache_history_ttl_seconds=%d planner_cache_max_entries=%d",
            self.chat_tool_parallel_enabled,
            self.chat_tool_parallel_split_batch_enabled,
            self.chat_tool_parallel_max_concurrency,
            len(self.chat_tool_parallel_serial_tools),
            self.chat_planner_cache_ttl_seconds,
            self.chat_planner_cache_history_ttl_seconds,
            self.chat_planner_cache_max_entries,
        )
        logger.info(
            "[ToolRegistry] runtime_id=%d tool_count=%d shared_description_chars=%d",
            self.runtime_id,
            len(self.tool_definitions),
            len(self.tool_description_text),
        )
        logger.info(
            "[PlannerTimeoutConfig] default_timeout=%.1fs compact_timeout=%.1fs",
            self.chat_planner_timeout_seconds,
            self.chat_compact_planner_timeout_seconds,
        )
        logger.info(
            "[ModelRouting] planner_model=%s answer_model=%s",
            self.chat_planner_model_name or "default",
            self.chat_answer_model_name or "default",
        )

    def _resolve_perf_model_name(self) -> str:
        if self.settings is None:
            return "unknown"
        if getattr(self.settings, "llm_provider", None) == "gemini":
            return getattr(self.settings, "gemini_model", "unknown")
        return getattr(self.settings, "openrouter_model", "unknown")

    def _settings_optional_str(self, name: str) -> Optional[str]:
        value = (
            getattr(self.settings, name, None) if self.settings is not None else None
        )
        normalized = str(value or "").strip()
        return normalized or None

    def get_team_name_cache(self) -> Dict[str, str] | None:
        with self._lock:
            return self._team_name_cache

    def set_team_name_cache(self, mapping: Dict[str, str]) -> None:
        with self._lock:
            self._team_name_cache = dict(mapping)

    def enter_request_context(
        self,
        connection: psycopg.AsyncConnection,
        *,
        baseball_connection: Optional[Any] = None,
    ) -> AgentRequestContextHandle:
        with self._lock:
            self._request_context_count += 1
            request_context_count = self._request_context_count

        request_context = AgentRequestContext.create(
            runtime_id=self.runtime_id,
            connection=connection,
            settings=self.settings,
            baseball_connection=baseball_connection,
        )
        previous_request_context = _REQUEST_CONTEXT.get()
        _REQUEST_CONTEXT.set(request_context)
        logger.info(
            "[AgentRuntime] event=request_context runtime_id=%d context_count=%d conn_id=%s tool_registry_reused=true tool_count=%d",
            self.runtime_id,
            request_context_count,
            id(connection),
            len(self.tool_definitions),
        )
        return AgentRequestContextHandle(
            request_context=request_context,
            previous_request_context=previous_request_context,
            context_count=request_context_count,
        )

    def exit_request_context(self, handle: AgentRequestContextHandle) -> None:
        current_request_context = _REQUEST_CONTEXT.get()
        if current_request_context is handle.request_context:
            _REQUEST_CONTEXT.set(handle.previous_request_context)
            return

        logger.warning(
            "[AgentRuntime] event=request_context_cleanup_mismatch runtime_id=%d context_count=%d current_runtime_id=%s restore_skipped=true",
            self.runtime_id,
            handle.context_count,
            getattr(current_request_context, "runtime_id", None),
        )

    @contextmanager
    def request_context(
        self,
        connection: psycopg.AsyncConnection,
        *,
        baseball_connection: Optional[Any] = None,
    ):
        handle = self.enter_request_context(
            connection, baseball_connection=baseball_connection
        )
        try:
            yield handle.request_context
        finally:
            self.exit_request_context(handle)


class _ToolDefinitionRecorder:
    def __init__(self) -> None:
        self.definitions: list[ToolDefinition] = []

    def register_tool(
        self,
        tool_name: str,
        description: str,
        parameters_schema: Dict[str, str],
        function,
    ) -> None:
        handler_attr = getattr(function, "__name__", "")
        if not handler_attr:
            raise RuntimeError(f"Unable to resolve handler attribute for {tool_name}")
        self.definitions.append(
            ToolDefinition(
                tool_name=tool_name,
                description=description,
                parameters_schema=parameters_schema,
                handler_attr=handler_attr,
            )
        )


def _get_default_tool_definitions() -> tuple[ToolDefinition, ...]:
    global _DEFAULT_TOOL_DEFINITIONS
    with _TOOL_DEFINITION_LOCK:
        if _DEFAULT_TOOL_DEFINITIONS is None:
            _DEFAULT_TOOL_DEFINITIONS = BaseballStatisticsAgent.build_tool_definitions()
    return _DEFAULT_TOOL_DEFINITIONS


def clean_json_response(response: str) -> str:
    """LLM 응답에서 순수 JSON 추출 및 정제"""
    # 코드 블록 제거
    response = re.sub(r"```json\s*", "", response)
    response = re.sub(r"```\s*", "", response)

    # 주석 제거 (// 와 /* */)
    response = re.sub(r"//.*?$", "", response, flags=re.MULTILINE)
    response = re.sub(r"/\*.*?\*/", "", response, flags=re.DOTALL)

    # 후행 쉼표 제거
    response = re.sub(r",(\s*[}\]])", r"\1", response)

    # 이중 중괄호 {{ }} 처리 (LLM 실수 보정)
    # 단순히 replace를 하면 {{}} -> {} 가 되지만,
    # {{{...}}} 같은 경우도 고려해야 하므로,
    # 맨 앞과 맨 뒤의 {{, }} 만 제거하는 것이 안전합니다.
    # 하지만 더 간단하고 강력한 방법은 json.tool 처럼
    # 가장 바깥쪽의 { 와 } 를 찾는 것입니다.
    # 여기서는 간단히 이중 중괄호만 단일 중괄호로 치환합니다.
    # (내부 데이터에 {{ }} 가 있는 경우는 드물다고 가정)
    if response.startswith("{{") and response.endswith("}}"):
        response = response[1:-1]

    return response.strip()


TEAM_LLM_ALLOWED_TOOLS = {
    "get_team_summary",
    "get_team_advanced_metrics",
    "get_team_rank",
    "get_team_last_game",
    "get_team_tough_matchups",
    "get_team_fielding_error_games",
    "get_team_metric_leaderboard",
    "get_team_form_table",
    "get_team_comparison",
}

PLAYER_LLM_ALLOWED_TOOLS = {
    "validate_player",
    "get_player_stats",
    "get_career_stats",
    "get_player_position_average_comparison",
}

MULTI_PLAYER_EXPANDABLE_TOOLS = {
    "get_advanced_stats",
    "get_career_stats",
    "get_defensive_stats",
    "get_pitcher_starting_win_rate",
    "get_player_game_performance",
    "get_player_stats",
    "get_player_wpa_stats",
    "get_velocity_data",
    "validate_player",
}

COMPACT_LLM_PLANNER_TOKEN_CAP = 128
COMPACT_LLM_PLANNER_TIMEOUT_SECONDS = 24.0
DEFAULT_LLM_PLANNER_TIMEOUT_SECONDS = 30.0
REFERENCE_YEAR_DEFAULT_TOOLS = {
    "get_advanced_stats",
    "get_award_winners",
    "get_defensive_stats",
    "get_korean_series_winner",
    "get_leaderboard",
    "get_pitcher_starting_win_rate",
    "get_player_stats",
    "get_player_wpa_stats",
    "get_recent_games_by_team",
    "get_schedule",
    "get_team_advanced_metrics",
    "get_team_fielding_error_games",
    "get_team_last_game",
    "get_team_rank",
    "get_team_standings",
    "get_team_summary",
    "get_team_tough_matchups",
    "get_team_metric_leaderboard",
    "get_team_form_table",
    "get_team_comparison",
    "get_player_position_average_comparison",
    "get_velocity_data",
    "validate_player",
}

SERIAL_DB_TOOL_NAMES = {
    "compare_players",
    "get_advanced_stats",
    "get_award_winners",
    "get_career_stats",
    "get_defensive_stats",
    "get_games_by_date",
    "get_head_to_head",
    "get_korean_series_winner",
    "get_leaderboard",
    "get_pitcher_starting_win_rate",
    "get_player_game_performance",
    "get_player_stats",
    "get_recent_games_by_team",
    "get_schedule",
    "get_season_final_game_date",
    "get_team_advanced_metrics",
    "get_team_by_rank",
    "get_team_fielding_error_games",
    "get_team_last_game",
    "get_team_rank",
    "get_team_standings",
    "get_team_summary",
    "get_team_tough_matchups",
    "get_team_metric_leaderboard",
    "get_team_form_table",
    "get_team_comparison",
    "get_velocity_data",
    "get_player_position_average_comparison",
    "get_player_wpa_stats",
    "search_documents",
    "search_regulations",
    "validate_player",
}


class BaseballStatisticsAgent(
    BaseballAgentLlmPlannerMixin,
    BaseballAgentAnswerPipelineMixin,
    BaseballAgentExecutionMixin,
    BaseballAgentQueryHelpersMixin,
    BaseballAgentAnswerMixin,
    BaseballAgentToolsMixin,
    BaseballAgentDeterministicAnswerMixin,
    PlannerPromptMixin,
    BaseballAgentPlanningMixin,
    PlayerNameNormalizationMixin,
    ChatbotAnswerTextMixin,
    BaseballAgentBundleAnswerMixin,
):
    """
    야구 통계 전문 에이전트

    이 에이전트는 다음 원칙을 따릅니다:
    1. 모든 통계 질문은 반드시 실제 DB 도구를 통해 조회
    2. 도구 결과가 없으면 "데이터 없음"으로 명확히 응답
    3. LLM 지식 기반 추측 절대 금지
    4. 검증된 데이터만 사용하여 답변 생성
    """

    @classmethod
    def build_tool_definitions(cls) -> tuple[ToolDefinition, ...]:
        agent = cls.__new__(cls)
        recorder = _ToolDefinitionRecorder()
        agent.tool_caller = recorder
        agent._register_tools()
        return tuple(recorder.definitions)

    def __init__(
        self,
        connection: psycopg.AsyncConnection,
        llm_generator,
        settings: Optional[Settings] = None,
        fast_path_enabled: bool = True,
        fast_path_scope: str = "team",
        fast_path_min_messages: int = 1,
        fast_path_tool_cap: int = 2,
        fast_path_fallback_on_empty: bool = True,
        chat_dynamic_token_enabled: bool = True,
        chat_analysis_max_tokens: int = 350,
        chat_answer_max_tokens_short: int = 1400,
        chat_answer_max_tokens_long: int = 2600,
        chat_answer_max_tokens_team: int = 900,
        chat_tool_result_max_chars: int = 2200,
        chat_tool_result_max_items: int = 8,
        chat_first_token_watchdog_seconds: float = 20.0,
        chat_first_token_retry_max_attempts: int = 1,
        chat_stream_first_token_watchdog_seconds: float = 10.0,
        chat_stream_first_token_retry_max_attempts: int = 0,
    ):
        del (
            connection,
            llm_generator,
            settings,
            fast_path_enabled,
            fast_path_scope,
            fast_path_min_messages,
            fast_path_tool_cap,
            fast_path_fallback_on_empty,
            chat_dynamic_token_enabled,
            chat_analysis_max_tokens,
            chat_answer_max_tokens_short,
            chat_answer_max_tokens_long,
            chat_answer_max_tokens_team,
            chat_tool_result_max_chars,
            chat_tool_result_max_items,
            chat_first_token_watchdog_seconds,
            chat_first_token_retry_max_attempts,
            chat_stream_first_token_watchdog_seconds,
            chat_stream_first_token_retry_max_attempts,
        )
        raise RuntimeError(
            "BaseballStatisticsAgent is runtime-managed. Use BaseballAgentRuntime.shared_agent inside runtime.request_context(...)."
        )

    def _apply_shared_runtime(self, runtime: BaseballAgentRuntime) -> None:
        self._runtime = runtime
        self.runtime_id = runtime.runtime_id
        self.llm_generator = runtime.llm_generator
        self.settings = runtime.settings
        self.fast_path_enabled = runtime.fast_path_enabled
        self.fast_path_scope = runtime.fast_path_scope
        self.fast_path_min_messages = runtime.fast_path_min_messages
        self.fast_path_tool_cap = runtime.fast_path_tool_cap
        self.fast_path_fallback_on_empty = runtime.fast_path_fallback_on_empty
        self.chat_dynamic_token_enabled = runtime.chat_dynamic_token_enabled
        self.chat_analysis_max_tokens = runtime.chat_analysis_max_tokens
        self.chat_answer_max_tokens_short = runtime.chat_answer_max_tokens_short
        self.chat_answer_max_tokens_long = runtime.chat_answer_max_tokens_long
        self.chat_answer_max_tokens_team = runtime.chat_answer_max_tokens_team
        self.chat_tool_result_max_chars = runtime.chat_tool_result_max_chars
        self.chat_tool_result_max_items = runtime.chat_tool_result_max_items
        self.chat_planner_timeout_seconds = runtime.chat_planner_timeout_seconds
        self.chat_compact_planner_timeout_seconds = (
            runtime.chat_compact_planner_timeout_seconds
        )
        self.chat_first_token_watchdog_seconds = (
            runtime.chat_first_token_watchdog_seconds
        )
        self.chat_first_token_retry_max_attempts = (
            runtime.chat_first_token_retry_max_attempts
        )
        self.chat_stream_first_token_watchdog_seconds = (
            runtime.chat_stream_first_token_watchdog_seconds
        )
        self.chat_stream_first_token_retry_max_attempts = (
            runtime.chat_stream_first_token_retry_max_attempts
        )
        self.chat_tool_parallel_enabled = runtime.chat_tool_parallel_enabled
        self.chat_tool_parallel_split_batch_enabled = (
            runtime.chat_tool_parallel_split_batch_enabled
        )
        self.chat_tool_parallel_serial_tools = set(
            runtime.chat_tool_parallel_serial_tools
        )
        self.chat_tool_parallel_max_concurrency = (
            runtime.chat_tool_parallel_max_concurrency
        )
        self.chat_planner_cache_ttl_seconds = runtime.chat_planner_cache_ttl_seconds
        self.chat_planner_cache_history_ttl_seconds = (
            runtime.chat_planner_cache_history_ttl_seconds
        )
        self.chat_planner_cache_max_entries = runtime.chat_planner_cache_max_entries
        self.chat_planner_model_name = runtime.chat_planner_model_name
        self.chat_answer_model_name = runtime.chat_answer_model_name
        self.model_pricing_catalog = runtime.model_pricing_catalog
        self.tool_definitions = runtime.tool_definitions
        self.tool_description_text = runtime.tool_description_text
        self.tool_caller_factory = runtime.tool_caller_factory
        self.tool_caller = runtime.tool_caller_factory.bind(self)
        self._team_name_cache = runtime.get_team_name_cache()
        self.chat_intent_router = runtime.chat_intent_router.bind(self)
        self.chat_renderer_registry = runtime.chat_renderer_registry.bind(self)

    def _maybe_current_request_context(self) -> AgentRequestContext | None:
        request_context = _REQUEST_CONTEXT.get()
        if (
            request_context is not None
            and request_context.runtime_id == self.runtime_id
        ):
            return request_context
        return None

    def _current_request_context(self) -> AgentRequestContext:
        request_context = self._maybe_current_request_context()
        if request_context is None:
            raise RuntimeError(
                "AgentRequestContext is not active. Ensure the runtime request context is entered."
            )
        return request_context

    def __getattr__(self, attr_name: str) -> Any:
        if attr_name in _REQUEST_RESOURCE_ATTRS:
            request_context = self._maybe_current_request_context()
            if request_context is not None:
                return getattr(request_context, attr_name)
        raise AttributeError(attr_name)

    def _settings_int(self, attr_name: str, default: int) -> int:
        if self.settings is None:
            return default
        value = getattr(self.settings, attr_name, default)
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    def _resolve_perf_model_name(self) -> str:
        if self.settings is None:
            return "unknown"
        if self.settings.llm_provider == "gemini":
            return self.settings.gemini_model
        return self.settings.openrouter_model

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
                        "as_of_date": kst_today().isoformat(),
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
                    "as_of_date": kst_today().isoformat(),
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
                    as_of_date=kst_today().isoformat(),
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
                    year = int(year_match.group(1)) if year_match else kst_today().year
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
                    "as_of_date": kst_today().isoformat(),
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
