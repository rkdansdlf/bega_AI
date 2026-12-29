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
from .baseball_agent_stream import BaseballAgentStreamMixin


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
    BaseballAgentStreamMixin,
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
