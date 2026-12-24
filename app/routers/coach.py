"""
'The Coach' 기능과 관련된 API 엔드포인트를 정의합니다.

Fast Path 최적화:
- 도구 계획 LLM 호출을 건너뛰고 focus 영역에 따라 직접 도구 호출
- 병렬 도구 실행으로 대기 시간 단축
- Coach 전용 컨텍스트 포맷팅
"""

import logging
import json
import asyncio
import socket
import uuid
from dataclasses import dataclass, field
from time import perf_counter
from datetime import date as date_cls, time as dt_time, timedelta
from typing import (
    List,
    Optional,
    Dict,
    Any,
    Literal,
)
from zoneinfo import ZoneInfo
from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, model_validator

import psycopg


from ..deps import (
    get_agent,
    get_baseball_connection_pool,
    get_connection_pool,
    get_coach_llm_generator,
    require_ai_internal_token,
    resolve_coach_openrouter_models,
)
from ..config import get_settings
from ..agents.baseball_agent import BaseballStatisticsAgent
from ..contracts.stream_requests import CoachAnalyzeRequest
from ..core.baseball_query import fetch_baseball_all
from ..core.coach_grounding import (
    CoachFactSheet,
    collect_numeric_tokens,
    format_coach_fact_sheet,
    validate_response_against_fact_sheet,
    extend_numeric_tokens,
    response_is_semantically_empty,
    _collect_response_text_segments,
)
from ..core.prompts import (
    COACH_PROMPT_V2,
    COACH_PROMPT_V2_STATIC,
)
from ..core.coach_validator import (
    MAX_KEY_METRIC_VALUE_LENGTH,
    parse_coach_response_with_meta,
    CoachResponse,
)
from ..core.coach_cache_contract import (
    COACH_CACHE_PROMPT_VERSION,
    COACH_CACHE_SCHEMA_VERSION,
    build_coach_cache_identity,
)
from ..core.coach_cache_key import normalize_focus
from ..core.ratelimit import rate_limit_coach_dependency
from ..observability.metrics import (
    AI_COACH_DYNAMIC_PROMPT_CHARS,
    AI_COACH_LLM_SKIP_TOTAL,
    AI_COACH_PAYLOAD_COMPRESSION_TOTAL,
    AI_COACH_REQUEST_TOTAL,
)
from ..streaming.versioned_sse import (
    negotiate_event_version,
    versioned_event_source,
)
from ..tools.database_query import DatabaseQueryTool
from ..tools.team_code_resolver import CANONICAL_CODES, TeamCodeResolver
from ..coach.cache import (
    ALLOWED_COACH_CACHE_ERROR_CODES,
    COACH_CACHE_CLAIM_DB_ATTEMPTS,
    COACH_CACHE_ERROR_MESSAGES,
    COACH_CACHE_HEARTBEAT_INTERVAL_SECONDS,
    COACH_CACHE_MAX_RETRYABLE_ATTEMPTS,
    COACH_DATA_INSUFFICIENT_CODE,
    COACH_EMPTY_RESPONSE_ERROR_CODE,
    COACH_INTERNAL_ERROR_CODE,
    COACH_JSON_DECODE_ERROR_CODE,
    COACH_LLM_TIMEOUT_ERROR_CODE,
    COACH_NON_RETRYABLE_ERROR_CODE,
    COACH_NO_JSON_FOUND_ERROR_CODE,
    COACH_OCI_MAPPING_DEGRADED_ERROR_CODE,
    COACH_REQUEST_MODE_MANUAL,
    COACH_STREAM_CANCELLED_ERROR_CODE,
    COACH_UNSUPPORTED_CLAIM_ERROR_CODE,
    COACH_UNSUPPORTED_ENTITY_ERROR_CODE,
    COACH_VALIDATION_FAILED_CODE,
    COMPLETED_CACHE_TTL_SECONDS,
    FAILED_RETRY_AFTER_SECONDS,
    PENDING_STALE_SECONDS,
    RETRYABLE_CACHE_ERROR_CODES,
    VOLATILE_CACHE_TTL_SECONDS,
    _attach_response_analysis_type,
    _build_cache_lease_owner,
    _cache_error_code_from_exception,
    _cache_error_code_from_parse_meta,
    _cache_error_message_for_user,
    _cache_status_response,
    _cache_ttl_seconds_for_status_bucket,
    _cached_payload_meta,
    _calc_pending_reference_age_seconds,
    _calc_row_age_seconds,
    _cancel_heartbeat_task,
    _claim_cache_generation_once,
    _determine_cache_gate,
    _extract_cached_payload,
    _insert_pending_cache_row,
    _is_retryable_cache_error_code,
    _merge_cache_contract_meta,
    _normalize_cached_response,
    _read_completed_cache_if_fresh,
    _refresh_cache_pool_after_operational_error,
    _reset_failed_coach_cache_rows,
    _sanitize_cache_error_code,
    _should_regenerate_completed_cache,
    _store_completed_cache,
    _store_failed_cache,
    _wrap_cached_payload,
)
from ..coach.deterministic import (
    _build_deterministic_coach_response,
    _build_deterministic_headline,
    _build_deterministic_markdown,
    _completed_focus_fallback_summary,
    _finalize_deterministic_metrics,
    _should_short_circuit_to_deterministic_response,
    _should_use_team_level_scheduled_fallback,
)
from ..coach.deterministic_analysis import (  # noqa: F401 - re-exported
    _analysis_focus_candidate_texts,
    _attach_scheduled_win_probability,
    _build_deterministic_analysis,
    _build_deterministic_metrics,
    _build_scheduled_team_level_deterministic_analysis,
    _build_scheduled_team_level_deterministic_metrics,
    _build_scheduled_team_level_snapshot_lines,
    _build_scheduled_team_level_why_it_matters,
    _calculate_pre_game_win_probability,
    _compact_completed_focus_warning,
    _completed_clutch_moment_text,
    _completed_limited_recent_text,
    _completed_ops_weakness_text,
    _completed_review_batting_focus_summary,
    _completed_review_bullpen_focus_summary,
    _completed_review_focus_summary,
    _completed_review_matchup_focus_summary,
    _completed_review_recent_focus_summary,
    _completed_review_starter_focus_summary,
    _ensure_minimum_risks,
    _focus_metric_value,
    _focus_warning_by_keywords,
    _is_informative_clutch_description,
    _recent_focus_summary,
    _recent_record_metric_fragment,
    _recent_sample_size,
    _recent_win_rate,
    _scheduled_edge_team_from_delta,
    _scheduled_primary_edge_assessment,
    _scheduled_recent_edge_delta,
    _scheduled_team_level_batting_summary,
    _scheduled_team_level_bullpen_metric_value,
    _scheduled_team_level_bullpen_summary,
    _scheduled_team_level_focus_summary,
    _scheduled_team_level_recent_focus_summary,
    _scheduled_team_level_starter_summary,
    _scheduled_team_level_swing_summary,
    _scheduled_team_level_verdict,
    _scheduled_team_level_watch_points,
    _stable_completed_copy_index,
)
from ..coach.evidence_assessment import (
    COACH_ANALYSIS_TYPE_PREVIEW,
    COACH_ANALYSIS_TYPE_REVIEW,
    COACH_ANALYSIS_TYPES,
    COACH_DATA_QUALITY_RANK,
    COACH_EVIDENCE_ROOT_CAUSE_ORDER,
    COACH_EVIDENCE_WEIGHTS,
    COACH_GROUNDED_MIN_SCORE,
    COACH_GROUNDING_HARD_FAILURE_REASONS,
    COACH_META_DATA_QUALITIES,
    COACH_PARTIAL_MIN_SCORE,
    COACH_STARTER_ANNOUNCEMENT_PENDING_CODE,
    KBO_STARTER_ANNOUNCEMENT_HOUR,
    KBO_TIMEZONE,
    SCHEDULED_PARTIAL_GROUNDING_REASONS,
    _coach_now_kst,
    _default_used_evidence,
    _determine_data_quality,
    _downgrade_data_quality_after_failed_grounding,
    _grounding_evidence_score,
    _has_balanced_tool_coverage,
    _has_game_row_context,
    _is_completed_review,
    _is_completed_review_bucket,
    _is_scheduled_partial_context,
    _is_starter_announcement_pending,
    _normalize_analysis_type,
    _normalize_game_status_bucket,
    _normalize_raw_game_status,
    _parse_game_date_for_announcement,
    _starter_announcement_due_at_kst,
    _starter_missing_reason_present,
    assess_game_evidence,
)
from ..coach.evidence_collector import (
    LEAGUE_TYPE_CODE_TO_STAGE,
    STAGE_TO_LEAGUE_TYPE_CODE,
    STAGE_TO_ROUND_DISPLAY,
    UNANNOUNCED_PITCHER_LABELS,
    _build_fallback_evidence,
    _collect_game_evidence,
    _fetch_series_state,
    _format_game_summary_item,
    _format_game_summary_items,
    _has_canonical_game_team_pair,
    _is_starter_flag,
    _looks_like_structured_json_text,
    _normalize_pitcher_name_token,
    _normalize_stage_label,
    _parse_iso_date,
    _reconcile_series_state_with_hint,
    _resolve_league_type_code_hint,
    _round_display_for_stage,
)
from ..coach.fact_sheet import (  # noqa: F401 - re-exported
    COACH_CONTEXTUAL_FACT_LABELS,
    COACH_GROUNDING_REASON_MESSAGES,
    _matchup_is_partial,
    _recent_summary,
    _advanced_metrics,
    _grounding_reason_message,
    _normalize_grounding_reasons,
    _merge_grounding_warnings,
    _log_coach_stream_meta,
    _build_fact_line,
    _count_substantive_facts,
    _safe_int_value,
    _extract_tool_player_stats,
    _player_form_signals,
    _best_form_signal,
    _team_form_score,
    _form_status_label,
    _form_status_trend_label,
    _format_form_signal_fact,
    _clutch_moments,
    _format_clutch_fact,
    SUMMARY_CLUTCH_KEYWORDS,
    _summary_item_is_clutch_like,
    _primary_review_summary_item,
    _completed_scoreline_text,
    _completed_winner_code,
    _completed_winner_name,
    _completed_loser_name,
    _completed_game_is_draw,
    _completed_result_margin,
    _completed_result_metric,
    _build_completed_review_why_it_matters,
    _summary_text_key,
    _summary_texts_overlap,
    _build_completed_review_turning_point_verdict,
    _build_completed_review_watch_point,
    _append_distinct_note_part,
    _build_compact_coach_note,
    _append_team_comparison_fact_lines,
    _append_team_fact_lines,
    _build_coach_fact_sheet,
    _format_starter_pitcher_stats_summary,
    _HISTORICAL_SEASON_METRICS_CAVEAT,
    _has_season_cumulative_team_metrics,
    _is_historical_completed_review,
    _LIVE_GAME_BASELINE_CAVEAT,
    _has_batchim,
    _topic_particle,
    _join_with_korean_and,
    _ensure_sentence,
    _truncate_text_naturally,
    _compact_key_metric_value,
    _summarize_lineup_players,
    _build_game_status_label,
    _get_unavailable_game_status_message,
    _resolve_analysis_type,
    _generation_mode_for_analysis_type,
    _should_include_auto_brief_clutch,
)
from ..coach.manual_data import (
    BASEBALL_DATA_SYNC_EXTERNAL_SOURCE,
    BASEBALL_DATA_SYNC_HANDOFF,
    BASEBALL_DATA_SYNC_REQUIRED_CODE,
    BASEBALL_DATA_SYNC_REQUIRED_FIELDS_BY_MISSING_KEY,
    MANUAL_BASEBALL_DATA_REQUIRED_CODE,
    _baseball_data_sync_required_fields,
    _build_baseball_data_sync_request,
    _build_manual_data_request,
    _has_stage_context_mismatch,
    _is_past_game_missing_final_state,
    _lookup_stage_start_date,
    _manual_data_missing_item,
)
from ..coach.models import (
    EvidenceSeriesState,
    GameEvidence,
    GameEvidenceAssessment,
)
from ..coach.response_sanitizer import (  # noqa: F401 - re-exported
    COMMON_ENTITY_STOPWORDS,
    COMPLETED_RESULT_DIRECTION_MARKERS,
    DUPLICATE_PLACEHOLDER_PHRASE_PATTERN,
    ENGLISH_ENTITY_STOPWORDS,
    ENGLISH_PLAYER_NAME_RE,
    ENTITY_REPLACEMENT_SUFFIXES,
    ENTITY_SUFFIX_PLACEHOLDERS,
    GENERIC_ENTITY_ROLE_PREFIXES,
    KOREAN_PARTICLE_SUFFIXES,
    KOREAN_PLAYER_NAME_BASE_RE,
    KOREAN_SURNAME_PATTERN,
    LANGUAGE_ARTIFACT_REPLACEMENTS,
    NON_KOREAN_CJK_PATTERN,
    PLACEHOLDER_LITERAL_PATTERN,
    PLAYER_CONTEXT_KEYWORDS,
    PLAYER_NAME_FOLLOWING_CUES,
    PLAYER_NAME_PRECEDING_CUES,
    RESPONSE_LANGUAGE_QUALITY_REGEX_REPLACEMENTS,
    RESPONSE_LANGUAGE_QUALITY_REPLACEMENTS,
    SCHEDULED_PARTIAL_TONE_REPLACEMENTS,
    SCHEDULED_REVIEW_LANGUAGE_REPLACEMENTS,
    SCHEDULED_REVIEW_PATTERNS,
    SCHEDULED_STARTER_CONFLICT_PATTERNS,
    SCHEDULED_USER_FACING_REPLACEMENTS,
    TEAM_CODE_SUFFIXES,
    TEAM_DISPLAY_ALIASES_BY_CODE,
    TEAM_ZERO_RECORD_PLACEHOLDER_PATTERN,
    UNCONFIRMED_LINEUP_ARTIFACT_MARKERS,
    UNSUPPORTED_RECENT_FORM_CLAUSE_PATTERN,
    UNSUPPORTED_RECENT_FORM_REPLACEMENTS,
    ZERO_RECORD_PLACEHOLDER_PATTERN,
    _cleanup_language_artifacts,
    _cleanup_placeholder_phrase,
    _cleanup_response_language_quality,
    _cleanup_unconfirmed_lineup_player_placeholders,
    _cleanup_unsupported_recent_form_text,
    _collect_allowed_entity_names,
    _collect_confirmed_lineup_entity_names,
    _collect_grounding_candidates,
    _completed_payload_needs_result_anchor,
    _enforce_completed_result_anchor,
    _ensure_completed_result_metric,
    _find_disallowed_entities,
    _find_unconfirmed_lineup_named_players,
    _normalize_allowed_names_for_grounding,
    _normalize_detailed_markdown_layout,
    _normalize_guard_text,
    _normalize_response_markdown_layout,
    _normalize_response_team_display,
    _normalized_text_key,
    _polish_scheduled_partial_response,
    _prefixed_sentence,
    _rebuild_scheduled_coach_note,
    _repair_analysis_fields_after_numeric_sanitization,
    _repair_scheduled_unconfirmed_lineup_artifacts,
    _replace_disallowed_entity_names,
    _replace_placeholder_literals,
    _replace_team_alias_with_display_name,
    _replace_team_code_with_display_name,
    _response_contains_unconfirmed_lineup_artifacts,
    _response_mentions_disallowed_entities,
    _sanitize_response_disallowed_entities,
    _sanitize_response_placeholders,
    _sanitize_response_unsupported_numeric_claims,
    _sanitize_scheduled_unconfirmed_lineup_entities,
    _scheduled_output_guard_reasons,
    _scheduled_verdict_candidate,
    _segment_has_name_like_usage,
    _segment_has_player_context,
    _soften_scheduled_partial_tone,
    _split_result_anchor_sentences,
    _strip_entity_suffix,
    _strip_unsupported_numeric_lines,
    _team_has_result_direction,
    _text_contains_unsupported_numeric_claim,
    _texts_are_redundant,
    _unwrap_bracketed_team_display_name,
)
from ..coach.response_postprocessor import (  # noqa: F401 - re-exported
    FOCUS_SECTION_HEADERS,
    COMPLETED_REVIEW_FOCUS_SECTION_HEADERS,
    _focus_section_headers_for_status,
    _focus_section_header,
    _all_focus_section_headers,
    FOCUS_SECTION_METRIC_LABELS,
    FOCUS_SECTION_KEYWORDS,
    FOCUS_SECTION_GENERIC_SUMMARIES,
    COMPLETED_FOCUS_FALLBACK_VARIANTS,
    _matchup_total_games,
    _sanitize_matchup_result_for_evidence,
    _build_effective_league_context,
    _format_evidence_context,
    _build_focus_section_requirements,
    _find_missing_focus_sections,
    _with_focus_status_context,
    _has_recent_form_support,
    _has_matchup_support,
    _focus_has_support,
    _resolve_supported_focuses,
    _focus_display_label,
    _build_focus_data_warning,
    _metric_status_from_delta,
    _safe_percent_value,
    _short_recent_form_text,
    _markdown_section_has_body,
    _find_markdown_section_span,
    _replace_markdown_section_body,
    _iter_response_text_candidates,
    _build_missing_focus_section_summary,
    _build_missing_focus_section_blocks,
    _populate_empty_focus_sections,
    _normalize_completed_review_focus_sections,
    _ensure_completed_review_markdown_sections,
    _normalize_completed_review_analysis_sections,
    _normalize_scheduled_partial_analysis_sections,
    _align_completed_review_markdown_sections,
    _align_scheduled_partial_markdown_sections,
    _ensure_scheduled_snapshot_section,
    _ensure_detailed_markdown,
    _postprocess_coach_response_payload,
)
from ..coach.context_builder import (  # noqa: F401 - re-exported
    TRUTHY_ENV_VALUES,
    _read_flag_env,
    _read_int_env,
    _coach_prompt_cache_enabled,
    _coach_prompt_cache_min_static_chars,
    _coach_payload_compression_enabled,
    _coach_payload_top_n,
    COACH_YEAR_MIN,
    COACH_DB_FANOUT_MAX,
    _parse_explicit_year,
    _parse_year_from_date_like,
    _is_valid_analysis_year,
    _resolve_year_from_season_id,
    _resolve_year_from_game_context,
    _resolve_target_year,
    _series_score_text,
    _series_context_label,
    _build_coach_query,
    _coach_fanout_semaphore,
    _get_coach_fanout_semaphore,
    _reset_coach_fanout_semaphore_for_tests,
    _execute_coach_tools_parallel,
    _safe_float,
    _remove_duplicate_json_start,
    _build_coach_dynamic_prompt,
    _build_coach_retry_dynamic_prompt,
    _build_coach_retry_prompt,
    _build_coach_llm_messages,
    _format_team_stats,
    _format_coach_context,
)
from ..coach.cache_orchestrator import (  # noqa: F401 - re-exported
    PENDING_WAIT_TIMEOUT_SECONDS,
    PENDING_WAIT_POLL_MS,
    COACH_AUTO_BRIEF_BACKGROUND_MAX_TASKS,
    COACH_AUTO_BRIEF_BACKGROUND_TIMEOUT_SECONDS,
    _AUTO_BRIEF_BACKGROUND_TASKS,
    COACH_REQUEST_MODE_AUTO,
    COACH_META_GENERATION_MODES,
    _build_meta_payload_defaults,
    _iterate_coach_llm_with_keepalive,
    _should_generate_from_gate,
    _wait_for_cache_terminal_state,
    _dependency_degraded_from_tool_payload,
    _collect_dependency_degraded,
    _collect_dependency_degraded_reasons,
    _heartbeat_cache_lease,
    _claim_cache_generation,
    _schedule_auto_brief_background_task,
    _generate_auto_brief_cache_background_unbounded,
    _generate_auto_brief_cache_background,
    cancel_auto_brief_background_tasks,
)

logger = logging.getLogger(__name__)


def _coach_stream_preview_enabled() -> bool:
    return _read_flag_env("COACH_STREAM_PREVIEW_ENABLED", "0")


def _coach_fast_path_manual_recent_form_enabled() -> bool:
    return _read_flag_env("COACH_FAST_PATH_MANUAL_RECENT_FORM", "0")


def _coach_llm_completed_manual_review_enabled() -> bool:
    """종료 경기(COMPLETED) manual_detail 요청에서 팩트시트 기반 LLM 리뷰를 허용할지.

    기본 비활성화(0, 기존 결정론적 단락 유지). ``COACH_LLM_COMPLETED_MANUAL_REVIEW_ENABLED=1``로
    활성화하면 균형 커버리지·최소 팩트 수·팩트시트 검증 가드를 통과하는 경우에 한해 LLM 리뷰를 생성합니다.
    """
    return _read_flag_env("COACH_LLM_COMPLETED_MANUAL_REVIEW_ENABLED", "0")


MAX_COACH_FOCUS_ITEMS = 6
MAX_COACH_QUESTION_OVERRIDE_LENGTH = 2000
COACH_PENDING_RECHECK_AFTER_SECONDS = 120
COACH_LLM_STATUS_HEARTBEAT_SECONDS = 3.0
COACH_STREAM_PREVIEW_ENABLED = _coach_stream_preview_enabled()
COACH_PROMPT_CACHE_ENABLED = _coach_prompt_cache_enabled()
COACH_PROMPT_CACHE_MIN_STATIC_CHARS = _coach_prompt_cache_min_static_chars()
COACH_FAST_PATH_MANUAL_RECENT_FORM = _coach_fast_path_manual_recent_form_enabled()
COACH_SCHEDULED_PARTIAL_MANUAL_MAX_TOKENS = 1200
COACH_SCHEDULED_PARTIAL_MANUAL_IDLE_TIMEOUT_SECONDS = 35.0
COACH_SCHEDULED_PARTIAL_MANUAL_TOTAL_TIMEOUT_SECONDS = 45.0
COACH_SCHEDULED_PARTIAL_MANUAL_REQUEST_TIMEOUT_SECONDS = 45.0
COACH_SCHEDULED_PARTIAL_MANUAL_EMPTY_CHUNK_RETRIES = 0
COACH_SCHEDULED_HALF_CONFIRMED_MANUAL_MAX_TOKENS = 900
COACH_SCHEDULED_HALF_CONFIRMED_MANUAL_IDLE_TIMEOUT_SECONDS = 15.0
COACH_SCHEDULED_HALF_CONFIRMED_MANUAL_TOTAL_TIMEOUT_SECONDS = 18.0
COACH_SCHEDULED_HALF_CONFIRMED_MANUAL_REQUEST_TIMEOUT_SECONDS = 18.0
COACH_SCHEDULED_HALF_CONFIRMED_MANUAL_FIRST_CHUNK_TIMEOUT_SECONDS = 8.0
COACH_SCHEDULED_HALF_CONFIRMED_MANUAL_EMPTY_CHUNK_RETRIES = 0
COACH_COMPLETED_MANUAL_MAX_TOKENS = 1400
COACH_COMPLETED_MANUAL_IDLE_TIMEOUT_SECONDS = 18.0
COACH_COMPLETED_MANUAL_TOTAL_TIMEOUT_SECONDS = 24.0
COACH_COMPLETED_MANUAL_REQUEST_TIMEOUT_SECONDS = 24.0
COACH_COMPLETED_MANUAL_EMPTY_CHUNK_RETRIES = 0
COACH_INTERNAL_ERROR_MESSAGE = (
    "분석 처리 중 오류가 발생했습니다. 잠시 후 다시 시도해주세요."
)
MANUAL_BASEBALL_DATA_REQUIRED_MESSAGE = "야구 데이터 준비가 필요합니다. trusted baseball data sync 반영 후 다시 확인할 수 있습니다."
# 근거 가중치: recent-form summary 는 고신호(2), advanced 지표/구조 신호는 1.
# grounded 승격은 단순 tool-fetch 개수(>=2)가 아니라 가중 합산 점수로 판정해
# "실데이터 기반" 배지의 과신을 줄인다.
# LLM 호출(manual)을 정당화하는 최소 실데이터 fact 수. 미만이면 deterministic 으로 단락.
COACH_MIN_LLM_FACT_COUNT = 2
# supported_fact_count 에서 제외하는 보일러플레이트 라벨(항상 존재 → 신뢰 신호 부풀림 방지).
# sanitize 로도 못 고친 환각성 grounding 실패 → deterministic fallback 시
# "grounded(실데이터 기반)" 배지는 과신이므로 data_quality 를 한 단계 강등한다.
# (*_sanitized 변형은 근거 내로 정리된 것이므로 강등 대상에서 제외)


def _resolve_llm_skip_reason(
    *,
    request_mode: str,
    generation_mode: Optional[str],
    cache_state: Optional[str],
    cached: bool,
    in_progress: bool,
    manual_data_required: bool,
) -> Optional[str]:
    if manual_data_required:
        return "manual_data_required"
    if cached:
        return "cache_hit"

    normalized_cache_state = str(cache_state or "").strip().upper()
    if in_progress or normalized_cache_state == "PENDING_WAIT":
        return "pending_wait"
    if normalized_cache_state == "FAILED_RETRY_WAIT":
        return "failed_retry_wait"
    if normalized_cache_state == "FAILED_LOCKED":
        return "failed_locked"
    if generation_mode == "llm_manual":
        return None
    if request_mode == COACH_REQUEST_MODE_AUTO:
        return "auto_brief_deterministic"
    if generation_mode in {
        "evidence_fallback",
        "deterministic_preview",
        "deterministic_review",
        "deterministic_auto",
    }:
        return "deterministic_short_circuit"
    return None


def _default_generation_mode_for_request_mode(
    *,
    request_mode: str,
    analysis_type: Optional[str] = None,
    generation_mode: Optional[str] = None,
    cache_state: Optional[str] = None,
    validation_status: Optional[str] = None,
) -> str:
    normalized_generation_mode = str(generation_mode or "").strip()
    if normalized_generation_mode in COACH_META_GENERATION_MODES:
        return normalized_generation_mode

    if request_mode == COACH_REQUEST_MODE_AUTO:
        normalized_cache_state = str(cache_state or "").strip().upper()
        normalized_validation_status = str(validation_status or "").strip().lower()
        if (
            normalized_validation_status == "success"
            and normalized_cache_state
            not in {
                "FAILED_LOCKED",
                "FAILED_RETRY_WAIT",
                "PENDING_WAIT",
            }
        ):
            return _generation_mode_for_analysis_type(
                analysis_type=analysis_type or COACH_ANALYSIS_TYPE_PREVIEW,
                request_mode=request_mode,
            )
        return "evidence_fallback"

    return "evidence_fallback"


def _ensure_stream_meta_contract(payload: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(payload)
    request_mode = str(normalized.get("request_mode") or "").strip()
    if request_mode != COACH_REQUEST_MODE_AUTO:
        return normalized

    normalized["analysis_type"] = (
        _normalize_analysis_type(normalized.get("analysis_type"))
        or COACH_ANALYSIS_TYPE_PREVIEW
    )
    normalized["generation_mode"] = _default_generation_mode_for_request_mode(
        request_mode=request_mode,
        analysis_type=normalized.get("analysis_type"),
        generation_mode=normalized.get("generation_mode"),
        cache_state=normalized.get("cache_state"),
        validation_status=normalized.get("validation_status"),
    )
    data_quality = str(normalized.get("data_quality") or "").strip()
    normalized["data_quality"] = (
        data_quality if data_quality in COACH_META_DATA_QUALITIES else "partial"
    )
    normalized["cache_state"] = (
        str(normalized.get("cache_state") or "MISS_GENERATE").strip().upper()
    )
    normalized["cached"] = bool(normalized.get("cached"))
    normalized["in_progress"] = bool(normalized.get("in_progress"))
    normalized["used_evidence"] = list(normalized.get("used_evidence") or [])
    normalized["grounding_warnings"] = list(normalized.get("grounding_warnings") or [])
    normalized["grounding_reasons"] = _normalize_grounding_reasons(
        list(normalized.get("grounding_reasons") or [])
    )
    normalized["supported_fact_count"] = max(
        0, int(normalized.get("supported_fact_count") or 0)
    )
    raw_prob = normalized.get("win_probability_home")
    if isinstance(raw_prob, (int, float)) and 0.0 <= float(raw_prob) <= 1.0:
        normalized["win_probability_home"] = round(float(raw_prob), 3)
    else:
        normalized.pop("win_probability_home", None)
    return normalized


@dataclass
class _CoachLatencyTracker:
    """Lightweight per-request timing aggregator for the coach analyze path.

    Collects monotonic timestamps at key phases (request start, tool fetch,
    first preview chunk, LLM, grounding) and emits one machine-parseable
    ``coach_latency`` log line on completion. No Prometheus dependency; log
    aggregators can derive histograms from the structured fields.
    """

    request_started: float
    first_preview_at: Optional[float] = None
    tool_fetch_started_at: Optional[float] = None
    tool_fetch_completed_at: Optional[float] = None
    llm_started_at: Optional[float] = None
    llm_completed_at: Optional[float] = None
    grounding_started_at: Optional[float] = None
    grounding_completed_at: Optional[float] = None

    def mark_first_preview(self) -> None:
        if self.first_preview_at is None:
            self.first_preview_at = perf_counter()

    def mark_tool_fetch_start(self) -> None:
        self.tool_fetch_started_at = perf_counter()

    def mark_tool_fetch_complete(self) -> None:
        self.tool_fetch_completed_at = perf_counter()

    def mark_llm_start(self) -> None:
        if self.llm_started_at is None:
            self.llm_started_at = perf_counter()

    def mark_llm_complete(self) -> None:
        self.llm_completed_at = perf_counter()

    def mark_grounding_start(self) -> None:
        if self.grounding_started_at is None:
            self.grounding_started_at = perf_counter()

    def mark_grounding_complete(self) -> None:
        self.grounding_completed_at = perf_counter()

    @staticmethod
    def _delta(start: Optional[float], end: Optional[float]) -> Optional[float]:
        if start is None or end is None:
            return None
        return max(0.0, end - start)

    def build_summary(
        self,
        *,
        cache_state: Optional[str],
        request_mode: Optional[str],
        game_status_bucket: Optional[str],
        generation_mode: Optional[str],
        fast_path: bool,
        preview_enabled: bool,
        cache_enabled: bool,
    ) -> Dict[str, Any]:
        now = perf_counter()
        return {
            "coach_total_seconds": round(now - self.request_started, 4),
            "coach_ttfb_seconds": (
                round(self.first_preview_at - self.request_started, 4)
                if self.first_preview_at is not None
                else None
            ),
            "coach_tool_fetch_seconds": self._round(
                self._delta(self.tool_fetch_started_at, self.tool_fetch_completed_at)
            ),
            "coach_llm_seconds": self._round(
                self._delta(self.llm_started_at, self.llm_completed_at)
            ),
            "coach_grounding_seconds": self._round(
                self._delta(self.grounding_started_at, self.grounding_completed_at)
            ),
            "cache_state": cache_state,
            "request_mode": request_mode,
            "game_status_bucket": game_status_bucket,
            "generation_mode": generation_mode,
            "fast_path": bool(fast_path),
            "preview_enabled": bool(preview_enabled),
            "cache_enabled": bool(cache_enabled),
        }

    @staticmethod
    def _round(value: Optional[float]) -> Optional[float]:
        return None if value is None else round(value, 4)


def _emit_coach_latency_summary(
    logger_ref: Any,
    *,
    tracker: _CoachLatencyTracker,
    cache_key: Optional[str],
    game_id: Any,
    cache_state: Optional[str],
    request_mode: Optional[str],
    game_status_bucket: Optional[str],
    generation_mode: Optional[str],
    fast_path: bool,
    preview_enabled: bool,
    cache_enabled: bool,
) -> None:
    summary = tracker.build_summary(
        cache_state=cache_state,
        request_mode=request_mode,
        game_status_bucket=game_status_bucket,
        generation_mode=generation_mode,
        fast_path=fast_path,
        preview_enabled=preview_enabled,
        cache_enabled=cache_enabled,
    )
    logger_ref.info(
        "[CoachLatency] game_id=%s cache_key=%s %s",
        game_id,
        cache_key,
        " ".join(f"{k}={v}" for k, v in summary.items()),
    )
    # Coach 요청 outcome 메트릭 (cache_state x request_mode 분포)
    try:
        AI_COACH_REQUEST_TOTAL.labels(
            cache_state=str(cache_state or "unknown"),
            mode=str(request_mode or "unknown"),
        ).inc()
    except Exception:  # noqa: BLE001
        pass


def _emit_coach_failure_outcome(
    logger_ref: Any,
    *,
    tracker: _CoachLatencyTracker,
    cache_key: Optional[str],
    game_id: Any,
    request_mode: Optional[str],
    game_status_bucket: Optional[str],
    retryable_failure: bool,
    preview_enabled: bool,
    cache_enabled: bool,
    fast_path: bool = True,
) -> str:
    failure_cache_state = "FAILED_RETRY_WAIT" if retryable_failure else "FAILED_LOCKED"
    _emit_coach_latency_summary(
        logger_ref,
        tracker=tracker,
        cache_key=cache_key,
        game_id=game_id,
        cache_state=failure_cache_state,
        request_mode=request_mode,
        game_status_bucket=game_status_bucket,
        generation_mode="evidence_fallback",
        fast_path=fast_path,
        preview_enabled=preview_enabled,
        cache_enabled=cache_enabled,
    )
    return failure_cache_state


def _is_manual_recent_form_fast_path_eligible(
    request_mode: str,
    resolved_focus: Optional[List[str]],
) -> bool:
    """True when `manual_detail` request resolves to exactly ``recent_form``.

    Gated behind ``COACH_FAST_PATH_MANUAL_RECENT_FORM``. The deterministic
    composer already covers ``recent_form`` output; skipping the LLM here
    saves the entire generation round-trip.
    """
    if not _coach_fast_path_manual_recent_form_enabled():
        return False
    if request_mode != COACH_REQUEST_MODE_MANUAL:
        return False
    focus = list(resolved_focus or [])
    return focus == ["recent_form"]


def _is_scheduled_partial_manual_request(
    request_mode: str,
    *,
    game_status_bucket: str,
    grounding_reasons: Optional[List[str]] = None,
) -> bool:
    if request_mode != COACH_REQUEST_MODE_MANUAL:
        return False
    return _is_scheduled_partial_context(
        game_status_bucket,
        list(grounding_reasons or []),
    )


def _is_scheduled_half_confirmed_manual_request(
    request_mode: str,
    *,
    game_status_bucket: str,
    grounding_reasons: Optional[List[str]] = None,
) -> bool:
    if not _is_scheduled_partial_manual_request(
        request_mode,
        game_status_bucket=game_status_bucket,
        grounding_reasons=grounding_reasons,
    ):
        return False
    reasons = set(grounding_reasons or [])
    has_missing_starters = _starter_missing_reason_present(list(reasons))
    has_missing_lineups = "missing_lineups" in reasons
    return has_missing_starters ^ has_missing_lineups


def _is_completed_manual_review_request(
    request_mode: str,
    *,
    game_status_bucket: str,
) -> bool:
    return request_mode == COACH_REQUEST_MODE_MANUAL and _is_completed_review_bucket(
        game_status_bucket
    )


def _resolve_coach_llm_attempt_limit(
    request_mode: str,
    *,
    game_status_bucket: str = "UNKNOWN",
    grounding_reasons: Optional[List[str]] = None,
) -> int:
    if request_mode == COACH_REQUEST_MODE_AUTO:
        return 1
    if _is_scheduled_partial_manual_request(
        request_mode,
        game_status_bucket=game_status_bucket,
        grounding_reasons=grounding_reasons,
    ):
        return 1
    if _is_completed_manual_review_request(
        request_mode,
        game_status_bucket=game_status_bucket,
    ):
        return 1
    return 2


def _resolve_coach_llm_max_tokens(
    default_max_tokens: int,
    *,
    request_mode: str,
    game_status_bucket: str,
    grounding_reasons: Optional[List[str]] = None,
) -> int:
    effective = max(256, int(default_max_tokens))
    if _is_scheduled_half_confirmed_manual_request(
        request_mode,
        game_status_bucket=game_status_bucket,
        grounding_reasons=grounding_reasons,
    ):
        return min(effective, COACH_SCHEDULED_HALF_CONFIRMED_MANUAL_MAX_TOKENS)
    if _is_scheduled_partial_manual_request(
        request_mode,
        game_status_bucket=game_status_bucket,
        grounding_reasons=grounding_reasons,
    ):
        return min(effective, COACH_SCHEDULED_PARTIAL_MANUAL_MAX_TOKENS)
    if _is_completed_manual_review_request(
        request_mode,
        game_status_bucket=game_status_bucket,
    ):
        return min(effective, COACH_COMPLETED_MANUAL_MAX_TOKENS)
    return effective


def _resolve_coach_llm_idle_timeout_seconds(
    default_timeout_seconds: float,
    *,
    request_mode: str,
    game_status_bucket: str,
    grounding_reasons: Optional[List[str]] = None,
) -> float:
    base_timeout = max(
        COACH_LLM_STATUS_HEARTBEAT_SECONDS + 1.0,
        float(default_timeout_seconds),
    )
    if _is_scheduled_half_confirmed_manual_request(
        request_mode,
        game_status_bucket=game_status_bucket,
        grounding_reasons=grounding_reasons,
    ):
        return min(
            base_timeout, COACH_SCHEDULED_HALF_CONFIRMED_MANUAL_IDLE_TIMEOUT_SECONDS
        )
    if _is_scheduled_partial_manual_request(
        request_mode,
        game_status_bucket=game_status_bucket,
        grounding_reasons=grounding_reasons,
    ):
        return min(base_timeout, COACH_SCHEDULED_PARTIAL_MANUAL_IDLE_TIMEOUT_SECONDS)
    if _is_completed_manual_review_request(
        request_mode,
        game_status_bucket=game_status_bucket,
    ):
        return min(base_timeout, COACH_COMPLETED_MANUAL_IDLE_TIMEOUT_SECONDS)
    return base_timeout


def _resolve_coach_llm_request_timeout_seconds(
    *,
    request_mode: str,
    game_status_bucket: str,
    grounding_reasons: Optional[List[str]] = None,
) -> float:
    if _is_scheduled_half_confirmed_manual_request(
        request_mode,
        game_status_bucket=game_status_bucket,
        grounding_reasons=grounding_reasons,
    ):
        return COACH_SCHEDULED_HALF_CONFIRMED_MANUAL_REQUEST_TIMEOUT_SECONDS
    if _is_scheduled_partial_manual_request(
        request_mode,
        game_status_bucket=game_status_bucket,
        grounding_reasons=grounding_reasons,
    ):
        return COACH_SCHEDULED_PARTIAL_MANUAL_REQUEST_TIMEOUT_SECONDS
    if _is_completed_manual_review_request(
        request_mode,
        game_status_bucket=game_status_bucket,
    ):
        return COACH_COMPLETED_MANUAL_REQUEST_TIMEOUT_SECONDS
    return 120.0


def _resolve_coach_llm_total_timeout_seconds(
    *,
    request_mode: str,
    game_status_bucket: str,
    grounding_reasons: Optional[List[str]] = None,
) -> Optional[float]:
    if _is_scheduled_half_confirmed_manual_request(
        request_mode,
        game_status_bucket=game_status_bucket,
        grounding_reasons=grounding_reasons,
    ):
        return COACH_SCHEDULED_HALF_CONFIRMED_MANUAL_TOTAL_TIMEOUT_SECONDS
    if _is_scheduled_partial_manual_request(
        request_mode,
        game_status_bucket=game_status_bucket,
        grounding_reasons=grounding_reasons,
    ):
        return COACH_SCHEDULED_PARTIAL_MANUAL_TOTAL_TIMEOUT_SECONDS
    if _is_completed_manual_review_request(
        request_mode,
        game_status_bucket=game_status_bucket,
    ):
        return COACH_COMPLETED_MANUAL_TOTAL_TIMEOUT_SECONDS
    return None


def _resolve_coach_llm_first_chunk_timeout_seconds(
    *,
    request_mode: str,
    game_status_bucket: str,
    grounding_reasons: Optional[List[str]] = None,
) -> Optional[float]:
    if _is_scheduled_half_confirmed_manual_request(
        request_mode,
        game_status_bucket=game_status_bucket,
        grounding_reasons=grounding_reasons,
    ):
        return COACH_SCHEDULED_HALF_CONFIRMED_MANUAL_FIRST_CHUNK_TIMEOUT_SECONDS
    return None


def _resolve_coach_empty_chunk_retry_limit(
    *,
    request_mode: str,
    game_status_bucket: str,
    grounding_reasons: Optional[List[str]] = None,
) -> int:
    if _is_scheduled_half_confirmed_manual_request(
        request_mode,
        game_status_bucket=game_status_bucket,
        grounding_reasons=grounding_reasons,
    ):
        return COACH_SCHEDULED_HALF_CONFIRMED_MANUAL_EMPTY_CHUNK_RETRIES
    if _is_scheduled_partial_manual_request(
        request_mode,
        game_status_bucket=game_status_bucket,
        grounding_reasons=grounding_reasons,
    ):
        return COACH_SCHEDULED_PARTIAL_MANUAL_EMPTY_CHUNK_RETRIES
    if _is_completed_manual_review_request(
        request_mode,
        game_status_bucket=game_status_bucket,
    ):
        return COACH_COMPLETED_MANUAL_EMPTY_CHUNK_RETRIES
    return -1


def _coach_public_error_payload(
    code: str = COACH_INTERNAL_ERROR_CODE,
    *,
    retryable: bool = False,
) -> Dict[str, Any]:
    normalized = _sanitize_cache_error_code(code)
    message = (
        COACH_INTERNAL_ERROR_MESSAGE
        if normalized == COACH_INTERNAL_ERROR_CODE
        else _cache_error_message_for_user(normalized)
    )
    return {
        "code": normalized,
        "message": message,
        "retryable": retryable,
    }


router = APIRouter(prefix="/coach", tags=["coach"])


# ============================================================
# Fast Path Helper Functions
# ============================================================


AnalyzeRequest = CoachAnalyzeRequest


class CoachCacheResetRequest(BaseModel):
    """``POST /coach/cache/reset`` 입력. cache_key 단건 또는 team_id+year 일괄."""

    cache_key: Optional[str] = None
    team_id: Optional[str] = None
    year: Optional[int] = None
    include_stale_pending: bool = True
    retryable_only: bool = False

    @model_validator(mode="before")
    @classmethod
    def _normalize(cls, values: Any) -> Any:
        if isinstance(values, dict):
            for key in ("cache_key", "team_id"):
                value = values.get(key)
                if isinstance(value, str):
                    values[key] = value.strip() or None
        return values


@router.post("/cache/reset")
async def reset_coach_cache(
    payload: CoachCacheResetRequest,
    _: None = Depends(require_ai_internal_token),
):
    """
    FAILED_LOCKED 상태의 Coach 분석 캐시를 운영자가 수동으로 즉시 복구한다.

    삭제된 row는 다음 분석 요청에서 자연 재생성된다. 활성 PENDING lease와
    COMPLETED row는 보호된다. cache_key 단건 또는 (team_id, year) 묶음을 받는다.
    """
    if not payload.cache_key and not (payload.team_id and payload.year is not None):
        raise HTTPException(
            status_code=400,
            detail="cache_key 또는 (team_id, year) 조합이 필요합니다.",
        )

    team_id_canonical: Optional[str] = None
    year = payload.year
    if payload.cache_key is None:
        if year is None or not _is_valid_analysis_year(year):
            raise HTTPException(status_code=400, detail="analysis_year_out_of_range")
        resolver = TeamCodeResolver()
        team_id_canonical = resolver.resolve_canonical(payload.team_id)
        if team_id_canonical not in CANONICAL_CODES:
            raise HTTPException(
                status_code=400,
                detail="unsupported_team_for_regular_analysis",
            )

    pool = get_connection_pool()
    stats = await _reset_failed_coach_cache_rows(
        pool,
        cache_key=payload.cache_key,
        team_id=team_id_canonical,
        year=year,
        include_stale_pending=payload.include_stale_pending,
        retryable_only=payload.retryable_only,
    )
    logger.info(
        "[Coach] cache reset cache_key=%s team_id=%s year=%s stats=%s",
        payload.cache_key,
        team_id_canonical,
        year,
        stats,
    )
    return {"status": "ok", "meta": stats}


@router.post("/analyze")
async def analyze_team(
    payload: AnalyzeRequest,
    agent: BaseballStatisticsAgent = Depends(get_agent),
    __: None = Depends(rate_limit_coach_dependency),
    _: None = Depends(require_ai_internal_token),
    event_version_header: str | None = Header(
        default=None,
        alias="X-AI-Event-Version",
    ),
):
    """
    특정 팀(들)에 대한 심층 분석을 요청합니다. 'The Coach' 페르소나가 적용됩니다.
    """
    event_version = negotiate_event_version(
        event_version_header,
        endpoint="coach",
    )

    route_prepare_started = perf_counter()

    # 하위 호환성은 model_validator에서 처리됨
    if not payload.home_team_id:
        raise HTTPException(
            status_code=400, detail="home_team_id 또는 team_id가 필요합니다."
        )

    try:
        request_id = uuid.uuid4().hex[:8]
        # coach_analysis_cache 는 AI 소유라 일반 풀, 경기/시즌 조회는 야구 풀을 쓴다.
        pool = get_connection_pool()
        baseball_pool = get_baseball_connection_pool()
        team_resolver = TeamCodeResolver()

        home_team_canonical = team_resolver.resolve_canonical(payload.home_team_id)
        away_team_canonical = (
            team_resolver.resolve_canonical(payload.away_team_id)
            if payload.away_team_id
            else None
        )
        if home_team_canonical not in CANONICAL_CODES:
            raise HTTPException(
                status_code=400,
                detail="unsupported_team_for_regular_analysis",
            )
        if away_team_canonical and away_team_canonical not in CANONICAL_CODES:
            raise HTTPException(
                status_code=400,
                detail="unsupported_team_for_regular_analysis",
            )

        year, resolve_source = await _resolve_target_year(payload, baseball_pool)
        if not _is_valid_analysis_year(year):
            raise HTTPException(status_code=400, detail="analysis_year_out_of_range")

        home_name = agent._convert_team_id_to_name(payload.home_team_id)
        away_name = (
            agent._convert_team_id_to_name(payload.away_team_id)
            if payload.away_team_id
            else None
        )
        game_evidence = await _collect_game_evidence(
            baseball_pool,
            payload,
            year=year,
            home_team_code=home_team_canonical,
            away_team_code=away_team_canonical,
            home_team_name=home_name,
            away_team_name=away_name,
            team_resolver=team_resolver,
        )
        home_team_canonical = game_evidence.home_team_code or home_team_canonical
        away_team_canonical = game_evidence.away_team_code or away_team_canonical
        home_name = game_evidence.home_team_name or home_name
        away_name = game_evidence.away_team_name or away_name
        effective_league_context = _build_effective_league_context(
            payload.league_context,
            game_evidence,
        )
        request_mode = payload.request_mode
        analysis_type = _resolve_analysis_type(payload, game_evidence)
        is_auto_brief = request_mode == COACH_REQUEST_MODE_AUTO
        input_focus = list(payload.focus or [])
        resolved_focus = (
            ["recent_form"] if is_auto_brief else normalize_focus(input_focus)
        )
        if is_auto_brief:
            if payload.question_override:
                raise HTTPException(
                    status_code=400,
                    detail="auto_brief 요청에서는 question_override를 사용할 수 없습니다.",
                )
            effective_question_override = None
            question_signature_override = "auto"
            query = _build_coach_query(
                home_name,
                resolved_focus,
                opponent_name=away_name,
                league_context=effective_league_context,
                game_status_bucket=game_evidence.game_status_bucket,
            )
        else:
            effective_question_override = payload.question_override
            question_signature_override = None
            if payload.question_override:
                query = payload.question_override
            else:
                query = _build_coach_query(
                    home_name,
                    resolved_focus,
                    opponent_name=away_name,
                    league_context=effective_league_context,
                    game_status_bucket=game_evidence.game_status_bucket,
                )

        settings = get_settings()
        sse_ping_seconds = max(1, int(settings.chat_sse_ping_seconds))
        coach_model_candidates = resolve_coach_openrouter_models(
            settings.coach_openrouter_model or settings.openrouter_model,
            list(getattr(settings, "coach_openrouter_fallback_models", []) or []),
        )
        coach_model_name = coach_model_candidates[0]

        # Cache Key 생성
        game_type = str(
            effective_league_context.get("league_type") or "UNKNOWN"
        ).upper()
        expected_cache_key = str(payload.expected_cache_key or "").strip() or None
        cache_key, cache_key_payload, starter_signature, lineup_signature = (
            build_coach_cache_identity(
                home_team_code=home_team_canonical,
                away_team_code=away_team_canonical,
                year=year,
                game_type=game_type,
                focus=resolved_focus,
                question_override=effective_question_override,
                game_id=game_evidence.game_id,
                league_type_code=game_evidence.league_type_code,
                stage_label=game_evidence.stage_label,
                request_mode=request_mode,
                analysis_type=analysis_type,
                game_status_bucket=game_evidence.game_status_bucket,
                question_signature_override=question_signature_override,
                requested_starter_signature=payload.starter_signature,
                requested_lineup_signature=payload.lineup_signature,
                home_pitcher=game_evidence.home_pitcher,
                away_pitcher=game_evidence.away_pitcher,
                lineup_players=[*game_evidence.home_lineup, *game_evidence.away_lineup],
            )
        )
        cache_key_mismatch = bool(
            expected_cache_key and expected_cache_key != cache_key
        )
        cache_contract_meta = {
            "cache_key": cache_key,
            "resolved_cache_key": cache_key,
            "expected_cache_key": expected_cache_key,
            "prompt_version": COACH_CACHE_PROMPT_VERSION,
            "starter_signature": starter_signature,
            "lineup_signature": lineup_signature,
            "cache_key_mismatch": cache_key_mismatch,
            "analysis_type": analysis_type,
        }
        focus_signature = str(cache_key_payload["focus_signature"])
        question_signature = str(cache_key_payload["question_signature"])

        logger.info(
            "[Coach Router] request_mode=%s analysis_type=%s Analyzing %s vs %s (year=%d game_id=%s stage=%s status=%s): %s... "
            "(CacheKey: %s) expected_cache_key=%s prompt_version=%s starter_signature=%s lineup_signature=%s "
            "input_season=%s resolved_year=%d resolve_source=%s input_focus=%s resolved_focus=%s "
            "focus_signature=%s question_signature=%s cache_key_version=%s",
            request_mode,
            analysis_type,
            home_name,
            away_name or "Single",
            year,
            game_evidence.game_id,
            game_evidence.stage_label,
            game_evidence.game_status_bucket,
            query[:100],
            cache_key,
            expected_cache_key,
            COACH_CACHE_PROMPT_VERSION,
            starter_signature,
            lineup_signature,
            effective_league_context.get("season"),
            year,
            resolve_source,
            input_focus,
            resolved_focus,
            focus_signature,
            question_signature,
            COACH_CACHE_SCHEMA_VERSION,
        )
        if cache_key_mismatch:
            logger.warning(
                "[Coach] Cache key mismatch detected game_id=%s expected_cache_key=%s resolved_cache_key=%s prompt_version=%s "
                "starter_signature=%s lineup_signature=%s",
                game_evidence.game_id,
                expected_cache_key,
                cache_key,
                COACH_CACHE_PROMPT_VERSION,
                starter_signature,
                lineup_signature,
            )
        evidence_assessment = assess_game_evidence(
            game_evidence,
            analysis_type=analysis_type,
        )
        manual_data_request = await _build_manual_data_request(
            baseball_pool,
            payload,
            game_evidence,
            evidence_assessment,
            analysis_type=analysis_type,
        )
        unavailable_game_status_message = _get_unavailable_game_status_message(
            getattr(game_evidence, "game_status", None)
        )
        prepare_elapsed_sec = perf_counter() - route_prepare_started
        log_prepare = logger.warning if prepare_elapsed_sec >= 25.0 else logger.info
        log_prepare(
            "[Coach] Stream prepared game_id=%s cache_key=%s request_mode=%s analysis_type=%s "
            "game_status_bucket=%s prepare_elapsed_sec=%.2f manual_data_required=%s "
            "unavailable_status=%s",
            game_evidence.game_id,
            cache_key,
            request_mode,
            analysis_type,
            game_evidence.game_status_bucket,
            prepare_elapsed_sec,
            manual_data_request is not None,
            unavailable_game_status_message is not None,
        )

        async def event_generator():
            try:
                total_start = perf_counter()
                latency_tracker = _CoachLatencyTracker(request_started=total_start)

                # Phase 1: 시작
                yield {
                    "event": "status",
                    "data": json.dumps(
                        {"message": "양 팀 전력 분석 중..."}, ensure_ascii=False
                    ),
                }
                # Phase 0: 캐시 확인
                cached_data = None
                cache_state = "MISS_GENERATE"
                cache_error_message = None
                cache_error_code = None
                cache_attempt_count = 0
                cache_lease_owner = _build_cache_lease_owner()
                heartbeat_task: Optional[asyncio.Task] = None
                lease_lost_event = asyncio.Event()

                def _build_stream_meta(
                    extra_payload: Optional[Dict[str, Any]] = None,
                ) -> Dict[str, Any]:
                    payload_data = {
                        "request_mode": request_mode,
                        "analysis_type": analysis_type,
                        "resolved_focus": resolved_focus,
                        "focus_signature": focus_signature,
                        "question_signature": question_signature,
                        "cache_key_version": COACH_CACHE_SCHEMA_VERSION,
                        **cache_contract_meta,
                    }
                    if extra_payload:
                        payload_data.update(extra_payload)
                    if "llm_skip_reason" not in payload_data:
                        llm_skip_reason = _resolve_llm_skip_reason(
                            request_mode=str(
                                payload_data.get("request_mode") or request_mode
                            ),
                            generation_mode=(
                                str(payload_data.get("generation_mode"))
                                if payload_data.get("generation_mode") is not None
                                else None
                            ),
                            cache_state=(
                                str(payload_data.get("cache_state"))
                                if payload_data.get("cache_state") is not None
                                else None
                            ),
                            cached=payload_data.get("cached") is True,
                            in_progress=payload_data.get("in_progress") is True,
                            manual_data_required=(
                                payload_data.get("manual_data_request") is not None
                                or payload_data.get("validation_status")
                                == "manual_data_required"
                            ),
                        )
                        if llm_skip_reason:
                            payload_data["llm_skip_reason"] = llm_skip_reason
                    payload_analysis_type = (
                        _normalize_analysis_type(payload_data.get("analysis_type"))
                        or analysis_type
                    )
                    payload_data["analysis_type"] = payload_analysis_type
                    structured_response = payload_data.get("structured_response")
                    if isinstance(structured_response, dict):
                        enriched_response = dict(structured_response)
                        enriched_response.setdefault(
                            "analysisType", payload_analysis_type
                        )
                        enriched_response.setdefault(
                            "analysis_type", payload_analysis_type
                        )
                        payload_data["structured_response"] = enriched_response
                    payload_data = _ensure_stream_meta_contract(payload_data)
                    _log_coach_stream_meta(
                        payload_data,
                        game_id=game_evidence.game_id,
                    )
                    return payload_data

                if unavailable_game_status_message is not None:
                    logger.info(
                        "[Coach] Skipping analysis for unavailable game status game_id=%s raw_status=%s",
                        game_evidence.game_id,
                        game_evidence.game_status,
                    )
                    yield {
                        "event": "meta",
                        "data": json.dumps(
                            _build_stream_meta(
                                {
                                    "validation_status": "game_unavailable",
                                    "generation_mode": "evidence_fallback",
                                    "data_quality": "insufficient",
                                    "used_evidence": evidence_assessment.used_evidence,
                                    "grounding_warnings": [
                                        unavailable_game_status_message
                                    ],
                                    "grounding_reasons": evidence_assessment.root_causes,
                                    "supported_fact_count": 0,
                                    "cache_state": "MISS_GENERATE",
                                    "cached": False,
                                    "in_progress": False,
                                    "game_status_bucket": game_evidence.game_status_bucket,
                                }
                            ),
                            ensure_ascii=False,
                        ),
                    }
                    yield {
                        "event": "error",
                        "data": json.dumps(
                            {
                                "code": "game_unavailable",
                                "message": unavailable_game_status_message,
                            },
                            ensure_ascii=False,
                        ),
                    }
                    return

                completed_ttl_seconds = _cache_ttl_seconds_for_status_bucket(
                    game_evidence.game_status_bucket
                )
                if manual_data_request is not None:
                    (
                        cache_state,
                        cached_data,
                        cache_error_message,
                        cache_error_code,
                        cache_attempt_count,
                    ) = await _read_completed_cache_if_fresh(
                        pool=pool,
                        cache_key=cache_key,
                        completed_ttl_seconds=completed_ttl_seconds,
                        request_mode=request_mode,
                        expected_data_quality=evidence_assessment.expected_data_quality,
                        expected_used_evidence=evidence_assessment.used_evidence,
                        expected_game_status_bucket=game_evidence.game_status_bucket,
                        current_root_causes=evidence_assessment.root_causes,
                    )
                    if not cached_data:
                        yield {
                            "event": "meta",
                            "data": json.dumps(
                                _build_stream_meta(
                                    {
                                        "validation_status": "manual_data_required",
                                        "generation_mode": "evidence_fallback",
                                        "data_quality": "insufficient",
                                        "used_evidence": evidence_assessment.used_evidence,
                                        "grounding_warnings": [
                                            MANUAL_BASEBALL_DATA_REQUIRED_MESSAGE
                                        ],
                                        "grounding_reasons": evidence_assessment.root_causes,
                                        "supported_fact_count": 0,
                                        "cache_state": cache_state,
                                        "cached": False,
                                        "in_progress": False,
                                        "manual_data_request": manual_data_request,
                                    }
                                ),
                                ensure_ascii=False,
                            ),
                        }
                        yield {"event": "done", "data": "[DONE]"}
                        return
                else:
                    (
                        cache_state,
                        cached_data,
                        cache_error_message,
                        cache_error_code,
                        cache_attempt_count,
                    ) = await _claim_cache_generation(
                        pool=pool,
                        cache_key=cache_key,
                        team_id=home_team_canonical,
                        year=year,
                        prompt_version=COACH_CACHE_PROMPT_VERSION,
                        model_name=coach_model_name,
                        lease_owner=cache_lease_owner,
                        completed_ttl_seconds=completed_ttl_seconds,
                        request_mode=request_mode,
                        expected_data_quality=evidence_assessment.expected_data_quality,
                        expected_used_evidence=evidence_assessment.used_evidence,
                        expected_game_status_bucket=game_evidence.game_status_bucket,
                        current_root_causes=evidence_assessment.root_causes,
                    )

                logger.info(
                    "[Coach] Cache gate=%s game_id=%s resolved_cache_key=%s expected_cache_key=%s prompt_version=%s "
                    "starter_signature=%s lineup_signature=%s request_mode=%s focus_signature=%s "
                    "question_signature=%s cache_key_version=%s attempt_count=%s error_code=%s",
                    cache_state,
                    game_evidence.game_id,
                    cache_key,
                    expected_cache_key,
                    COACH_CACHE_PROMPT_VERSION,
                    starter_signature,
                    lineup_signature,
                    request_mode,
                    focus_signature,
                    question_signature,
                    COACH_CACHE_SCHEMA_VERSION,
                    cache_attempt_count,
                    cache_error_code,
                )

                if cached_data:
                    cached_data, cached_meta = _extract_cached_payload(
                        cached_data,
                        request_mode=request_mode,
                        analysis_type=analysis_type,
                    )
                    cached_meta = _merge_cache_contract_meta(
                        cached_meta,
                        cache_contract_meta,
                    )
                    missing_focus_sections = _find_missing_focus_sections(
                        _with_focus_status_context(
                            cached_data,
                            game_evidence.game_status_bucket,
                        ),
                        resolved_focus,
                    )
                    yield {
                        "event": "status",
                        "data": json.dumps(
                            {"message": "분석 데이터를 불러옵니다..."},
                            ensure_ascii=False,
                        ),
                    }
                    json_str = json.dumps(cached_data, ensure_ascii=False, indent=2)
                    yield {
                        "event": "message",
                        "data": json.dumps({"delta": json_str}, ensure_ascii=False),
                    }
                    yield {
                        "event": "meta",
                        "data": json.dumps(
                            _build_stream_meta(
                                {
                                    "validation_status": "success",
                                    "structured_response": cached_data,
                                    "fast_path": True,
                                    "cached": True,
                                    "cache_state": cache_state,
                                    "in_progress": False,
                                    "focus_section_missing": bool(
                                        missing_focus_sections
                                    ),
                                    "missing_focus_sections": missing_focus_sections,
                                    **cached_meta,
                                }
                            ),
                            ensure_ascii=False,
                        ),
                    }
                    yield {"event": "done", "data": "[DONE]"}
                    return

                wait_result: Optional[Dict[str, Any]] = None

                # [AutoBriefBG] auto_brief MISS_GENERATE → 백그라운드 생성 후 즉시 PENDING 반환
                if _should_generate_from_gate(cache_state) and is_auto_brief:
                    auto_brief_data_quality = _determine_data_quality(
                        game_evidence,
                        analysis_type=analysis_type,
                    )
                    logger.info(
                        "[AutoBriefBG] Cache miss generation start game_id=%s "
                        "cache_key=%s cache_state=%s error_code=%s data_quality=%s",
                        game_evidence.game_id,
                        cache_key,
                        cache_state,
                        cache_error_code,
                        auto_brief_data_quality,
                    )
                    _schedule_auto_brief_background_task(
                        _generate_auto_brief_cache_background(
                            pool=pool,
                            cache_key=cache_key,
                            lease_owner=cache_lease_owner,
                            home_team_canonical=home_team_canonical,
                            away_team_canonical=away_team_canonical,
                            home_name=home_name,
                            away_name=away_name,
                            year=year,
                            resolved_focus=resolved_focus,
                            game_evidence=game_evidence,
                            evidence_assessment=evidence_assessment,
                            analysis_type=analysis_type,
                            coach_model_name=coach_model_name,
                            cache_attempt_count=cache_attempt_count,
                        )
                    )
                    bg_pending_payload = _cache_status_response(
                        headline=f"{home_name} 브리핑을 준비하고 있습니다",
                        coach_note="잠시 후 자동으로 업데이트됩니다.",
                        detail=(
                            "## 브리핑 생성 중\n\n"
                            "경기 데이터를 수집하고 분석 중입니다. 잠시 후 다시 시도해 주세요."
                        ),
                    )
                    bg_meta = _build_meta_payload_defaults(
                        generation_mode="evidence_fallback",
                        data_quality=auto_brief_data_quality,
                        used_evidence=game_evidence.used_evidence,
                        **cache_contract_meta,
                        game_status_bucket=game_evidence.game_status_bucket,
                        grounding_warnings=[],
                        grounding_reasons=evidence_assessment.root_causes,
                        supported_fact_count=0,
                        attempt_count=cache_attempt_count,
                    )
                    yield {
                        "event": "status",
                        "data": json.dumps(
                            {"message": "브리핑 생성을 시작합니다..."},
                            ensure_ascii=False,
                        ),
                    }
                    yield {
                        "event": "message",
                        "data": json.dumps(
                            {
                                "delta": json.dumps(
                                    bg_pending_payload, ensure_ascii=False
                                )
                            },
                            ensure_ascii=False,
                        ),
                    }
                    yield {
                        "event": "meta",
                        "data": json.dumps(
                            _build_stream_meta(
                                {
                                    "validation_status": "fallback",
                                    "fast_path": True,
                                    "cached": False,
                                    "cache_state": "PENDING_WAIT",
                                    "in_progress": True,
                                    **bg_meta,
                                }
                            ),
                            ensure_ascii=False,
                        ),
                    }
                    yield {"event": "done", "data": "[DONE]"}
                    return

                if not _should_generate_from_gate(cache_state):
                    if cache_state == "PENDING_WAIT":
                        wait_result = await _wait_for_cache_terminal_state(
                            pool=pool,
                            cache_key=cache_key,
                            timeout_seconds=PENDING_WAIT_TIMEOUT_SECONDS,
                            poll_ms=PENDING_WAIT_POLL_MS,
                        )
                        if (
                            wait_result
                            and wait_result.get("status") == "COMPLETED"
                            and wait_result.get("response_json")
                        ):
                            cached_wait_data, cached_wait_meta = (
                                _extract_cached_payload(
                                    wait_result["response_json"],
                                    request_mode=request_mode,
                                    analysis_type=analysis_type,
                                )
                            )
                            cached_wait_meta = _merge_cache_contract_meta(
                                cached_wait_meta,
                                cache_contract_meta,
                            )
                            missing_focus_sections = _find_missing_focus_sections(
                                _with_focus_status_context(
                                    cached_wait_data,
                                    game_evidence.game_status_bucket,
                                ),
                                resolved_focus,
                            )
                            yield {
                                "event": "status",
                                "data": json.dumps(
                                    {
                                        "message": "진행 중이던 분석 결과를 불러옵니다..."
                                    },
                                    ensure_ascii=False,
                                ),
                            }
                            json_str = json.dumps(
                                cached_wait_data, ensure_ascii=False, indent=2
                            )
                            yield {
                                "event": "message",
                                "data": json.dumps(
                                    {"delta": json_str}, ensure_ascii=False
                                ),
                            }
                            yield {
                                "event": "meta",
                                "data": json.dumps(
                                    _build_stream_meta(
                                        {
                                            "validation_status": "success",
                                            "structured_response": cached_wait_data,
                                            "fast_path": True,
                                            "cached": True,
                                            "cache_state": "PENDING_WAIT",
                                            "in_progress": False,
                                            "focus_section_missing": bool(
                                                missing_focus_sections
                                            ),
                                            "missing_focus_sections": missing_focus_sections,
                                            **cached_wait_meta,
                                        }
                                    ),
                                    ensure_ascii=False,
                                ),
                            }
                            yield {"event": "done", "data": "[DONE]"}
                            return

                        if wait_result and wait_result.get("status") in {
                            "FAILED",
                            "PENDING_STALE_TAKEOVER",
                            "MISSING_ROW",
                        }:
                            (
                                cache_state,
                                cached_data,
                                cache_error_message,
                                cache_error_code,
                                cache_attempt_count,
                            ) = await _claim_cache_generation(
                                pool=pool,
                                cache_key=cache_key,
                                team_id=home_team_canonical,
                                year=year,
                                prompt_version=COACH_CACHE_PROMPT_VERSION,
                                model_name=coach_model_name,
                                lease_owner=cache_lease_owner,
                                completed_ttl_seconds=_cache_ttl_seconds_for_status_bucket(
                                    game_evidence.game_status_bucket
                                ),
                                request_mode=request_mode,
                                expected_data_quality=evidence_assessment.expected_data_quality,
                                expected_used_evidence=evidence_assessment.used_evidence,
                                expected_game_status_bucket=game_evidence.game_status_bucket,
                                current_root_causes=evidence_assessment.root_causes,
                            )
                            if cached_data:
                                cached_data, cached_meta = _extract_cached_payload(
                                    cached_data,
                                    request_mode=request_mode,
                                    analysis_type=analysis_type,
                                )
                                cached_meta = _merge_cache_contract_meta(
                                    cached_meta,
                                    {
                                        **cache_contract_meta,
                                        "cache_row_missing": True,
                                        "recovered_from_missing_row": True,
                                    },
                                )
                                missing_focus_sections = _find_missing_focus_sections(
                                    _with_focus_status_context(
                                        cached_data,
                                        game_evidence.game_status_bucket,
                                    ),
                                    resolved_focus,
                                )
                                yield {
                                    "event": "status",
                                    "data": json.dumps(
                                        {
                                            "message": "재생성된 분석 데이터를 불러옵니다..."
                                        },
                                        ensure_ascii=False,
                                    ),
                                }
                                json_str = json.dumps(
                                    cached_data, ensure_ascii=False, indent=2
                                )
                                yield {
                                    "event": "message",
                                    "data": json.dumps(
                                        {"delta": json_str}, ensure_ascii=False
                                    ),
                                }
                                yield {
                                    "event": "meta",
                                    "data": json.dumps(
                                        _build_stream_meta(
                                            {
                                                "validation_status": "success",
                                                "structured_response": cached_data,
                                                "fast_path": True,
                                                "cached": True,
                                                "cache_state": cache_state,
                                                "in_progress": False,
                                                "focus_section_missing": bool(
                                                    missing_focus_sections
                                                ),
                                                "missing_focus_sections": missing_focus_sections,
                                                **cached_meta,
                                            }
                                        ),
                                        ensure_ascii=False,
                                    ),
                                }
                                yield {"event": "done", "data": "[DONE]"}
                                return
                            if wait_result.get("status") == "MISSING_ROW":
                                cache_error_code = cache_error_code or None

                    if cache_state in {"PENDING_WAIT", "FAILED_RETRY_WAIT"}:
                        retryable_failure = (
                            cache_state == "FAILED_RETRY_WAIT"
                            or _is_retryable_cache_error_code(cache_error_code)
                        )
                        waiting_payload = _cache_status_response(
                            headline=(
                                f"{home_name} 분석이 진행 중입니다"
                                if cache_state == "PENDING_WAIT"
                                else f"{home_name} 분석 복구를 준비 중입니다"
                            ),
                            coach_note=(
                                "잠시 후 다시 시도해주세요."
                                if cache_state == "PENDING_WAIT"
                                else "일시 오류를 자동 복구하는 중입니다. 잠시 후 다시 시도해주세요."
                            ),
                            detail=(
                                "## 캐시 준비 중\n\n동일 경기 분석 요청이 이미 진행 중입니다."
                                if cache_state == "PENDING_WAIT"
                                else (
                                    "## 자동 복구 대기 중\n\n"
                                    "일시 오류가 감지되어 다음 재생성 윈도우를 기다리고 있습니다.\n\n"
                                    f"- 오류 코드: {_sanitize_cache_error_code(cache_error_code)}\n"
                                    f"- 재시도 가능: {'예' if retryable_failure else '아니오'}"
                                )
                            ),
                        )
                        waiting_meta_defaults = _build_meta_payload_defaults(
                            generation_mode="evidence_fallback",
                            data_quality=_determine_data_quality(
                                game_evidence,
                                analysis_type=analysis_type,
                            ),
                            used_evidence=game_evidence.used_evidence,
                            **cache_contract_meta,
                            game_status_bucket=game_evidence.game_status_bucket,
                            grounding_warnings=_merge_grounding_warnings(
                                [],
                                evidence_assessment.root_causes,
                            ),
                            grounding_reasons=evidence_assessment.root_causes,
                            supported_fact_count=0,
                            cache_error_code=cache_error_code,
                            retryable_failure=retryable_failure,
                            attempt_count=cache_attempt_count,
                            cache_row_missing=bool(
                                wait_result
                                and wait_result.get("status") == "MISSING_ROW"
                            ),
                        )
                        yield {
                            "event": "status",
                            "data": json.dumps(
                                {
                                    "message": (
                                        "기존 분석 작업을 기다리는 중입니다..."
                                        if cache_state == "PENDING_WAIT"
                                        else "일시 오류 복구 윈도우를 기다리는 중입니다..."
                                    )
                                },
                                ensure_ascii=False,
                            ),
                        }
                        yield {
                            "event": "message",
                            "data": json.dumps(
                                {
                                    "delta": json.dumps(
                                        waiting_payload, ensure_ascii=False
                                    )
                                },
                                ensure_ascii=False,
                            ),
                        }
                        yield {
                            "event": "meta",
                            "data": json.dumps(
                                _build_stream_meta(
                                    {
                                        "validation_status": "fallback",
                                        "fast_path": True,
                                        "cached": False,
                                        "cache_state": cache_state,
                                        "in_progress": True,
                                        **waiting_meta_defaults,
                                    }
                                ),
                                ensure_ascii=False,
                            ),
                        }
                        yield {"event": "done", "data": "[DONE]"}
                        return

                    if cache_state == "FAILED_LOCKED":
                        failed_error_code = _sanitize_cache_error_code(
                            cache_error_code or cache_error_message
                        )
                        failed_payload = _cache_status_response(
                            headline=f"{home_name} 분석 캐시 갱신이 필요합니다",
                            coach_note="수동 배치로 캐시를 갱신한 뒤 다시 시도해주세요.",
                            detail=(
                                "## 캐시 잠금 상태\n\n"
                                "자동 재생성은 비활성화되어 있습니다.\n\n"
                                f"- 오류 코드: {failed_error_code}\n"
                                f"- 안내: {_cache_error_message_for_user(failed_error_code)}"
                            ),
                        )
                        yield {
                            "event": "status",
                            "data": json.dumps(
                                {"message": "분석 캐시가 잠금 상태입니다."},
                                ensure_ascii=False,
                            ),
                        }
                        yield {
                            "event": "message",
                            "data": json.dumps(
                                {
                                    "delta": json.dumps(
                                        failed_payload, ensure_ascii=False
                                    )
                                },
                                ensure_ascii=False,
                            ),
                        }
                        failed_meta_defaults = _build_meta_payload_defaults(
                            generation_mode="evidence_fallback",
                            data_quality=_determine_data_quality(
                                game_evidence,
                                analysis_type=analysis_type,
                            ),
                            used_evidence=game_evidence.used_evidence,
                            **cache_contract_meta,
                            game_status_bucket=game_evidence.game_status_bucket,
                            grounding_warnings=_merge_grounding_warnings(
                                [],
                                evidence_assessment.root_causes,
                            ),
                            grounding_reasons=evidence_assessment.root_causes,
                            supported_fact_count=0,
                            cache_error_code=failed_error_code,
                            retryable_failure=False,
                            attempt_count=cache_attempt_count,
                        )
                        failed_cache_state = _emit_coach_failure_outcome(
                            logger,
                            tracker=latency_tracker,
                            cache_key=cache_key,
                            game_id=game_evidence.game_id,
                            request_mode=request_mode,
                            game_status_bucket=game_evidence.game_status_bucket,
                            retryable_failure=False,
                            preview_enabled=_coach_stream_preview_enabled(),
                            cache_enabled=_coach_prompt_cache_enabled(),
                        )
                        yield {
                            "event": "meta",
                            "data": json.dumps(
                                _build_stream_meta(
                                    {
                                        "validation_status": "fallback",
                                        "fast_path": True,
                                        "cached": False,
                                        "cache_state": failed_cache_state,
                                        "in_progress": False,
                                        **failed_meta_defaults,
                                    }
                                ),
                                ensure_ascii=False,
                            ),
                        }
                        yield {"event": "done", "data": "[DONE]"}
                        return

                heartbeat_task = asyncio.create_task(
                    _heartbeat_cache_lease(
                        pool=pool,
                        cache_key=cache_key,
                        lease_owner=cache_lease_owner,
                        lease_lost_event=lease_lost_event,
                    )
                )

                # 도구 실행
                yield {
                    "event": "status",
                    "data": json.dumps(
                        {"status": "분석 자료를 조회하고 있습니다..."},
                        ensure_ascii=False,
                    ),
                }

                latency_tracker.mark_tool_fetch_start()
                tool_results = await _execute_coach_tools_parallel(
                    pool,
                    home_team_canonical,
                    year,
                    resolved_focus,
                    away_team_canonical,
                    as_of_game_date=game_evidence.game_date,
                    exclude_game_id=game_evidence.game_id,
                    matchup_season_id=(
                        game_evidence.season_id
                        if game_evidence.stage_label not in {"REGULAR", "UNKNOWN"}
                        else None
                    ),
                    game_id=game_evidence.game_id,
                    include_clutch=_is_completed_review(game_evidence),
                    home_pitcher_name=(
                        None
                        if _is_completed_review(game_evidence)
                        else game_evidence.home_pitcher
                    ),
                    away_pitcher_name=(
                        None
                        if _is_completed_review(game_evidence)
                        else game_evidence.away_pitcher
                    ),
                )
                latency_tracker.mark_tool_fetch_complete()
                matchup_scope_sanitized = False
                if tool_results.get("matchup"):
                    sanitized_matchup = _sanitize_matchup_result_for_evidence(
                        game_evidence,
                        tool_results["matchup"],
                    )
                    matchup_scope_sanitized = (
                        sanitized_matchup is not tool_results["matchup"]
                    )
                    tool_results["matchup"] = sanitized_matchup

                yield {
                    "event": "status",
                    "data": json.dumps(
                        {
                            "status": "데이터 조회 완료",
                        },
                        ensure_ascii=False,
                    ),
                }

                # Phase 2: fact sheet 구성
                allowed_names = _collect_allowed_entity_names(
                    game_evidence, tool_results
                )
                used_evidence = list(game_evidence.used_evidence)
                if tool_results.get("home", {}).get("summary", {}).get("found"):
                    used_evidence.append("team_summary")
                if tool_results.get("home", {}).get("advanced", {}).get("found"):
                    used_evidence.append("team_advanced_metrics")
                if (
                    tool_results.get("home", {})
                    .get("player_form_signals", {})
                    .get("found")
                ):
                    used_evidence.append("team_player_form_signals")
                if tool_results.get("home", {}).get("recent", {}).get("found"):
                    used_evidence.append("team_recent_form")
                if tool_results.get("matchup", {}).get("found"):
                    used_evidence.append("head_to_head")
                if tool_results.get("away", {}).get("summary", {}).get("found"):
                    used_evidence.append("opponent_team_summary")
                if tool_results.get("away", {}).get("advanced", {}).get("found"):
                    used_evidence.append("opponent_team_advanced_metrics")
                if (
                    tool_results.get("away", {})
                    .get("player_form_signals", {})
                    .get("found")
                ):
                    used_evidence.append("opponent_player_form_signals")
                if tool_results.get("away", {}).get("recent", {}).get("found"):
                    used_evidence.append("opponent_recent_form")
                if tool_results.get("clutch_moments", {}).get("found"):
                    used_evidence.append("game_clutch_moments")
                used_evidence = list(dict.fromkeys(used_evidence))

                dependency_degraded = _collect_dependency_degraded(tool_results)
                dependency_degraded_reasons = _collect_dependency_degraded_reasons(
                    tool_results
                )
                data_quality = _determine_data_quality(
                    game_evidence,
                    tool_results,
                    analysis_type=analysis_type,
                )
                fact_sheet = _build_coach_fact_sheet(
                    game_evidence,
                    tool_results,
                    allowed_names,
                    evidence_assessment,
                )
                fact_sheet_context = format_coach_fact_sheet(fact_sheet)
                grounding_reasons = list(fact_sheet.reasons)
                grounding_warnings = list(fact_sheet.warnings)
                if matchup_scope_sanitized:
                    grounding_reasons.append("postseason_matchup_scope_adjusted")
                    grounding_warnings.append(
                        "포스트시즌 상대 전적은 동일 시리즈 기준으로 다시 계산했습니다."
                    )
                if dependency_degraded:
                    grounding_reasons.append(COACH_OCI_MAPPING_DEGRADED_ERROR_CODE)
                    if dependency_degraded_reasons:
                        grounding_warnings.append(
                            "매핑 조회는 복구 경로로 이어졌습니다: "
                            + ", ".join(dependency_degraded_reasons)
                        )
                llm_focus = list(resolved_focus)
                if not is_auto_brief:
                    supported_focuses = _resolve_supported_focuses(
                        resolved_focus,
                        game_evidence,
                        tool_results,
                    )
                    unsupported_focuses = [
                        focus
                        for focus in resolved_focus
                        if focus not in supported_focuses
                    ]
                    if unsupported_focuses:
                        grounding_reasons.append("focus_data_unavailable")
                        grounding_warnings.append(
                            _build_focus_data_warning(
                                unsupported_focuses,
                                supported_focuses,
                            )
                        )
                    llm_focus = supported_focuses
                grounding_reasons = _normalize_grounding_reasons(grounding_reasons)
                grounding_warnings = _merge_grounding_warnings(
                    grounding_warnings,
                    grounding_reasons,
                )
                response_focus_targets = resolved_focus if is_auto_brief else llm_focus

                if lease_lost_event.is_set():
                    waiting_payload = _cache_status_response(
                        headline=f"{home_name} 분석이 진행 중입니다",
                        coach_note="분석 소유권이 변경되어 현재 요청은 결과 저장을 중단했습니다. 잠시 후 다시 시도해주세요.",
                        detail=(
                            "## 캐시 준비 중\n\n"
                            "진행 중이던 분석 소유권이 다른 작업으로 넘어가 현재 요청은 결과 저장을 중단했습니다."
                        ),
                    )
                    waiting_meta_defaults = _build_meta_payload_defaults(
                        generation_mode="evidence_fallback",
                        data_quality=data_quality,
                        used_evidence=used_evidence,
                        **cache_contract_meta,
                        game_status_bucket=game_evidence.game_status_bucket,
                        grounding_warnings=grounding_warnings,
                        grounding_reasons=grounding_reasons,
                        supported_fact_count=fact_sheet.supported_fact_count,
                        cache_error_code=cache_error_code,
                        retryable_failure=True,
                        dependency_degraded=dependency_degraded,
                        attempt_count=cache_attempt_count,
                        lease_lost=True,
                    )
                    yield {
                        "event": "status",
                        "data": json.dumps(
                            {
                                "message": "기존 분석 작업 상태를 다시 확인하는 중입니다..."
                            },
                            ensure_ascii=False,
                        ),
                    }
                    yield {
                        "event": "message",
                        "data": json.dumps(
                            {"delta": json.dumps(waiting_payload, ensure_ascii=False)},
                            ensure_ascii=False,
                        ),
                    }
                    yield {
                        "event": "meta",
                        "data": json.dumps(
                            _build_stream_meta(
                                {
                                    "validation_status": "fallback",
                                    "fast_path": True,
                                    "cached": False,
                                    "cache_state": "PENDING_WAIT",
                                    "in_progress": True,
                                    **waiting_meta_defaults,
                                }
                            ),
                            ensure_ascii=False,
                        ),
                    }
                    yield {"event": "done", "data": "[DONE]"}
                    return

                if _should_short_circuit_to_deterministic_response(
                    request_mode=request_mode,
                    fact_sheet=fact_sheet,
                    game_status_bucket=game_evidence.game_status_bucket,
                    grounding_reasons=grounding_reasons,
                    resolved_focus=resolved_focus,
                    tool_results=tool_results,
                    evidence=game_evidence,
                ):
                    fast_path_hit = _is_manual_recent_form_fast_path_eligible(
                        request_mode, resolved_focus
                    )
                    logger.info(
                        "[Coach] Deterministic short-circuit game_id=%s cache_key=%s request_mode=%s game_status_bucket=%s grounding_reasons=%s supported_fact_count=%d fast_path=%s",
                        game_evidence.game_id,
                        cache_key,
                        request_mode,
                        game_evidence.game_status_bucket,
                        grounding_reasons,
                        fact_sheet.supported_fact_count,
                        fast_path_hit,
                    )
                    generation_mode = (
                        _generation_mode_for_analysis_type(
                            analysis_type=analysis_type,
                            request_mode=request_mode,
                        )
                        if is_auto_brief
                        else "evidence_fallback"
                    )
                    response_payload = _build_deterministic_coach_response(
                        game_evidence,
                        tool_results,
                        resolved_focus=resolved_focus,
                        grounding_warnings=grounding_warnings,
                    )
                    response_payload = _postprocess_coach_response_payload(
                        response_payload,
                        evidence=game_evidence,
                        used_evidence=used_evidence,
                        grounding_reasons=grounding_reasons,
                        grounding_warnings=grounding_warnings,
                        tool_results=tool_results,
                        resolved_focus=resolved_focus,
                    )
                    _ensure_detailed_markdown(
                        response_payload,
                        resolved_focus,
                        grounding_warnings=grounding_warnings,
                        evidence=game_evidence,
                        tool_results=tool_results,
                    )
                    _ensure_completed_review_markdown_sections(
                        response_payload,
                        evidence=game_evidence,
                    )
                    response_payload = _attach_response_analysis_type(
                        response_payload,
                        analysis_type,
                    )
                    response_json = json.dumps(response_payload, ensure_ascii=False)
                    meta_defaults = _build_meta_payload_defaults(
                        generation_mode=generation_mode,
                        data_quality=data_quality,
                        used_evidence=used_evidence,
                        **cache_contract_meta,
                        game_status_bucket=game_evidence.game_status_bucket,
                        grounding_warnings=grounding_warnings,
                        grounding_reasons=grounding_reasons,
                        supported_fact_count=fact_sheet.supported_fact_count,
                        dependency_degraded=dependency_degraded,
                        attempt_count=cache_attempt_count,
                        cache_row_missing=cache_state == "ROW_RECREATED",
                        recovered_from_missing_row=cache_state == "ROW_RECREATED",
                        lease_lost=lease_lost_event.is_set(),
                    )
                    # 사전 승률: auto_brief 뿐 아니라 manual_detail(예측 다이얼로그) 결정론 응답도 포함
                    _attach_scheduled_win_probability(
                        meta_defaults,
                        game_status_bucket=game_evidence.game_status_bucket,
                        tool_results=tool_results,
                        response_payload=response_payload,
                    )
                    finalize_result = await _store_completed_cache(
                        pool=pool,
                        cache_key=cache_key,
                        lease_owner=cache_lease_owner,
                        team_id=home_team_canonical,
                        year=year,
                        prompt_version=COACH_CACHE_PROMPT_VERSION,
                        model_name=coach_model_name,
                        response_payload=response_payload,
                        meta_defaults=meta_defaults,
                    )
                    finalize_outcome = str(finalize_result.get("outcome") or "")
                    if finalize_outcome == "inserted_missing_row":
                        meta_defaults["cache_row_missing"] = True
                        meta_defaults["recovered_from_missing_row"] = True
                    elif finalize_outcome == "finalize_conflict":
                        waiting_payload = _cache_status_response(
                            headline=f"{home_name} 분석이 진행 중입니다",
                            coach_note="다른 작업이 캐시 반영을 이어받아 현재 요청은 결과 저장을 중단했습니다. 잠시 후 다시 시도해주세요.",
                            detail=(
                                "## 캐시 준비 중\n\n"
                                "분석 결과 저장 시 충돌이 발생해 현재 요청은 캐시 반영을 중단했습니다."
                            ),
                        )
                        waiting_meta_defaults = _build_meta_payload_defaults(
                            generation_mode=generation_mode,
                            data_quality=data_quality,
                            used_evidence=used_evidence,
                            **cache_contract_meta,
                            game_status_bucket=game_evidence.game_status_bucket,
                            grounding_warnings=grounding_warnings,
                            grounding_reasons=grounding_reasons,
                            supported_fact_count=fact_sheet.supported_fact_count,
                            dependency_degraded=dependency_degraded,
                            attempt_count=cache_attempt_count,
                            cache_finalize_conflict=True,
                            lease_lost=lease_lost_event.is_set(),
                        )
                        yield {
                            "event": "status",
                            "data": json.dumps(
                                {
                                    "message": "기존 분석 작업 상태를 다시 확인하는 중입니다..."
                                },
                                ensure_ascii=False,
                            ),
                        }
                        yield {
                            "event": "message",
                            "data": json.dumps(
                                {
                                    "delta": json.dumps(
                                        waiting_payload, ensure_ascii=False
                                    )
                                },
                                ensure_ascii=False,
                            ),
                        }
                        yield {
                            "event": "meta",
                            "data": json.dumps(
                                _build_stream_meta(
                                    {
                                        "validation_status": "fallback",
                                        "verified": True,
                                        "fast_path": True,
                                        "cached": False,
                                        "cache_state": "PENDING_WAIT",
                                        "in_progress": True,
                                        **waiting_meta_defaults,
                                    }
                                ),
                                ensure_ascii=False,
                            ),
                        }
                        yield {"event": "done", "data": "[DONE]"}
                        return

                    missing_focus_sections = _find_missing_focus_sections(
                        _with_focus_status_context(
                            response_payload,
                            game_evidence.game_status_bucket,
                        ),
                        response_focus_targets,
                    )
                    yield {
                        "event": "message",
                        "data": json.dumps(
                            {"delta": response_json}, ensure_ascii=False
                        ),
                    }
                    yield {
                        "event": "meta",
                        "data": json.dumps(
                            _build_stream_meta(
                                {
                                    "validation_status": (
                                        "success" if is_auto_brief else "fallback"
                                    ),
                                    "verified": True,
                                    "fast_path": True,
                                    "cached": False,
                                    "cache_state": "COMPLETED",
                                    "in_progress": False,
                                    "focus_section_missing": bool(
                                        missing_focus_sections
                                    ),
                                    "missing_focus_sections": missing_focus_sections,
                                    "structured_response": response_payload,
                                    **meta_defaults,
                                }
                            ),
                            ensure_ascii=False,
                        ),
                    }
                    _emit_coach_latency_summary(
                        logger,
                        tracker=latency_tracker,
                        cache_key=cache_key,
                        game_id=game_evidence.game_id,
                        cache_state="COMPLETED",
                        request_mode=request_mode,
                        game_status_bucket=game_evidence.game_status_bucket,
                        generation_mode=generation_mode,
                        fast_path=fast_path_hit,
                        preview_enabled=_coach_stream_preview_enabled(),
                        cache_enabled=_coach_prompt_cache_enabled(),
                    )
                    yield {"event": "done", "data": "[DONE]"}
                    return

                # Phase 3: LLM 호출
                yield {
                    "event": "status",
                    "data": json.dumps(
                        {"message": "AI 코치가 분석 리포트 작성 중..."},
                        ensure_ascii=False,
                    ),
                }

                focus_section_requirements = _build_focus_section_requirements(
                    llm_focus,
                    game_status_bucket=game_evidence.game_status_bucket,
                )
                prompt_query = query
                if (
                    not is_auto_brief
                    and effective_question_override is None
                    and llm_focus
                    and llm_focus != resolved_focus
                ):
                    prompt_query = _build_coach_query(
                        home_name,
                        llm_focus,
                        opponent_name=away_name,
                        league_context=effective_league_context,
                        game_status_bucket=game_evidence.game_status_bucket,
                    )
                coach_prompt_dynamic = _build_coach_dynamic_prompt(
                    question=prompt_query,
                    context=fact_sheet_context,
                    focus_section_requirements=focus_section_requirements,
                )
                # 동적 프롬프트 사이즈 메트릭 + 로그 (압축 효과 추적)
                # ratio 3.5는 한국어 평균 char/token 추정.
                try:
                    _dyn_chars = len(coach_prompt_dynamic)
                    _ctx_chars = len(fact_sheet_context or "")
                    _est_tokens = int(_dyn_chars / 3.5)
                    _compress_label = (
                        "on" if _coach_payload_compression_enabled() else "off"
                    )
                    logger.info(
                        "[CoachPrompt] dynamic_chars=%d context_chars=%d est_tokens=%d compress=%s",
                        _dyn_chars,
                        _ctx_chars,
                        _est_tokens,
                        _compress_label,
                    )
                    AI_COACH_DYNAMIC_PROMPT_CHARS.labels(
                        compress=_compress_label
                    ).observe(_dyn_chars)
                    AI_COACH_PAYLOAD_COMPRESSION_TOTAL.labels(
                        enabled=_compress_label
                    ).inc()
                except Exception:  # noqa: BLE001
                    pass
                coach_llm = get_coach_llm_generator()
                settings = get_settings()
                default_max_tokens = (
                    settings.coach_brief_max_output_tokens
                    if is_auto_brief
                    else settings.coach_max_output_tokens
                )
                effective_max_tokens = _resolve_coach_llm_max_tokens(
                    default_max_tokens,
                    request_mode=request_mode,
                    game_status_bucket=game_evidence.game_status_bucket,
                    grounding_reasons=grounding_reasons,
                )
                response_payload: Dict[str, Any]
                validation_status = "fallback"
                generation_mode = "evidence_fallback"
                runtime_grounding_reasons = list(grounding_reasons)
                runtime_grounding_warnings = list(grounding_warnings)
                response_json = ""
                last_failure_reasons: List[str] = []
                max_llm_attempts = _resolve_coach_llm_attempt_limit(
                    request_mode,
                    game_status_bucket=game_evidence.game_status_bucket,
                    grounding_reasons=grounding_reasons,
                )
                llm_idle_timeout_seconds = _resolve_coach_llm_idle_timeout_seconds(
                    float(settings.coach_llm_read_timeout),
                    request_mode=request_mode,
                    game_status_bucket=game_evidence.game_status_bucket,
                    grounding_reasons=grounding_reasons,
                )
                empty_chunk_retry_limit = _resolve_coach_empty_chunk_retry_limit(
                    request_mode=request_mode,
                    game_status_bucket=game_evidence.game_status_bucket,
                    grounding_reasons=grounding_reasons,
                )
                llm_total_timeout_seconds = _resolve_coach_llm_total_timeout_seconds(
                    request_mode=request_mode,
                    game_status_bucket=game_evidence.game_status_bucket,
                    grounding_reasons=grounding_reasons,
                )
                llm_first_chunk_timeout_seconds = (
                    _resolve_coach_llm_first_chunk_timeout_seconds(
                        request_mode=request_mode,
                        game_status_bucket=game_evidence.game_status_bucket,
                        grounding_reasons=grounding_reasons,
                    )
                )
                llm_request_timeout_seconds = (
                    _resolve_coach_llm_request_timeout_seconds(
                        request_mode=request_mode,
                        game_status_bucket=game_evidence.game_status_bucket,
                        grounding_reasons=grounding_reasons,
                    )
                )
                logger.info(
                    "[Coach] LLM config game_id=%s cache_key=%s request_mode=%s game_status_bucket=%s max_attempts=%d max_tokens=%d idle_timeout=%.1fs first_chunk_timeout=%s total_timeout=%s request_timeout=%.1fs empty_chunk_retries=%d",
                    game_evidence.game_id,
                    cache_key,
                    request_mode,
                    game_evidence.game_status_bucket,
                    max_llm_attempts,
                    effective_max_tokens,
                    llm_idle_timeout_seconds,
                    (
                        f"{llm_first_chunk_timeout_seconds:.1f}s"
                        if llm_first_chunk_timeout_seconds is not None
                        else "none"
                    ),
                    (
                        f"{llm_total_timeout_seconds:.1f}s"
                        if llm_total_timeout_seconds is not None
                        else "none"
                    ),
                    llm_request_timeout_seconds,
                    empty_chunk_retry_limit,
                )

                for attempt in range(1, max_llm_attempts + 1):
                    attempt_started = perf_counter()
                    current_prompt_dynamic = coach_prompt_dynamic
                    if attempt > 1:
                        yield {
                            "event": "status",
                            "data": json.dumps(
                                {
                                    "message": "AI 코치가 근거를 재검토하며 다시 작성 중..."
                                },
                                ensure_ascii=False,
                            ),
                        }
                        if _coach_stream_preview_enabled():
                            yield {
                                "event": "preview_reset",
                                "data": json.dumps(
                                    {"attempt": attempt},
                                    ensure_ascii=False,
                                ),
                            }
                        current_prompt_dynamic = _build_coach_retry_dynamic_prompt(
                            question=prompt_query,
                            context=fact_sheet_context,
                            focus_section_requirements=focus_section_requirements,
                            previous_response=response_json,
                            failure_reasons=last_failure_reasons,
                        )
                    logger.info(
                        "[Coach] LLM attempt start game_id=%s cache_key=%s attempt=%d/%d",
                        game_evidence.game_id,
                        cache_key,
                        attempt,
                        max_llm_attempts,
                    )

                    attempt_grounding_reasons = list(grounding_reasons)
                    attempt_grounding_warnings = list(grounding_warnings)
                    failure_reasons: List[str] = []
                    response_chunks = []
                    latency_tracker.mark_llm_start()
                    try:
                        llm_event_stream = _iterate_coach_llm_with_keepalive(
                            coach_llm=coach_llm,
                            messages=_build_coach_llm_messages(
                                COACH_PROMPT_V2_STATIC,
                                current_prompt_dynamic,
                            ),
                            max_tokens=effective_max_tokens,
                            heartbeat_seconds=COACH_LLM_STATUS_HEARTBEAT_SECONDS,
                            idle_timeout_seconds=llm_idle_timeout_seconds,
                            first_chunk_timeout_seconds=llm_first_chunk_timeout_seconds,
                            coach_llm_kwargs={
                                "empty_chunk_retry_limit": empty_chunk_retry_limit,
                                "request_timeout_seconds": llm_request_timeout_seconds,
                            },
                        )
                        if llm_total_timeout_seconds is None:
                            async for llm_event in llm_event_stream:
                                if llm_event.get("type") == "status":
                                    status_label = llm_event.get("status")
                                    if status_label:
                                        yield {
                                            "event": "status",
                                            "data": json.dumps(
                                                {"status": str(status_label)},
                                                ensure_ascii=False,
                                            ),
                                        }
                                    else:
                                        yield {
                                            "event": "status",
                                            "data": json.dumps(
                                                {
                                                    "message": llm_event.get("message")
                                                    or "AI 코치가 근거를 정리하는 중입니다..."
                                                },
                                                ensure_ascii=False,
                                            ),
                                        }
                                    continue
                                chunk_text = str(llm_event.get("chunk") or "")
                                response_chunks.append(chunk_text)
                                if _coach_stream_preview_enabled() and chunk_text:
                                    latency_tracker.mark_first_preview()
                                    yield {
                                        "event": "preview_chunk",
                                        "data": json.dumps(
                                            {
                                                "text": chunk_text,
                                                "attempt": attempt,
                                            },
                                            ensure_ascii=False,
                                        ),
                                    }
                        else:
                            async with asyncio.timeout(llm_total_timeout_seconds):
                                async for llm_event in llm_event_stream:
                                    if llm_event.get("type") == "status":
                                        status_label = llm_event.get("status")
                                        if status_label:
                                            yield {
                                                "event": "status",
                                                "data": json.dumps(
                                                    {"status": str(status_label)},
                                                    ensure_ascii=False,
                                                ),
                                            }
                                        else:
                                            yield {
                                                "event": "status",
                                                "data": json.dumps(
                                                    {
                                                        "message": llm_event.get(
                                                            "message"
                                                        )
                                                        or "AI 코치가 근거를 정리하는 중입니다..."
                                                    },
                                                    ensure_ascii=False,
                                                ),
                                            }
                                        continue
                                    chunk_text = str(llm_event.get("chunk") or "")
                                    response_chunks.append(chunk_text)
                                    if _coach_stream_preview_enabled() and chunk_text:
                                        latency_tracker.mark_first_preview()
                                        yield {
                                            "event": "preview_chunk",
                                            "data": json.dumps(
                                                {
                                                    "text": chunk_text,
                                                    "attempt": attempt,
                                                },
                                                ensure_ascii=False,
                                            ),
                                        }
                        latency_tracker.mark_llm_complete()
                    except Exception as llm_exc:  # noqa: BLE001
                        latency_tracker.mark_llm_complete()
                        logger.warning(
                            "[Coach] LLM failed on attempt=%d cache_key=%s elapsed_sec=%.2f error_type=%s",
                            attempt,
                            cache_key,
                            perf_counter() - attempt_started,
                            type(llm_exc).__name__,
                        )
                        llm_error_code = _cache_error_code_from_exception(llm_exc)
                        if llm_error_code != COACH_INTERNAL_ERROR_CODE:
                            failure_reasons.append(llm_error_code)
                        else:
                            failure_reasons.append("coach_llm_request_failed")
                        last_failure_reasons = list(dict.fromkeys(failure_reasons))
                        runtime_grounding_reasons = _normalize_grounding_reasons(
                            attempt_grounding_reasons
                        )
                        runtime_grounding_warnings = _merge_grounding_warnings(
                            attempt_grounding_warnings,
                            runtime_grounding_reasons,
                        )
                        response_json = ""
                        continue

                    full_response = "".join(response_chunks)
                    full_response = _remove_duplicate_json_start(full_response)
                    response_json = full_response

                    parsed_response, parse_error, parse_meta = (
                        parse_coach_response_with_meta(full_response)
                    )

                    if not parsed_response:
                        parse_error_code = _cache_error_code_from_parse_meta(parse_meta)
                        logger.warning(
                            "[Coach] Parse failed on attempt=%d cache_key=%s "
                            "elapsed_sec=%.2f error_code=%s",
                            attempt,
                            cache_key,
                            perf_counter() - attempt_started,
                            parse_error_code,
                        )
                        if parse_error_code != COACH_INTERNAL_ERROR_CODE:
                            failure_reasons.append(parse_error_code)
                        failure_reasons.append("llm_parse_failed")
                    else:
                        candidate_payload = parsed_response.model_dump()
                        candidate_payload = _sanitize_response_placeholders(
                            candidate_payload,
                            used_evidence=used_evidence,
                        )
                        candidate_payload = _normalize_response_team_display(
                            candidate_payload,
                            evidence=game_evidence,
                        )
                        candidate_payload = _soften_scheduled_partial_tone(
                            candidate_payload,
                            game_status_bucket=game_evidence.game_status_bucket,
                            grounding_reasons=attempt_grounding_reasons,
                        )
                        candidate_payload = _normalize_response_markdown_layout(
                            candidate_payload
                        )
                        candidate_payload = _cleanup_response_language_quality(
                            candidate_payload
                        )
                        candidate_payload = _polish_scheduled_partial_response(
                            candidate_payload,
                            game_status_bucket=game_evidence.game_status_bucket,
                            grounding_reasons=attempt_grounding_reasons,
                        )
                        candidate_payload = (
                            _sanitize_scheduled_unconfirmed_lineup_entities(
                                candidate_payload,
                                evidence=game_evidence,
                                grounding_reasons=attempt_grounding_reasons,
                                tool_results=tool_results,
                                resolved_focus=resolved_focus,
                            )
                        )
                        candidate_payload = _enforce_completed_result_anchor(
                            candidate_payload,
                            evidence=game_evidence,
                            tool_results=tool_results,
                            resolved_focus=resolved_focus,
                        )
                        disallowed_entities = _find_disallowed_entities(
                            candidate_payload, allowed_names
                        )
                        if disallowed_entities:
                            sanitized_payload = _sanitize_response_disallowed_entities(
                                candidate_payload,
                                disallowed_entities,
                            )
                            sanitized_payload = _cleanup_response_language_quality(
                                _normalize_response_team_display(
                                    sanitized_payload,
                                    evidence=game_evidence,
                                )
                            )
                            sanitized_payload = _polish_scheduled_partial_response(
                                sanitized_payload,
                                game_status_bucket=game_evidence.game_status_bucket,
                                grounding_reasons=attempt_grounding_reasons,
                            )
                            sanitized_payload = (
                                _sanitize_scheduled_unconfirmed_lineup_entities(
                                    sanitized_payload,
                                    evidence=game_evidence,
                                    grounding_reasons=attempt_grounding_reasons,
                                    tool_results=tool_results,
                                    resolved_focus=resolved_focus,
                                )
                            )
                            sanitized_payload = _enforce_completed_result_anchor(
                                sanitized_payload,
                                evidence=game_evidence,
                                tool_results=tool_results,
                                resolved_focus=resolved_focus,
                            )
                            remaining_entities = _find_disallowed_entities(
                                sanitized_payload,
                                allowed_names,
                            )
                            if not remaining_entities:
                                candidate_payload = sanitized_payload
                                attempt_grounding_reasons.append(
                                    "unsupported_entity_name_sanitized"
                                )
                                logger.info(
                                    "[Coach] Sanitized disallowed entities cache_key=%s attempt=%d tokens=%s",
                                    cache_key,
                                    attempt,
                                    disallowed_entities[:4],
                                )
                            else:
                                logger.warning(
                                    "[Coach] Grounding failed due to disallowed entity cache_key=%s attempt=%d tokens=%s",
                                    cache_key,
                                    attempt,
                                    remaining_entities[:4],
                                )
                                attempt_grounding_reasons.append(
                                    "unsupported_entity_name"
                                )
                                failure_reasons.append("unsupported_entity_name")

                        if not failure_reasons:
                            latency_tracker.mark_grounding_start()
                            grounding_validation = validate_response_against_fact_sheet(
                                candidate_payload,
                                fact_sheet,
                            )
                            numeric_sanitized = False
                            if (
                                set(grounding_validation.reasons)
                                == {"unsupported_numeric_claim"}
                                and grounding_validation.unsupported_numeric_tokens
                            ):
                                sanitized_numeric_payload = _sanitize_response_unsupported_numeric_claims(
                                    candidate_payload,
                                    unsupported_tokens=grounding_validation.unsupported_numeric_tokens,
                                )
                                sanitized_numeric_payload = (
                                    _cleanup_response_language_quality(
                                        _normalize_response_team_display(
                                            sanitized_numeric_payload,
                                            evidence=game_evidence,
                                        )
                                    )
                                )
                                sanitized_numeric_payload = _polish_scheduled_partial_response(
                                    sanitized_numeric_payload,
                                    game_status_bucket=game_evidence.game_status_bucket,
                                    grounding_reasons=attempt_grounding_reasons,
                                )
                                sanitized_numeric_payload = (
                                    _sanitize_scheduled_unconfirmed_lineup_entities(
                                        sanitized_numeric_payload,
                                        evidence=game_evidence,
                                        grounding_reasons=attempt_grounding_reasons,
                                        tool_results=tool_results,
                                        resolved_focus=resolved_focus,
                                    )
                                )
                                sanitized_numeric_payload = (
                                    _enforce_completed_result_anchor(
                                        sanitized_numeric_payload,
                                        evidence=game_evidence,
                                        tool_results=tool_results,
                                        resolved_focus=resolved_focus,
                                    )
                                )
                                sanitized_grounding_validation = (
                                    validate_response_against_fact_sheet(
                                        sanitized_numeric_payload,
                                        fact_sheet,
                                    )
                                )
                                if not sanitized_grounding_validation.reasons:
                                    candidate_payload = sanitized_numeric_payload
                                    numeric_sanitized = True
                                    attempt_grounding_reasons.append(
                                        "unsupported_numeric_claim_sanitized"
                                    )
                                    attempt_grounding_warnings.extend(
                                        sanitized_grounding_validation.warnings
                                    )
                                    logger.info(
                                        "[Coach] Sanitized unsupported numeric claims cache_key=%s attempt=%d tokens=%s",
                                        cache_key,
                                        attempt,
                                        grounding_validation.unsupported_numeric_tokens[
                                            :6
                                        ],
                                    )

                            if not numeric_sanitized:
                                attempt_grounding_warnings.extend(
                                    grounding_validation.warnings
                                )
                                attempt_grounding_reasons.extend(
                                    grounding_validation.reasons
                                )

                            if grounding_validation.reasons and not numeric_sanitized:
                                logger.warning(
                                    "[Coach] Grounding failed due to unsupported claim cache_key=%s attempt=%d elapsed_sec=%.2f reasons=%s",
                                    cache_key,
                                    attempt,
                                    perf_counter() - attempt_started,
                                    grounding_validation.reasons,
                                )
                                failure_reasons.extend(
                                    list(grounding_validation.reasons)
                                )
                            else:
                                response_payload = candidate_payload
                                validation_status = "success"
                                generation_mode = "llm_manual"
                                runtime_grounding_reasons = (
                                    _normalize_grounding_reasons(
                                        attempt_grounding_reasons
                                    )
                                )
                                runtime_grounding_warnings = _merge_grounding_warnings(
                                    attempt_grounding_warnings,
                                    runtime_grounding_reasons,
                                )
                                response_json = json.dumps(
                                    response_payload, ensure_ascii=False
                                )
                                logger.info(
                                    "[Coach] LLM attempt success game_id=%s cache_key=%s attempt=%d elapsed_sec=%.2f",
                                    game_evidence.game_id,
                                    cache_key,
                                    attempt,
                                    perf_counter() - attempt_started,
                                )
                                break

                    last_failure_reasons = list(
                        dict.fromkeys(failure_reasons or attempt_grounding_reasons)
                    )
                    runtime_grounding_reasons = _normalize_grounding_reasons(
                        attempt_grounding_reasons + failure_reasons
                    )
                    runtime_grounding_warnings = _merge_grounding_warnings(
                        attempt_grounding_warnings,
                        runtime_grounding_reasons,
                    )
                else:
                    logger.info(
                        "[Coach] Falling back after LLM attempts exhausted game_id=%s cache_key=%s attempts=%d elapsed_sec=%.2f reasons=%s",
                        game_evidence.game_id,
                        cache_key,
                        max_llm_attempts,
                        perf_counter() - total_start,
                        last_failure_reasons,
                    )
                    response_payload = _build_deterministic_coach_response(
                        game_evidence,
                        tool_results,
                        resolved_focus=resolved_focus,
                        grounding_warnings=runtime_grounding_warnings,
                    )
                    response_payload = _postprocess_coach_response_payload(
                        response_payload,
                        evidence=game_evidence,
                        used_evidence=used_evidence,
                        grounding_reasons=runtime_grounding_reasons,
                        grounding_warnings=runtime_grounding_warnings,
                        tool_results=tool_results,
                        resolved_focus=resolved_focus,
                    )
                    # grounding 실패로 fallback 됐으면 grounded 배지는 과신 → 한 단계 강등.
                    data_quality = _downgrade_data_quality_after_failed_grounding(
                        data_quality, last_failure_reasons
                    )

                _ensure_detailed_markdown(
                    response_payload,
                    resolved_focus,
                    grounding_warnings=runtime_grounding_warnings,
                    evidence=game_evidence,
                    tool_results=tool_results,
                )
                _ensure_completed_review_markdown_sections(
                    response_payload,
                    evidence=game_evidence,
                )
                scheduled_guard_reasons = _scheduled_output_guard_reasons(
                    response_payload,
                    game_evidence,
                )
                if scheduled_guard_reasons:
                    logger.warning(
                        "[Coach] Scheduled output guard fallback game_id=%s cache_key=%s reasons=%s",
                        game_evidence.game_id,
                        cache_key,
                        scheduled_guard_reasons,
                    )
                    runtime_grounding_reasons = _normalize_grounding_reasons(
                        runtime_grounding_reasons + ["scheduled_output_guard_fallback"]
                    )
                    runtime_grounding_warnings = _merge_grounding_warnings(
                        runtime_grounding_warnings,
                        runtime_grounding_reasons,
                    )
                    response_payload = _build_deterministic_coach_response(
                        game_evidence,
                        tool_results,
                        resolved_focus=resolved_focus,
                        grounding_warnings=runtime_grounding_warnings,
                    )
                    response_payload = _postprocess_coach_response_payload(
                        response_payload,
                        evidence=game_evidence,
                        used_evidence=used_evidence,
                        grounding_reasons=runtime_grounding_reasons,
                        grounding_warnings=runtime_grounding_warnings,
                        tool_results=tool_results,
                        resolved_focus=resolved_focus,
                    )
                    generation_mode = "evidence_fallback"
                    _ensure_detailed_markdown(
                        response_payload,
                        resolved_focus,
                        grounding_warnings=runtime_grounding_warnings,
                        evidence=game_evidence,
                        tool_results=tool_results,
                    )
                    _ensure_completed_review_markdown_sections(
                        response_payload,
                        evidence=game_evidence,
                    )
                response_payload = _attach_response_analysis_type(
                    response_payload,
                    analysis_type,
                )
                response_json = json.dumps(response_payload, ensure_ascii=False)
                missing_focus_sections = _find_missing_focus_sections(
                    _with_focus_status_context(
                        response_payload,
                        game_evidence.game_status_bucket,
                    ),
                    response_focus_targets,
                )
                if missing_focus_sections:
                    logger.warning(
                        "[Coach] Missing focus sections detected focus=%s missing=%s cache_key=%s",
                        resolved_focus,
                        missing_focus_sections,
                        cache_key,
                    )

                meta_defaults = _build_meta_payload_defaults(
                    generation_mode=generation_mode,
                    data_quality=data_quality,
                    used_evidence=used_evidence,
                    **cache_contract_meta,
                    game_status_bucket=game_evidence.game_status_bucket,
                    grounding_warnings=runtime_grounding_warnings,
                    grounding_reasons=runtime_grounding_reasons,
                    supported_fact_count=fact_sheet.supported_fact_count,
                    dependency_degraded=dependency_degraded,
                    attempt_count=cache_attempt_count,
                    cache_row_missing=cache_state == "ROW_RECREATED",
                    recovered_from_missing_row=cache_state == "ROW_RECREATED",
                    lease_lost=lease_lost_event.is_set(),
                )
                # 사전 승률: SCHEDULED 예측은 LLM/결정론 fallback 모두 meta 에 승률을 채운다.
                _attach_scheduled_win_probability(
                    meta_defaults,
                    game_status_bucket=game_evidence.game_status_bucket,
                    tool_results=tool_results,
                    response_payload=response_payload,
                )
                finalize_result = await _store_completed_cache(
                    pool=pool,
                    cache_key=cache_key,
                    lease_owner=cache_lease_owner,
                    team_id=home_team_canonical,
                    year=year,
                    prompt_version=COACH_CACHE_PROMPT_VERSION,
                    model_name=coach_model_name,
                    response_payload=response_payload,
                    meta_defaults=meta_defaults,
                )
                finalize_outcome = str(finalize_result.get("outcome") or "")
                if finalize_outcome == "inserted_missing_row":
                    meta_defaults["cache_row_missing"] = True
                    meta_defaults["recovered_from_missing_row"] = True
                elif finalize_outcome == "finalize_conflict":
                    waiting_payload = _cache_status_response(
                        headline=f"{home_name} 분석이 진행 중입니다",
                        coach_note="다른 작업이 캐시 반영을 이어받아 현재 요청은 결과 저장을 중단했습니다. 잠시 후 다시 시도해주세요.",
                        detail=(
                            "## 캐시 준비 중\n\n"
                            "분석 결과 저장 시 충돌이 발생해 현재 요청은 캐시 반영을 중단했습니다."
                        ),
                    )
                    waiting_meta_defaults = _build_meta_payload_defaults(
                        generation_mode=generation_mode,
                        data_quality=data_quality,
                        used_evidence=used_evidence,
                        **cache_contract_meta,
                        game_status_bucket=game_evidence.game_status_bucket,
                        grounding_warnings=runtime_grounding_warnings,
                        grounding_reasons=runtime_grounding_reasons,
                        supported_fact_count=fact_sheet.supported_fact_count,
                        dependency_degraded=dependency_degraded,
                        attempt_count=cache_attempt_count,
                        cache_finalize_conflict=True,
                        lease_lost=lease_lost_event.is_set(),
                    )
                    yield {
                        "event": "status",
                        "data": json.dumps(
                            {
                                "message": "기존 분석 작업 상태를 다시 확인하는 중입니다..."
                            },
                            ensure_ascii=False,
                        ),
                    }
                    yield {
                        "event": "message",
                        "data": json.dumps(
                            {"delta": json.dumps(waiting_payload, ensure_ascii=False)},
                            ensure_ascii=False,
                        ),
                    }
                    yield {
                        "event": "meta",
                        "data": json.dumps(
                            _build_stream_meta(
                                {
                                    "validation_status": "fallback",
                                    "verified": True,
                                    "fast_path": True,
                                    "cached": False,
                                    "cache_state": "PENDING_WAIT",
                                    "in_progress": True,
                                    **waiting_meta_defaults,
                                }
                            ),
                            ensure_ascii=False,
                        ),
                    }
                    yield {"event": "done", "data": "[DONE]"}
                    return

                meta_payload = _build_stream_meta(
                    {
                        "verified": True,
                        "fast_path": True,
                        "validation_status": validation_status,
                        "cache_state": "COMPLETED",
                        "in_progress": False,
                        "focus_section_missing": bool(missing_focus_sections),
                        "missing_focus_sections": missing_focus_sections,
                        "structured_response": response_payload,
                        **meta_defaults,
                    }
                )
                logger.info(
                    "[Coach] Request completed game_id=%s cache_key=%s validation_status=%s generation_mode=%s cache_state=%s elapsed_sec=%.2f grounding_reasons=%s",
                    game_evidence.game_id,
                    cache_key,
                    validation_status,
                    generation_mode,
                    meta_payload.get("cache_state"),
                    perf_counter() - total_start,
                    runtime_grounding_reasons,
                )
                latency_tracker.mark_grounding_complete()
                _emit_coach_latency_summary(
                    logger,
                    tracker=latency_tracker,
                    cache_key=cache_key,
                    game_id=game_evidence.game_id,
                    cache_state=meta_payload.get("cache_state"),
                    request_mode=request_mode,
                    game_status_bucket=game_evidence.game_status_bucket,
                    generation_mode=generation_mode,
                    fast_path=_is_manual_recent_form_fast_path_eligible(
                        request_mode, resolved_focus
                    ),
                    preview_enabled=_coach_stream_preview_enabled(),
                    cache_enabled=_coach_prompt_cache_enabled(),
                )

                yield {
                    "event": "message",
                    "data": json.dumps({"delta": response_json}, ensure_ascii=False),
                }
                yield {
                    "event": "meta",
                    "data": json.dumps(meta_payload, ensure_ascii=False),
                }

                yield {"event": "done", "data": "[DONE]"}
            except asyncio.CancelledError:
                logger.warning(
                    "[Coach Streaming Cancelled] game_id=%s resolved_cache_key=%s expected_cache_key=%s prompt_version=%s "
                    "starter_signature=%s lineup_signature=%s attempt_count=%s gate=cancelled",
                    game_evidence.game_id,
                    cache_key,
                    expected_cache_key,
                    COACH_CACHE_PROMPT_VERSION,
                    starter_signature,
                    lineup_signature,
                    cache_attempt_count,
                )
                try:
                    cancelled_store_result = await _store_failed_cache(
                        pool=get_connection_pool(),
                        cache_key=cache_key,
                        lease_owner=cache_lease_owner,
                        team_id=home_team_canonical,
                        year=year,
                        prompt_version=COACH_CACHE_PROMPT_VERSION,
                        model_name=coach_model_name,
                        attempt_count=cache_attempt_count,
                        error_code=COACH_STREAM_CANCELLED_ERROR_CODE,
                        error_message="client_stream_cancelled",
                    )
                    if (
                        str(cancelled_store_result.get("outcome") or "")
                        == "inserted_missing_row"
                    ):
                        logger.info(
                            "[Coach] Cancelled stream restored missing cache row for %s",
                            cache_key,
                        )
                except Exception as cancel_exc:  # noqa: BLE001
                    logger.warning(
                        "[Coach] Failed to persist cancelled stream state for %s (error_type=%s)",
                        cache_key,
                        type(cancel_exc).__name__,
                    )
                raise
            except Exception as e:
                logger.error(
                    "[Coach Streaming Error] game_id=%s resolved_cache_key=%s expected_cache_key=%s prompt_version=%s "
                    "starter_signature=%s lineup_signature=%s attempt_count=%s gate=exception error_type=%s",
                    game_evidence.game_id,
                    cache_key,
                    expected_cache_key,
                    COACH_CACHE_PROMPT_VERSION,
                    starter_signature,
                    lineup_signature,
                    cache_attempt_count,
                    type(e).__name__,
                )
                masked_error_code = _cache_error_code_from_exception(e)
                retryable_failure = _is_retryable_cache_error_code(masked_error_code)
                try:
                    fallback_pool = get_connection_pool()
                    failed_store_result = await _store_failed_cache(
                        pool=fallback_pool,
                        cache_key=cache_key,
                        lease_owner=cache_lease_owner,
                        team_id=home_team_canonical,
                        year=year,
                        prompt_version=COACH_CACHE_PROMPT_VERSION,
                        model_name=coach_model_name,
                        attempt_count=cache_attempt_count,
                        error_code=masked_error_code,
                        error_message=str(e),
                    )
                except:  # noqa: BLE001
                    failed_store_result = {"outcome": "finalize_conflict"}
                    pass
                failure_cache_state = _emit_coach_failure_outcome(
                    logger,
                    tracker=latency_tracker,
                    cache_key=cache_key,
                    game_id=game_evidence.game_id,
                    request_mode=request_mode,
                    game_status_bucket=game_evidence.game_status_bucket,
                    retryable_failure=retryable_failure,
                    preview_enabled=_coach_stream_preview_enabled(),
                    cache_enabled=_coach_prompt_cache_enabled(),
                    fast_path=False,
                )
                failure_meta_defaults = _build_meta_payload_defaults(
                    generation_mode="evidence_fallback",
                    data_quality=_determine_data_quality(
                        game_evidence,
                        analysis_type=analysis_type,
                    ),
                    used_evidence=game_evidence.used_evidence,
                    **cache_contract_meta,
                    game_status_bucket=game_evidence.game_status_bucket,
                    grounding_warnings=_merge_grounding_warnings(
                        [],
                        evidence_assessment.root_causes,
                    ),
                    grounding_reasons=evidence_assessment.root_causes,
                    supported_fact_count=0,
                    cache_error_code=masked_error_code,
                    retryable_failure=retryable_failure,
                    attempt_count=cache_attempt_count,
                    cache_row_missing=(
                        str(failed_store_result.get("outcome") or "")
                        == "inserted_missing_row"
                    ),
                    recovered_from_missing_row=(
                        str(failed_store_result.get("outcome") or "")
                        == "inserted_missing_row"
                    ),
                    cache_finalize_conflict=(
                        str(failed_store_result.get("outcome") or "")
                        == "finalize_conflict"
                    ),
                    lease_lost=lease_lost_event.is_set(),
                )

                yield {
                    "event": "meta",
                    "data": json.dumps(
                        _build_stream_meta(
                            {
                                "validation_status": "fallback",
                                "fast_path": True,
                                "cached": False,
                                "cache_state": failure_cache_state,
                                "in_progress": False,
                                "focus_section_missing": False,
                                "missing_focus_sections": [],
                                **failure_meta_defaults,
                            }
                        ),
                        ensure_ascii=False,
                    ),
                }
                yield {
                    "event": "error",
                    "data": json.dumps(
                        _coach_public_error_payload(
                            masked_error_code,
                            retryable=retryable_failure,
                        ),
                        ensure_ascii=False,
                    ),
                }
                yield {"event": "done", "data": "[DONE]"}
            finally:
                await _cancel_heartbeat_task(heartbeat_task)

        return versioned_event_source(
            event_generator(),
            endpoint="coach",
            version=event_version,
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
            ping=sse_ping_seconds,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "[Coach Router] Error after %.2fs (error_type=%s)",
            perf_counter() - route_prepare_started,
            type(e).__name__,
        )
        raise HTTPException(status_code=500, detail=COACH_INTERNAL_ERROR_CODE)


# ============================================================
# Legacy endpoint (기존 방식 호환용, 기본 동작 유지)
# ============================================================


@router.post("/analyze-legacy", deprecated=True)
async def analyze_team_legacy(
    payload: AnalyzeRequest,
    agent: BaseballStatisticsAgent = Depends(get_agent),
    __: None = Depends(rate_limit_coach_dependency),
    _: None = Depends(require_ai_internal_token),
):
    """
    기존 방식의 Coach 분석 (전체 에이전트 파이프라인 사용).
    Fast Path에 문제가 있을 경우 대안으로 사용.
    deprecate: COACH_ANALYZE_LEGACY_ENABLED=0 으로 비활성화 가능.
    """
    from sse_starlette.sse import EventSourceResponse

    try:
        if not _read_flag_env("COACH_ANALYZE_LEGACY_ENABLED", "1"):
            logger.warning(
                "[Coach Router] analyze-legacy is disabled. Use /ai/coach/analyze instead."
            )
            raise HTTPException(
                status_code=410,
                detail="analyze-legacy is deprecated. Use /ai/coach/analyze.",
            )

        primary_team_id = payload.home_team_id or payload.team_id
        if not primary_team_id:
            raise HTTPException(
                status_code=400, detail="home_team_id 또는 team_id가 필요합니다."
            )
        if (
            payload.request_mode == COACH_REQUEST_MODE_AUTO
            and payload.question_override
        ):
            raise HTTPException(
                status_code=400,
                detail="auto_brief 요청에서는 question_override를 사용할 수 없습니다.",
            )

        team_name = agent._convert_team_id_to_name(primary_team_id)
        resolved_focus = normalize_focus(payload.focus)

        if payload.question_override:
            query = payload.question_override
        else:
            query = _build_coach_query(team_name, resolved_focus)

        logger.warning(
            "[Coach Router Legacy] Deprecated endpoint used. home_team_id=%s request_mode=%s",
            primary_team_id,
            payload.request_mode,
        )
        logger.info(f"[Coach Router Legacy] Analyzing for {team_name}")
        sse_ping_seconds = max(1, int(get_settings().chat_sse_ping_seconds))

        context_data = {
            "persona": "coach",
            "team_id": primary_team_id,
            "legacy_endpoint": True,
        }

        async def event_generator():
            try:
                async for event in agent.process_query_stream(
                    query, context=context_data
                ):
                    if event["type"] == "status":
                        yield {
                            "event": "status",
                            "data": json.dumps(
                                {"message": event["message"]}, ensure_ascii=False
                            ),
                        }
                    elif event["type"] == "tool_start":
                        yield {
                            "event": "tool_start",
                            "data": json.dumps(
                                {"tool": event["tool"]}, ensure_ascii=False
                            ),
                        }
                    elif event["type"] == "tool_result":
                        yield {
                            "event": "tool_result",
                            "data": json.dumps(
                                {
                                    "tool": event["tool"],
                                    "success": event["success"],
                                    "message": event["message"],
                                },
                                ensure_ascii=False,
                            ),
                        }
                    elif event["type"] == "answer_chunk":
                        yield {
                            "event": "message",
                            "data": json.dumps(
                                {"delta": event["content"]}, ensure_ascii=False
                            ),
                        }
                    elif event["type"] == "metadata":
                        meta_payload = {
                            "tool_calls": [
                                tc.to_dict() for tc in event["data"]["tool_calls"]
                            ],
                            "verified": event["data"]["verified"],
                            "data_sources": event["data"]["data_sources"],
                        }
                        yield {
                            "event": "meta",
                            "data": json.dumps(meta_payload, ensure_ascii=False),
                        }

                yield {"event": "done", "data": "[DONE]"}
            except Exception as e:
                logger.error(
                    "[Coach Legacy Streaming Error] error_type=%s",
                    type(e).__name__,
                )
                yield {
                    "event": "error",
                    "data": json.dumps(
                        _coach_public_error_payload(),
                        ensure_ascii=False,
                    ),
                }
                yield {"event": "done", "data": "[DONE]"}

        return EventSourceResponse(
            event_generator(),
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-Legacy-Endpoint": "analyze-legacy",
                "X-Deprecation": "true",
            },
            ping=sse_ping_seconds,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error("[Coach Router Legacy] Error (error_type=%s)", type(e).__name__)
        raise HTTPException(status_code=500, detail=COACH_INTERNAL_ERROR_CODE)
