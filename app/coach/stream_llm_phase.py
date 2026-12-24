"""Phase 3 LLM streaming, grounding validation, fallback, and cache finalization for AI Coach."""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
import json
from time import perf_counter
from typing import Any, AsyncIterator, Dict, List


def _coach_router() -> Any:
    from ..routers import coach as _coach

    return _coach


@dataclass
class CoachLlmPhaseContext:
    """Immutable-per-request inputs handed from ``analyze_team`` into Phase 3."""

    build_stream_meta: Any
    allowed_names: Any
    analysis_type: Any
    away_name: Any
    cache_attempt_count: Any
    cache_contract_meta: Any
    cache_key: Any
    cache_lease_owner: Any
    cache_state: Any
    coach_model_name: Any
    data_quality: str
    dependency_degraded: Any
    effective_league_context: Any
    effective_question_override: Any
    fact_sheet: Any
    fact_sheet_context: Any
    game_evidence: Any
    grounding_reasons: Any
    grounding_warnings: Any
    home_name: Any
    home_team_canonical: Any
    is_auto_brief: Any
    latency_tracker: Any
    lease_lost_event: Any
    llm_focus: Any
    pool: Any
    query: Any
    request_mode: Any
    resolved_focus: Any
    response_focus_targets: Any
    tool_results: Any
    total_start: Any
    used_evidence: Any
    year: Any


async def _stream_coach_llm_phase(
    ctx: CoachLlmPhaseContext,
) -> AsyncIterator[Dict[str, str]]:
    coach = _coach_router()
    _build_stream_meta = ctx.build_stream_meta
    allowed_names = ctx.allowed_names
    analysis_type = ctx.analysis_type
    away_name = ctx.away_name
    cache_attempt_count = ctx.cache_attempt_count
    cache_contract_meta = ctx.cache_contract_meta
    cache_key = ctx.cache_key
    cache_lease_owner = ctx.cache_lease_owner
    cache_state = ctx.cache_state
    coach_model_name = ctx.coach_model_name
    data_quality = ctx.data_quality
    dependency_degraded = ctx.dependency_degraded
    effective_league_context = ctx.effective_league_context
    effective_question_override = ctx.effective_question_override
    fact_sheet = ctx.fact_sheet
    fact_sheet_context = ctx.fact_sheet_context
    game_evidence = ctx.game_evidence
    grounding_reasons = ctx.grounding_reasons
    grounding_warnings = ctx.grounding_warnings
    home_name = ctx.home_name
    home_team_canonical = ctx.home_team_canonical
    is_auto_brief = ctx.is_auto_brief
    latency_tracker = ctx.latency_tracker
    lease_lost_event = ctx.lease_lost_event
    llm_focus = ctx.llm_focus
    pool = ctx.pool
    query = ctx.query
    request_mode = ctx.request_mode
    resolved_focus = ctx.resolved_focus
    response_focus_targets = ctx.response_focus_targets
    tool_results = ctx.tool_results
    total_start = ctx.total_start
    used_evidence = ctx.used_evidence
    year = ctx.year
    AI_COACH_DYNAMIC_PROMPT_CHARS = coach.AI_COACH_DYNAMIC_PROMPT_CHARS
    AI_COACH_PAYLOAD_COMPRESSION_TOTAL = coach.AI_COACH_PAYLOAD_COMPRESSION_TOTAL
    COACH_CACHE_PROMPT_VERSION = coach.COACH_CACHE_PROMPT_VERSION
    COACH_INTERNAL_ERROR_CODE = coach.COACH_INTERNAL_ERROR_CODE
    COACH_LLM_STATUS_HEARTBEAT_SECONDS = coach.COACH_LLM_STATUS_HEARTBEAT_SECONDS
    COACH_PROMPT_V2_STATIC = coach.COACH_PROMPT_V2_STATIC
    _attach_response_analysis_type = coach._attach_response_analysis_type
    _attach_scheduled_win_probability = coach._attach_scheduled_win_probability
    _build_coach_dynamic_prompt = coach._build_coach_dynamic_prompt
    _build_coach_llm_messages = coach._build_coach_llm_messages
    _build_coach_query = coach._build_coach_query
    _build_coach_retry_dynamic_prompt = coach._build_coach_retry_dynamic_prompt
    _build_deterministic_coach_response = coach._build_deterministic_coach_response
    _build_focus_section_requirements = coach._build_focus_section_requirements
    _build_meta_payload_defaults = coach._build_meta_payload_defaults
    _cache_error_code_from_exception = coach._cache_error_code_from_exception
    _cache_error_code_from_parse_meta = coach._cache_error_code_from_parse_meta
    _cache_status_response = coach._cache_status_response
    _cleanup_response_language_quality = coach._cleanup_response_language_quality
    _coach_payload_compression_enabled = coach._coach_payload_compression_enabled
    _coach_prompt_cache_enabled = coach._coach_prompt_cache_enabled
    _coach_stream_preview_enabled = coach._coach_stream_preview_enabled
    _downgrade_data_quality_after_failed_grounding = (
        coach._downgrade_data_quality_after_failed_grounding
    )
    _emit_coach_latency_summary = coach._emit_coach_latency_summary
    _enforce_completed_result_anchor = coach._enforce_completed_result_anchor
    _ensure_completed_review_markdown_sections = (
        coach._ensure_completed_review_markdown_sections
    )
    _ensure_detailed_markdown = coach._ensure_detailed_markdown
    _find_disallowed_entities = coach._find_disallowed_entities
    _find_missing_focus_sections = coach._find_missing_focus_sections
    _is_manual_recent_form_fast_path_eligible = (
        coach._is_manual_recent_form_fast_path_eligible
    )
    _iterate_coach_llm_with_keepalive = coach._iterate_coach_llm_with_keepalive
    _merge_grounding_warnings = coach._merge_grounding_warnings
    _normalize_grounding_reasons = coach._normalize_grounding_reasons
    _normalize_response_markdown_layout = coach._normalize_response_markdown_layout
    _normalize_response_team_display = coach._normalize_response_team_display
    _polish_scheduled_partial_response = coach._polish_scheduled_partial_response
    _postprocess_coach_response_payload = coach._postprocess_coach_response_payload
    _remove_duplicate_json_start = coach._remove_duplicate_json_start
    _resolve_coach_empty_chunk_retry_limit = (
        coach._resolve_coach_empty_chunk_retry_limit
    )
    _resolve_coach_llm_attempt_limit = coach._resolve_coach_llm_attempt_limit
    _resolve_coach_llm_first_chunk_timeout_seconds = (
        coach._resolve_coach_llm_first_chunk_timeout_seconds
    )
    _resolve_coach_llm_idle_timeout_seconds = (
        coach._resolve_coach_llm_idle_timeout_seconds
    )
    _resolve_coach_llm_max_tokens = coach._resolve_coach_llm_max_tokens
    _resolve_coach_llm_request_timeout_seconds = (
        coach._resolve_coach_llm_request_timeout_seconds
    )
    _resolve_coach_llm_total_timeout_seconds = (
        coach._resolve_coach_llm_total_timeout_seconds
    )
    _sanitize_response_disallowed_entities = (
        coach._sanitize_response_disallowed_entities
    )
    _sanitize_response_placeholders = coach._sanitize_response_placeholders
    _sanitize_response_unsupported_numeric_claims = (
        coach._sanitize_response_unsupported_numeric_claims
    )
    _sanitize_scheduled_unconfirmed_lineup_entities = (
        coach._sanitize_scheduled_unconfirmed_lineup_entities
    )
    _scheduled_output_guard_reasons = coach._scheduled_output_guard_reasons
    _soften_scheduled_partial_tone = coach._soften_scheduled_partial_tone
    _store_completed_cache = coach._store_completed_cache
    _with_focus_status_context = coach._with_focus_status_context
    get_coach_llm_generator = coach.get_coach_llm_generator
    get_settings = coach.get_settings
    logger = coach.logger
    parse_coach_response_with_meta = coach.parse_coach_response_with_meta
    validate_response_against_fact_sheet = coach.validate_response_against_fact_sheet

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
        _compress_label = "on" if _coach_payload_compression_enabled() else "off"
        logger.info(
            "[CoachPrompt] dynamic_chars=%d context_chars=%d est_tokens=%d compress=%s",
            _dyn_chars,
            _ctx_chars,
            _est_tokens,
            _compress_label,
        )
        AI_COACH_DYNAMIC_PROMPT_CHARS.labels(compress=_compress_label).observe(
            _dyn_chars
        )
        AI_COACH_PAYLOAD_COMPRESSION_TOTAL.labels(enabled=_compress_label).inc()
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
    llm_first_chunk_timeout_seconds = _resolve_coach_llm_first_chunk_timeout_seconds(
        request_mode=request_mode,
        game_status_bucket=game_evidence.game_status_bucket,
        grounding_reasons=grounding_reasons,
    )
    llm_request_timeout_seconds = _resolve_coach_llm_request_timeout_seconds(
        request_mode=request_mode,
        game_status_bucket=game_evidence.game_status_bucket,
        grounding_reasons=grounding_reasons,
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
                    {"message": "AI 코치가 근거를 재검토하며 다시 작성 중..."},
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
                async with contextlib.aclosing(llm_event_stream):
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
                    async with contextlib.aclosing(llm_event_stream):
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

        parsed_response, parse_error, parse_meta = parse_coach_response_with_meta(
            full_response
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
            candidate_payload = _normalize_response_markdown_layout(candidate_payload)
            candidate_payload = _cleanup_response_language_quality(candidate_payload)
            candidate_payload = _polish_scheduled_partial_response(
                candidate_payload,
                game_status_bucket=game_evidence.game_status_bucket,
                grounding_reasons=attempt_grounding_reasons,
            )
            candidate_payload = _sanitize_scheduled_unconfirmed_lineup_entities(
                candidate_payload,
                evidence=game_evidence,
                grounding_reasons=attempt_grounding_reasons,
                tool_results=tool_results,
                resolved_focus=resolved_focus,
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
                sanitized_payload = _sanitize_scheduled_unconfirmed_lineup_entities(
                    sanitized_payload,
                    evidence=game_evidence,
                    grounding_reasons=attempt_grounding_reasons,
                    tool_results=tool_results,
                    resolved_focus=resolved_focus,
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
                    attempt_grounding_reasons.append("unsupported_entity_name")
                    failure_reasons.append("unsupported_entity_name")

            if not failure_reasons:
                latency_tracker.mark_grounding_start()
                grounding_validation = validate_response_against_fact_sheet(
                    candidate_payload,
                    fact_sheet,
                )
                numeric_sanitized = False
                if (
                    set(grounding_validation.reasons) == {"unsupported_numeric_claim"}
                    and grounding_validation.unsupported_numeric_tokens
                ):
                    sanitized_numeric_payload = _sanitize_response_unsupported_numeric_claims(
                        candidate_payload,
                        unsupported_tokens=grounding_validation.unsupported_numeric_tokens,
                    )
                    sanitized_numeric_payload = _cleanup_response_language_quality(
                        _normalize_response_team_display(
                            sanitized_numeric_payload,
                            evidence=game_evidence,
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
                    sanitized_numeric_payload = _enforce_completed_result_anchor(
                        sanitized_numeric_payload,
                        evidence=game_evidence,
                        tool_results=tool_results,
                        resolved_focus=resolved_focus,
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
                            grounding_validation.unsupported_numeric_tokens[:6],
                        )

                if not numeric_sanitized:
                    attempt_grounding_warnings.extend(grounding_validation.warnings)
                    attempt_grounding_reasons.extend(grounding_validation.reasons)

                if grounding_validation.reasons and not numeric_sanitized:
                    logger.warning(
                        "[Coach] Grounding failed due to unsupported claim cache_key=%s attempt=%d elapsed_sec=%.2f reasons=%s",
                        cache_key,
                        attempt,
                        perf_counter() - attempt_started,
                        grounding_validation.reasons,
                    )
                    failure_reasons.extend(list(grounding_validation.reasons))
                else:
                    response_payload = candidate_payload
                    validation_status = "success"
                    generation_mode = "llm_manual"
                    runtime_grounding_reasons = _normalize_grounding_reasons(
                        attempt_grounding_reasons
                    )
                    runtime_grounding_warnings = _merge_grounding_warnings(
                        attempt_grounding_warnings,
                        runtime_grounding_reasons,
                    )
                    response_json = json.dumps(response_payload, ensure_ascii=False)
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
                {"message": "기존 분석 작업 상태를 다시 확인하는 중입니다..."},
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
