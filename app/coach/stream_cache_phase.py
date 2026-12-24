"""Phase 0 cache lookup, singleflight wait, auto-brief background trigger, and lease claim for AI Coach."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, AsyncIterator, Dict, Optional


def _coach_router() -> Any:
    from ..routers import coach as _coach

    return _coach


@dataclass
class CoachCachePhaseContext:
    """Inputs passed from ``analyze_team`` into Phase 0 cache orchestration."""

    build_stream_meta: Any
    analysis_type: Any
    away_name: Any
    away_team_canonical: Any
    cache_attempt_count: Any
    cache_contract_meta: Any
    cache_error_code: Any
    cache_error_message: Any
    cache_key: Any
    cache_lease_owner: Any
    cache_state: Any
    cached_data: Any
    coach_model_name: Any
    evidence_assessment: Any
    expected_cache_key: Any
    focus_signature: Any
    game_evidence: Any
    home_name: Any
    home_team_canonical: Any
    is_auto_brief: Any
    latency_tracker: Any
    lineup_signature: Any
    manual_data_request: Any
    pool: Any
    question_signature: Any
    request_mode: Any
    resolved_focus: Any
    starter_signature: Any
    unavailable_game_status_message: Any
    year: Any


@dataclass
class CoachCachePhaseResult:
    """Mutable outcome populated by ``_stream_coach_cache_phase``."""

    completed: bool = True
    cache_state: str = "MISS_GENERATE"
    cache_attempt_count: int = 1
    cache_error_code: Optional[str] = None


async def _stream_coach_cache_phase(
    ctx: CoachCachePhaseContext,
    result: CoachCachePhaseResult,
) -> AsyncIterator[Dict[str, str]]:
    coach = _coach_router()
    _build_stream_meta = ctx.build_stream_meta
    analysis_type = ctx.analysis_type
    away_name = ctx.away_name
    away_team_canonical = ctx.away_team_canonical
    cache_attempt_count = ctx.cache_attempt_count
    result.cache_attempt_count = cache_attempt_count
    cache_contract_meta = ctx.cache_contract_meta
    cache_error_code = ctx.cache_error_code
    cache_error_message = ctx.cache_error_message
    cache_key = ctx.cache_key
    cache_lease_owner = ctx.cache_lease_owner
    cache_state = ctx.cache_state
    cached_data = ctx.cached_data
    coach_model_name = ctx.coach_model_name
    evidence_assessment = ctx.evidence_assessment
    expected_cache_key = ctx.expected_cache_key
    focus_signature = ctx.focus_signature
    game_evidence = ctx.game_evidence
    home_name = ctx.home_name
    home_team_canonical = ctx.home_team_canonical
    is_auto_brief = ctx.is_auto_brief
    latency_tracker = ctx.latency_tracker
    lineup_signature = ctx.lineup_signature
    manual_data_request = ctx.manual_data_request
    pool = ctx.pool
    question_signature = ctx.question_signature
    request_mode = ctx.request_mode
    resolved_focus = ctx.resolved_focus
    starter_signature = ctx.starter_signature
    unavailable_game_status_message = ctx.unavailable_game_status_message
    year = ctx.year
    COACH_CACHE_PROMPT_VERSION = coach.COACH_CACHE_PROMPT_VERSION
    COACH_CACHE_SCHEMA_VERSION = coach.COACH_CACHE_SCHEMA_VERSION
    MANUAL_BASEBALL_DATA_REQUIRED_MESSAGE = coach.MANUAL_BASEBALL_DATA_REQUIRED_MESSAGE
    PENDING_WAIT_POLL_MS = coach.PENDING_WAIT_POLL_MS
    PENDING_WAIT_TIMEOUT_SECONDS = coach.PENDING_WAIT_TIMEOUT_SECONDS
    _build_meta_payload_defaults = coach._build_meta_payload_defaults
    _cache_error_message_for_user = coach._cache_error_message_for_user
    _cache_status_response = coach._cache_status_response
    _cache_ttl_seconds_for_status_bucket = coach._cache_ttl_seconds_for_status_bucket
    _claim_cache_generation = coach._claim_cache_generation
    _coach_prompt_cache_enabled = coach._coach_prompt_cache_enabled
    _coach_stream_preview_enabled = coach._coach_stream_preview_enabled
    _determine_data_quality = coach._determine_data_quality
    _emit_coach_failure_outcome = coach._emit_coach_failure_outcome
    _extract_cached_payload = coach._extract_cached_payload
    _find_missing_focus_sections = coach._find_missing_focus_sections
    _generate_auto_brief_cache_background = coach._generate_auto_brief_cache_background
    _is_retryable_cache_error_code = coach._is_retryable_cache_error_code
    _merge_cache_contract_meta = coach._merge_cache_contract_meta
    _merge_grounding_warnings = coach._merge_grounding_warnings
    _read_completed_cache_if_fresh = coach._read_completed_cache_if_fresh
    _sanitize_cache_error_code = coach._sanitize_cache_error_code
    _schedule_auto_brief_background_task = coach._schedule_auto_brief_background_task
    _should_generate_from_gate = coach._should_generate_from_gate
    _wait_for_cache_terminal_state = coach._wait_for_cache_terminal_state
    _with_focus_status_context = coach._with_focus_status_context
    logger = coach.logger

    try:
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
                            "grounding_warnings": [unavailable_game_status_message],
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
            result.cache_attempt_count = cache_attempt_count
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
            result.cache_attempt_count = cache_attempt_count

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
                            "focus_section_missing": bool(missing_focus_sections),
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
                    {"delta": json.dumps(bg_pending_payload, ensure_ascii=False)},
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
                    cached_wait_data, cached_wait_meta = _extract_cached_payload(
                        wait_result["response_json"],
                        request_mode=request_mode,
                        analysis_type=analysis_type,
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
                            {"message": "진행 중이던 분석 결과를 불러옵니다..."},
                            ensure_ascii=False,
                        ),
                    }
                    json_str = json.dumps(
                        cached_wait_data, ensure_ascii=False, indent=2
                    )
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
                    result.cache_attempt_count = cache_attempt_count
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
                                {"message": "재생성된 분석 데이터를 불러옵니다..."},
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
                        wait_result and wait_result.get("status") == "MISSING_ROW"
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
                        {"delta": json.dumps(failed_payload, ensure_ascii=False)},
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
        result.completed = False
    finally:
        result.cache_state = cache_state
        result.cache_attempt_count = cache_attempt_count
        result.cache_error_code = cache_error_code
