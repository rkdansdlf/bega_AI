"""Phase 1-2 parallel tool fetch, fact-sheet assembly, and deterministic short-circuit for AI Coach."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, AsyncIterator, Dict


def _coach_router() -> Any:
    from ..routers import coach as _coach

    return _coach


@dataclass
class CoachDeterministicPhaseContext:
    """Inputs passed from ``analyze_team`` into Phase 1-2 tool & deterministic orchestration."""

    build_stream_meta: Any
    analysis_type: Any
    away_team_canonical: Any
    cache_attempt_count: Any
    cache_contract_meta: Any
    cache_error_code: Any
    cache_key: Any
    cache_lease_owner: Any
    cache_state: Any
    coach_model_name: Any
    evidence_assessment: Any
    game_evidence: Any
    home_name: Any
    home_team_canonical: Any
    is_auto_brief: Any
    latency_tracker: Any
    lease_lost_event: Any
    pool: Any
    request_mode: Any
    resolved_focus: Any
    year: Any


@dataclass
class CoachDeterministicPhaseResult:
    """Mutable outcome populated by ``_stream_coach_deterministic_phase``."""

    completed: bool = True
    allowed_names: Any = None
    data_quality: Any = None
    dependency_degraded: Any = None
    fact_sheet: Any = None
    fact_sheet_context: Any = None
    grounding_reasons: Any = None
    grounding_warnings: Any = None
    llm_focus: Any = None
    response_focus_targets: Any = None
    tool_results: Any = None
    used_evidence: Any = None


async def _stream_coach_deterministic_phase(
    ctx: CoachDeterministicPhaseContext,
    result: CoachDeterministicPhaseResult,
) -> AsyncIterator[Dict[str, str]]:
    coach = _coach_router()
    _build_stream_meta = ctx.build_stream_meta
    analysis_type = ctx.analysis_type
    away_team_canonical = ctx.away_team_canonical
    cache_attempt_count = ctx.cache_attempt_count
    cache_contract_meta = ctx.cache_contract_meta
    cache_error_code = ctx.cache_error_code
    cache_key = ctx.cache_key
    cache_lease_owner = ctx.cache_lease_owner
    cache_state = ctx.cache_state
    coach_model_name = ctx.coach_model_name
    evidence_assessment = ctx.evidence_assessment
    game_evidence = ctx.game_evidence
    home_name = ctx.home_name
    home_team_canonical = ctx.home_team_canonical
    is_auto_brief = ctx.is_auto_brief
    latency_tracker = ctx.latency_tracker
    lease_lost_event = ctx.lease_lost_event
    pool = ctx.pool
    request_mode = ctx.request_mode
    resolved_focus = ctx.resolved_focus
    year = ctx.year
    COACH_CACHE_PROMPT_VERSION = coach.COACH_CACHE_PROMPT_VERSION
    COACH_OCI_MAPPING_DEGRADED_ERROR_CODE = coach.COACH_OCI_MAPPING_DEGRADED_ERROR_CODE
    _attach_response_analysis_type = coach._attach_response_analysis_type
    _attach_scheduled_win_probability = coach._attach_scheduled_win_probability
    _build_coach_fact_sheet = coach._build_coach_fact_sheet
    _build_deterministic_coach_response = coach._build_deterministic_coach_response
    _build_focus_data_warning = coach._build_focus_data_warning
    _build_meta_payload_defaults = coach._build_meta_payload_defaults
    _cache_status_response = coach._cache_status_response
    _coach_prompt_cache_enabled = coach._coach_prompt_cache_enabled
    _coach_stream_preview_enabled = coach._coach_stream_preview_enabled
    _collect_allowed_entity_names = coach._collect_allowed_entity_names
    _collect_dependency_degraded = coach._collect_dependency_degraded
    _collect_dependency_degraded_reasons = coach._collect_dependency_degraded_reasons
    _determine_data_quality = coach._determine_data_quality
    _emit_coach_latency_summary = coach._emit_coach_latency_summary
    _ensure_completed_review_markdown_sections = (
        coach._ensure_completed_review_markdown_sections
    )
    _ensure_detailed_markdown = coach._ensure_detailed_markdown
    _execute_coach_tools_parallel = coach._execute_coach_tools_parallel
    _find_missing_focus_sections = coach._find_missing_focus_sections
    _generation_mode_for_analysis_type = coach._generation_mode_for_analysis_type
    _is_completed_review = coach._is_completed_review
    _is_manual_recent_form_fast_path_eligible = (
        coach._is_manual_recent_form_fast_path_eligible
    )
    _merge_grounding_warnings = coach._merge_grounding_warnings
    _normalize_grounding_reasons = coach._normalize_grounding_reasons
    _postprocess_coach_response_payload = coach._postprocess_coach_response_payload
    _resolve_supported_focuses = coach._resolve_supported_focuses
    _sanitize_matchup_result_for_evidence = coach._sanitize_matchup_result_for_evidence
    _should_short_circuit_to_deterministic_response = (
        coach._should_short_circuit_to_deterministic_response
    )
    _store_completed_cache = coach._store_completed_cache
    _with_focus_status_context = coach._with_focus_status_context
    format_coach_fact_sheet = coach.format_coach_fact_sheet
    logger = coach.logger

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
            None if _is_completed_review(game_evidence) else game_evidence.home_pitcher
        ),
        away_pitcher_name=(
            None if _is_completed_review(game_evidence) else game_evidence.away_pitcher
        ),
    )
    latency_tracker.mark_tool_fetch_complete()
    matchup_scope_sanitized = False
    if tool_results.get("matchup"):
        sanitized_matchup = _sanitize_matchup_result_for_evidence(
            game_evidence,
            tool_results["matchup"],
        )
        matchup_scope_sanitized = sanitized_matchup is not tool_results["matchup"]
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
    allowed_names = _collect_allowed_entity_names(game_evidence, tool_results)
    used_evidence = list(game_evidence.used_evidence)
    if tool_results.get("home", {}).get("summary", {}).get("found"):
        used_evidence.append("team_summary")
    if tool_results.get("home", {}).get("advanced", {}).get("found"):
        used_evidence.append("team_advanced_metrics")
    if tool_results.get("home", {}).get("player_form_signals", {}).get("found"):
        used_evidence.append("team_player_form_signals")
    if tool_results.get("home", {}).get("recent", {}).get("found"):
        used_evidence.append("team_recent_form")
    if tool_results.get("matchup", {}).get("found"):
        used_evidence.append("head_to_head")
    if tool_results.get("away", {}).get("summary", {}).get("found"):
        used_evidence.append("opponent_team_summary")
    if tool_results.get("away", {}).get("advanced", {}).get("found"):
        used_evidence.append("opponent_team_advanced_metrics")
    if tool_results.get("away", {}).get("player_form_signals", {}).get("found"):
        used_evidence.append("opponent_player_form_signals")
    if tool_results.get("away", {}).get("recent", {}).get("found"):
        used_evidence.append("opponent_recent_form")
    if tool_results.get("clutch_moments", {}).get("found"):
        used_evidence.append("game_clutch_moments")
    used_evidence = list(dict.fromkeys(used_evidence))

    dependency_degraded = _collect_dependency_degraded(tool_results)
    dependency_degraded_reasons = _collect_dependency_degraded_reasons(tool_results)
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
            focus for focus in resolved_focus if focus not in supported_focuses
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

        missing_focus_sections = _find_missing_focus_sections(
            _with_focus_status_context(
                response_payload,
                game_evidence.game_status_bucket,
            ),
            response_focus_targets,
        )
        yield {
            "event": "message",
            "data": json.dumps({"delta": response_json}, ensure_ascii=False),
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
                        "focus_section_missing": bool(missing_focus_sections),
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
    result.completed = False
    result.allowed_names = allowed_names
    result.data_quality = data_quality
    result.dependency_degraded = dependency_degraded
    result.fact_sheet = fact_sheet
    result.fact_sheet_context = fact_sheet_context
    result.grounding_reasons = grounding_reasons
    result.grounding_warnings = grounding_warnings
    result.llm_focus = llm_focus
    result.response_focus_targets = response_focus_targets
    result.tool_results = tool_results
    result.used_evidence = used_evidence
