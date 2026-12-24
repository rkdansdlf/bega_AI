"""Background auto-brief cache generation, singleflight wait/claim, and LLM stream keepalive orchestration."""

from __future__ import annotations

import logging
import asyncio
import os
from psycopg_pool import AsyncConnectionPool
from time import perf_counter
from typing import (
    Any,
    AsyncIterator,
    Coroutine,
    Dict,
    List,
    Optional,
    Sequence,
    Set,
)

from ..core.coach_cache_contract import COACH_CACHE_PROMPT_VERSION
from .cache import (
    COACH_CACHE_LEASE_STALE_SECONDS,
    COACH_LLM_TIMEOUT_ERROR_CODE,
    COACH_OCI_MAPPING_DEGRADED_ERROR_CODE,
    COACH_REQUEST_MODE_MANUAL,
    _attach_response_analysis_type,
    _claim_cache_generation as _cache_claim_cache_generation,
    _heartbeat_cache_lease as _cache_heartbeat_cache_lease,
    _is_pending_cache_stale,
    _normalize_attempt_count,
)
from .deterministic import _build_deterministic_coach_response
from .deterministic_analysis import _calculate_pre_game_win_probability
from .evidence_assessment import (
    COACH_ANALYSIS_TYPE_PREVIEW,
    COACH_ANALYSIS_TYPE_REVIEW,
    COACH_META_DATA_QUALITIES,
    _determine_data_quality,
    _normalize_analysis_type,
    _normalize_game_status_bucket,
)
from .fact_sheet import (
    _build_coach_fact_sheet,
    _generation_mode_for_analysis_type,
    _merge_grounding_warnings,
    _normalize_grounding_reasons,
)
from .response_postprocessor import (
    _ensure_completed_review_markdown_sections,
    _ensure_detailed_markdown,
    _postprocess_coach_response_payload,
    _sanitize_matchup_result_for_evidence,
)
from .response_sanitizer import _collect_allowed_entity_names

logger = logging.getLogger(__name__)


def _coach_router() -> Any:
    from ..routers import coach as _coach

    return _coach


PENDING_WAIT_TIMEOUT_SECONDS = 45


PENDING_WAIT_POLL_MS = 1000


COACH_AUTO_BRIEF_BACKGROUND_MAX_TASKS = max(
    1,
    int(os.getenv("COACH_AUTO_BRIEF_BACKGROUND_MAX_TASKS", "5")),
)


COACH_AUTO_BRIEF_BACKGROUND_TIMEOUT_SECONDS = max(
    1.0,
    float(os.getenv("COACH_AUTO_BRIEF_BACKGROUND_TIMEOUT_SECONDS", "120")),
)


_AUTO_BRIEF_BACKGROUND_TASKS: Set[asyncio.Task[None]] = set()


COACH_REQUEST_MODE_AUTO = "auto_brief"


COACH_META_GENERATION_MODES = {
    "deterministic_auto",
    "deterministic_review",
    "deterministic_preview",
    "llm_manual",
    "evidence_fallback",
}


def _build_meta_payload_defaults(
    *,
    generation_mode: str,
    data_quality: str,
    used_evidence: List[str],
    cache_key: Optional[str] = None,
    resolved_cache_key: Optional[str] = None,
    expected_cache_key: Optional[str] = None,
    prompt_version: Optional[str] = None,
    starter_signature: Optional[str] = None,
    lineup_signature: Optional[str] = None,
    cache_key_mismatch: bool = False,
    analysis_type: Optional[str] = None,
    game_status_bucket: Optional[str] = None,
    grounding_warnings: Optional[List[str]] = None,
    grounding_reasons: Optional[List[str]] = None,
    supported_fact_count: int = 0,
    cache_error_code: Optional[str] = None,
    retryable_failure: bool = False,
    dependency_degraded: bool = False,
    attempt_count: int = 0,
    cache_row_missing: bool = False,
    recovered_from_missing_row: bool = False,
    cache_finalize_conflict: bool = False,
    lease_lost: bool = False,
) -> Dict[str, Any]:
    safe_generation_mode = (
        generation_mode
        if generation_mode in COACH_META_GENERATION_MODES
        else "evidence_fallback"
    )
    safe_data_quality = (
        data_quality if data_quality in COACH_META_DATA_QUALITIES else "partial"
    )
    return {
        "generation_mode": safe_generation_mode,
        "data_quality": safe_data_quality,
        "cache_key": str(cache_key or resolved_cache_key or "").strip() or None,
        "resolved_cache_key": (
            str(resolved_cache_key or cache_key or "").strip() or None
        ),
        "expected_cache_key": str(expected_cache_key or "").strip() or None,
        "prompt_version": str(prompt_version or "").strip() or None,
        "starter_signature": str(starter_signature or "").strip() or None,
        "lineup_signature": str(lineup_signature or "").strip() or None,
        "cache_key_mismatch": bool(cache_key_mismatch),
        "analysis_type": (
            _normalize_analysis_type(analysis_type)
            or (
                COACH_ANALYSIS_TYPE_REVIEW
                if _normalize_game_status_bucket(game_status_bucket) == "COMPLETED"
                else COACH_ANALYSIS_TYPE_PREVIEW
            )
        ),
        "game_status_bucket": _normalize_game_status_bucket(game_status_bucket),
        "used_evidence": list(used_evidence),
        "grounding_warnings": list(grounding_warnings or []),
        "grounding_reasons": _normalize_grounding_reasons(
            list(grounding_reasons or [])
        ),
        "supported_fact_count": max(0, int(supported_fact_count)),
        "cache_error_code": str(cache_error_code or "").strip() or None,
        "retryable_failure": bool(retryable_failure),
        "dependency_degraded": bool(dependency_degraded),
        "attempt_count": _normalize_attempt_count(attempt_count),
        "cache_row_missing": bool(cache_row_missing),
        "recovered_from_missing_row": bool(recovered_from_missing_row),
        "cache_finalize_conflict": bool(cache_finalize_conflict),
        "lease_lost": bool(lease_lost),
    }


async def _iterate_coach_llm_with_keepalive(
    *,
    coach_llm: Any,
    messages: List[Dict[str, str]],
    max_tokens: int,
    heartbeat_seconds: float,
    idle_timeout_seconds: float,
    first_chunk_timeout_seconds: Optional[float] = None,
    coach_llm_kwargs: Optional[Dict[str, Any]] = None,
) -> AsyncIterator[Dict[str, str]]:
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

    async def _produce_chunks() -> None:
        try:
            async for chunk in coach_llm(
                messages=messages,
                max_tokens=max_tokens,
                **(coach_llm_kwargs or {}),
            ):
                await queue.put(("chunk", chunk))
        except Exception as exc:  # noqa: BLE001
            await queue.put(("error", exc))
        finally:
            await queue.put(("done", None))

    producer_task = asyncio.create_task(_produce_chunks())
    last_model_activity = perf_counter()
    stream_started = perf_counter()
    received_first_chunk = False
    effective_heartbeat_seconds = max(0.1, float(heartbeat_seconds))
    effective_idle_timeout_seconds = max(
        effective_heartbeat_seconds,
        float(idle_timeout_seconds),
    )

    try:
        while True:
            idle_elapsed = perf_counter() - last_model_activity
            remaining_idle = effective_idle_timeout_seconds - idle_elapsed
            if remaining_idle <= 0:
                raise TimeoutError(
                    f"coach_llm_stream_timeout_after_{int(effective_idle_timeout_seconds)}s"
                )

            remaining_first_chunk: Optional[float] = None
            if not received_first_chunk and first_chunk_timeout_seconds is not None:
                remaining_first_chunk = float(first_chunk_timeout_seconds) - (
                    perf_counter() - stream_started
                )
                if remaining_first_chunk <= 0:
                    raise TimeoutError(
                        f"coach_llm_first_chunk_timeout_after_{int(float(first_chunk_timeout_seconds))}s"
                    )

            wait_timeout = min(
                effective_heartbeat_seconds,
                remaining_idle,
                (
                    remaining_first_chunk
                    if remaining_first_chunk is not None
                    else effective_heartbeat_seconds
                ),
            )
            try:
                event_type, payload = await asyncio.wait_for(
                    queue.get(),
                    timeout=wait_timeout,
                )
            except asyncio.TimeoutError:
                yield {
                    "type": "status",
                    "message": "AI 코치가 근거를 정리하는 중입니다...",
                }
                continue

            if event_type == "chunk":
                last_model_activity = perf_counter()
                if not received_first_chunk:
                    received_first_chunk = True
                    yield {"type": "status", "status": "first_chunk_received"}
                yield {"type": "chunk", "chunk": str(payload)}
                continue

            if event_type == "error":
                raise payload

            if event_type == "done":
                return
    finally:
        if not producer_task.done():
            producer_task.cancel()
        try:
            await producer_task
        except asyncio.CancelledError:
            pass


def _should_generate_from_gate(gate: str) -> bool:
    return gate in {"MISS_GENERATE", "PENDING_STALE_TAKEOVER", "ROW_RECREATED"}


async def _wait_for_cache_terminal_state(
    pool: AsyncConnectionPool,
    cache_key: str,
    timeout_seconds: float = PENDING_WAIT_TIMEOUT_SECONDS,
    poll_ms: int = PENDING_WAIT_POLL_MS,
) -> Optional[Dict[str, Any]]:
    _BACKOFF_MULTIPLIER = 2.0
    _MAX_SLEEP_SECONDS = 30.0
    deadline = perf_counter() + timeout_seconds
    sleep_seconds = max(float(poll_ms), 1.0) / 1000.0

    while perf_counter() < deadline:
        await asyncio.sleep(sleep_seconds)
        try:
            async with pool.connection() as conn:
                row = await (
                    await conn.execute(
                        """
                    SELECT status, response_json, error_message, error_code, attempt_count, updated_at,
                           lease_expires_at, last_heartbeat_at
                    FROM coach_analysis_cache
                    WHERE cache_key = %s
                    """,
                        (cache_key,),
                    )
                ).fetchone()
            if not row:
                return {"status": "MISSING_ROW"}
            (
                status,
                cached_json,
                error_message,
                error_code,
                attempt_count,
                updated_at,
                lease_expires_at,
                last_heartbeat_at,
            ) = row
            if status == "COMPLETED" and cached_json:
                return {
                    "status": "COMPLETED",
                    "response_json": cached_json,
                }
            if status == "FAILED":
                return {
                    "status": "FAILED",
                    "error_message": error_message,
                    "error_code": error_code,
                    "attempt_count": _normalize_attempt_count(attempt_count),
                    "updated_at": updated_at,
                }
            if status == "PENDING" and _is_pending_cache_stale(
                updated_at=updated_at,
                last_heartbeat_at=last_heartbeat_at,
                lease_expires_at=lease_expires_at,
                pending_stale_seconds=COACH_CACHE_LEASE_STALE_SECONDS,
            ):
                return {
                    "status": "PENDING_STALE_TAKEOVER",
                }
        except Exception as exc:
            logger.warning(
                "[Coach] Cache wait poll failed for %s (error_type=%s)",
                cache_key,
                type(exc).__name__,
            )
            return None
        sleep_seconds = min(sleep_seconds * _BACKOFF_MULTIPLIER, _MAX_SLEEP_SECONDS)
    return None


def _dependency_degraded_from_tool_payload(payload: Any) -> bool:
    return isinstance(payload, dict) and bool(payload.get("_dependency_degraded"))


def _collect_dependency_degraded(tool_results: Dict[str, Any]) -> bool:
    return any(
        _dependency_degraded_from_tool_payload(tool_results.get(key))
        for key in ("home", "away", "matchup")
    )


def _collect_dependency_degraded_reasons(tool_results: Dict[str, Any]) -> List[str]:
    reasons: List[str] = []
    for key in ("home", "away", "matchup"):
        payload = tool_results.get(key)
        if isinstance(payload, dict):
            reason = str(payload.get("_dependency_degraded_reason") or "").strip()
            if reason:
                reasons.append(reason)
    return list(dict.fromkeys(reasons))


async def _heartbeat_cache_lease(
    *,
    pool: AsyncConnectionPool,
    cache_key: str,
    lease_owner: str,
    lease_lost_event: Optional[asyncio.Event] = None,
) -> None:
    await _cache_heartbeat_cache_lease(
        pool=pool,
        cache_key=cache_key,
        lease_owner=lease_owner,
        lease_lost_event=lease_lost_event,
        interval_seconds=_coach_router().COACH_CACHE_HEARTBEAT_INTERVAL_SECONDS,
    )


async def _claim_cache_generation(
    *,
    pool: AsyncConnectionPool,
    cache_key: str,
    team_id: str,
    year: int,
    prompt_version: str,
    model_name: str,
    lease_owner: str,
    completed_ttl_seconds: Optional[int],
    request_mode: str = COACH_REQUEST_MODE_MANUAL,
    expected_data_quality: Optional[str] = None,
    expected_used_evidence: Optional[Sequence[str]] = None,
    expected_game_status_bucket: Optional[str] = None,
    current_root_causes: Optional[Sequence[str]] = None,
) -> tuple[str, Any, Optional[str], Optional[str], int]:
    return await _cache_claim_cache_generation(
        pool=pool,
        cache_key=cache_key,
        team_id=team_id,
        year=year,
        prompt_version=prompt_version,
        model_name=model_name,
        lease_owner=lease_owner,
        completed_ttl_seconds=completed_ttl_seconds,
        request_mode=request_mode,
        expected_data_quality=expected_data_quality,
        expected_used_evidence=expected_used_evidence,
        expected_game_status_bucket=expected_game_status_bucket,
        current_root_causes=current_root_causes,
        claim_once_fn=_coach_router()._claim_cache_generation_once,
    )


def _schedule_auto_brief_background_task(
    coroutine: Coroutine[Any, Any, None],
) -> asyncio.Task[None]:
    coach = _coach_router()
    background_tasks = coach._AUTO_BRIEF_BACKGROUND_TASKS
    if len(background_tasks) >= coach.COACH_AUTO_BRIEF_BACKGROUND_MAX_TASKS:
        coroutine.close()
        raise TimeoutError("auto_brief_background_capacity_exceeded")

    task = asyncio.create_task(coroutine)
    background_tasks.add(task)
    task.add_done_callback(background_tasks.discard)
    return task


async def _generate_auto_brief_cache_background_unbounded(
    *,
    pool: AsyncConnectionPool,
    cache_key: str,
    lease_owner: str,
    home_team_canonical: str,
    away_team_canonical: str,
    home_name: str,
    away_name: str,
    year: int,
    resolved_focus: List[str],
    game_evidence: Any,
    evidence_assessment: Any,
    analysis_type: str,
    coach_model_name: str,
    cache_attempt_count: int,
) -> None:
    """auto_brief 캐시를 백그라운드에서 결정론적으로 생성합니다.

    MISS_GENERATE 상태에서 SSE 스트림을 블로킹하지 않고 캐시를 생성합니다.
    완료 시 DB에 COMPLETED로 저장되며, 다음 요청은 HIT를 받게 됩니다.
    """
    coach = _coach_router()
    lease_lost_event = asyncio.Event()
    heartbeat_task: Optional[asyncio.Task] = asyncio.create_task(
        coach._heartbeat_cache_lease(
            pool=pool,
            cache_key=cache_key,
            lease_owner=lease_owner,
            lease_lost_event=lease_lost_event,
        )
    )
    try:
        tool_results = await coach._execute_coach_tools_parallel(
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
            include_clutch=coach._should_include_auto_brief_clutch(game_evidence),
        )

        if lease_lost_event.is_set():
            logger.warning(
                "[AutoBriefBG] Lease lost before completion cache_key=%s", cache_key
            )
            return

        if tool_results.get("matchup"):
            tool_results["matchup"] = _sanitize_matchup_result_for_evidence(
                game_evidence, tool_results["matchup"]
            )

        allowed_names = _collect_allowed_entity_names(game_evidence, tool_results)
        used_evidence = list(game_evidence.used_evidence)
        for src_key, label in (
            ("home.summary", "team_summary"),
            ("home.advanced", "team_advanced_metrics"),
            ("home.player_form_signals", "team_player_form_signals"),
            ("home.recent", "team_recent_form"),
            ("matchup", "head_to_head"),
            ("away.summary", "opponent_team_summary"),
            ("away.advanced", "opponent_team_advanced_metrics"),
            ("away.player_form_signals", "opponent_player_form_signals"),
            ("away.recent", "opponent_recent_form"),
        ):
            parts = src_key.split(".")
            obj = tool_results
            for p in parts:
                obj = obj.get(p, {}) if isinstance(obj, dict) else {}
            if isinstance(obj, dict) and obj.get("found"):
                used_evidence.append(label)
        used_evidence = list(dict.fromkeys(used_evidence))

        dependency_degraded = _collect_dependency_degraded(tool_results)
        dependency_degraded_reasons = _collect_dependency_degraded_reasons(tool_results)
        data_quality = _determine_data_quality(
            game_evidence,
            tool_results,
            analysis_type=analysis_type,
        )
        fact_sheet = _build_coach_fact_sheet(
            game_evidence, tool_results, allowed_names, evidence_assessment
        )
        grounding_reasons = list(fact_sheet.reasons)
        grounding_warnings = list(fact_sheet.warnings)
        if dependency_degraded and dependency_degraded_reasons:
            grounding_reasons.append(COACH_OCI_MAPPING_DEGRADED_ERROR_CODE)
            grounding_warnings.append(
                "매핑 조회는 복구 경로로 이어졌습니다: "
                + ", ".join(dependency_degraded_reasons)
            )
        grounding_reasons = _normalize_grounding_reasons(grounding_reasons)
        grounding_warnings = _merge_grounding_warnings(
            grounding_warnings, grounding_reasons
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

        meta_defaults = _build_meta_payload_defaults(
            generation_mode=_generation_mode_for_analysis_type(
                analysis_type=analysis_type,
                request_mode=COACH_REQUEST_MODE_AUTO,
            ),
            data_quality=data_quality,
            used_evidence=used_evidence,
            cache_key=cache_key,
            resolved_cache_key=cache_key,
            expected_cache_key=None,
            prompt_version=COACH_CACHE_PROMPT_VERSION,
            starter_signature=None,
            lineup_signature=None,
            cache_key_mismatch=False,
            analysis_type=analysis_type,
            game_status_bucket=game_evidence.game_status_bucket,
            grounding_warnings=grounding_warnings,
            grounding_reasons=grounding_reasons,
            supported_fact_count=fact_sheet.supported_fact_count,
            dependency_degraded=dependency_degraded,
            attempt_count=cache_attempt_count,
            cache_row_missing=False,
            recovered_from_missing_row=False,
            lease_lost=lease_lost_event.is_set(),
        )
        if game_evidence.game_status_bucket == "SCHEDULED":
            pre_game_prob = _calculate_pre_game_win_probability(tool_results)
            if pre_game_prob is not None:
                meta_defaults["win_probability_home"] = pre_game_prob

        await coach._store_completed_cache(
            pool=pool,
            cache_key=cache_key,
            lease_owner=lease_owner,
            team_id=home_team_canonical,
            year=year,
            prompt_version=COACH_CACHE_PROMPT_VERSION,
            model_name=coach_model_name,
            response_payload=response_payload,
            meta_defaults=meta_defaults,
        )
        logger.info(
            "[AutoBriefBG] Cache stored cache_key=%s home=%s away=%s",
            cache_key,
            home_team_canonical,
            away_team_canonical,
        )
    except Exception as exc:
        failed_data_quality = _determine_data_quality(
            game_evidence,
            analysis_type=analysis_type,
        )
        logger.error(
            "[AutoBriefBG] Generation failed game_id=%s cache_key=%s "
            "cache_state=%s error_code=%s data_quality=%s error_type=%s",
            getattr(game_evidence, "game_id", None),
            cache_key,
            "BACKGROUND_GENERATE",
            "auto_brief_bg_error",
            failed_data_quality,
            type(exc).__name__,
        )
        try:
            await coach._store_failed_cache(
                pool=pool,
                cache_key=cache_key,
                lease_owner=lease_owner,
                team_id=home_team_canonical,
                year=year,
                prompt_version=COACH_CACHE_PROMPT_VERSION,
                model_name=coach_model_name,
                attempt_count=cache_attempt_count,
                error_code="auto_brief_bg_error",
                error_message=str(exc),
            )
        except Exception as store_exc:
            logger.warning(
                "[AutoBriefBG] Failed to store error state cache_key=%s error_type=%s",
                cache_key,
                type(store_exc).__name__,
            )
    finally:
        await coach._cancel_heartbeat_task(heartbeat_task)


async def _generate_auto_brief_cache_background(
    *,
    pool: AsyncConnectionPool,
    cache_key: str,
    lease_owner: str,
    home_team_canonical: str,
    away_team_canonical: str,
    home_name: str,
    away_name: str,
    year: int,
    resolved_focus: List[str],
    game_evidence: Any,
    evidence_assessment: Any,
    analysis_type: str,
    coach_model_name: str,
    cache_attempt_count: int,
) -> None:
    coach = _coach_router()
    timeout_seconds = coach.COACH_AUTO_BRIEF_BACKGROUND_TIMEOUT_SECONDS
    try:
        await asyncio.wait_for(
            coach._generate_auto_brief_cache_background_unbounded(
                pool=pool,
                cache_key=cache_key,
                lease_owner=lease_owner,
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
            ),
            timeout=timeout_seconds,
        )
    except TimeoutError:
        logger.error(
            "[AutoBriefBG] Generation timed out game_id=%s cache_key=%s timeout_seconds=%.1f",
            getattr(game_evidence, "game_id", None),
            cache_key,
            timeout_seconds,
        )
        try:
            await asyncio.wait_for(
                coach._store_failed_cache(
                    pool=pool,
                    cache_key=cache_key,
                    lease_owner=lease_owner,
                    team_id=home_team_canonical,
                    year=year,
                    prompt_version=COACH_CACHE_PROMPT_VERSION,
                    model_name=coach_model_name,
                    attempt_count=cache_attempt_count,
                    error_code=COACH_LLM_TIMEOUT_ERROR_CODE,
                    error_message="auto_brief_background_timeout",
                ),
                timeout=10.0,
            )
        except Exception as store_exc:  # noqa: BLE001
            logger.warning(
                "[AutoBriefBG] Failed to store timeout state cache_key=%s error_type=%s",
                cache_key,
                type(store_exc).__name__,
            )


async def cancel_auto_brief_background_tasks() -> None:
    background_tasks = _coach_router()._AUTO_BRIEF_BACKGROUND_TASKS
    tasks = list(background_tasks)
    for task in tasks:
        task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
    background_tasks.difference_update(tasks)
