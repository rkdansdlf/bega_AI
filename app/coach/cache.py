"""Cache gate, lease heartbeat, and persistence helpers for AI Coach.

Extracted from ``app/routers/coach.py`` (PR 5). Re-exported from
``app/routers/coach.py`` so existing callers and tests keep working unchanged.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
import uuid
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import psycopg
from psycopg_pool import AsyncConnectionPool

from ..core.coach_grounding import response_is_semantically_empty
from ..core.coach_validator import CoachResponse
from .evidence_assessment import (
    COACH_DATA_QUALITY_RANK,
    COACH_EVIDENCE_ROOT_CAUSE_ORDER,
    _normalize_analysis_type,
    _normalize_game_status_bucket,
)

logger = logging.getLogger(__name__)

PENDING_STALE_SECONDS = 90
FAILED_RETRY_AFTER_SECONDS = 30
COACH_CACHE_HEARTBEAT_INTERVAL_SECONDS = 5
COACH_CACHE_LEASE_STALE_SECONDS = 90
COACH_CACHE_MAX_RETRYABLE_ATTEMPTS = 3
COACH_CACHE_CLAIM_DB_ATTEMPTS = 2
LIVE_CACHE_TTL_SECONDS = 60
VOLATILE_CACHE_TTL_SECONDS = 300
COMPLETED_CACHE_TTL_SECONDS = 86400
COACH_REQUEST_MODE_MANUAL = "manual_detail"
COACH_INTERNAL_ERROR_CODE = "coach_internal_error"
COACH_TOOL_FETCH_FAILED_CODE = "coach_tool_fetch_failed"
COACH_DATA_INSUFFICIENT_CODE = "coach_data_insufficient"
COACH_VALIDATION_FAILED_CODE = "coach_response_validation_failed"
COACH_EMPTY_RESPONSE_ERROR_CODE = "empty_response"
COACH_NO_JSON_FOUND_ERROR_CODE = "no_json_found"
COACH_JSON_DECODE_ERROR_CODE = "json_decode_error"
COACH_STREAM_CANCELLED_ERROR_CODE = "stream_cancelled"
COACH_LLM_TIMEOUT_ERROR_CODE = "coach_llm_timeout"
COACH_OCI_MAPPING_DEGRADED_ERROR_CODE = "oci_mapping_degraded"
COACH_UNSUPPORTED_ENTITY_ERROR_CODE = "unsupported_entity_name"
COACH_UNSUPPORTED_CLAIM_ERROR_CODE = "grounding_validation_failed"
COACH_NON_RETRYABLE_ERROR_CODE = "non_retryable_internal_error"
COACH_ERROR_CODE_WHITESPACE = (
    " \t\n\r\v\f\x1c\x1d\x1e\x1f\x85\xa0\u1680"
    + "".join(chr(code) for code in range(0x2000, 0x200B))
    + "\u2028\u2029\u202f\u205f\u3000"
)
COACH_CACHE_ERROR_MESSAGES: Dict[str, str] = {
    COACH_INTERNAL_ERROR_CODE: "분석 시스템 내부 오류로 캐시를 생성하지 못했습니다.",
    COACH_TOOL_FETCH_FAILED_CODE: "분석에 필요한 팀 데이터를 조회하지 못했습니다.",
    COACH_DATA_INSUFFICIENT_CODE: "분석에 필요한 데이터가 충분하지 않습니다.",
    COACH_VALIDATION_FAILED_CODE: "분석 응답 검증에 실패해 결과를 저장하지 못했습니다.",
    COACH_EMPTY_RESPONSE_ERROR_CODE: "LLM 응답이 비어 자동 복구 대기 중입니다.",
    COACH_NO_JSON_FOUND_ERROR_CODE: "LLM 응답에서 JSON을 추출하지 못해 자동 복구 대기 중입니다.",
    COACH_JSON_DECODE_ERROR_CODE: "LLM 응답 JSON 파싱에 실패해 자동 복구 대기 중입니다.",
    COACH_STREAM_CANCELLED_ERROR_CODE: "분석 스트림이 중단되어 자동 복구 대기 중입니다.",
    COACH_LLM_TIMEOUT_ERROR_CODE: "LLM 응답 시간이 초과되어 보수 응답 또는 자동 복구가 필요합니다.",
    COACH_OCI_MAPPING_DEGRADED_ERROR_CODE: "팀 매핑 조회가 일시적으로 불안정했습니다. 잠시 후 재시도해주세요.",
    COACH_UNSUPPORTED_ENTITY_ERROR_CODE: "근거에 없는 엔티티가 감지되어 결과를 잠갔습니다.",
    COACH_UNSUPPORTED_CLAIM_ERROR_CODE: "근거 검증에 실패해 결과를 잠갔습니다.",
    COACH_NON_RETRYABLE_ERROR_CODE: "자동 복구가 불가능한 내부 오류가 발생했습니다.",
}
ALLOWED_COACH_CACHE_ERROR_CODES = set(COACH_CACHE_ERROR_MESSAGES.keys())
RETRYABLE_CACHE_ERROR_CODES = {
    COACH_EMPTY_RESPONSE_ERROR_CODE,
    COACH_NO_JSON_FOUND_ERROR_CODE,
    COACH_JSON_DECODE_ERROR_CODE,
    COACH_STREAM_CANCELLED_ERROR_CODE,
    COACH_LLM_TIMEOUT_ERROR_CODE,
    COACH_OCI_MAPPING_DEGRADED_ERROR_CODE,
}


def _cache_ttl_seconds_for_status_bucket(game_status_bucket: str) -> int:
    normalized = _normalize_game_status_bucket(game_status_bucket)
    if normalized == "COMPLETED":
        return COMPLETED_CACHE_TTL_SECONDS
    if normalized == "LIVE":
        return LIVE_CACHE_TTL_SECONDS
    return VOLATILE_CACHE_TTL_SECONDS


def _cached_payload_meta(cached_data: Any) -> Dict[str, Any]:
    payload = cached_data
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except (TypeError, json.JSONDecodeError):
            return {}
    if not isinstance(payload, dict):
        return {}
    meta = payload.get("_meta")
    return meta if isinstance(meta, dict) else {}


def _should_regenerate_completed_cache(
    *,
    cached_data: Any,
    request_mode: str,
    expected_data_quality: Optional[str] = None,
    expected_used_evidence: Optional[Sequence[str]] = None,
    expected_game_status_bucket: Optional[str] = None,
    current_root_causes: Optional[Sequence[str]] = None,
) -> bool:
    if request_mode != COACH_REQUEST_MODE_MANUAL:
        return False
    payload = cached_data
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except (TypeError, json.JSONDecodeError):
            return False
    response = payload.get("response") if isinstance(payload, dict) else None
    if isinstance(response, dict) and response_is_semantically_empty(response):
        return True
    meta = _cached_payload_meta(payload)
    cached_bucket = _normalize_game_status_bucket(meta.get("game_status_bucket"))
    expected_bucket = _normalize_game_status_bucket(expected_game_status_bucket)
    if expected_bucket != "UNKNOWN" and cached_bucket != expected_bucket:
        return True

    cached_quality = str(meta.get("data_quality") or "partial").strip()
    expected_quality = str(expected_data_quality or "").strip()
    if (
        expected_quality in COACH_DATA_QUALITY_RANK
        and COACH_DATA_QUALITY_RANK.get(cached_quality, 1)
        < COACH_DATA_QUALITY_RANK[expected_quality]
    ):
        return True

    expected_evidence = {
        str(item) for item in expected_used_evidence or [] if str(item or "").strip()
    }
    cached_evidence = {
        str(item) for item in meta.get("used_evidence") or [] if str(item or "").strip()
    }
    if expected_evidence and not expected_evidence.issubset(cached_evidence):
        return True

    current_causes = {str(item) for item in current_root_causes or []}
    cached_stale_root_causes = {
        str(item)
        for item in meta.get("grounding_reasons") or []
        if str(item) in COACH_EVIDENCE_ROOT_CAUSE_ORDER
    }
    if cached_stale_root_causes - current_causes:
        return True
    return False


def _attach_response_analysis_type(
    response_data: Dict[str, Any],
    analysis_type: Optional[str],
) -> Dict[str, Any]:
    normalized_analysis_type = _normalize_analysis_type(analysis_type)
    if not normalized_analysis_type:
        return response_data
    response_data["analysisType"] = normalized_analysis_type
    response_data["analysis_type"] = normalized_analysis_type
    return response_data


def _wrap_cached_payload(
    response_data: Dict[str, Any], meta: Dict[str, Any]
) -> Dict[str, Any]:
    analysis_type = _normalize_analysis_type(meta.get("analysis_type"))
    return {
        "response": _attach_response_analysis_type(response_data, analysis_type),
        "_meta": {
            "generation_mode": meta.get("generation_mode"),
            "data_quality": meta.get("data_quality"),
            "cache_key": meta.get("cache_key"),
            "resolved_cache_key": meta.get("resolved_cache_key"),
            "expected_cache_key": meta.get("expected_cache_key"),
            "prompt_version": meta.get("prompt_version"),
            "starter_signature": meta.get("starter_signature"),
            "lineup_signature": meta.get("lineup_signature"),
            "cache_key_mismatch": bool(meta.get("cache_key_mismatch")),
            "analysis_type": analysis_type,
            "game_status_bucket": meta.get("game_status_bucket"),
            "used_evidence": list(meta.get("used_evidence") or []),
            "grounding_warnings": list(meta.get("grounding_warnings") or []),
            "grounding_reasons": list(meta.get("grounding_reasons") or []),
            "supported_fact_count": int(meta.get("supported_fact_count") or 0),
            "cache_error_code": meta.get("cache_error_code"),
            "retryable_failure": bool(meta.get("retryable_failure")),
            "dependency_degraded": bool(meta.get("dependency_degraded")),
            "attempt_count": _normalize_attempt_count(meta.get("attempt_count")),
            "cache_row_missing": bool(meta.get("cache_row_missing")),
            "recovered_from_missing_row": bool(meta.get("recovered_from_missing_row")),
            "cache_finalize_conflict": bool(meta.get("cache_finalize_conflict")),
            "lease_lost": bool(meta.get("lease_lost")),
        },
    }


def _sanitize_cache_error_code(value: Any) -> str:
    if isinstance(value, str) and value in ALLOWED_COACH_CACHE_ERROR_CODES:
        return value
    return COACH_INTERNAL_ERROR_CODE


def _calc_row_age_seconds(updated_at: Any) -> float:
    if not isinstance(updated_at, datetime):
        return float("inf")
    now_ref = (
        datetime.now(updated_at.tzinfo)
        if updated_at.tzinfo is not None
        else datetime.now()
    )
    return max(0.0, (now_ref - updated_at).total_seconds())


def _normalize_attempt_count(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _is_retryable_cache_error_code(code: Any) -> bool:
    return str(code or "").strip().lower() in RETRYABLE_CACHE_ERROR_CODES


def _calc_pending_reference_age_seconds(
    updated_at: Any,
    last_heartbeat_at: Any,
    lease_expires_at: Any,
) -> float:
    age_candidates = [
        _calc_row_age_seconds(updated_at),
        _calc_row_age_seconds(last_heartbeat_at),
    ]
    lease_age = _calc_row_age_seconds(lease_expires_at)
    if lease_age != float("inf"):
        age_candidates.append(lease_age)
    return min(age_candidates) if age_candidates else float("inf")


def _is_pending_cache_stale(
    *,
    updated_at: Any,
    last_heartbeat_at: Any,
    lease_expires_at: Any,
    pending_stale_seconds: int,
) -> bool:
    if isinstance(lease_expires_at, datetime):
        now_ref = (
            datetime.now(lease_expires_at.tzinfo)
            if lease_expires_at.tzinfo is not None
            else datetime.now()
        )
        if now_ref > lease_expires_at:
            return True

    age_seconds = _calc_pending_reference_age_seconds(
        updated_at, last_heartbeat_at, lease_expires_at
    )
    return age_seconds > pending_stale_seconds


def _determine_cache_gate(
    *,
    status: Optional[str],
    has_cached_json: bool,
    updated_at: Any,
    error_code: Any = None,
    attempt_count: Any = 0,
    last_heartbeat_at: Any = None,
    lease_expires_at: Any = None,
    pending_stale_seconds: int = PENDING_STALE_SECONDS,
    completed_ttl_seconds: Optional[int] = None,
) -> str:
    if status == "COMPLETED" and has_cached_json:
        if completed_ttl_seconds is not None:
            age_seconds = _calc_row_age_seconds(updated_at)
            if age_seconds > completed_ttl_seconds:
                return "MISS_GENERATE"
        return "HIT"
    if status == "PENDING":
        if _is_pending_cache_stale(
            updated_at=updated_at,
            last_heartbeat_at=last_heartbeat_at,
            lease_expires_at=lease_expires_at,
            pending_stale_seconds=pending_stale_seconds,
        ):
            return "PENDING_STALE_TAKEOVER"
        return "PENDING_WAIT"
    if status == "FAILED":
        age_seconds = _calc_row_age_seconds(updated_at)
        attempts = _normalize_attempt_count(attempt_count)
        if str(error_code or "").strip().lower() == COACH_STREAM_CANCELLED_ERROR_CODE:
            return "MISS_GENERATE"
        if _is_retryable_cache_error_code(error_code) and (
            attempts >= COACH_CACHE_MAX_RETRYABLE_ATTEMPTS
        ):
            return "FAILED_LOCKED"
        if (
            _is_retryable_cache_error_code(error_code)
            and attempts < COACH_CACHE_MAX_RETRYABLE_ATTEMPTS
            and age_seconds > FAILED_RETRY_AFTER_SECONDS
        ):
            return "MISS_GENERATE"
        if _is_retryable_cache_error_code(error_code):
            return "FAILED_RETRY_WAIT"
        return "FAILED_LOCKED"
    return "MISS_GENERATE"


def _build_cache_lease_owner() -> str:
    # hostname+pid 포함으로 멀티 워커 환경에서 어느 프로세스가 lease를 소유하는지 추적 가능
    try:
        host = socket.gethostname()[:16]
    except Exception:
        host = "unknown"
    pid = os.getpid()
    return f"coach-{host}-{pid}-{uuid.uuid4().hex[:12]}"


async def _insert_pending_cache_row(
    conn: Any,
    *,
    cache_key: str,
    team_id: str,
    year: int,
    prompt_version: str,
    model_name: str,
    lease_owner: str,
    attempt_count: int,
) -> bool:
    inserted = await (
        await conn.execute(
            """
        INSERT INTO coach_analysis_cache (
            cache_key, team_id, year, prompt_version, model_name, status,
            error_message, error_code, attempt_count,
            lease_owner, lease_expires_at, last_heartbeat_at, updated_at
        ) VALUES (
            %s, %s, %s, %s, %s, 'PENDING',
            NULL, NULL, %s,
            %s, now() + make_interval(secs => %s), now(), now()
        )
        ON CONFLICT (cache_key) DO NOTHING
        RETURNING cache_key
        """,
            (
                cache_key,
                team_id,
                year,
                prompt_version,
                model_name,
                max(1, _normalize_attempt_count(attempt_count)),
                lease_owner,
                COACH_CACHE_LEASE_STALE_SECONDS,
            ),
        )
    ).fetchone()
    return bool(inserted)


async def _heartbeat_cache_lease(
    *,
    pool: AsyncConnectionPool,
    cache_key: str,
    lease_owner: str,
    lease_lost_event: Optional[asyncio.Event] = None,
    interval_seconds: Optional[float] = None,
) -> None:
    sleep_seconds = (
        COACH_CACHE_HEARTBEAT_INTERVAL_SECONDS
        if interval_seconds is None
        else interval_seconds
    )
    while True:
        await asyncio.sleep(sleep_seconds)
        try:
            async with pool.connection() as conn:
                result = await conn.execute(
                    """
                    UPDATE coach_analysis_cache
                    SET updated_at = now(),
                        last_heartbeat_at = now(),
                        lease_expires_at = now() + make_interval(secs => %s)
                    WHERE cache_key = %s
                      AND status = 'PENDING'
                      AND lease_owner = %s
                    """,
                    (
                        COACH_CACHE_LEASE_STALE_SECONDS,
                        cache_key,
                        lease_owner,
                    ),
                )
                await conn.commit()
                if not result.rowcount:
                    if lease_lost_event is not None:
                        lease_lost_event.set()
                    logger.warning(
                        "[Coach] Cache lease lost for %s owner=%s",
                        cache_key,
                        lease_owner,
                    )
                    return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "[Coach] Cache heartbeat update failed for %s (error_type=%s)",
                cache_key,
                type(exc).__name__,
            )


async def _cancel_heartbeat_task(task: Optional[asyncio.Task]) -> None:
    if task is None:
        return
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


async def _claim_cache_generation_once(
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
    async with pool.connection() as conn:
        async with conn.transaction():
            inserted = await _insert_pending_cache_row(
                conn,
                cache_key=cache_key,
                team_id=team_id,
                year=year,
                prompt_version=prompt_version,
                model_name=model_name,
                lease_owner=lease_owner,
                attempt_count=1,
            )
            row = await (
                await conn.execute(
                    """
                SELECT status, response_json, error_message, error_code, attempt_count,
                       updated_at, lease_expires_at, last_heartbeat_at
                FROM coach_analysis_cache
                WHERE cache_key = %s
                FOR UPDATE
                """,
                    (cache_key,),
                )
            ).fetchone()

            if inserted:
                return "MISS_GENERATE", None, None, None, 1

            if not row:
                recreated = await _insert_pending_cache_row(
                    conn,
                    cache_key=cache_key,
                    team_id=team_id,
                    year=year,
                    prompt_version=prompt_version,
                    model_name=model_name,
                    lease_owner=lease_owner,
                    attempt_count=1,
                )
                if recreated:
                    return "ROW_RECREATED", None, None, None, 1

                row = await (
                    await conn.execute(
                        """
                    SELECT status, response_json, error_message, error_code, attempt_count,
                           updated_at, lease_expires_at, last_heartbeat_at
                    FROM coach_analysis_cache
                    WHERE cache_key = %s
                    FOR UPDATE
                    """,
                        (cache_key,),
                    )
                ).fetchone()
                if not row:
                    return "MISS_GENERATE", None, None, None, 1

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

            cache_state = _determine_cache_gate(
                status=status,
                has_cached_json=bool(cached_json),
                updated_at=updated_at,
                error_code=error_code,
                attempt_count=attempt_count,
                last_heartbeat_at=last_heartbeat_at,
                lease_expires_at=lease_expires_at,
                completed_ttl_seconds=completed_ttl_seconds,
            )
            if cache_state == "HIT" and _should_regenerate_completed_cache(
                cached_data=cached_json,
                request_mode=request_mode,
                expected_data_quality=expected_data_quality,
                expected_used_evidence=expected_used_evidence,
                expected_game_status_bucket=expected_game_status_bucket,
                current_root_causes=current_root_causes,
            ):
                cache_state = "MISS_GENERATE"

            if cache_state == "HIT":
                return (
                    cache_state,
                    cached_json,
                    error_message,
                    error_code,
                    _normalize_attempt_count(attempt_count),
                )

            if cache_state in {"MISS_GENERATE", "PENDING_STALE_TAKEOVER"}:
                next_attempt = max(1, _normalize_attempt_count(attempt_count) + 1)
                await conn.execute(
                    """
                    UPDATE coach_analysis_cache
                    SET status = 'PENDING',
                        team_id = %s,
                        year = %s,
                        prompt_version = %s,
                        model_name = %s,
                        error_message = NULL,
                        error_code = NULL,
                        attempt_count = %s,
                        lease_owner = %s,
                        lease_expires_at = now() + make_interval(secs => %s),
                        last_heartbeat_at = now(),
                        updated_at = now()
                    WHERE cache_key = %s
                    """,
                    (
                        team_id,
                        year,
                        prompt_version,
                        model_name,
                        next_attempt,
                        lease_owner,
                        COACH_CACHE_LEASE_STALE_SECONDS,
                        cache_key,
                    ),
                )
                return cache_state, None, None, None, next_attempt

            return (
                cache_state,
                None,
                error_message,
                str(error_code or ""),
                _normalize_attempt_count(attempt_count),
            )


async def _read_completed_cache_if_fresh(
    *,
    pool: AsyncConnectionPool,
    cache_key: str,
    completed_ttl_seconds: Optional[int],
    request_mode: str = COACH_REQUEST_MODE_MANUAL,
    expected_data_quality: Optional[str] = None,
    expected_used_evidence: Optional[Sequence[str]] = None,
    expected_game_status_bucket: Optional[str] = None,
    current_root_causes: Optional[Sequence[str]] = None,
) -> tuple[str, Any, Optional[str], Optional[str], int]:
    async with pool.connection() as conn:
        row = await (
            await conn.execute(
                """
            SELECT status, response_json, error_message, error_code, attempt_count,
                   updated_at, lease_expires_at, last_heartbeat_at
            FROM coach_analysis_cache
            WHERE cache_key = %s
            """,
                (cache_key,),
            )
        ).fetchone()

    if not row:
        return "MISS_GENERATE", None, None, None, 0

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

    cache_state = _determine_cache_gate(
        status=status,
        has_cached_json=bool(cached_json),
        updated_at=updated_at,
        error_code=error_code,
        attempt_count=attempt_count,
        last_heartbeat_at=last_heartbeat_at,
        lease_expires_at=lease_expires_at,
        completed_ttl_seconds=completed_ttl_seconds,
    )
    if cache_state == "HIT" and _should_regenerate_completed_cache(
        cached_data=cached_json,
        request_mode=request_mode,
        expected_data_quality=expected_data_quality,
        expected_used_evidence=expected_used_evidence,
        expected_game_status_bucket=expected_game_status_bucket,
        current_root_causes=current_root_causes,
    ):
        cache_state = "MISS_GENERATE"

    if cache_state == "HIT":
        return (
            cache_state,
            cached_json,
            error_message,
            error_code,
            _normalize_attempt_count(attempt_count),
        )

    return (
        cache_state,
        None,
        error_message,
        str(error_code or "") or None,
        _normalize_attempt_count(attempt_count),
    )


def _refresh_cache_pool_after_operational_error(
    pool: AsyncConnectionPool,
    *,
    cache_key: str,
    exc: Exception,
) -> None:
    check_pool = getattr(pool, "check", None)
    if not callable(check_pool):
        return
    try:
        check_pool()
    except Exception as check_exc:  # noqa: BLE001
        logger.warning(
            "[Coach] Cache pool check failed after operational error cache_key=%s error_type=%s check_error_type=%s",
            cache_key,
            type(exc).__name__,
            type(check_exc).__name__,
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
    claim_once_fn: Optional[Callable[..., Any]] = None,
) -> tuple[str, Any, Optional[str], Optional[str], int]:
    kwargs = {
        "pool": pool,
        "cache_key": cache_key,
        "team_id": team_id,
        "year": year,
        "prompt_version": prompt_version,
        "model_name": model_name,
        "lease_owner": lease_owner,
        "completed_ttl_seconds": completed_ttl_seconds,
        "request_mode": request_mode,
        "expected_data_quality": expected_data_quality,
        "expected_used_evidence": expected_used_evidence,
        "expected_game_status_bucket": expected_game_status_bucket,
        "current_root_causes": current_root_causes,
    }
    for attempt in range(1, COACH_CACHE_CLAIM_DB_ATTEMPTS + 1):
        try:
            return await (claim_once_fn or _claim_cache_generation_once)(**kwargs)
        except psycopg.OperationalError as exc:
            if attempt >= COACH_CACHE_CLAIM_DB_ATTEMPTS:
                raise
            logger.warning(
                "[Coach] Cache claim DB connection failed; retrying cache_key=%s attempt=%s/%s error_type=%s",
                cache_key,
                attempt,
                COACH_CACHE_CLAIM_DB_ATTEMPTS,
                type(exc).__name__,
            )
            _refresh_cache_pool_after_operational_error(
                pool, cache_key=cache_key, exc=exc
            )
    raise RuntimeError("unreachable cache claim retry state")


async def _store_completed_cache(
    *,
    pool: AsyncConnectionPool,
    cache_key: str,
    lease_owner: str,
    team_id: str,
    year: int,
    prompt_version: str,
    model_name: str,
    response_payload: Dict[str, Any],
    meta_defaults: Dict[str, Any],
) -> Dict[str, Any]:
    wrapped_payload = json.dumps(
        _wrap_cached_payload(response_payload, meta_defaults),
        ensure_ascii=False,
    )
    async with pool.connection() as conn:
        result = await conn.execute(
            """
            UPDATE coach_analysis_cache
            SET status = 'COMPLETED',
                response_json = %s,
                error_message = NULL,
                error_code = NULL,
                lease_owner = NULL,
                lease_expires_at = NULL,
                last_heartbeat_at = NULL,
                updated_at = now()
            WHERE cache_key = %s
              AND status = 'PENDING'
              AND lease_owner = %s
            """,
            (
                wrapped_payload,
                cache_key,
                lease_owner,
            ),
        )
        if result.rowcount:
            await conn.commit()
            return {"outcome": "updated"}

        row = await (
            await conn.execute(
                """
            SELECT status, response_json, lease_owner
            FROM coach_analysis_cache
            WHERE cache_key = %s
            """,
                (cache_key,),
            )
        ).fetchone()
        if not row:
            inserted = await (
                await conn.execute(
                    """
                INSERT INTO coach_analysis_cache (
                    cache_key, team_id, year, prompt_version, model_name, status,
                    response_json, error_message, error_code, attempt_count,
                    lease_owner, lease_expires_at, last_heartbeat_at, updated_at
                ) VALUES (
                    %s, %s, %s, %s, %s, 'COMPLETED',
                    %s, NULL, NULL, %s,
                    NULL, NULL, NULL, now()
                )
                ON CONFLICT (cache_key) DO NOTHING
                RETURNING cache_key
                """,
                    (
                        cache_key,
                        team_id,
                        year,
                        prompt_version,
                        model_name,
                        wrapped_payload,
                        max(
                            1,
                            _normalize_attempt_count(
                                meta_defaults.get("attempt_count")
                            ),
                        ),
                    ),
                )
            ).fetchone()
            if inserted:
                await conn.commit()
                return {"outcome": "inserted_missing_row"}
            row = await (
                await conn.execute(
                    """
                SELECT status, response_json, lease_owner
                FROM coach_analysis_cache
                WHERE cache_key = %s
                """,
                    (cache_key,),
                )
            ).fetchone()
        await conn.commit()
    return {
        "outcome": "finalize_conflict",
        "status": row[0] if row else None,
        "response_json": row[1] if row else None,
        "lease_owner": row[2] if row else None,
    }


async def _store_failed_cache(
    *,
    pool: AsyncConnectionPool,
    cache_key: str,
    lease_owner: str,
    team_id: str,
    year: int,
    prompt_version: str,
    model_name: str,
    attempt_count: int,
    error_code: str,
    error_message: Optional[str] = None,
) -> Dict[str, Any]:
    normalized_error_code = _sanitize_cache_error_code(error_code)
    stored_error_message = str(error_message or "").strip() or normalized_error_code
    async with pool.connection() as conn:
        result = await conn.execute(
            """
            UPDATE coach_analysis_cache
            SET status = 'FAILED',
                response_json = NULL,
                error_message = %s,
                error_code = %s,
                lease_owner = NULL,
                lease_expires_at = NULL,
                last_heartbeat_at = NULL,
                updated_at = now()
            WHERE cache_key = %s
              AND status = 'PENDING'
              AND lease_owner = %s
            """,
            (
                stored_error_message,
                normalized_error_code,
                cache_key,
                lease_owner,
            ),
        )
        if result.rowcount:
            await conn.commit()
            return {"outcome": "updated"}

        row = await (
            await conn.execute(
                """
            SELECT status, response_json, lease_owner
            FROM coach_analysis_cache
            WHERE cache_key = %s
            """,
                (cache_key,),
            )
        ).fetchone()
        if not row:
            inserted = await (
                await conn.execute(
                    """
                INSERT INTO coach_analysis_cache (
                    cache_key, team_id, year, prompt_version, model_name, status,
                    response_json, error_message, error_code, attempt_count,
                    lease_owner, lease_expires_at, last_heartbeat_at, updated_at
                ) VALUES (
                    %s, %s, %s, %s, %s, 'FAILED',
                    NULL, %s, %s, %s,
                    NULL, NULL, NULL, now()
                )
                ON CONFLICT (cache_key) DO NOTHING
                RETURNING cache_key
                """,
                    (
                        cache_key,
                        team_id,
                        year,
                        prompt_version,
                        model_name,
                        stored_error_message,
                        normalized_error_code,
                        max(1, _normalize_attempt_count(attempt_count)),
                    ),
                )
            ).fetchone()
            if inserted:
                await conn.commit()
                return {"outcome": "inserted_missing_row"}
            row = await (
                await conn.execute(
                    """
                SELECT status, response_json, lease_owner
                FROM coach_analysis_cache
                WHERE cache_key = %s
                """,
                    (cache_key,),
                )
            ).fetchone()
        await conn.commit()
    return {
        "outcome": "finalize_conflict",
        "status": row[0] if row else None,
        "response_json": row[1] if row else None,
        "lease_owner": row[2] if row else None,
    }


async def _reset_failed_coach_cache_rows(
    pool: AsyncConnectionPool,
    *,
    cache_key: Optional[str] = None,
    team_id: Optional[str] = None,
    year: Optional[int] = None,
    include_stale_pending: bool = True,
    retryable_only: bool = False,
    max_rows: int = 500,
) -> Dict[str, int]:
    """
    FAILED(잠긴 캐시 포함) row를 삭제해 다음 요청에서 자연 재생성되도록 한다.

    배치 스크립트의 ``force_rebuild_delete`` 안전 규칙(활성 PENDING 보호)을 런타임
    async 경로에 맞춰 재구현한 헬퍼다. ``cache_key`` 가 주어지면 단건을, 아니면
    ``team_id``+``year`` 로 묶인 FAILED row를 일괄 처리한다. ``COMPLETED`` row와
    아직 살아있는 PENDING lease는 절대 건드리지 않는다.
    """
    stats: Dict[str, int] = {
        "matched_rows": 0,
        "deleted_failed_rows": 0,
        "deleted_stale_pending_rows": 0,
        "active_pending_blocked_count": 0,
        "completed_skipped_count": 0,
        "non_retryable_skipped_count": 0,
        "missing_cache_row_count": 0,
    }
    async with pool.connection() as conn:
        if cache_key:
            rows = await (
                await conn.execute(
                    """
                SELECT cache_key, status, error_code, updated_at,
                       lease_expires_at, last_heartbeat_at
                FROM coach_analysis_cache
                WHERE cache_key = %s
                FOR UPDATE
                """,
                    (cache_key,),
                )
            ).fetchall()
            if not rows:
                stats["missing_cache_row_count"] = 1
        else:
            rows = await (
                await conn.execute(
                    """
                SELECT cache_key, status, error_code, updated_at,
                       lease_expires_at, last_heartbeat_at
                FROM coach_analysis_cache
                WHERE team_id = %s AND year = %s
                  AND status IN ('FAILED', 'PENDING')
                ORDER BY updated_at ASC
                LIMIT %s
                FOR UPDATE
                """,
                    (team_id, year, max_rows),
                )
            ).fetchall()

        deletable: List[Tuple[str, str]] = []
        for row in rows:
            (
                row_cache_key,
                status,
                error_code,
                updated_at,
                lease_expires_at,
                last_heartbeat_at,
            ) = row
            stats["matched_rows"] += 1
            normalized_status = str(status or "").strip().upper()
            if normalized_status == "FAILED":
                if retryable_only and not _is_retryable_cache_error_code(error_code):
                    stats["non_retryable_skipped_count"] += 1
                    continue
                deletable.append(("failed", str(row_cache_key)))
            elif normalized_status == "PENDING":
                if include_stale_pending and _is_pending_cache_stale(
                    updated_at=updated_at,
                    last_heartbeat_at=last_heartbeat_at,
                    lease_expires_at=lease_expires_at,
                    pending_stale_seconds=PENDING_STALE_SECONDS,
                ):
                    deletable.append(("stale_pending", str(row_cache_key)))
                else:
                    stats["active_pending_blocked_count"] += 1
            else:
                stats["completed_skipped_count"] += 1

        delete_keys = [key for _, key in deletable]
        if delete_keys:
            await conn.execute(
                "DELETE FROM coach_analysis_cache WHERE cache_key = ANY(%s)",
                (delete_keys,),
            )
            stats["deleted_failed_rows"] = sum(
                1 for kind, _ in deletable if kind == "failed"
            )
            stats["deleted_stale_pending_rows"] = sum(
                1 for kind, _ in deletable if kind == "stale_pending"
            )
        await conn.commit()
    return stats


def _normalize_cached_response(cached_data: dict) -> dict:
    """
    레거시 캐시 데이터를 현재 스키마에 맞게 정규화합니다.

    CoachResponse 검증기를 통과시켜 자동으로 변환:
    - status: "주의" → "warning", "양호" → "good", "위험" → "danger"
    - area: "불펜" → "bullpen", "선발" → "starter", "타격" → "batting"
    - coach_note: 150자 초과 시 자동 truncate

    Args:
        cached_data: 캐시에서 읽은 원본 JSON 데이터

    Returns:
        정규화된 데이터 (실패 시 원본 반환)
    """
    if not cached_data:
        return cached_data

    try:
        # CoachResponse 검증기를 통과시켜 자동 정규화
        response = CoachResponse(**cached_data)
        normalized = response.model_dump()
        logger.debug("[Coach Cache] Normalized legacy data")
        return normalized
    except Exception as e:
        logger.warning(
            "[Coach Cache] Failed to normalize legacy data (error_type=%s)",
            type(e).__name__,
        )
        return cached_data


def _extract_cached_payload(
    cached_data: Dict[str, Any],
    *,
    request_mode: str = COACH_REQUEST_MODE_MANUAL,
    analysis_type: Optional[str] = None,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    from ..routers import coach as _coach

    if isinstance(cached_data, dict) and isinstance(cached_data.get("response"), dict):
        response = cached_data["response"]
        meta = cached_data.get("_meta", {})
    else:
        response = cached_data
        meta = {}
    normalized_analysis_type = _normalize_analysis_type(
        analysis_type
    ) or _normalize_analysis_type(meta.get("analysis_type"))
    normalized = _attach_response_analysis_type(
        _normalize_cached_response(response),
        normalized_analysis_type,
    )
    meta_defaults = _coach._build_meta_payload_defaults(
        generation_mode=_coach._default_generation_mode_for_request_mode(
            request_mode=request_mode,
            analysis_type=normalized_analysis_type,
            generation_mode=meta.get("generation_mode"),
            validation_status="success",
        ),
        data_quality=str(meta.get("data_quality") or "partial"),
        used_evidence=list(meta.get("used_evidence") or []),
        cache_key=meta.get("cache_key"),
        resolved_cache_key=meta.get("resolved_cache_key"),
        expected_cache_key=meta.get("expected_cache_key"),
        prompt_version=meta.get("prompt_version"),
        starter_signature=meta.get("starter_signature"),
        lineup_signature=meta.get("lineup_signature"),
        cache_key_mismatch=bool(meta.get("cache_key_mismatch")),
        analysis_type=normalized_analysis_type,
        game_status_bucket=str(meta.get("game_status_bucket") or "UNKNOWN"),
        grounding_warnings=list(meta.get("grounding_warnings") or []),
        grounding_reasons=list(meta.get("grounding_reasons") or []),
        supported_fact_count=int(meta.get("supported_fact_count") or 0),
        cache_error_code=meta.get("cache_error_code"),
        retryable_failure=bool(meta.get("retryable_failure")),
        dependency_degraded=bool(meta.get("dependency_degraded")),
        attempt_count=int(meta.get("attempt_count") or 0),
        cache_row_missing=bool(meta.get("cache_row_missing")),
        recovered_from_missing_row=bool(meta.get("recovered_from_missing_row")),
        cache_finalize_conflict=bool(meta.get("cache_finalize_conflict")),
        lease_lost=bool(meta.get("lease_lost")),
    )
    return normalized, meta_defaults


def _merge_cache_contract_meta(
    meta_payload: Dict[str, Any],
    contract_meta: Dict[str, Any],
) -> Dict[str, Any]:
    merged = dict(meta_payload)
    for key, value in contract_meta.items():
        if merged.get(key) in (None, "", []):
            merged[key] = value
    return merged


def _cache_status_response(
    *,
    headline: str,
    coach_note: str,
    detail: str,
) -> Dict[str, Any]:
    return {
        "headline": headline,
        "sentiment": "neutral",
        "key_metrics": [],
        "analysis": {
            "strengths": [],
            "weaknesses": [],
            "risks": [],
        },
        "detailed_markdown": detail,
        "coach_note": coach_note,
    }


def _cache_error_message_for_user(code: str) -> str:
    normalized = _sanitize_cache_error_code(code)
    return COACH_CACHE_ERROR_MESSAGES.get(
        normalized, COACH_CACHE_ERROR_MESSAGES[COACH_INTERNAL_ERROR_CODE]
    )


def _cache_error_code_from_exception(exc: Exception) -> str:
    text = str(exc or "").lower()
    if isinstance(exc, TimeoutError) or ("coach_llm" in text and "timeout" in text):
        return COACH_LLM_TIMEOUT_ERROR_CODE
    if "readtimeout" in text or "request timeout" in text:
        return COACH_LLM_TIMEOUT_ERROR_CODE
    if "empty response" in text or "empty_choices" in text:
        return COACH_EMPTY_RESPONSE_ERROR_CODE
    if "no json found" in text:
        return COACH_NO_JSON_FOUND_ERROR_CODE
    if "json decode error" in text or "invalid control character" in text:
        return COACH_JSON_DECODE_ERROR_CODE
    if (
        "failed to load mappings from oci" in text
        or "server closed the connection unexpectedly" in text
        or "oci" in text
        and "mapping" in text
    ):
        return COACH_OCI_MAPPING_DEGRADED_ERROR_CODE
    if "unsupported_entity_name" in text:
        return COACH_UNSUPPORTED_ENTITY_ERROR_CODE
    if "grounding_validation_failed" in text:
        return COACH_UNSUPPORTED_CLAIM_ERROR_CODE
    return COACH_INTERNAL_ERROR_CODE


def _cache_error_code_from_parse_meta(parse_meta: Dict[str, Any]) -> str:
    code = str(parse_meta.get("error_code") or "").strip().lower()
    if code in {
        COACH_EMPTY_RESPONSE_ERROR_CODE,
        COACH_NO_JSON_FOUND_ERROR_CODE,
        COACH_JSON_DECODE_ERROR_CODE,
    }:
        return code
    return COACH_INTERNAL_ERROR_CODE


__all__ = [
    "ALLOWED_COACH_CACHE_ERROR_CODES",
    "COACH_CACHE_CLAIM_DB_ATTEMPTS",
    "COACH_CACHE_ERROR_MESSAGES",
    "COACH_CACHE_HEARTBEAT_INTERVAL_SECONDS",
    "COACH_CACHE_LEASE_STALE_SECONDS",
    "COACH_CACHE_MAX_RETRYABLE_ATTEMPTS",
    "COACH_DATA_INSUFFICIENT_CODE",
    "COACH_EMPTY_RESPONSE_ERROR_CODE",
    "COACH_INTERNAL_ERROR_CODE",
    "COACH_JSON_DECODE_ERROR_CODE",
    "COACH_LLM_TIMEOUT_ERROR_CODE",
    "COACH_NON_RETRYABLE_ERROR_CODE",
    "COACH_NO_JSON_FOUND_ERROR_CODE",
    "COACH_OCI_MAPPING_DEGRADED_ERROR_CODE",
    "COACH_REQUEST_MODE_MANUAL",
    "COACH_STREAM_CANCELLED_ERROR_CODE",
    "COACH_TOOL_FETCH_FAILED_CODE",
    "COACH_UNSUPPORTED_CLAIM_ERROR_CODE",
    "COACH_UNSUPPORTED_ENTITY_ERROR_CODE",
    "COACH_VALIDATION_FAILED_CODE",
    "COMPLETED_CACHE_TTL_SECONDS",
    "LIVE_CACHE_TTL_SECONDS",
    "FAILED_RETRY_AFTER_SECONDS",
    "PENDING_STALE_SECONDS",
    "RETRYABLE_CACHE_ERROR_CODES",
    "VOLATILE_CACHE_TTL_SECONDS",
    "_attach_response_analysis_type",
    "_build_cache_lease_owner",
    "_cache_error_code_from_exception",
    "_cache_error_code_from_parse_meta",
    "_cache_error_message_for_user",
    "_cache_status_response",
    "_cache_ttl_seconds_for_status_bucket",
    "_cached_payload_meta",
    "_calc_pending_reference_age_seconds",
    "_calc_row_age_seconds",
    "_cancel_heartbeat_task",
    "_claim_cache_generation",
    "_claim_cache_generation_once",
    "_determine_cache_gate",
    "_extract_cached_payload",
    "_heartbeat_cache_lease",
    "_insert_pending_cache_row",
    "_is_pending_cache_stale",
    "_is_retryable_cache_error_code",
    "_merge_cache_contract_meta",
    "_normalize_attempt_count",
    "_normalize_cached_response",
    "_read_completed_cache_if_fresh",
    "_refresh_cache_pool_after_operational_error",
    "_reset_failed_coach_cache_rows",
    "_sanitize_cache_error_code",
    "_should_regenerate_completed_cache",
    "_store_completed_cache",
    "_store_failed_cache",
    "_wrap_cached_payload",
]
