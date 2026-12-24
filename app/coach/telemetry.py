"""Coach latency tracking, stream meta contract normalization, and public error payloads.

Extracted from ``app/routers/coach.py``. Re-exported from ``app/routers/coach.py``
for backward compatibility.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Dict, Optional

from ..observability.metrics import AI_COACH_REQUEST_TOTAL
from .cache import (
    COACH_INTERNAL_ERROR_CODE,
    _cache_error_message_for_user,
    _sanitize_cache_error_code,
)
from .cache_orchestrator import (
    COACH_META_GENERATION_MODES,
    COACH_REQUEST_MODE_AUTO,
)
from .evidence_assessment import (
    COACH_ANALYSIS_TYPE_PREVIEW,
    COACH_META_DATA_QUALITIES,
    _normalize_analysis_type,
)
from .fact_sheet import (
    _generation_mode_for_analysis_type,
    _normalize_grounding_reasons,
)

logger = logging.getLogger("app.routers.coach")


def _coach_router() -> Any:
    from ..routers import coach as _coach

    return _coach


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
    coach = _coach_router()
    normalized = dict(payload)
    request_mode = str(normalized.get("request_mode") or "").strip()
    if request_mode != COACH_REQUEST_MODE_AUTO:
        return normalized

    normalized["analysis_type"] = (
        _normalize_analysis_type(normalized.get("analysis_type"))
        or COACH_ANALYSIS_TYPE_PREVIEW
    )
    normalized["generation_mode"] = coach._default_generation_mode_for_request_mode(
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
    coach = _coach_router()
    failure_cache_state = "FAILED_RETRY_WAIT" if retryable_failure else "FAILED_LOCKED"
    coach._emit_coach_latency_summary(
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


def _coach_public_error_payload(
    code: str = COACH_INTERNAL_ERROR_CODE,
    *,
    retryable: bool = False,
) -> Dict[str, Any]:
    coach = _coach_router()
    normalized = _sanitize_cache_error_code(code)
    message = (
        coach.COACH_INTERNAL_ERROR_MESSAGE
        if normalized == COACH_INTERNAL_ERROR_CODE
        else _cache_error_message_for_user(normalized)
    )
    return {
        "code": normalized,
        "message": message,
        "retryable": retryable,
    }
