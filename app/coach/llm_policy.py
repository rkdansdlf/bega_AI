"""Coach LLM feature flags, request-mode predicates, and timeout/token/retry policy resolvers.

Extracted from ``app/routers/coach.py``. Re-exported from ``app/routers/coach.py``
for backward compatibility.
"""

from __future__ import annotations

import logging
from typing import Any, List, Optional

from .cache import COACH_REQUEST_MODE_MANUAL
from .cache_orchestrator import COACH_REQUEST_MODE_AUTO
from .context_builder import _read_flag_env
from .evidence_assessment import (
    _is_completed_review_bucket,
    _is_scheduled_partial_context,
    _starter_missing_reason_present,
)

logger = logging.getLogger("app.routers.coach")


def _coach_router() -> Any:
    from ..routers import coach as _coach

    return _coach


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


def _is_manual_recent_form_fast_path_eligible(
    request_mode: str,
    resolved_focus: Optional[List[str]],
) -> bool:
    """True when `manual_detail` request resolves to exactly ``recent_form``.

    Gated behind ``COACH_FAST_PATH_MANUAL_RECENT_FORM``. The deterministic
    composer already covers ``recent_form`` output; skipping the LLM here
    saves the entire generation round-trip.
    """
    coach = _coach_router()
    if not coach._coach_fast_path_manual_recent_form_enabled():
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
    coach = _coach_router()
    if not coach._is_scheduled_partial_manual_request(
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
    coach = _coach_router()
    if request_mode == COACH_REQUEST_MODE_AUTO:
        return 1
    if coach._is_scheduled_partial_manual_request(
        request_mode,
        game_status_bucket=game_status_bucket,
        grounding_reasons=grounding_reasons,
    ):
        return 1
    if coach._is_completed_manual_review_request(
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
    coach = _coach_router()
    effective = max(256, int(default_max_tokens))
    if coach._is_scheduled_half_confirmed_manual_request(
        request_mode,
        game_status_bucket=game_status_bucket,
        grounding_reasons=grounding_reasons,
    ):
        return min(effective, coach.COACH_SCHEDULED_HALF_CONFIRMED_MANUAL_MAX_TOKENS)
    if coach._is_scheduled_partial_manual_request(
        request_mode,
        game_status_bucket=game_status_bucket,
        grounding_reasons=grounding_reasons,
    ):
        return min(effective, coach.COACH_SCHEDULED_PARTIAL_MANUAL_MAX_TOKENS)
    if coach._is_completed_manual_review_request(
        request_mode,
        game_status_bucket=game_status_bucket,
    ):
        return min(effective, coach.COACH_COMPLETED_MANUAL_MAX_TOKENS)
    return effective


def _resolve_coach_llm_idle_timeout_seconds(
    default_timeout_seconds: float,
    *,
    request_mode: str,
    game_status_bucket: str,
    grounding_reasons: Optional[List[str]] = None,
) -> float:
    coach = _coach_router()
    base_timeout = max(
        coach.COACH_LLM_STATUS_HEARTBEAT_SECONDS + 1.0,
        float(default_timeout_seconds),
    )
    if coach._is_scheduled_half_confirmed_manual_request(
        request_mode,
        game_status_bucket=game_status_bucket,
        grounding_reasons=grounding_reasons,
    ):
        return min(
            base_timeout,
            coach.COACH_SCHEDULED_HALF_CONFIRMED_MANUAL_IDLE_TIMEOUT_SECONDS,
        )
    if coach._is_scheduled_partial_manual_request(
        request_mode,
        game_status_bucket=game_status_bucket,
        grounding_reasons=grounding_reasons,
    ):
        return min(
            base_timeout, coach.COACH_SCHEDULED_PARTIAL_MANUAL_IDLE_TIMEOUT_SECONDS
        )
    if coach._is_completed_manual_review_request(
        request_mode,
        game_status_bucket=game_status_bucket,
    ):
        return min(base_timeout, coach.COACH_COMPLETED_MANUAL_IDLE_TIMEOUT_SECONDS)
    return base_timeout


def _resolve_coach_llm_request_timeout_seconds(
    *,
    request_mode: str,
    game_status_bucket: str,
    grounding_reasons: Optional[List[str]] = None,
) -> float:
    coach = _coach_router()
    if coach._is_scheduled_half_confirmed_manual_request(
        request_mode,
        game_status_bucket=game_status_bucket,
        grounding_reasons=grounding_reasons,
    ):
        return coach.COACH_SCHEDULED_HALF_CONFIRMED_MANUAL_REQUEST_TIMEOUT_SECONDS
    if coach._is_scheduled_partial_manual_request(
        request_mode,
        game_status_bucket=game_status_bucket,
        grounding_reasons=grounding_reasons,
    ):
        return coach.COACH_SCHEDULED_PARTIAL_MANUAL_REQUEST_TIMEOUT_SECONDS
    if coach._is_completed_manual_review_request(
        request_mode,
        game_status_bucket=game_status_bucket,
    ):
        return coach.COACH_COMPLETED_MANUAL_REQUEST_TIMEOUT_SECONDS
    return 120.0


def _resolve_coach_llm_total_timeout_seconds(
    *,
    request_mode: str,
    game_status_bucket: str,
    grounding_reasons: Optional[List[str]] = None,
) -> Optional[float]:
    coach = _coach_router()
    if coach._is_scheduled_half_confirmed_manual_request(
        request_mode,
        game_status_bucket=game_status_bucket,
        grounding_reasons=grounding_reasons,
    ):
        return coach.COACH_SCHEDULED_HALF_CONFIRMED_MANUAL_TOTAL_TIMEOUT_SECONDS
    if coach._is_scheduled_partial_manual_request(
        request_mode,
        game_status_bucket=game_status_bucket,
        grounding_reasons=grounding_reasons,
    ):
        return coach.COACH_SCHEDULED_PARTIAL_MANUAL_TOTAL_TIMEOUT_SECONDS
    if coach._is_completed_manual_review_request(
        request_mode,
        game_status_bucket=game_status_bucket,
    ):
        return coach.COACH_COMPLETED_MANUAL_TOTAL_TIMEOUT_SECONDS
    return None


def _resolve_coach_llm_first_chunk_timeout_seconds(
    *,
    request_mode: str,
    game_status_bucket: str,
    grounding_reasons: Optional[List[str]] = None,
) -> Optional[float]:
    coach = _coach_router()
    if coach._is_scheduled_half_confirmed_manual_request(
        request_mode,
        game_status_bucket=game_status_bucket,
        grounding_reasons=grounding_reasons,
    ):
        return coach.COACH_SCHEDULED_HALF_CONFIRMED_MANUAL_FIRST_CHUNK_TIMEOUT_SECONDS
    return None


def _resolve_coach_empty_chunk_retry_limit(
    *,
    request_mode: str,
    game_status_bucket: str,
    grounding_reasons: Optional[List[str]] = None,
) -> int:
    coach = _coach_router()
    if coach._is_scheduled_half_confirmed_manual_request(
        request_mode,
        game_status_bucket=game_status_bucket,
        grounding_reasons=grounding_reasons,
    ):
        return coach.COACH_SCHEDULED_HALF_CONFIRMED_MANUAL_EMPTY_CHUNK_RETRIES
    if coach._is_scheduled_partial_manual_request(
        request_mode,
        game_status_bucket=game_status_bucket,
        grounding_reasons=grounding_reasons,
    ):
        return coach.COACH_SCHEDULED_PARTIAL_MANUAL_EMPTY_CHUNK_RETRIES
    if coach._is_completed_manual_review_request(
        request_mode,
        game_status_bucket=game_status_bucket,
    ):
        return coach.COACH_COMPLETED_MANUAL_EMPTY_CHUNK_RETRIES
    return -1
