"""Game evidence assessment & grounding-quality helpers for AI Coach.

Extracted from ``app/routers/coach.py`` (PR 3A). Re-exported from
``app/routers/coach.py`` so existing callers and tests keep working unchanged.
"""

from __future__ import annotations

import os
from datetime import date as date_cls, datetime, time as dt_time, timedelta
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

from .models import GameEvidence, GameEvidenceAssessment

COACH_STARTER_ANNOUNCEMENT_PENDING_CODE = "starter_announcement_pending"
KBO_TIMEZONE = ZoneInfo("Asia/Seoul")
KBO_STARTER_ANNOUNCEMENT_HOUR = 18
COACH_ANALYSIS_TYPE_REVIEW = "game_review"
COACH_ANALYSIS_TYPE_PREVIEW = "game_preview"
COACH_ANALYSIS_TYPES = {COACH_ANALYSIS_TYPE_REVIEW, COACH_ANALYSIS_TYPE_PREVIEW}
COACH_META_DATA_QUALITIES = {"grounded", "partial", "insufficient"}
COACH_DATA_QUALITY_RANK = {
    "insufficient": 0,
    "partial": 1,
    "grounded": 2,
}
COACH_EVIDENCE_WEIGHTS = {
    "home_summary": 2,
    "away_summary": 2,
    "home_advanced": 1,
    "away_advanced": 1,
    "starters_pair": 1,
    "lineup": 1,
    "summary_items": 1,
}
COACH_PARTIAL_MIN_SCORE = 2
COACH_GROUNDED_MIN_SCORE = 4
COACH_GROUNDING_HARD_FAILURE_REASONS = {
    "unsupported_entity_name",
    "unsupported_numeric_claim",
    "unconfirmed_starter_claim",
    "unconfirmed_lineup_claim",
    "unconfirmed_series_claim",
    "empty_response",
    "llm_parse_failed",
}
COACH_EVIDENCE_ROOT_CAUSE_ORDER = (
    "missing_game_context",
    COACH_STARTER_ANNOUNCEMENT_PENDING_CODE,
    "missing_starters",
    "missing_lineups",
    "missing_summary",
    "missing_metadata",
    "missing_series_context",
)
SCHEDULED_PARTIAL_GROUNDING_REASONS = (
    COACH_STARTER_ANNOUNCEMENT_PENDING_CODE,
    "missing_starters",
    "missing_lineups",
    "missing_summary",
    "missing_metadata",
    "focus_data_unavailable",
)


def _parse_optional_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _has_confirmed_lineup_details(evidence: GameEvidence) -> bool:
    return (
        bool(evidence.lineup_announced)
        and bool(evidence.home_lineup)
        and bool(evidence.away_lineup)
    )


def _normalize_raw_game_status(game_status: Optional[str]) -> str:
    return str(game_status or "").strip().upper()


def _normalize_game_status_bucket(game_status: Optional[str]) -> str:
    normalized = _normalize_raw_game_status(game_status)
    if normalized in {
        "COMPLETED",
        "FINAL",
        "FINISHED",
        "DONE",
        "END",
        "E",
        "F",
        "DRAW",
        "TIE",
        "D",
    }:
        return "COMPLETED"
    if normalized in {"LIVE", "IN_PROGRESS", "INPROGRESS", "PLAYING"}:
        return "LIVE"
    if normalized in {"SCHEDULED", "READY", "NOT_STARTED", "PENDING"}:
        return "SCHEDULED"
    if normalized in {
        "POSTPONED",
        "CANCELLED",
        "CANCELED",
        "DELAYED",
        "SUSPENDED",
        "UNRESOLVED_MISSING",
    }:
        return "UNKNOWN"
    return "UNKNOWN"


def _is_scheduled_partial_context(
    game_status_bucket: str,
    grounding_reasons: List[str],
) -> bool:
    if game_status_bucket != "SCHEDULED":
        return False
    return any(
        reason in grounding_reasons for reason in SCHEDULED_PARTIAL_GROUNDING_REASONS
    )


def _parse_game_date_for_announcement(value: Optional[str]) -> Optional[date_cls]:
    normalized = str(value or "").strip()
    if not normalized:
        return None
    try:
        return datetime.strptime(normalized[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def _coach_now_kst() -> datetime:
    override = (os.getenv("COACH_AUDIT_NOW_KST", "") or "").strip()
    if override:
        parsed = datetime.fromisoformat(override)
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=KBO_TIMEZONE)
        return parsed.astimezone(KBO_TIMEZONE)
    return datetime.now(KBO_TIMEZONE)


def _starter_announcement_due_at_kst(
    game_date: Optional[str],
) -> Optional[datetime]:
    parsed_date = _parse_game_date_for_announcement(game_date)
    if parsed_date is None:
        return None
    return datetime.combine(
        parsed_date - timedelta(days=1),
        dt_time(hour=KBO_STARTER_ANNOUNCEMENT_HOUR),
        tzinfo=KBO_TIMEZONE,
    )


def _is_starter_announcement_pending(
    evidence: GameEvidence,
    *,
    now_kst: Optional[datetime] = None,
) -> bool:
    if _normalize_game_status_bucket(evidence.game_status_bucket) != "SCHEDULED":
        return False
    due_at = _starter_announcement_due_at_kst(evidence.game_date)
    if due_at is None:
        return False
    current = now_kst or _coach_now_kst()
    if current.tzinfo is None:
        current = current.replace(tzinfo=KBO_TIMEZONE)
    return current.astimezone(KBO_TIMEZONE) < due_at


def _starter_missing_reason_present(reasons: Optional[List[str]]) -> bool:
    values = set(reasons or [])
    return bool(
        "missing_starters" in values
        or COACH_STARTER_ANNOUNCEMENT_PENDING_CODE in values
    )


def _is_completed_review_bucket(game_status_bucket: Optional[str]) -> bool:
    return _normalize_game_status_bucket(game_status_bucket) == "COMPLETED"


def _is_completed_review(evidence: GameEvidence) -> bool:
    return _is_completed_review_bucket(evidence.game_status_bucket)


def _normalize_analysis_type(value: Optional[str]) -> Optional[str]:
    normalized = str(value or "").strip().lower()
    return normalized if normalized in COACH_ANALYSIS_TYPES else None


def _has_game_row_context(evidence: GameEvidence) -> bool:
    if getattr(evidence, "game_row_found", False):
        return True

    game_id = getattr(evidence, "game_id", None)
    game_date = getattr(evidence, "game_date", None)
    season_year = getattr(evidence, "season_year", None)
    home_team_code = getattr(evidence, "home_team_code", None)
    away_team_code = getattr(evidence, "away_team_code", None)
    stage_label = getattr(evidence, "stage_label", "UNKNOWN")
    return bool(
        game_id
        and game_date
        and season_year
        and home_team_code
        and away_team_code
        and stage_label != "UNKNOWN"
    )


def _default_used_evidence(evidence: GameEvidence) -> List[str]:
    sources: List[str] = []
    if _has_game_row_context(evidence):
        sources.extend(["game", "kbo_seasons"])
    if evidence.stadium_name or evidence.start_time or evidence.weather:
        sources.append("game_metadata")
    if _has_confirmed_lineup_details(evidence):
        sources.append("game_lineups")
    if evidence.summary_items:
        sources.append("game_summary")
    if evidence.series_state and evidence.stage_label != "REGULAR":
        sources.append("series_history")
    return sources


def assess_game_evidence(
    evidence: GameEvidence,
    analysis_type: str = COACH_ANALYSIS_TYPE_REVIEW,
) -> GameEvidenceAssessment:
    normalized_analysis_type = (
        _normalize_analysis_type(analysis_type) or COACH_ANALYSIS_TYPE_REVIEW
    )
    used_evidence = _default_used_evidence(evidence)
    home_pitcher_present = bool(evidence.home_pitcher)
    away_pitcher_present = bool(evidence.away_pitcher)
    lineup_announced = _has_confirmed_lineup_details(evidence)
    summary_present = bool(evidence.summary_items)
    metadata_present = bool(
        evidence.stadium_name or evidence.start_time or evidence.weather
    )
    series_required = evidence.stage_label not in {"REGULAR", "PRE", "UNKNOWN"}
    # 부분 시리즈(DB 이력 부족으로 축약)는 '확보'로 보지 않는다 → 포스트시즌 과신 방지.
    series_context_available = bool(evidence.series_state) and not (
        evidence.series_state is not None and evidence.series_state.series_state_partial
    )
    has_game_row_context = _has_game_row_context(evidence)
    missing_game_context = not bool(
        has_game_row_context
        and evidence.game_id
        and evidence.game_date
        and evidence.home_team_code
        and evidence.away_team_code
        and evidence.season_year
        and evidence.stage_label != "UNKNOWN"
    )

    root_causes: List[str] = []
    if missing_game_context:
        root_causes.append("missing_game_context")
    if not (home_pitcher_present and away_pitcher_present):
        if _is_starter_announcement_pending(evidence):
            root_causes.append(COACH_STARTER_ANNOUNCEMENT_PENDING_CODE)
        else:
            root_causes.append("missing_starters")
    if not lineup_announced:
        root_causes.append("missing_lineups")
    if normalized_analysis_type == COACH_ANALYSIS_TYPE_REVIEW and not summary_present:
        root_causes.append("missing_summary")
    if not metadata_present:
        root_causes.append("missing_metadata")
    if series_required and not series_context_available:
        root_causes.append("missing_series_context")

    ordered_root_causes = [
        code for code in COACH_EVIDENCE_ROOT_CAUSE_ORDER if code in root_causes
    ]
    if missing_game_context or not evidence.game_id:
        expected_data_quality = "insufficient"
    elif ordered_root_causes:
        expected_data_quality = "partial"
    else:
        expected_data_quality = "grounded"

    return GameEvidenceAssessment(
        used_evidence=used_evidence,
        root_causes=ordered_root_causes,
        expected_data_quality=expected_data_quality,
        home_pitcher_present=home_pitcher_present,
        away_pitcher_present=away_pitcher_present,
        lineup_announced=lineup_announced,
        summary_present=summary_present,
        metadata_present=metadata_present,
        series_context_available=series_context_available,
    )


def _grounding_evidence_score(
    assessment: GameEvidenceAssessment,
    tool_results: Dict[str, Any],
    evidence: GameEvidence,
) -> int:
    """근거 풍부도를 가중 합산한 점수.

    tool 로 실제 조회된 통계(summary=recent form, advanced)와 구조 신호(양 선발 확정,
    라인업 확정, 경기 요약)를 가중합한다. away 팀이 없으면 away 가중은 제외한다.
    """
    has_away = bool(evidence.away_team_code)
    score = 0
    if tool_results.get("home", {}).get("summary", {}).get("found"):
        score += COACH_EVIDENCE_WEIGHTS["home_summary"]
    if tool_results.get("home", {}).get("advanced", {}).get("found"):
        score += COACH_EVIDENCE_WEIGHTS["home_advanced"]
    if has_away:
        if tool_results.get("away", {}).get("summary", {}).get("found"):
            score += COACH_EVIDENCE_WEIGHTS["away_summary"]
        if tool_results.get("away", {}).get("advanced", {}).get("found"):
            score += COACH_EVIDENCE_WEIGHTS["away_advanced"]
    if assessment.home_pitcher_present and assessment.away_pitcher_present:
        score += COACH_EVIDENCE_WEIGHTS["starters_pair"]
    if assessment.lineup_announced:
        score += COACH_EVIDENCE_WEIGHTS["lineup"]
    if assessment.summary_present:
        score += COACH_EVIDENCE_WEIGHTS["summary_items"]
    return score


def _has_balanced_tool_coverage(
    tool_results: Dict[str, Any],
    evidence: GameEvidence,
) -> bool:
    """grounded 승격용 균형 조건: away 가 있으면 양 팀 모두 최소 1개 tool-found."""
    home_found = bool(
        tool_results.get("home", {}).get("summary", {}).get("found")
        or tool_results.get("home", {}).get("advanced", {}).get("found")
    )
    if not evidence.away_team_code:
        return home_found
    away_found = bool(
        tool_results.get("away", {}).get("summary", {}).get("found")
        or tool_results.get("away", {}).get("advanced", {}).get("found")
    )
    return home_found and away_found


def _determine_data_quality(
    evidence: GameEvidence,
    tool_results: Optional[Dict[str, Any]] = None,
    analysis_type: str = COACH_ANALYSIS_TYPE_REVIEW,
) -> str:
    assessment = assess_game_evidence(evidence, analysis_type=analysis_type)
    if tool_results is None:
        return assessment.expected_data_quality

    score = _grounding_evidence_score(assessment, tool_results, evidence)

    if assessment.expected_data_quality == "insufficient":
        if score >= COACH_PARTIAL_MIN_SCORE and evidence.game_id:
            return "partial"
        return "insufficient"
    if assessment.expected_data_quality == "partial":
        return "partial"
    if _is_completed_review(evidence) and not tool_results.get(
        "clutch_moments", {}
    ).get("found"):
        return "partial"
    # grounded 승격: 가중 점수 + 균형 조건(양 팀 커버리지) 모두 충족해야 함.
    if (
        evidence.game_id
        and score >= COACH_GROUNDED_MIN_SCORE
        and _has_balanced_tool_coverage(tool_results, evidence)
    ):
        return "grounded"
    return "partial"


def _downgrade_data_quality_after_failed_grounding(
    data_quality: str,
    failure_reasons: Optional[List[str]] = None,
) -> str:
    """환각성 grounding 실패로 deterministic fallback 된 경우 grounded→partial 강등.

    grounded 만 한 단계 강등하고 partial/insufficient 는 그대로 둔다(바닥 partial).
    sanitize 로 정리된(*_sanitized) 사유는 강등 트리거가 아니다.
    """
    if (
        COACH_DATA_QUALITY_RANK.get(data_quality, 1)
        < COACH_DATA_QUALITY_RANK["grounded"]
    ):
        return data_quality
    if any(
        reason in COACH_GROUNDING_HARD_FAILURE_REASONS
        for reason in (failure_reasons or [])
    ):
        return "partial"
    return data_quality


__all__ = [
    "COACH_ANALYSIS_TYPES",
    "COACH_ANALYSIS_TYPE_PREVIEW",
    "COACH_ANALYSIS_TYPE_REVIEW",
    "COACH_DATA_QUALITY_RANK",
    "COACH_EVIDENCE_ROOT_CAUSE_ORDER",
    "COACH_EVIDENCE_WEIGHTS",
    "COACH_GROUNDED_MIN_SCORE",
    "COACH_GROUNDING_HARD_FAILURE_REASONS",
    "COACH_META_DATA_QUALITIES",
    "COACH_PARTIAL_MIN_SCORE",
    "COACH_STARTER_ANNOUNCEMENT_PENDING_CODE",
    "KBO_STARTER_ANNOUNCEMENT_HOUR",
    "KBO_TIMEZONE",
    "SCHEDULED_PARTIAL_GROUNDING_REASONS",
    "_coach_now_kst",
    "_default_used_evidence",
    "_determine_data_quality",
    "_downgrade_data_quality_after_failed_grounding",
    "_grounding_evidence_score",
    "_has_balanced_tool_coverage",
    "_has_confirmed_lineup_details",
    "_has_game_row_context",
    "_is_completed_review",
    "_is_completed_review_bucket",
    "_is_scheduled_partial_context",
    "_is_starter_announcement_pending",
    "_normalize_analysis_type",
    "_normalize_game_status_bucket",
    "_normalize_raw_game_status",
    "_parse_game_date_for_announcement",
    "_parse_optional_int",
    "_starter_announcement_due_at_kst",
    "_starter_missing_reason_present",
    "assess_game_evidence",
]
