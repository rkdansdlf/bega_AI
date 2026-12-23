"""Manual baseball-data request & stage-context validation helpers for AI Coach.

Extracted from ``app/routers/coach.py`` (PR 4). Re-exported from
``app/routers/coach.py`` so existing callers and tests keep working unchanged.
"""

from __future__ import annotations

import logging
from datetime import date as date_cls, datetime
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Set

from psycopg_pool import AsyncConnectionPool

from ..core.baseball_query import fetch_baseball_one
from ..deps import raise_baseball_connection_unavailable_if_needed
from .evidence_assessment import (
    COACH_ANALYSIS_TYPE_REVIEW,
    _has_game_row_context,
    _is_starter_announcement_pending,
    _normalize_analysis_type,
    _normalize_game_status_bucket,
    _parse_optional_int,
)
from .evidence_collector import _parse_iso_date
from .models import GameEvidence, GameEvidenceAssessment

if TYPE_CHECKING:
    from ..contracts.stream_requests import CoachAnalyzeRequest as AnalyzeRequest

logger = logging.getLogger(__name__)

MANUAL_BASEBALL_DATA_REQUIRED_CODE = "MANUAL_BASEBALL_DATA_REQUIRED"
BASEBALL_DATA_SYNC_REQUIRED_CODE = "BASEBALL_DATA_SYNC_REQUIRED"
BASEBALL_DATA_SYNC_EXTERNAL_SOURCE = "trusted_baseball_data_project"
BASEBALL_DATA_SYNC_HANDOFF = "external_trusted_baseball_data_sync"
BASEBALL_DATA_SYNC_REQUIRED_FIELDS_BY_MISSING_KEY: Dict[str, Sequence[str]] = {
    "game_id": ("game.game_id",),
    "game_date": ("game.game_date",),
    "season_league_context": (
        "game.season_id",
        "game.season_year",
        "game.league_type_code",
    ),
    "game_status": ("game.game_status",),
    "final_score": ("game.home_score", "game.away_score"),
    "starters": ("game.home_pitcher", "game.away_pitcher"),
    "lineup": (
        "game_lineups.team_code",
        "game_lineups.batting_order",
        "game_lineups.player_name",
    ),
}


def _manual_data_missing_item(
    key: str,
    label: str,
    reason: str,
    expected_format: str,
) -> Dict[str, str]:
    return {
        "key": key,
        "label": label,
        "reason": reason,
        "expected_format": expected_format,
    }


def _baseball_data_sync_required_fields(item: Dict[str, str]) -> List[str]:
    key = str(item.get("key") or "").strip()
    mapped = BASEBALL_DATA_SYNC_REQUIRED_FIELDS_BY_MISSING_KEY.get(key)
    if mapped:
        return [str(field) for field in mapped]
    expected_format = str(item.get("expected_format") or "").strip()
    if expected_format:
        return [part.strip() for part in expected_format.split(",") if part.strip()]
    return [key] if key else []


def _build_baseball_data_sync_request(
    *,
    request_game_id: Optional[str],
    request_game_date: Optional[date_cls],
    season_year: Optional[int],
    home_team_id: Optional[str],
    away_team_id: Optional[str],
    stage_label: str,
    analysis_type: str,
    missing_items: Sequence[Dict[str, str]],
) -> Dict[str, Any]:
    request_identity = (
        request_game_id
        or (request_game_date.isoformat() if request_game_date is not None else "")
        or "unknown"
    )
    return {
        "code": BASEBALL_DATA_SYNC_REQUIRED_CODE,
        "requestId": f"coach:{request_identity}:{analysis_type}",
        "consumer": "ai_coach",
        "scope": "coach.analyze",
        "analysisType": analysis_type,
        "targetSource": BASEBALL_DATA_SYNC_EXTERNAL_SOURCE,
        "handoff": BASEBALL_DATA_SYNC_HANDOFF,
        "blocking": True,
        "entity": {
            "gameId": request_game_id,
            "gameDate": (
                request_game_date.isoformat() if request_game_date is not None else None
            ),
            "seasonYear": season_year,
            "homeTeamId": home_team_id,
            "awayTeamId": away_team_id,
            "stage": stage_label,
        },
        "missingItems": [
            {
                "key": str(item.get("key") or ""),
                "label": str(item.get("label") or ""),
                "reason": str(item.get("reason") or ""),
                "expectedFormat": str(item.get("expected_format") or ""),
                "requiredFields": _baseball_data_sync_required_fields(item),
            }
            for item in missing_items
        ],
    }


async def _lookup_stage_start_date(
    pool: AsyncConnectionPool,
    *,
    season_year: int,
    league_type_code: int,
) -> Optional[date_cls]:
    try:
        async with pool.connection() as conn:
            row = await fetch_baseball_one(
                conn,
                """
                SELECT start_date
                FROM kbo_seasons
                WHERE season_year = %s
                  AND league_type_code = %s
                  AND start_date IS NOT NULL
                ORDER BY season_id DESC
                LIMIT 1
                """,
                (season_year, league_type_code),
            )
            if row and row.get("start_date") is not None:
                start_date = row["start_date"]
                if hasattr(start_date, "date"):
                    return start_date.date()
                return start_date

            fallback_row = await fetch_baseball_one(
                conn,
                """
                SELECT MIN(g.game_date) AS start_date
                FROM game g
                LEFT JOIN kbo_seasons ks ON g.season_id = ks.season_id
                WHERE COALESCE(ks.season_year, CAST(EXTRACT(YEAR FROM g.game_date) AS INTEGER)) = %s
                  AND COALESCE(ks.league_type_code, 0) = %s
                """,
                (season_year, league_type_code),
            )
            if fallback_row and fallback_row.get("start_date") is not None:
                start_date = fallback_row["start_date"]
                if hasattr(start_date, "date"):
                    return start_date.date()
                return start_date
    except Exception as exc:
        logger.warning(
            "[Coach] Failed to look up stage start date season_year=%s league_type_code=%s error_type=%s",
            season_year,
            league_type_code,
            type(exc).__name__,
        )
        raise_baseball_connection_unavailable_if_needed(exc)
        raise


async def _has_stage_context_mismatch(
    pool: AsyncConnectionPool,
    evidence: GameEvidence,
    game_date: Optional[date_cls],
) -> bool:
    league_type_code = _parse_optional_int(getattr(evidence, "league_type_code", None))
    season_year = _parse_optional_int(getattr(evidence, "season_year", None))
    if (
        league_type_code is None
        or league_type_code < 2
        or league_type_code > 5
        or game_date is None
        or season_year is None
    ):
        return False

    stage_start = await _lookup_stage_start_date(
        pool,
        season_year=season_year,
        league_type_code=league_type_code,
    )
    if stage_start is not None:
        return game_date < stage_start
    return game_date.month < 9


def _is_past_game_missing_final_state(
    game_date: Optional[date_cls],
    game_status: str,
    *,
    home_score: Optional[int] = None,
    away_score: Optional[int] = None,
) -> bool:
    if game_date is None or game_date >= datetime.now().date():
        return False

    normalized_status = str(game_status or "").strip().upper()
    scores_present = home_score is not None and away_score is not None
    if normalized_status in {
        "COMPLETED",
        "FINAL",
        "FINISHED",
        "DONE",
        "END",
        "E",
        "F",
        "DRAW",
        "TIE",
    }:
        return not scores_present
    return normalized_status in {
        "",
        "UNKNOWN",
        "SCHEDULED",
        "LIVE",
        "IN_PROGRESS",
        "INPROGRESS",
        "DELAYED",
        "SUSPENDED",
    }


async def _build_manual_data_request(
    pool: AsyncConnectionPool,
    payload: "AnalyzeRequest",
    evidence: GameEvidence,
    assessment: GameEvidenceAssessment,
    analysis_type: str = COACH_ANALYSIS_TYPE_REVIEW,
) -> Optional[Dict[str, Any]]:
    normalized_analysis_type = (
        _normalize_analysis_type(analysis_type) or COACH_ANALYSIS_TYPE_REVIEW
    )
    missing_items: List[Dict[str, str]] = []
    seen_keys: Set[str] = set()

    def add_item(
        key: str,
        label: str,
        reason: str,
        expected_format: str,
    ) -> None:
        if key in seen_keys:
            return
        seen_keys.add(key)
        missing_items.append(
            _manual_data_missing_item(key, label, reason, expected_format)
        )

    evidence_game_id = getattr(evidence, "game_id", None)
    evidence_game_date = getattr(evidence, "game_date", None)
    evidence_season_year = getattr(evidence, "season_year", None)
    evidence_home_team_code = getattr(evidence, "home_team_code", None)
    evidence_away_team_code = getattr(evidence, "away_team_code", None)
    evidence_stage_label = getattr(evidence, "stage_label", "UNKNOWN")
    evidence_game_status = str(getattr(evidence, "game_status", "UNKNOWN"))
    evidence_home_score = getattr(evidence, "home_score", None)
    evidence_away_score = getattr(evidence, "away_score", None)
    parsed_evidence_season_year = _parse_optional_int(evidence_season_year)

    request_game_id = str(payload.game_id or evidence_game_id or "").strip() or None
    request_game_date = _parse_iso_date(
        evidence_game_date or (payload.league_context or {}).get("game_date")
    )
    has_game_row = _has_game_row_context(evidence)
    missing_game_row = not has_game_row
    season_year_for_context = (
        parsed_evidence_season_year if request_game_date is not None else None
    )
    stage_context_mismatch = (
        request_game_date is not None
        and (
            season_year_for_context is None
            or season_year_for_context != request_game_date.year
        )
    ) or await _has_stage_context_mismatch(pool, evidence, request_game_date)
    missing_final_state = _is_past_game_missing_final_state(
        request_game_date,
        evidence_game_status,
        home_score=evidence_home_score,
        away_score=evidence_away_score,
    )
    missing_critical_context = not bool(
        has_game_row
        and request_game_date
        and evidence_home_team_code
        and evidence_away_team_code
        and evidence_stage_label != "UNKNOWN"
    )

    if missing_game_row:
        add_item(
            "game_id",
            "경기 ID",
            "요청한 경기의 game row가 없어 분석 대상을 식별할 수 없습니다.",
            "예: 20260405HHOB0",
        )
        add_item(
            "game_date",
            "경기 날짜",
            "요청한 경기의 일정 날짜가 필요합니다.",
            "YYYY-MM-DD",
        )

    if stage_context_mismatch or missing_critical_context:
        add_item(
            "season_league_context",
            "시즌/리그 구분",
            "시즌 연도 또는 리그 단계가 경기 날짜와 맞지 않아 경기 단계를 확정할 수 없습니다.",
            "season_id, season_year, league_type_code",
        )

    if normalized_analysis_type == COACH_ANALYSIS_TYPE_REVIEW and missing_final_state:
        add_item(
            "game_status",
            "경기 상태",
            "과거 경기의 상태가 종료 기준으로 확정되지 않았습니다.",
            "SCHEDULED, COMPLETED, CANCELLED 등",
        )
        add_item(
            "final_score",
            "최종 점수",
            "과거 경기의 최종 점수가 비어 있습니다.",
            "home_score, away_score",
        )

    if missing_game_row or missing_critical_context:
        home_pitcher_present = bool(getattr(assessment, "home_pitcher_present", False))
        away_pitcher_present = bool(getattr(assessment, "away_pitcher_present", False))
        lineup_announced = bool(getattr(assessment, "lineup_announced", False))
        if not (home_pitcher_present and away_pitcher_present):
            add_item(
                "starters",
                "선발 정보",
                "분석에 필요한 선발 정보가 부족합니다.",
                "home_pitcher, away_pitcher",
            )
        if not lineup_announced:
            add_item(
                "lineup",
                "라인업",
                "분석에 필요한 선발 라인업 정보가 부족합니다.",
                "team_code, batting_order, player_name",
            )
    elif (
        normalized_analysis_type == COACH_ANALYSIS_TYPE_REVIEW
        and _normalize_game_status_bucket(evidence_game_status) == "SCHEDULED"
        and not _is_starter_announcement_pending(evidence)
        and not (assessment.home_pitcher_present and assessment.away_pitcher_present)
    ):
        add_item(
            "starters",
            "선발 정보",
            "선발 발표 예정 시간(경기 전일 18시)이 지났으나 선발 정보가 입력되지 않았습니다.",
            "home_pitcher, away_pitcher",
        )

    if not missing_items:
        return None

    identifier_parts: List[str] = []
    if request_game_id:
        identifier_parts.append(f"경기 ID={request_game_id}")
    if request_game_date is not None:
        identifier_parts.append(f"날짜={request_game_date.isoformat()}")
    identifier_parts.extend(
        f"{item['label']}({item['reason']})" for item in missing_items
    )

    logger.warning(
        "[Coach] manual_data_required scope=%s game_id=%s missing_keys=%s",
        "coach.analyze",
        request_game_id,
        [item["key"] for item in missing_items],
    )
    data_sync_request = _build_baseball_data_sync_request(
        request_game_id=request_game_id,
        request_game_date=request_game_date,
        season_year=parsed_evidence_season_year,
        home_team_id=evidence_home_team_code,
        away_team_id=evidence_away_team_code,
        stage_label=evidence_stage_label,
        analysis_type=normalized_analysis_type,
        missing_items=missing_items,
    )
    return {
        "scope": "coach.analyze",
        "missingItems": missing_items,
        "operatorMessage": "다음 야구 데이터가 필요합니다: "
        + ", ".join(identifier_parts),
        "blocking": True,
        "code": MANUAL_BASEBALL_DATA_REQUIRED_CODE,
        "dataSyncRequired": True,
        "dataSyncCode": BASEBALL_DATA_SYNC_REQUIRED_CODE,
        "externalSource": BASEBALL_DATA_SYNC_EXTERNAL_SOURCE,
        "dataSyncRequest": data_sync_request,
    }


__all__ = [
    "BASEBALL_DATA_SYNC_EXTERNAL_SOURCE",
    "BASEBALL_DATA_SYNC_HANDOFF",
    "BASEBALL_DATA_SYNC_REQUIRED_CODE",
    "BASEBALL_DATA_SYNC_REQUIRED_FIELDS_BY_MISSING_KEY",
    "COACH_ANALYSIS_TYPE_REVIEW",
    "MANUAL_BASEBALL_DATA_REQUIRED_CODE",
    "_baseball_data_sync_required_fields",
    "_build_baseball_data_sync_request",
    "_build_manual_data_request",
    "_has_stage_context_mismatch",
    "_is_past_game_missing_final_state",
    "_lookup_stage_start_date",
    "_manual_data_missing_item",
]
