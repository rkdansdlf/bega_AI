"""Database evidence collection, series-state reconciliation, and fallback helpers for AI Coach.

Extracted from ``app/routers/coach.py`` (PR 3B). Re-exported from
``app/routers/coach.py`` so existing callers and tests keep working unchanged.
"""

from __future__ import annotations

import json
import logging
from datetime import date as date_cls, datetime
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from psycopg_pool import AsyncConnectionPool

from ..core.baseball_query import fetch_baseball_all, fetch_baseball_one
from ..deps import raise_baseball_connection_unavailable_if_needed
from ..tools.team_code_resolver import CANONICAL_CODES, TeamCodeResolver
from .evidence_assessment import (
    _default_used_evidence,
    _normalize_game_status_bucket,
    _parse_optional_int,
)
from .models import EvidenceSeriesState, GameEvidence

if TYPE_CHECKING:
    from ..contracts.stream_requests import CoachAnalyzeRequest as AnalyzeRequest

logger = logging.getLogger(__name__)

LEAGUE_TYPE_CODE_TO_STAGE: Dict[int, str] = {
    0: "REGULAR",
    1: "PRE",
    2: "WC",
    3: "SEMI_PO",
    4: "PO",
    5: "KS",
}
STAGE_TO_LEAGUE_TYPE_CODE: Dict[str, int] = {
    stage: code for code, stage in LEAGUE_TYPE_CODE_TO_STAGE.items()
}
STAGE_TO_ROUND_DISPLAY: Dict[str, str] = {
    "REGULAR": "정규시즌",
    "PRE": "시범경기",
    "WC": "와일드카드",
    "SEMI_PO": "준플레이오프",
    "PO": "플레이오프",
    "KS": "한국시리즈",
}
UNANNOUNCED_PITCHER_LABELS = {
    "발표 전",
    "발표전",
    "미정",
    "선발 발표 전",
    "선발발표전",
    "선발 미정",
    "선발미정",
    "선발 미발표",
    "선발미발표",
    "TBD",
    "N/A",
    "-",
}


def _normalize_stage_label(
    league_type_code: Optional[int], round_hint: Optional[str] = None
) -> str:
    if round_hint:
        normalized_hint = str(round_hint).strip().upper()
        if normalized_hint in {"PRE", "PRESEASON", "시범경기"}:
            return "PRE"
        if normalized_hint in {"KS", "KOREAN_SERIES", "한국시리즈"}:
            return "KS"
        if normalized_hint in {"PO", "PLAYOFF", "플레이오프"}:
            return "PO"
        if normalized_hint in {"SEMI_PO", "SEMIPO", "준플레이오프", "준PO", "DS"}:
            return "SEMI_PO"
        if normalized_hint in {"WC", "WILD_CARD", "와일드카드"}:
            return "WC"
        if normalized_hint in {"REGULAR", "정규시즌"}:
            return "REGULAR"
    return LEAGUE_TYPE_CODE_TO_STAGE.get(int(league_type_code or 0), "UNKNOWN")


def _resolve_league_type_code_hint(
    league_context: Optional[Dict[str, Any]],
) -> Optional[int]:
    context = league_context or {}
    explicit_code = _parse_optional_int(context.get("league_type_code"))
    if explicit_code is not None:
        return explicit_code

    stage_label = _normalize_stage_label(
        None,
        context.get("stage_label") or context.get("round"),
    )
    if stage_label in STAGE_TO_LEAGUE_TYPE_CODE:
        return STAGE_TO_LEAGUE_TYPE_CODE[stage_label]

    league_type = str(context.get("league_type") or "").strip().upper()
    if league_type == "PRE":
        return 1
    if league_type == "REGULAR":
        return 0
    return None


def _round_display_for_stage(stage_label: str) -> str:
    return STAGE_TO_ROUND_DISPLAY.get(stage_label, "경기")


def _normalize_name_token(value: Optional[str]) -> Optional[str]:
    normalized = " ".join(str(value or "").split()).strip()
    return normalized or None


def _normalize_pitcher_name_token(value: Optional[str]) -> Optional[str]:
    normalized = _normalize_name_token(value)
    if not normalized:
        return None
    normalized_key = normalized.upper()
    compact_key = "".join(normalized_key.split())
    if (
        normalized_key in UNANNOUNCED_PITCHER_LABELS
        or compact_key in UNANNOUNCED_PITCHER_LABELS
    ):
        return None
    return normalized


def _clean_summary_text(value: Optional[str]) -> Optional[str]:
    text = " ".join(str(value or "").split()).strip()
    return text or None


def _looks_like_structured_json_text(value: Optional[str]) -> bool:
    text = _clean_summary_text(value)
    if not text or text[0] not in {"{", "["}:
        return False
    try:
        parsed = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return False
    return isinstance(parsed, (dict, list))


def _format_game_summary_item(
    summary_type: Optional[str],
    player_name: Optional[str],
    detail_text: Optional[str],
) -> Optional[str]:
    summary_label = _clean_summary_text(summary_type)
    player = _normalize_name_token(player_name)
    if _looks_like_structured_json_text(detail_text):
        return None
    detail = _clean_summary_text(detail_text)

    if detail and player and detail.startswith(player):
        detail = detail[len(player) :].strip()
        detail = detail.lstrip("/-:")
        detail = detail.strip()

    parts: List[str] = []
    if summary_label:
        parts.append(summary_label)
    if player:
        parts.append(player)

    base = " ".join(parts).strip()
    if detail:
        if detail.startswith("("):
            return _clean_summary_text(f"{base} {detail}")
        if "(" in detail and ")" in detail:
            return _clean_summary_text(f"{base} {detail}" if base else detail)
        return _clean_summary_text(f"{base} ({detail})" if base else detail)
    return base or None


def _format_game_summary_items(
    rows: List[Dict[str, Any]],
    *,
    limit: int = 6,
) -> List[str]:
    items: List[str] = []
    for row in rows or []:
        text = _format_game_summary_item(
            row.get("summary_type"),
            row.get("player_name"),
            row.get("detail_text"),
        )
        if not text:
            continue
        items.append(text)
        if len(items) >= limit:
            break
    return items


def _has_canonical_game_team_pair(
    home_team_code: Optional[str], away_team_code: Optional[str]
) -> bool:
    return bool(home_team_code in CANONICAL_CODES and away_team_code in CANONICAL_CODES)


def _parse_iso_date(value: Optional[str]) -> Optional[date_cls]:
    normalized = str(value or "").strip()
    if not normalized:
        return None
    try:
        return datetime.strptime(normalized[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def _build_fallback_evidence(
    payload: "AnalyzeRequest",
    year: int,
    home_team_code: str,
    away_team_code: Optional[str],
    home_team_name: str,
    away_team_name: Optional[str],
) -> GameEvidence:
    league_context = payload.league_context or {}
    stage_label = _normalize_stage_label(
        league_context.get("league_type_code"),
        league_context.get("stage_label") or league_context.get("round"),
    )
    round_display = _round_display_for_stage(stage_label)
    game_status = _normalize_name_token(league_context.get("game_status")) or "UNKNOWN"
    game_status_bucket = _normalize_game_status_bucket(game_status)
    home_pitcher = _normalize_pitcher_name_token(league_context.get("home_pitcher"))
    away_pitcher = _normalize_pitcher_name_token(league_context.get("away_pitcher"))
    lineup_announced = bool(league_context.get("lineup_announced"))
    evidence = GameEvidence(
        game_id=payload.game_id,
        season_year=year,
        season_id=_parse_optional_int(league_context.get("season")),
        game_date=str(league_context.get("game_date") or "").strip() or None,
        game_status=game_status,
        game_status_bucket=game_status_bucket,
        home_team_code=home_team_code,
        away_team_code=away_team_code,
        home_team_name=home_team_name,
        away_team_name=away_team_name or "상대 팀",
        league_type_code=_parse_optional_int(league_context.get("league_type_code")),
        stage_label=stage_label,
        round_display=round_display,
        stage_game_no_hint=_parse_optional_int(
            league_context.get("series_game_no") or league_context.get("game_no")
        ),
        home_pitcher=home_pitcher,
        away_pitcher=away_pitcher,
        lineup_announced=lineup_announced,
    )
    evidence.used_evidence = _default_used_evidence(evidence)
    if evidence.stage_label != "REGULAR":
        evidence.series_state = EvidenceSeriesState(
            stage_label=evidence.stage_label,
            round_display=evidence.round_display,
            game_no=evidence.stage_game_no_hint,
        )
    return evidence


async def _fetch_series_state(
    conn: Any,
    evidence: GameEvidence,
) -> Optional[EvidenceSeriesState]:
    if not evidence.game_id or evidence.stage_label in {"REGULAR", "PRE", "UNKNOWN"}:
        return None

    previous_game_date = _parse_iso_date(evidence.game_date) or evidence.game_date
    previous_games = await fetch_baseball_all(
        conn,
        """
            SELECT
                g.game_id,
                g.game_date,
                UPPER(TRIM(COALESCE(g.home_team, ''))) AS home_team_code,
                UPPER(TRIM(COALESCE(g.away_team, ''))) AS away_team_code,
                g.home_score,
                g.away_score
            FROM game g
            LEFT JOIN kbo_seasons ks ON g.season_id = ks.season_id
            WHERE COALESCE(ks.season_year, CAST(EXTRACT(YEAR FROM g.game_date) AS INTEGER)) = %s
              AND COALESCE(ks.league_type_code, 0) = %s
              AND (
                (
                  UPPER(TRIM(COALESCE(g.home_team, ''))) = UPPER(TRIM(%s))
                  AND UPPER(TRIM(COALESCE(g.away_team, ''))) = UPPER(TRIM(%s))
                )
                OR (
                  UPPER(TRIM(COALESCE(g.home_team, ''))) = UPPER(TRIM(%s))
                  AND UPPER(TRIM(COALESCE(g.away_team, ''))) = UPPER(TRIM(%s))
                )
              )
              AND (
                UPPER(TRIM(COALESCE(g.game_status, ''))) IN ('COMPLETED', 'DRAW', 'FINAL', 'FINISHED', 'DONE', 'END', 'E', 'F', 'TIE', 'D')
                OR (g.home_score IS NOT NULL AND g.away_score IS NOT NULL)
              )
              AND (
                g.game_date < %s
                OR (g.game_date = %s AND g.game_id < %s)
              )
            ORDER BY g.game_date ASC NULLS LAST, g.game_id ASC
            """,
        (
            evidence.season_year,
            evidence.league_type_code,
            evidence.home_team_code,
            evidence.away_team_code,
            evidence.away_team_code,
            evidence.home_team_code,
            previous_game_date,
            previous_game_date,
            evidence.game_id,
        ),
    )
    actual_previous_games = len(previous_games)
    expected_previous_games = actual_previous_games
    game_no = actual_previous_games + 1
    hint_mismatch = False
    if evidence.stage_game_no_hint is not None:
        expected_previous_games = max(int(evidence.stage_game_no_hint) - 1, 0)
        game_no = evidence.stage_game_no_hint
        hint_mismatch = actual_previous_games != expected_previous_games

    confirmed_previous_games = min(actual_previous_games, expected_previous_games)
    home_team_wins = 0
    away_team_wins = 0
    home_team_code = str(evidence.home_team_code or "").strip().upper()
    away_team_code = str(evidence.away_team_code or "").strip().upper()
    for previous_game in previous_games[:confirmed_previous_games]:
        db_home_team_code = previous_game.get("home_team_code")
        db_away_team_code = previous_game.get("away_team_code")
        home_score = previous_game.get("home_score")
        away_score = previous_game.get("away_score")
        if home_score is None or away_score is None or home_score == away_score:
            continue
        winner_code = (
            str(db_home_team_code or "").strip().upper()
            if home_score > away_score
            else str(db_away_team_code or "").strip().upper()
        )
        if winner_code == home_team_code:
            home_team_wins += 1
        elif winner_code == away_team_code:
            away_team_wins += 1

    return EvidenceSeriesState(
        stage_label=evidence.stage_label,
        round_display=evidence.round_display,
        game_no=game_no,
        previous_games=expected_previous_games,
        confirmed_previous_games=confirmed_previous_games,
        home_team_wins=home_team_wins,
        away_team_wins=away_team_wins,
        series_state_partial=hint_mismatch,
        series_state_hint_mismatch=hint_mismatch,
    )


def _reconcile_series_state_with_hint(
    series_state: Optional[EvidenceSeriesState],
    evidence: GameEvidence,
) -> Optional[EvidenceSeriesState]:
    if evidence.stage_game_no_hint is None:
        return series_state

    expected_previous_games = max(int(evidence.stage_game_no_hint) - 1, 0)
    if series_state is None:
        return EvidenceSeriesState(
            stage_label=evidence.stage_label,
            round_display=evidence.round_display,
            game_no=evidence.stage_game_no_hint,
            previous_games=expected_previous_games,
            confirmed_previous_games=0,
            series_state_partial=expected_previous_games > 0,
            series_state_hint_mismatch=expected_previous_games > 0,
        )

    confirmed_previous_games = min(
        int(series_state.confirmed_previous_games or series_state.previous_games or 0),
        expected_previous_games,
    )
    hint_mismatch = (
        series_state.game_no != evidence.stage_game_no_hint
        or int(series_state.previous_games or 0) != expected_previous_games
    )
    if hint_mismatch:
        logger.info(
            "[Coach] Reconciled postseason series hint game_id=%s db_game_no=%s hint=%s db_previous=%s expected_previous=%s",
            evidence.game_id,
            series_state.game_no,
            evidence.stage_game_no_hint,
            series_state.previous_games,
            expected_previous_games,
        )
    series_state.game_no = evidence.stage_game_no_hint
    series_state.previous_games = expected_previous_games
    series_state.confirmed_previous_games = confirmed_previous_games
    series_state.series_state_hint_mismatch = (
        series_state.series_state_hint_mismatch
        or confirmed_previous_games != expected_previous_games
    )
    series_state.series_state_partial = (
        series_state.series_state_partial or series_state.series_state_hint_mismatch
    )
    return series_state


async def _collect_game_evidence(
    pool: AsyncConnectionPool,
    payload: "AnalyzeRequest",
    *,
    year: int,
    home_team_code: str,
    away_team_code: Optional[str],
    home_team_name: str,
    away_team_name: Optional[str],
    team_resolver: TeamCodeResolver,
) -> GameEvidence:
    fallback = _build_fallback_evidence(
        payload,
        year,
        home_team_code,
        away_team_code,
        home_team_name,
        away_team_name,
    )
    if not payload.game_id:
        return fallback

    try:
        league_context = payload.league_context or {}
        async with pool.connection() as conn:
            game_row = await fetch_baseball_one(
                conn,
                """
                SELECT
                    g.game_id,
                    g.game_date,
                    g.game_status,
                    g.home_team,
                    g.away_team,
                    g.home_pitcher,
                    g.away_pitcher,
                    g.season_id,
                    g.home_score,
                    g.away_score,
                    COALESCE(ks.season_year, CAST(EXTRACT(YEAR FROM g.game_date) AS INTEGER)) AS season_year,
                    COALESCE(ks.league_type_code, 0) AS league_type_code,
                    gm.stadium_name,
                    gm.start_time,
                    gm.weather
                FROM game g
                LEFT JOIN kbo_seasons ks ON g.season_id = ks.season_id
                LEFT JOIN game_metadata gm ON g.game_id = gm.game_id
                WHERE g.game_id = %s
                LIMIT 1
                """,
                (payload.game_id,),
            )

            if not game_row:
                return fallback

            home_code = team_resolver.resolve_canonical(
                game_row["home_team"] or home_team_code, year
            )
            away_code_raw = game_row["away_team"] or away_team_code
            away_code = (
                team_resolver.resolve_canonical(away_code_raw, year)
                if away_code_raw
                else away_team_code
            )
            if not _has_canonical_game_team_pair(home_code, away_code):
                logger.warning(
                    "[Coach] Ignoring non-canonical game row game_id=%s raw_home=%s raw_away=%s resolved_home=%s resolved_away=%s",
                    payload.game_id,
                    game_row.get("home_team"),
                    game_row.get("away_team"),
                    home_code,
                    away_code,
                )
                return fallback
            hint_league_type_code = _resolve_league_type_code_hint(league_context)
            db_league_type_code = int(game_row.get("league_type_code") or 0)
            effective_league_type_code = db_league_type_code
            if (
                hint_league_type_code is not None
                and hint_league_type_code != db_league_type_code
            ):
                logger.info(
                    "[Coach] Overriding league_type_code from request hint game_id=%s db=%s hint=%s",
                    payload.game_id,
                    db_league_type_code,
                    hint_league_type_code,
                )
                effective_league_type_code = hint_league_type_code
            stage_label = _normalize_stage_label(
                effective_league_type_code,
                league_context.get("stage_label")
                or league_context.get("round")
                or league_context.get("league_type"),
            )
            home_score = _parse_optional_int(game_row.get("home_score"))
            away_score = _parse_optional_int(game_row.get("away_score"))
            resolved_game_status = str(game_row.get("game_status") or "UNKNOWN")
            resolved_game_status_bucket = _normalize_game_status_bucket(
                resolved_game_status
            )
            if (
                resolved_game_status_bucket == "UNKNOWN"
                and home_score is not None
                and away_score is not None
            ):
                resolved_game_status = "COMPLETED"
                resolved_game_status_bucket = "COMPLETED"
            winning_team_code: Optional[str] = None
            if (
                home_score is not None
                and away_score is not None
                and home_score != away_score
            ):
                winning_team_code = home_code if home_score > away_score else away_code
            evidence = GameEvidence(
                game_id=game_row["game_id"],
                game_row_found=True,
                season_year=int(game_row["season_year"] or year),
                season_id=game_row.get("season_id"),
                game_date=(
                    game_row["game_date"].strftime("%Y-%m-%d")
                    if hasattr(game_row.get("game_date"), "strftime")
                    else _normalize_name_token(game_row.get("game_date"))
                ),
                game_status=resolved_game_status,
                game_status_bucket=resolved_game_status_bucket,
                home_team_code=home_code,
                away_team_code=away_code,
                home_team_name=team_resolver.display_name(home_code),
                away_team_name=(
                    team_resolver.display_name(away_code)
                    if away_code
                    else (away_team_name or "상대 팀")
                ),
                league_type_code=effective_league_type_code,
                stage_label=stage_label,
                round_display=_round_display_for_stage(stage_label),
                stage_game_no_hint=_parse_optional_int(
                    league_context.get("series_game_no")
                    or league_context.get("game_no")
                ),
                home_score=home_score,
                away_score=away_score,
                winning_team_code=winning_team_code,
                winning_team_name=(
                    team_resolver.display_name(winning_team_code)
                    if winning_team_code
                    else None
                ),
                home_pitcher=_normalize_name_token(game_row.get("home_pitcher"))
                or fallback.home_pitcher,
                away_pitcher=_normalize_name_token(game_row.get("away_pitcher"))
                or fallback.away_pitcher,
                stadium_name=_normalize_name_token(game_row.get("stadium_name")),
                start_time=(
                    game_row["start_time"].strftime("%H:%M")
                    if hasattr(game_row.get("start_time"), "strftime")
                    else _normalize_name_token(game_row.get("start_time"))
                ),
                weather=_normalize_name_token(game_row.get("weather")),
            )

            lineup_rows = await fetch_baseball_all(
                conn,
                """
                SELECT team_code, player_name, batting_order, is_starter
                FROM game_lineups
                WHERE game_id = %s
                ORDER BY team_code, batting_order ASC NULLS LAST, player_name ASC
                """,
                (payload.game_id,),
            )
            for lineup_row in lineup_rows or []:
                if not _is_starter_flag(lineup_row.get("is_starter")):
                    continue
                team_code = team_resolver.resolve_canonical(
                    lineup_row["team_code"], evidence.season_year
                )
                player_name = _normalize_name_token(lineup_row.get("player_name"))
                if not player_name:
                    continue
                if team_code == evidence.home_team_code:
                    evidence.home_lineup.append(player_name)
                elif team_code == evidence.away_team_code:
                    evidence.away_lineup.append(player_name)
            evidence.lineup_announced = bool(
                evidence.home_lineup or evidence.away_lineup
            ) or bool(league_context.get("lineup_announced"))

            summary_rows = await fetch_baseball_all(
                conn,
                """
                SELECT summary_type, player_name, detail_text
                FROM game_summary
                WHERE game_id = %s
                ORDER BY id ASC
                LIMIT 30
                """,
                (payload.game_id,),
            )
            evidence.summary_items = _format_game_summary_items(summary_rows or [])

            evidence.series_state = _reconcile_series_state_with_hint(
                await _fetch_series_state(conn, evidence),
                evidence,
            )

            evidence.used_evidence = _default_used_evidence(evidence)
            return evidence
    except Exception as exc:
        logger.warning(
            "[Coach] Failed to collect game evidence for %s (error_type=%s)",
            payload.game_id,
            type(exc).__name__,
        )
        raise_baseball_connection_unavailable_if_needed(exc)
        raise


def _is_starter_flag(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().upper() in {"1", "T", "TRUE", "Y", "YES"}
    return value is True or value == 1


__all__ = [
    "LEAGUE_TYPE_CODE_TO_STAGE",
    "STAGE_TO_LEAGUE_TYPE_CODE",
    "STAGE_TO_ROUND_DISPLAY",
    "UNANNOUNCED_PITCHER_LABELS",
    "_build_fallback_evidence",
    "_clean_summary_text",
    "_collect_game_evidence",
    "_fetch_series_state",
    "_format_game_summary_item",
    "_format_game_summary_items",
    "_has_canonical_game_team_pair",
    "_is_starter_flag",
    "_looks_like_structured_json_text",
    "_normalize_name_token",
    "_normalize_pitcher_name_token",
    "_normalize_stage_label",
    "_parse_iso_date",
    "_reconcile_series_state_with_hint",
    "_resolve_league_type_code_hint",
    "_round_display_for_stage",
]
