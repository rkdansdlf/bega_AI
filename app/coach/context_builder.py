"""Query construction, parallel tool execution, prompt assembly, and context formatting for coach analysis."""

from __future__ import annotations

import logging
import asyncio
import os
import re
from datetime import datetime
from fastapi import HTTPException
from psycopg_pool import AsyncConnectionPool
from time import perf_counter
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from ..core.baseball_query import fetch_baseball_one
from ..core.prompts import (
    COACH_PROMPT_V2_DYNAMIC_TEMPLATE,
    COACH_PROMPT_V2_STATIC,
)
from ..deps import raise_baseball_connection_unavailable_if_needed
from ..schemas.coach_tool_payload import CoachTeamPayload
from .cache import COACH_TOOL_FETCH_FAILED_CODE
from .evidence_assessment import _normalize_game_status_bucket
from .evidence_collector import _normalize_name_token
from .fact_sheet import (
    _HISTORICAL_SEASON_METRICS_CAVEAT,
    _clutch_moments,
    _form_status_label,
    _format_clutch_fact,
    _format_starter_pitcher_stats_summary,
    _has_season_cumulative_team_metrics,
    _matchup_is_partial,
)
from .models import GameEvidence

if TYPE_CHECKING:
    from ..routers.coach import AnalyzeRequest

logger = logging.getLogger(__name__)


def _coach_router() -> Any:
    from ..routers import coach as _coach

    return _coach


TRUTHY_ENV_VALUES = {"1", "true", "yes", "on"}


def _read_flag_env(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() in TRUTHY_ENV_VALUES


def _read_int_env(name: str, default: str) -> int:
    raw = os.getenv(name, default).strip()
    try:
        return int(raw)
    except ValueError:
        return int(default)


def _coach_prompt_cache_enabled() -> bool:
    return _read_flag_env("COACH_PROMPT_CACHE_ENABLED", "1")


def _coach_prompt_cache_min_static_chars() -> int:
    return _read_int_env("COACH_PROMPT_CACHE_MIN_STATIC_CHARS", "3000")


def _coach_payload_compression_enabled() -> bool:
    """``_execute_coach_tools_parallel`` 결과를 ``CoachTeamPayload``로 압축할지.

    기본 활성화. 회귀 발견 시 ``COACH_PAYLOAD_COMPRESSION_ENABLED=0``로 옵트아웃.
    """
    return _read_flag_env("COACH_PAYLOAD_COMPRESSION_ENABLED", "1")


def _coach_payload_top_n() -> int:
    return _read_int_env("COACH_PAYLOAD_TOP_N", "3")


COACH_YEAR_MIN = 1982


# Coach 도구 병렬 실행 시 동시 DB 커넥션 체크아웃 상한.
# get_team_data 병렬화로 1요청당 최대 ~10개 커넥션을 동시 사용할 수 있어
# DB_POOL_MAX_SIZE(30) 고갈을 막기 위해 전역 fan-out을 제한한다.
COACH_DB_FANOUT_MAX = int(os.getenv("COACH_DB_FANOUT_MAX", "12"))


def _parse_explicit_year(value: Any) -> Optional[int]:
    """명시적 year 필드(예: season_year)를 정수로 파싱합니다."""
    if value is None or isinstance(value, bool):
        return None
    try:
        year = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    if 1000 <= year <= 9999:
        return year
    return None


def _parse_year_from_date_like(value: Any) -> Optional[int]:
    """YYYY-MM-DD 또는 YYYY... 형태 문자열에서 연도를 추출합니다."""
    if value is None:
        return None
    text = str(value).strip()
    if len(text) < 4 or not text[:4].isdigit():
        return None
    return int(text[:4])


def _is_valid_analysis_year(year: int) -> bool:
    return COACH_YEAR_MIN <= year <= datetime.now().year + 1


async def _resolve_year_from_season_id(
    pool: AsyncConnectionPool, season_id: Any
) -> Optional[int]:
    if season_id is None:
        return None
    try:
        normalized_season_id = int(str(season_id).strip())
    except (TypeError, ValueError):
        return None

    try:
        async with pool.connection() as conn:
            row = await fetch_baseball_one(
                conn,
                "SELECT season_year FROM kbo_seasons WHERE season_id = %s LIMIT 1",
                (normalized_season_id,),
            )
        if not row:
            return None
        season_year = int(row["season_year"])
        return season_year
    except Exception as exc:
        logger.warning(
            "[Coach Router] Failed to resolve season_id=%s (error_type=%s)",
            season_id,
            type(exc).__name__,
        )
        raise_baseball_connection_unavailable_if_needed(exc)
        raise


async def _resolve_year_from_game_context(
    pool: AsyncConnectionPool, game_id: Optional[str], game_date: Any
) -> Optional[int]:
    explicit_game_year = _parse_year_from_date_like(game_date)
    if explicit_game_year is not None:
        return explicit_game_year

    if game_id:
        try:
            async with pool.connection() as conn:
                row = await fetch_baseball_one(
                    conn,
                    """
                    SELECT COALESCE(ks.season_year, CAST(EXTRACT(YEAR FROM g.game_date) AS INTEGER)) AS season_year
                    FROM game g
                    LEFT JOIN kbo_seasons ks ON g.season_id = ks.season_id
                    WHERE g.game_id = %s
                    LIMIT 1
                    """,
                    (game_id,),
                )
            if row and row.get("season_year"):
                return int(row["season_year"])
        except Exception as exc:
            logger.warning(
                "[Coach Router] Failed to resolve game_id=%s (error_type=%s)",
                game_id,
                type(exc).__name__,
            )
            raise_baseball_connection_unavailable_if_needed(exc)
            raise

        fallback_year = _parse_year_from_date_like(game_id)
        if fallback_year is not None:
            return fallback_year

    return None


async def _resolve_target_year(
    payload: "AnalyzeRequest", pool: AsyncConnectionPool
) -> tuple[int, str]:
    league_context = payload.league_context or {}

    if "season_year" in league_context:
        parsed_year = _parse_explicit_year(league_context.get("season_year"))
        if parsed_year is None or not _is_valid_analysis_year(parsed_year):
            raise HTTPException(
                status_code=400,
                detail="invalid_season_year_for_analysis",
            )
        return parsed_year, "league_context.season_year"

    season_id = league_context.get("season")
    season_year = await _resolve_year_from_season_id(pool, season_id)
    if season_year is not None and _is_valid_analysis_year(season_year):
        return season_year, "league_context.season->kbo_seasons"

    game_year = await _resolve_year_from_game_context(
        pool,
        payload.game_id,
        league_context.get("game_date"),
    )
    if game_year is not None and _is_valid_analysis_year(game_year):
        return game_year, "game_date"

    raise HTTPException(
        status_code=400,
        detail="unable_to_resolve_analysis_year",
    )


def _series_score_text(evidence: GameEvidence) -> Optional[str]:
    series_state = evidence.series_state
    if not series_state or not series_state.has_confirmed_score():
        return None
    return (
        f"{evidence.away_team_name} {series_state.away_team_wins}승 vs "
        f"{evidence.home_team_name} {series_state.home_team_wins}승"
    )


def _series_context_label(evidence: GameEvidence) -> Optional[str]:
    if not evidence.series_state:
        return None
    return evidence.series_state.matchup_label()


def _build_coach_query(
    team_name: str,
    focus: List[str],
    opponent_name: Optional[str] = None,
    league_context: Optional[Dict[str, Any]] = None,
    game_status_bucket: Optional[str] = None,
) -> str:
    """focus 영역에 따라 Coach 질문을 구성합니다."""
    focus_text = ", ".join(focus) if focus else "종합적인 전력"
    normalized_status_bucket = _normalize_game_status_bucket(game_status_bucket)
    review_mode = normalized_status_bucket == "COMPLETED"
    scheduled_mode = normalized_status_bucket == "SCHEDULED"
    live_mode = normalized_status_bucket == "LIVE"

    if opponent_name:
        if review_mode:
            query = (
                f"{team_name}와 {opponent_name}의 {focus_text}를 바탕으로 "
                "경기 종료 기준 리뷰를 해줘."
            )
        elif live_mode:
            query = (
                f"{team_name}와 {opponent_name}의 진행 중 경기를 경기 전 전력·{focus_text} 기준으로 "
                "비교 분석해줘. 실시간 이닝이나 스코어는 추정하지 마."
            )
        else:
            query = f"{team_name}와 {opponent_name}의 {focus_text}에 대해 냉철하고 다각적인 비교 분석을 수행해줘."
    else:
        if review_mode:
            query = f"{team_name}의 {focus_text}를 바탕으로 경기 종료 기준 리뷰를 해줘."
        elif live_mode:
            query = (
                f"{team_name}의 진행 중 경기를 경기 전 전력·{focus_text} 기준으로 분석해줘. "
                "실시간 이닝이나 스코어는 추정하지 마."
            )
        else:
            query = (
                f"{team_name}의 {focus_text}에 대해 냉철하고 다각적인 분석을 수행해줘."
            )

    # 리그 컨텍스트 반영
    if league_context:
        season = league_context.get("season_year") or league_context.get("season")
        league_type = league_context.get("league_type")
        if league_type == "POST":
            round_name = league_context.get("round", "포스트시즌")
            game_no = league_context.get("game_no")
            if game_no is not None:
                query += f" 특히 {season}년 {round_name} {game_no}차전임을 감안하여 분석해줘."
            else:
                query += f" 특히 {season}년 {round_name} 경기 맥락을 반영해줘."
        elif league_type == "REGULAR":
            home_ctx = league_context.get("home", {})
            away_ctx = league_context.get("away", {})
            if home_ctx and away_ctx:
                home_rank = home_ctx.get("rank")
                away_rank = away_ctx.get("rank")
                if home_rank is not None and away_rank is not None:
                    rank_diff = abs(int(home_rank) - int(away_rank))
                    if rank_diff <= 2:
                        if review_mode:
                            query += " 두 팀의 순위 경쟁 구도가 실제 결과에 어떤 영향을 줬는지도 짚어줘."
                        else:
                            query += " 두 팀의 순위 경쟁이 치열한 상황이야."

    if "batting" in focus or not focus:
        if opponent_name:
            if review_mode:
                query += " 양 팀의 타격 생산성(OPS, wRC+)이 실제 득점 차이로 어떻게 이어졌는지 복기해줘."
            else:
                query += " 양 팀의 타격 생산성(OPS, wRC+)과 주요 타자들의 최근 클러치 능력을 진단해줘."
        else:
            if review_mode:
                query += " 타격 생산성(OPS, wRC+)이 실제 득점 장면과 어떻게 연결됐는지 복기해줘."
            else:
                query += " 타격 생산성(OPS, wRC+)과 주요 타자들의 최근 클러치 능력을 진단해줘."

    if "bullpen" in focus:
        if review_mode:
            query += " 불펜진의 접전 후반 대응과 소모가 실제 결과에 어떤 영향을 줬는지 분석해줘."
        elif scheduled_mode:
            query += " 불펜진의 경기 후반 접전 대응력과 최근 소모 흐름을 분석해줘."
        else:
            query += " 불펜진의 경기 후반 접전 대응력과 최근 소모 흐름을 분석해줘."

    if "recent_form" in focus or not focus:
        if review_mode:
            query += " 최근 10경기 승패 트렌드와 득실점 마진이 실제 경기 결과와 얼마나 맞물렸는지 진단해줘."
        else:
            query += " 최근 10경기 승패 트렌드와 득실점 마진을 보고 팀의 상승세/하락세를 진단해줘."

    if "starter" in focus:
        if review_mode:
            query += " 선발 로테이션의 이닝 소화력과 QS 비율, 구속 변화가 실제 경기 흐름에 어떤 영향을 줬는지 분석해줘."
        else:
            query += " 선발 로테이션의 이닝 소화력과 QS 비율, 구속 변화를 분석해줘."

    if "matchup" in focus:
        if review_mode:
            query += " 상대 전적과 시즌 매치업 경향이 실제 결과와 얼마나 맞물렸는지 비교 분석해줘."
        else:
            query += " 주요 라이벌 팀들과의 상대 전적(승률, 득실 등)을 비교 분석해줘."

    return query


_coach_fanout_semaphore: Optional[asyncio.Semaphore] = None


def _get_coach_fanout_semaphore() -> asyncio.Semaphore:
    """Coach 도구 fan-out DB 체크아웃을 제한하는 lazy 세마포어.

    모듈 import 시점에는 실행 중인 이벤트 루프가 없으므로 첫 사용 시 생성한다.
    """
    global _coach_fanout_semaphore
    if _coach_fanout_semaphore is None:
        fanout_max = _coach_router().COACH_DB_FANOUT_MAX
        _coach_fanout_semaphore = asyncio.Semaphore(fanout_max)
    return _coach_fanout_semaphore


def _reset_coach_fanout_semaphore_for_tests() -> None:
    """테스트 격리용. 세마포어 싱글톤을 초기화한다."""
    global _coach_fanout_semaphore
    _coach_fanout_semaphore = None


async def _execute_coach_tools_parallel(
    pool: AsyncConnectionPool,
    home_team_id: str,
    year: int,
    focus: List[str],
    away_team_id: Optional[str] = None,
    as_of_game_date: Optional[str] = None,
    exclude_game_id: Optional[str] = None,
    matchup_season_id: Optional[int] = None,
    game_id: Optional[str] = None,
    include_clutch: bool = False,
    home_pitcher_name: Optional[str] = None,
    away_pitcher_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Coach에 필요한 도구들을 병렬로 실행합니다.
    홈팀과 원정팀 데이터를 모두 조회합니다.
    """
    db_query_tool_cls = _coach_router().DatabaseQueryTool
    tool_timings: Dict[str, float] = {}

    def _timed(name: str, func):
        async def _wrapper(*args, **kwargs):
            started = perf_counter()
            try:
                return await func(*args, **kwargs)
            finally:
                tool_timings[name] = perf_counter() - started

        return _wrapper

    async def get_team_data(team_code: str):
        """특정 팀의 모든 데이터 조회 — 4쿼리 병렬 실행"""
        degraded_state: List[Optional[str]] = [None]  # [reason] or [None]

        async def _get_summary():
            async with _get_coach_fanout_semaphore(), pool.connection() as conn:
                db_query = db_query_tool_cls(conn)
                result = await db_query.get_team_summary(team_code, year)
                if getattr(db_query, "mapping_dependency_degraded", False):
                    degraded_state[0] = (
                        getattr(db_query, "mapping_dependency_reason", None)
                        or "defaults"
                    )
                return result

        async def _get_advanced():
            async with _get_coach_fanout_semaphore(), pool.connection() as conn:
                return await db_query_tool_cls(conn).get_team_advanced_metrics(
                    team_code, year
                )

        async def _get_form_signals():
            async with _get_coach_fanout_semaphore(), pool.connection() as conn:
                return await db_query_tool_cls(conn).get_team_player_form_signals(
                    team_code,
                    year,
                    as_of_game_date=as_of_game_date,
                    exclude_game_id=exclude_game_id,
                )

        async def _get_recent():
            if "recent_form" not in focus and focus:
                return None
            async with _get_coach_fanout_semaphore(), pool.connection() as conn:
                return await db_query_tool_cls(conn).get_team_recent_form(
                    team_code,
                    year,
                    as_of_game_date=as_of_game_date,
                    exclude_game_id=exclude_game_id,
                )

        summary, advanced, form_signals, recent = await asyncio.gather(
            _get_summary(),
            _get_advanced(),
            _get_form_signals(),
            _get_recent(),
            return_exceptions=True,
        )

        results: Dict[str, Any] = {}
        for key, val in [
            ("summary", summary),
            ("advanced", advanced),
            ("player_form_signals", form_signals),
        ]:
            if not isinstance(val, BaseException):
                results[key] = val
            else:
                logger.warning("[CoachData] %s failed for %s: %s", key, team_code, val)

        if recent is not None and not isinstance(recent, BaseException):
            results["recent"] = recent
        elif isinstance(recent, BaseException):
            logger.warning(
                "[CoachData] recent_form failed for %s: %s", team_code, recent
            )

        if degraded_state[0] is not None:
            results["_dependency_degraded"] = True
            results["_dependency_degraded_reason"] = degraded_state[0]

        return results

    async def get_clutch_moments_sync(target_game_id: str):
        async with _get_coach_fanout_semaphore(), pool.connection() as conn:
            db_query = db_query_tool_cls(conn)
            return await db_query.get_clutch_moments(target_game_id, limit=3)

    async def get_starter_pitcher_stats_sync(
        pitcher_name: str,
        expected_team_code: Optional[str],
    ) -> Dict[str, Any]:
        async with _get_coach_fanout_semaphore(), pool.connection() as conn:
            db_query = db_query_tool_cls(conn)
            result = await db_query.get_player_season_stats(
                pitcher_name,
                year,
                position="pitching",
            )
            if not isinstance(result, dict) or not result.get("found"):
                return {}
            pitching_stats = result.get("pitching_stats")
            if not isinstance(pitching_stats, dict) or not pitching_stats:
                return {}
            expected_canonical = (
                db_query.get_team_code(expected_team_code)
                if expected_team_code
                else None
            )
            actual_team_raw = pitching_stats.get("team_code")
            actual_canonical = (
                db_query.get_team_code(actual_team_raw) if actual_team_raw else None
            )
            if (
                expected_canonical
                and actual_canonical
                and expected_canonical != actual_canonical
            ):
                logger.info(
                    "[CoachStarterStats] Skipping team-mismatched pitcher %s (expected=%s actual=%s)",
                    pitcher_name,
                    expected_canonical,
                    actual_canonical,
                )
                return {}
            return {
                "player_name": result.get("player_name") or pitcher_name,
                "team_code": actual_canonical or expected_canonical,
                "pitching_stats": pitching_stats,
            }

    async def get_matchup_stats_sync(team1: str, team2: str):
        async with _get_coach_fanout_semaphore(), pool.connection() as conn:
            from app.tools.game_query import GameQueryTool

            game_query = GameQueryTool(conn)
            result = await game_query.get_head_to_head(
                team1,
                team2,
                year,
                as_of_game_date=as_of_game_date,
                exclude_game_id=exclude_game_id,
                season_id=matchup_season_id,
            )
            if isinstance(result, dict) and getattr(
                game_query, "mapping_dependency_degraded", False
            ):
                result["_dependency_degraded"] = True
                result["_dependency_degraded_reason"] = (
                    getattr(game_query, "mapping_dependency_reason", None) or "defaults"
                )
            return result

    # 병렬 실행 태스크 준비
    tasks = []
    gather_started = perf_counter()

    # 1. 홈팀 데이터
    tasks.append(_timed("home_team", get_team_data)(home_team_id))

    # 2. 원정팀 데이터 (있을 경우)
    if away_team_id:
        tasks.append(_timed("away_team", get_team_data)(away_team_id))

    # 3. 상대 전적 (Matchup focus일 경우)
    if "matchup" in focus and away_team_id:
        tasks.append(
            _timed("matchup", get_matchup_stats_sync)(home_team_id, away_team_id)
        )
    if include_clutch and game_id:
        tasks.append(_timed("clutch_moments", get_clutch_moments_sync)(game_id))

    starter_task_indices: Dict[str, int] = {}
    normalized_home_pitcher = _normalize_name_token(home_pitcher_name)
    normalized_away_pitcher = _normalize_name_token(away_pitcher_name)
    if normalized_home_pitcher:
        starter_task_indices["home"] = len(tasks)
        tasks.append(
            _timed("home_starter", get_starter_pitcher_stats_sync)(
                normalized_home_pitcher,
                home_team_id,
            )
        )
    if normalized_away_pitcher and away_team_id:
        starter_task_indices["away"] = len(tasks)
        tasks.append(
            _timed("away_starter", get_starter_pitcher_stats_sync)(
                normalized_away_pitcher,
                away_team_id,
            )
        )

    results = await asyncio.gather(*tasks, return_exceptions=True)
    gather_elapsed = perf_counter() - gather_started

    try:
        timing_fields = " ".join(
            f"{name}={duration:.3f}s" for name, duration in sorted(tool_timings.items())
        )
        logger.info(
            "[CoachToolTiming] game_id=%s focus=%s wall=%.3fs %s",
            game_id or "-",
            ",".join(focus) if focus else "-",
            gather_elapsed,
            timing_fields,
        )
    except Exception:  # noqa: BLE001 — 로그 실패가 본 흐름을 막지 않게
        logger.debug("CoachToolTiming log emission failed", exc_info=True)

    tool_results = {
        "home": {},
        "away": {},
        "matchup": {},
        "clutch_moments": {},
        "error": None,
    }

    # 홈팀 결과 처리
    if isinstance(results[0], Exception):
        tool_results["error"] = COACH_TOOL_FETCH_FAILED_CODE
        tool_results["home"] = {"error": COACH_TOOL_FETCH_FAILED_CODE}
    else:
        tool_results["home"] = results[0]

    # 원정팀 결과 처리
    if away_team_id:
        if isinstance(results[1], Exception):
            tool_results["away"] = {"error": COACH_TOOL_FETCH_FAILED_CODE}
        else:
            tool_results["away"] = results[1]

        # 상대 전적 처리
        if "matchup" in focus:
            if len(tasks) > 2 and isinstance(results[2], Exception):
                tool_results["matchup"] = {"error": COACH_TOOL_FETCH_FAILED_CODE}
            elif len(tasks) > 2:
                tool_results["matchup"] = results[2]
        clutch_index = 3 if "matchup" in focus else 2
        if include_clutch and game_id:
            if len(tasks) > clutch_index and isinstance(
                results[clutch_index], Exception
            ):
                tool_results["clutch_moments"] = {"error": COACH_TOOL_FETCH_FAILED_CODE}
            elif len(tasks) > clutch_index:
                tool_results["clutch_moments"] = results[clutch_index]
    elif include_clutch and game_id:
        clutch_index = 1
        if len(tasks) > clutch_index and isinstance(results[clutch_index], Exception):
            tool_results["clutch_moments"] = {"error": COACH_TOOL_FETCH_FAILED_CODE}
        elif len(tasks) > clutch_index:
            tool_results["clutch_moments"] = results[clutch_index]

    if starter_task_indices:
        starter_matchup_payload: Dict[str, Any] = {}
        for side_key, task_idx in starter_task_indices.items():
            raw_starter = results[task_idx]
            if isinstance(raw_starter, Exception):
                logger.warning(
                    "[CoachStarterStats] %s starter query failed (error_type=%s)",
                    side_key,
                    type(raw_starter).__name__,
                )
            elif isinstance(raw_starter, dict) and raw_starter.get("pitching_stats"):
                starter_matchup_payload[side_key] = raw_starter
        if starter_matchup_payload:
            tool_results["starter_matchup"] = starter_matchup_payload

    # Coach 페이로드 압축: 도구 결과 dict의 미사용 필드 제거 + top_n 절단
    # 환경변수 COACH_PAYLOAD_COMPRESSION_ENABLED=0으로 옵트아웃 가능
    if _coach_payload_compression_enabled():
        try:
            top_n = max(1, _coach_payload_top_n())
            for team_key, team_id_value in (
                ("home", home_team_id),
                ("away", away_team_id),
            ):
                team_data = tool_results.get(team_key) or {}
                # error-only dict는 그대로 유지 (압축할 데이터 없음)
                if not team_data or list(team_data.keys()) == ["error"]:
                    continue
                if not isinstance(team_data, dict):
                    continue
                try:
                    payload = CoachTeamPayload.from_team_data_dict(
                        team_data,
                        team_id=str(team_id_value or team_key),
                        team_name_fallback=str(team_id_value or team_key),
                        top_n=top_n,
                        form_signals_top_n=1,
                    )
                    compressed = payload.to_factsheet_dict()
                    # _dependency_degraded 플래그는 보존
                    if team_data.get("_dependency_degraded"):
                        compressed["_dependency_degraded"] = team_data[
                            "_dependency_degraded"
                        ]
                        compressed["_dependency_degraded_reason"] = team_data.get(
                            "_dependency_degraded_reason"
                        )
                    tool_results[team_key] = compressed
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "[CoachPayloadCompress] %s compression failed (error_type=%s) — keeping original",
                        team_key,
                        type(exc).__name__,
                    )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[CoachPayloadCompress] compression skipped (error_type=%s)",
                type(exc).__name__,
            )

    # 레거시 구조 호환성 유지 (단일 팀 분석 요청 시)
    if not away_team_id:
        tool_results["team_summary"] = tool_results["home"].get("summary", {})
        tool_results["advanced_metrics"] = tool_results["home"].get("advanced", {})
        tool_results["recent_form"] = tool_results["home"].get("recent", {})
        tool_results["player_form_signals"] = tool_results["home"].get(
            "player_form_signals", {}
        )

    return tool_results


def _safe_float(value: Any, default: float = 0.0) -> float:
    """None-safe float conversion for formatting."""
    if value is None:
        return default
    try:
        return float(value)
    except (ValueError, TypeError):
        return default


def _remove_duplicate_json_start(text: str) -> str:
    """
    LLM 스트리밍 중 발생하는 JSON 시작 부분 중복을 제거합니다.

    일부 LLM은 스트리밍 중 "content restart" 현상으로 동일한 필드를
    두 번 출력하는 경우가 있습니다. 이 함수는 중복을 감지하고 제거합니다.

    예시:
        입력: '{"headline": "A",\\n"headline": "A", "sentiment": ...'
        출력: '{"headline": "A", "sentiment": ...'

    Args:
        text: LLM의 원시 출력 텍스트

    Returns:
        중복이 제거된 텍스트
    """
    if not text or "{" not in text:
        return text

    # headline 필드 패턴 찾기
    headline_pattern = r'"headline"\s*:\s*"[^"]*"'
    matches = list(re.finditer(headline_pattern, text))

    if len(matches) < 2:
        return text

    # 두 개 이상의 headline 필드가 있으면 중복
    first_match = matches[0]
    second_match = matches[1]

    # 두 headline 값이 동일한지 확인
    first_value = text[first_match.start() : first_match.end()]
    second_value = text[second_match.start() : second_match.end()]

    if first_value == second_value:
        # 중복 발견 - 두 번째 headline 이후 내용만 유지
        logger.warning(
            "[Coach] Duplicate JSON start detected, removing first occurrence"
        )

        # { + 두 번째 headline부터의 내용
        brace_pos = text.index("{")
        clean_text = text[brace_pos : brace_pos + 1]  # '{'

        # 두 번째 headline 이후 내용
        after_second = text[second_match.start() :]
        clean_text += after_second

        return clean_text

    return text


def _build_coach_dynamic_prompt(
    *,
    question: str,
    context: str,
    focus_section_requirements: str,
) -> str:
    return COACH_PROMPT_V2_DYNAMIC_TEMPLATE.format(
        question=question,
        context=context,
        focus_section_requirements=focus_section_requirements,
    )


def _build_coach_retry_dynamic_prompt(
    *,
    question: str,
    context: str,
    focus_section_requirements: str,
    previous_response: str,
    failure_reasons: List[str],
) -> str:
    dynamic = _build_coach_dynamic_prompt(
        question=question,
        context=context,
        focus_section_requirements=focus_section_requirements,
    )
    reason_text = (
        ", ".join(failure_reasons[:4]) if failure_reasons else "근거 검증 실패"
    )
    previous_excerpt = previous_response.strip()[:900]
    return (
        f"{dynamic}\n\n"
        "## 재작성 지시\n"
        f"- 직전 응답은 다음 사유로 폐기되었습니다: {reason_text}\n"
        "- FACT SHEET에 없는 선수명, 숫자, 시리즈 맥락은 절대 넣지 마세요.\n"
        "- `analysis.verdict`와 `analysis.why_it_matters`를 반드시 채우고, 숫자와 경기 운영 의미를 직접 연결하세요.\n"
        "- `analysis.verdict`, `analysis.swing_factors`, `coach_note`에 같은 문장이나 상투 표현을 반복하지 마세요.\n"
        "- 단순 지표 나열 대신 어떤 지표가 왜 승부처인지 판단 문장으로 정리하세요.\n"
        "- 아래 이전 응답의 잘못된 표현은 반복하지 말고, 필요한 사실만 남겨 새 JSON을 작성하세요.\n"
        f"### 직전 응답\n{previous_excerpt}"
    )


def _build_coach_retry_prompt(
    *,
    question: str,
    context: str,
    focus_section_requirements: str,
    previous_response: str,
    failure_reasons: List[str],
) -> str:
    dynamic_with_retry = _build_coach_retry_dynamic_prompt(
        question=question,
        context=context,
        focus_section_requirements=focus_section_requirements,
        previous_response=previous_response,
        failure_reasons=failure_reasons,
    )
    return COACH_PROMPT_V2_STATIC + dynamic_with_retry


def _build_coach_llm_messages(
    static_text: str,
    dynamic_text: str,
) -> List[Dict[str, Any]]:
    """Construct OpenRouter messages, applying cache_control on the static
    prefix when enabled and the static chunk is long enough to be worth caching.

    The concatenation of the returned blocks is byte-identical to
    ``static_text + dynamic_text``; upstream providers that don't support
    ``cache_control`` simply ignore the marker.
    """
    if (
        _coach_prompt_cache_enabled()
        and len(static_text) >= _coach_prompt_cache_min_static_chars()
    ):
        return [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": static_text,
                        "cache_control": {"type": "ephemeral"},
                    },
                    {"type": "text", "text": dynamic_text},
                ],
            }
        ]
    return [{"role": "user", "content": static_text + dynamic_text}]


def _format_team_stats(team_data: Dict[str, Any], team_role: str = "Home") -> str:
    """단일 팀 통계 포맷팅 헬퍼"""
    parts = []

    summary = team_data.get("summary", {})
    advanced = team_data.get("advanced", {})
    team_name = summary.get("team_name", "Unknown")

    parts.append(f"### [{team_role}] {team_name}")

    # 핵심 지표
    if advanced.get("metrics"):
        batting = advanced["metrics"].get("batting", {})
        pitching = advanced["metrics"].get("pitching", {})
        rankings = advanced.get("rankings", {})

        parts.append("| 지표 | 수치 | 순위 |")
        parts.append("|------|------|------|")
        if batting.get("ops"):
            parts.append(
                f"| OPS | {_safe_float(batting['ops']):.3f} | {rankings.get('batting_ops', '-')}|"
            )
        if pitching.get("avg_era"):
            parts.append(
                f"| ERA | {_safe_float(pitching['avg_era']):.2f} | {pitching.get('era_rank', '-')}|"
            )
        parts.append("")

    # 불펜
    fatigue = advanced.get("fatigue_index", {})
    if fatigue:
        bullpen_share = fatigue.get("bullpen_share")
        bullpen_load_rank = fatigue.get("bullpen_load_rank")
        parts.append(
            f"- **불펜 비중**: {bullpen_share if bullpen_share not in (None, '') else '-'}"
        )
        parts.append(
            f"- **피로도 순위**: {bullpen_load_rank if bullpen_load_rank not in (None, '') else '-'}"
        )
        parts.append("")

    # 주요 선수 (간략화)
    top_batters = summary.get("top_batters", [])[:3]
    if top_batters:
        parts.append("**주요 타자**:")
        for b in top_batters:
            parts.append(
                f"- {b['player_name']}: OPS {_safe_float(b.get('ops')):.3f}, {b.get('home_runs')}HR"
            )

    top_pitchers = summary.get("top_pitchers", [])[:3]
    if top_pitchers:
        parts.append("**주요 투수**:")
        for p in top_pitchers:
            parts.append(
                f"- {p['player_name']}: ERA {_safe_float(p.get('era')):.2f}, {p.get('wins')}승"
            )

    form_signals = team_data.get("player_form_signals", {})
    if form_signals and form_signals.get("found"):
        parts.append("**핵심 폼 진단**:")
        for signal in (
            form_signals.get("batters", [])[:1] + form_signals.get("pitchers", [])[:1]
        ):
            player_name = signal.get("player_name", "선수 미상")
            form_score = signal.get("form_score")
            score_text = (
                f"{float(form_score):.1f}"
                if isinstance(form_score, (int, float))
                else "데이터 부족"
            )
            parts.append(
                f"- {player_name}: {_form_status_label(signal.get('form_status'))} ({score_text})"
            )

    # 최근 폼 — DB schema: summary={wins,losses,draws,run_diff}, games=[{result:"Win"/"Loss"/"Draw", score:"5:3", run_diff, date, opponent}]
    recent = team_data.get("recent", {})
    if recent and recent.get("found"):
        parts.append("**최근 경기 흐름**:")
        r_summary = recent.get("summary", {})
        r_games = recent.get("games", [])
        wins = r_summary.get("wins", 0)
        losses = r_summary.get("losses", 0)
        draws = r_summary.get("draws", 0)
        parts.append(
            f"- 최근 {len(r_games)}경기: {wins}승 {losses}패{f' {draws}무' if draws else ''}"
        )
        run_diff = r_summary.get("run_diff")
        if run_diff is not None:
            parts.append(f"- 득실 마진: {'+' if run_diff >= 0 else ''}{run_diff}")
        win_rate = r_summary.get("win_rate")
        if win_rate is not None:
            parts.append(f"- 승률: {win_rate:.3f}")
        parts.append("")

    parts.append("")
    return "\n".join(parts)


def _format_coach_context(
    tool_results: Dict[str, Any],
    focus: List[str],
    game_context: Optional[str] = None,
    league_context: Optional[Dict[str, Any]] = None,
    is_historical_completed_review: bool = False,
) -> str:
    """
    Coach 전용 컨텍스트를 포맷합니다.
    듀얼 팀 데이터 지원.
    """
    parts = []

    # 1. 리그/경기 컨텍스트
    if league_context:
        season = league_context.get("season_year") or league_context.get("season")
        league_type = league_context.get("league_type")
        parts.append(f"## 🏟️ {season} 시즌 컨텍스트")

        if league_type == "POST":
            parts.append(
                f"**{league_context.get('round')} {league_context.get('game_no')}차전**"
            )
        else:
            home = league_context.get("home", {})
            away = league_context.get("away", {})
            parts.append(
                f"- **Home**: {home.get('rank')}위 ({home.get('gamesBehind')} GB)"
            )
            parts.append(
                f"- **Away**: {away.get('rank')}위 ({away.get('gamesBehind')} GB)"
            )
        parts.append("")

    # 2. 경기 별 모드 안내
    if game_context:
        parts.append("## ⚠️ 특정 경기 분석 모드")
        parts.append(f"**분석 대상**: {game_context}")
        parts.append("")

    # 3. 팀별 데이터
    if is_historical_completed_review and _has_season_cumulative_team_metrics(
        tool_results
    ):
        parts.append("### ⏱️ 지표 기준 시점 안내")
        parts.append(f"- {_HISTORICAL_SEASON_METRICS_CAVEAT}")
        parts.append("")

    if tool_results.get("home"):
        parts.append(_format_team_stats(tool_results["home"], "Home"))

    if tool_results.get("away"):
        parts.append(_format_team_stats(tool_results["away"], "Away"))

    # 4. 상대 전적
    matchup = tool_results.get("matchup", {})
    if matchup and matchup.get("games"):
        parts.append("### ⚔️ 맞대결 전적")
        summary = matchup.get("summary", {})
        t1 = matchup.get("team1", "팀1")
        t2 = matchup.get("team2", "팀2")
        if _matchup_is_partial(matchup):
            parts.append("- DB 이력 부족으로 시리즈 스코어 축약 표시")
        else:
            parts.append(
                f"- {t1} {summary.get('team1_wins', 0)}승 / "
                f"{t2} {summary.get('team2_wins', 0)}승 / "
                f"{summary.get('draws', 0)}무"
            )
        parts.append("| 날짜 | 스코어 | 결과 |")
        parts.append("|------|--------|------|")
        for g in matchup.get("games", [])[:3]:
            game_date = g.get("game_date", "")
            if hasattr(game_date, "strftime"):
                game_date = game_date.strftime("%Y-%m-%d")
            score = f"{g.get('home_score', 0)}:{g.get('away_score', 0)}"
            result_val = g.get("game_result", "")
            parts.append(f"| {game_date} | {score} | {result_val} |")
        parts.append("")

    starter_matchup = tool_results.get("starter_matchup")
    if isinstance(starter_matchup, dict):
        starter_lines: List[str] = []
        for side_key, side_label in (("away", "원정"), ("home", "홈")):
            side_entry = starter_matchup.get(side_key)
            if not isinstance(side_entry, dict):
                continue
            formatted = _format_starter_pitcher_stats_summary(
                side_label,
                str(side_entry.get("player_name") or ""),
                side_entry.get("pitching_stats"),
            )
            if formatted:
                starter_lines.append(f"- {formatted}")
        if starter_lines:
            parts.append("### ⚾ 예고 선발 투수 시즌 기록")
            parts.extend(starter_lines)
            parts.append("")

    clutch_moments = _clutch_moments(tool_results)
    if clutch_moments:
        parts.append("### 🎯 클러치/WPA")
        for moment in clutch_moments[:3]:
            parts.append(f"- {_format_clutch_fact(moment)}")
        parts.append("")

    return "\n".join(parts)
