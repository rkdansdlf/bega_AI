"""
직접 데이터베이스 쿼리를 통해 정확한 통계를 조회하는 도구입니다.

이 모듈은 LLM의 환각(hallucination)을 방지하기 위해
실제 DB에서 정확한 데이터만을 조회하여 반환합니다.
"""

from collections import defaultdict
from datetime import date
from typing import Dict, List, Any, Optional, Tuple
import logging
import time
import threading
from psycopg import AsyncConnection as PgConnection
from psycopg.rows import dict_row
from app.core import kbo_metrics
from app.core.game_status import completed_game_status_sql
from app.core.baseball_query import adapt_baseball_connection
from app.core.oracle_baseball import is_oracle_baseball_connection
from app.core.placeholder_players import real_player_sql
from app.tools.team_code_resolver import CANONICAL_CODES, TeamCodeResolver
from app.tools.team_mapping_loader import (
    fetch_team_mapping_rows,
    load_cached_team_mapping_rows,
    load_team_mappings_with_retry,
)
from app.tools.team_resolution_metrics import get_team_resolution_metrics
from app.tools.team_mapping_snapshot import (
    load_team_mapping_snapshot,
    update_team_mapping_snapshot,
)
from app.schemas.coach_tool_payload import CoachTeamPayload

logger = logging.getLogger(__name__)

_LEAGUE_CONTEXT = kbo_metrics.LeagueContext()
FORM_SEASON_WEIGHT = 0.60
FORM_RECENT_WEIGHT = 0.25
FORM_CLUTCH_WEIGHT = 0.15
FORM_MIN_RECENT_BATTER_PA = 15
FORM_BATTER_RECENT_GAMES = 7
FORM_STARTER_RECENT_GAMES = 3
FORM_RELIEVER_RECENT_GAMES = 5
_DUPLICATE_PLAYER_ID_CANONICAL_MAP = {59359: 56632}
_PLAYER_SEASON_REGULAR_LEAGUE = "REGULAR"
_PLAYER_SEASON_KBO1_LEVEL = "KBO1"
_ADVANCED_BATTING_MIN_PA = 100
_ADVANCED_PITCHING_MIN_IP = 30


def _canonical_player_id_expr(column: str) -> str:
    cases = " ".join(
        f"WHEN {int(duplicate_id)} THEN {int(canonical_id)}"
        for duplicate_id, canonical_id in _DUPLICATE_PLAYER_ID_CANONICAL_MAP.items()
    )
    return f"(CASE {column} {cases} ELSE {column} END)"


def _canonical_player_id_value(player_id: Any) -> Any:
    try:
        return _DUPLICATE_PLAYER_ID_CANONICAL_MAP.get(int(player_id), player_id)
    except (TypeError, ValueError):
        return player_id


def _clamp_score(
    value: Optional[float], lower: float = 0.0, upper: float = 100.0
) -> float:
    if value is None:
        return lower
    return max(lower, min(upper, float(value)))


def _average_scores(values: List[Optional[float]]) -> Optional[float]:
    valid = [float(value) for value in values if value is not None]
    if not valid:
        return None
    return sum(valid) / len(valid)


def _plus_metric_score(
    value: Optional[float], *, baseline: float = 100.0, scale: float = 0.7
) -> Optional[float]:
    if value is None:
        return None
    return _clamp_score(50.0 + (float(value) - baseline) * scale)


def _inverse_metric_score(
    value: Optional[float], *, baseline: float, scale: float
) -> Optional[float]:
    if value is None:
        return None
    return _clamp_score(50.0 + (baseline - float(value)) * scale)


def _delta_metric_score(delta: Optional[float], *, scale: float) -> Optional[float]:
    if delta is None:
        return None
    return _clamp_score(50.0 + float(delta) * scale)


def _round_metric(value: Optional[float], digits: int = 3) -> Optional[float]:
    if value is None:
        return None
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def _format_signed_metric(value: Optional[float], digits: int = 3) -> str:
    rounded = _round_metric(value, digits)
    if rounded is None:
        return "데이터 부족"
    sign = "+" if rounded > 0 else ""
    return f"{sign}{rounded:.{digits}f}"


def _classify_form_score(score: Optional[float]) -> str:
    if score is None:
        return "insufficient"
    if score >= 62.0:
        return "hot"
    if score <= 45.0:
        return "cold"
    return "steady"


def _combine_form_score(
    season_score: Optional[float],
    recent_score: Optional[float],
    clutch_score: Optional[float],
) -> Optional[float]:
    if season_score is None:
        return None

    total = season_score * FORM_SEASON_WEIGHT
    weight = FORM_SEASON_WEIGHT
    if recent_score is not None:
        total += recent_score * FORM_RECENT_WEIGHT
        weight += FORM_RECENT_WEIGHT
    if clutch_score is not None:
        total += clutch_score * FORM_CLUTCH_WEIGHT
        weight += FORM_CLUTCH_WEIGHT
    if weight <= 0:
        return None
    return total / weight


def _compute_batter_form_score(
    *,
    wrc_plus: Optional[float],
    ops_plus: Optional[float],
    season_ops: Optional[float],
    season_iso: Optional[float],
    recent_ops: Optional[float],
    recent_iso: Optional[float],
    recent_pa: int,
    season_wpa_per_pa: Optional[float],
    recent_wpa_per_pa: Optional[float],
) -> Dict[str, Optional[float]]:
    season_score = _average_scores(
        [
            _plus_metric_score(wrc_plus, scale=0.75),
            _plus_metric_score(ops_plus, scale=0.65),
        ]
    )

    recent_score = None
    if recent_pa >= FORM_MIN_RECENT_BATTER_PA:
        recent_score = _average_scores(
            [
                _delta_metric_score(
                    (
                        None
                        if recent_ops is None or season_ops is None
                        else recent_ops - season_ops
                    ),
                    scale=220.0,
                ),
                _delta_metric_score(
                    (
                        None
                        if recent_iso is None or season_iso is None
                        else recent_iso - season_iso
                    ),
                    scale=320.0,
                ),
            ]
        )

    clutch_score = _average_scores(
        [
            _delta_metric_score(season_wpa_per_pa, scale=2500.0),
            _delta_metric_score(
                (
                    None
                    if recent_wpa_per_pa is None or season_wpa_per_pa is None
                    else recent_wpa_per_pa - season_wpa_per_pa
                ),
                scale=3200.0,
            ),
        ]
    )

    form_score = _combine_form_score(season_score, recent_score, clutch_score)
    return {
        "season_score": _round_metric(season_score, 1),
        "recent_score": _round_metric(recent_score, 1),
        "clutch_score": _round_metric(clutch_score, 1),
        "form_score": _round_metric(form_score, 1),
    }


def _compute_pitcher_form_score(
    *,
    era_plus: Optional[float],
    fip_plus: Optional[float],
    whip: Optional[float],
    kbb: Optional[float],
    season_era: Optional[float],
    season_whip: Optional[float],
    recent_era: Optional[float],
    recent_whip: Optional[float],
    recent_kbb: Optional[float],
    season_wpa_allowed_per_bf: Optional[float],
    recent_wpa_allowed_per_bf: Optional[float],
) -> Dict[str, Optional[float]]:
    season_score = _average_scores(
        [
            _plus_metric_score(era_plus, scale=0.7),
            _plus_metric_score(fip_plus, scale=0.55),
            _inverse_metric_score(whip, baseline=1.30, scale=45.0),
            _delta_metric_score(
                None if kbb is None else kbb - 2.5,
                scale=12.0,
            ),
        ]
    )

    recent_score = _average_scores(
        [
            _delta_metric_score(
                (
                    None
                    if recent_era is None or season_era is None
                    else season_era - recent_era
                ),
                scale=12.0,
            ),
            _delta_metric_score(
                (
                    None
                    if recent_whip is None or season_whip is None
                    else season_whip - recent_whip
                ),
                scale=40.0,
            ),
            _delta_metric_score(
                None if recent_kbb is None or kbb is None else recent_kbb - kbb,
                scale=8.0,
            ),
        ]
    )

    clutch_score = _average_scores(
        [
            _delta_metric_score(
                (
                    None
                    if season_wpa_allowed_per_bf is None
                    else -season_wpa_allowed_per_bf
                ),
                scale=2800.0,
            ),
            _delta_metric_score(
                (
                    None
                    if recent_wpa_allowed_per_bf is None
                    or season_wpa_allowed_per_bf is None
                    else -(recent_wpa_allowed_per_bf - season_wpa_allowed_per_bf)
                ),
                scale=3200.0,
            ),
        ]
    )

    form_score = _combine_form_score(season_score, recent_score, clutch_score)
    return {
        "season_score": _round_metric(season_score, 1),
        "recent_score": _round_metric(recent_score, 1),
        "clutch_score": _round_metric(clutch_score, 1),
        "form_score": _round_metric(form_score, 1),
    }


def _normalize_inning_half(value: Any) -> str:
    normalized = str(value or "").strip().upper()
    if normalized in {"TOP", "T", "초"}:
        return "TOP"
    if normalized in {"BOTTOM", "BOT", "B", "말"}:
        return "BOTTOM"
    return normalized or "UNKNOWN"


def _inning_label(inning: Any, inning_half: Any) -> str:
    inning_value = int(inning or 0)
    half = _normalize_inning_half(inning_half)
    suffix = "초" if half == "TOP" else "말" if half == "BOTTOM" else ""
    return f"{inning_value}회{suffix}" if inning_value else "이닝 미상"


# ============================================================
# TTL Cache for Coach Performance Optimization
# ============================================================


class TTLCache:
    """
    Thread-safe TTL (Time-To-Live) 캐시.

    팀 통계와 같이 자주 변경되지 않는 데이터를 캐싱하여
    반복적인 DB 쿼리를 줄입니다.

    사용 예:
        cache = TTLCache(ttl_seconds=3600)  # 1시간
        cache.set("team_summary:KIA:2024", data)
        cached = cache.get("team_summary:KIA:2024")
    """

    def __init__(self, ttl_seconds: int = 3600, max_size: int = 100):
        self.ttl = ttl_seconds
        self.max_size = max_size
        self._cache: Dict[str, Tuple[Any, float]] = {}
        self._lock = threading.RLock()

    def get(self, key: str) -> Optional[Any]:
        """캐시에서 값을 조회합니다. 만료된 경우 None 반환."""
        with self._lock:
            if key in self._cache:
                value, timestamp = self._cache[key]
                if time.time() - timestamp < self.ttl:
                    logger.debug(f"[TTLCache] Hit: {key}")
                    return value
                else:
                    # 만료된 항목 제거
                    del self._cache[key]
                    logger.debug(f"[TTLCache] Expired: {key}")
            return None

    def set(self, key: str, value: Any) -> None:
        """캐시에 값을 저장합니다."""
        with self._lock:
            if key in self._cache:
                self._cache[key] = (value, time.time())
                logger.debug(f"[TTLCache] Set: {key}")
                return

            # 캐시 크기 제한
            if len(self._cache) >= self.max_size:
                self._evict_oldest()
            self._cache[key] = (value, time.time())
            logger.debug(f"[TTLCache] Set: {key}")

    def _evict_oldest(self) -> None:
        """가장 오래된 항목을 제거합니다."""
        if not self._cache:
            return
        oldest_key = min(self._cache.keys(), key=lambda k: self._cache[k][1])
        del self._cache[oldest_key]
        logger.debug(f"[TTLCache] Evicted: {oldest_key}")

    def clear(self) -> None:
        """캐시를 비웁니다."""
        with self._lock:
            self._cache.clear()
            logger.info("[TTLCache] Cache cleared")

    def stats(self) -> Dict[str, Any]:
        """캐시 통계를 반환합니다."""
        with self._lock:
            now = time.time()
            valid_count = sum(
                1 for _, (_, ts) in self._cache.items() if now - ts < self.ttl
            )
            return {
                "total_entries": len(self._cache),
                "valid_entries": valid_count,
                "expired_entries": len(self._cache) - valid_count,
                "ttl_seconds": self.ttl,
                "max_size": self.max_size,
            }


# 전역 캐시 인스턴스 (Coach 최적화용)
_coach_cache = TTLCache(ttl_seconds=3600, max_size=100)  # 1시간 TTL


def get_coach_cache() -> TTLCache:
    """전역 Coach 캐시 인스턴스를 반환합니다."""
    return _coach_cache


def clear_coach_cache() -> None:
    """Coach 캐시를 비웁니다."""
    _coach_cache.clear()


class DatabaseQueryTool:
    """
    실제 데이터베이스에서 KBO 통계를 직접 조회하는 도구입니다.

    이 도구는 다음과 같은 환각 방지 원칙을 따릅니다:
    1. 모든 통계는 실제 DB 쿼리로만 조회
    2. 데이터가 없으면 명확하게 "데이터 없음" 반환
    3. 추정이나 계산은 실제 DB 필드만 사용
    4. 검색 결과가 비어있으면 절대 추측하지 않음
    """

    def __init__(self, connection: Any):
        self.connection = adapt_baseball_connection(connection)
        self.team_resolver = TeamCodeResolver()
        self.team_resolution_metrics = get_team_resolution_metrics()
        self.NAME_TO_STATS_CODE = self.team_resolver.name_to_canonical
        self.NAME_TO_GAME_CODE = self.team_resolver.name_to_canonical
        self.TEAM_VARIANTS = self.team_resolver.team_variants
        self.TEAM_CODE_TO_NAME = self.team_resolver.code_to_name
        self._table_columns_cache: Dict[str, set[str]] = {}
        self.mapping_dependency_degraded = False
        self.mapping_dependency_reason: Optional[str] = None

        cached_rows = load_cached_team_mapping_rows()
        if cached_rows:
            self.team_resolver.sync_from_team_rows(cached_rows)
            self.mapping_dependency_reason = "shared_cache"
            self._mapping_load_pending = False
        else:
            # Async 컨텍스트가 아닌 __init__에서는 DB 매핑을 로드할 수 없으므로
            # 첫 비동기 쿼리 진입 시 _ensure_team_mappings_loaded()로 지연 로드한다.
            self._mapping_load_pending = True

        # KBO 포지션 약어 매핑
        self.position_mapping = {
            "지": "지명타자",
            "타": "대타",
            "주": "대주자",
            "중": "중견수",
            "좌": "좌익수",
            "우": "우익수",
            "一": "1루수",
            "二": "2루수",
            "三": "3루수",
            "유": "유격수",
            "포": "포수",
        }

    async def _ensure_team_mappings_loaded(self) -> None:
        """지연된 팀 매핑 DB 로드를 첫 쿼리 시 1회 수행한다."""
        if getattr(self, "_mapping_load_pending", False):
            self._mapping_load_pending = False
            await self._load_team_mappings()

    async def _season_player_stats_available(
        self,
        cursor: Any,
        year: int,
        position: str,
        *,
        league: Optional[str] = _PLAYER_SEASON_REGULAR_LEAGUE,
        level: Optional[str] = None,
    ) -> Optional[bool]:
        """요청 시즌·포지션의 내부 정규시즌 기록이 하나라도 있는지 확인한다."""
        tables_by_position = {
            "batting": ("player_season_batting",),
            "pitching": ("player_season_pitching",),
            "both": ("player_season_batting", "player_season_pitching"),
        }
        tables = tables_by_position.get(position)
        if not tables:
            return None

        available_by_table = []
        where_clauses = ["season = %s"]
        params: List[Any] = [year]
        if league is not None:
            where_clauses.append("league = %s")
            params.append(league)
        if level is not None:
            where_clauses.append("level = %s")
            params.append(level)
        where_sql = " AND ".join(where_clauses)

        for table_name in tables:
            # Table names come only from the fixed allowlist above.
            if is_oracle_baseball_connection(self.connection):
                query = (
                    f"SELECT CASE WHEN EXISTS (SELECT 1 FROM {table_name} "
                    f"WHERE {where_sql}) "
                    "THEN 1 ELSE 0 END AS available FROM dual"
                )
            else:
                query = (
                    f"SELECT EXISTS (SELECT 1 FROM {table_name} "
                    f"WHERE {where_sql}) AS available"
                )
            await cursor.execute(query, tuple(params))
            row = await cursor.fetchone()
            available_by_table.append(bool(row and row.get("available")))
        return all(available_by_table)

    async def _fetch_team_mapping_rows(
        self, connection: PgConnection
    ) -> List[Dict[str, Any]]:
        return await fetch_team_mapping_rows(connection)

    def _apply_team_mapping_rows(self, rows: List[Dict[str, Any]], source: str) -> None:
        if not rows:
            return

        logger.info(
            "[DatabaseQuery] Loading mappings for %d franchise entries from %s",
            len(rows),
            source,
        )
        self.team_resolver.sync_from_team_rows(rows)
        update_team_mapping_snapshot(rows)
        logger.info(
            "[DatabaseQuery] SQL Team mappings (Stats vs Game) synchronized using %s.",
            source,
        )

    async def _load_team_mappings(self):
        """OCI DB의 teams 테이블과 franchise_id를 활용하여 팀 매핑 정보를 동적으로 로드합니다."""
        result = await load_team_mappings_with_retry(
            connection=self.connection,
            fetch_rows=self._fetch_team_mapping_rows,
            apply_rows=self._apply_team_mapping_rows,
            apply_snapshot_rows=self.team_resolver.sync_from_team_rows,
            load_snapshot=load_team_mapping_snapshot,
            logger=logger,
            primary_source="OCI",
            primary_failure_message="[DatabaseQuery] Failed to load mappings from OCI: %s. Retrying with fresh connection.",
            retry_source="OCI retry connection",
            retry_failure_message="[DatabaseQuery] Retry loading mappings from OCI failed: %s",
            snapshot_warning_message="[DatabaseQuery] Using last-good team mapping snapshot (%d rows).",
            defaults_warning_message="[DatabaseQuery] Falling back to built-in default team mappings.",
        )
        self.mapping_dependency_degraded = result.degraded
        self.mapping_dependency_reason = result.reason

    async def _get_table_columns(self, table_name: str) -> set[str]:
        cached = self._table_columns_cache.get(table_name)
        if cached is not None:
            return cached

        columns: set[str] = set()
        cursor = None
        try:
            await self._ensure_team_mappings_loaded()
            cursor = self.connection.cursor(row_factory=dict_row)
            await cursor.execute(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = 'public'
                  AND table_name = %s
                """,
                (table_name,),
            )
            rows = await cursor.fetchall()
            columns = {str(row["column_name"]).lower() for row in rows}
        except Exception as e:
            logger.warning(
                "[DatabaseQuery] Failed to inspect columns for table '%s': %s",
                table_name,
                type(e).__name__,
            )
            raise
        finally:
            if cursor is not None:
                try:
                    await cursor.close()
                except Exception as close_error:
                    logger.warning(
                        "[DatabaseQuery] Failed to close column cursor for '%s': %s",
                        table_name,
                        type(close_error).__name__,
                    )

        self._table_columns_cache[table_name] = columns
        return columns

    @staticmethod
    def _normalize_award_type_value(award_type: str | None) -> str:
        raw = (award_type or "").strip()
        if not raw:
            return ""

        compact = raw.lower().replace("-", " ").replace("_", " ")
        compact = " ".join(compact.split())

        if compact in {"mvp", "최우수선수", "최우수 선수"}:
            return "mvp"
        if compact in {
            "rookie",
            "rookie of the year",
            "신인왕",
            "신인상",
            "루키",
        }:
            return "rookie"
        if compact in {
            "golden glove",
            "goldenglove",
            "골든글러브",
            "골글",
            "황금장갑",
        }:
            return "golden_glove"
        if compact in {
            "korean series mvp",
            "한국시리즈 mvp",
            "코리안시리즈 mvp",
            "ks mvp",
        }:
            return "korean_series_mvp"
        if compact in {
            "all star mvp",
            "all-star mvp",
            "올스타 mvp",
            "올스타전 mvp",
        }:
            return "all_star_mvp"

        return compact.replace(" ", "_")

    def get_team_variants(
        self, team_input: str, season_year: int | None = None
    ) -> List[str]:
        """
        팀 코드의 모든 변형(Legacy + Canonical)을 반환합니다.
        SQL 'IN' 절에 사용하기 위함입니다.
        """
        return self.team_resolver.query_variants(team_input, season_year)

    def get_team_name(self, team_code: str, season_year: int | None = None) -> str:
        return self.team_resolver.display_name(team_code, season_year)

    def safe_float(self, value: Any, default: float = 0.0) -> float:
        """NULL 값을 안전하게 float로 변환합니다."""
        if value is None:
            return default
        try:
            return float(value)
        except (ValueError, TypeError):
            return default

    def safe_int(self, value: Any, default: int = 0) -> int:
        """NULL 값을 안전하게 int로 변환합니다."""
        if value is None:
            return default
        try:
            return int(value)
        except (ValueError, TypeError):
            return default

    def get_team_code(self, team_input: str, season_year: int | None = None) -> str:
        """통계 테이블용 코드를 반환합니다 (기본값)"""
        return self.team_resolver.resolve_canonical(team_input, season_year)

    def get_game_team_code(
        self, team_input: str, season_year: int | None = None
    ) -> str:
        """경기/순위 테이블용 코드를 반환합니다"""
        return self.team_resolver.resolve_canonical(team_input, season_year)

    def _is_regular_analysis_team(self, team_input: str) -> bool:
        canonical_team = self.team_resolver.resolve_canonical(team_input)
        return canonical_team in CANONICAL_CODES

    def _record_team_query_result(
        self, query_name: str, team_name: str, year: int | None, result: Dict[str, Any]
    ) -> None:
        self.team_resolution_metrics.record_query_result(
            source=f"DatabaseQueryTool.{query_name}",
            season_year=year,
            found=bool(result.get("found")),
            error=result.get("error"),
        )
        self.team_resolution_metrics.maybe_log(
            logger, f"DatabaseQueryTool.{query_name}"
        )

    @staticmethod
    def _canonical_team_expr(column_name: str) -> str:
        return f"""
            CASE
                WHEN {column_name} IN ('HT') THEN 'KIA'
                WHEN {column_name} IN ('DO', 'OB') THEN 'DB'
                WHEN {column_name} IN ('KI', 'NX', 'WO', 'KW') THEN 'KH'
                WHEN {column_name} IN ('SK', 'SL') THEN 'SSG'
                WHEN {column_name} IN ('BE') THEN 'HH'
                WHEN {column_name} IN ('MBC') THEN 'LG'
                WHEN {column_name} IN ('LOT') THEN 'LT'
                ELSE {column_name}
            END
        """

    async def get_player_career_stats(
        self,
        player_name: str,
        position: str = "both",  # "batting", "pitching", "both"
    ) -> Dict[str, Any]:
        """
        특정 선수의 통산 통계를 실제 DB에서 계산하여 조회합니다.

        Args:
            player_name: 선수명 (부분 매칭 지원)
            position: 조회할 포지션 ("batting", "pitching", "both")

        Returns:
            실제 DB에서 계산된 선수 통산 통계 딕셔너리
        """
        logger.info(f"[DatabaseQuery] Querying career stats: {player_name}, {position}")

        result = {
            "player_name": player_name,
            "career": True,
            "batting_stats": None,
            "pitching_stats": None,
            "found": False,
            "error": None,
        }

        try:
            await self._ensure_team_mappings_loaded()
            cursor = self.connection.cursor(row_factory=dict_row)

            # Resolve the requested name to one internal player identity before
            # aggregating either batting or pitching records.
            check_query = f"""
                SELECT DISTINCT
                    player_id,
                    name,
                    CASE WHEN LOWER(name) = LOWER(%s) THEN 0 ELSE 1 END AS exact_match_order,
                    CASE
                        WHEN player_id = {_canonical_player_id_expr("player_id")} THEN 0
                        ELSE 1
                    END AS canonical_match_order
                FROM player_basic
                WHERE {real_player_sql("player_id")}
                  AND (LOWER(name) = LOWER(%s) OR LOWER(name) LIKE LOWER(%s))
                ORDER BY exact_match_order, canonical_match_order, player_id
                LIMIT 6
            """
            await cursor.execute(
                check_query,
                (player_name, player_name, f"%{player_name}%"),
            )
            existing_players = [dict(row) for row in await cursor.fetchall()]

            if not existing_players:
                result["error"] = (
                    f"선수 '{player_name}'을(를) 찾을 수 없습니다. 정확한 선수명을 확인해주세요."
                )
                logger.warning(
                    f"[DatabaseQuery] No player found matching: {player_name}"
                )
                return result
            else:
                logger.info(
                    "[DatabaseQuery] Found matching player identities: %s",
                    existing_players,
                )

            exact_matches = [
                row
                for row in existing_players
                if str(row.get("name") or "").casefold() == player_name.casefold()
            ]
            identity_candidates = exact_matches or existing_players
            unique_candidates: Dict[Any, Dict[str, Any]] = {}
            for candidate in identity_candidates:
                raw_player_id = candidate.get("player_id")
                canonical_player_id = _canonical_player_id_value(raw_player_id)
                identity_candidate = unique_candidates.get(canonical_player_id)
                if identity_candidate is None:
                    identity_candidate = {
                        "player_id": canonical_player_id,
                        "player_name": candidate.get("name"),
                        "source_player_ids": [],
                    }
                    unique_candidates[canonical_player_id] = identity_candidate
                if raw_player_id not in identity_candidate["source_player_ids"]:
                    identity_candidate["source_player_ids"].append(raw_player_id)
                if raw_player_id == canonical_player_id:
                    identity_candidate["player_name"] = candidate.get("name")

            resolved_candidates = list(unique_candidates.values())
            if (
                len(resolved_candidates) != 1
                or resolved_candidates[0].get("player_id") is None
            ):
                required_data = f"선수 {player_name}의 통산 기록 식별"
                required_fields = "player_id, player_name"
                result["error"] = "MANUAL_BASEBALL_DATA_REQUIRED"
                result["message"] = (
                    "MANUAL_BASEBALL_DATA_REQUIRED: 내부 선수 기록에서 이름으로 선수를 "
                    "유일하게 식별할 수 없습니다. 필요한 내부 자료: "
                    f"{required_data}; 필수 항목: {required_fields}. "
                    "신뢰된 내부 DB 또는 승인된 내부 동기화 경로로 식별 자료를 제공해 주세요."
                )
                result["identity_candidates"] = resolved_candidates
                result["manual_data_required"] = {
                    "required_data": required_data,
                    "required_fields": required_fields,
                    "expected_source": "trusted_internal_database_or_approved_internal_sync",
                }
                return result

            resolved_identity = resolved_candidates[0]
            player_id = resolved_identity["player_id"]
            player_name = resolved_identity["player_name"]
            result["player_id"] = player_id
            result["player_name"] = player_name

            # 타격 통산 통계 조회 (합계)
            if position in ["batting", "both"]:
                batting_canonical_player_expr = _canonical_player_id_expr(
                    "psb.player_id"
                )
                batting_query = f"""
                    WITH normalized_batting AS (
                        SELECT
                            psb.*,
                            {batting_canonical_player_expr} AS canonical_player_id,
                            ROW_NUMBER() OVER (
                                PARTITION BY {batting_canonical_player_expr},
                                             psb.season, psb.team_code
                                ORDER BY
                                    CASE
                                        WHEN psb.player_id = {batting_canonical_player_expr}
                                        THEN 0 ELSE 1
                                    END,
                                    psb.plate_appearances DESC NULLS LAST,
                                    psb.updated_at DESC NULLS LAST,
                                    psb.id DESC
                            ) AS canonical_row_number
                        FROM player_season_batting psb
                        WHERE psb.league = 'REGULAR'
                          AND {batting_canonical_player_expr} = %s
                    )
                    SELECT 
                        psb.canonical_player_id as player_id,
                        pb.name as player_name,
                        COUNT(DISTINCT psb.season) as seasons_played,
                        SUM(psb.games) as total_games,
                        SUM(psb.plate_appearances) as total_pa,
                        SUM(psb.at_bats) as total_ab,
                        SUM(psb.hits) as total_hits,
                        SUM(psb.doubles) as total_doubles,
                        SUM(psb.triples) as total_triples,
                        SUM(psb.home_runs) as total_home_runs,
                        SUM(psb.rbi) as total_rbi,
                        SUM(psb.runs) as total_runs,
                        SUM(psb.walks) as total_walks,
                        SUM(psb.strikeouts) as total_strikeouts,
                        SUM(psb.stolen_bases) as total_stolen_bases,
                        ROUND((CASE WHEN SUM(COALESCE(psb.at_bats, 0)) > 0
                                   THEN SUM(COALESCE(psb.hits, 0))::decimal /
                                        SUM(COALESCE(psb.at_bats, 0))
                                   ELSE 0 END)::numeric, 3) as career_avg,
                        ROUND((CASE WHEN SUM(COALESCE(psb.at_bats, 0) +
                                             COALESCE(psb.walks, 0) +
                                             COALESCE(psb.hbp, 0) +
                                             COALESCE(psb.sacrifice_flies, 0)) > 0
                                   THEN (SUM(COALESCE(psb.hits, 0)) +
                                         SUM(COALESCE(psb.walks, 0)) +
                                         SUM(COALESCE(psb.hbp, 0)))::decimal /
                                         SUM(COALESCE(psb.at_bats, 0) +
                                             COALESCE(psb.walks, 0) +
                                             COALESCE(psb.hbp, 0) +
                                             COALESCE(psb.sacrifice_flies, 0))
                                   ELSE 0 END)::numeric, 3) as career_obp,
                        ROUND((CASE WHEN SUM(COALESCE(psb.at_bats, 0)) > 0
                                   THEN (SUM(COALESCE(psb.hits, 0)) +
                                         SUM(COALESCE(psb.doubles, 0)) +
                                         2 * SUM(COALESCE(psb.triples, 0)) +
                                         3 * SUM(COALESCE(psb.home_runs, 0)))::decimal /
                                        SUM(COALESCE(psb.at_bats, 0))
                                   ELSE 0 END)::numeric, 3) as career_slg
                    FROM normalized_batting psb
                    JOIN player_basic pb ON psb.canonical_player_id = pb.player_id
                    JOIN (
                        SELECT *
                        FROM (
                            SELECT
                                ks.*,
                                ROW_NUMBER() OVER (
                                    PARTITION BY season_year ORDER BY season_id
                                ) AS season_row_number
                            FROM kbo_seasons ks
                            WHERE league_type_code = %s
                        ) ranked_seasons
                        WHERE season_row_number = 1
                    ) ks
                        ON psb.season = ks.season_year
                    WHERE psb.canonical_row_number = 1
                    AND psb.plate_appearances >= 10  -- 최소 기준
                    GROUP BY psb.canonical_player_id, pb.name
                    ORDER BY total_home_runs DESC
                    LIMIT 1
                """
                await cursor.execute(batting_query, (player_id, 0))
                batting_row = await cursor.fetchone()

                if batting_row:
                    batting_stats = dict(batting_row)
                    # OPS 계산
                    if batting_stats["career_obp"] and batting_stats["career_slg"]:
                        batting_stats["career_ops"] = round(
                            batting_stats["career_obp"] + batting_stats["career_slg"], 3
                        )

                    result["batting_stats"] = batting_stats
                    result["found"] = True
                    logger.info(
                        f"[DatabaseQuery] Found career batting stats for {player_name}"
                    )

            # 투구 통산 통계 조회 (합계 및 평균)
            if position in ["pitching", "both"]:
                pitching_canonical_player_expr = _canonical_player_id_expr(
                    "psp.player_id"
                )
                pitching_query = f"""
                    WITH normalized_pitching AS (
                        SELECT
                            psp.*,
                            {pitching_canonical_player_expr} AS canonical_player_id,
                            ROW_NUMBER() OVER (
                                PARTITION BY {pitching_canonical_player_expr},
                                             psp.season, psp.team_code
                                ORDER BY
                                    CASE
                                        WHEN psp.player_id = {pitching_canonical_player_expr}
                                        THEN 0 ELSE 1
                                    END,
                                    psp.innings_pitched DESC NULLS LAST,
                                    psp.updated_at DESC NULLS LAST,
                                    psp.id DESC
                            ) AS canonical_row_number
                        FROM player_season_pitching psp
                        WHERE psp.league = 'REGULAR'
                          AND {pitching_canonical_player_expr} = %s
                    )
                    SELECT 
                        psp.canonical_player_id as player_id,
                        pb.name as player_name,
                        COUNT(DISTINCT psp.season) as seasons_played,
                        SUM(psp.games) as total_games,
                        SUM(psp.games_started) as total_games_started,
                        SUM(psp.wins) as total_wins,
                        SUM(psp.losses) as total_losses,
                        SUM(psp.saves) as total_saves,
                        SUM(psp.holds) as total_holds,
                        SUM(psp.innings_pitched) as total_innings_pitched,
                        SUM(psp.strikeouts) as total_strikeouts,
                        SUM(psp.walks_allowed) as total_walks_allowed,
                        SUM(psp.hits_allowed) as total_hits_allowed,
                        SUM(psp.home_runs_allowed) as total_home_runs_allowed,
                        SUM(psp.earned_runs) as total_earned_runs,
                        ROUND((CASE WHEN SUM(psp.innings_pitched) > 0 
                                   THEN (SUM(psp.earned_runs) * 9.0) / SUM(psp.innings_pitched) 
                                   ELSE 0 END)::numeric, 2) as career_era,
                        ROUND((CASE WHEN SUM(psp.innings_pitched) > 0 
                                   THEN (SUM(psp.hits_allowed) + SUM(psp.walks_allowed)) / SUM(psp.innings_pitched) 
                                   ELSE 0 END)::numeric, 2) as career_whip
                    FROM normalized_pitching psp
                    JOIN player_basic pb ON psp.canonical_player_id = pb.player_id
                    JOIN (
                        SELECT *
                        FROM (
                            SELECT
                                ks.*,
                                ROW_NUMBER() OVER (
                                    PARTITION BY season_year ORDER BY season_id
                                ) AS season_row_number
                            FROM kbo_seasons ks
                            WHERE league_type_code = %s
                        ) ranked_seasons
                        WHERE season_row_number = 1
                    ) ks
                        ON psp.season = ks.season_year
                    WHERE psp.canonical_row_number = 1
                    AND psp.innings_pitched >= 1  -- 최소 기준
                    GROUP BY psp.canonical_player_id, pb.name
                    ORDER BY total_wins DESC
                    LIMIT 1
                """
                await cursor.execute(pitching_query, (player_id, 0))
                pitching_row = await cursor.fetchone()

                if pitching_row:
                    result["pitching_stats"] = dict(pitching_row)
                    result["found"] = True
                    logger.info(
                        f"[DatabaseQuery] Found career pitching stats for {player_name}"
                    )

        except Exception as e:
            logger.error(
                f"[DatabaseQuery] Error querying career stats: {type(e).__name__}"
            )
            result["error"] = str(e)
        finally:
            if "cursor" in locals():
                await cursor.close()

        return result

    async def get_player_season_stats(
        self,
        player_name: str,
        year: int,
        position: str = "both",  # "batting", "pitching", "both"
    ) -> Dict[str, Any]:
        """
        특정 선수의 시즌 통계를 실제 DB에서 조회합니다.

        Args:
            player_name: 선수명 (정확 일치 우선, 유일한 경우 부분 매칭 지원)
            year: 시즌 년도
            position: 조회할 포지션 ("batting", "pitching", "both")

        Returns:
            식별 가능한 선수 통계 또는 모호성 시 수동 식별 요청
        """
        logger.info(
            f"[DatabaseQuery] Querying player stats: {player_name}, {year}, {position}"
        )

        result = {
            "player_name": player_name,
            "year": year,
            "batting_stats": None,
            "pitching_stats": None,
            "found": False,
            "error": None,
            "season_data_available": None,
        }

        if not isinstance(player_name, str) or not player_name.strip():
            required_data = f"{year}년 선수 시즌 통계 조회 대상"
            required_fields = "비어 있지 않은 player_name"
            result["error"] = "MANUAL_BASEBALL_DATA_REQUIRED"
            result["message"] = (
                "MANUAL_BASEBALL_DATA_REQUIRED: 선수명이 비어 있어 조회 대상을 "
                f"식별할 수 없습니다. 필요한 내부 자료: {required_data}; "
                f"필수 항목: {required_fields}."
            )
            result["manual_data_required"] = {
                "year": year,
                "required_data": required_data,
                "required_fields": required_fields,
                "expected_source": "operator_provided_player_identity",
            }
            return result

        escaped_player_name = (
            player_name.replace("!", "!!").replace("%", "!%").replace("_", "!_")
        )

        try:
            await self._ensure_team_mappings_loaded()
            cursor = self.connection.cursor(row_factory=dict_row)

            async def fetch_candidates(stat_type: str) -> List[Dict[str, Any]]:
                if stat_type == "batting":
                    table_name = "player_season_batting"
                    stats_alias = "psb"
                    workload_column = "plate_appearances"
                    stat_columns = """
                        psb.season AS season_year,
                        psb.plate_appearances, psb.at_bats, psb.hits,
                        psb.doubles, psb.triples, psb.home_runs, psb.rbi,
                        psb.runs, psb.walks, psb.strikeouts, psb.stolen_bases,
                        psb.caught_stealing, psb.avg, psb.obp, psb.slg,
                        psb.ops, psb.babip
                    """
                else:
                    table_name = "player_season_pitching"
                    stats_alias = "psp"
                    workload_column = "innings_pitched"
                    stat_columns = """
                        psp.season AS season_year,
                        psp.games, psp.games_started, psp.wins, psp.losses,
                        psp.saves, psp.holds, psp.innings_pitched,
                        psp.hits_allowed, psp.runs_allowed, psp.earned_runs,
                        psp.home_runs_allowed, psp.walks_allowed,
                        psp.strikeouts, psp.era, psp.whip
                    """

                query = f"""
                    WITH player_rows AS (
                        SELECT
                            pb.player_id AS player_id,
                            pb.name AS player_name,
                            t.team_name AS team_name,
                            {stats_alias}.team_code AS team_code,
                            {stat_columns},
                            ROW_NUMBER() OVER (
                                PARTITION BY pb.player_id, {stats_alias}.team_code
                                ORDER BY
                                    CASE
                                        WHEN LOWER(pb.name) = LOWER(%s) THEN 0
                                        ELSE 1
                                    END,
                                    {stats_alias}.{workload_column} DESC,
                                    pb.name
                            ) AS team_row_num
                        FROM {table_name} {stats_alias}
                        JOIN player_basic pb
                            ON {stats_alias}.player_id = pb.player_id
                        LEFT JOIN teams t
                            ON {stats_alias}.team_code = t.team_id
                        WHERE {real_player_sql(f"{stats_alias}.player_id")}
                          AND LOWER(pb.name) LIKE LOWER(%s)
                          ESCAPE '!'
                          AND {stats_alias}.season = %s
                    )
                    SELECT *
                    FROM player_rows
                    WHERE team_row_num = 1
                    ORDER BY
                        CASE
                            WHEN LOWER(player_name) = LOWER(%s) THEN 0
                            ELSE 1
                        END,
                        {workload_column} DESC,
                        player_name,
                        player_id,
                        team_code
                    LIMIT 2
                """
                await cursor.execute(
                    query,
                    (player_name, f"%{escaped_player_name}%", year, player_name),
                )
                return [dict(row) for row in await cursor.fetchall()]

            await cursor.execute(
                f"""
                    SELECT DISTINCT player_id, name
                    FROM player_basic
                    WHERE {real_player_sql("player_id")}
                      AND LOWER(name) = LOWER(%s)
                    ORDER BY player_id
                    LIMIT 2
                """,
                (player_name,),
            )
            exact_player_identities = [dict(row) for row in await cursor.fetchall()]

            candidate_rows: Dict[str, List[Dict[str, Any]]] = {}
            unresolved_partial_rows: Dict[str, List[Dict[str, Any]]] = {}
            if position == "both":
                requested_stat_types = ["batting", "pitching"]
            elif position in ["batting", "pitching"]:
                requested_stat_types = [position]
            else:
                requested_stat_types = []

            for stat_type in requested_stat_types:
                rows = await fetch_candidates(stat_type)
                exact_rows = [
                    row
                    for row in rows
                    if str(row.get("player_name") or "").casefold()
                    == player_name.casefold()
                ]
                if exact_player_identities and not exact_rows:
                    candidate_rows[stat_type] = []
                    unresolved_partial_rows[stat_type] = rows
                else:
                    candidate_rows[stat_type] = (
                        exact_rows if exact_player_identities else exact_rows or rows
                    )

            identity_candidates: Dict[tuple, Dict[str, Any]] = {}
            identity_is_incomplete = False
            if len(exact_player_identities) > 1:
                identity_is_incomplete = True
                for identity in exact_player_identities:
                    player_id = identity.get("player_id")
                    identity_candidates[(player_id, None)] = {
                        "player_id": player_id,
                        "player_name": identity.get("name"),
                        "team_code": None,
                    }
            else:
                for rows in candidate_rows.values():
                    for row in rows:
                        player_id = row.get("player_id")
                        team_code = row.get("team_code")
                        if player_id is None or not team_code:
                            identity_is_incomplete = True
                        identity_candidates[(player_id, team_code)] = {
                            "player_id": player_id,
                            "player_name": row.get("player_name"),
                            "team_code": team_code,
                        }

                if exact_player_identities and any(unresolved_partial_rows.values()):
                    identity_is_incomplete = True
                    for identity in exact_player_identities:
                        player_id = identity.get("player_id")
                        identity_candidates.setdefault(
                            (player_id, None),
                            {
                                "player_id": player_id,
                                "player_name": identity.get("name"),
                                "team_code": None,
                            },
                        )
                    for rows in unresolved_partial_rows.values():
                        for row in rows:
                            player_id = row.get("player_id")
                            team_code = row.get("team_code")
                            identity_candidates[(player_id, team_code)] = {
                                "player_id": player_id,
                                "player_name": row.get("player_name"),
                                "team_code": team_code,
                            }

                if exact_player_identities and not identity_candidates:
                    exact_identity = exact_player_identities[0]
                    player_id = exact_identity.get("player_id")
                    identity_candidates[(player_id, None)] = {
                        "player_id": player_id,
                        "player_name": exact_identity.get("name"),
                        "team_code": None,
                    }
                    identity_is_incomplete = True

            if identity_is_incomplete or len(identity_candidates) > 1:
                candidates = list(identity_candidates.values())
                required_data = (
                    f"{year}년 {player_name} 선수의 {position} 시즌 통계 식별"
                )
                required_fields = (
                    "player_id, player_name, team_code, requested position, season"
                )
                message = (
                    "MANUAL_BASEBALL_DATA_REQUIRED: 내부 시즌 기록에서 선수 또는 팀을 "
                    "유일하게 식별할 수 없습니다. 필요한 내부 자료: "
                    f"{required_data}; 필수 항목: {required_fields}. "
                    "신뢰된 내부 DB 또는 승인된 내부 동기화 경로로 식별 자료를 제공해 주세요."
                )
                result["error"] = "MANUAL_BASEBALL_DATA_REQUIRED"
                result["message"] = message
                result["identity_candidates"] = candidates
                result["manual_data_required"] = {
                    "year": year,
                    "required_data": required_data,
                    "required_fields": required_fields,
                    "expected_source": "trusted_internal_database_or_approved_internal_sync",
                }
                return result

            resolved_identity = next(iter(identity_candidates), None)
            for stat_type, rows in candidate_rows.items():
                if not rows:
                    continue
                row = rows[0]
                if (row.get("player_id"), row.get("team_code")) != resolved_identity:
                    continue
                stat_row = dict(row)
                stat_row.pop("team_row_num", None)
                result[f"{stat_type}_stats"] = stat_row
                result["found"] = True
                logger.info(
                    "[DatabaseQuery] Found %s stats for %s",
                    stat_type,
                    player_name,
                )

            result["season_data_available"] = await self._season_player_stats_available(
                cursor, year, position
            )

        except Exception as e:
            logger.error(
                f"[DatabaseQuery] Error querying player stats: {type(e).__name__}"
            )
            result["error"] = str(e)
        finally:
            if "cursor" in locals():
                await cursor.close()

        return result

    async def get_player_season_stats_batch(
        self,
        player_names: List[str],
        year: int,
        position: str = "both",
    ) -> List[Dict[str, Any]]:
        """
        여러 선수의 시즌 통계를 한 번의 번들 조회로 가져옵니다.

        Returns:
            입력 순서를 유지하는 결과 목록
        """
        logger.info(
            "[DatabaseQuery] Querying player stats batch: count=%d, year=%s, position=%s",
            len(player_names),
            year,
            position,
        )

        def _empty_result(requested_name: str) -> Dict[str, Any]:
            return {
                "requested_player_name": requested_name,
                "player_name": requested_name,
                "resolved_player_name": None,
                "year": year,
                "batting_stats": None,
                "pitching_stats": None,
                "found": False,
                "error": None,
                "batch_lookup": True,
            }

        normalized_names = [
            str(name or "").strip() for name in player_names if str(name or "").strip()
        ]
        if not normalized_names:
            return []

        results = [_empty_result(name) for name in normalized_names]
        results_by_name = {
            result["requested_player_name"]: result for result in results
        }

        values_sql = ", ".join(["(%s, %s)"] * len(normalized_names))
        values_params: List[Any] = []
        for index, requested_name in enumerate(normalized_names):
            values_params.extend([index, requested_name])

        if is_oracle_baseball_connection(self.connection):
            requested_rows_sql = " UNION ALL ".join(
                "SELECT %s AS player_order, %s AS requested_name FROM dual"
                for _ in normalized_names
            )
        else:
            requested_rows_sql = f"VALUES {values_sql}"
        requested_cte = (
            "WITH requested(player_order, requested_name) AS ("
            f"{requested_rows_sql}"
            ")"
        )

        batting_query = f"""
            {requested_cte},
            ranked AS (
                SELECT
                    requested.player_order,
                    requested.requested_name,
                    pb.name AS resolved_player_name,
                    t.team_name,
                    psb.season AS season_year,
                    psb.plate_appearances,
                    psb.at_bats,
                    psb.hits,
                    psb.doubles,
                    psb.triples,
                    psb.home_runs,
                    psb.rbi,
                    psb.runs,
                    psb.walks,
                    psb.strikeouts,
                    psb.stolen_bases,
                    psb.caught_stealing,
                    psb.avg,
                    psb.obp,
                    psb.slg,
                    psb.ops,
                    psb.babip,
                    ROW_NUMBER() OVER (
                        PARTITION BY requested.player_order
                        ORDER BY
                            CASE
                                WHEN LOWER(pb.name) = LOWER(requested.requested_name) THEN 0
                                ELSE 1
                            END,
                            psb.plate_appearances DESC,
                            pb.name
                    ) AS row_num
                FROM requested
                JOIN player_basic pb
                    ON LOWER(pb.name) LIKE LOWER('%%' || requested.requested_name || '%%')
                JOIN player_season_batting psb
                    ON psb.player_id = pb.player_id
                    AND psb.season = %s
                    AND {real_player_sql("pb.player_id")}
                LEFT JOIN teams t
                    ON psb.team_code = t.team_id
            )
            SELECT *
            FROM ranked
            WHERE row_num = 1
            ORDER BY player_order
        """

        pitching_query = f"""
            {requested_cte},
            ranked AS (
                SELECT
                    requested.player_order,
                    requested.requested_name,
                    pb.name AS resolved_player_name,
                    t.team_name,
                    psp.season AS season_year,
                    psp.games,
                    psp.games_started,
                    psp.wins,
                    psp.losses,
                    psp.saves,
                    psp.holds,
                    psp.innings_pitched,
                    psp.hits_allowed,
                    psp.runs_allowed,
                    psp.earned_runs,
                    psp.home_runs_allowed,
                    psp.walks_allowed,
                    psp.strikeouts,
                    psp.era,
                    psp.whip,
                    ROW_NUMBER() OVER (
                        PARTITION BY requested.player_order
                        ORDER BY
                            CASE
                                WHEN LOWER(pb.name) = LOWER(requested.requested_name) THEN 0
                                ELSE 1
                            END,
                            psp.innings_pitched DESC,
                            pb.name
                    ) AS row_num
                FROM requested
                JOIN player_basic pb
                    ON LOWER(pb.name) LIKE LOWER('%%' || requested.requested_name || '%%')
                JOIN player_season_pitching psp
                    ON psp.player_id = pb.player_id
                    AND psp.season = %s
                    AND {real_player_sql("pb.player_id")}
                LEFT JOIN teams t
                    ON psp.team_code = t.team_id
            )
            SELECT *
            FROM ranked
            WHERE row_num = 1
            ORDER BY player_order
        """

        try:
            await self._ensure_team_mappings_loaded()
            cursor = self.connection.cursor(row_factory=dict_row)

            if position in ["batting", "both"]:
                await cursor.execute(batting_query, (*values_params, year))
                for row in await cursor.fetchall():
                    row_dict = dict(row)
                    requested_name = str(row_dict.pop("requested_name"))
                    row_dict.pop("player_order", None)
                    row_dict.pop("row_num", None)
                    row_dict["player_name"] = row_dict.pop(
                        "resolved_player_name", requested_name
                    )
                    result = results_by_name.get(requested_name)
                    if result is None:
                        continue
                    result["batting_stats"] = row_dict
                    result["resolved_player_name"] = row_dict.get("player_name")
                    result["player_name"] = (
                        row_dict.get("player_name") or requested_name
                    )
                    result["found"] = True

            if position in ["pitching", "both"]:
                await cursor.execute(pitching_query, (*values_params, year))
                for row in await cursor.fetchall():
                    row_dict = dict(row)
                    requested_name = str(row_dict.pop("requested_name"))
                    row_dict.pop("player_order", None)
                    row_dict.pop("row_num", None)
                    row_dict["player_name"] = row_dict.pop(
                        "resolved_player_name", requested_name
                    )
                    result = results_by_name.get(requested_name)
                    if result is None:
                        continue
                    result["pitching_stats"] = row_dict
                    if not result.get("resolved_player_name"):
                        result["resolved_player_name"] = row_dict.get("player_name")
                        result["player_name"] = (
                            row_dict.get("player_name") or requested_name
                        )
                    result["found"] = True

        except Exception as e:
            logger.error(
                f"[DatabaseQuery] Error querying batch player stats: {type(e).__name__}"
            )
            for result in results:
                result["error"] = str(e)
        finally:
            if "cursor" in locals():
                await cursor.close()

        return results

    async def get_team_leaderboard(
        self,
        stat_name: str,
        year: int,
        position: str,
        team_filter: Optional[str] = None,
        limit: int = 10,
    ) -> Dict[str, Any]:
        """
        특정 통계 지표의 리더보드를 실제 DB에서 조회합니다.

        Args:
            stat_name: 통계 지표명 (예: "ops", "era", "home_runs")
            year: 시즌 년도
            position: "batting" 또는 "pitching"
            team_filter: 특정 팀만 필터링 (선택적)
            limit: 상위 몇 명까지 조회할지

        Returns:
            실제 DB에서 조회된 리더보드 딕셔너리
        """
        logger.info(
            f"[DatabaseQuery] Querying leaderboard: {stat_name}, {year}, {position}"
        )

        result = {
            "stat_name": stat_name,
            "year": year,
            "position": position,
            "team_filter": team_filter,
            "leaderboard": [],
            "found": False,
            "total_qualified_players": 0,
            "error": None,
            "season_data_available": None,
        }

        normalized_stat = "".join(
            character for character in str(stat_name).lower() if character.isalnum()
        )
        if position == "batting" and normalized_stat in {
            "득점권타율",
            "scoringpositionavg",
            "rispavg",
            "rispbattingaverage",
        }:
            message = (
                "MANUAL_BASEBALL_DATA_REQUIRED: 득점권 타율 리더보드는 현재 "
                "내부 DB에서 지원되지 않습니다. 필요 자료: 선수 식별자, 시즌·리그 "
                "범위, 득점권 타수와 안타. 자료는 신뢰된 내부 DB 또는 승인된 내부 "
                "동기화 경로로 제공해 주세요."
            )
            result["error"] = "MANUAL_BASEBALL_DATA_REQUIRED"
            result["message"] = message
            result["manual_data_required"] = {
                "year": year,
                "required_data": "득점권 타율 리더보드",
                "required_fields": "선수 ID/이름, 시즌·리그 범위, 득점권 타수와 안타",
                "expected_source": "trusted_internal_database_or_approved_internal_sync",
            }
            return result

        try:
            await self._ensure_team_mappings_loaded()
            cursor = self.connection.cursor(row_factory=dict_row)

            # 통계 지표에 따른 쿼리 구성
            if position == "batting":
                # 타격 통계 리더보드
                stat_mapping = {
                    "ops": ("ops", "DESC", 100),  # (컬럼명, 정렬순서, 최소 타석)
                    "타율": ("avg", "DESC", 100),
                    "avg": ("avg", "DESC", 100),
                    "홈런": ("home_runs", "DESC", 0),
                    "home_runs": ("home_runs", "DESC", 0),
                    "타점": ("rbi", "DESC", 100),
                    "rbi": ("rbi", "DESC", 100),
                    "출루율": ("obp", "DESC", 100),
                    "obp": ("obp", "DESC", 100),
                    "장타율": ("slg", "DESC", 100),
                    "slg": ("slg", "DESC", 100),
                    "wrc_plus": ("wrc_plus", "DESC", 100),
                    "도루": ("stolen_bases", "DESC", 0),
                    "stolen_bases": ("stolen_bases", "DESC", 0),
                    "안타": ("hits", "DESC", 0),
                    "hits": ("hits", "DESC", 0),
                    "득점": ("runs", "DESC", 0),
                    "runs": ("runs", "DESC", 0),
                    "삼진": ("strikeouts", "DESC", 0),
                    "strikeouts": ("strikeouts", "DESC", 0),
                    "gdp": ("gdp", "DESC", 0),
                    "병살": ("gdp", "DESC", 0),
                    "도루성공률": (
                        "CASE WHEN (stolen_bases + caught_stealing) > 0 THEN stolen_bases::double precision / (stolen_bases + caught_stealing) ELSE NULL END",
                        "DESC",
                        0,
                    ),
                    "도루 성공률": (
                        "CASE WHEN (stolen_bases + caught_stealing) > 0 THEN stolen_bases::double precision / (stolen_bases + caught_stealing) ELSE NULL END",
                        "DESC",
                        0,
                    ),
                    "sb_success_rate": (
                        "CASE WHEN (stolen_bases + caught_stealing) > 0 THEN stolen_bases::double precision / (stolen_bases + caught_stealing) ELSE NULL END",
                        "DESC",
                        0,
                    ),
                    "득점권타율": ("scoring_position_avg", "DESC", 0),
                    "득점권 타율": ("scoring_position_avg", "DESC", 0),
                    "scoring_position_avg": ("scoring_position_avg", "DESC", 0),
                    "홈승률": ("home_win_rate", "DESC", 0),
                    "홈 승률": ("home_win_rate", "DESC", 0),
                    "home_win_rate": ("home_win_rate", "DESC", 0),
                }

                if stat_name.lower() not in stat_mapping:
                    result["error"] = f"지원하지 않는 타격 통계: {stat_name}"
                    return result

                # DB에 없는 통계 컬럼 예외 처리
                # home_win_rate는 팀별 계산이 가능하므로 여기서 별도 처리
                unsupported_cols = ["scoring_position_avg", "wrc_plus"]
                db_column, sort_order, min_pa = stat_mapping[stat_name.lower()]

                # Defense-in-depth: validate sort_order even though it comes from whitelist
                if sort_order not in ("ASC", "DESC"):
                    raise ValueError(f"Invalid sort order: {sort_order}")

                if db_column == "home_win_rate":
                    # 홈 승률 계산용 특수 쿼리 (팀별, 정규시즌 종료/무승부 경기만 집계)
                    not_dummy_condition = (
                        "AND NVL(g.is_dummy, 0) = 0"
                        if is_oracle_baseball_connection(self.connection)
                        else "AND g.is_dummy IS NOT TRUE"
                    )
                    mock_game_condition = (
                        "AND g.game_id NOT LIKE 'MOCK%'"
                        if is_oracle_baseball_connection(self.connection)
                        else "AND g.game_id NOT LIKE 'MOCK%%'"
                    )
                    completed_status_condition = f"AND {completed_game_status_sql('g')}"
                    base_conditions = """
                        WHERE COALESCE(
                                ks.season_year,
                                EXTRACT(YEAR FROM g.game_date)
                              ) = %s
                          AND COALESCE(ks.league_type_code, 0) = 0
                          {completed_status_condition}
                          AND g.home_score IS NOT NULL
                          AND g.away_score IS NOT NULL
                          AND t.franchise_id IS NOT NULL
                          {not_dummy_condition}
                          {mock_game_condition}
                    """.format(
                        completed_status_condition=completed_status_condition,
                        not_dummy_condition=not_dummy_condition,
                        mock_game_condition=mock_game_condition,
                    )
                    team_filter_condition = ""
                    params = [year]
                    if team_filter:
                        team_variants = list(
                            dict.fromkeys(
                                self.get_team_variants(team_filter, year) or []
                            )
                        )
                        if team_variants:
                            placeholders = ", ".join("%s" for _ in team_variants)
                            team_filter_condition = f"AND t.team_id IN ({placeholders})"
                            params.extend(team_variants)
                        else:
                            team_filter_condition = "AND 1 = 0"
                    params.append(limit)
                    query = """
                        SELECT
                            t.team_name AS team_name,
                            COALESCE(
                                ROUND(
                                    1.0 * SUM(CASE WHEN g.home_score > g.away_score THEN 1 ELSE 0 END)
                                    / NULLIF(SUM(CASE WHEN g.home_score <> g.away_score THEN 1 ELSE 0 END), 0),
                                    3
                                ),
                                0.0
                            ) AS win_rate,
                            COUNT(*) AS games,
                            SUM(CASE WHEN g.home_score > g.away_score THEN 1 ELSE 0 END) AS wins,
                            COUNT(*) OVER() AS total_qualified_teams
                        FROM game g
                        LEFT JOIN kbo_seasons ks ON g.season_id = ks.season_id
                        JOIN teams t ON g.home_team = t.team_id
                        {base_conditions}
                          {team_filter_condition}
                        GROUP BY t.team_id, t.team_name
                        ORDER BY win_rate DESC, t.team_name ASC
                        LIMIT %s
                    """.format(
                        base_conditions=base_conditions,
                        team_filter_condition=team_filter_condition,
                    )
                    await cursor.execute(query, tuple(params))
                    rows = await cursor.fetchall()

                    for row in rows:
                        if isinstance(row, dict):
                            team_name_val = row["team_name"]
                            win_rate_val = row["win_rate"]
                            games_val = row["games"]
                            wins_val = row["wins"]
                        else:
                            team_name_val, win_rate_val, games_val, wins_val = (
                                row[0],
                                row[1],
                                row[2],
                                row[3],
                            )
                        result["leaderboard"].append(
                            {
                                "team_name": team_name_val,
                                "stat_value": (
                                    float(win_rate_val)
                                    if win_rate_val is not None
                                    else 0.0
                                ),
                                "details": {
                                    "games": games_val,
                                    "wins": wins_val,
                                    "type": "team_home_win_rate",
                                },
                            }
                        )
                    result["found"] = bool(result["leaderboard"])
                    if rows:
                        first_row = rows[0]
                        total_qualified = (
                            first_row.get("total_qualified_teams")
                            if isinstance(first_row, dict)
                            else (first_row[4] if len(first_row) > 4 else None)
                        )
                        result["total_qualified_players"] = self.safe_int(
                            total_qualified, len(rows)
                        )
                    result["season_data_available"] = bool(rows)
                    if not rows and team_filter:
                        availability_query = f"""
                            SELECT COUNT(*) AS available_games
                            FROM game g
                            LEFT JOIN kbo_seasons ks ON g.season_id = ks.season_id
                            JOIN teams t ON g.home_team = t.team_id
                            {base_conditions}
                        """
                        await cursor.execute(availability_query, (year,))
                        availability_row = await cursor.fetchone()
                        available_games = (
                            availability_row.get("available_games")
                            if isinstance(availability_row, dict)
                            else (availability_row[0] if availability_row else 0)
                        )
                        result["season_data_available"] = bool(
                            availability_row and self.safe_int(available_games, 0)
                        )
                    return result

                if db_column in unsupported_cols:
                    result["error"] = (
                        f"현재 '{stat_name}'(컬럼: {db_column}) 데이터는 데이터베이스에서 원격으로 지원하지 않는 지표입니다."
                    )
                    return result

                # 팀 필터 조건 구성
                team_condition = ""
                params = [year]

                if team_filter:
                    # Dual-State Support: Use IN clause with variants
                    variants = self.get_team_variants(team_filter, year)
                    team_condition = "AND psb.team_code = ANY(%s)"
                    params.append(variants)

                params.extend([min_pa, limit])

                canonical_player_expr = _canonical_player_id_expr("psb.player_id")
                query = f"""
                    WITH normalized_batting AS (
                        SELECT
                            psb.*,
                            {canonical_player_expr} AS canonical_player_id,
                            CASE
                                WHEN psb.player_id = {canonical_player_expr} THEN 0
                                ELSE 1
                            END AS duplicate_priority,
                            ROW_NUMBER() OVER (
                                PARTITION BY {canonical_player_expr}, psb.team_code
                                ORDER BY
                                    CASE
                                        WHEN psb.player_id = {canonical_player_expr} THEN 0
                                        ELSE 1
                                    END,
                                    psb.plate_appearances DESC NULLS LAST,
                                    psb.updated_at DESC NULLS LAST,
                                    psb.id DESC
                            ) AS canonical_row_number
                        FROM player_season_batting psb
                        WHERE {real_player_sql("psb.player_id")}
                          AND psb.season = %s
                          AND psb.league = 'REGULAR'
                    ),
                    latest_batting AS (
                        SELECT
                            canonical_player_id AS player_id,
                            team_code,
                            plate_appearances,
                            avg,
                            obp,
                            slg,
                            ops,
                            home_runs,
                            rbi,
                            runs,
                            strikeouts,
                            stolen_bases,
                            caught_stealing,
                            gdp,
                            {db_column} as stat_value
                        FROM normalized_batting
                        WHERE canonical_row_number = 1
                    ),
                    qualified_batting AS (
                        SELECT
                            lb.player_id,
                            pb.name as player_name,
                            lb.team_code,
                            lb.stat_value,
                            lb.plate_appearances,
                            lb.avg,
                            lb.obp,
                            lb.slg,
                            lb.ops,
                            lb.home_runs,
                            lb.rbi,
                            lb.runs,
                            lb.strikeouts,
                            lb.stolen_bases,
                            lb.caught_stealing,
                            lb.gdp
                        FROM latest_batting lb
                        JOIN player_basic pb ON lb.player_id = pb.player_id
                        WHERE 1 = 1
                        {team_condition.replace('psb.', 'lb.')}
                        AND lb.plate_appearances >= %s
                        AND lb.stat_value IS NOT NULL
                    )
                    SELECT
                        *,
                        COUNT(*) OVER() as total_qualified_players
                    FROM qualified_batting
                    ORDER BY stat_value {sort_order}, plate_appearances DESC, player_name ASC
                    LIMIT %s
                """
                final_params = [year]
                if team_filter:
                    variants = self.get_team_variants(team_filter, year)
                    final_params.append(variants)
                final_params.extend([min_pa, limit])
                params = final_params

            elif position == "pitching":
                # 투구 통계 리더보드
                stat_mapping = {
                    "era": ("era", "ASC", 30),  # (컬럼명, 정렬순서, 최소 이닝)
                    "방어율": ("era", "ASC", 30),
                    "whip": ("whip", "ASC", 30),
                    "승": ("wins", "DESC", 30),
                    "wins": ("wins", "DESC", 30),
                    "삼진": ("strikeouts", "DESC", 30),
                    "strikeouts": ("strikeouts", "DESC", 30),
                    "세이브": ("saves", "DESC", 0),
                    "saves": ("saves", "DESC", 0),
                    "홀드": ("holds", "DESC", 0),
                    "holds": ("holds", "DESC", 0),
                    "innings_pitched": ("innings_pitched", "DESC", 0),
                    "innings": ("innings_pitched", "DESC", 0),
                    "이닝": ("innings_pitched", "DESC", 0),
                    "ip": ("innings_pitched", "DESC", 0),
                    "complete_games": ("complete_games", "DESC", 0),
                    "완투": ("complete_games", "DESC", 0),
                    "shutouts": ("shutouts", "DESC", 0),
                    "완봉": ("shutouts", "DESC", 0),
                    "avg_against": ("avg_against", "ASC", 30),
                    "피안타율": ("avg_against", "ASC", 30),
                    "quality_starts": ("quality_starts", "DESC", 0),
                    "qs": ("quality_starts", "DESC", 0),
                }

                if stat_name.lower() not in stat_mapping:
                    result["error"] = f"지원하지 않는 투구 통계: {stat_name}"
                    return result

                db_column, sort_order, min_ip = stat_mapping[stat_name.lower()]

                # Defense-in-depth: validate sort_order even though it comes from whitelist
                if sort_order not in ("ASC", "DESC"):
                    raise ValueError(f"Invalid sort order: {sort_order}")

                # 팀 필터 조건 구성
                team_condition = ""
                params = [year]

                if team_filter:
                    # Dual-State Support: Use IN clause with variants
                    variants = self.get_team_variants(team_filter, year)
                    team_condition = "AND psp.team_code = ANY(%s)"
                    params.append(variants)

                params.extend([min_ip, limit])

                canonical_player_expr = _canonical_player_id_expr("psp.player_id")
                query = f"""
                    WITH normalized_pitching AS (
                        SELECT
                            psp.*,
                            {canonical_player_expr} AS canonical_player_id,
                            CASE
                                WHEN psp.player_id = {canonical_player_expr} THEN 0
                                ELSE 1
                            END AS duplicate_priority,
                            ROW_NUMBER() OVER (
                                PARTITION BY {canonical_player_expr}, psp.team_code
                                ORDER BY
                                    CASE
                                        WHEN psp.player_id = {canonical_player_expr} THEN 0
                                        ELSE 1
                                    END,
                                    psp.innings_pitched DESC NULLS LAST,
                                    psp.updated_at DESC NULLS LAST,
                                    psp.id DESC
                            ) AS canonical_row_number
                        FROM player_season_pitching psp
                        WHERE {real_player_sql("psp.player_id")}
                          AND psp.season = %s
                          AND psp.league = 'REGULAR'
                    ),
                    latest_pitching AS (
                        SELECT
                            canonical_player_id AS player_id,
                            team_code,
                            innings_pitched,
                            era,
                            whip,
                            wins,
                            losses,
                            saves,
                            holds,
                            strikeouts,
                            complete_games,
                            shutouts,
                            avg_against,
                            quality_starts,
                            {db_column} as stat_value
                        FROM normalized_pitching
                        WHERE canonical_row_number = 1
                    ),
                    qualified_pitching AS (
                        SELECT
                            lp.player_id,
                            pb.name as player_name,
                            lp.team_code,
                            lp.stat_value,
                            lp.innings_pitched,
                            lp.era,
                            lp.whip,
                            lp.wins,
                            lp.losses,
                            lp.saves,
                            lp.holds,
                            lp.strikeouts,
                            lp.complete_games,
                            lp.shutouts,
                            lp.avg_against,
                            lp.quality_starts
                        FROM latest_pitching lp
                        JOIN player_basic pb ON lp.player_id = pb.player_id
                        WHERE 1 = 1
                        {team_condition.replace('psp.', 'lp.')}
                        AND lp.innings_pitched >= %s
                        AND lp.stat_value IS NOT NULL
                    )
                    SELECT
                        *,
                        COUNT(*) OVER() as total_qualified_players
                    FROM qualified_pitching
                    ORDER BY stat_value {sort_order}, innings_pitched DESC, player_name ASC
                    LIMIT %s
                """
                final_params = [year]
                if team_filter:
                    final_params.append(self.get_team_variants(team_filter, year))
                final_params.extend([min_ip, limit])
                params = final_params
            else:
                result["error"] = f"지원하지 않는 포지션: {position}"
                return result

            # 쿼리 실행
            await cursor.execute(query, params)
            rows = await cursor.fetchall()

            if rows:
                total_qualified_players = rows[0].get("total_qualified_players")
                for row in rows:
                    team_code = row.get("team_code")
                    display_team_name = self.get_team_name(team_code, year) or team_code

                    player_data = dict(row)
                    player_data.pop("total_qualified_players", None)
                    player_data["team_name"] = display_team_name
                    result["leaderboard"].append(player_data)

                result["found"] = True
                result["total_qualified_players"] = self.safe_int(
                    total_qualified_players, len(rows)
                )
                result["season_data_available"] = True
                logger.info(f"[DatabaseQuery] Found {len(rows)} players in leaderboard")
            else:
                result["season_data_available"] = (
                    await self._season_player_stats_available(cursor, year, position)
                )
                logger.warning(
                    f"[DatabaseQuery] No data found for {stat_name} leaderboard"
                )

        except Exception as e:
            logger.error(
                f"[DatabaseQuery] Error querying leaderboard: {type(e).__name__}"
            )
            result["error"] = str(e)
        finally:
            if "cursor" in locals():
                await cursor.close()

        return result

    async def validate_player_exists(
        self, player_name: str, year: int
    ) -> Dict[str, Any]:
        """
        선수가 해당 연도에 실제로 존재하는지 DB에서 확인합니다.

        Args:
            player_name: 선수명
            year: 시즌 년도

        Returns:
            선수 존재 여부와 상세 정보
        """
        logger.info(
            f"[DatabaseQuery] Validating player existence: {player_name}, {year}"
        )

        result = {
            "player_name": player_name,
            "year": year,
            "exists": False,
            "found_players": [],
            "error": None,
        }

        try:
            await self._ensure_team_mappings_loaded()
            cursor = self.connection.cursor(row_factory=dict_row)

            # 타격 테이블과 투구 테이블 모두에서 검색
            search_query = f"""
                SELECT DISTINCT pb.name as player_name, t.team_name, 'batting' as position_type
                FROM player_season_batting psb
                JOIN player_basic pb ON psb.player_id = pb.player_id
                LEFT JOIN teams t ON psb.team_code = t.team_id
                WHERE {real_player_sql("psb.player_id")}
                  AND LOWER(pb.name) LIKE LOWER(%s)
                AND psb.season = %s 
                
                UNION
                
                SELECT DISTINCT pb.name as player_name, t.team_name, 'pitching' as position_type
                FROM player_season_pitching psp
                JOIN player_basic pb ON psp.player_id = pb.player_id
                LEFT JOIN teams t ON psp.team_code = t.team_id
                WHERE {real_player_sql("psp.player_id")}
                  AND LOWER(pb.name) LIKE LOWER(%s)
                AND psp.season = %s 
                
                ORDER BY player_name
            """

            await cursor.execute(
                search_query, (f"%{player_name}%", year, f"%{player_name}%", year)
            )
            rows = await cursor.fetchall()

            if rows:
                result["exists"] = True
                result["found_players"] = [dict(row) for row in rows]
                logger.info(f"[DatabaseQuery] Found {len(rows)} matching players")
            else:
                logger.warning(
                    f"[DatabaseQuery] No player found matching {player_name} in {year}"
                )

        except Exception as e:
            logger.error(f"[DatabaseQuery] Error validating player: {type(e).__name__}")
            result["error"] = str(e)
        finally:
            if "cursor" in locals():
                await cursor.close()

        return result

    async def get_award_winners(
        self, year: int, award_type: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        특정 시즌의 수상자 정보를 조회합니다.

        awards 스키마는 환경마다 차이가 있었기 때문에 award_year/position 컬럼을
        동적으로 확인한 뒤, 정규화된 award_type으로 필터링합니다.
        """
        logger.info(
            "[DatabaseQuery] Querying award winners: year=%s award_type=%s",
            year,
            award_type,
        )

        requested_type = self._normalize_award_type_value(award_type)
        if requested_type == "any":
            requested_type = ""

        result = {
            "year": year,
            "award_type": requested_type or None,
            "awards": [],
            "found": False,
            "error": None,
        }

        try:
            award_columns = await self._get_table_columns("awards")
        except Exception as e:
            result["error"] = str(e)
            return result
        season_column = "award_year"
        if "award_year" not in award_columns and "year" in award_columns:
            season_column = "year"

        position_column = "position" if "position" in award_columns else None
        team_name_column = "team_name" if "team_name" in award_columns else None

        try:
            await self._ensure_team_mappings_loaded()
            cursor = self.connection.cursor(row_factory=dict_row)
            position_select = (
                f"a.{position_column} AS position"
                if position_column
                else "NULL::text AS position"
            )
            team_name_select = (
                f"a.{team_name_column} AS team_name"
                if team_name_column
                else "NULL::text AS team_name"
            )
            query = f"""
                SELECT DISTINCT
                    a.player_name,
                    a.award_type,
                    a.{season_column} AS award_year,
                    {position_select},
                    {team_name_select}
                FROM awards a
                WHERE a.{season_column} = %s
                ORDER BY a.award_type, a.player_name
            """

            await cursor.execute(query, (year,))
            rows = await cursor.fetchall()

            deduped_keys = set()
            for row in rows:
                normalized_type = self._normalize_award_type_value(
                    row.get("award_type")
                )
                if requested_type and normalized_type != requested_type:
                    continue

                award_year = self.safe_int(row.get("award_year"), year)
                dedupe_key = (
                    award_year,
                    normalized_type,
                    row.get("player_name"),
                    row.get("position"),
                )
                if dedupe_key in deduped_keys:
                    continue
                deduped_keys.add(dedupe_key)

                raw_team_name = row.get("team_name")
                display_team_name = raw_team_name
                if isinstance(raw_team_name, str) and raw_team_name:
                    try:
                        display_team_name = (
                            self.get_team_name(raw_team_name) or raw_team_name
                        )
                    except Exception:
                        display_team_name = raw_team_name

                result["awards"].append(
                    {
                        "year": award_year,
                        "award_type": normalized_type or row.get("award_type"),
                        "award_type_label": row.get("award_type"),
                        "player_name": row.get("player_name"),
                        "position": row.get("position"),
                        "team_name": display_team_name,
                    }
                )

            result["found"] = len(result["awards"]) > 0
        except Exception as e:
            logger.error("[DatabaseQuery] Error querying awards: %s", type(e).__name__)
            result["error"] = str(e)
        finally:
            if "cursor" in locals():
                await cursor.close()

        return result

    def get_position_info(self, position_abbr: str) -> Dict[str, Any]:
        """
        포지션 약어를 전체 포지션명으로 변환합니다.

        Args:
            position_abbr: 포지션 약어 (지, 타, 주, 중, 좌, 우, 一, 二, 三, 유, 포)

        Returns:
            포지션 정보 딕셔너리
        """
        logger.info(f"[DatabaseQuery] Looking up position: {position_abbr}")

        result = {
            "position_abbr": position_abbr,
            "position_name": None,
            "found": False,
            "error": None,
        }

        try:
            full_position = self.position_mapping.get(position_abbr)
            if full_position:
                result["position_name"] = full_position
                result["found"] = True
                logger.info(
                    f"[DatabaseQuery] Position mapping: {position_abbr} -> {full_position}"
                )
            else:
                logger.warning(
                    f"[DatabaseQuery] Unknown position abbreviation: {position_abbr}"
                )

        except Exception as e:
            logger.error(
                f"[DatabaseQuery] Error looking up position: {type(e).__name__}"
            )
            result["error"] = str(e)

        return result

    async def get_player_defensive_stats(
        self, player_name: str, year: int = None
    ) -> Dict[str, Any]:
        """
        특정 선수의 수비 통계를 조회합니다.

        Args:
            player_name: 선수명 (부분 매칭 지원)
            year: 시즌 년도 (None이면 통산)

        Returns:
            선수 수비 통계 딕셔너리
        """
        logger.info(f"[DatabaseQuery] Querying defensive stats: {player_name}, {year}")

        result = {
            "player_name": player_name,
            "year": year,
            "defensive_stats": None,
            "found": False,
            "error": None,
            "message": "수비 통계 데이터가 현재 데이터베이스에 없습니다.",
        }

        # 현재 데이터베이스에 수비 통계가 없다고 가정
        # 실제 데이터베이스에 수비 통계 테이블이 있다면 다음과 같은 쿼리를 사용:
        """
        예상되는 수비 통계 쿼리:
        
        try:
            await self._ensure_team_mappings_loaded()
            cursor = self.connection.cursor(row_factory=dict_row)
            
            if year:
                query = '''
                    SELECT 
                        pb.name as player_name,
                        t.team_name,
                        psd.season,
                        psd.position,
                        psd.games_played,
                        psd.innings_played,
                        psd.putouts,
                        psd.assists,
                        psd.errors,
                        psd.double_plays,
                        psd.fielding_percentage,
                        psd.range_factor
                    FROM player_season_defense psd
                    JOIN player_basic pb ON psd.player_id = pb.player_id
                    LEFT JOIN teams t ON psd.team_code = t.team_id
                    WHERE LOWER(pb.name) LIKE LOWER(%s) 
                    AND psd.season = %s 
                    AND psd.league = 'REGULAR'
                    ORDER BY psd.games_played DESC
                    LIMIT 1
                '''
                await cursor.execute(query, (f'%{player_name}%', year))
            else:
                # 통산 수비 통계
                query = '''
                    SELECT 
                        pb.name as player_name,
                        COUNT(DISTINCT psd.season) as seasons_played,
                        SUM(psd.games_played) as total_games,
                        SUM(psd.innings_played) as total_innings,
                        SUM(psd.putouts) as total_putouts,
                        SUM(psd.assists) as total_assists,
                        SUM(psd.errors) as total_errors,
                        SUM(psd.double_plays) as total_double_plays,
                        ROUND((CASE WHEN SUM(psd.putouts + psd.assists + psd.errors) > 0 
                                   THEN SUM(psd.putouts + psd.assists)::decimal / SUM(psd.putouts + psd.assists + psd.errors) 
                                   ELSE 0 END)::numeric, 3) as career_fielding_pct
                    FROM player_season_defense psd
                    JOIN player_basic pb ON psd.player_id = pb.player_id
                    WHERE LOWER(pb.name) LIKE LOWER(%s) 
                    AND psd.league = 'REGULAR'
                    GROUP BY pb.player_id, pb.name
                    LIMIT 1
                '''
                await cursor.execute(query, (f'%{player_name}%',))
            
            row = await cursor.fetchone()
            if row:
                result["defensive_stats"] = dict(row)
                result["found"] = True
                result["message"] = f"수비 통계를 성공적으로 조회했습니다."
        """

        logger.info(f"[DatabaseQuery] Defensive stats not available for {player_name}")
        return result

    async def get_pitcher_velocity_data(
        self, player_name: str, year: int = None
    ) -> Dict[str, Any]:
        """
        투수의 구속 데이터를 조회합니다.

        Args:
            player_name: 선수명 (부분 매칭 지원)
            year: 시즌 년도 (None이면 최근 데이터)

        Returns:
            구속 데이터 딕셔너리
        """
        logger.info(f"[DatabaseQuery] Querying pitch velocity: {player_name}, {year}")

        result = {
            "player_name": player_name,
            "year": year,
            "velocity_data": None,
            "found": False,
            "error": None,
            "message": "구속 데이터가 현재 데이터베이스에 없습니다.",
        }

        # 현재 데이터베이스에 구속 데이터가 없다고 가정
        # 실제 데이터베이스에 구속 데이터 테이블이 있다면 다음과 같은 쿼리를 사용:
        """
        예상되는 구속 데이터 쿼리:
        
        try:
            await self._ensure_team_mappings_loaded()
            cursor = self.connection.cursor(row_factory=dict_row)
            
            query = '''
                SELECT 
                    pb.name as player_name,
                    t.team_name,
                    ppv.season,
                    ppv.fastball_avg_velocity,
                    ppv.fastball_max_velocity,
                    ppv.slider_avg_velocity,
                    ppv.curveball_avg_velocity,
                    ppv.changeup_avg_velocity,
                    ppv.cutter_avg_velocity,
                    ppv.splitter_avg_velocity,
                    ppv.total_pitches
                FROM player_pitch_velocity ppv
                JOIN player_basic pb ON ppv.player_id = pb.player_id
                LEFT JOIN teams t ON ppv.team_code = t.team_id
                WHERE LOWER(pb.name) LIKE LOWER(%s) 
                AND ppv.season = %s 
                AND ppv.league = 'REGULAR'
                LIMIT 1
            '''
            
            if year:
                await cursor.execute(query, (f'%{player_name}%', year))
            else:
                # 가장 최근 데이터
                query += ' ORDER BY ppv.season DESC LIMIT 1'
                await cursor.execute(query.replace('AND ppv.season = %s', ''), (f'%{player_name}%',))
            
            row = await cursor.fetchone()
            if row:
                result["velocity_data"] = dict(row)
                result["found"] = True
                result["message"] = f"구속 데이터를 성공적으로 조회했습니다."
        """

        logger.info(
            f"[DatabaseQuery] Pitch velocity data not available for {player_name}"
        )
        return result

    async def _get_current_team_rank_from_standings_daily(
        self, team_name: str, year: int
    ) -> Optional[Dict[str, Any]]:
        """Return latest in-season rank from team_standings_daily when available."""
        if year < date.today().year:
            return None

        team_variants = self.get_team_variants(team_name, year)
        if not team_variants:
            return None

        await self._ensure_team_mappings_loaded()
        cursor = self.connection.cursor(row_factory=dict_row)
        try:
            query = """
                WITH latest AS (
                    SELECT MAX(standings_date) AS standings_date
                    FROM team_standings_daily
                    WHERE standings_date >= make_date(%s, 1, 1)
                      AND standings_date < make_date(%s + 1, 1, 1)
                ),
                ranked AS (
                    SELECT
                        tsd.team_code,
                        tsd.games_played,
                        tsd.wins,
                        tsd.losses,
                        tsd.draws,
                        tsd.win_pct,
                        tsd.games_behind,
                        tsd.standings_date,
                        RANK() OVER (
                            ORDER BY
                                tsd.win_pct DESC NULLS LAST,
                                tsd.wins DESC NULLS LAST,
                                tsd.run_differential DESC NULLS LAST,
                                tsd.team_code ASC
                        ) AS season_rank
                    FROM team_standings_daily tsd
                    JOIN latest ON latest.standings_date = tsd.standings_date
                )
                SELECT *
                FROM ranked
                WHERE team_code = ANY(%s)
                ORDER BY season_rank ASC
                LIMIT 1
            """
            await cursor.execute(query, (year, year, team_variants))
            row = await cursor.fetchone()
            if not row:
                return None
            return {
                "team_name": self.get_team_name(row["team_code"], year) or team_name,
                "year": year,
                "rank": self.safe_int(row.get("season_rank")),
                "wins": self.safe_int(row.get("wins")),
                "losses": self.safe_int(row.get("losses")),
                "draws": self.safe_int(row.get("draws")),
                "win_pct": row.get("win_pct"),
                "games_played": self.safe_int(row.get("games_played")),
                "games_behind": row.get("games_behind"),
                "as_of_date": (
                    row["standings_date"].isoformat()
                    if row.get("standings_date") is not None
                    else None
                ),
                "found": True,
                "error": None,
                "source": "team_standings_daily",
            }
        except Exception as exc:
            logger.warning(
                "[DatabaseQuery] team_standings_daily rank lookup failed: %s",
                type(exc).__name__,
            )
            if is_oracle_baseball_connection(self.connection):
                raise
            return None
        finally:
            await cursor.close()

    async def get_team_season_rank(self, team_name: str, year: int) -> Dict[str, Any]:
        """
        특정 팀의 시즌 순위를 계산하여 반환합니다.
        MISSING VIEW v_team_rank_all 대체 구현
        """
        logger.info(f"[DatabaseQuery] Calculating team rank for {team_name} ({year})")

        result = {
            "team_name": team_name,
            "year": year,
            "rank": None,
            "wins": 0,
            "losses": 0,
            "draws": 0,
            "found": False,
            "error": None,
            "season_data_available": None,
        }
        if not self._is_regular_analysis_team(team_name):
            result["error"] = "unsupported_team_for_regular_analysis"
            result["reason"] = "unsupported_team_for_regular_analysis"
            logger.warning(
                "[DatabaseQuery] Unsupported regular analysis team: input=%s resolved=%s",
                team_name,
                self.team_resolver.resolve_canonical(team_name),
            )
            self._record_team_query_result(
                "get_team_season_rank", team_name, year, result
            )
            return result

        team_code = self.get_team_code(team_name, year)
        team_variants = self.get_team_variants(team_name, year)
        logger.info(
            "[DatabaseQuery] team_resolution input_team=%s resolved_canonical=%s variants=%s query_mode=%s",
            team_name,
            team_code,
            team_variants,
            self.team_resolver.query_mode,
        )

        try:
            standings_result = await self._get_current_team_rank_from_standings_daily(
                team_name, year
            )
        except Exception as exc:
            logger.error(
                "[DatabaseQuery] Current standings lookup failed: %s",
                type(exc).__name__,
            )
            result["error"] = str(exc)
            self._record_team_query_result(
                "get_team_season_rank", team_name, year, result
            )
            return result
        if standings_result is not None:
            self._record_team_query_result(
                "get_team_season_rank", team_name, year, standings_result
            )
            return standings_result

        try:
            await self._ensure_team_mappings_loaded()
            cursor = self.connection.cursor(row_factory=dict_row)
            canonical_home_expr = self._canonical_team_expr("g.home_team")
            canonical_away_expr = self._canonical_team_expr("g.away_team")
            canonical_win_expr = self._canonical_team_expr("g.winning_team")

            # 모든 팀의 승무패 집계 (정규시즌 기준)
            # season_id를 통해 정확한 시즌 필터링
            rank_query = f"""
                WITH all_games AS (
                    SELECT
                        {canonical_home_expr} as team,
                        {canonical_win_expr} as winning_team,
                        g.home_score,
                        g.away_score
                    FROM game g
                    JOIN kbo_seasons ks ON g.season_id = ks.season_id
                    JOIN teams t ON g.home_team = t.team_id
                    WHERE ks.season_year = %s
                      AND ks.league_type_code = %s
                      AND UPPER(TRIM(COALESCE(g.game_status, ''))) IN ('COMPLETED', 'DRAW', 'FINAL', 'FINISHED', 'DONE', 'END', 'E', 'F', 'TIE', 'D')
                      AND t.franchise_id IS NOT NULL

                    UNION ALL

                    SELECT
                        {canonical_away_expr} as team,
                        {canonical_win_expr} as winning_team,
                        g.home_score,
                        g.away_score
                    FROM game g
                    JOIN kbo_seasons ks ON g.season_id = ks.season_id
                    JOIN teams t ON g.away_team = t.team_id
                    WHERE ks.season_year = %s
                      AND ks.league_type_code = %s
                      AND UPPER(TRIM(COALESCE(g.game_status, ''))) IN ('COMPLETED', 'DRAW', 'FINAL', 'FINISHED', 'DONE', 'END', 'E', 'F', 'TIE', 'D')
                      AND t.franchise_id IS NOT NULL
                ),
                team_stats AS (
                    SELECT 
                        team,
                        SUM(CASE WHEN winning_team = team THEN 1 ELSE 0 END) as wins,
                        SUM(CASE WHEN winning_team IS NOT NULL AND winning_team != team THEN 1 ELSE 0 END) as losses,
                        SUM(CASE WHEN winning_team IS NULL AND home_score = away_score THEN 1 ELSE 0 END) as draws
                    FROM all_games
                    GROUP BY team
                )
                SELECT 
                    team, wins, losses, draws,
                    RANK() OVER (ORDER BY (wins::float / NULLIF(wins + losses, 0)) DESC) as rank
                FROM team_stats
            """

            await cursor.execute(rank_query, (year, 0, year, 0))
            rankings = await cursor.fetchall()

            target_team_code = self.get_game_team_code(team_name, year)

            # 1차 시도: 팀 코드로 매칭
            for row in rankings:
                if row["team"] == target_team_code or row["team"] in team_variants:
                    result["rank"] = row["rank"]
                    result["wins"] = row["wins"]
                    result["losses"] = row["losses"]
                    result["draws"] = row["draws"]
                    result["found"] = True
                    break

            # 2차 시도: 매칭 실패 시 팀명으로 재확인 (혹시 DB에 한글로 저장된 경우)
            if not result["found"]:
                for row in rankings:
                    if self.get_team_name(row["team"]) == team_name:
                        result["rank"] = row["rank"]
                        result["wins"] = row["wins"]
                        result["found"] = True
                        break

            # 찾는 팀이 순위표에 없으면 (신생팀이거나 이름 불일치)
            if not result["found"] and rankings:
                logger.warning(
                    f"[DatabaseQuery] Team {team_name}({target_team_code}) not found in rankings. Available: {[r['team'] for r in rankings]}"
                )
            result["season_data_available"] = bool(rankings)

        except Exception as e:
            logger.error(
                f"[DatabaseQuery] Error calculating team rank: {type(e).__name__}"
            )
            result["error"] = str(e)
        finally:
            if "cursor" in locals():
                await cursor.close()

        self._record_team_query_result("get_team_season_rank", team_name, year, result)
        return result

    async def get_team_by_season_rank(self, year: int, rank: int) -> Dict[str, Any]:
        """
        특정 연도의 정규시즌 순위로 팀을 역조회합니다.
        """
        logger.info(
            "[DatabaseQuery] Calculating team by rank for year=%s rank=%s", year, rank
        )

        result = {
            "year": year,
            "rank": rank,
            "team_name": None,
            "team_code": None,
            "wins": 0,
            "losses": 0,
            "draws": 0,
            "found": False,
            "error": None,
        }

        try:
            await self._ensure_team_mappings_loaded()
            cursor = self.connection.cursor(row_factory=dict_row)
            canonical_home_expr = self._canonical_team_expr("g.home_team")
            canonical_away_expr = self._canonical_team_expr("g.away_team")
            canonical_win_expr = self._canonical_team_expr("g.winning_team")

            rank_query = f"""
                WITH all_games AS (
                    SELECT
                        {canonical_home_expr} as team,
                        {canonical_win_expr} as winning_team,
                        g.home_score,
                        g.away_score
                    FROM game g
                    JOIN kbo_seasons ks ON g.season_id = ks.season_id
                    JOIN teams t ON g.home_team = t.team_id
                    WHERE ks.season_year = %s
                      AND ks.league_type_code = %s
                      AND UPPER(TRIM(COALESCE(g.game_status, ''))) IN ('COMPLETED', 'DRAW', 'FINAL', 'FINISHED', 'DONE', 'END', 'E', 'F', 'TIE', 'D')
                      AND t.franchise_id IS NOT NULL

                    UNION ALL

                    SELECT
                        {canonical_away_expr} as team,
                        {canonical_win_expr} as winning_team,
                        g.home_score,
                        g.away_score
                    FROM game g
                    JOIN kbo_seasons ks ON g.season_id = ks.season_id
                    JOIN teams t ON g.away_team = t.team_id
                    WHERE ks.season_year = %s
                      AND ks.league_type_code = %s
                      AND UPPER(TRIM(COALESCE(g.game_status, ''))) IN ('COMPLETED', 'DRAW', 'FINAL', 'FINISHED', 'DONE', 'END', 'E', 'F', 'TIE', 'D')
                      AND t.franchise_id IS NOT NULL
                ),
                team_stats AS (
                    SELECT
                        team,
                        SUM(CASE WHEN winning_team = team THEN 1 ELSE 0 END) as wins,
                        SUM(CASE WHEN winning_team IS NOT NULL AND winning_team != team THEN 1 ELSE 0 END) as losses,
                        SUM(CASE WHEN winning_team IS NULL AND home_score = away_score THEN 1 ELSE 0 END) as draws
                    FROM all_games
                    GROUP BY team
                ),
                ranked_teams AS (
                    SELECT
                        team,
                        wins,
                        losses,
                        draws,
                        RANK() OVER (ORDER BY (wins::float / NULLIF(wins + losses, 0)) DESC) as rank
                    FROM team_stats
                )
                SELECT team, wins, losses, draws, rank
                FROM ranked_teams
                WHERE rank = %s
                ORDER BY team
                LIMIT 1
            """

            await cursor.execute(rank_query, (year, 0, year, 0, rank))
            row = await cursor.fetchone()
            if row:
                result["team_code"] = row["team"]
                result["team_name"] = self.get_team_name(row["team"]) or row["team"]
                result["wins"] = row["wins"]
                result["losses"] = row["losses"]
                result["draws"] = row["draws"]
                result["found"] = True

        except Exception as e:
            logger.error(
                "[DatabaseQuery] Error calculating team by rank: %s", type(e).__name__
            )
            result["error"] = str(e)
        finally:
            if "cursor" in locals():
                await cursor.close()

        self._record_team_query_result(
            "get_team_by_season_rank", str(rank), year, result
        )
        return result

    async def get_team_standings(
        self, year: int, as_of_date: Optional[str] = None
    ) -> Dict[str, Any]:
        """Return a full team standings table from team_standings_daily."""
        logger.info(
            "[DatabaseQuery] Loading team standings year=%s as_of_date=%s",
            year,
            as_of_date,
        )

        result: Dict[str, Any] = {
            "year": year,
            "as_of_date": as_of_date,
            "standings": [],
            "found": False,
            "error": None,
            "source": "team_standings_daily",
        }

        try:
            await self._ensure_team_mappings_loaded()
            cursor = self.connection.cursor(row_factory=dict_row)
            params: list[Any] = [year, year]
            as_of_filter = ""
            if as_of_date:
                as_of_filter = "AND standings_date <= %s"
                params.append(as_of_date)

            query = f"""
                WITH latest AS (
                    SELECT MAX(standings_date) AS standings_date
                    FROM team_standings_daily
                    WHERE standings_date >= make_date(%s, 1, 1)
                      AND standings_date < make_date(%s + 1, 1, 1)
                      {as_of_filter}
                ),
                ranked AS (
                    SELECT
                        tsd.team_code,
                        tsd.games_played,
                        tsd.wins,
                        tsd.losses,
                        tsd.draws,
                        tsd.win_pct,
                        tsd.games_behind,
                        tsd.standings_date,
                        RANK() OVER (
                            ORDER BY
                                tsd.win_pct DESC NULLS LAST,
                                tsd.wins DESC NULLS LAST,
                                tsd.run_differential DESC NULLS LAST,
                                tsd.team_code ASC
                        ) AS season_rank
                    FROM team_standings_daily tsd
                    JOIN latest ON latest.standings_date = tsd.standings_date
                )
                SELECT *
                FROM ranked
                ORDER BY season_rank ASC, team_code ASC
            """
            await cursor.execute(query, params)
            rows = await cursor.fetchall()
            if not rows:
                return result

            result["as_of_date"] = (
                rows[0]["standings_date"].isoformat()
                if rows[0].get("standings_date") is not None
                else as_of_date
            )
            result["standings"] = [
                {
                    "rank": self.safe_int(row.get("season_rank")),
                    "team_code": row.get("team_code"),
                    "team_name": self.get_team_name(row.get("team_code"), year)
                    or row.get("team_code"),
                    "games_played": self.safe_int(row.get("games_played")),
                    "wins": self.safe_int(row.get("wins")),
                    "losses": self.safe_int(row.get("losses")),
                    "draws": self.safe_int(row.get("draws")),
                    "win_pct": row.get("win_pct"),
                    "games_behind": row.get("games_behind"),
                }
                for row in rows
            ]
            result["found"] = True
            return result

        except Exception as exc:
            logger.error(
                "[DatabaseQuery] Error loading team standings: %s", type(exc).__name__
            )
            result["error"] = str(exc)
            return result
        finally:
            if "cursor" in locals():
                await cursor.close()

    async def get_team_metric_leaderboard(
        self,
        metric_name: str,
        year: int,
        limit: int = 10,
        sort_order: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return a team-level metric leaderboard from trusted season aggregate tables."""
        metric_key = str(metric_name or "").strip().lower()
        aliases = {
            "득점": "runs",
            "득점력": "runs",
            "홈런": "home_runs",
            "도루": "stolen_bases",
            "타율": "avg",
            "출루율": "obp",
            "장타율": "slg",
            "경기당득점": "runs_per_game",
            "평균득점": "runs_per_game",
            "경기당실점": "runs_allowed_per_game",
            "평균실점": "runs_allowed_per_game",
            "실점": "runs_allowed",
            "실점력": "runs_allowed",
            "방어율": "era",
            "평균자책": "era",
            "평균자책점": "era",
            "불펜": "bullpen_era",
            "불펜era": "bullpen_era",
            "불펜평균자책": "bullpen_era",
            "불펜비중": "bullpen_share",
            "불펜소모": "bullpen_share",
            "선발진": "starter_qs_rate",
            "선발qs": "starter_qs_rate",
            "기복": "run_margin_volatility",
            "기복이큰": "run_margin_volatility",
            "실책": "errors",
            "수비": "fielding_pct",
            "병살": "double_plays",
            "도루성공률": "sb_success_rate",
            "공격과수비": "overall_profile",
        }
        metric_key = aliases.get(metric_key.replace(" ", ""), metric_key)
        metric_specs: Dict[str, Dict[str, str]] = {
            "runs": {
                "table": "team_season_batting",
                "team_column": "team_id",
                "value": "runs",
                "label": "득점",
                "sort": "DESC",
                "league": "league = 'REGULAR'",
            },
            "runs_per_game": {
                "table": "team_season_batting",
                "team_column": "team_id",
                "value": "ROUND((runs::numeric / NULLIF(games, 0)), 2)",
                "label": "경기당 평균 득점",
                "sort": "DESC",
                "league": "league = 'REGULAR'",
            },
            "home_runs": {
                "table": "team_season_batting",
                "team_column": "team_id",
                "value": "home_runs",
                "label": "홈런",
                "sort": "DESC",
                "league": "league = 'REGULAR'",
            },
            "stolen_bases": {
                "table": "team_season_batting",
                "team_column": "team_id",
                "value": "stolen_bases",
                "label": "도루",
                "sort": "DESC",
                "league": "league = 'REGULAR'",
            },
            "avg": {
                "table": "team_season_batting",
                "team_column": "team_id",
                "value": "avg",
                "label": "타율",
                "sort": "DESC",
                "league": "league = 'REGULAR'",
            },
            "obp": {
                "table": "team_season_batting",
                "team_column": "team_id",
                "value": "obp",
                "label": "출루율",
                "sort": "DESC",
                "league": "league = 'REGULAR'",
            },
            "slg": {
                "table": "team_season_batting",
                "team_column": "team_id",
                "value": "slg",
                "label": "장타율",
                "sort": "DESC",
                "league": "league = 'REGULAR'",
            },
            "ops": {
                "table": "team_season_batting",
                "team_column": "team_id",
                "value": "ops",
                "label": "OPS",
                "sort": "DESC",
                "league": "league = 'REGULAR'",
            },
            "runs_allowed": {
                "table": "team_season_pitching",
                "team_column": "team_id",
                "value": "runs_allowed",
                "label": "실점",
                "sort": "ASC",
                "league": "league = 'REGULAR'",
            },
            "runs_allowed_per_game": {
                "table": "team_season_pitching",
                "team_column": "team_id",
                "value": "ROUND((runs_allowed::numeric / NULLIF(games, 0)), 2)",
                "label": "경기당 평균 실점",
                "sort": "ASC",
                "league": "league = 'REGULAR'",
            },
            "era": {
                "table": "team_season_pitching",
                "team_column": "team_id",
                "value": "era",
                "label": "평균자책점",
                "sort": "ASC",
                "league": "league = 'REGULAR'",
            },
            "errors": {
                "table": "team_season_fielding",
                "team_column": "team_code",
                "value": "errors",
                "label": "실책",
                "sort": "ASC",
                "league": "1 = 1",
            },
            "fielding_pct": {
                "table": "team_season_fielding",
                "team_column": "team_code",
                "value": "fielding_pct",
                "label": "수비율",
                "sort": "DESC",
                "league": "1 = 1",
            },
            "double_plays": {
                "table": "team_season_fielding",
                "team_column": "team_code",
                "value": "double_plays",
                "label": "병살 처리",
                "sort": "DESC",
                "league": "1 = 1",
            },
            "sb_success_rate": {
                "table": "team_season_baserunning",
                "team_column": "team_code",
                "value": "sb_success_rate",
                "label": "도루 성공률",
                "sort": "DESC",
                "league": "1 = 1",
            },
            "overall_profile": {
                "table": "team_season_batting",
                "team_column": "team_id",
                "value": "ops",
                "label": "공격/수비 종합 참고 OPS",
                "sort": "DESC",
                "league": "league = 'REGULAR'",
            },
        }
        spec = metric_specs.get(metric_key)
        result: Dict[str, Any] = {
            "metric_name": metric_key,
            "metric_label": metric_key,
            "year": year,
            "sort_order": sort_order,
            "team_metric_leaderboard": [],
            "found": False,
            "error": None,
            "source": None,
        }
        if spec is None:
            role_metric_result = await self._get_team_pitching_role_metric_leaderboard(
                metric_key=metric_key,
                metric_name=metric_name,
                year=year,
                limit=limit,
                sort_order=sort_order,
            )
            if role_metric_result is not None:
                return role_metric_result
            game_metric_result = await self._get_team_game_metric_leaderboard(
                metric_key=metric_key,
                metric_name=metric_name,
                year=year,
                limit=limit,
                sort_order=sort_order,
            )
            if game_metric_result is not None:
                return game_metric_result
            result["error"] = f"지원하지 않는 팀 지표: {metric_name}"
            return result

        resolved_sort = (sort_order or spec["sort"]).upper()
        if resolved_sort not in {"ASC", "DESC"}:
            resolved_sort = spec["sort"]
        table_name = spec["table"]
        team_column = spec["team_column"]
        value_expr = spec["value"]
        league_condition = spec["league"]
        games_expr = (
            "games"
            if table_name in {"team_season_batting", "team_season_pitching"}
            else "NULL::integer"
        )
        result["metric_label"] = spec["label"]
        result["sort_order"] = resolved_sort
        result["source"] = table_name

        try:
            await self._ensure_team_mappings_loaded()
            cursor = self.connection.cursor(row_factory=dict_row)
            query = f"""
                SELECT
                    {team_column} AS team_code,
                    {value_expr} AS stat_value,
                    {games_expr} AS games
                FROM {table_name}
                WHERE season = %s
                  AND {league_condition}
                  AND {value_expr} IS NOT NULL
                ORDER BY stat_value {resolved_sort}, team_code ASC
                LIMIT %s
            """
            await cursor.execute(query, (year, max(1, int(limit or 10))))
            rows = await cursor.fetchall()
            for row in rows:
                team_code = row.get("team_code")
                result["team_metric_leaderboard"].append(
                    {
                        "team_code": team_code,
                        "team_name": self.get_team_name(team_code, year) or team_code,
                        "stat_value": row.get("stat_value"),
                        "details": {"games": row.get("games")},
                    }
                )
            result["found"] = bool(result["team_metric_leaderboard"])
        except Exception as e:
            logger.error(
                "[DatabaseQuery] Team metric leaderboard error: %s", type(e).__name__
            )
            result["error"] = str(e)
        finally:
            if "cursor" in locals():
                await cursor.close()

        return result

    async def _get_team_pitching_role_metric_leaderboard(
        self,
        *,
        metric_key: str,
        metric_name: str,
        year: int,
        limit: int = 10,
        sort_order: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Return team leaderboard metrics derived from starter/reliever splits."""
        role_specs = {
            "bullpen_share": {
                "value": "bullpen_share",
                "label": "불펜 이닝 비중",
                "sort": "DESC",
            },
            "bullpen_era": {
                "value": "bullpen_era",
                "label": "불펜 평균자책점",
                "sort": "ASC",
            },
            "starter_qs_rate": {
                "value": "starter_qs_rate",
                "label": "선발 QS 비율",
                "sort": "DESC",
            },
        }
        spec = role_specs.get(metric_key)
        if spec is None:
            return None

        resolved_sort = (sort_order or spec["sort"]).upper()
        if resolved_sort not in {"ASC", "DESC"}:
            resolved_sort = spec["sort"]

        result: Dict[str, Any] = {
            "metric_name": metric_key,
            "metric_label": spec["label"],
            "year": year,
            "sort_order": resolved_sort,
            "team_metric_leaderboard": [],
            "found": False,
            "error": None,
            "source": "player_season_pitching",
        }
        value_column = spec["value"]
        canonical_team_code_expr = self._canonical_team_expr("team_code")
        try:
            await self._ensure_team_mappings_loaded()
            cursor = self.connection.cursor(row_factory=dict_row)
            query = f"""
                WITH role_split AS (
                    SELECT
                        {canonical_team_code_expr} AS team_code,
                        SUM(innings_pitched) AS total_ip,
                        SUM(
                            CASE
                                WHEN NOT (
                                    COALESCE(games_started, 0) > 0
                                    OR COALESCE(quality_starts, 0) > 0
                                    OR (innings_pitched / NULLIF(games, 0)) >= 3
                                )
                                THEN innings_pitched
                                ELSE 0
                            END
                        ) AS bullpen_ip,
                        SUM(
                            CASE
                                WHEN NOT (
                                    COALESCE(games_started, 0) > 0
                                    OR COALESCE(quality_starts, 0) > 0
                                    OR (innings_pitched / NULLIF(games, 0)) >= 3
                                )
                                THEN earned_runs
                                ELSE 0
                            END
                        ) AS bullpen_er,
                        SUM(quality_starts) AS total_qs,
                        SUM(
                            CASE
                                WHEN COALESCE(games_started, 0) > 0 THEN games_started
                                WHEN (
                                    COALESCE(quality_starts, 0) > 0
                                    OR (innings_pitched / NULLIF(games, 0)) >= 3
                                )
                                THEN games
                                ELSE 0
                            END
                        ) AS starter_games
                    FROM player_season_pitching
                    WHERE {real_player_sql("player_id")}
                      AND season = %s
                      AND league = %s
                      AND level = %s
                    GROUP BY 1
                ),
                metrics AS (
                    SELECT
                        team_code,
                        ROUND((bullpen_ip / NULLIF(total_ip, 0) * 100)::numeric, 1) AS bullpen_share,
                        ROUND((bullpen_er * 9.0 / NULLIF(bullpen_ip, 0))::numeric, 2) AS bullpen_era,
                        ROUND((total_qs::numeric / NULLIF(starter_games, 0) * 100)::numeric, 1) AS starter_qs_rate,
                        total_ip,
                        bullpen_ip,
                        starter_games
                    FROM role_split
                )
                SELECT
                    team_code,
                    {value_column} AS stat_value,
                    total_ip,
                    bullpen_ip,
                    starter_games
                FROM metrics
                WHERE {value_column} IS NOT NULL
                ORDER BY stat_value {resolved_sort}, team_code ASC
                LIMIT %s
            """
            await cursor.execute(
                query,
                (
                    year,
                    _PLAYER_SEASON_REGULAR_LEAGUE,
                    _PLAYER_SEASON_KBO1_LEVEL,
                    max(1, int(limit or 10)),
                ),
            )
            rows = await cursor.fetchall()
            for row in rows:
                team_code = row.get("team_code")
                result["team_metric_leaderboard"].append(
                    {
                        "team_code": team_code,
                        "team_name": self.get_team_name(team_code, year) or team_code,
                        "stat_value": row.get("stat_value"),
                        "details": {
                            "total_ip": row.get("total_ip"),
                            "bullpen_ip": row.get("bullpen_ip"),
                            "starter_games": row.get("starter_games"),
                        },
                    }
                )
            result["found"] = bool(result["team_metric_leaderboard"])
        except Exception as e:
            logger.error(
                "[DatabaseQuery] Team role metric leaderboard error: %s",
                type(e).__name__,
            )
            result["error"] = str(e)
        finally:
            if "cursor" in locals():
                await cursor.close()

        return result

    async def _get_team_game_metric_leaderboard(
        self,
        *,
        metric_key: str,
        metric_name: str,
        year: int,
        limit: int = 10,
        sort_order: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Return team leaderboard metrics derived from completed game rows."""
        game_specs = {
            "run_margin_volatility": {
                "value": "run_margin_volatility",
                "label": "득실점 기복",
                "sort": "DESC",
            },
        }
        spec = game_specs.get(metric_key)
        if spec is None:
            return None

        resolved_sort = (sort_order or spec["sort"]).upper()
        if resolved_sort not in {"ASC", "DESC"}:
            resolved_sort = spec["sort"]

        result: Dict[str, Any] = {
            "metric_name": metric_key,
            "metric_label": spec["label"],
            "year": year,
            "sort_order": resolved_sort,
            "team_metric_leaderboard": [],
            "found": False,
            "error": None,
            "source": "game",
        }
        home_team_expr = self._canonical_team_expr("g.home_team")
        away_team_expr = self._canonical_team_expr("g.away_team")
        value_column = spec["value"]
        try:
            await self._ensure_team_mappings_loaded()
            cursor = self.connection.cursor(row_factory=dict_row)
            query = f"""
                WITH team_games AS (
                    SELECT
                        {home_team_expr} AS team_code,
                        (g.home_score - g.away_score) AS run_margin
                    FROM game g
                    JOIN kbo_seasons ks ON g.season_id = ks.season_id
                    WHERE ks.season_year = %s
                      AND ks.league_type_code = 0
                      AND UPPER(TRIM(COALESCE(g.game_status, ''))) IN ('COMPLETED', 'DRAW', 'FINAL', 'FINISHED', 'DONE', 'END', 'E', 'F', 'TIE', 'D')
                      AND g.home_score IS NOT NULL
                      AND g.away_score IS NOT NULL
                    UNION ALL
                    SELECT
                        {away_team_expr} AS team_code,
                        (g.away_score - g.home_score) AS run_margin
                    FROM game g
                    JOIN kbo_seasons ks ON g.season_id = ks.season_id
                    WHERE ks.season_year = %s
                      AND ks.league_type_code = 0
                      AND UPPER(TRIM(COALESCE(g.game_status, ''))) IN ('COMPLETED', 'DRAW', 'FINAL', 'FINISHED', 'DONE', 'END', 'E', 'F', 'TIE', 'D')
                      AND g.home_score IS NOT NULL
                      AND g.away_score IS NOT NULL
                ),
                metrics AS (
                    SELECT
                        team_code,
                        ROUND(STDDEV_POP(run_margin)::numeric, 2) AS run_margin_volatility,
                        COUNT(*) AS games
                    FROM team_games
                    WHERE team_code IS NOT NULL
                    GROUP BY team_code
                )
                SELECT
                    team_code,
                    {value_column} AS stat_value,
                    games
                FROM metrics
                WHERE {value_column} IS NOT NULL
                ORDER BY stat_value {resolved_sort}, team_code ASC
                LIMIT %s
            """
            await cursor.execute(query, (year, year, max(1, int(limit or 10))))
            rows = await cursor.fetchall()
            for row in rows:
                team_code = row.get("team_code")
                result["team_metric_leaderboard"].append(
                    {
                        "team_code": team_code,
                        "team_name": self.get_team_name(team_code, year) or team_code,
                        "stat_value": row.get("stat_value"),
                        "details": {"games": row.get("games")},
                    }
                )
            result["found"] = bool(result["team_metric_leaderboard"])
        except Exception as e:
            logger.error(
                "[DatabaseQuery] Team game metric leaderboard error: %s",
                type(e).__name__,
            )
            result["error"] = str(e)
        finally:
            if "cursor" in locals():
                await cursor.close()

        return result

    async def get_team_form_table(
        self,
        year: int,
        form_type: str = "recent",
        team_name: Optional[str] = None,
        recent_limit: int = 10,
        as_of_date: Optional[str] = None,
        limit: int = 10,
    ) -> Dict[str, Any]:
        """Return recent form, home/away split, and streak rows from completed games."""
        normalized_form_type = (
            form_type if form_type in {"recent", "home_away", "streak"} else "recent"
        )
        result: Dict[str, Any] = {
            "year": year,
            "form_type": normalized_form_type,
            "team_name": team_name,
            "recent_limit": recent_limit,
            "as_of_date": as_of_date,
            "form_rows": [],
            "found": False,
            "error": None,
            "source": "game",
        }

        invalid_limits = []
        normalized_limits: Dict[str, int] = {}
        for name, value in (
            ("limit", limit),
            ("recent_limit", recent_limit),
        ):
            try:
                normalized = int(value)
            except (TypeError, ValueError, OverflowError):
                invalid_limits.append(name)
                continue
            if isinstance(value, bool) or not isinstance(value, (int, str)):
                invalid_limits.append(name)
                continue
            if not 1 <= normalized <= 100:
                invalid_limits.append(name)
                continue
            normalized_limits[name] = normalized

        if invalid_limits:
            result["error"] = "invalid_limit"
            result["message"] = (
                "limit and recent_limit must each be integers between 1 and 100; "
                f"invalid values: {', '.join(invalid_limits)}"
            )
            return result

        normalized_limit = normalized_limits["limit"]
        normalized_recent_limit = normalized_limits["recent_limit"]
        result["recent_limit"] = normalized_recent_limit

        bound_as_of_date = None
        if as_of_date is not None:
            if isinstance(as_of_date, date):
                bound_as_of_date = as_of_date
            elif (
                isinstance(as_of_date, str)
                and len(as_of_date) == 10
                and as_of_date[4] == "-"
                and as_of_date[7] == "-"
                and as_of_date[:4].isdigit()
                and as_of_date[5:7].isdigit()
                and as_of_date[8:].isdigit()
            ):
                try:
                    bound_as_of_date = date.fromisoformat(as_of_date)
                except ValueError:
                    pass

            if bound_as_of_date is None:
                result["error"] = "invalid_as_of_date"
                result["message"] = (
                    "as_of_date must be a valid date in YYYY-MM-DD format."
                )
                return result

        home_team_expr = self._canonical_team_expr("g.home_team")
        away_team_expr = self._canonical_team_expr("g.away_team")
        winning_team_expr = self._canonical_team_expr("g.winning_team")
        filters = []
        params: list[Any] = [year, 0, year, 0]
        if bound_as_of_date is not None:
            filters.append("game_date <= %s")
            params.append(bound_as_of_date)
        if team_name:
            variants = self.get_team_variants(team_name, year)
            if variants:
                filters.append("team IN (" + ", ".join("%s" for _ in variants) + ")")
                params.extend(variants)
            else:
                filters.append("1 = 0")
        filtered_conditions = " AND ".join(["team IS NOT NULL", *filters])

        team_name_cases = " ".join(
            f"WHEN '{team_code}' THEN %s" for team_code in sorted(CANONICAL_CODES)
        )
        team_name_params = [
            self.get_team_name(team_code, year) or team_code
            for team_code in sorted(CANONICAL_CODES)
        ]
        team_name_sort = f"CASE team {team_name_cases} ELSE team END"
        recent_limit_sql = str(normalized_recent_limit)
        recent_preview_limit_sql = str(min(normalized_recent_limit, 3))

        base_ctes = f"""
            WITH team_games AS (
                SELECT
                    {home_team_expr} AS team,
                    {away_team_expr} AS opponent,
                    'home' AS side,
                    {winning_team_expr} AS winning_team,
                    g.game_id,
                    g.game_date,
                    g.home_score AS team_score,
                    g.away_score AS opponent_score
                FROM game g
                JOIN kbo_seasons ks ON g.season_id = ks.season_id
                WHERE ks.season_year = %s
                  AND ks.league_type_code = %s
                  AND UPPER(TRIM(COALESCE(g.game_status, ''))) IN (
                      'COMPLETED', 'DRAW', 'TIE', 'D', 'FINAL', 'FINISHED', 'DONE', 'END', 'E', 'F'
                  )
                UNION ALL
                SELECT
                    {away_team_expr} AS team,
                    {home_team_expr} AS opponent,
                    'away' AS side,
                    {winning_team_expr} AS winning_team,
                    g.game_id,
                    g.game_date,
                    g.away_score AS team_score,
                    g.home_score AS opponent_score
                FROM game g
                JOIN kbo_seasons ks ON g.season_id = ks.season_id
                WHERE ks.season_year = %s
                  AND ks.league_type_code = %s
                  AND UPPER(TRIM(COALESCE(g.game_status, ''))) IN (
                      'COMPLETED', 'DRAW', 'TIE', 'D', 'FINAL', 'FINISHED', 'DONE', 'END', 'E', 'F'
                  )
            ),
            filtered_team_games AS (
                SELECT * FROM team_games
                WHERE {filtered_conditions}
            ),
            classified_team_games AS (
                SELECT
                    team,
                    opponent,
                    side,
                    winning_team,
                    game_id,
                    game_date,
                    team_score,
                    opponent_score,
                    CASE
                        WHEN winning_team = team AND team_score > opponent_score THEN 'win'
                        WHEN winning_team = opponent AND team_score < opponent_score THEN 'loss'
                        WHEN winning_team IS NULL AND team_score = opponent_score THEN 'draw'
                        ELSE 'unknown'
                    END AS result
                FROM filtered_team_games
            ),
            ranked_team_games AS (
                SELECT
                    *,
                    ROW_NUMBER() OVER (
                        PARTITION BY team ORDER BY game_date DESC, game_id DESC
                    ) AS recent_rank,
                    FIRST_VALUE(result) OVER (
                        PARTITION BY team ORDER BY game_date DESC, game_id DESC
                    ) AS latest_result
                FROM classified_team_games
            ),
            streak_team_games AS (
                SELECT
                    *,
                    SUM(CASE WHEN result = latest_result THEN 0 ELSE 1 END) OVER (
                        PARTITION BY team
                        ORDER BY game_date DESC, game_id DESC
                        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                    ) AS streak_break_count
                FROM ranked_team_games
            ),
            team_aggregates AS (
                SELECT
                    team,
                    SUM(CASE WHEN recent_rank <= {recent_limit_sql} THEN 1 ELSE 0 END) AS games,
                    SUM(CASE WHEN recent_rank <= {recent_limit_sql} AND result = 'win' THEN 1 ELSE 0 END) AS wins,
                    SUM(CASE WHEN recent_rank <= {recent_limit_sql} AND result = 'loss' THEN 1 ELSE 0 END) AS losses,
                    SUM(CASE WHEN recent_rank <= {recent_limit_sql} AND result = 'draw' THEN 1 ELSE 0 END) AS draws,
                    COUNT(CASE WHEN side = 'home' THEN 1 END) AS home_games,
                    SUM(CASE WHEN side = 'home' AND result = 'win' THEN 1 ELSE 0 END) AS home_wins,
                    SUM(CASE WHEN side = 'home' AND result = 'loss' THEN 1 ELSE 0 END) AS home_losses,
                    SUM(CASE WHEN side = 'home' AND result = 'draw' THEN 1 ELSE 0 END) AS home_draws,
                    COUNT(CASE WHEN side = 'away' THEN 1 END) AS away_games,
                    SUM(CASE WHEN side = 'away' AND result = 'win' THEN 1 ELSE 0 END) AS away_wins,
                    SUM(CASE WHEN side = 'away' AND result = 'loss' THEN 1 ELSE 0 END) AS away_losses,
                    SUM(CASE WHEN side = 'away' AND result = 'draw' THEN 1 ELSE 0 END) AS away_draws,
                    MAX(CASE WHEN recent_rank = 1 THEN latest_result END) AS streak_type,
                    MAX(CASE WHEN streak_break_count = 0 THEN recent_rank ELSE 0 END) AS streak_count
                FROM streak_team_games
                GROUP BY team
            ),
            quality_games AS (
                SELECT
                    game_id,
                    MAX(game_date) AS game_date,
                    MAX(winning_team) AS recorded_winning_team,
                    CASE
                        WHEN MAX(CASE WHEN winning_team IS NULL THEN 1 ELSE 0 END) = 1
                            THEN 'missing_winning_team'
                        WHEN MAX(CASE
                            WHEN winning_team IS NOT NULL
                             AND (team IS NULL OR winning_team <> team)
                             AND (opponent IS NULL OR winning_team <> opponent)
                            THEN 1 ELSE 0
                        END) = 1 THEN 'winner_not_participant'
                        ELSE 'winning_team_score_mismatch'
                    END AS reason
                FROM classified_team_games
                WHERE result = 'unknown'
                GROUP BY game_id
            ),
            quality_summary AS (
                SELECT COUNT(*) AS issue_count FROM quality_games
            )
        """
        team_ctes = f"""
            ,
            team_named AS (
                SELECT
                    team_aggregates.*,
                    {team_name_sort} AS team_name_sort,
                    CASE
                        WHEN wins + losses > 0
                        THEN 1.0 * wins / (wins + losses)
                        ELSE NULL
                    END AS win_pct,
                    CASE
                        WHEN home_wins + home_losses > 0
                        THEN 1.0 * home_wins / (home_wins + home_losses)
                        ELSE NULL
                    END AS home_win_pct,
                    CASE
                        WHEN away_wins + away_losses > 0
                        THEN 1.0 * away_wins / (away_wins + away_losses)
                        ELSE NULL
                    END AS away_win_pct
                FROM team_aggregates
            ),
            ranked_teams AS (
                SELECT
                    team_named.*,
                    ROW_NUMBER() OVER (ORDER BY
                        CASE
                            WHEN %s = 'streak' AND streak_type = 'win' THEN 0
                            WHEN %s = 'streak' THEN 1
                            ELSE 0
                        END,
                        CASE WHEN %s = 'streak' THEN streak_count END DESC,
                        CASE WHEN %s <> 'streak' THEN COALESCE(win_pct, 0) END DESC,
                        CASE WHEN %s <> 'streak' THEN wins END DESC,
                        team_name_sort ASC,
                        team ASC
                    ) AS output_rank
                FROM team_named
            ),
            selected_teams AS (
                SELECT * FROM ranked_teams WHERE output_rank <= %s
            )
        """

        cursor = None
        try:
            await self._ensure_team_mappings_loaded()
            cursor = self.connection.cursor(row_factory=dict_row)
            query = f"""
                {base_ctes}
                {team_ctes}
                SELECT
                    selected_teams.*,
                    recent.recent_rank,
                    recent.game_id AS recent_game_id,
                    recent.game_date AS recent_game_date,
                    recent.opponent AS recent_opponent,
                    recent.result AS recent_result,
                    recent.team_score AS recent_team_score,
                    recent.opponent_score AS recent_opponent_score,
                    quality_summary.issue_count AS quality_issue_count
                FROM selected_teams
                JOIN streak_team_games recent ON recent.team = selected_teams.team
                CROSS JOIN quality_summary
                WHERE recent.recent_rank <= {recent_preview_limit_sql}
                ORDER BY selected_teams.output_rank, recent.recent_rank
            """
            query_params = [
                *params,
                *team_name_params,
                normalized_form_type,
                normalized_form_type,
                normalized_form_type,
                normalized_form_type,
                normalized_form_type,
                normalized_limit,
            ]
            await cursor.execute(query, query_params)
            games = await cursor.fetchall()
            if not games:
                return result

            issue_count = int(games[0].get("quality_issue_count") or 0)
            if issue_count:
                quality_query = f"""
                    {base_ctes},
                    sampled_quality_games AS (
                        SELECT
                            quality_games.*,
                            ROW_NUMBER() OVER (
                                ORDER BY game_date DESC, game_id DESC
                            ) AS sample_rank
                        FROM quality_games
                    )
                    SELECT
                        sampled.game_id,
                        sampled.game_date,
                        sampled.recorded_winning_team,
                        sampled.reason,
                        affected.team,
                        affected.side,
                        affected.team_score,
                        affected.opponent_score,
                        sampled.sample_rank
                    FROM sampled_quality_games sampled
                    JOIN classified_team_games affected
                      ON affected.game_id = sampled.game_id
                     AND affected.result = 'unknown'
                    WHERE sampled.sample_rank <= 100
                    ORDER BY sampled.sample_rank,
                        CASE WHEN affected.side = 'home' THEN 0 ELSE 1 END
                """
                await cursor.execute(quality_query, params)
                quality_rows = await cursor.fetchall()
                unresolved_by_game: Dict[str, Dict[str, Any]] = {}
                for game in quality_rows:
                    game_id = str(game.get("game_id") or "unknown")
                    game_date = game.get("game_date")
                    issue = unresolved_by_game.setdefault(
                        game_id,
                        {
                            "game_id": game_id,
                            "game_date": (
                                game_date.isoformat()
                                if hasattr(game_date, "isoformat")
                                else game_date
                            ),
                            "affected_teams": [],
                            "reason": game.get("reason"),
                            "recorded_winning_team": game.get("recorded_winning_team"),
                            "home_score": None,
                            "away_score": None,
                        },
                    )
                    team_code = game.get("team")
                    side = game.get("side")
                    if (
                        team_code is not None
                        and team_code not in issue["affected_teams"]
                    ):
                        issue["affected_teams"].append(team_code)
                    if side == "home":
                        issue["home_score"] = game.get("team_score")
                        issue["away_score"] = game.get("opponent_score")
                    elif side == "away":
                        issue["home_score"] = game.get("opponent_score")
                        issue["away_score"] = game.get("team_score")

                result["error"] = "MANUAL_BASEBALL_DATA_REQUIRED"
                result["message"] = (
                    f"MANUAL_BASEBALL_DATA_REQUIRED: {year}년 팀 흐름에서 최종 결과가 "
                    f"확인되지 않는 경기 {issue_count}건을 찾았습니다. 세부 표본 "
                    f"{len(unresolved_by_game)}건을 확인하고 신뢰된 내부 DB 또는 "
                    "승인된 내부 동기화 경로에서 경기 결과를 보완해 주세요."
                )
                result["data_quality_issue_count"] = issue_count
                result["data_quality_issues"] = list(unresolved_by_game.values())
                result["data_quality_issues_truncated"] = issue_count > len(
                    unresolved_by_game
                )
                result["manual_data_required"] = {
                    "year": year,
                    "required_data": "팀별 최근 경기, 홈/원정 기록 및 연승·연패 흐름",
                    "required_fields": (
                        "game_id, game_date, home_team, away_team, home_score, "
                        "away_score, winning_team, game_status"
                    ),
                    "expected_source": "trusted_internal_database_or_approved_internal_sync",
                }
                return result

            grouped: Dict[str, Dict[str, Any]] = {}
            for row in games:
                team_code = str(row["team"])
                team_row = grouped.get(team_code)
                if team_row is None:

                    def _as_int(field: str) -> int:
                        return int(row.get(field) or 0)

                    def _as_pct(field: str) -> float | None:
                        value = row.get(field)
                        return float(value) if value is not None else None

                    team_row = {
                        "team_code": team_code,
                        "team_name": self.get_team_name(team_code, year) or team_code,
                        "games": _as_int("games"),
                        "wins": _as_int("wins"),
                        "losses": _as_int("losses"),
                        "draws": _as_int("draws"),
                        "win_pct": _as_pct("win_pct"),
                        "home_games": _as_int("home_games"),
                        "home_wins": _as_int("home_wins"),
                        "home_losses": _as_int("home_losses"),
                        "home_draws": _as_int("home_draws"),
                        "home_win_pct": _as_pct("home_win_pct"),
                        "away_games": _as_int("away_games"),
                        "away_wins": _as_int("away_wins"),
                        "away_losses": _as_int("away_losses"),
                        "away_draws": _as_int("away_draws"),
                        "away_win_pct": _as_pct("away_win_pct"),
                        "streak_type": row.get("streak_type") or "none",
                        "streak_count": _as_int("streak_count"),
                        "recent_games": [],
                    }
                    grouped[team_code] = team_row

                game_date = row.get("recent_game_date")
                team_row["recent_games"].append(
                    {
                        "game_id": row.get("recent_game_id"),
                        "game_date": (
                            game_date.isoformat()
                            if hasattr(game_date, "isoformat")
                            else game_date
                        ),
                        "opponent": self.get_team_name(row.get("recent_opponent"), year)
                        or row.get("recent_opponent"),
                        "result": row.get("recent_result"),
                        "score": (
                            f"{row.get('recent_team_score')}-"
                            f"{row.get('recent_opponent_score')}"
                        ),
                    }
                )

            for team_row in grouped.values():
                team_row["recent_games"] = team_row["recent_games"][:3]
            result["form_rows"] = list(grouped.values())
            result["found"] = bool(result["form_rows"])
        except Exception as e:
            logger.error("[DatabaseQuery] Team form table error: %s", type(e).__name__)
            result["error"] = str(e)
        finally:
            if cursor is not None:
                await cursor.close()

        return result

    async def get_team_comparison(
        self,
        team1: str,
        team2: str,
        year: int,
        recent_limit: int = 10,
    ) -> Dict[str, Any]:
        """Return a compact two-team comparison from trusted DB aggregates."""
        result: Dict[str, Any] = {
            "year": year,
            "team1": team1,
            "team2": team2,
            "teams": [],
            "found": False,
            "error": None,
            "source": "team_standings_daily/team_season/player_season_pitching/game",
        }

        try:
            form_result = await self.get_team_form_table(
                year=year,
                form_type="recent",
                recent_limit=recent_limit,
                limit=10,
            )
            if form_result.get("error"):
                result["error"] = form_result["error"]
                for key in ("message", "manual_data_required", "data_quality_issues"):
                    if key in form_result:
                        result[key] = form_result[key]
                return result
            form_by_team = {
                str(row.get("team_code")): row
                for row in (form_result.get("form_rows") or [])
                if row.get("team_code") is not None
            }

            for team in (team1, team2):
                team_code = self.get_team_code(team, year)
                team_name = self.get_team_name(team_code, year) or team
                rank = await self.get_team_season_rank(team, year)
                advanced = await self.get_team_advanced_metrics(team, year)
                metrics = advanced.get("metrics") or {}
                batting = metrics.get("batting") or {}
                pitching = metrics.get("pitching") or {}
                fatigue = advanced.get("fatigue_index") or {}
                form_row = form_by_team.get(team_code)
                if form_row is None:
                    variants = set(self.get_team_variants(team, year))
                    form_row = next(
                        (row for code, row in form_by_team.items() if code in variants),
                        None,
                    )

                result["teams"].append(
                    {
                        "team_code": team_code,
                        "team_name": team_name,
                        "rank": rank.get("rank") or rank.get("team_rank"),
                        "wins": rank.get("wins"),
                        "losses": rank.get("losses"),
                        "draws": rank.get("draws"),
                        "win_pct": rank.get("win_pct"),
                        "as_of_date": rank.get("as_of_date"),
                        "ops": batting.get("ops"),
                        "avg": batting.get("avg"),
                        "home_runs": batting.get("total_hr"),
                        "era": pitching.get("avg_era"),
                        "era_rank": pitching.get("era_rank"),
                        "qs_rate": pitching.get("qs_rate"),
                        "bullpen_share": fatigue.get("bullpen_share"),
                        "bullpen_load_rank": fatigue.get("bullpen_load_rank"),
                        "recent": form_row,
                        "found": bool(
                            rank.get("found")
                            or advanced.get("found")
                            or form_row is not None
                        ),
                    }
                )

            result["found"] = len(result["teams"]) == 2 and all(
                bool(team.get("found")) for team in result["teams"]
            )
        except Exception as e:
            logger.error("[DatabaseQuery] Team comparison error: %s", type(e).__name__)
            result["error"] = str(e)

        return result

    def get_team_basic_info(self, team_name: str) -> Dict[str, Any]:
        """
        특정 팀의 기본 정보를 조회합니다 (홈구장, 마스코트, 감독 등).

        Args:
            team_name: 팀명

        Returns:
            팀 기본 정보 딕셔너리
        """
        logger.info(f"[DatabaseQuery] Querying team basic info: {team_name}")

        team_code = self.get_team_code(team_name) if team_name else None
        team_variants = self.get_team_variants(team_code) if team_code else []
        full_team_name = self.get_team_name(team_code) if team_code else None
        logger.info(
            "[DatabaseQuery] team_resolution input_team=%s resolved_canonical=%s variants=%s query_mode=%s",
            team_name,
            team_code,
            team_variants,
            self.team_resolver.query_mode,
        )

        result = {
            "team_name": full_team_name,
            "basic_info": {
                "home_stadium": None,
                "mascot": None,
                "manager": None,
                "founded": None,
                "city": None,
            },
            "found": False,
            "error": None,
        }

        # 현재는 하드코딩된 정보 제공 (추후 DB 테이블이 있을 경우 쿼리로 변경)
        team_info_mapping = {
            "KIA 타이거즈": {
                "home_stadium": "기아 챔피언스 필드",
                "mascot": "호돌이",
                "city": "광주",
                "founded": "1982",
            },
            "LG 트윈스": {
                "home_stadium": "잠실야구장",
                "mascot": "루키",
                "city": "서울",
                "founded": "1982",
            },
            "두산 베어스": {
                "home_stadium": "잠실야구장",
                "mascot": "비바",
                "city": "서울",
                "founded": "1982",
            },
            "롯데 자이언츠": {
                "home_stadium": "사직야구장",
                "mascot": "누리",
                "city": "부산",
                "founded": "1975",
            },
            "삼성 라이온즈": {
                "home_stadium": "대구 삼성 라이온즈 파크",
                "mascot": "레오",
                "city": "대구",
                "founded": "1982",
            },
            "키움 히어로즈": {
                "home_stadium": "고척스카이돔",
                "mascot": "턱돌이",
                "city": "서울",
                "founded": "2008",
            },
            "한화 이글스": {
                "home_stadium": "한화생명 이글스파크",
                "mascot": "수리 (Suri)",
                "city": "대전",
                "founded": "1985",
            },
            "KT 위즈": {
                "home_stadium": "수원 KT 위즈파크",
                "mascot": "위즈키",
                "city": "수원",
                "founded": "2015",
            },
            "NC 다이노스": {
                "home_stadium": "창원 NC파크",
                "mascot": "단디 & 쎄리",
                "city": "창원",
                "founded": "2013",
            },
            "SSG 랜더스": {
                "home_stadium": "문학야구장",
                "mascot": "랜디 (Landy)",
                "city": "인천",
                "founded": "2000",
            },
        }

        try:
            info = team_info_mapping.get(full_team_name)
            if info:
                result["basic_info"] = info
                result["found"] = True
                logger.info(f"[DatabaseQuery] Found basic info for {full_team_name}")
            else:
                logger.warning(
                    f"[DatabaseQuery] No basic info found for {full_team_name}"
                )

        except Exception as e:
            logger.error(
                f"[DatabaseQuery] Error getting team basic info: {type(e).__name__}"
            )
            result["error"] = str(e)

        return result

    async def get_team_summary(self, team_name: str, year: int) -> Dict[str, Any]:
        """
        특정 팀의 주요 선수들과 팀 통계를 실제 DB에서 조회합니다.

        Args:
            team_name: 팀명
            year: 시즌 년도

        Returns:
            실제 DB에서 조회된 팀 요약 정보
        """
        logger.info(f"[DatabaseQuery] Querying team summary: {team_name}, {year}")

        # TTL 캐시 확인 (Coach 최적화)
        cache_key = f"team_summary:{team_name}:{year}"
        cached_result = _coach_cache.get(cache_key)
        if cached_result is not None:
            logger.info(
                f"[DatabaseQuery] Cache hit for team summary: {team_name}, {year}"
            )
            self._record_team_query_result(
                "get_team_summary", team_name, year, cached_result
            )
            return cached_result

        result = {
            "team_name": team_name,
            "year": year,
            "top_batters": [],
            "top_pitchers": [],
            "found": False,
            "error": None,
        }
        if not self._is_regular_analysis_team(team_name):
            result["error"] = "unsupported_team_for_regular_analysis"
            result["reason"] = "unsupported_team_for_regular_analysis"
            logger.warning(
                "[DatabaseQuery] Unsupported regular analysis team: input=%s resolved=%s",
                team_name,
                self.team_resolver.resolve_canonical(team_name),
            )
            self._record_team_query_result("get_team_summary", team_name, year, result)
            return result

        team_code = self.get_team_code(team_name, year) if team_name else None
        team_variants = self.get_team_variants(team_name, year) if team_name else []
        full_team_name = self.get_team_name(team_code) if team_code else None
        result["team_name"] = full_team_name
        logger.info(
            "[DatabaseQuery] team_resolution input_team=%s resolved_canonical=%s variants=%s query_mode=%s",
            team_name,
            team_code,
            team_variants,
            self.team_resolver.query_mode,
        )

        try:
            await self._ensure_team_mappings_loaded()
            cursor = self.connection.cursor(row_factory=dict_row)

            # 팀 상위 타자들 조회 (OPS 기준, 역할 분류 포함)
            batters_query = f"""
                SELECT pb.name as player_name, psb.avg, psb.obp, psb.slg, psb.ops,
                       psb.home_runs, psb.rbi, psb.plate_appearances,
                       CASE
                           WHEN psb.plate_appearances >= 400 THEN 'regular'
                           WHEN psb.plate_appearances >= 200 THEN 'platoon'
                           ELSE 'bench'
                       END as role
                FROM player_season_batting psb
                JOIN player_basic pb ON psb.player_id = pb.player_id
                LEFT JOIN teams t ON psb.team_code = t.team_id
                WHERE {real_player_sql("psb.player_id")}
                  AND psb.team_code = ANY(%s)
                AND psb.season = %s
                AND psb.league = 'REGULAR'
                AND psb.plate_appearances >= 50
                AND psb.ops IS NOT NULL
                ORDER BY psb.ops DESC
                LIMIT 8
            """
            await cursor.execute(batters_query, (team_variants, year))
            batters = await cursor.fetchall()

            if batters:
                for row in batters:
                    player_data = dict(row)
                    # team_name 필드가 쿼리에 포함되지 않았으므로 수동 추가
                    player_data["team_name"] = full_team_name
                    result["top_batters"].append(player_data)
                result["found"] = True

            # 팀 상위 투수들 조회 (ERA 기준, 역할 분류 포함)
            pitchers_query = f"""
                SELECT pb.name as player_name, psp.era, psp.whip, psp.wins, psp.losses,
                       psp.saves, psp.holds, psp.innings_pitched, psp.strikeouts,
                       psp.games_started,
                       CASE
                           WHEN psp.games_started >= 10 THEN 'starter'
                           WHEN psp.saves >= 5 THEN 'closer'
                           WHEN psp.holds >= 10 THEN 'setup'
                           ELSE 'middle_reliever'
                       END as role
                FROM player_season_pitching psp
                JOIN player_basic pb ON psp.player_id = pb.player_id
                WHERE {real_player_sql("psp.player_id")}
                  AND psp.team_code = ANY(%s)
                AND psp.season = %s
                AND psp.league = 'REGULAR'
                AND psp.innings_pitched >= 20
                AND psp.era IS NOT NULL
                ORDER BY psp.era ASC
                LIMIT 8
            """
            await cursor.execute(pitchers_query, (team_variants, year))
            pitchers = await cursor.fetchall()

            if pitchers:
                for row in pitchers:
                    player_data = dict(row)
                    player_data["team_name"] = full_team_name
                    result["top_pitchers"].append(player_data)
                result["found"] = True

            logger.info(
                f"[DatabaseQuery] Found team data: {len(batters)} batters, {len(pitchers)} pitchers"
            )
            result["season_data_available"] = await self._season_player_stats_available(
                cursor, year, "both"
            )

        except Exception as e:
            logger.error(
                f"[DatabaseQuery] Error querying team summary: {type(e).__name__}"
            )
            result["error"] = str(e)
        finally:
            if "cursor" in locals():
                await cursor.close()

        # 성공적인 결과만 캐시 (Coach 최적화)
        if result.get("found") and not result.get("error"):
            _coach_cache.set(cache_key, result)

        self._record_team_query_result("get_team_summary", team_name, year, result)
        return result

    async def get_pitcher_starting_win_rate(
        self, player_name: str, year: int
    ) -> Dict[str, Any]:
        """
        특정 투수가 선발 등판했을 때 팀의 승률을 계산합니다.

        Args:
            player_name: 투수 이름
            year: 시즌 년도

        Returns:
            투수 선발 시 팀 승률 정보
        """
        logger.info(
            f"[DatabaseQuery] Querying pitcher starting win rate: {player_name}, {year}"
        )

        result = {
            "player_name": player_name,
            "year": year,
            "found": False,
            "error": None,
        }

        try:
            await self._ensure_team_mappings_loaded()
            cursor = self.connection.cursor(row_factory=dict_row)

            # 1. 먼저 player_id 조회
            player_query = f"""
                SELECT player_id, name, team_id 
                FROM player_basic 
                WHERE {real_player_sql("player_id")}
                  AND name LIKE %s
                LIMIT 1
            """
            await cursor.execute(player_query, (f"%{player_name}%",))
            player = await cursor.fetchone()

            if not player:
                result["error"] = f"선수 '{player_name}'을(를) 찾을 수 없습니다."
                return result

            player_id = player["player_id"]
            result["player_name"] = player["name"]
            result["team"] = player.get("team_id")

            # 2. 해당 투수가 선발로 등판한 종료/무승부 경기 조회 (home_pitcher 또는 away_pitcher)
            completed_clause = completed_game_status_sql("g")
            games_query = f"""
                SELECT 
                    g.game_id,
                    g.game_date,
                    g.home_team,
                    g.away_team,
                    g.home_score,
                    g.away_score,
                    g.winning_team,
                    CASE 
                        WHEN g.home_pitcher = %s THEN g.home_team
                        WHEN g.away_pitcher = %s THEN g.away_team
                    END as pitcher_team,
                    CASE 
                        WHEN g.home_pitcher = %s THEN 'home'
                        WHEN g.away_pitcher = %s THEN 'away'
                    END as pitcher_side
                FROM game g
                LEFT JOIN kbo_seasons ks ON g.season_id = ks.season_id
                WHERE COALESCE(ks.season_year, EXTRACT(YEAR FROM g.game_date)::int) = %s
                AND (g.home_pitcher = %s OR g.away_pitcher = %s)
                AND {completed_clause}
                AND g.home_score IS NOT NULL
                AND g.away_score IS NOT NULL
                ORDER BY g.game_date
            """
            await cursor.execute(
                games_query,
                (
                    player_id,
                    player_id,
                    player_id,
                    player_id,
                    year,
                    player_id,
                    player_id,
                ),
            )
            games = await cursor.fetchall()

            if not games:
                result["error"] = (
                    f"{year}년에 '{player_name}' 선수의 선발 등판 기록을 찾을 수 없습니다."
                )
                return result

            # 3. 승패 계산
            total_games = len(games)
            wins = 0
            losses = 0
            no_decision = 0

            for game in games:
                pitcher_team = game["pitcher_team"]
                winning_team = game["winning_team"]

                if winning_team == pitcher_team:
                    wins += 1
                elif winning_team and winning_team != pitcher_team:
                    losses += 1
                else:
                    no_decision += 1

            win_rate = round(wins / total_games, 3) if total_games > 0 else 0

            result["found"] = True
            result["stats"] = {
                "total_starts": total_games,
                "team_wins": wins,
                "team_losses": losses,
                "no_decision": no_decision,
                "team_win_rate": win_rate,
                "team_win_rate_pct": f"{win_rate * 100:.1f}%",
            }
            result["message"] = (
                f"{player_name} 선수가 {year}년 선발 등판한 {total_games}경기 중 팀 승률: {win_rate * 100:.1f}% ({wins}승 {losses}패)"
            )

            logger.info(
                f"[DatabaseQuery] Pitcher starting stats: {total_games} games, {wins}W-{losses}L"
            )

        except Exception as e:
            logger.error(
                f"[DatabaseQuery] Error querying pitcher starting win rate: {type(e).__name__}"
            )
            result["error"] = str(e)
        finally:
            if "cursor" in locals():
                await cursor.close()

        return result

    async def get_advanced_stats(
        self, player_name: str, year: int, position: str = "both"
    ) -> Dict[str, Any]:
        """
        특정 선수의 고급 통계(ERA+, OPS+, FIP, QS 등)를 계산하여 조회합니다.
        """
        logger.info(f"[DatabaseQuery] Querying advanced stats: {player_name}, {year}")

        result = {
            "player_name": player_name,
            "year": year,
            "found": False,
            "batting_advanced": None,
            "pitching_advanced": None,
            "season_data_available": None,
        }

        try:
            player_stats = await self.get_player_season_stats(
                player_name, year, position
            )
            result["season_data_available"] = player_stats.get("season_data_available")
            if player_stats.get("error"):
                for key in (
                    "error",
                    "message",
                    "manual_data_required",
                    "identity_candidates",
                ):
                    if key in player_stats:
                        result[key] = player_stats[key]
                return result

            batting_identity = player_stats.get("batting_stats")
            pitching_identity = player_stats.get("pitching_stats")
            resolved_identity = batting_identity or pitching_identity
            if resolved_identity:
                result["player_name"] = (
                    resolved_identity.get("player_name") or player_name
                )
                result["player_id"] = resolved_identity.get("player_id")

            await self._ensure_team_mappings_loaded()
            cursor = self.connection.cursor(row_factory=dict_row)
            result["season_data_available"] = await self._season_player_stats_available(
                cursor,
                year,
                position,
                league=_PLAYER_SEASON_REGULAR_LEAGUE,
                level=_PLAYER_SEASON_KBO1_LEVEL,
            )

            avg_query = f"""
                SELECT 
                    ROUND(AVG(avg)::numeric, 3) as lg_avg,
                    ROUND(AVG(obp)::numeric, 3) as lg_obp,
                    ROUND(AVG(slg)::numeric, 3) as lg_slg,
                    ROUND(AVG(ops)::numeric, 3) as lg_ops,
                    ROUND((SUM(earned_runs) * 9.0 / NULLIF(SUM(innings_pitched), 0))::numeric, 2) as lg_era
                FROM (
                    SELECT avg, obp, slg, ops, NULL as earned_runs, NULL as innings_pitched 
                    FROM player_season_batting
                    WHERE {real_player_sql("player_id")}
                      AND season = %s
                      AND league = %s
                      AND level = %s
                      AND plate_appearances >= %s
                    UNION ALL
                    SELECT NULL, NULL, NULL, NULL, earned_runs, innings_pitched 
                    FROM player_season_pitching
                    WHERE {real_player_sql("player_id")}
                      AND season = %s
                      AND league = %s
                      AND level = %s
                      AND innings_pitched >= %s
                ) combined
            """
            await cursor.execute(
                avg_query,
                (
                    year,
                    _PLAYER_SEASON_REGULAR_LEAGUE,
                    _PLAYER_SEASON_KBO1_LEVEL,
                    _ADVANCED_BATTING_MIN_PA,
                    year,
                    _PLAYER_SEASON_REGULAR_LEAGUE,
                    _PLAYER_SEASON_KBO1_LEVEL,
                    _ADVANCED_PITCHING_MIN_IP,
                ),
            )
            lg_avg = await cursor.fetchone()

            if position in ["batting", "both"] and batting_identity:
                bat_query = """
                    SELECT 
                        psb.player_id, pb.name AS player_name,
                        psb.avg, psb.obp, psb.slg, psb.ops, psb.iso, psb.babip,
                        psb.plate_appearances, psb.team_code
                    FROM player_season_batting psb
                    JOIN player_basic pb ON psb.player_id = pb.player_id
                    WHERE psb.player_id = %s
                      AND psb.team_code = %s
                      AND psb.season = %s
                      AND psb.league = %s
                      AND psb.level = %s
                    ORDER BY psb.plate_appearances DESC, pb.name
                    LIMIT 1
                """
                await cursor.execute(
                    bat_query,
                    (
                        batting_identity["player_id"],
                        batting_identity["team_code"],
                        year,
                        _PLAYER_SEASON_REGULAR_LEAGUE,
                        _PLAYER_SEASON_KBO1_LEVEL,
                    ),
                )
                bat_row = await cursor.fetchone()

                if bat_row:
                    ops_plus = None
                    if (
                        self.safe_int(bat_row.get("plate_appearances"))
                        >= _ADVANCED_BATTING_MIN_PA
                        and lg_avg
                        and lg_avg.get("lg_ops")
                        and bat_row.get("ops") is not None
                    ):
                        try:
                            ops_plus = round(
                                (float(bat_row["ops"]) / float(lg_avg["lg_ops"])) * 100,
                                1,
                            )
                        except (TypeError, ValueError, ZeroDivisionError):
                            ops_plus = None
                    bat_row["ops_plus"] = ops_plus
                    result["batting_advanced"] = dict(bat_row)
                    result["found"] = True

            if position in ["pitching", "both"] and pitching_identity:
                pitch_query = """
                    SELECT 
                        psp.player_id, pb.name AS player_name,
                        psp.era, psp.whip, psp.fip, psp.quality_starts,
                        psp.innings_pitched, psp.strikeouts, psp.team_code
                    FROM player_season_pitching psp
                    JOIN player_basic pb ON psp.player_id = pb.player_id
                    WHERE psp.player_id = %s
                      AND psp.team_code = %s
                      AND psp.season = %s
                      AND psp.league = %s
                      AND psp.level = %s
                    ORDER BY psp.innings_pitched DESC, pb.name
                    LIMIT 1
                """
                await cursor.execute(
                    pitch_query,
                    (
                        pitching_identity["player_id"],
                        pitching_identity["team_code"],
                        year,
                        _PLAYER_SEASON_REGULAR_LEAGUE,
                        _PLAYER_SEASON_KBO1_LEVEL,
                    ),
                )
                pitch_row = await cursor.fetchone()

                if pitch_row:
                    era_plus = None
                    if (
                        self.safe_float(pitch_row.get("innings_pitched"))
                        >= _ADVANCED_PITCHING_MIN_IP
                        and lg_avg
                        and lg_avg.get("lg_era")
                        and pitch_row.get("era") is not None
                    ):
                        try:
                            # ERA+ = (League ERA / Pitcher ERA) * 100
                            if float(pitch_row["era"]) > 0:
                                era_plus = round(
                                    (float(lg_avg["lg_era"]) / float(pitch_row["era"]))
                                    * 100,
                                    1,
                                )
                            else:
                                era_plus = 0
                        except (TypeError, ValueError, ZeroDivisionError):
                            era_plus = None
                    pitch_row["era_plus"] = era_plus
                    result["pitching_advanced"] = dict(pitch_row)
                    result["found"] = True

            result["league_averages"] = dict(lg_avg) if lg_avg else None

        except Exception as e:
            logger.error(
                f"[DatabaseQuery] Error in get_advanced_stats: {type(e).__name__}"
            )
            result["error"] = str(e)
        finally:
            if "cursor" in locals():
                await cursor.close()
        return result

    async def get_team_advanced_metrics(
        self, team_name: str, year: int
    ) -> Dict[str, Any]:
        """
        팀의 전반적인 성적 지표(ERA, OPS, AVG 등)와 리그 내 순위,
        그리고 '불펜 과부하 지표(Bullpen Share)'를 조회하여 객관적 진단을 돕습니다.
        """
        logger.info(
            f"[DatabaseQuery] Querying advanced metrics for {team_name} in {year}"
        )

        # TTL 캐시 확인 (Coach 최적화)
        cache_key = (
            f"team_advanced_metrics:{team_name}:{year}:"
            f"{_PLAYER_SEASON_REGULAR_LEAGUE}:{_PLAYER_SEASON_KBO1_LEVEL}"
        )
        cached_result = _coach_cache.get(cache_key)
        if cached_result is not None:
            logger.info(
                f"[DatabaseQuery] Cache hit for advanced metrics: {team_name}, {year}"
            )
            self._record_team_query_result(
                "get_team_advanced_metrics", team_name, year, cached_result
            )
            return cached_result

        result = {
            "team_name": team_name,
            "year": year,
            "metrics": {},
            "league_averages": {},
            "rankings": {},
            "fatigue_index": {},
            "found": False,
            "error": None,
        }
        if not self._is_regular_analysis_team(team_name):
            result["error"] = "unsupported_team_for_regular_analysis"
            result["reason"] = "unsupported_team_for_regular_analysis"
            logger.warning(
                "[DatabaseQuery] Unsupported regular analysis team: input=%s resolved=%s",
                team_name,
                self.team_resolver.resolve_canonical(team_name),
            )
            self._record_team_query_result(
                "get_team_advanced_metrics", team_name, year, result
            )
            return result

        team_code = self.get_team_code(team_name, year)
        team_variants = self.get_team_variants(team_name, year)
        result["team_name"] = self.get_team_name(team_code)
        logger.info(
            "[DatabaseQuery] team_resolution input_team=%s resolved_canonical=%s variants=%s query_mode=%s",
            team_name,
            team_code,
            team_variants,
            self.team_resolver.query_mode,
        )

        try:
            await self._ensure_team_mappings_loaded()
            cursor = self.connection.cursor(row_factory=dict_row)
            canonical_team_code_expr = self._canonical_team_expr("team_code")

            # 1. 팀 타격 지표 및 순위
            batting_query = f"""
                WITH team_batting AS (
                    SELECT
                        {canonical_team_code_expr} as team_code,
                        ROUND(
                            AVG(CASE WHEN plate_appearances >= %s THEN avg END)::numeric,
                            3
                        ) as avg,
                        ROUND(
                            AVG(CASE WHEN plate_appearances >= %s THEN ops END)::numeric,
                            3
                        ) as ops,
                        SUM(home_runs) as total_hr,
                        SUM(rbi) as total_rbi
                    FROM player_season_batting
                    WHERE {real_player_sql("player_id")}
                      AND season = %s
                      AND league = %s
                      AND level = %s
                    GROUP BY 1
                ),
                ranked_batting AS (
                    SELECT 
                        *,
                        RANK() OVER (ORDER BY ops DESC) as ops_rank,
                        RANK() OVER (ORDER BY avg DESC) as avg_rank
                    FROM team_batting
                )
                SELECT * FROM ranked_batting WHERE team_code = ANY(%s);
            """
            await cursor.execute(
                batting_query,
                (
                    _ADVANCED_BATTING_MIN_PA,
                    _ADVANCED_BATTING_MIN_PA,
                    year,
                    _PLAYER_SEASON_REGULAR_LEAGUE,
                    _PLAYER_SEASON_KBO1_LEVEL,
                    team_variants,
                ),
            )
            bat_row = await cursor.fetchone()
            if bat_row:
                result["metrics"]["batting"] = {
                    "avg": self.safe_float(bat_row["avg"]),
                    "ops": self.safe_float(bat_row["ops"]),
                    "total_hr": self.safe_int(bat_row["total_hr"]),
                    "total_rbi": self.safe_int(bat_row["total_rbi"]),
                }
                result["rankings"]["batting_ops"] = f"{bat_row['ops_rank']}위"
                result["rankings"]["batting_avg"] = f"{bat_row['avg_rank']}위"

            # 2. 팀 투구 및 '과부하' 지표
            # gs > 0 (선발), gs = 0 (불펜) 구분하여 이닝 비중 계산
            pitching_query = f"""
                WITH team_pitching_raw AS (
                    SELECT 
                        {canonical_team_code_expr} as team_code,
                        -- 선발 요건: GS > 0 이거나 QS > 0 이거나 경기당 3이닝 이상 투구
                        SUM(CASE WHEN (COALESCE(games_started, 0) > 0 OR COALESCE(quality_starts, 0) > 0 OR (innings_pitched / NULLIF(games, 0)) >= 3) THEN innings_pitched ELSE 0 END) as starter_ip,
                        SUM(CASE WHEN NOT (COALESCE(games_started, 0) > 0 OR COALESCE(quality_starts, 0) > 0 OR (innings_pitched / NULLIF(games, 0)) >= 3) THEN innings_pitched ELSE 0 END) as bullpen_ip,
                        SUM(innings_pitched) as total_ip,
                        SUM(quality_starts) as total_qs,
                        SUM(CASE WHEN (COALESCE(games_started, 0) > 0) THEN games_started 
                                 WHEN (COALESCE(quality_starts, 0) > 0 OR (innings_pitched / NULLIF(games, 0)) >= 3) THEN games 
                                 ELSE 0 END) as total_gs,
                        ROUND(
                            AVG(CASE WHEN innings_pitched >= %s THEN era END)::numeric,
                            2
                        ) as avg_era
                    FROM player_season_pitching
                    WHERE {real_player_sql("player_id")}
                      AND season = %s
                      AND league = %s
                      AND level = %s
                    GROUP BY 1
                ),
                fatigue_calc AS (
                    SELECT
                        *,
                        ROUND((bullpen_ip / NULLIF(total_ip, 0) * 100)::numeric, 1) as bullpen_share,
                        ROUND(((total_qs::numeric / NULLIF(total_gs, 0)) * 100)::numeric, 1) as qs_rate
                    FROM team_pitching_raw
                ),
                ranked_pitching AS (
                    SELECT 
                        *,
                        RANK() OVER (ORDER BY avg_era ASC) as era_rank,
                        RANK() OVER (ORDER BY bullpen_share DESC) as load_rank
                    FROM fatigue_calc
                )
                SELECT * FROM ranked_pitching WHERE team_code = ANY(%s);
            """
            await cursor.execute(
                pitching_query,
                (
                    _ADVANCED_PITCHING_MIN_IP,
                    year,
                    _PLAYER_SEASON_REGULAR_LEAGUE,
                    _PLAYER_SEASON_KBO1_LEVEL,
                    team_variants,
                ),
            )
            pitch_row = await cursor.fetchone()
            if pitch_row:
                result["metrics"]["pitching"] = {
                    "era_rank": (
                        f"{pitch_row['era_rank']}위" if pitch_row["era_rank"] else "-"
                    ),
                    "qs_rate": (
                        f"{pitch_row['qs_rate']}%" if pitch_row["qs_rate"] else "0%"
                    ),
                    "avg_era": self.safe_float(pitch_row["avg_era"]),
                }
                result["fatigue_index"] = {
                    "bullpen_share": f"{pitch_row['bullpen_share']}%",
                    "bullpen_load_rank": f"{pitch_row['load_rank']}위 (높을수록 과부하)",
                }

            # 3. 리그 평균 비교군 (불펜 비중 리그 평균)
            league_avg_query = f"""
                SELECT
                    ROUND(AVG(bullpen_share)::numeric, 1) as avg_bullpen_share,
                    ROUND(AVG(avg_era)::numeric, 2) as avg_league_era
                FROM (
                    SELECT 
                        {canonical_team_code_expr} as canonical_team_code,
                        SUM(CASE WHEN NOT (COALESCE(games_started, 0) > 0 OR COALESCE(quality_starts, 0) > 0 OR (innings_pitched / NULLIF(games, 0)) >= 3) THEN innings_pitched ELSE 0 END) / NULLIF(SUM(innings_pitched), 0) * 100 as bullpen_share,
                        AVG(
                            CASE
                                WHEN innings_pitched >= %s THEN era
                            END
                        ) as avg_era
                    FROM player_season_pitching
                    WHERE {real_player_sql("player_id")}
                      AND season = %s
                      AND league = %s
                      AND level = %s
                    GROUP BY 1
                ) as league_stats;
            """
            await cursor.execute(
                league_avg_query,
                (
                    _ADVANCED_PITCHING_MIN_IP,
                    year,
                    _PLAYER_SEASON_REGULAR_LEAGUE,
                    _PLAYER_SEASON_KBO1_LEVEL,
                ),
            )
            l_avg = await cursor.fetchone()
            if l_avg:
                result["league_averages"]["bullpen_share"] = (
                    f"{l_avg['avg_bullpen_share']}%"
                    if l_avg["avg_bullpen_share"]
                    else "0%"
                )
                result["league_averages"]["era"] = (
                    float(l_avg["avg_league_era"])
                    if l_avg["avg_league_era"] is not None
                    else 0.0
                )

            # 성공적인 결과 캐시 (Coach 최적화)
            result["found"] = bool(
                result["metrics"] or result["rankings"] or result["fatigue_index"]
            )
            _coach_cache.set(cache_key, result)
            self._record_team_query_result(
                "get_team_advanced_metrics", team_name, year, result
            )
            return result

        except Exception as e:
            logger.error(
                f"[DatabaseQuery] Error in advanced metrics: {type(e).__name__}"
            )
            result["error"] = str(e)
            self._record_team_query_result(
                "get_team_advanced_metrics", team_name, year, result
            )
            return result
        finally:
            if "cursor" in locals():
                await cursor.close()

    def get_game_info(self, game_id: str) -> Dict[str, Any]:
        """
        특정 경기의 상세 정보(대진, 스코어, 일시, 장소 등)를 조회합니다.

        Args:
            game_id: 경기 ID (예: '20250322WOLG0')

        Returns:
            경기 상세 정보 딕셔너리
        """
        result = {
            "game_id": game_id,
            "found": False,
        }

        try:
            # 1. 기본 경기 정보 조회 (팀, 점수, 일시)
            query = """
            SELECT 
                g.game_date, g.home_team, g.away_team, 
                g.home_score, g.away_score, g.game_status,
                h.team_name as home_team_name,
                a.team_name as away_team_name,
                s.stadium_name
            FROM game g
            LEFT JOIN teams h ON g.home_team = h.team_id
            LEFT JOIN teams a ON g.away_team = a.team_id
            LEFT JOIN stadiums s ON g.stadium_id = s.stadium_id
            WHERE g.game_id = %s
            """
            row = self.conn.execute(query, (game_id,)).fetchone()

            if row:
                result.update(
                    {
                        "found": True,
                        "date": row[0].strftime("%Y-%m-%d") if row[0] else None,
                        "home_team": row[1],
                        "away_team": row[2],
                        "home_score": row[3],
                        "away_score": row[4],
                        "status": row[5],
                        "home_team_name": row[6],
                        "away_team_name": row[7],
                        "stadium": row[8],
                    }
                )

                # 2. 선발 투수 정보 조회 (있을 경우)
                pitcher_query = """
                SELECT player_name, team_id
                FROM game_lineups
                WHERE game_id = %s AND position = 'SP'
                """
                pitchers = self.conn.execute(pitcher_query, (game_id,)).fetchall()
                for p_name, p_team in pitchers:
                    if p_team == result["home_team"]:
                        result["home_starter"] = p_name
                    else:
                        result["away_starter"] = p_name

                # 3. 경기 요약 정보 조회 (결승타 등)
                summary_query = """
                SELECT summary_type, player_name, detail_text
                FROM game_summary
                WHERE game_id = %s
                """
                summaries = self.conn.execute(summary_query, (game_id,)).fetchall()
                if summaries:
                    result["summaries"] = [
                        {"type": s[0], "player": s[1], "detail": s[2]}
                        for s in summaries
                    ]

            return result
        except Exception as e:
            logger.error(
                f"[DatabaseQueryTool] Error fetching game info: {type(e).__name__}"
            )
            return result

    async def get_team_recent_form(
        self,
        team_name: str,
        year: int,
        limit: int = 10,
        as_of_game_date: Optional[str] = None,
        exclude_game_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        팀의 최근 경기 결과(승패, 득실점)를 조회합니다.

        Args:
            team_name: 팀명
            year: 시즌 년도
            limit: 최근 n경기 (기본 10)

        Returns:
            최근 경기 결과 요약
        """
        logger.info(
            "[DatabaseQuery] Querying recent form for %s in %s as_of=%s exclude=%s",
            team_name,
            year,
            as_of_game_date,
            exclude_game_id,
        )

        # TTL 캐시 확인
        cache_key = (
            f"recent_form:{team_name}:{year}:{limit}:"
            f"{as_of_game_date or 'latest'}:{exclude_game_id or 'none'}"
        )
        cached_result = _coach_cache.get(cache_key)
        if cached_result is not None:
            self._record_team_query_result(
                "get_team_recent_form", team_name, year, cached_result
            )
            return cached_result

        result = {
            "team_name": team_name,
            "year": year,
            "games": [],
            "summary": {
                "wins": 0,
                "losses": 0,
                "draws": 0,
                "win_rate": 0.0,
                "run_diff": 0,
            },
            "found": False,
            "error": None,
        }
        if not self._is_regular_analysis_team(team_name):
            result["error"] = "unsupported_team_for_regular_analysis"
            result["reason"] = "unsupported_team_for_regular_analysis"
            logger.warning(
                "[DatabaseQuery] Unsupported regular analysis team: input=%s resolved=%s",
                team_name,
                self.team_resolver.resolve_canonical(team_name),
            )
            self._record_team_query_result(
                "get_team_recent_form", team_name, year, result
            )
            return result

        team_code = self.get_team_code(team_name, year)
        team_variants = self.get_team_variants(team_name, year)
        result["team_name"] = self.get_team_name(team_code)
        logger.info(
            "[DatabaseQuery] team_resolution input_team=%s resolved_canonical=%s variants=%s query_mode=%s",
            team_name,
            team_code,
            team_variants,
            self.team_resolver.query_mode,
        )

        try:
            await self._ensure_team_mappings_loaded()
            cursor = self.connection.cursor(row_factory=dict_row)

            # 최근 경기 조회 (완료된 경기만)
            query = """
                SELECT 
                    g.game_date,
                    g.game_id,
                    CASE 
                        WHEN g.home_team = ANY(%s) THEN 'home' 
                        ELSE 'away' 
                    END as side,
                    CASE 
                        WHEN g.home_team = ANY(%s) THEN t_away.team_name 
                        ELSE t_home.team_name 
                    END as opponent,
                    g.home_score,
                    g.away_score,
                    g.winning_team,
                    g.stadium_id
                FROM game g
                JOIN kbo_seasons ks ON g.season_id = ks.season_id
                JOIN teams t_home ON g.home_team = t_home.team_id
                JOIN teams t_away ON g.away_team = t_away.team_id
                WHERE (g.home_team = ANY(%s) OR g.away_team = ANY(%s))
                AND ks.season_year = %s
                AND g.home_score IS NOT NULL -- 완료된 경기(점수 존재)
            """
            query_params = [
                team_variants,
                team_variants,
                team_variants,
                team_variants,
                year,
            ]
            if as_of_game_date:
                query += " AND g.game_date < %s"
                query_params.append(as_of_game_date)
            if exclude_game_id:
                query += " AND g.game_id <> %s"
                query_params.append(exclude_game_id)

            query += """
                ORDER BY g.game_date DESC, g.game_id DESC
                LIMIT %s
            """
            query_params.append(limit)
            await cursor.execute(query, tuple(query_params))
            games = await cursor.fetchall()

            if games:
                wins = 0
                losses = 0
                draws = 0
                total_runs = 0
                total_allowed = 0

                for g in games:
                    game_data = {
                        "date": g["game_date"].strftime("%Y-%m-%d"),
                        "opponent": g["opponent"],
                        "score": "",
                        "result": "",
                        "run_diff": 0,
                    }

                    my_score = (
                        g["home_score"] if g["side"] == "home" else g["away_score"]
                    )
                    opp_score = (
                        g["away_score"] if g["side"] == "home" else g["home_score"]
                    )

                    game_data["score"] = f"{my_score}:{opp_score}"
                    game_data["run_diff"] = my_score - opp_score

                    total_runs += my_score
                    total_allowed += opp_score

                    if g["winning_team"] in team_variants:
                        game_data["result"] = "Win"
                        wins += 1
                    elif g["winning_team"] is None and my_score == opp_score:
                        game_data["result"] = "Draw"
                        draws += 1
                    else:
                        game_data["result"] = "Loss"
                        losses += 1

                    result["games"].append(game_data)

                result["summary"]["wins"] = wins
                result["summary"]["losses"] = losses
                result["summary"]["draws"] = draws
                result["summary"]["run_diff"] = total_runs - total_allowed
                total_games = wins + losses + draws
                if total_games > 0:
                    result["summary"]["win_rate"] = round(
                        wins / (wins + losses) if (wins + losses) > 0 else 0, 3
                    )

                result["found"] = True

                _coach_cache.set(cache_key, result)

        except Exception as e:
            logger.error(
                f"[DatabaseQuery] Error querying recent form: {type(e).__name__}"
            )
            result["error"] = str(e)

        self._record_team_query_result("get_team_recent_form", team_name, year, result)
        return result

    async def _fetch_player_wpa_window(
        self,
        cursor,
        *,
        player_id: int,
        year: int,
        role: str,
        recent_games: int,
        as_of_game_date: Optional[str] = None,
        exclude_game_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        player_column = "batter_id" if role == "batter" else "pitcher_id"
        where_clauses = [
            f"ge.{player_column} = %s",
            "ks.season_year = %s",
            "ks.league_type_code = 0",
            "ge.wpa IS NOT NULL",
            "g.home_score IS NOT NULL",
        ]
        params: List[Any] = [player_id, year]
        if as_of_game_date:
            where_clauses.append("g.game_date < %s")
            params.append(as_of_game_date)
        if exclude_game_id:
            where_clauses.append("g.game_id <> %s")
            params.append(exclude_game_id)
        where_sql = " AND ".join(where_clauses)

        total_query = f"""
            SELECT
                COUNT(*) as events,
                COALESCE(SUM(ge.wpa), 0.0) as total_wpa,
                COALESCE(SUM(CASE WHEN ABS(ge.wpa) >= 0.05 THEN 1 ELSE 0 END), 0) as high_leverage_events
            FROM game_events ge
            JOIN game g ON ge.game_id = g.game_id
            JOIN kbo_seasons ks ON g.season_id = ks.season_id
            WHERE {where_sql}
        """
        await cursor.execute(total_query, tuple(params))
        total_row = await cursor.fetchone() or {}

        recent_query = f"""
            WITH player_game_wpa AS (
                SELECT
                    g.game_id,
                    MAX(g.game_date) as game_date,
                    SUM(ge.wpa) as total_wpa,
                    COUNT(*) as events
                FROM game_events ge
                JOIN game g ON ge.game_id = g.game_id
                JOIN kbo_seasons ks ON g.season_id = ks.season_id
                WHERE {where_sql}
                GROUP BY g.game_id
            )
            SELECT
                COUNT(*) as games,
                COALESCE(SUM(total_wpa), 0.0) as total_wpa,
                COALESCE(SUM(events), 0) as events
            FROM (
                SELECT *
                FROM player_game_wpa
                ORDER BY game_date DESC, game_id DESC
                LIMIT %s
            ) recent
        """
        await cursor.execute(recent_query, tuple(params + [recent_games]))
        recent_row = await cursor.fetchone() or {}

        total_events = self.safe_int(total_row.get("events"))
        recent_events = self.safe_int(recent_row.get("events"))
        total_wpa = self.safe_float(total_row.get("total_wpa"))
        recent_wpa = self.safe_float(recent_row.get("total_wpa"))

        return {
            "season_wpa": _round_metric(total_wpa, 3),
            "season_events": total_events,
            "season_wpa_per_event": _round_metric(
                (total_wpa / total_events) if total_events > 0 else None,
                4,
            ),
            "recent_wpa": _round_metric(recent_wpa, 3),
            "recent_games": self.safe_int(recent_row.get("games")),
            "recent_events": recent_events,
            "recent_wpa_per_event": _round_metric(
                (recent_wpa / recent_events) if recent_events > 0 else None,
                4,
            ),
            "high_leverage_events": self.safe_int(
                total_row.get("high_leverage_events")
            ),
        }

    async def _fetch_recent_batter_window(
        self,
        cursor,
        *,
        player_id: int,
        year: int,
        recent_games: int,
        as_of_game_date: Optional[str] = None,
        exclude_game_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        where_clauses = [
            "gbs.player_id = %s",
            "ks.season_year = %s",
            "g.home_score IS NOT NULL",
        ]
        params: List[Any] = [player_id, year]
        if as_of_game_date:
            where_clauses.append("g.game_date < %s")
            params.append(as_of_game_date)
        if exclude_game_id:
            where_clauses.append("g.game_id <> %s")
            params.append(exclude_game_id)
        where_sql = " AND ".join(where_clauses)

        query = f"""
            SELECT
                COUNT(*) as games,
                COALESCE(SUM(plate_appearances), 0) as plate_appearances,
                COALESCE(SUM(at_bats), 0) as at_bats,
                COALESCE(SUM(hits), 0) as hits,
                COALESCE(SUM(doubles), 0) as doubles,
                COALESCE(SUM(triples), 0) as triples,
                COALESCE(SUM(home_runs), 0) as home_runs,
                COALESCE(SUM(walks), 0) as walks,
                COALESCE(SUM(intentional_walks), 0) as intentional_walks,
                COALESCE(SUM(hbp), 0) as hbp,
                COALESCE(SUM(sacrifice_flies), 0) as sacrifice_flies
            FROM (
                SELECT
                    g.game_id,
                    g.game_date,
                    gbs.plate_appearances,
                    gbs.at_bats,
                    gbs.hits,
                    gbs.doubles,
                    gbs.triples,
                    gbs.home_runs,
                    gbs.walks,
                    gbs.intentional_walks,
                    gbs.hbp,
                    gbs.sacrifice_flies
                FROM game_batting_stats gbs
                JOIN game g ON gbs.game_id = g.game_id
                JOIN kbo_seasons ks ON g.season_id = ks.season_id
                WHERE {where_sql}
                ORDER BY g.game_date DESC, g.game_id DESC, gbs.appearance_seq ASC
                LIMIT %s
            ) recent
        """
        await cursor.execute(query, tuple(params + [recent_games]))
        row = await cursor.fetchone() or {}

        hits = self.safe_int(row.get("hits"))
        at_bats = self.safe_int(row.get("at_bats"))
        doubles = self.safe_int(row.get("doubles"))
        triples = self.safe_int(row.get("triples"))
        home_runs = self.safe_int(row.get("home_runs"))
        walks = self.safe_int(row.get("walks"))
        intentional_walks = self.safe_int(row.get("intentional_walks"))
        hbp = self.safe_int(row.get("hbp"))
        sacrifice_flies = self.safe_int(row.get("sacrifice_flies"))
        return {
            "games": self.safe_int(row.get("games")),
            "plate_appearances": self.safe_int(row.get("plate_appearances")),
            "ops": _round_metric(
                kbo_metrics.ops(
                    hits,
                    walks,
                    hbp,
                    at_bats,
                    sacrifice_flies,
                    doubles,
                    triples,
                    home_runs,
                ),
                3,
            ),
            "iso": _round_metric(
                kbo_metrics.iso(hits, doubles, triples, home_runs, at_bats),
                3,
            ),
        }

    async def _fetch_recent_pitcher_window(
        self,
        cursor,
        *,
        player_id: int,
        year: int,
        is_starter: bool,
        recent_games: int,
        as_of_game_date: Optional[str] = None,
        exclude_game_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        oracle_connection = is_oracle_baseball_connection(self.connection)
        is_starting_fallback = "0" if oracle_connection else "FALSE"
        starter_value = int(is_starter) if oracle_connection else is_starter
        where_clauses = [
            "gps.player_id = %s",
            "ks.season_year = %s",
            "g.home_score IS NOT NULL",
            f"COALESCE(gps.is_starting, {is_starting_fallback}) = %s",
        ]
        params: List[Any] = [player_id, year, starter_value]
        if as_of_game_date:
            where_clauses.append("g.game_date < %s")
            params.append(as_of_game_date)
        if exclude_game_id:
            where_clauses.append("g.game_id <> %s")
            params.append(exclude_game_id)
        where_sql = " AND ".join(where_clauses)

        query = f"""
            SELECT
                COUNT(*) as games,
                COALESCE(SUM(innings_pitched), 0.0) as innings_pitched,
                COALESCE(SUM(earned_runs), 0) as earned_runs,
                COALESCE(SUM(hits_allowed), 0) as hits_allowed,
                COALESCE(SUM(walks_allowed), 0) as walks_allowed,
                COALESCE(SUM(strikeouts), 0) as strikeouts
            FROM (
                SELECT
                    g.game_id,
                    g.game_date,
                    gps.innings_pitched,
                    gps.earned_runs,
                    gps.hits_allowed,
                    gps.walks_allowed,
                    gps.strikeouts
                FROM game_pitching_stats gps
                JOIN game g ON gps.game_id = g.game_id
                JOIN kbo_seasons ks ON g.season_id = ks.season_id
                WHERE {where_sql}
                ORDER BY g.game_date DESC, g.game_id DESC, gps.appearance_seq ASC
                LIMIT %s
            ) recent
        """
        await cursor.execute(query, tuple(params + [recent_games]))
        row = await cursor.fetchone() or {}
        innings_pitched = self.safe_float(row.get("innings_pitched"))
        earned_runs = self.safe_int(row.get("earned_runs"))
        hits_allowed = self.safe_int(row.get("hits_allowed"))
        walks_allowed = self.safe_int(row.get("walks_allowed"))
        strikeouts = self.safe_int(row.get("strikeouts"))

        era = None
        whip = None
        if innings_pitched > 0:
            era = (earned_runs * 9.0) / innings_pitched
            whip = (hits_allowed + walks_allowed) / innings_pitched
        if walks_allowed > 0:
            kbb = strikeouts / walks_allowed
        elif strikeouts > 0:
            kbb = float(strikeouts)
        else:
            kbb = None

        return {
            "games": self.safe_int(row.get("games")),
            "innings_pitched": _round_metric(innings_pitched, 1),
            "era": _round_metric(era, 2),
            "whip": _round_metric(whip, 2),
            "kbb": _round_metric(kbb, 2),
        }

    @staticmethod
    def _build_batter_form_summary(
        player_name: str,
        form_status: str,
        wrc_plus: Optional[float],
        ops_plus: Optional[float],
        recent_ops: Optional[float],
        recent_iso: Optional[float],
        recent_pa: int,
        recent_wpa_per_pa: Optional[float],
    ) -> str:
        if recent_pa < FORM_MIN_RECENT_BATTER_PA:
            return f"{player_name}는 최근 표본이 {recent_pa}PA라 시즌 wRC+/OPS+ 중심 해석이 더 안전합니다."

        status_label = {
            "hot": "상승세",
            "steady": "보합세",
            "cold": "하락세",
            "insufficient": "데이터 부족",
        }.get(form_status, "보합세")
        return (
            f"{player_name}는 {status_label}입니다. "
            f"시즌 wRC+(추정) {_round_metric(wrc_plus, 1) or 0:.1f}, OPS+(추정) {_round_metric(ops_plus, 1) or 0:.1f}, "
            f"최근 OPS {_round_metric(recent_ops, 3) or 0:.3f}, ISO {_round_metric(recent_iso, 3) or 0:.3f}, "
            f"최근 WPA/PA {_format_signed_metric(recent_wpa_per_pa, 4)}가 겹칩니다."
        )

    @staticmethod
    def _build_pitcher_form_summary(
        player_name: str,
        form_status: str,
        era_plus: Optional[float],
        fip_plus: Optional[float],
        recent_era: Optional[float],
        recent_whip: Optional[float],
        recent_wpa_allowed_per_bf: Optional[float],
        recent_games: int,
    ) -> str:
        if recent_games <= 0:
            return f"{player_name}는 최근 등판 표본이 부족해 시즌 ERA+/FIP+ 베이스라인 중심 해석이 더 안전합니다."

        status_label = {
            "hot": "상승세",
            "steady": "보합세",
            "cold": "하락세",
            "insufficient": "데이터 부족",
        }.get(form_status, "보합세")
        return (
            f"{player_name}는 {status_label}입니다. "
            f"시즌 ERA+ {_round_metric(era_plus, 1) or 0:.1f}, FIP+ {_round_metric(fip_plus, 1) or 0:.1f}, "
            f"최근 ERA {_round_metric(recent_era, 2) or 0:.2f}, WHIP {_round_metric(recent_whip, 2) or 0:.2f}, "
            f"WPA 허용/BF {_format_signed_metric(recent_wpa_allowed_per_bf, 4)} 흐름이 연결됩니다."
        )

    async def get_team_player_form_signals(
        self,
        team_name: str,
        year: int,
        as_of_game_date: Optional[str] = None,
        exclude_game_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        logger.info(
            "[DatabaseQuery] Querying player form signals for %s in %s as_of=%s exclude=%s",
            team_name,
            year,
            as_of_game_date,
            exclude_game_id,
        )

        cache_key = (
            f"team_player_form_signals:{team_name}:{year}:"
            f"{as_of_game_date or 'latest'}:{exclude_game_id or 'none'}"
        )
        cached_result = _coach_cache.get(cache_key)
        if cached_result is not None:
            self._record_team_query_result(
                "get_team_player_form_signals", team_name, year, cached_result
            )
            return cached_result

        result = {
            "team_name": team_name,
            "year": year,
            "batters": [],
            "pitchers": [],
            "found": False,
            "error": None,
        }
        if not self._is_regular_analysis_team(team_name):
            result["error"] = "unsupported_team_for_regular_analysis"
            result["reason"] = "unsupported_team_for_regular_analysis"
            self._record_team_query_result(
                "get_team_player_form_signals", team_name, year, result
            )
            return result

        team_code = self.get_team_code(team_name, year)
        team_variants = self.get_team_variants(team_name, year)
        result["team_name"] = self.get_team_name(team_code)

        try:
            await self._ensure_team_mappings_loaded()
            cursor = self.connection.cursor(row_factory=dict_row)
            await cursor.execute(
                f"""
                SELECT
                    (SELECT ROUND(AVG(ops)::numeric, 3)
                     FROM player_season_batting
                     WHERE {real_player_sql("player_id")}
                       AND season = %s AND league = 'REGULAR' AND plate_appearances >= 50) as league_ops,
                    (SELECT ROUND((SUM(earned_runs) * 9.0 / NULLIF(SUM(innings_pitched), 0))::numeric, 2)
                     FROM player_season_pitching
                     WHERE {real_player_sql("player_id")}
                       AND season = %s AND league = 'REGULAR' AND innings_pitched >= 10) as league_era,
                    (SELECT ROUND(AVG(fip)::numeric, 2)
                     FROM player_season_pitching
                     WHERE {real_player_sql("player_id")}
                       AND season = %s AND league = 'REGULAR' AND innings_pitched >= 10 AND fip IS NOT NULL) as league_fip
                """,
                (year, year, year),
            )
            league_row = await cursor.fetchone() or {}
            league_ops = self.safe_float(league_row.get("league_ops"), 0.0)
            league_era = self.safe_float(league_row.get("league_era"), 0.0)
            league_fip = self.safe_float(league_row.get("league_fip"), 0.0)

            await cursor.execute(
                f"""
                SELECT
                    psb.player_id,
                    pb.name as player_name,
                    psb.ops,
                    psb.iso,
                    psb.avg,
                    psb.obp,
                    psb.slg,
                    psb.plate_appearances,
                    psb.at_bats,
                    psb.hits,
                    psb.doubles,
                    psb.triples,
                    psb.home_runs,
                    psb.walks,
                    psb.intentional_walks,
                    psb.hbp,
                    psb.sacrifice_flies,
                    psb.rbi
                FROM player_season_batting psb
                JOIN player_basic pb ON psb.player_id = pb.player_id
                WHERE {real_player_sql("psb.player_id")}
                  AND psb.team_code = ANY(%s)
                  AND psb.season = %s
                  AND psb.league = 'REGULAR'
                  AND psb.plate_appearances >= 50
                ORDER BY psb.ops DESC, psb.plate_appearances DESC
                LIMIT 4
                """,
                (team_variants, year),
            )
            batter_rows = await cursor.fetchall() or []
            for row in batter_rows:
                season_ops = self.safe_float(row.get("ops"))
                season_iso = self.safe_float(row.get("iso"))
                plate_appearances = self.safe_int(row.get("plate_appearances"))
                ops_plus = (
                    (season_ops / league_ops) * 100.0
                    if league_ops > 0 and season_ops > 0
                    else None
                )
                woba_value = kbo_metrics.woba(
                    self.safe_int(row.get("walks")),
                    self.safe_int(row.get("intentional_walks")),
                    self.safe_int(row.get("hbp")),
                    self.safe_int(row.get("hits")),
                    self.safe_int(row.get("doubles")),
                    self.safe_int(row.get("triples")),
                    self.safe_int(row.get("home_runs")),
                    self.safe_int(row.get("at_bats")),
                    self.safe_int(row.get("sacrifice_flies")),
                    _LEAGUE_CONTEXT,
                )
                wrc_plus = (
                    kbo_metrics.wrc_plus(woba_value, plate_appearances, _LEAGUE_CONTEXT)
                    if woba_value is not None and plate_appearances > 0
                    else None
                )
                recent_window = await self._fetch_recent_batter_window(
                    cursor,
                    player_id=self.safe_int(row.get("player_id")),
                    year=year,
                    recent_games=FORM_BATTER_RECENT_GAMES,
                    as_of_game_date=as_of_game_date,
                    exclude_game_id=exclude_game_id,
                )
                wpa_window = await self._fetch_player_wpa_window(
                    cursor,
                    player_id=self.safe_int(row.get("player_id")),
                    year=year,
                    role="batter",
                    recent_games=FORM_BATTER_RECENT_GAMES,
                    as_of_game_date=as_of_game_date,
                    exclude_game_id=exclude_game_id,
                )
                score_pack = _compute_batter_form_score(
                    wrc_plus=wrc_plus,
                    ops_plus=ops_plus,
                    season_ops=season_ops,
                    season_iso=season_iso,
                    recent_ops=recent_window.get("ops"),
                    recent_iso=recent_window.get("iso"),
                    recent_pa=self.safe_int(recent_window.get("plate_appearances")),
                    season_wpa_per_pa=wpa_window.get("season_wpa_per_event"),
                    recent_wpa_per_pa=wpa_window.get("recent_wpa_per_event"),
                )
                form_status = _classify_form_score(score_pack.get("form_score"))
                result["batters"].append(
                    {
                        "player_name": row.get("player_name"),
                        "season_metrics": {
                            "ops": _round_metric(season_ops, 3),
                            "iso": _round_metric(season_iso, 3),
                            "plate_appearances": plate_appearances,
                            "ops_plus": _round_metric(ops_plus, 1),
                            "wrc_plus": _round_metric(wrc_plus, 1),
                            "metric_provenance": kbo_metrics.metric_provenance(
                                ["wRC+", "OPS+"], _LEAGUE_CONTEXT
                            ),
                        },
                        "recent_metrics": recent_window,
                        "clutch_metrics": {
                            "season_wpa": wpa_window.get("season_wpa"),
                            "season_wpa_per_pa": wpa_window.get("season_wpa_per_event"),
                            "recent_wpa": wpa_window.get("recent_wpa"),
                            "recent_wpa_per_pa": wpa_window.get("recent_wpa_per_event"),
                            "high_leverage_events": wpa_window.get(
                                "high_leverage_events"
                            ),
                        },
                        **score_pack,
                        "form_status": form_status,
                        "summary": self._build_batter_form_summary(
                            str(row.get("player_name") or ""),
                            form_status,
                            wrc_plus,
                            ops_plus,
                            recent_window.get("ops"),
                            recent_window.get("iso"),
                            self.safe_int(recent_window.get("plate_appearances")),
                            wpa_window.get("recent_wpa_per_event"),
                        ),
                    }
                )

            await cursor.execute(
                f"""
                SELECT
                    psp.player_id,
                    pb.name as player_name,
                    psp.era,
                    psp.whip,
                    psp.fip,
                    psp.kbb,
                    psp.games_started,
                    psp.saves,
                    psp.holds,
                    psp.innings_pitched
                FROM player_season_pitching psp
                JOIN player_basic pb ON psp.player_id = pb.player_id
                WHERE {real_player_sql("psp.player_id")}
                  AND psp.team_code = ANY(%s)
                  AND psp.season = %s
                  AND psp.league = 'REGULAR'
                  AND psp.innings_pitched >= 20
                ORDER BY
                    CASE
                        WHEN psp.games_started >= 10 THEN 0
                        WHEN psp.saves >= 5 OR psp.holds >= 10 THEN 1
                        ELSE 2
                    END ASC,
                    psp.innings_pitched DESC,
                    psp.era ASC
                LIMIT 4
                """,
                (team_variants, year),
            )
            pitcher_rows = await cursor.fetchall() or []
            for row in pitcher_rows:
                player_id = self.safe_int(row.get("player_id"))
                season_era = self.safe_float(row.get("era"))
                season_whip = self.safe_float(row.get("whip"))
                season_fip = self.safe_float(row.get("fip"))
                season_kbb = self.safe_float(row.get("kbb"))
                games_started = self.safe_int(row.get("games_started"))
                is_starter = games_started >= 10
                recent_games = (
                    FORM_STARTER_RECENT_GAMES
                    if is_starter
                    else FORM_RELIEVER_RECENT_GAMES
                )
                recent_window = await self._fetch_recent_pitcher_window(
                    cursor,
                    player_id=player_id,
                    year=year,
                    is_starter=is_starter,
                    recent_games=recent_games,
                    as_of_game_date=as_of_game_date,
                    exclude_game_id=exclude_game_id,
                )
                wpa_window = await self._fetch_player_wpa_window(
                    cursor,
                    player_id=player_id,
                    year=year,
                    role="pitcher",
                    recent_games=recent_games,
                    as_of_game_date=as_of_game_date,
                    exclude_game_id=exclude_game_id,
                )
                era_plus = (
                    (league_era / season_era) * 100.0
                    if league_era > 0 and season_era > 0
                    else None
                )
                fip_plus = (
                    (league_fip / season_fip) * 100.0
                    if league_fip > 0 and season_fip > 0
                    else None
                )
                score_pack = _compute_pitcher_form_score(
                    era_plus=era_plus,
                    fip_plus=fip_plus,
                    whip=season_whip,
                    kbb=season_kbb,
                    season_era=season_era,
                    season_whip=season_whip,
                    recent_era=recent_window.get("era"),
                    recent_whip=recent_window.get("whip"),
                    recent_kbb=recent_window.get("kbb"),
                    season_wpa_allowed_per_bf=wpa_window.get("season_wpa_per_event"),
                    recent_wpa_allowed_per_bf=wpa_window.get("recent_wpa_per_event"),
                )
                form_status = _classify_form_score(score_pack.get("form_score"))
                result["pitchers"].append(
                    {
                        "player_name": row.get("player_name"),
                        "role": "starter" if is_starter else "reliever",
                        "season_metrics": {
                            "era": _round_metric(season_era, 2),
                            "whip": _round_metric(season_whip, 2),
                            "fip": _round_metric(season_fip, 2),
                            "kbb": _round_metric(season_kbb, 2),
                            "era_plus": _round_metric(era_plus, 1),
                            "fip_plus": _round_metric(fip_plus, 1),
                        },
                        "recent_metrics": recent_window,
                        "clutch_metrics": {
                            "season_wpa_allowed": wpa_window.get("season_wpa"),
                            "season_wpa_allowed_per_bf": wpa_window.get(
                                "season_wpa_per_event"
                            ),
                            "recent_wpa_allowed": wpa_window.get("recent_wpa"),
                            "recent_wpa_allowed_per_bf": wpa_window.get(
                                "recent_wpa_per_event"
                            ),
                            "high_leverage_events": wpa_window.get(
                                "high_leverage_events"
                            ),
                        },
                        **score_pack,
                        "form_status": form_status,
                        "summary": self._build_pitcher_form_summary(
                            str(row.get("player_name") or ""),
                            form_status,
                            era_plus,
                            fip_plus,
                            recent_window.get("era"),
                            recent_window.get("whip"),
                            wpa_window.get("recent_wpa_per_event"),
                            self.safe_int(recent_window.get("games")),
                        ),
                    }
                )

            result["found"] = bool(result["batters"] or result["pitchers"])
            if result["found"]:
                _coach_cache.set(cache_key, result)
        except Exception as e:
            logger.error(
                "[DatabaseQuery] Error querying player form signals: %s",
                type(e).__name__,
            )
            result["error"] = str(e)
        finally:
            if "cursor" in locals():
                await cursor.close()

        self._record_team_query_result(
            "get_team_player_form_signals", team_name, year, result
        )
        return result

    async def get_clutch_moments(self, game_id: str, limit: int = 3) -> Dict[str, Any]:
        logger.info("[DatabaseQuery] Querying clutch moments for %s", game_id)

        cache_key = f"clutch_moments:{game_id}:{limit}"
        cached_result = _coach_cache.get(cache_key)
        if cached_result is not None:
            return cached_result

        result = {
            "game_id": game_id,
            "moments": [],
            "found": False,
            "error": None,
        }
        try:
            await self._ensure_team_mappings_loaded()
            cursor = self.connection.cursor(row_factory=dict_row)
            await cursor.execute(
                """
                SELECT
                    ge.event_seq,
                    ge.inning,
                    ge.inning_half,
                    ge.outs,
                    ge.bases_before,
                    ge.description,
                    ge.wpa,
                    ge.win_expectancy_before,
                    ge.win_expectancy_after,
                    ge.home_score,
                    ge.away_score,
                    ge.batter_name,
                    ge.pitcher_name,
                    g.home_team,
                    g.away_team
                FROM game_events ge
                JOIN game g ON ge.game_id = g.game_id
                WHERE ge.game_id = %s
                  AND ge.wpa IS NOT NULL
                ORDER BY ABS(ge.wpa) DESC, ge.event_seq ASC
                LIMIT %s
                """,
                (game_id, limit),
            )
            rows = await cursor.fetchall() or []
            for row in rows:
                inning_half = _normalize_inning_half(row.get("inning_half"))
                batting_team_code = (
                    row.get("away_team")
                    if inning_half == "TOP"
                    else row.get("home_team")
                )
                result["moments"].append(
                    {
                        "event_seq": self.safe_int(row.get("event_seq")),
                        "inning": self.safe_int(row.get("inning")),
                        "inning_half": inning_half,
                        "inning_label": _inning_label(
                            row.get("inning"), row.get("inning_half")
                        ),
                        "outs": self.safe_int(row.get("outs")),
                        "bases_before": row.get("bases_before") or "-",
                        "description": str(row.get("description") or "").strip(),
                        "wpa": _round_metric(self.safe_float(row.get("wpa")), 4),
                        "wpa_delta_pct": _round_metric(
                            self.safe_float(row.get("wpa")) * 100.0,
                            1,
                        ),
                        "win_expectancy_before": _round_metric(
                            self.safe_float(row.get("win_expectancy_before")), 4
                        ),
                        "win_expectancy_after": _round_metric(
                            self.safe_float(row.get("win_expectancy_after")), 4
                        ),
                        "score": (
                            f"{self.safe_int(row.get('away_score'))}:"
                            f"{self.safe_int(row.get('home_score'))}"
                        ),
                        "batter_name": row.get("batter_name"),
                        "pitcher_name": row.get("pitcher_name"),
                        "batting_team_code": batting_team_code,
                    }
                )
            result["found"] = bool(result["moments"])
            if result["found"]:
                _coach_cache.set(cache_key, result)
        except Exception as e:
            logger.error(
                "[DatabaseQuery] Error querying clutch moments: %s", type(e).__name__
            )
            result["error"] = str(e)
        finally:
            if "cursor" in locals():
                await cursor.close()

        return result

    async def get_player_wpa_stats(
        self,
        player_name: str,
        year: int,
        recent_games: int = FORM_BATTER_RECENT_GAMES,
    ) -> Dict[str, Any]:
        logger.info(
            "[DatabaseQuery] Querying WPA stats for %s in %s", player_name, year
        )

        cache_key = f"player_wpa_stats:{player_name}:{year}:{recent_games}"
        cached_result = _coach_cache.get(cache_key)
        if cached_result is not None:
            return cached_result

        result = {
            "player_name": player_name,
            "year": year,
            "found": False,
            "batting": None,
            "pitching": None,
            "error": None,
        }
        try:
            await self._ensure_team_mappings_loaded()
            cursor = self.connection.cursor(row_factory=dict_row)
            await cursor.execute(
                f"""
                SELECT player_id, name
                FROM player_basic
                WHERE {real_player_sql("player_id")}
                  AND (LOWER(name) = LOWER(%s) OR LOWER(name) LIKE LOWER(%s))
                ORDER BY CASE WHEN LOWER(name) = LOWER(%s) THEN 0 ELSE 1 END, player_id ASC
                LIMIT 1
                """,
                (player_name, f"%{player_name}%", player_name),
            )
            player_row = await cursor.fetchone()
            if not player_row:
                result["error"] = f"선수 '{player_name}'을 찾을 수 없습니다."
                return result

            resolved_name = str(player_row.get("name") or player_name)
            player_id = self.safe_int(player_row.get("player_id"))
            result["player_name"] = resolved_name

            batting_stats = await self._fetch_player_wpa_window(
                cursor,
                player_id=player_id,
                year=year,
                role="batter",
                recent_games=recent_games,
            )
            pitching_stats = await self._fetch_player_wpa_window(
                cursor,
                player_id=player_id,
                year=year,
                role="pitcher",
                recent_games=recent_games,
            )
            if batting_stats.get("season_events", 0) > 0:
                result["batting"] = {
                    "season_wpa": batting_stats.get("season_wpa"),
                    "season_wpa_per_pa": batting_stats.get("season_wpa_per_event"),
                    "recent_wpa": batting_stats.get("recent_wpa"),
                    "recent_wpa_per_pa": batting_stats.get("recent_wpa_per_event"),
                    "recent_games": batting_stats.get("recent_games"),
                    "high_leverage_events": batting_stats.get("high_leverage_events"),
                }
            if pitching_stats.get("season_events", 0) > 0:
                result["pitching"] = {
                    "season_wpa_allowed": pitching_stats.get("season_wpa"),
                    "season_wpa_allowed_per_bf": pitching_stats.get(
                        "season_wpa_per_event"
                    ),
                    "recent_wpa_allowed": pitching_stats.get("recent_wpa"),
                    "recent_wpa_allowed_per_bf": pitching_stats.get(
                        "recent_wpa_per_event"
                    ),
                    "recent_games": pitching_stats.get("recent_games"),
                    "high_leverage_events": pitching_stats.get("high_leverage_events"),
                }
            result["found"] = bool(result["batting"] or result["pitching"])
            if result["found"]:
                _coach_cache.set(cache_key, result)
        except Exception as e:
            logger.error(
                "[DatabaseQuery] Error querying player WPA stats: %s", type(e).__name__
            )
            result["error"] = str(e)
        finally:
            if "cursor" in locals():
                await cursor.close()

        return result

    async def get_player_wpa_leaders(
        self, year: int, limit: int = 10, team_name: Optional[str] = None
    ) -> Dict[str, Any]:
        logger.info(
            "[DatabaseQuery] Querying WPA leaders for %s team_filter=%s",
            year,
            team_name,
        )

        cache_key = f"player_wpa_leaders:{year}:{limit}:{team_name or 'all'}"
        cached_result = _coach_cache.get(cache_key)
        if cached_result is not None:
            return cached_result

        result = {
            "year": year,
            "team_filter": team_name,
            "leaders": [],
            "found": False,
            "error": None,
        }

        try:
            await self._ensure_team_mappings_loaded()
            cursor = self.connection.cursor(row_factory=dict_row)
            where_clauses = [
                "ks.season_year = %s",
                "ks.league_type_code = 0",
                "ge.batter_id IS NOT NULL",
                "ge.wpa IS NOT NULL",
                "g.home_score IS NOT NULL",
            ]
            params: List[Any] = [year]
            if team_name:
                team_variants = self.get_team_variants(team_name, year)
                where_clauses.append("psb.team_code = ANY(%s)")
                params.append(team_variants)
            where_sql = " AND ".join(where_clauses)
            query = f"""
                SELECT
                    pb.name as player_name,
                    psb.team_code,
                    COALESCE(SUM(ge.wpa), 0.0) as total_wpa,
                    COUNT(*) as plate_appearances
                FROM game_events ge
                JOIN game g ON ge.game_id = g.game_id
                JOIN kbo_seasons ks ON g.season_id = ks.season_id
                JOIN player_basic pb ON ge.batter_id = pb.player_id
                LEFT JOIN player_season_batting psb
                    ON ge.batter_id = psb.player_id
                   AND psb.season = ks.season_year
                   AND psb.league = 'REGULAR'
                WHERE {where_sql}
                GROUP BY pb.name, psb.team_code
                ORDER BY total_wpa DESC, plate_appearances DESC
                LIMIT %s
            """
            await cursor.execute(query, tuple(params + [limit]))
            rows = await cursor.fetchall() or []
            for index, row in enumerate(rows, start=1):
                total_wpa = self.safe_float(row.get("total_wpa"))
                plate_appearances = self.safe_int(row.get("plate_appearances"))
                result["leaders"].append(
                    {
                        "rank": index,
                        "player_name": row.get("player_name"),
                        "team_name": self.get_team_name(row.get("team_code") or ""),
                        "wpa": _round_metric(total_wpa, 3),
                        "wpa_per_pa": _round_metric(
                            (
                                (total_wpa / plate_appearances)
                                if plate_appearances > 0
                                else None
                            ),
                            4,
                        ),
                        "plate_appearances": plate_appearances,
                    }
                )
            result["found"] = bool(result["leaders"])
            if result["found"]:
                _coach_cache.set(cache_key, result)
        except Exception as e:
            logger.error(
                "[DatabaseQuery] Error querying WPA leaders: %s", type(e).__name__
            )
            result["error"] = str(e)
        finally:
            if "cursor" in locals():
                await cursor.close()

        return result

    async def get_team_monthly_trend(self, team_name: str, year: int) -> Dict[str, Any]:
        """
        팀의 월별 승률 트렌드를 조회합니다.

        Args:
            team_name: 팀명
            year: 시즌 년도

        Returns:
            월별 트렌드 데이터
        """
        logger.info(f"[DatabaseQuery] Querying monthly trend for {team_name} in {year}")

        cache_key = f"monthly_trend:{team_name}:{year}"
        cached_result = _coach_cache.get(cache_key)
        if cached_result is not None:
            self._record_team_query_result(
                "get_team_monthly_trend", team_name, year, cached_result
            )
            return cached_result

        result = {
            "team_name": team_name,
            "year": year,
            "monthly_stats": [],
            "found": False,
            "error": None,
        }
        if not self._is_regular_analysis_team(team_name):
            result["error"] = "unsupported_team_for_regular_analysis"
            result["reason"] = "unsupported_team_for_regular_analysis"
            logger.warning(
                "[DatabaseQuery] Unsupported regular analysis team: input=%s resolved=%s",
                team_name,
                self.team_resolver.resolve_canonical(team_name),
            )
            self._record_team_query_result(
                "get_team_monthly_trend", team_name, year, result
            )
            return result

        team_code = self.get_team_code(team_name, year)
        team_variants = self.get_team_variants(team_name, year)
        result["team_name"] = self.get_team_name(team_code)
        logger.info(
            "[DatabaseQuery] team_resolution input_team=%s resolved_canonical=%s variants=%s query_mode=%s",
            team_name,
            team_code,
            team_variants,
            self.team_resolver.query_mode,
        )

        try:
            await self._ensure_team_mappings_loaded()
            cursor = self.connection.cursor(row_factory=dict_row)

            # Using EXTRACT(MONTH) for filtering
            query = """
                SELECT 
                    EXTRACT(MONTH FROM g.game_date) as month,
                    COUNT(*) as games,
                    SUM(CASE WHEN g.winning_team = ANY(%s) THEN 1 ELSE 0 END) as wins,
                    SUM(CASE WHEN NOT (g.winning_team = ANY(%s)) AND g.winning_team IS NOT NULL THEN 1 ELSE 0 END) as losses,
                    SUM(CASE WHEN g.winning_team IS NULL THEN 1 ELSE 0 END) as draws,
                    AVG(
                        CASE WHEN g.home_team = ANY(%s) THEN g.home_score ELSE g.away_score END
                    ) as avg_runs_scored,
                    AVG(
                        CASE WHEN g.home_team = ANY(%s) THEN g.away_score ELSE g.home_score END
                    ) as avg_runs_allowed
                FROM game g
                JOIN kbo_seasons ks ON g.season_id = ks.season_id
                WHERE (g.home_team = ANY(%s) OR g.away_team = ANY(%s))
                AND ks.season_year = %s
                AND g.home_score IS NOT NULL
                GROUP BY month
                ORDER BY month
            """
            await cursor.execute(
                query,
                (
                    team_variants,
                    team_variants,
                    team_variants,
                    team_variants,
                    team_variants,
                    team_variants,
                    year,
                ),
            )
            rows = await cursor.fetchall()

            if rows:
                for row in rows:
                    month_data = dict(row)
                    total_decisions = month_data["wins"] + month_data["losses"]
                    month_data["win_rate"] = (
                        round(month_data["wins"] / total_decisions, 3)
                        if total_decisions > 0
                        else 0.0
                    )
                    month_data["avg_runs_scored"] = round(
                        float(month_data["avg_runs_scored"]), 1
                    )
                    month_data["avg_runs_allowed"] = round(
                        float(month_data["avg_runs_allowed"]), 1
                    )
                    result["monthly_stats"].append(month_data)

                result["found"] = True
                _coach_cache.set(cache_key, result)

        except Exception as e:
            logger.error(
                f"[DatabaseQuery] Error querying monthly trend: {type(e).__name__}"
            )
            result["error"] = str(e)

        self._record_team_query_result(
            "get_team_monthly_trend", team_name, year, result
        )
        return result

    async def get_team_matchup_stats(self, team_name: str, year: int) -> Dict[str, Any]:
        """
        특정 팀의 상대 전적을 조회합니다.

        Args:
            team_name: 팀명
            year: 시즌 년도

        Returns:
            상대 팀별 전적
        """
        logger.info(f"[DatabaseQuery] Querying matchup stats for {team_name} in {year}")

        cache_key = f"matchup_stats:{team_name}:{year}"
        cached_result = _coach_cache.get(cache_key)
        if cached_result is not None:
            self._record_team_query_result(
                "get_team_matchup_stats", team_name, year, cached_result
            )
            return cached_result

        result = {
            "team_name": team_name,
            "year": year,
            "matchups": {},
            "found": False,
            "error": None,
        }
        if not self._is_regular_analysis_team(team_name):
            result["error"] = "unsupported_team_for_regular_analysis"
            result["reason"] = "unsupported_team_for_regular_analysis"
            logger.warning(
                "[DatabaseQuery] Unsupported regular analysis team: input=%s resolved=%s",
                team_name,
                self.team_resolver.resolve_canonical(team_name),
            )
            self._record_team_query_result(
                "get_team_matchup_stats", team_name, year, result
            )
            return result

        team_code = self.get_team_code(team_name, year)
        team_variants = self.get_team_variants(team_name, year)
        result["team_name"] = self.get_team_name(team_code)
        logger.info(
            "[DatabaseQuery] team_resolution input_team=%s resolved_canonical=%s variants=%s query_mode=%s",
            team_name,
            team_code,
            team_variants,
            self.team_resolver.query_mode,
        )

        try:
            await self._ensure_team_mappings_loaded()
            cursor = self.connection.cursor(row_factory=dict_row)

            query = """
                SELECT 
                    CASE 
                        WHEN g.home_team = ANY(%s) THEN t_away.team_name 
                        ELSE t_home.team_name 
                    END as opponent,
                    COUNT(*) as games,
                    SUM(CASE WHEN g.winning_team = ANY(%s) THEN 1 ELSE 0 END) as wins,
                    SUM(CASE WHEN NOT (g.winning_team = ANY(%s)) AND g.winning_team IS NOT NULL THEN 1 ELSE 0 END) as losses,
                    SUM(CASE WHEN g.winning_team IS NULL THEN 1 ELSE 0 END) as draws
                FROM game g
                JOIN kbo_seasons ks ON g.season_id = ks.season_id
                JOIN teams t_home ON g.home_team = t_home.team_id
                JOIN teams t_away ON g.away_team = t_away.team_id
                WHERE (g.home_team = ANY(%s) OR g.away_team = ANY(%s))
                AND ks.season_year = %s
                AND g.home_score IS NOT NULL
                GROUP BY opponent
                ORDER BY wins DESC
            """
            await cursor.execute(
                query,
                (
                    team_variants,
                    team_variants,
                    team_variants,
                    team_variants,
                    team_variants,
                    year,
                ),
            )
            rows = await cursor.fetchall()

            if rows:
                for row in rows:
                    opp = row["opponent"]
                    data = dict(row)
                    total = data["wins"] + data["losses"]
                    data["win_rate"] = (
                        round(data["wins"] / total, 3) if total > 0 else 0.0
                    )
                    result["matchups"][opp] = data

                result["found"] = True
                _coach_cache.set(cache_key, result)

        except Exception as e:
            logger.error(
                f"[DatabaseQuery] Error querying matchup stats: {type(e).__name__}"
            )
            result["error"] = str(e)

        self._record_team_query_result(
            "get_team_matchup_stats", team_name, year, result
        )
        return result

    async def get_team_tough_matchups(
        self, team_name: str, year: int, limit: int = 3
    ) -> Dict[str, Any]:
        """상대전적 기준으로 가장 까다로웠던 팀을 정렬해 반환합니다."""
        result = {
            "team_name": team_name,
            "year": year,
            "tough_matchups": [],
            "found": False,
            "error": None,
        }

        matchup_result = await self.get_team_matchup_stats(team_name, year)
        result["team_name"] = matchup_result.get("team_name") or team_name
        if matchup_result.get("error"):
            result["error"] = matchup_result["error"]
            self._record_team_query_result(
                "get_team_tough_matchups", team_name, year, result
            )
            return result

        matchups = matchup_result.get("matchups") or {}
        rows: List[Dict[str, Any]] = []
        for opponent, data in matchups.items():
            if not isinstance(data, dict):
                continue
            wins = self.safe_int(data.get("wins"))
            losses = self.safe_int(data.get("losses"))
            draws = self.safe_int(data.get("draws"))
            games = self.safe_int(data.get("games"), wins + losses + draws)
            decided_games = wins + losses
            win_rate = round(wins / decided_games, 3) if decided_games else 0.0
            rows.append(
                {
                    "opponent": opponent,
                    "games": games,
                    "wins": wins,
                    "losses": losses,
                    "draws": draws,
                    "win_rate": win_rate,
                }
            )

        rows.sort(
            key=lambda row: (
                row["win_rate"],
                -row["losses"],
                -row["games"],
                str(row["opponent"]),
            )
        )
        result["tough_matchups"] = rows[: max(1, int(limit or 3))]
        result["found"] = bool(result["tough_matchups"])
        self._record_team_query_result(
            "get_team_tough_matchups", team_name, year, result
        )
        return result

    async def get_team_fielding_error_games(
        self, team_name: str, year: int, limit: int = 5
    ) -> Dict[str, Any]:
        """game_summary에 기록된 실책/수비 관련 경기 장면을 조회합니다."""
        result = {
            "team_name": team_name,
            "year": year,
            "fielding_error_games": [],
            "found": False,
            "error": None,
        }
        if not self._is_regular_analysis_team(team_name):
            result["error"] = "unsupported_team_for_regular_analysis"
            result["reason"] = "unsupported_team_for_regular_analysis"
            self._record_team_query_result(
                "get_team_fielding_error_games", team_name, year, result
            )
            return result

        team_code = self.get_team_code(team_name, year)
        team_variants = self.get_team_variants(team_name, year)
        result["team_name"] = self.get_team_name(team_code)
        limit = max(1, int(limit or 5))

        try:
            await self._ensure_team_mappings_loaded()
            cursor = self.connection.cursor(row_factory=dict_row)
            query = """
                SELECT
                    g.game_id,
                    g.game_date,
                    g.home_team,
                    g.away_team,
                    ht.team_name AS home_team_name,
                    at.team_name AS away_team_name,
                    g.home_score,
                    g.away_score,
                    g.winning_team,
                    gs.summary_type,
                    gs.player_name,
                    gs.detail_text
                FROM game_summary gs
                JOIN game g ON g.game_id = gs.game_id
                LEFT JOIN kbo_seasons ks ON ks.season_id = g.season_id
                LEFT JOIN teams ht ON ht.team_id = g.home_team
                LEFT JOIN teams at ON at.team_id = g.away_team
                WHERE (g.home_team = ANY(%s) OR g.away_team = ANY(%s))
                  AND (
                    ks.season_year = %s
                    OR (ks.season_year IS NULL AND EXTRACT(YEAR FROM g.game_date) = %s)
                  )
                  AND (
                    COALESCE(gs.summary_type, '') ILIKE %s
                    OR COALESCE(gs.summary_type, '') ILIKE %s
                    OR COALESCE(gs.detail_text, '') ILIKE %s
                    OR COALESCE(gs.detail_text, '') ILIKE %s
                  )
                ORDER BY g.game_date DESC, g.game_id DESC, gs.id
                LIMIT %s
            """
            await cursor.execute(
                query,
                (
                    team_variants,
                    team_variants,
                    year,
                    year,
                    "%실책%",
                    "%수비%",
                    "%실책%",
                    "%수비%",
                    limit,
                ),
            )
            rows = await cursor.fetchall()

            for row in rows:
                game = dict(row)
                home_team = game.get("home_team")
                away_team = game.get("away_team")
                is_home = home_team in team_variants
                opponent_name = (
                    game.get("away_team_name")
                    if is_home
                    else game.get("home_team_name")
                )
                team_score = (
                    game.get("home_score") if is_home else game.get("away_score")
                )
                opponent_score = (
                    game.get("away_score") if is_home else game.get("home_score")
                )
                winning_team = game.get("winning_team")
                if winning_team in team_variants:
                    result_label = "Win"
                elif winning_team is None and team_score == opponent_score:
                    result_label = "Draw"
                else:
                    result_label = "Loss"

                game_date = game.get("game_date")
                if hasattr(game_date, "strftime"):
                    game_date = game_date.strftime("%Y-%m-%d")

                result["fielding_error_games"].append(
                    {
                        "game_id": game.get("game_id"),
                        "game_date": game_date,
                        "opponent": opponent_name,
                        "score": f"{team_score}:{opponent_score}",
                        "result": result_label,
                        "summary_type": game.get("summary_type"),
                        "player_name": game.get("player_name"),
                        "detail_text": game.get("detail_text"),
                    }
                )

            result["found"] = bool(result["fielding_error_games"])
        except Exception as e:
            logger.error(
                f"[DatabaseQuery] Error querying fielding error games: {type(e).__name__}"
            )
            result["error"] = str(e)
        finally:
            if "cursor" in locals():
                await cursor.close()

        self._record_team_query_result(
            "get_team_fielding_error_games", team_name, year, result
        )
        return result

    async def get_player_position_average_comparison(
        self, player_name: str, year: int, min_plate_appearances: int = 100
    ) -> Dict[str, Any]:
        """선수의 시즌 타격 기록을 같은 주 포지션 평균과 비교합니다."""
        result = {
            "player_name": player_name,
            "year": year,
            "position_id": None,
            "position_name": None,
            "target": None,
            "position_average": None,
            "deltas": {},
            "sample_size": 0,
            "found": False,
            "error": None,
            "season_data_available": None,
        }
        position_names = {
            "P": "투수",
            "C": "포수",
            "1B": "1루수",
            "2B": "2루수",
            "3B": "3루수",
            "SS": "유격수",
            "LF": "좌익수",
            "CF": "중견수",
            "RF": "우익수",
            "OF": "외야수",
            "DH": "지명타자",
        }

        try:
            player_stats = await self.get_player_season_stats(
                player_name, year, position="batting"
            )
            result["season_data_available"] = player_stats.get("season_data_available")
            if player_stats.get("error"):
                for key in (
                    "error",
                    "message",
                    "manual_data_required",
                    "identity_candidates",
                ):
                    if key in player_stats:
                        result[key] = player_stats[key]
                return result

            target_row = player_stats.get("batting_stats")
            if not target_row:
                result["error"] = (
                    f"선수 '{player_name}'의 {year}년 타격 기록을 찾을 수 없습니다."
                )
                return result

            target = dict(target_row)
            result["player_name"] = target.get("player_name") or player_name

            await self._ensure_team_mappings_loaded()
            cursor = self.connection.cursor(row_factory=dict_row)

            position_query = """
                SELECT position_id, games, innings
                FROM player_season_fielding
                WHERE player_id = %s
                  AND year = %s
                ORDER BY COALESCE(games, 0) DESC, COALESCE(innings, 0) DESC
                LIMIT 1
            """
            await cursor.execute(position_query, (target["player_id"], year))
            position_row = await cursor.fetchone()
            if not position_row:
                result["target"] = target
                result["error"] = (
                    f"{year}년 {result['player_name']}의 주 포지션 수비 기록을 찾을 수 없습니다."
                )
                return result

            position_id = str(position_row["position_id"] or "").strip()
            result["position_id"] = position_id
            result["position_name"] = position_names.get(position_id, position_id)

            min_plate_appearances = max(0, int(min_plate_appearances or 0))
            duplicate_rows_query = f"""
                WITH primary_positions AS (
                    SELECT
                        player_id,
                        position_id,
                        ROW_NUMBER() OVER (
                            PARTITION BY player_id
                            ORDER BY COALESCE(games, 0) DESC,
                                COALESCE(innings, 0) DESC
                        ) AS rn
                    FROM player_season_fielding
                    WHERE year = %s
                )
                SELECT psb.player_id, COUNT(*) AS row_count
                FROM player_season_batting psb
                JOIN primary_positions pp
                  ON pp.player_id = psb.player_id
                 AND pp.rn = 1
                WHERE {real_player_sql("psb.player_id")}
                  AND psb.season = %s
                  AND psb.league = %s
                  AND psb.level = %s
                  AND pp.position_id = %s
                  AND psb.plate_appearances >= %s
                GROUP BY psb.player_id
                HAVING COUNT(*) > 1
                ORDER BY psb.player_id
            """
            await cursor.execute(
                duplicate_rows_query,
                (
                    year,
                    year,
                    _PLAYER_SEASON_REGULAR_LEAGUE,
                    _PLAYER_SEASON_KBO1_LEVEL,
                    position_id,
                    min_plate_appearances,
                ),
            )
            duplicate_player_rows = await cursor.fetchall()
            if duplicate_player_rows:
                ambiguous_rows = [
                    {
                        "player_id": self.safe_int(row.get("player_id")),
                        "row_count": self.safe_int(row.get("row_count")),
                    }
                    for row in duplicate_player_rows
                ]
                result["target"] = target
                result["error"] = "MANUAL_BASEBALL_DATA_REQUIRED"
                result["message"] = (
                    "MANUAL_BASEBALL_DATA_REQUIRED: 정규시즌 KBO1 포지션 평균의 "
                    "표본 선수 중 복수 팀 기록이 확인되어 정확한 선수별 시즌 "
                    "집계를 확정할 수 없습니다. 신뢰된 내부 DB 또는 승인된 "
                    "내부 동기화 경로에서 선수별 기록을 확인해 주세요."
                )
                result["manual_data_required"] = {
                    "year": year,
                    "position_id": position_id,
                    "required_data": "포지션별 선수당 단일 정규시즌 KBO1 타격 기록",
                    "required_fields": (
                        "player_id, team_code, season, league, level, "
                        "plate_appearances, position_id"
                    ),
                    "ambiguous_player_rows": ambiguous_rows,
                    "expected_source": "trusted_internal_database_or_approved_internal_sync",
                }
                return result

            average_query = f"""
                WITH primary_positions AS (
                    SELECT
                        player_id,
                        position_id,
                        ROW_NUMBER() OVER (
                            PARTITION BY player_id
                            ORDER BY COALESCE(games, 0) DESC, COALESCE(innings, 0) DESC
                        ) AS rn
                    FROM player_season_fielding
                    WHERE year = %s
                )
                SELECT
                    COUNT(*) AS sample_size,
                    ROUND(AVG(psb.plate_appearances)::numeric, 1) AS plate_appearances,
                    ROUND(AVG(psb.hits)::numeric, 1) AS hits,
                    ROUND(AVG(psb.home_runs)::numeric, 1) AS home_runs,
                    ROUND(AVG(psb.rbi)::numeric, 1) AS rbi,
                    ROUND(AVG(psb.avg)::numeric, 3) AS avg,
                    ROUND(AVG(psb.obp)::numeric, 3) AS obp,
                    ROUND(AVG(psb.slg)::numeric, 3) AS slg,
                    ROUND(AVG(psb.ops)::numeric, 3) AS ops
                FROM player_season_batting psb
                JOIN primary_positions pp
                  ON pp.player_id = psb.player_id
                 AND pp.rn = 1
                WHERE {real_player_sql("psb.player_id")}
                  AND psb.season = %s
                  AND pp.position_id = %s
                  AND psb.league = %s
                  AND psb.level = %s
                  AND psb.plate_appearances >= %s
            """
            await cursor.execute(
                average_query,
                (
                    year,
                    year,
                    position_id,
                    _PLAYER_SEASON_REGULAR_LEAGUE,
                    _PLAYER_SEASON_KBO1_LEVEL,
                    min_plate_appearances,
                ),
            )
            average_row = await cursor.fetchone()
            if not average_row or self.safe_int(average_row.get("sample_size")) == 0:
                result["target"] = target
                result["error"] = (
                    f"{year}년 {position_id} 포지션 평균 표본을 찾을 수 없습니다."
                )
                return result

            average = dict(average_row)
            result["sample_size"] = self.safe_int(average.get("sample_size"))
            result["target"] = {
                key: target.get(key)
                for key in [
                    "player_name",
                    "team_name",
                    "plate_appearances",
                    "hits",
                    "home_runs",
                    "rbi",
                    "avg",
                    "obp",
                    "slg",
                    "ops",
                ]
            }
            result["position_average"] = {
                key: average.get(key)
                for key in [
                    "plate_appearances",
                    "hits",
                    "home_runs",
                    "rbi",
                    "avg",
                    "obp",
                    "slg",
                    "ops",
                ]
            }
            for key in ["hits", "home_runs", "rbi", "avg", "obp", "slg", "ops"]:
                target_value = target.get(key)
                average_value = average.get(key)
                if target_value is None or average_value is None:
                    continue
                result["deltas"][key] = round(
                    self.safe_float(target_value) - self.safe_float(average_value), 3
                )
            result["found"] = True
        except Exception as e:
            logger.error(
                "[DatabaseQuery] Error querying position average comparison: %s",
                type(e).__name__,
            )
            result["error"] = str(e)
        finally:
            if "cursor" in locals():
                await cursor.close()

        return result

    # ------------------------------------------------------------------
    # Coach 전용 어댑터: 도구 호출 + 압축 페이로드
    # ------------------------------------------------------------------

    async def build_coach_team_payload(
        self,
        team_name: str,
        year: int,
        *,
        top_n: int = 3,
        recent_form_limit: int = 10,
        form_signals_top_n: int = 1,
        as_of_game_date: Optional[str] = None,
        exclude_game_id: Optional[str] = None,
    ) -> CoachTeamPayload:
        """기존 도구 메서드들을 호출해 Coach 컨텍스트 핵심 필드만 담는 페이로드를 생성한다.

        DB 쿼리 자체는 기존 메서드를 재사용한다(thin adapter). DB 전송량 절감은
        후속 PR에서 직접 SQL 작성으로 진행할 수 있다. 본 어댑터의 효과는
        Coach 프롬프트 진입 단계에서 미사용 필드를 미리 잘라내 LLM 입력 토큰을
        축소하는 것이다.
        """
        team_data = {
            "summary": await self.get_team_summary(team_name, year) or {},
            "advanced": await self.get_team_advanced_metrics(team_name, year) or {},
            "recent": await self.get_team_recent_form(
                team_name,
                year,
                limit=recent_form_limit,
                as_of_game_date=as_of_game_date,
                exclude_game_id=exclude_game_id,
            )
            or {},
            "player_form_signals": await self.get_team_player_form_signals(
                team_name,
                year,
                as_of_game_date=as_of_game_date,
                exclude_game_id=exclude_game_id,
            )
            or {},
        }
        team_code = self.get_team_code(team_name, year) or team_name
        return CoachTeamPayload.from_team_data_dict(
            team_data,
            team_id=team_code,
            team_name_fallback=team_name,
            top_n=top_n,
            form_signals_top_n=form_signals_top_n,
        )
