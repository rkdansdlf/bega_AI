"""
직접 데이터베이스 쿼리를 통해 정확한 통계를 조회하는 도구입니다.

이 모듈은 LLM의 환각(hallucination)을 방지하기 위해
실제 DB에서 정확한 데이터만을 조회하여 반환합니다.
"""

from typing import Any, Dict, List, Optional
import logging
from psycopg import AsyncConnection as PgConnection
from psycopg.rows import dict_row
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
from app.tools.form_scores import (  # noqa: F401 - re-exported
    FORM_SEASON_WEIGHT,
    FORM_RECENT_WEIGHT,
    FORM_CLUTCH_WEIGHT,
    FORM_MIN_RECENT_BATTER_PA,
    FORM_BATTER_RECENT_GAMES,
    FORM_STARTER_RECENT_GAMES,
    FORM_RELIEVER_RECENT_GAMES,
    _clamp_score,
    _average_scores,
    _plus_metric_score,
    _inverse_metric_score,
    _delta_metric_score,
    _round_metric,
    _format_signed_metric,
    _classify_form_score,
    _combine_form_score,
    _compute_batter_form_score,
    _compute_pitcher_form_score,
    _normalize_inning_half,
    _inning_label,
)
from app.tools.ttl_cache import (  # noqa: F401 - re-exported
    TTLCache,
    _coach_cache,
    get_coach_cache,
    clear_coach_cache,
)
from app.tools.database_query_common import (  # noqa: F401 - re-exported
    _LEAGUE_CONTEXT,
    _DUPLICATE_PLAYER_ID_CANONICAL_MAP,
    _PLAYER_SEASON_REGULAR_LEAGUE,
    _PLAYER_SEASON_KBO1_LEVEL,
    _canonical_player_id_expr,
    _canonical_player_id_value,
)
from app.tools.database_query_player import PlayerStatsQueryMixin
from app.tools.database_query_wpa import WpaAndFormQueryMixin
from app.tools.database_query_team import TeamStatsQueryMixin

logger = logging.getLogger(__name__)

_ADVANCED_BATTING_MIN_PA = 100
_ADVANCED_PITCHING_MIN_IP = 30


# 전역 캐시 인스턴스 (Coach 최적화용)
class DatabaseQueryTool(
    PlayerStatsQueryMixin,
    WpaAndFormQueryMixin,
    TeamStatsQueryMixin,
):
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
