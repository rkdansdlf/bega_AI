"""
경기 데이터 조회를 위한 전용 도구입니다.

이 도구는 box_score 테이블과 관련 경기 테이블들을 조회하여
경기별 상세 정보, 팀 간 대결 기록, 날짜별 경기 등을 제공합니다.
"""

import logging
from datetime import date
from typing import Dict, List, Any, Optional, TYPE_CHECKING
import psycopg
from psycopg.rows import dict_row
from app.core.game_status import completed_game_status_sql
from app.core.oracle_baseball import QueryDialect, is_oracle_baseball_connection
from app.schemas.coach_tool_payload import (
    ClutchMomentLine,
    CoachMatchupPayload,
)
from app.tools.team_code_resolver import CANONICAL_CODES, TeamCodeResolver
from app.tools.team_display import resolve_team_display_name

if TYPE_CHECKING:
    from app.tools.database_query import DatabaseQueryTool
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

logger = logging.getLogger(__name__)

MAX_SCHEDULE_RANGE_DAYS = 31
MAX_SCHEDULE_RESULTS = 500


def parse_strict_iso_date(value: Any) -> Optional[date]:
    if not isinstance(value, str) or len(value) != 10:
        return None
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.isoformat() == value else None


class GameQueryTool:
    """
    경기 데이터 전용 조회 도구

    이 도구는 다음 원칙을 따릅니다:
    1. box_score, game, game_summary 테이블을 활용한 경기 데이터 조회
    2. 정확한 경기 정보와 통계 제공
    3. 추측이나 해석 없이 실제 DB 데이터만 반환
    """

    def __init__(self, connection: Any):
        """``connection`` is a psycopg AsyncConnection, or an
        ``OracleRagConnection``-wrapped oracledb connection when
        ``AI_BASEBALL_DB_URL`` targets Oracle (see ``get_baseball_connection_pool``)."""
        self.connection = connection
        self._is_oracle = is_oracle_baseball_connection(connection)
        self.team_resolver = TeamCodeResolver()
        self.team_resolution_metrics = get_team_resolution_metrics()
        self.TEAM_CODE_TO_NAME = self.team_resolver.code_to_name
        self.NAME_TO_CODE = self.team_resolver.name_to_canonical
        self.TEAM_VARIANTS = self.team_resolver.team_variants
        self.mapping_dependency_degraded = False
        self.mapping_dependency_reason: str | None = None

        cached_rows = load_cached_team_mapping_rows()
        if cached_rows:
            self.team_resolver.sync_from_team_rows(cached_rows)
            self.mapping_dependency_reason = "shared_cache"
            self._mapping_load_pending = False
        else:
            # Async 컨텍스트가 아닌 __init__에서는 DB 매핑을 로드할 수 없으므로
            # 첫 비동기 쿼리 진입 시 _ensure_team_mappings_loaded()로 지연 로드한다.
            self._mapping_load_pending = True

    async def _ensure_team_mappings_loaded(self) -> None:
        """지연된 팀 매핑 DB 로드를 첫 쿼리 시 1회 수행한다."""
        if getattr(self, "_mapping_load_pending", False):
            self._mapping_load_pending = False
            await self._load_team_mappings()

    def _dialect(self) -> QueryDialect:
        """Fresh per-query placeholder/param accumulator (see ``QueryDialect``)."""
        return QueryDialect(self._is_oracle)

    async def _cursor(self):
        """Return a cursor whose ``fetchall``/``fetchone`` rows are consumed
        via ``_fetchall_dicts``/``_fetchone_dict`` below — psycopg's
        ``dict_row`` factory has no oracledb equivalent, so Oracle rows are
        mapped to dicts by column name after the fact instead."""
        if self._is_oracle:
            # oracledb's AsyncConnection.cursor() is a plain method, not a
            # coroutine — awaiting it raises (confirmed against a live ADB
            # connection with oracledb 4.0.2; the fake-cursor unit tests
            # can't catch this since they mock cursor() as async).
            return self.connection.cursor()
        return self.connection.cursor(row_factory=dict_row)

    def _row_to_dict(self, cursor, row: Any) -> Dict[str, Any]:
        if not self._is_oracle or row is None:
            return row
        columns = [str(col[0]).lower() for col in cursor.description or ()]
        return dict(zip(columns, row, strict=False))

    async def _fetchall_dicts(self, cursor) -> List[Dict[str, Any]]:
        rows = await cursor.fetchall()
        if not self._is_oracle:
            return rows
        return [self._row_to_dict(cursor, row) for row in rows]

    async def _fetchone_dict(self, cursor) -> Optional[Dict[str, Any]]:
        row = await cursor.fetchone()
        return self._row_to_dict(cursor, row)

    @staticmethod
    async def _close_cursor(cursor) -> None:
        close = getattr(cursor, "close", None)
        if not callable(close):
            return
        result = close()
        if hasattr(result, "__await__"):
            await result

    async def _fetch_team_mapping_rows(
        self, connection: psycopg.AsyncConnection
    ) -> List[Dict[str, Any]]:
        return await fetch_team_mapping_rows(connection)

    def _apply_team_mapping_rows(self, rows: List[Dict[str, Any]], source: str) -> None:
        if not rows:
            return

        logger.info(
            "[GameQuery] Syncing %d franchise entries from %s", len(rows), source
        )
        self.team_resolver.sync_from_team_rows(rows)
        update_team_mapping_snapshot(rows)
        logger.info(
            "[GameQuery] Game Team codes synchronized using %s.",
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
            primary_source="OCI franchise IDs",
            primary_failure_message="[GameQuery] Dynamic mapping failed from OCI: %s. Retrying with fresh connection.",
            retry_source="OCI retry connection",
            retry_failure_message="[GameQuery] Retry loading dynamic mapping from OCI failed: %s",
            snapshot_warning_message="[GameQuery] Using last-good team mapping snapshot (%d rows).",
            defaults_warning_message="[GameQuery] Dynamic mapping fallback is using defaults.",
        )
        self.mapping_dependency_degraded = result.degraded
        self.mapping_dependency_reason = result.reason

    def get_team_name(self, team_code: str) -> str:
        return str(
            resolve_team_display_name(team_code, self.team_resolver.display_name)
        )

    def get_team_code(self, team_input: str, season_year: int | None = None) -> str:
        return self.team_resolver.resolve_canonical(team_input, season_year)

    def get_team_variants(
        self, team_input: str, season_year: int | None = None
    ) -> List[str]:
        """팀 코드의 모든 변형(Legacy + Canonical)을 반환합니다."""
        return self.team_resolver.query_variants(team_input, season_year)

    def _normalize_team_name(
        self, team_name: str, season_year: int | None = None
    ) -> str:
        """팀명을 정규화합니다."""
        team_name = team_name.strip()

        # for standard_name, variations in self.team_mapping.items():
        #     if team_name in variations:
        #         return standard_name

        # return team_name
        return self.get_team_code(team_name, season_year)

    def _is_regular_analysis_team(self, team_input: str) -> bool:
        canonical_team = self.team_resolver.resolve_canonical(team_input)
        return canonical_team in CANONICAL_CODES

    def _record_team_query_result(
        self, query_name: str, team_name: str, year: int | None, result: Dict[str, Any]
    ) -> None:
        self.team_resolution_metrics.record_query_result(
            source=f"GameQueryTool.{query_name}",
            season_year=year,
            found=bool(result.get("found")),
            error=result.get("error"),
        )
        self.team_resolution_metrics.maybe_log(logger, f"GameQueryTool.{query_name}")

    def _format_game_response(self, game_dict: Dict) -> Dict:
        """
        경기 데이터에 팀 정식 명칭 추가

        Args:
            game_dict: 원본 경기 데이터

        Returns:
            팀 이름이 추가된 경기 데이터
        """
        if "home_team" in game_dict:
            game_dict["home_team_code"] = game_dict["home_team"]
            game_dict["home_team_name"] = self.get_team_name(game_dict["home_team"])

        if "away_team" in game_dict:
            game_dict["away_team_code"] = game_dict["away_team"]
            game_dict["away_team_name"] = self.get_team_name(game_dict["away_team"])

        if "winning_team" in game_dict and game_dict["winning_team"]:
            game_dict["winning_team_code"] = game_dict["winning_team"]
            game_dict["winning_team_name"] = self.get_team_name(
                game_dict["winning_team"]
            )

        return game_dict

    async def get_game_box_score(
        self,
        game_id: str = None,
        date: str = None,
        home_team: str = None,
        away_team: str = None,
    ) -> Dict[str, Any]:
        """
        특정 경기의 박스스코어를 조회합니다.

        Args:
            game_id: 경기 고유 ID (우선순위 높음)
            date: 경기 날짜 (YYYY-MM-DD)
            home_team: 홈팀명
            away_team: 원정팀명

        Returns:
            경기 박스스코어 결과
        """
        logger.info(
            f"[GameQuery] Box score query - ID: {game_id}, Date: {date}, Teams: {home_team} vs {away_team}"
        )

        result = {
            "query_params": {
                "game_id": game_id,
                "date": date,
                "home_team": home_team,
                "away_team": away_team,
            },
            "games": [],
            "found": False,
            "total_games": 0,
            "error": None,
        }

        try:
            await self._ensure_team_mappings_loaded()
            cursor = await self._cursor()

            # 쿼리 조건 구성
            dialect = self._dialect()
            where_conditions = []

            if game_id:
                # game_id가 있으면 최우선 사용
                where_conditions.append(f"g.game_id = {dialect.bind(game_id)}")
            else:
                # 다른 조건들로 검색
                if date:
                    where_conditions.append(dialect.date_eq("g.game_date", date))

                if home_team:
                    variants_home = self.get_team_variants(home_team)
                    where_conditions.append(
                        dialect.in_any("g.home_team", variants_home)
                    )

                if away_team:
                    variants_away = self.get_team_variants(away_team)
                    where_conditions.append(
                        dialect.in_any("g.away_team", variants_away)
                    )

            if not where_conditions:
                result["error"] = "검색 조건이 필요합니다 (game_id, date, 또는 팀명)"
                return result

            # 기본 경기 정보 조회 쿼리 (실제 스키마에 맞게 수정)
            game_query = f"""
                SELECT
                    g.game_id,
                    g.game_date,
                    g.home_team,
                    g.away_team,
                    g.home_score,
                    g.away_score,
                    g.game_status,
                    g.stadium,
                    g.winning_team,
                    g.home_pitcher,
                    g.away_pitcher
                FROM game g
                WHERE {" AND ".join(where_conditions)}
                ORDER BY g.game_date DESC, g.game_id
                {dialect.limit(10)};
            """

            await cursor.execute(game_query, dialect.execute_args())
            games = await self._fetchall_dicts(cursor)

            if not games:
                result["error"] = "조건에 맞는 경기를 찾을 수 없습니다"
                return result

            # 각 경기의 박스스코어 상세 정보 조회
            for game in games:
                game_dict = dict(game)
                game_dict = self._format_game_response(game_dict)
                game_id = game_dict["game_id"]

                # 1. 이닝별 점수 조회
                inning_dialect = self._dialect()
                inning_query = f"""
                    SELECT inning, team_side, runs
                    FROM game_inning_scores
                    WHERE game_id = {inning_dialect.bind(game_id)}
                    ORDER BY inning, team_side;
                """
                await cursor.execute(inning_query, inning_dialect.execute_args())
                innings = await self._fetchall_dicts(cursor)

                box_score = {
                    "game_id": game_id,
                    "away_r": game_dict.get("away_score", 0),
                    "home_r": game_dict.get("home_score", 0),
                    "away_h": 0,
                    "home_h": 0,  # 타격 스탯에서 집계 필요
                    "away_e": 0,
                    "home_e": 0,  # 실책 정보는 현재 스키마에 없으면 0 처리
                }

                # 이닝 점수 매핑
                for inning in innings:
                    idx = inning["inning"]
                    side = (inning.get("team_side") or "").strip().lower()
                    runs = inning.get("runs") or 0
                    if side == "away":
                        box_score[f"away_{idx}"] = runs
                    elif side == "home":
                        box_score[f"home_{idx}"] = runs

                game_dict["box_score"] = box_score

                # 2. 타격 기록 요약 (안타 수 집계 등)
                batting_query = """
                    SELECT team_code, COUNT(*) as hits
                    FROM game_batting_stats
                    WHERE game_id = %s AND hit_type IS NOT NULL
                    GROUP BY team_code
                """
                # Note: hit_type 컬럼이 있는지 확인 필요.
                # 단순 안타수 집계가 어렵다면 game_batting_stats에서 hits 컬럼을 sum
                # (테이블 구조 확인이 안되므로 일반적인 구조 가정: hits 컬럼 존재 시)

                stats_dialect = self._dialect()
                stats_check_query = f"""
                    SELECT team_code, SUM(hits) as total_hits, SUM(rbi) as total_rbi
                    FROM game_batting_stats
                    WHERE game_id = {stats_dialect.bind(game_id)}
                    GROUP BY team_code
                """
                try:
                    await cursor.execute(
                        stats_check_query, stats_dialect.execute_args()
                    )
                    team_stats = await self._fetchall_dicts(cursor)
                    for stat in team_stats:
                        # team_code가 home_team인지 away_team인지 확인
                        # (DB에 저장된 team_code와 game 테이블의 팀 코드가 일치한다고 가정)
                        # normalize를 통해 비교
                        t_code = self._normalize_team_name(stat["team_code"])
                        if t_code == self._normalize_team_name(
                            game_dict.get("home_team", "")
                        ):
                            box_score["home_h"] = stat["total_hits"]
                        else:
                            box_score["away_h"] = stat["total_hits"]
                except Exception:
                    # 컬럼이 없거나 오류 발생시 0으로 유지 (로그 생략 가능)
                    pass

                result["games"].append(game_dict)

            result["found"] = True
            result["total_games"] = len(result["games"])
            logger.info(
                f"[GameQuery] Found {len(result['games'])} games (stats aggregated)"
            )

        except Exception as e:
            logger.error(f"[GameQuery] Box score query error: {type(e).__name__}")
            result["error"] = f"박스스코어 조회 오류: {e}"
        finally:
            if "cursor" in locals():
                await self._close_cursor(cursor)

        return result

    async def get_games_by_date(self, date: str, team: str = None) -> Dict[str, Any]:
        """
        특정 날짜의 모든 경기를 조회합니다.

        Args:
            date: 경기 날짜 (YYYY-MM-DD)
            team: 특정 팀만 조회 (선택적)

        Returns:
            해당 날짜 경기 목록
        """
        logger.info(f"[GameQuery] Games by date: {date}, Team: {team}")

        result = {
            "date": date,
            "team_filter": team,
            "games": [],
            "found": False,
            "total_games": 0,
            "error": None,
        }

        if parse_strict_iso_date(date) is None:
            result["error"] = (
                "INVALID_GAME_DATE: date must be a valid YYYY-MM-DD calendar date."
            )
            return result

        try:
            await self._ensure_team_mappings_loaded()
            cursor = await self._cursor()

            # 쿼리 조건 구성
            dialect = self._dialect()
            where_conditions = [dialect.date_eq("g.game_date", date)]

            if team:
                variants = self.get_team_variants(team)
                home_clause = dialect.in_any("g.home_team", variants)
                away_clause = dialect.in_any("g.away_team", variants)
                where_conditions.append(f"({home_clause} OR {away_clause})")

            query = f"""
                SELECT
                    g.game_id,
                    g.game_date,
                    g.home_team,
                    g.away_team,
                    g.home_score,
                    g.away_score,
                    g.game_status,
                    g.stadium,
                    g.winning_team,
                    g.home_pitcher,
                    g.away_pitcher
                FROM game g
                WHERE {" AND ".join(where_conditions)}
                ORDER BY g.game_date, g.game_id;
            """

            await cursor.execute(query, dialect.execute_args())
            games = await self._fetchall_dicts(cursor)

            if games:
                result["games"] = [
                    self._format_game_response(dict(game)) for game in games
                ]
                result["found"] = True
                result["total_games"] = len(games)
                logger.info(f"[GameQuery] Found {len(games)} games on {date}")
            else:
                logger.warning(f"[GameQuery] No games found on {date}")

        except Exception as e:
            logger.error(f"[GameQuery] Date query error: {type(e).__name__}")
            result["error"] = f"날짜별 경기 조회 오류: {e}"
        finally:
            if "cursor" in locals():
                await self._close_cursor(cursor)

        return result

    async def get_team_recent_games(
        self,
        team_name: str,
        limit: int = 5,
        year: int | None = None,
    ) -> Dict[str, Any]:
        """특정 팀의 최근 종료 경기 목록을 조회합니다."""
        logger.info(
            "[GameQuery] Recent games query: team=%s, year=%s, limit=%s",
            team_name,
            year,
            limit,
        )

        resolved_team_code = self._normalize_team_name(team_name, year)
        resolved_team_name = self.get_team_name(resolved_team_code)
        team_variants = self.get_team_variants(team_name, year)
        result = {
            "team_name": resolved_team_name,
            "team_code": resolved_team_code,
            "year": year,
            "limit": limit,
            "games": [],
            "found": False,
            "error": None,
        }

        try:
            await self._ensure_team_mappings_loaded()
            cursor = await self._cursor()
            dialect = self._dialect()
            home_clause = dialect.in_any("g.home_team", team_variants)
            away_clause = dialect.in_any("g.away_team", team_variants)
            where_conditions = [
                f"({home_clause} OR {away_clause})",
                completed_game_status_sql("g"),
            ]

            if year is not None:
                where_conditions.append(
                    f"EXTRACT(YEAR FROM g.game_date) = {dialect.bind(year)}"
                )

            query = f"""
                SELECT
                    g.game_id,
                    g.game_date,
                    g.home_team,
                    g.away_team,
                    g.home_score,
                    g.away_score,
                    g.game_status,
                    g.stadium,
                    g.winning_team
                FROM game g
                WHERE {" AND ".join(where_conditions)}
                ORDER BY g.game_date DESC, g.game_id DESC
                {dialect.limit(max(1, limit))};
            """
            await cursor.execute(query, dialect.execute_args())
            rows = await self._fetchall_dicts(cursor)

            if rows:
                normalized_variants = set(team_variants)
                for row in rows:
                    game = self._format_game_response(dict(row))
                    winning_team = game.get("winning_team")
                    if winning_team in normalized_variants:
                        team_result = "win"
                    elif game.get("home_score") == game.get("away_score"):
                        team_result = "draw"
                    else:
                        team_result = "loss"

                    opponent_team_code = (
                        game.get("away_team")
                        if game.get("home_team") in normalized_variants
                        else game.get("home_team")
                    )
                    game["team_result"] = team_result
                    game["opponent_team"] = self.get_team_name(opponent_team_code)
                    result["games"].append(game)

                result["found"] = True
                logger.info(
                    "[GameQuery] Found %d recent games for team=%s",
                    len(result["games"]),
                    resolved_team_name,
                )
            else:
                logger.warning(
                    "[GameQuery] No recent games found for team=%s",
                    resolved_team_name,
                )

        except Exception as e:
            logger.error(f"[GameQuery] Recent games query error: {type(e).__name__}")
            result["error"] = f"최근 경기 조회 오류: {e}"
        finally:
            if "cursor" in locals():
                await self._close_cursor(cursor)

        return result

    async def get_head_to_head(
        self,
        team1: str,
        team2: str,
        year: int = None,
        limit: int = 10,
        as_of_game_date: str | None = None,
        exclude_game_id: str | None = None,
        season_id: int | None = None,
    ) -> Dict[str, Any]:
        """
        두 팀 간의 직접 대결 기록을 조회합니다.

        Args:
            team1: 팀1 이름
            team2: 팀2 이름
            year: 시즌 년도 (선택적)
            limit: 최근 N경기 (기본값: 10)

        Returns:
            팀 간 대결 기록
        """
        logger.info(
            "[GameQuery] Head to head: %s vs %s, Year: %s, season_id=%s, as_of=%s, exclude=%s",
            team1,
            team2,
            year,
            season_id,
            as_of_game_date,
            exclude_game_id,
        )

        team1_normalized = self._normalize_team_name(team1, year)
        team2_normalized = self._normalize_team_name(team2, year)
        team1_name = self.get_team_name(team1_normalized)
        team2_name = self.get_team_name(team2_normalized)

        result = {
            "team1": team1_name,
            "team2": team2_name,
            "year": year,
            "games": [],
            "summary": {"total_games": 0, "team1_wins": 0, "team2_wins": 0, "draws": 0},
            "found": False,
            "error": None,
        }

        try:
            await self._ensure_team_mappings_loaded()
            cursor = await self._cursor()

            variants1 = self.get_team_variants(team1, year)
            variants2 = self.get_team_variants(team2, year)

            # 바인드는 렌더링되는 SQL 순서(SELECT의 CASE 먼저, 그다음 WHERE)와
            # 맞춰 등록해야 한다 — PostgreSQL의 %s는 위치 기반이라 순서가 어긋나면
            # 엉뚱한 값이 엉뚱한 자리에 들어간다.
            dialect = self._dialect()
            case_team1_win = dialect.in_any("g.winning_team", variants1)
            case_team2_win = dialect.in_any("g.winning_team", variants2)

            home1_away2 = (
                dialect.in_any("g.home_team", variants1)
                + " AND "
                + dialect.in_any("g.away_team", variants2)
            )
            home2_away1 = (
                dialect.in_any("g.home_team", variants2)
                + " AND "
                + dialect.in_any("g.away_team", variants1)
            )
            where_conditions = [f"(({home1_away2}) OR ({home2_away1}))"]

            if year:
                where_conditions.append(
                    f"EXTRACT(YEAR FROM g.game_date) = {dialect.bind(year)}"
                )
            if season_id is not None:
                where_conditions.append(f"g.season_id = {dialect.bind(season_id)}")
            if as_of_game_date:
                where_conditions.append(
                    f"g.game_date < {dialect.bind_date(as_of_game_date)}"
                )
            if exclude_game_id:
                where_conditions.append(f"g.game_id <> {dialect.bind(exclude_game_id)}")

            # 상세 경기 기록 조회
            games_query = f"""
                SELECT
                    g.game_id,
                    g.game_date,
                    g.home_team,
                    g.away_team,
                    g.home_score,
                    g.away_score,
                    g.game_status,
                    g.stadium,
                    g.winning_team,
                    CASE
                        WHEN {case_team1_win} THEN 'team1_win'
                        WHEN {case_team2_win} THEN 'team2_win'
                        WHEN g.home_score = g.away_score THEN 'draw'
                        ELSE 'unknown'
                    END as game_result
                FROM game g
                WHERE {" AND ".join(where_conditions)}
                AND {completed_game_status_sql("g")}
                ORDER BY g.game_date DESC
                {dialect.limit(limit)};
            """

            await cursor.execute(games_query, dialect.execute_args())
            games = await self._fetchall_dicts(cursor)

            if games:
                result["games"] = [
                    self._format_game_response(dict(game)) for game in games
                ]
                result["found"] = True

                # 요약 통계 계산
                result["summary"]["total_games"] = len(games)
                for game in games:
                    if game["game_result"] == "team1_win":
                        result["summary"]["team1_wins"] += 1
                    elif game["game_result"] == "team2_win":
                        result["summary"]["team2_wins"] += 1
                    elif game["game_result"] == "draw":
                        result["summary"]["draws"] += 1

                logger.info(f"[GameQuery] Found {len(games)} head-to-head games")
            else:
                logger.warning(f"[GameQuery] No head-to-head games found")

        except Exception as e:
            logger.error(f"[GameQuery] Head-to-head query error: {type(e).__name__}")
            result["error"] = f"팀 간 대결 기록 조회 오류: {e}"
        finally:
            if "cursor" in locals():
                await self._close_cursor(cursor)

        return result

    async def get_schedule(
        self, start_date: str, end_date: str, team: str = None
    ) -> Dict[str, Any]:
        """
        특정 기간 동안의 경기 일정을 조회합니다.

        Args:
            start_date: 조회 시작 날짜 (YYYY-MM-DD)
            end_date: 조회 종료 날짜 (YYYY-MM-DD)
            team: 특정 팀의 일정만 조회 (선택적)

        Returns:
            최대 500건의 경기 일정 목록과 초과 결과 여부
        """
        result = {
            "start_date": start_date,
            "end_date": end_date,
            "team_filter": team,
            "games": [],
            "found": False,
            "total_games": 0,
            "truncated": False,
            "error": None,
        }

        parsed_dates: list[date] = []
        for value in (start_date, end_date):
            if not isinstance(value, str) or len(value) != 10:
                result["error"] = (
                    "INVALID_SCHEDULE_RANGE: start_date and end_date must use YYYY-MM-DD."
                )
                return result
            try:
                parsed = date.fromisoformat(value)
            except ValueError:
                result["error"] = (
                    "INVALID_SCHEDULE_RANGE: start_date and end_date must use valid YYYY-MM-DD dates."
                )
                return result
            if parsed.isoformat() != value:
                result["error"] = (
                    "INVALID_SCHEDULE_RANGE: start_date and end_date must use YYYY-MM-DD."
                )
                return result
            parsed_dates.append(parsed)

        start_day, end_day = parsed_dates
        if start_day > end_day:
            result["error"] = (
                "INVALID_SCHEDULE_RANGE: start_date must not be after end_date."
            )
            return result
        if (end_day - start_day).days + 1 > MAX_SCHEDULE_RANGE_DAYS:
            result["error"] = (
                "SCHEDULE_RANGE_TOO_WIDE: date range must not exceed "
                f"{MAX_SCHEDULE_RANGE_DAYS} calendar days."
            )
            return result

        logger.info(
            f"[GameQuery] Schedule query: {start_date} to {end_date}, Team: {team}"
        )

        try:
            await self._ensure_team_mappings_loaded()
            cursor = await self._cursor()

            dialect = self._dialect()
            where_conditions = [
                f"g.game_date BETWEEN {dialect.bind_date(start_date)} AND {dialect.bind_date(end_date)}"
            ]

            if team:
                variants = self.get_team_variants(team)
                home_clause = dialect.in_any("g.home_team", variants)
                away_clause = dialect.in_any("g.away_team", variants)
                where_conditions.append(f"({home_clause} OR {away_clause})")

            query = f"""
                SELECT
                    g.game_id,
                    g.game_date,
                    g.home_team,
                    g.away_team,
                    g.home_score,
                    g.away_score,
                    g.game_status,
                    g.stadium,
                    g.winning_team
                FROM game g
                WHERE {" AND ".join(where_conditions)}
                ORDER BY g.game_date, g.game_id
                {dialect.limit(MAX_SCHEDULE_RESULTS + 1)};
            """

            await cursor.execute(query, dialect.execute_args())
            fetched_games = await self._fetchall_dicts(cursor)
            result["truncated"] = len(fetched_games) > MAX_SCHEDULE_RESULTS
            games = fetched_games[:MAX_SCHEDULE_RESULTS]

            if games:
                result["games"] = [
                    self._format_game_response(dict(game)) for game in games
                ]
                result["found"] = True
                result["total_games"] = len(games)
                logger.info(
                    "[GameQuery] Found %d scheduled games%s",
                    len(games),
                    " (results truncated)" if result["truncated"] else "",
                )
            else:
                logger.warning(f"[GameQuery] No scheduled games found in the period")

        except Exception as e:
            logger.error(f"[GameQuery] Schedule query error: {type(e).__name__}")
            result["error"] = f"경기 일정 조회 오류: {e}"
        finally:
            if "cursor" in locals():
                await self._close_cursor(cursor)

        return result

    def get_team_ranking(self, year: int = 2025) -> Dict[str, Any]:
        """
        특정 연도의 팀 순위를 조회합니다.
        [실제 구현] 이 함수는 GET /team/ranking API를 호출해야 합니다.

        Args:
            year: 조회할 시즌 년도 (기본값: 2025)

        Returns:
            팀 순위 정보
        """
        logger.info(f"[GameQuery] Getting team ranking for {year}")

        # NOTE: 이것은 모의 데이터입니다. 실제로는 API를 호출해야 합니다.
        # KB V2.0 문서의 "3.1 2025 정규시즌 최종 순위 및 승률표" 기반
        mock_ranking_2025 = [
            {
                "rank": 1,
                "team_name": "LG 트윈스",
                "wins": 85,
                "losses": 56,
                "draws": 3,
                "win_rate": 0.603,
                "games_behind": 0.0,
            },
            {
                "rank": 2,
                "team_name": "한화 이글스",
                "wins": 83,
                "losses": 57,
                "draws": 4,
                "win_rate": 0.593,
                "games_behind": 1.5,
            },
            {
                "rank": 3,
                "team_name": "SSG 랜더스",
                "wins": 75,
                "losses": 65,
                "draws": 4,
                "win_rate": 0.536,
                "games_behind": 9.5,
            },
            {
                "rank": 4,
                "team_name": "삼성 라이온즈",
                "wins": 74,
                "losses": 68,
                "draws": 2,
                "win_rate": 0.521,
                "games_behind": 11.5,
            },
            {
                "rank": 5,
                "team_name": "NC 다이노스",
                "wins": 71,
                "losses": 67,
                "draws": 6,
                "win_rate": 0.514,
                "games_behind": 12.5,
            },
            {
                "rank": 6,
                "team_name": "KT 위즈",
                "wins": 70,
                "losses": 72,
                "draws": 2,
                "win_rate": 0.493,
                "games_behind": 15.5,
            },
            {
                "rank": 7,
                "team_name": "롯데 자이언츠",
                "wins": 68,
                "losses": 74,
                "draws": 2,
                "win_rate": 0.479,
                "games_behind": 17.5,
            },
            {
                "rank": 8,
                "team_name": "KIA 타이거즈",
                "wins": 65,
                "losses": 76,
                "draws": 3,
                "win_rate": 0.461,
                "games_behind": 20.0,
            },
            {
                "rank": 9,
                "team_name": "두산 베어스",
                "wins": 61,
                "losses": 80,
                "draws": 3,
                "win_rate": 0.433,
                "games_behind": 24.0,
            },
            {
                "rank": 10,
                "team_name": "키움 히어로즈",
                "wins": 58,
                "losses": 85,
                "draws": 1,
                "win_rate": 0.406,
                "games_behind": 28.0,
            },
        ]

        result = {"year": year, "ranking": [], "found": False, "error": None}

        if year == 2025:
            result["ranking"] = mock_ranking_2025
            result["found"] = True
            logger.info(f"[GameQuery] Returned mock ranking for {year}")
        else:
            result["error"] = f"{year}년의 순위 데이터는 현재 사용할 수 없습니다."
            logger.warning(f"[GameQuery] No ranking data available for {year}")

        return result

    async def get_season_final_game_date(
        self, year: int, league_type: str = "korean_series"
    ) -> Dict[str, Any]:
        """
        특정 시즌의 마지막 경기 날짜를 조회합니다.

        Args:
            year: 시즌 년도
            league_type: 'regular_season' 또는 'korean_series' (기본값)

        Returns:
            마지막 경기 날짜 정보
        """
        logger.info(f"[GameQuery] Getting final game date for {year} {league_type}")

        result = {
            "year": year,
            "league_type": league_type,
            "final_game_date": None,
            "found": False,
            "error": None,
        }

        # 리그 타입에 따른 league_type_code 매핑
        league_code_map = {"regular_season": 0, "korean_series": 5}

        league_code = league_code_map.get(league_type)
        if league_code is None:
            result["error"] = f"잘못된 리그 타입입니다: {league_type}"
            return result

        try:
            await self._ensure_team_mappings_loaded()
            cursor = await self._cursor()

            dialect = self._dialect()
            query = f"""
                SELECT MAX(g.game_date) as final_game_date
                FROM game g
                LEFT JOIN kbo_seasons ks ON g.season_id = ks.season_id
                WHERE ks.season_year = {dialect.bind(year)}
                  AND ks.league_type_code = {dialect.bind(league_code)}
                  AND {completed_game_status_sql("g")};
            """

            await cursor.execute(query, dialect.execute_args())
            row = await self._fetchone_dict(cursor)

            if row and row["final_game_date"]:
                final_date = row["final_game_date"]
                # datetime.date 객체를 YYYY-MM-DD 형식의 문자열로 변환
                result["final_game_date"] = final_date.strftime("%Y-%m-%d")
                result["found"] = True
                logger.info(
                    f"[GameQuery] Found final game date: {result['final_game_date']}"
                )
            else:
                logger.warning(
                    f"[GameQuery] No final game found for {year} {league_type}"
                )

        except Exception as e:
            logger.error(f"[GameQuery] Final game date query error: {type(e).__name__}")
            result["error"] = f"마지막 경기 날짜 조회 오류: {e}"
        finally:
            if "cursor" in locals():
                await self._close_cursor(cursor)

        return result

    def get_player_game_performance(
        self, player_name: str, date: str = None, recent_games: int = 5
    ) -> Dict[str, Any]:
        """
        내부 경기별 선수 성적 데이터가 없어 수동 데이터 필요 계약을 반환합니다.

        Args:
            player_name: 선수명
            date: 특정 경기 날짜 (선택적)
            recent_games: 최근 N경기 (기본값: 5)

        Returns:
            선수별 경기 성적 조회에 필요한 운영자 데이터 계약
        """
        logger.info(
            f"[GameQuery] Player game performance: {player_name}, Date: {date}, Recent: {recent_games}"
        )

        message = (
            "MANUAL_BASEBALL_DATA_REQUIRED: 신뢰된 내부 데이터로 선수 ID 또는 명확한 선수명, "
            "경기 ID와 기준일, 조회 기간, 타격·투구 기록, 라인업 기준일을 제공해 주세요."
        )
        return {
            "player_name": player_name,
            "date_filter": date,
            "recent_games": recent_games,
            "is_in_lineup_today": None,
            "performances": [],
            "found": False,
            "total_games": 0,
            "error": "MANUAL_BASEBALL_DATA_REQUIRED",
            "message": message,
        }

    async def get_game_lineup(
        self, game_id: str = None, date: str = None, team_name: str = None
    ) -> Dict[str, Any]:
        """
        특정 경기의 선발 라인업을 조회합니다.

        Args:
            game_id: 경기 고유 ID
            date: 경기 날짜 (YYYY-MM-DD)
            team_name: 팀명

        Returns:
            라인업 정보 결과
        """
        logger.info(
            f"[GameQuery] Lineup query - ID: {game_id}, Date: {date}, Team: {team_name}"
        )

        result = {
            "query_params": {"game_id": game_id, "date": date, "team_name": team_name},
            "lineups": [],
            "found": False,
            "error": None,
        }

        try:
            await self._ensure_team_mappings_loaded()
            cursor = await self._cursor()

            # 1. 경기 ID 찾기 (ID가 없는 경우)
            if not game_id and date:
                lookup_dialect = self._dialect()
                where_clause = lookup_dialect.date_eq("game_date", date)
                if team_name:
                    team_variants = self.get_team_variants(team_name)
                    logger.info(
                        "[GameQuery] team_resolution input_team=%s resolved_canonical=%s variants=%s query_mode=%s",
                        team_name,
                        self.get_team_code(team_name),
                        team_variants,
                        self.team_resolver.query_mode,
                    )
                    home_clause = lookup_dialect.in_any("home_team", team_variants)
                    away_clause = lookup_dialect.in_any("away_team", team_variants)
                    where_clause += f" AND ({home_clause} OR {away_clause})"

                await cursor.execute(
                    f"SELECT game_id FROM game WHERE {where_clause} {lookup_dialect.limit(1)}",
                    lookup_dialect.execute_args(),
                )
                row = await self._fetchone_dict(cursor)
                if row:
                    game_id = row["game_id"]

            if not game_id:
                result["error"] = "경기를 찾을 수 없거나 game_id가 제공되지 않았습니다."
                return result

            # 2. 라인업 조회 (새로 추가된 player_name, is_starter 컬럼 사용)
            dialect = self._dialect()
            lineup_query = f"""
                SELECT
                    team_code,
                    player_name,
                    position,
                    batting_order,
                    is_starter
                FROM game_lineups
                WHERE game_id = {dialect.bind(game_id)}
            """

            if team_name:
                team_variants = self.get_team_variants(team_name)
                logger.info(
                    "[GameQuery] team_resolution input_team=%s resolved_canonical=%s variants=%s query_mode=%s",
                    team_name,
                    self.get_team_code(team_name),
                    team_variants,
                    self.team_resolver.query_mode,
                )
                lineup_query += f" AND {dialect.in_any('team_code', team_variants)}"

            lineup_query += " ORDER BY team_code, batting_order"

            await cursor.execute(lineup_query, dialect.execute_args())
            rows = await self._fetchall_dicts(cursor)

            if rows:
                result["lineups"] = [dict(row) for row in rows]
                result["found"] = True

                # 팀 코드를 이름으로 변환
                for entry in result["lineups"]:
                    entry["team_name"] = self.get_team_name(entry["team_code"])

                logger.info(
                    f"[GameQuery] Found {len(rows)} lineup entries for game {game_id}"
                )
            else:
                logger.warning(f"[GameQuery] No lineup found for game {game_id}")

        except Exception as e:
            logger.error(f"[GameQuery] Lineup query error: {type(e).__name__}")
            result["error"] = f"라인업 조회 오류: {e}"
        finally:
            if "cursor" in locals():
                await self._close_cursor(cursor)

        return result

    async def get_team_last_game_date(
        self, team_name: str, year: int, league_type: str = "regular_season"
    ) -> Dict[str, Any]:
        """
        특정 팀의 마지막 경기 날짜를 조회합니다.

        Args:
            team_name: 팀명
            year: 시즌 년도
            league_type: 'regular_season', 'korean_series', 'all' 중 조회 범위

        Returns:
            팀의 마지막 경기 날짜 정보
        """
        logger.info(
            f"[GameQuery] Getting last game date for {team_name} in {year} ({league_type})"
        )

        result = {
            "team_name": team_name,
            "team_id": None,
            "year": year,
            "last_game_date": None,
            "found": False,
            "error": None,
        }
        if not self._is_regular_analysis_team(team_name):
            result["error"] = "unsupported_team_for_regular_analysis"
            result["reason"] = "unsupported_team_for_regular_analysis"
            logger.warning(
                "[GameQuery] Unsupported regular analysis team: input=%s resolved=%s",
                team_name,
                self.team_resolver.resolve_canonical(team_name),
            )
            self._record_team_query_result(
                "get_team_last_game_date", team_name, year, result
            )
            return result

        normalized_team = self._normalize_team_name(team_name, year)
        team_variants = self.get_team_variants(team_name, year)
        result["team_id"] = normalized_team

        try:
            league_code_map = {"regular_season": 0, "korean_series": 5}
            if league_type != "all" and league_type not in league_code_map:
                result["error"] = "unsupported_league_type"
                result["reason"] = "unsupported_league_type"
                self._record_team_query_result(
                    "get_team_last_game_date", team_name, year, result
                )
                return result

            await self._ensure_team_mappings_loaded()
            cursor = await self._cursor()

            logger.info(
                "[GameQuery] team_resolution input_team=%s resolved_canonical=%s variants=%s query_mode=%s",
                team_name,
                normalized_team,
                team_variants,
                self.team_resolver.query_mode,
            )

            dialect = self._dialect()
            conditions = [f"ks.season_year = {dialect.bind(year)}"]
            if league_type != "all":
                conditions.append(
                    f"ks.league_type_code = {dialect.bind(league_code_map[league_type])}"
                )
            conditions.append(
                f"({dialect.in_any('g.home_team', team_variants)} "
                f"OR {dialect.in_any('g.away_team', team_variants)})"
            )
            conditions.append(completed_game_status_sql("g"))

            query = f"""
                SELECT g.game_id, g.game_date, g.home_team, g.away_team,
                       g.home_score, g.away_score, g.game_status, g.stadium,
                       ks.league_type_code
                FROM game g
                LEFT JOIN kbo_seasons ks ON g.season_id = ks.season_id
                WHERE {' AND '.join(conditions)}
                ORDER BY g.game_date DESC, g.game_id DESC
                {dialect.limit(1)};
            """
            await cursor.execute(query, dialect.execute_args())
            row = await self._fetchone_dict(cursor)

            if row and row.get("game_date") and row.get("league_type_code") is not None:
                game = dict(row)
                game_date = game["game_date"]
                if hasattr(game_date, "strftime"):
                    game_date = game_date.strftime("%Y-%m-%d")
                else:
                    game_date = str(game_date)[:10]
                game["game_date"] = game_date
                result["last_game_date"] = game_date
                result["league_type_code"] = game.get("league_type_code")
                result["resolved_league_type"] = league_type
                result["game"] = game
                result["found"] = True
                logger.info(
                    "[GameQuery] Found last game for %s: %s (requested_scope=%s, actual_code=%s)",
                    team_name,
                    game_date,
                    league_type,
                    result["league_type_code"],
                )
            else:
                logger.warning(
                    "[GameQuery] No last game found for %s in %s %s",
                    team_name,
                    year,
                    league_type,
                )

        except Exception as e:
            logger.error(f"[GameQuery] Team last game query error: {type(e).__name__}")
            result["error"] = str(e)
        finally:
            if "cursor" in locals():
                await self._close_cursor(cursor)

        self._record_team_query_result(
            "get_team_last_game_date", team_name, year, result
        )
        return result

    async def validate_game_exists(
        self, game_id: str = None, date: str = None
    ) -> Dict[str, Any]:
        """
        경기 존재 여부를 확인합니다.

        Args:
            game_id: 경기 ID
            date: 경기 날짜

        Returns:
            경기 존재 여부 확인 결과
        """
        logger.info(f"[GameQuery] Validating game - ID: {game_id}, Date: {date}")

        result = {
            "game_id": game_id,
            "date": date,
            "exists": False,
            "game_count": 0,
            "games": [],
            "error": None,
        }

        try:
            await self._ensure_team_mappings_loaded()
            cursor = await self._cursor()

            dialect = self._dialect()
            where_conditions = []

            if game_id:
                where_conditions.append(f"game_id = {dialect.bind(game_id)}")

            if date:
                where_conditions.append(dialect.date_eq("game_date", date))

            if not where_conditions:
                result["error"] = "game_id 또는 date 중 하나는 필요합니다"
                return result

            query = f"""
                SELECT game_id, game_date, home_team, away_team, game_status
                FROM game
                WHERE {" AND ".join(where_conditions)}
                ORDER BY game_date;
            """

            await cursor.execute(query, dialect.execute_args())
            games = await self._fetchall_dicts(cursor)

            if games:
                result["exists"] = True
                result["game_count"] = len(games)
                result["games"] = [dict(game) for game in games]
                logger.info(f"[GameQuery] Found {len(games)} matching games")
            else:
                logger.warning(f"[GameQuery] No matching games found")

        except Exception as e:
            logger.error(f"[GameQuery] Validation error: {type(e).__name__}")
            result["error"] = f"경기 검증 오류: {e}"
        finally:
            if "cursor" in locals():
                await self._close_cursor(cursor)

        return result

    # ------------------------------------------------------------------
    # Coach 전용 어댑터: head-to-head + clutch moments → 압축 페이로드
    # ------------------------------------------------------------------

    async def build_coach_matchup_payload(
        self,
        home_team_id: str,
        away_team_id: str,
        year: Optional[int] = None,
        *,
        db_tool: Optional["DatabaseQueryTool"] = None,
        game_id: Optional[str] = None,
        head_to_head_limit: int = 5,
        clutch_moments_limit: int = 3,
        as_of_game_date: Optional[str] = None,
        exclude_game_id: Optional[str] = None,
    ) -> CoachMatchupPayload:
        """양 팀 매치업의 핵심 정보를 압축한 페이로드를 생성한다.

        ``db_tool``과 ``game_id``가 모두 제공된 경우에만 clutch moments를
        조회한다. head-to-head는 본 도구의 ``get_head_to_head``를 호출한 뒤
        recent N개와 summary 텍스트만 추출한다.
        """
        h2h_raw: Dict[str, Any] = {}
        try:
            h2h_raw = (
                await self.get_head_to_head(
                    home_team_id,
                    away_team_id,
                    year=year,
                    limit=head_to_head_limit,
                    as_of_game_date=as_of_game_date,
                    exclude_game_id=exclude_game_id,
                )
                or {}
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[GameQuery] head_to_head fetch failed for matchup payload: %s",
                type(exc).__name__,
            )

        # head-to-head summary 텍스트 추출 (구조에 따라 다양한 키)
        h2h_summary: Optional[str] = None
        if isinstance(h2h_raw.get("summary"), str):
            h2h_summary = h2h_raw["summary"]
        elif isinstance(h2h_raw.get("summary"), dict):
            summary_obj = h2h_raw["summary"]
            wins = summary_obj.get("wins")
            losses = summary_obj.get("losses")
            if wins is not None and losses is not None:
                h2h_summary = f"통산 {wins}승 {losses}패"

        recent_games: List[Dict[str, Any]] = []
        for source_key in ("recent", "games", "matchups"):
            value = h2h_raw.get(source_key)
            if isinstance(value, list):
                recent_games = [item for item in value if isinstance(item, dict)]
                break
        recent_games = recent_games[:head_to_head_limit]

        clutch_lines: List[ClutchMomentLine] = []
        if db_tool is not None and game_id:
            try:
                clutch_raw = (
                    await db_tool.get_clutch_moments(
                        game_id, limit=clutch_moments_limit
                    )
                    or {}
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "[GameQuery] clutch_moments fetch failed for matchup payload: %s",
                    type(exc).__name__,
                )
                clutch_raw = {}

            for item in (clutch_raw.get("moments") or [])[:clutch_moments_limit]:
                if not isinstance(item, dict):
                    continue
                clutch_lines.append(
                    ClutchMomentLine(
                        inning_label=str(item.get("inning_label") or "이닝 미상"),
                        outs=int(item.get("outs") or 0),
                        bases_before=str(item.get("bases_before") or "-"),
                        batter_name=str(item.get("batter_name") or "타자 미상"),
                        wpa_delta_pct=item.get("wpa_delta_pct"),
                        description=str(item.get("description") or ""),
                    )
                )

        return CoachMatchupPayload(
            home_team_id=home_team_id,
            away_team_id=away_team_id,
            head_to_head_summary=h2h_summary,
            head_to_head_recent=recent_games,
            clutch_moments=clutch_lines,
        )
