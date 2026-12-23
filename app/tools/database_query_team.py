"""Team leaderboard, standings, rank, and form-table queries for DatabaseQueryTool."""

from __future__ import annotations

from datetime import date
import logging
from typing import Any, Dict, Optional

from psycopg.rows import dict_row

from app.core.game_status import completed_game_status_sql
from app.core.oracle_baseball import is_oracle_baseball_connection
from app.core.placeholder_players import real_player_sql
from app.tools.database_query_common import (
    _PLAYER_SEASON_KBO1_LEVEL,
    _PLAYER_SEASON_REGULAR_LEAGUE,
    _canonical_player_id_expr,
)
from app.tools.team_code_resolver import CANONICAL_CODES

logger = logging.getLogger("app.tools.database_query")


class TeamStatsQueryMixin:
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
