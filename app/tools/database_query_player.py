"""Player career/season/defense/velocity/position queries for DatabaseQueryTool."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from psycopg.rows import dict_row

from app.core.game_status import completed_game_status_sql
from app.core.oracle_baseball import is_oracle_baseball_connection
from app.core.placeholder_players import real_player_sql
from app.tools.database_query_common import (
    _PLAYER_SEASON_KBO1_LEVEL,
    _PLAYER_SEASON_REGULAR_LEAGUE,
    _canonical_player_id_expr,
    _canonical_player_id_value,
)

logger = logging.getLogger("app.tools.database_query")


class PlayerStatsQueryMixin:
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

            # 1. 먼저 선수 조회
            player_query = f"""
                SELECT player_id, name, team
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

            pitcher_name = player["name"]
            result["player_name"] = pitcher_name
            result["team"] = player.get("team")

            # 2. 해당 투수가 선발로 등판한 종료/무승부 경기 조회 (home_pitcher 또는 away_pitcher)
            # game 의 선발 투수 컬럼에는 player_id 가 아니라 선수 이름이 저장된다.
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
                    pitcher_name,
                    pitcher_name,
                    pitcher_name,
                    pitcher_name,
                    year,
                    pitcher_name,
                    pitcher_name,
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
