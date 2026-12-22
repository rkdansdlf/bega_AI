"""Recent-form, WPA, clutch, monthly-trend and matchup queries for DatabaseQueryTool."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from psycopg.rows import dict_row

from app.core import kbo_metrics
from app.core.oracle_baseball import is_oracle_baseball_connection
from app.core.placeholder_players import real_player_sql
from app.tools.database_query_common import (
    _LEAGUE_CONTEXT,
)
from app.tools.form_scores import (
    FORM_BATTER_RECENT_GAMES,
    FORM_RELIEVER_RECENT_GAMES,
    FORM_STARTER_RECENT_GAMES,
    _classify_form_score,
    _compute_batter_form_score,
    _compute_pitcher_form_score,
    _inning_label,
    _normalize_inning_half,
    _round_metric,
)
from app.tools.ttl_cache import (
    _coach_cache,
)

logger = logging.getLogger("app.tools.database_query")


class WpaAndFormQueryMixin:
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
