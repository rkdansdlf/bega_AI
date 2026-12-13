"""
투수 vs 타자 상성 분석 및 승부 예측을 수행하는 모듈입니다.
"""

import logging
from typing import Dict, Any, Literal, Optional, Tuple

from .baseball_query import fetch_baseball_all, fetch_baseball_one

logger = logging.getLogger(__name__)


class PlayerIdentityDataRequiredError(ValueError):
    """Raised when trusted season data cannot identify one player/team pair."""

    def __init__(
        self,
        *,
        role: Literal["pitcher", "batter"],
        name: str,
        year: int,
        missing_fields: Tuple[str, ...],
        reason: str,
    ) -> None:
        self.role = role
        self.name = name
        self.year = year
        self.missing_fields = missing_fields
        self.reason = reason
        super().__init__(reason)

    def to_manual_data_result(self) -> Dict[str, Any]:
        role_label = "투수" if self.role == "pitcher" else "타자"
        reason = (
            f"{self.year}년 {role_label} '{self.name}'의 내부 선수 식별을 "
            f"확정할 수 없습니다: {self.reason}"
        )
        item_details = {
            "player_id": (
                "내부 선수 ID",
                "동일 역할·이름·시즌의 후보 중 정확한 선수를 지정해야 합니다.",
                "player_basic.player_id (단일 내부 선수 ID)",
            ),
            "team_code": (
                "시즌 소속 팀 코드",
                "선수의 해당 시즌 소속 팀을 확인해야 같은 팀 대결 여부를 판정할 수 있습니다.",
                f"player_season_{'pitching' if self.role == 'pitcher' else 'batting'}.team_code (내부 팀 코드)",
            ),
        }
        missing_items = [
            {
                "key": field,
                "label": item_details[field][0],
                "reason": item_details[field][1],
                "expected_format": item_details[field][2],
            }
            for field in self.missing_fields
        ]
        message = (
            "MANUAL_BASEBALL_DATA_REQUIRED: "
            f"{reason} 신뢰된 내부 DB 또는 승인된 내부 동기화 경로에서 "
            f"필요 항목({', '.join(self.missing_fields)})을 확인해 주세요."
        )
        return {
            "error": "MANUAL_BASEBALL_DATA_REQUIRED",
            "message": message,
            "manual_data_required": {
                "scope": "match_predictor.player_identity",
                "code": "MANUAL_BASEBALL_DATA_REQUIRED",
                "blocking": True,
                "role": self.role,
                "player_name": self.name,
                "year": self.year,
                "missing_items": missing_items,
                "operator_message": message,
                "expected_source": "trusted_internal_database_or_approved_internal_sync",
            },
        }


class MatchPredictor:
    def __init__(self, connection: Any):
        self.connection = connection

    async def _get_player_id_and_team(
        self, name: str, year: int, role: Literal["pitcher", "batter"]
    ) -> Optional[Tuple[str, str, str]]:
        """요청한 역할의 선수 이름으로 ID와 팀을 조회합니다."""
        if role == "pitcher":
            query = """
                SELECT DISTINCT pb.player_id, psp.team_code
                FROM player_season_pitching psp
                JOIN player_basic pb ON psp.player_id = pb.player_id
                WHERE pb.name = %s AND psp.season = %s
                LIMIT 2
            """
        else:
            query = """
                SELECT DISTINCT pb.player_id, psb.team_code
                FROM player_season_batting psb
                JOIN player_basic pb ON psb.player_id = pb.player_id
                WHERE pb.name = %s AND psb.season = %s
                LIMIT 2
            """
        rows = await fetch_baseball_all(self.connection, query, (name, year))
        if len(rows) > 1:
            raise PlayerIdentityDataRequiredError(
                role=role,
                name=name,
                year=year,
                missing_fields=("player_id", "team_code"),
                reason="동일 역할·이름·시즌에 여러 선수 또는 팀 후보가 있습니다.",
            )
        if rows:
            row = rows[0]
            if row.get("team_code") is None or row.get("team_code") == "":
                raise PlayerIdentityDataRequiredError(
                    role=role,
                    name=name,
                    year=year,
                    missing_fields=("team_code",),
                    reason="선수의 시즌 소속 팀 코드가 없습니다.",
                )
            return row["player_id"], row["team_code"], role
        return None

    async def _get_recent_form(
        self, player_id: str, role: str, limit: int = 5
    ) -> Dict[str, Any]:
        """최근 N경기 성적을 조회합니다."""
        if role == "batter":
            query = """
                SELECT
                    COUNT(*) as games,
                    SUM(recent.hits) as hits, SUM(recent.at_bats) as ab,
                    SUM(recent.home_runs) as hr, SUM(recent.rbi) as rbi
                FROM (
                    SELECT gbs.hits, gbs.at_bats, gbs.home_runs, gbs.rbi
                    FROM game_batting_stats gbs
                    JOIN game g ON gbs.game_id = g.game_id
                    WHERE gbs.player_id = %s
                    ORDER BY g.game_date DESC NULLS LAST, g.game_id DESC
                    LIMIT %s
                ) recent
            """
        else:
            query = """
                SELECT
                    COUNT(*) as games,
                    SUM(recent.innings_pitched) as ip,
                    SUM(recent.earned_runs) as er,
                    SUM(recent.strikeouts) as k, SUM(recent.wins) as w
                FROM (
                    SELECT gps.innings_pitched, gps.earned_runs,
                           gps.strikeouts, gps.wins
                    FROM game_pitching_stats gps
                    JOIN game g ON gps.game_id = g.game_id
                    WHERE gps.player_id = %s
                    ORDER BY g.game_date DESC NULLS LAST, g.game_id DESC
                    LIMIT %s
                ) recent
            """
        row = await fetch_baseball_one(self.connection, query, (player_id, limit))
        return dict(row) if row else {}

    async def _get_head_to_head(
        self, pitcher_id: str, batter_id: str
    ) -> Dict[str, Any]:
        """투수 vs 타자 상대 전적 조회 (game_events 테이블 활용)"""
        query = """
            SELECT
                COUNT(*) as pa,
                SUM(CASE WHEN result_type = 'hit' THEN 1 ELSE 0 END) as hits,
                SUM(CASE WHEN result_type = 'homerun' THEN 1 ELSE 0 END) as hr,
                SUM(CASE WHEN result_type = 'strikeout' THEN 1 ELSE 0 END) as k,
                SUM(CASE WHEN result_type = 'walk' THEN 1 ELSE 0 END) as bb
            FROM game_events
            WHERE pitcher_id = %s AND batter_id = %s
        """
        row = await fetch_baseball_one(self.connection, query, (pitcher_id, batter_id))
        if row and row["pa"] > 0:
            avg = (
                row["hits"] / (row["pa"] - row["bb"])
                if (row["pa"] - row["bb"]) > 0
                else 0.0
            )
            return {**dict(row), "avg": round(avg, 3)}
        return {"pa": 0, "message": "No record"}

    async def predict(
        self, pitcher_name: str, batter_name: str, year: int = 2024
    ) -> Dict[str, Any]:
        """
        투수와 타자의 승부를 예측합니다.

        Algorithm:
        1. Base Score: 50 (Neutral)
        2. Adjust for Head-to-Head (Weight: High)
        3. Adjust for Recent Form (Weight: Medium)
        4. Adjust for Season Stats (Weight: Low)
        """
        try:
            pitcher_info = await self._get_player_id_and_team(
                pitcher_name, year, "pitcher"
            )
            batter_info = await self._get_player_id_and_team(
                batter_name, year, "batter"
            )

            if not pitcher_info:
                return {"error": f"Pitcher '{pitcher_name}' not found."}
            if not batter_info:
                return {"error": f"Batter '{batter_name}' not found."}

            p_id, p_team, _ = pitcher_info
            b_id, b_team, _ = batter_info

            if p_team == b_team and p_team is not None:
                return {
                    "result": "Same Team",
                    "message": "같은 팀 선수끼리는 대결하지 않습니다.",
                }

            # 1. Stats Lookup
            h2h = await self._get_head_to_head(p_id, b_id)
            p_recent = await self._get_recent_form(p_id, "pitcher")
            b_recent = await self._get_recent_form(b_id, "batter")
        except PlayerIdentityDataRequiredError as e:
            logger.warning(
                "[MatchPredictor] Manual player identity required role=%s year=%s",
                e.role,
                e.year,
            )
            return e.to_manual_data_result()
        except Exception as e:
            logger.error(
                "[MatchPredictor] Baseball query failed (%s)", type(e).__name__
            )
            return {"error": "BASEBALL_QUERY_FAILED: baseball data query failed."}

        # 2. Score Calculation (0-100, >50 means Batter Advantage)
        score = 50.0
        reasons = []

        # H2H Impact
        if h2h.get("pa", 0) >= 3:
            avg = h2h.get("avg", 0.0)
            if avg > 0.350:
                score += 15
                reasons.append(f"상대 전적 강세 (타율 {avg:.3f})")
            elif avg < 0.200:
                score -= 15
                reasons.append(f"상대 전적 약세 (타율 {avg:.3f})")

        # Recent Form Impact
        # Batter
        b_ab = b_recent.get("ab", 0)
        if b_ab and b_ab > 10:
            b_avg = b_recent.get("hits", 0) / b_ab
            if b_avg >= 0.400:
                score += 10
                reasons.append(f"타자 최근 타격감 절정 (타율 {b_avg:.3f})")
            elif b_avg <= 0.150:
                score -= 10
                reasons.append(f"타자 최근 타격감 저조 (타율 {b_avg:.3f})")

        # Pitcher
        p_ip = p_recent.get("ip", 0)
        if p_ip and p_ip > 5:
            p_era = (p_recent.get("er", 0) * 9) / p_ip
            if p_era < 2.00:
                score -= 10
                reasons.append(f"투수 최근 언터쳐블 모드 (ERA {p_era:.2f})")
            elif p_era > 6.00:
                score += 10
                reasons.append(f"투수 최근 난조 (ERA {p_era:.2f})")

        # Result Generation
        prob = min(max(score, 10), 90) / 100.0  # Normalize to 0.1 - 0.9

        winner = batter_name if score > 50 else pitcher_name
        win_prob = prob if score > 50 else (1 - prob)

        return {
            "pitcher": pitcher_name,
            "batter": batter_name,
            "predicted_winner": winner,
            "win_probability": round(win_prob, 2),
            "score": score,
            "reasons": reasons,
            "h2h_summary": h2h,
            "recent_form": {"batter": b_recent, "pitcher": p_recent},
        }
