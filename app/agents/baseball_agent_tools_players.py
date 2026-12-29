"""Player stats, comparison, leaderboard, and advanced metrics tool mixin extracted from `baseball_agent_tools.py`."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from .tool_caller import ToolResult

logger = logging.getLogger("app.agents.baseball_agent")


def _agent_module():
    from . import baseball_agent as _ba

    return _ba


class BaseballAgentPlayerToolsMixin:
    async def _tool_get_player_stats(
        self, player_name: str, year: int, position: str = "both"
    ) -> ToolResult:
        """선수 개별 통계 조회 도구"""
        try:
            result = await self.db_query_tool.get_player_season_stats(
                player_name, year, position
            )

            if result["error"] == "MANUAL_BASEBALL_DATA_REQUIRED":
                return ToolResult(
                    success=False,
                    data=result,
                    message=result.get("message")
                    or "MANUAL_BASEBALL_DATA_REQUIRED: 내부 선수 식별 자료가 필요합니다.",
                )

            if result["error"]:
                return ToolResult(
                    success=False,
                    data=result,
                    message=f"DB 조회 오류: {result['error']}",
                )

            manual_result = self._manual_current_season_data_result(
                result,
                year,
                f"선수 {player_name}의 {position} 시즌 기록",
                "선수 ID/이름, 소속 팀, 요청 포지션별 시즌 기록과 지표",
            )
            if manual_result is not None:
                return manual_result

            if not result["found"]:
                return ToolResult(
                    success=True,
                    data=result,
                    message=f"{year}년 '{player_name}' 선수의 기록을 찾을 수 없습니다. 선수명 확인이나 다른 연도를 시도해보세요.",
                )

            return ToolResult(
                success=True,
                data=result,
                message=f"{year}년 {player_name} 선수 통계를 성공적으로 조회했습니다.",
            )

        except Exception as e:
            logger.error("Player stats tool error: error_type=%s", type(e).__name__)
            return ToolResult(
                success=False, data={}, message=f"도구 실행 중 오류 발생: {e}"
            )

    async def _tool_get_career_stats(
        self, player_name: str, position: str = "both"
    ) -> ToolResult:
        """선수 통산 통계 조회 도구"""
        try:
            result = await self.db_query_tool.get_player_career_stats(
                player_name, position
            )

            if result.get("error") == "MANUAL_BASEBALL_DATA_REQUIRED":
                return ToolResult(
                    success=False,
                    data=result,
                    message=result.get("message")
                    or "MANUAL_BASEBALL_DATA_REQUIRED: 내부 선수 식별 자료가 필요합니다.",
                )

            if result["error"]:
                return ToolResult(
                    success=False,
                    data=result,
                    message=f"DB 조회 오류: {result['error']}",
                )

            if not result["found"]:
                return ToolResult(
                    success=True,
                    data=result,
                    message=f"'{player_name}' 선수의 통산 기록을 찾을 수 없습니다. 선수명을 확인해주세요.",
                )

            return ToolResult(
                success=True,
                data=result,
                message=f"{player_name} 선수 통산 통계를 성공적으로 조회했습니다.",
            )

        except Exception as e:
            logger.error("Career stats tool error: error_type=%s", type(e).__name__)
            return ToolResult(
                success=False, data={}, message=f"도구 실행 중 오류 발생: {e}"
            )

    def _normalize_leaderboard_position(self, position: str) -> str | None:
        normalized = (position or "").strip().lower()
        if normalized in {"batting", "batter", "hitter", "타자"}:
            return "batting"
        if normalized in {"pitching", "pitcher", "투수"}:
            return "pitching"
        return None

    def _manual_current_season_data_result(
        self,
        data: Dict[str, Any],
        year: int,
        required_data: str,
        required_fields: str,
    ) -> Optional[ToolResult]:
        if (
            year != _agent_module().kst_today().year
            or data.get("season_data_available") is not False
        ):
            return None

        message = (
            f"MANUAL_BASEBALL_DATA_REQUIRED: {year}년 {required_data}를 내부 DB에서 "
            f"확인할 수 없습니다. 필요 항목: {required_fields}. "
            "신뢰된 내부 DB 또는 승인된 내부 동기화 경로로 자료를 제공해 주세요."
        )
        result_data = dict(data)
        result_data["error"] = "MANUAL_BASEBALL_DATA_REQUIRED"
        result_data["message"] = message
        result_data["manual_data_required"] = {
            "year": year,
            "required_data": required_data,
            "required_fields": required_fields,
            "expected_source": "trusted_internal_database_or_approved_internal_sync",
        }
        return ToolResult(success=False, data=result_data, message=message)

    async def _tool_get_leaderboard(
        self,
        stat_name: str,
        year: int,
        position: str,
        team_filter: str = None,
        limit: int = 10,
    ) -> ToolResult:
        """리더보드 조회 도구"""
        try:
            if (
                not isinstance(limit, int)
                or isinstance(limit, bool)
                or not _agent_module()._LEADERBOARD_LIMIT_MIN
                <= limit
                <= _agent_module()._LEADERBOARD_LIMIT_MAX
            ):
                return ToolResult(
                    success=False,
                    data={
                        "error": "INVALID_LEADERBOARD_LIMIT",
                        "minimum": _agent_module()._LEADERBOARD_LIMIT_MIN,
                        "maximum": _agent_module()._LEADERBOARD_LIMIT_MAX,
                    },
                    message=(
                        "도구 가드레일: 리더보드 조회 limit은 "
                        f"{_agent_module()._LEADERBOARD_LIMIT_MIN}~{_agent_module()._LEADERBOARD_LIMIT_MAX} 사이의 "
                        "정수여야 합니다."
                    ),
                )

            normalized_position = self._normalize_leaderboard_position(position)
            if not normalized_position:
                result = {
                    "stat_name": stat_name,
                    "year": year,
                    "position": position,
                    "team_filter": team_filter,
                    "leaderboard": [],
                    "found": False,
                    "total_qualified_players": 0,
                    "error": "get_leaderboard position은 batting 또는 pitching만 허용됩니다.",
                }
                return ToolResult(
                    success=False,
                    data=result,
                    message="도구 가드레일: get_leaderboard position은 batting 또는 pitching만 허용됩니다.",
                )

            normalized_stat = "".join(
                character for character in str(stat_name).lower() if character.isalnum()
            )
            if normalized_position == "batting" and normalized_stat in {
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
                result = {
                    "stat_name": stat_name,
                    "year": year,
                    "position": normalized_position,
                    "team_filter": team_filter,
                    "leaderboard": [],
                    "found": False,
                    "total_qualified_players": 0,
                    "error": "MANUAL_BASEBALL_DATA_REQUIRED",
                    "message": message,
                    "manual_data_required": {
                        "year": year,
                        "required_data": "득점권 타율 리더보드",
                        "required_fields": "선수 ID/이름, 시즌·리그 범위, 득점권 타수와 안타",
                        "expected_source": "trusted_internal_database_or_approved_internal_sync",
                    },
                }
                return ToolResult(success=False, data=result, message=message)

            result = await self.db_query_tool.get_team_leaderboard(
                stat_name, year, normalized_position, team_filter, limit
            )

            if result["error"]:
                return ToolResult(
                    success=False,
                    data=result,
                    message=f"DB 조회 오류: {result['error']}",
                )

            if not result["found"] or not result["leaderboard"]:
                manual_result = self._manual_current_season_data_result(
                    result,
                    year,
                    f"정규시즌 {normalized_position} {stat_name} 리더보드",
                    "선수 ID/이름, 소속 팀, 요청 지표 값, 지표 자격 기준 기록",
                )
                if manual_result is not None:
                    return manual_result
                return ToolResult(
                    success=True,
                    data=result,
                    message=f"{year}년 {stat_name} {normalized_position} 리더보드 데이터를 찾을 수 없습니다.",
                )

            is_team_home_win_rate = any(
                isinstance(entry, dict)
                and isinstance(entry.get("details"), dict)
                and entry["details"].get("type") == "team_home_win_rate"
                for entry in result["leaderboard"]
            )
            if is_team_home_win_rate:
                qualified_count = result.get("total_qualified_players")
                if not isinstance(qualified_count, int):
                    qualified_count = len(result["leaderboard"])
                count_label = f"총 {qualified_count}개 팀"
            else:
                count_label = f"총 {len(result['leaderboard'])}명"

            return ToolResult(
                success=True,
                data=result,
                message=f"{year}년 {stat_name} {normalized_position} 리더보드를 성공적으로 조회했습니다 ({count_label}).",
            )

        except Exception as e:
            logger.error("Leaderboard tool error: error_type=%s", type(e).__name__)
            return ToolResult(
                success=False, data={}, message=f"도구 실행 중 오류 발생: {e}"
            )

    async def _tool_validate_player(
        self, player_name: str, year: int = None
    ) -> ToolResult:
        """선수 존재 여부 확인 도구"""
        try:
            if year is None:
                year = _agent_module().kst_today().year
            result = await self.db_query_tool.validate_player_exists(player_name, year)

            if result["error"]:
                return ToolResult(
                    success=False,
                    data=result,
                    message=f"DB 조회 오류: {result['error']}",
                )

            return ToolResult(
                success=True,
                data=result,
                message=(
                    f"선수 검색 완료: {len(result['found_players'])}명의 유사한 선수를 찾았습니다."
                    if result["exists"]
                    else "해당 선수를 찾을 수 없습니다."
                ),
            )

        except Exception as e:
            logger.error(
                "Player validation tool error: error_type=%s", type(e).__name__
            )
            return ToolResult(
                success=False, data={}, message=f"도구 실행 중 오류 발생: {e}"
            )

    async def _tool_get_defensive_stats(
        self, player_name: str, year: int = None
    ) -> ToolResult:
        """선수 수비 통계 조회 도구"""
        try:
            result = await self.db_query_tool.get_player_defensive_stats(
                player_name, year
            )

            if result["error"]:
                return ToolResult(
                    success=False,
                    data=result,
                    message=f"수비 통계 조회 오류: {result['error']}",
                )

            if not result["found"]:
                return ToolResult(
                    success=True,
                    data=result,
                    message=result["message"],  # 데이터베이스에 없다는 메시지
                )

            return ToolResult(
                success=True,
                data=result,
                message=f"{player_name} 선수 수비 통계를 성공적으로 조회했습니다.",
            )

        except Exception as e:
            logger.error("Defensive stats tool error: error_type=%s", type(e).__name__)
            return ToolResult(
                success=False, data={}, message=f"도구 실행 중 오류 발생: {e}"
            )

    async def _tool_get_velocity_data(
        self, player_name: str, year: int = None
    ) -> ToolResult:
        """투수 구속 데이터 조회 도구"""
        try:
            result = await self.db_query_tool.get_pitcher_velocity_data(
                player_name, year
            )

            if result["error"]:
                return ToolResult(
                    success=False,
                    data=result,
                    message=f"구속 데이터 조회 오류: {result['error']}",
                )

            if not result["found"]:
                return ToolResult(
                    success=True,
                    data=result,
                    message=result["message"],  # 데이터베이스에 없다는 메시지
                )

            return ToolResult(
                success=True,
                data=result,
                message=f"{player_name} 선수 구속 데이터를 성공적으로 조회했습니다.",
            )

        except Exception as e:
            logger.error("Velocity data tool error: error_type=%s", type(e).__name__)
            return ToolResult(
                success=False, data={}, message=f"도구 실행 중 오류 발생: {e}"
            )

    async def _tool_get_advanced_stats(
        self, player_name: str, year: int, position: str = "both"
    ) -> ToolResult:
        """고급 통계 조회 도구"""
        try:
            result = await self.db_query_tool.get_advanced_stats(
                player_name, year, position
            )

            if result.get("error") == "MANUAL_BASEBALL_DATA_REQUIRED":
                return ToolResult(
                    success=False,
                    data=result,
                    message=result.get("message")
                    or "MANUAL_BASEBALL_DATA_REQUIRED: 내부 선수 식별 자료가 필요합니다.",
                )

            if result.get("error"):
                return ToolResult(
                    success=False,
                    data=result,
                    message=f"고급 통계 조회 중 오류 발생: {result['error']}",
                )

            manual_result = self._manual_current_season_data_result(
                result,
                year,
                f"선수 {player_name}의 {position} 고급 시즌 지표",
                "player_id, player_name, team_code, 요청 포지션의 시즌 지표와 표본 기록",
            )
            if manual_result is not None:
                return manual_result

            if not result["found"]:
                return ToolResult(
                    success=True,
                    data=result,
                    message=f"{year}년에 '{player_name}' 선수의 고급 통계 데이터를 찾을 수 없습니다.",
                )

            return ToolResult(
                success=True,
                data=result,
                message=f"{year}년 {player_name} 선수의 고급 통계(ERA+, OPS+, FIP 등)를 성공적으로 조회했습니다.",
            )

        except Exception as e:
            logger.error("Advanced stats tool error: error_type=%s", type(e).__name__)
            return ToolResult(
                success=False, data={}, message=f"고급 통계 도구 실행 중 오류 발생: {e}"
            )

    async def _tool_get_player_position_average_comparison(
        self,
        player_name: str,
        year: int,
        min_plate_appearances: int = 100,
    ) -> ToolResult:
        """같은 포지션 평균 대비 선수 기록 비교 도구"""
        try:
            result = await self.db_query_tool.get_player_position_average_comparison(
                player_name,
                year,
                min_plate_appearances=min_plate_appearances,
            )
            manual_result = self._manual_current_season_data_result(
                result,
                year,
                f"선수 {player_name}의 같은 포지션 시즌 비교",
                "player_id, player_name, team_code, 주 포지션, 시즌 타격 기록과 표본 기준",
            )
            if manual_result is not None:
                return manual_result

            if result.get("error") == "MANUAL_BASEBALL_DATA_REQUIRED":
                return ToolResult(
                    success=False,
                    data=result,
                    message=result.get("message")
                    or "MANUAL_BASEBALL_DATA_REQUIRED: 내부 선수 식별 자료가 필요합니다.",
                )

            if result.get("error"):
                return ToolResult(
                    success=False,
                    data=result,
                    message=f"포지션 평균 비교 조회 오류: {result['error']}",
                )
            if not result.get("found"):
                return ToolResult(
                    success=True,
                    data=result,
                    message=f"{year}년 {player_name} 포지션 평균 비교 데이터를 찾을 수 없습니다.",
                )
            return ToolResult(
                success=True,
                data=result,
                message=f"{year}년 {player_name}의 같은 포지션 평균 비교를 조회했습니다.",
            )
        except Exception as e:
            logger.error(
                "Player position average comparison tool error: error_type=%s",
                type(e).__name__,
            )
            return ToolResult(
                success=False, data={}, message=f"도구 실행 중 오류 발생: {e}"
            )

    async def _tool_get_head_to_head(
        self, team1: str, team2: str, year: int = None, limit: int = 10
    ) -> ToolResult:
        """팀 간 직접 대결 조회 도구"""
        try:
            result = await self.game_query_tool.get_head_to_head(
                team1, team2, year, limit
            )

            if result["error"]:
                return ToolResult(
                    success=False,
                    data=result,
                    message=f"팀 간 대결 기록 조회 오류: {result['error']}",
                )

            if not result["found"]:
                return ToolResult(
                    success=True,
                    data=result,
                    message=f"{team1} vs {team2} 맞대결 기록을 찾을 수 없습니다."
                    + (f" ({year}년)" if year else ""),
                )

            summary = result["summary"]
            return ToolResult(
                success=True,
                data=result,
                message=f"{team1} vs {team2} 맞대결: {summary['total_games']}경기 (승부: {summary['team1_wins']}-{summary['team2_wins']})",
            )

        except Exception as e:
            logger.error("Head to head tool error: error_type=%s", type(e).__name__)
            return ToolResult(
                success=False, data={}, message=f"도구 실행 중 오류 발생: {e}"
            )

    def _tool_get_player_game_performance(
        self, player_name: str, date: str = None, recent_games: int = 5
    ) -> ToolResult:
        """선수 경기 성적 조회 도구"""
        try:
            result = self.game_query_tool.get_player_game_performance(
                player_name, date, recent_games
            )

            if result["error"]:
                return ToolResult(
                    success=False,
                    data=result,
                    message=result.get("message")
                    or f"선수 경기 성적 조회 오류: {result['error']}",
                )

            if not result["found"]:
                return ToolResult(
                    success=True,
                    data=result,
                    message=result.get(
                        "message", f"{player_name} 선수의 경기 성적을 찾을 수 없습니다."
                    ),
                )

            return ToolResult(
                success=True,
                data=result,
                message=f"{player_name} 선수의 {result['total_games']}경기 성적을 성공적으로 조회했습니다.",
            )

        except Exception as e:
            logger.error(
                "Player game performance tool error: error_type=%s", type(e).__name__
            )
            return ToolResult(
                success=False, data={}, message=f"도구 실행 중 오류 발생: {e}"
            )

    async def _tool_compare_players(
        self,
        player1: str,
        player2: str,
        comparison_type: str = "career",
        year: int = None,
        position: str = "both",
    ) -> ToolResult:
        """선수 비교 도구"""
        try:
            logger.info(
                f"[BaseballAgent] Comparing players: {player1} vs {player2} ({comparison_type})"
            )

            # 두 선수의 통계를 모두 조회
            if comparison_type == "season" and year:
                # 특정 시즌 비교
                player1_result = await self.db_query_tool.get_player_season_stats(
                    player1, year, position
                )
                player2_result = await self.db_query_tool.get_player_season_stats(
                    player2, year, position
                )
                comparison_label = f"{year}년 시즌"
            else:
                # 통산 비교
                player1_result = await self.db_query_tool.get_player_career_stats(
                    player1, position
                )
                player2_result = await self.db_query_tool.get_player_career_stats(
                    player2, position
                )
                comparison_label = "통산"

            # 오류 처리
            manual_identity_result = next(
                (
                    player_result
                    for player_result in (player1_result, player2_result)
                    if player_result.get("error") == "MANUAL_BASEBALL_DATA_REQUIRED"
                ),
                None,
            )
            if manual_identity_result is not None:
                comparison_error = {
                    "error": "MANUAL_BASEBALL_DATA_REQUIRED",
                    "player1_result": player1_result,
                    "player2_result": player2_result,
                }
                for contract_field in (
                    "message",
                    "manual_data_required",
                    "identity_candidates",
                ):
                    if contract_field in manual_identity_result:
                        comparison_error[contract_field] = manual_identity_result[
                            contract_field
                        ]
                return ToolResult(
                    success=False,
                    data=comparison_error,
                    message=manual_identity_result.get("message")
                    or "MANUAL_BASEBALL_DATA_REQUIRED: 선수 식별 자료가 필요합니다.",
                )

            if player1_result.get("error") or player2_result.get("error"):
                return ToolResult(
                    success=False,
                    data={
                        "player1_result": player1_result,
                        "player2_result": player2_result,
                    },
                    message=f"데이터 조회 오류: {player1_result.get('error') or player2_result.get('error')}",
                )

            # 두 선수 중 하나라도 데이터가 없으면 실패
            if not player1_result["found"]:
                return ToolResult(
                    success=True,
                    data={
                        "player1_result": player1_result,
                        "player2_result": player2_result,
                    },
                    message=f"{comparison_label} '{player1}' 선수의 기록을 찾을 수 없습니다.",
                )

            if not player2_result["found"]:
                return ToolResult(
                    success=True,
                    data={
                        "player1_result": player1_result,
                        "player2_result": player2_result,
                    },
                    message=f"{comparison_label} '{player2}' 선수의 기록을 찾을 수 없습니다.",
                )

            # 비교 분석 데이터 구성
            comparison_data = {
                "comparison_type": comparison_label,
                "player1": {"name": player1, "data": player1_result},
                "player2": {"name": player2, "data": player2_result},
                "analysis": self._analyze_player_comparison(
                    player1_result, player2_result, position
                ),
            }

            return ToolResult(
                success=True,
                data=comparison_data,
                message=f"{player1} vs {player2} {comparison_label} 비교 분석 완료",
            )

        except Exception as e:
            logger.error(
                "Player comparison tool error: error_type=%s", type(e).__name__
            )
            return ToolResult(
                success=False, data={}, message=f"선수 비교 도구 실행 중 오류 발생: {e}"
            )

    def _analyze_player_comparison(
        self, player1_data: Dict, player2_data: Dict, position: str
    ) -> Dict:
        """두 선수 데이터를 분석하여 비교 결과를 생성합니다."""
        analysis = {
            "summary": "",
            "key_stats": {},
            "strengths": {"player1": [], "player2": []},
        }

        try:
            # 타자 비교 분석
            if (
                position in ["batting", "both"]
                and "batting_stats" in player1_data
                and "batting_stats" in player2_data
            ):
                p1_batting = player1_data["batting_stats"]
                p2_batting = player2_data["batting_stats"]

                # 주요 타격 지표 비교
                key_batting_stats = ["avg", "ops", "home_runs", "rbi", "runs", "hits"]

                for stat in key_batting_stats:
                    if stat in p1_batting and stat in p2_batting:
                        p1_val = float(p1_batting[stat] or 0)
                        p2_val = float(p2_batting[stat] or 0)

                        analysis["key_stats"][stat] = {
                            "player1": p1_val,
                            "player2": p2_val,
                            "difference": p1_val - p2_val,
                            "better_player": (
                                "player1"
                                if p1_val > p2_val
                                else "player2" if p2_val > p1_val else "tie"
                            ),
                        }

                        # 장점 분석
                        if p1_val > p2_val:
                            analysis["strengths"]["player1"].append(f"{stat}: {p1_val}")
                        elif p2_val > p1_val:
                            analysis["strengths"]["player2"].append(f"{stat}: {p2_val}")

            # 투수 비교 분석
            if (
                position in ["pitching", "both"]
                and "pitching_stats" in player1_data
                and "pitching_stats" in player2_data
            ):
                p1_pitching = player1_data["pitching_stats"]
                p2_pitching = player2_data["pitching_stats"]

                # 주요 투구 지표 비교 (ERA, WHIP은 낮을수록 좋음)
                key_pitching_stats = [
                    "era",
                    "whip",
                    "wins",
                    "strikeouts",
                    "innings_pitched",
                ]

                for stat in key_pitching_stats:
                    if stat in p1_pitching and stat in p2_pitching:
                        p1_val = float(p1_pitching[stat] or 0)
                        p2_val = float(p2_pitching[stat] or 0)

                        # ERA, WHIP은 낮을수록 좋음
                        if stat in ["era", "whip"]:
                            better_player = (
                                "player1"
                                if p1_val < p2_val
                                else "player2" if p2_val < p1_val else "tie"
                            )
                        else:
                            better_player = (
                                "player1"
                                if p1_val > p2_val
                                else "player2" if p2_val > p1_val else "tie"
                            )

                        analysis["key_stats"][stat] = {
                            "player1": p1_val,
                            "player2": p2_val,
                            "difference": p1_val - p2_val,
                            "better_player": better_player,
                        }

                        # 장점 분석
                        if better_player == "player1":
                            analysis["strengths"]["player1"].append(f"{stat}: {p1_val}")
                        elif better_player == "player2":
                            analysis["strengths"]["player2"].append(f"{stat}: {p2_val}")

            # 요약 생성
            p1_advantages = len(analysis["strengths"]["player1"])
            p2_advantages = len(analysis["strengths"]["player2"])

            if p1_advantages > p2_advantages:
                analysis["summary"] = (
                    f"선수1이 {p1_advantages}개 지표에서 우세, 선수2가 {p2_advantages}개 지표에서 우세"
                )
            elif p2_advantages > p1_advantages:
                analysis["summary"] = (
                    f"선수2가 {p2_advantages}개 지표에서 우세, 선수1이 {p1_advantages}개 지표에서 우세"
                )
            else:
                analysis["summary"] = (
                    f"두 선수 모두 {p1_advantages}개씩 지표에서 우세하여 비슷한 수준"
                )

        except Exception as e:
            logger.error(
                "Player comparison analysis error: error_type=%s", type(e).__name__
            )
            analysis["summary"] = "비교 분석 중 오류 발생"

        return analysis
