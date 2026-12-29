"""Team standings, metrics, rankings, game history, and awards tool mixin extracted from `baseball_agent_tools.py`."""

from __future__ import annotations

import logging
from typing import Any, Optional

from .tool_caller import ToolResult

logger = logging.getLogger("app.agents.baseball_agent")


def _agent_module():
    from . import baseball_agent as _ba

    return _ba


class BaseballAgentTeamToolsMixin:
    async def _tool_get_team_summary(self, team_name: str, year: int) -> ToolResult:
        """팀 요약 정보 조회 도구"""
        try:
            result = await self.db_query_tool.get_team_summary(team_name, year)

            if result["error"]:
                return ToolResult(
                    success=False,
                    data=result,
                    message=f"DB 조회 오류: {result['error']}",
                )

            manual_result = self._manual_current_season_data_result(
                result,
                year,
                f"{team_name} 팀 시즌 요약",
                "팀 식별자, 소속 선수, 시즌 타격·투구 요약 지표",
            )
            if manual_result is not None:
                return manual_result

            if not result["found"]:
                return ToolResult(
                    success=True,
                    data=result,
                    message=f"{year}년 {team_name} 팀 데이터를 찾을 수 없습니다.",
                )

            return ToolResult(
                success=True,
                data=result,
                message=f"{year}년 {team_name} 팀 주요 선수 정보를 성공적으로 조회했습니다.",
            )

        except Exception as e:
            logger.error("Team summary tool error: error_type=%s", type(e).__name__)
            return ToolResult(
                success=False, data={}, message=f"도구 실행 중 오류 발생: {e}"
            )

    async def _tool_get_team_advanced_metrics(
        self, team_name: str, year: int
    ) -> ToolResult:
        """팀 심층 지표 조회 도구 래퍼"""
        try:
            result = await self.db_query_tool.get_team_advanced_metrics(team_name, year)

            if result.get("error"):
                return ToolResult(
                    success=False,
                    data=result,
                    message=f"심층 지표 조회 오류: {result['error']}",
                )

            # AI가 판단하기 쉽게 불펜 과부하 여부를 포함한 메시지 생성
            share = result.get("fatigue_index", {}).get("bullpen_share", "0%")
            avg_share = result.get("league_averages", {}).get("bullpen_share", "0%")

            return ToolResult(
                success=True,
                data=result,
                message=f"{year}년 {team_name} 심층 지표 조회 완료. (불펜 비중: {share}, 리그 평균: {avg_share})",
            )

        except Exception as e:
            logger.error(
                "Team advanced metrics tool error: error_type=%s", type(e).__name__
            )
            return ToolResult(
                success=False, data={}, message=f"도구 실행 중 오류 발생: {e}"
            )

    async def _tool_get_team_tough_matchups(
        self, team_name: str, year: int, limit: int = 3
    ) -> ToolResult:
        """상대전적상 까다로운 팀 조회 도구"""
        try:
            result = await self.db_query_tool.get_team_tough_matchups(
                team_name, year, limit
            )
            if result.get("error"):
                return ToolResult(
                    success=False,
                    data=result,
                    message=f"상대전적 조회 오류: {result['error']}",
                )
            if not result.get("found"):
                return ToolResult(
                    success=True,
                    data=result,
                    message=f"{year}년 {team_name} 상대전적 난적 데이터를 찾을 수 없습니다.",
                )
            return ToolResult(
                success=True,
                data=result,
                message=f"{year}년 {team_name}의 까다로운 상대전적 팀을 조회했습니다.",
            )
        except Exception as e:
            logger.error(
                "Team tough matchup tool error: error_type=%s", type(e).__name__
            )
            return ToolResult(
                success=False, data={}, message=f"도구 실행 중 오류 발생: {e}"
            )

    async def _tool_get_team_fielding_error_games(
        self, team_name: str, year: int, limit: int = 5
    ) -> ToolResult:
        """수비 실책 기반 경기 장면 조회 도구"""
        try:
            result = await self.db_query_tool.get_team_fielding_error_games(
                team_name, year, limit
            )
            if result.get("error"):
                return ToolResult(
                    success=False,
                    data=result,
                    message=f"실책 경기 조회 오류: {result['error']}",
                )
            if not result.get("found"):
                return ToolResult(
                    success=True,
                    data=result,
                    message=f"{year}년 {team_name} 실책 관련 경기 요약을 찾을 수 없습니다.",
                )
            return ToolResult(
                success=True,
                data=result,
                message=f"{year}년 {team_name} 실책 관련 경기 요약을 조회했습니다.",
            )
        except Exception as e:
            logger.error(
                "Team fielding error tool error: error_type=%s", type(e).__name__
            )
            return ToolResult(
                success=False, data={}, message=f"도구 실행 중 오류 발생: {e}"
            )

    def _tool_get_position_info(self, position_abbr: str) -> ToolResult:
        """포지션 정보 조회 도구"""
        try:
            result = self.db_query_tool.get_position_info(position_abbr)

            if result["error"]:
                return ToolResult(
                    success=False,
                    data=result,
                    message=f"포지션 조회 오류: {result['error']}",
                )

            if not result["found"]:
                return ToolResult(
                    success=True,
                    data=result,
                    message=f"'{position_abbr}' 포지션 약어를 찾을 수 없습니다.",
                )

            return ToolResult(
                success=True,
                data=result,
                message=f"'{position_abbr}' 포지션 정보: {result['position_name']}",
            )

        except Exception as e:
            logger.error("Position info tool error: error_type=%s", type(e).__name__)
            return ToolResult(
                success=False, data={}, message=f"도구 실행 중 오류 발생: {e}"
            )

    def _tool_get_team_basic_info(self, team_name: str) -> ToolResult:
        """팀 기본 정보 조회 도구"""
        try:
            result = self.db_query_tool.get_team_basic_info(team_name)

            if result["error"]:
                return ToolResult(
                    success=False,
                    data=result,
                    message=f"팀 정보 조회 오류: {result['error']}",
                )

            if not result["found"]:
                return ToolResult(
                    success=True,
                    data=result,
                    message=f"'{team_name}' 팀의 기본 정보를 찾을 수 없습니다.",
                )

            return ToolResult(
                success=True,
                data=result,
                message=f"{result['team_name']} 팀 기본 정보를 성공적으로 조회했습니다.",
            )

        except Exception as e:
            logger.error("Team basic info tool error: error_type=%s", type(e).__name__)
            return ToolResult(
                success=False, data={}, message=f"도구 실행 중 오류 발생: {e}"
            )

    async def _tool_get_team_rank(self, team_name: str, year: int) -> ToolResult:
        """팀 순위 조회 도구"""
        try:
            request_context = self._current_request_context()
            async with request_context.connection.cursor() as cursor:
                # 팀명을 team_id로 매핑
                from ..core.entity_extractor import TEAM_MAPPING

                team_id = None
                for variant, mapped_id in TEAM_MAPPING.items():
                    if variant in team_name:
                        team_id = mapped_id
                        break

                if not team_id:
                    team_id = team_name  # 직접 매핑 실패시 원본 사용

                # v_team_rank_all 뷰 대신 동적 계산 도구 사용
                rank_result = await self.db_query_tool.get_team_season_rank(
                    team_name, year
                )

                if rank_result.get("error"):
                    return ToolResult(
                        success=False,
                        data=rank_result,
                        message=f"DB 조회 오류: {rank_result['error']}",
                    )

                if rank_result["found"]:
                    return ToolResult(
                        success=True,
                        data={
                            "team_name": rank_result["team_name"],
                            "team_rank": rank_result["rank"],
                            "season_rank": rank_result["rank"],
                            "wins": rank_result["wins"],
                            "losses": rank_result["losses"],
                            "draws": rank_result.get("draws", 0),
                            "year": year,
                            "found": True,
                        },
                        message=f"{rank_result['team_name']}의 {year}년 정규시즌 최종 순위: {rank_result['rank']}위 ({rank_result['wins']}승 {rank_result['losses']}패)",
                    )
                else:
                    result_data = {
                        "team_name": team_name,
                        "year": year,
                        "found": False,
                        "season_data_available": rank_result.get(
                            "season_data_available"
                        ),
                    }
                    manual_result = self._manual_current_season_data_result(
                        result_data,
                        year,
                        f"{team_name} 팀의 시즌 순위·승패 기록",
                        "시즌 순위, 승·패·무, 경기 수 또는 기준일별 순위 스냅샷",
                    )
                    if manual_result is not None:
                        return manual_result
                    return ToolResult(
                        success=True,
                        data=result_data,
                        message=f"{team_name}의 {year}년 순위 정보를 찾을 수 없습니다",
                    )

        except Exception as e:
            logger.error(
                "[BaseballAgent] Team rank query error: error_type=%s", type(e).__name__
            )
            return ToolResult(
                success=False, data={}, message=f"팀 순위 조회 중 오류 발생: {e}"
            )

    async def _tool_get_team_by_rank(
        self, year: int, rank: int, season_phase: str = "regular", **kwargs
    ) -> ToolResult:
        """정규시즌 순위 역질의 도구"""
        del kwargs
        try:
            normalized_phase = str(season_phase or "regular").strip().lower()
            if normalized_phase not in {"regular", "regular_season"}:
                return ToolResult(
                    success=True,
                    data={
                        "year": year,
                        "rank": rank,
                        "season_phase": normalized_phase,
                        "found": False,
                    },
                    message="정규시즌 순위 역질의만 지원합니다.",
                )

            rank_result = await self.db_query_tool.get_team_by_season_rank(year, rank)
            if rank_result["found"]:
                return ToolResult(
                    success=True,
                    data={
                        "team_name": rank_result["team_name"],
                        "team_code": rank_result["team_code"],
                        "team_rank": rank_result["rank"],
                        "season_rank": rank_result["rank"],
                        "wins": rank_result["wins"],
                        "losses": rank_result["losses"],
                        "draws": rank_result["draws"],
                        "year": year,
                        "found": True,
                    },
                    message=(
                        f"{year}년 정규시즌 {rank_result['rank']}위 팀: "
                        f"{rank_result['team_name']} "
                        f"({rank_result['wins']}승 {rank_result['losses']}패)"
                    ),
                )

            return ToolResult(
                success=True,
                data={"year": year, "rank": rank, "found": False},
                message=f"{year}년 정규시즌 {rank}위 팀 정보를 찾을 수 없습니다",
            )

        except Exception as e:
            logger.error(
                "[BaseballAgent] Team by rank query error: error_type=%s",
                type(e).__name__,
            )
            return ToolResult(
                success=False, data={}, message=f"순위 기반 팀 조회 중 오류 발생: {e}"
            )

    async def _tool_get_team_standings(
        self, year: int, as_of_date: str | None = None, **kwargs
    ) -> ToolResult:
        """팀별 순위표 조회 도구"""
        del kwargs
        try:
            standings_result = await self.db_query_tool.get_team_standings(
                year, as_of_date=as_of_date
            )
            if standings_result.get("error"):
                return ToolResult(
                    success=False,
                    data=standings_result,
                    message=f"팀 순위표 조회 오류: {standings_result['error']}",
                )
            if not standings_result.get("found"):
                return ToolResult(
                    success=True,
                    data=standings_result,
                    message=f"{year}년 팀 순위표 정보를 찾을 수 없습니다.",
                )
            return ToolResult(
                success=True,
                data=standings_result,
                message=(
                    f"{year}년 팀 순위표 {len(standings_result.get('standings') or [])}팀을 "
                    "조회했습니다."
                ),
            )
        except Exception as e:
            logger.error(
                "[BaseballAgent] Team standings query error: error_type=%s",
                type(e).__name__,
            )
            return ToolResult(
                success=False, data={}, message=f"팀 순위표 조회 중 오류 발생: {e}"
            )

    async def _tool_get_team_metric_leaderboard(
        self,
        metric_name: str,
        year: int,
        limit: int = 10,
        sort_order: str | None = None,
        **kwargs,
    ) -> ToolResult:
        """팀 지표 리더보드 조회 도구"""
        del kwargs
        try:
            result = await self.db_query_tool.get_team_metric_leaderboard(
                metric_name=metric_name,
                year=year,
                limit=limit,
                sort_order=sort_order,
            )
            if result.get("error"):
                return ToolResult(
                    success=False,
                    data=result,
                    message=f"팀 지표 리더보드 조회 오류: {result['error']}",
                )
            if not result.get("found"):
                return ToolResult(
                    success=True,
                    data=result,
                    message=f"{year}년 팀 {metric_name} 리더보드 정보를 찾을 수 없습니다.",
                )
            return ToolResult(
                success=True,
                data=result,
                message=(
                    f"{year}년 팀 {metric_name} 리더보드 "
                    f"{len(result.get('team_metric_leaderboard') or [])}팀을 조회했습니다."
                ),
            )
        except Exception as e:
            logger.error(
                "[BaseballAgent] Team metric leaderboard error: error_type=%s",
                type(e).__name__,
            )
            return ToolResult(
                success=False,
                data={},
                message=f"팀 지표 리더보드 조회 중 오류 발생: {e}",
            )

    async def _tool_get_team_form_table(
        self,
        year: int,
        form_type: str = "recent",
        team_name: str | None = None,
        recent_limit: int = 10,
        as_of_date: str | None = None,
        limit: int = 10,
        **kwargs,
    ) -> ToolResult:
        """팀 흐름 표 조회 도구"""
        del kwargs
        try:
            result = await self.db_query_tool.get_team_form_table(
                year=year,
                form_type=form_type,
                team_name=team_name,
                recent_limit=recent_limit,
                as_of_date=as_of_date,
                limit=limit,
            )
            if result.get("error"):
                return ToolResult(
                    success=False,
                    data=result,
                    message=result.get("message")
                    or f"팀 흐름 표 조회 오류: {result['error']}",
                )
            if not result.get("found"):
                return ToolResult(
                    success=True,
                    data=result,
                    message=f"{year}년 팀 흐름 정보를 찾을 수 없습니다.",
                )
            return ToolResult(
                success=True,
                data=result,
                message=(
                    f"{year}년 팀 흐름 {len(result.get('form_rows') or [])}팀을 조회했습니다."
                ),
            )
        except Exception as e:
            logger.error(
                "[BaseballAgent] Team form table error: error_type=%s", type(e).__name__
            )
            return ToolResult(
                success=False, data={}, message=f"팀 흐름 조회 중 오류 발생: {e}"
            )

    async def _tool_get_team_comparison(
        self,
        team1: str,
        team2: str,
        year: int,
        recent_limit: int = 10,
        **kwargs,
    ) -> ToolResult:
        """두 팀 비교 조회 도구"""
        del kwargs
        try:
            result = await self.db_query_tool.get_team_comparison(
                team1=team1,
                team2=team2,
                year=year,
                recent_limit=recent_limit,
            )
            if result.get("error"):
                return ToolResult(
                    success=False,
                    data=result,
                    message=result.get("message")
                    or f"팀 비교 조회 오류: {result['error']}",
                )
            if not result.get("found"):
                return ToolResult(
                    success=True,
                    data=result,
                    message=f"{year}년 {team1}/{team2} 팀 비교 정보를 충분히 찾지 못했습니다.",
                )
            return ToolResult(
                success=True,
                data=result,
                message=f"{year}년 {team1}/{team2} 팀 비교 정보를 조회했습니다.",
            )
        except Exception as e:
            logger.error(
                "[BaseballAgent] Team comparison error: error_type=%s", type(e).__name__
            )
            return ToolResult(
                success=False, data={}, message=f"팀 비교 조회 중 오류 발생: {e}"
            )

    async def _tool_get_team_last_game(self, team_name: str, year: int) -> ToolResult:
        """모든 대회에서 팀의 마지막 완료 경기를 조회합니다."""
        try:
            game_result = await self.game_query_tool.get_team_last_game_date(
                team_name, year, "all"
            )
            if game_result.get("error"):
                return ToolResult(
                    success=False,
                    data=game_result,
                    message=f"팀 마지막 경기 조회 오류: {game_result['error']}",
                )

            game = game_result.get("game")
            league_type_code = game_result.get(
                "league_type_code",
                game.get("league_type_code") if isinstance(game, dict) else None,
            )
            if (
                not game_result.get("found")
                or not isinstance(game, dict)
                or league_type_code is None
            ):
                message = (
                    f"MANUAL_BASEBALL_DATA_REQUIRED: {year}년 {team_name}의 완료 경기 기록을 "
                    "내부 데이터에서 확인할 수 없습니다. 팀 식별자, 경기 ID, 경기 날짜, "
                    "대회 코드와 경기 결과가 포함된 신뢰된 내부 자료를 제공해 주세요."
                )
                return ToolResult(
                    success=False,
                    data={
                        "team_name": team_name,
                        "year": year,
                        "found": False,
                        "error": "MANUAL_BASEBALL_DATA_REQUIRED",
                        "manual_data_required": {
                            "year": year,
                            "team_name": team_name,
                            "required_fields": [
                                "team_id",
                                "game_id",
                                "game_date",
                                "league_type_code",
                                "completed_game_result",
                            ],
                            "expected_source": "trusted_internal_database_or_approved_internal_sync",
                        },
                    },
                    message=message,
                )

            final_date = game_result.get("last_game_date") or game.get("game_date")
            competition_name = {0: "정규시즌", 5: "한국시리즈"}.get(
                league_type_code,
                (
                    f"대회 코드 {league_type_code}"
                    if league_type_code is not None
                    else "대회 범위 확인 불가"
                ),
            )
            combined_data = {
                "team_name": team_name,
                "team_id": game_result.get("team_id"),
                "year": year,
                "last_game_date": final_date,
                "final_date": final_date,
                "found": True,
                "resolved_league_type": game_result.get("resolved_league_type", "all"),
                "league_type_code": league_type_code,
                "competition_name": competition_name,
                "game": game,
                "team_games": [game],
            }
            return ToolResult(
                success=True,
                data=combined_data,
                message=(
                    f"{team_name}의 {year}년 전체 대회 중 마지막 완료 경기 조회 완료 "
                    f"({competition_name}, {final_date})"
                ),
            )

        except Exception as e:
            logger.error(
                "[BaseballAgent] Team last game query error: error_type=%s",
                type(e).__name__,
            )
            return ToolResult(
                success=False, data={}, message=f"팀 마지막 경기 조회 중 오류 발생: {e}"
            )

    async def _tool_get_korean_series_winner(self, year: int) -> ToolResult:
        """한국시리즈 우승팀 조회 도구"""
        try:
            # 1단계: 한국시리즈 마지막 경기 조회
            final_game_result = await self._tool_get_season_final_game_date(
                year, "korean_series"
            )

            if not final_game_result.success:
                return ToolResult(
                    success=False,
                    data={"year": year},
                    message=f"{year}년 한국시리즈 정보 조회 중 오류가 발생했습니다",
                )

            if not final_game_result.data.get("found", True):
                return ToolResult(
                    success=True,
                    data={"year": year, "found": False},
                    message=f"{year}년 한국시리즈 정보를 찾을 수 없습니다",
                )

            games = final_game_result.data.get("formatted_games", [])
            if not games:
                return ToolResult(
                    success=True,
                    data={"year": year, "found": False},
                    message=f"{year}년 한국시리즈 경기 결과를 찾을 수 없습니다",
                )

            # 2단계: 우승팀 식별
            # 한국시리즈는 7전 4선승제이므로 마지막 경기의 승리팀이 우승팀
            final_game = games[-1]  # 마지막 경기

            winner_team_id = None
            winner_team_name = None

            # winning_team 필드가 있으면 사용
            if "winning_team" in final_game:
                winner_team_id = final_game["winning_team"]
            else:
                # 점수 비교로 승리팀 결정
                home_score = final_game.get("home_score", 0)
                away_score = final_game.get("away_score", 0)

                if home_score > away_score:
                    winner_team_id = final_game.get("home_team")
                elif away_score > home_score:
                    winner_team_id = final_game.get("away_team")

            # 팀 ID를 팀명으로 변환
            if winner_team_id:
                winner_team_name = self._convert_team_id_to_name(winner_team_id)

            if not winner_team_name:
                return ToolResult(
                    success=False,
                    data={"year": year, "final_game": final_game},
                    message=f"{year}년 한국시리즈 우승팀을 정확히 식별할 수 없습니다",
                )

            # 우승팀 순위 정보도 함께 조회
            rank_result = await self._tool_get_team_rank(winner_team_name, year)
            winner_rank = (
                rank_result.data.get("team_rank") if rank_result.success else None
            )

            result_data = {
                "year": year,
                "winner_team_id": winner_team_id,
                "winner_team_name": winner_team_name,
                "winner_rank": winner_rank,
                "final_game": final_game,
                "series_type": "한국시리즈",
            }

            rank_text = f" (정규시즌 {winner_rank}위)" if winner_rank else ""
            final_score = (
                f"{final_game.get('away_score')}:{final_game.get('home_score')}"
            )
            stadium_text = (
                f" ({final_game.get('stadium')})" if final_game.get("stadium") else ""
            )

            message = f"{year}년 한국시리즈 우승팀: {winner_team_name}{rank_text}. "
            message += f"결승전 결과: {final_game.get('away_team_name')} {final_score} {final_game.get('home_team_name')}{stadium_text} ({final_game.get('game_date')})"

            return ToolResult(success=True, data=result_data, message=message)

        except Exception as e:
            logger.error(
                "[BaseballAgent] Korean Series winner query error: error_type=%s",
                type(e).__name__,
            )
            return ToolResult(
                success=False,
                data={},
                message=f"한국시리즈 우승팀 조회 중 오류 발생: {e}",
            )

    @staticmethod
    def _display_award_type(award_type: Optional[str]) -> str:
        award_display_map = {
            "mvp": "MVP",
            "rookie": "신인왕",
            "golden_glove": "골든글러브",
            "korean_series_mvp": "한국시리즈 MVP",
            "all_star_mvp": "올스타전 MVP",
            "any": "수상",
            None: "수상",
            "": "수상",
        }
        return award_display_map.get(award_type, str(award_type))

    def _resolve_award_query_type(
        self, query: str, entity_filter: Any
    ) -> Optional[str]:
        query_lower = query.lower()
        if (
            any(keyword in query for keyword in ["한국시리즈", "코리안시리즈"])
            or "ks mvp" in query_lower
        ) and ("mvp" in query_lower or "엠브이피" in query):
            return "korean_series_mvp"
        if (
            any(keyword in query for keyword in ["올스타", "올스타전"])
            or "all-star mvp" in query_lower
            or "all star mvp" in query_lower
        ) and ("mvp" in query_lower or "엠브이피" in query):
            return "all_star_mvp"

        award_type = getattr(entity_filter, "award_type", None)
        if isinstance(award_type, str) and award_type.strip():
            return award_type

        if any(keyword in query_lower for keyword in ["수상", "수상자"]):
            return "any"

        return None

    async def _tool_get_award_winners(
        self, year: int, award_type: str = None
    ) -> ToolResult:
        """시즌 수상자 조회 도구"""
        try:
            result = await self.db_query_tool.get_award_winners(year, award_type)

            if result["error"]:
                return ToolResult(
                    success=False,
                    data=result,
                    message=f"DB 조회 오류: {result['error']}",
                )

            display_award = self._display_award_type(
                result.get("award_type") or award_type
            )

            if not result["found"]:
                return ToolResult(
                    success=True,
                    data=result,
                    message=f"{year}년 {display_award} 수상 정보를 찾을 수 없습니다.",
                )

            awards = result.get("awards", [])
            if len(awards) == 1:
                winner = awards[0]
                team_text = (
                    f" ({winner['team_name']})" if winner.get("team_name") else ""
                )
                return ToolResult(
                    success=True,
                    data=result,
                    message=f"{year}년 {display_award} 수상자는 {winner['player_name']}{team_text}입니다.",
                )

            return ToolResult(
                success=True,
                data=result,
                message=f"{year}년 {display_award} 수상 기록 {len(awards)}건을 조회했습니다.",
            )
        except Exception as e:
            logger.error(
                "[BaseballAgent] Award query error: error_type=%s", type(e).__name__
            )
            return ToolResult(
                success=False,
                data={},
                message=f"수상자 조회 중 오류 발생: {e}",
            )
