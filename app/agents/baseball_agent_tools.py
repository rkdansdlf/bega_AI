"""Tool registration and handler mixin for BaseballStatisticsAgent.

Extracted from `app/agents/baseball_agent.py` (2nd split) to isolate tool
registration (`_register_tools`) and all `_tool_*` handlers while preserving
100% API and monkeypatch compatibility via mixin inheritance.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from ..core.tools.datetime_tool import (
    get_baseball_season_info,
    get_current_datetime,
)
from .tool_caller import ToolResult

logger = logging.getLogger("app.agents.baseball_agent")

TEAM_CODE_TO_NAME = {
    "KIA": "KIA 타이거즈",
    "HT": "KIA 타이거즈",
    "기아": "KIA 타이거즈",
    "LG": "LG 트윈스",
    "SSG": "SSG 랜더스",
    "SK": "SSG 랜더스",
    "NC": "NC 다이노스",
    "DB": "두산 베어스",
    "DO": "두산 베어스",
    "OB": "두산 베어스",
    "두산": "두산 베어스",
    "KT": "KT 위즈",
    "LT": "롯데 자이언츠",
    "LOT": "롯데 자이언츠",
    "롯데": "롯데 자이언츠",
    "SS": "삼성 라이온즈",
    "삼성": "삼성 라이온즈",
    "HH": "한화 이글스",
    "한화": "한화 이글스",
    "KH": "키움 히어로즈",
    "KI": "키움 히어로즈",
    "WO": "키움 히어로즈",
    "NX": "키움 히어로즈",
    "키움": "키움 히어로즈",
}

_LEADERBOARD_LIMIT_MIN = 1
_LEADERBOARD_LIMIT_MAX = 100


def _agent_module():
    # 테스트가 baseball_agent.kst_today 를 바꾸면 믹스인에도 적용되도록 호출 시점에 조회한다.
    from . import baseball_agent

    return baseball_agent


from .baseball_agent_tools_registration import BaseballAgentToolsRegistrationMixin
from .baseball_agent_tools_players import BaseballAgentPlayerToolsMixin
from .baseball_agent_tools_teams import BaseballAgentTeamToolsMixin


class BaseballAgentToolsMixin(
    BaseballAgentToolsRegistrationMixin,
    BaseballAgentPlayerToolsMixin,
    BaseballAgentTeamToolsMixin,
):

    async def _tool_check_bullpen(self, team_name: str, date: str = None) -> ToolResult:
        """불펜 가용성 확인 도구"""
        try:
            strategist = self._current_request_context().game_strategist
            result = await strategist.check_bullpen_availability(team_name, date)

            if "error" in result:
                return ToolResult(success=False, data=result, message=result["error"])

            # 메시지 포맷팅
            status_list = result.get("bullpen_status", [])
            available = [p["name"] for p in status_list if p["status"] == "Available"]
            warning = [
                f"{p['name']}({p['reason']})"
                for p in status_list
                if p["status"] == "Warning"
            ]
            unavailable = [
                f"{p['name']}({p['reason']})"
                for p in status_list
                if p["status"] in ["Unavailable", "High Risk"]
            ]

            msg = f"[{result['team']} 불펜 현황]\n"
            msg += f"✅ 가용: {', '.join(available) if available else '없음'}\n"
            msg += f"⚠️ 주의: {', '.join(warning) if warning else '없음'}\n"
            msg += f"⛔ 불가: {', '.join(unavailable) if unavailable else '없음'}"

            return ToolResult(success=True, data=result, message=msg)
        except Exception as e:
            logger.error("Bullpen check error: error_type=%s", type(e).__name__)
            return ToolResult(success=False, data={}, message=f"불펜 확인 중 오류: {e}")

    async def _tool_recommend_pitcher(
        self, team_name: str, situation: str
    ) -> ToolResult:
        """투수 추천 도구"""
        try:
            strategist = self._current_request_context().game_strategist
            result = await strategist.recommend_pitcher(team_name, situation)

            if "error" in result:
                return ToolResult(success=False, data=result, message=result["error"])

            recs = result.get("recommended", [])
            rec_names = ", ".join([p["name"] for p in recs])

            return ToolResult(
                success=True,
                data=result,
                message=f"[{team_name} {situation} 상황 추천]\n추천 투수: {rec_names}\n(최근 휴식일과 기록을 고려한 추천입니다)",
            )
        except Exception as e:
            logger.error(
                "Pitcher recommendation error: error_type=%s", type(e).__name__
            )
            return ToolResult(success=False, data={}, message=f"투수 추천 중 오류: {e}")

    async def _tool_predict_matchup(
        self, pitcher_name: str, batter_name: str, year: int = None
    ) -> ToolResult:
        """투타 맞대결 예측 도구"""
        if year is None:
            year = _agent_module().kst_today().year

        try:
            predictor = self._current_request_context().match_predictor
            result = await predictor.predict(pitcher_name, batter_name, year)

            if "error" in result:
                message = (
                    result.get("message", result["error"])
                    if result["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
                    else result["error"]
                )
                return ToolResult(success=False, data=result, message=message)

            winner = result["predicted_winner"]
            prob = result["win_probability"]
            reasons = (
                ", ".join(result["reasons"])
                if result["reasons"]
                else "데이터 부족으로 인한 기본 확률"
            )

            msg = f"예측 결과: {winner} 우세 (확률 {prob:.0%})\n근거: {reasons}"
            return ToolResult(success=True, data=result, message=msg)

        except Exception as e:
            logger.error("Matchup prediction error: error_type=%s", type(e).__name__)
            return ToolResult(success=False, data={}, message=f"예측 중 오류 발생: {e}")

    def _tool_calculate_win_probability(
        self,
        inning: int,
        is_top: bool,
        score_diff: int,
        outs: int,
        runner_on_1st: bool = False,
        runner_on_2nd: bool = False,
        runner_on_3rd: bool = False,
    ) -> ToolResult:
        """승리 확률 계산 도구"""
        from ..core.wpa_calculator import WPACalculator

        try:
            calc = WPACalculator()
            runners = (runner_on_1st, runner_on_2nd, runner_on_3rd)
            prob = calc.calculate_win_probability(
                inning, is_top, score_diff, outs, runners
            )

            situation_desc = (
                f"{inning}회{'초' if is_top else '말'} {score_diff}점차 {outs}아웃"
            )
            if any(runners):
                r_desc = []
                if runner_on_1st:
                    r_desc.append("1루")
                if runner_on_2nd:
                    r_desc.append("2루")
                if runner_on_3rd:
                    r_desc.append("3루")
                situation_desc += f" 주자 {'/'.join(r_desc)}"
            else:
                situation_desc += " 주자 없음"

            return ToolResult(
                success=True,
                data={"win_probability": prob, "percent": f"{prob:.1%}"},
                message=f"[{situation_desc}] 상황의 홈팀 승리 확률은 약 {prob:.1%} 입니다.",
            )
        except Exception as e:
            logger.error("WPA tool error: error_type=%s", type(e).__name__)
            return ToolResult(
                success=False, data={}, message=f"승리 확률 계산 중 오류: {e}"
            )

    async def _tool_search_documents(self, query: str, limit: int = 10) -> ToolResult:
        """문서 검색 도구의 래퍼 함수"""
        try:
            effective_limit = max(1, min(limit, 2))
            result = await self.document_query_tool.search_documents(
                query, effective_limit
            )

            if result.get("error"):
                return ToolResult(
                    success=False,
                    data=result,
                    message=f"문서 검색 오류: {result['error']}",
                )

            if not result.get("found"):
                return ToolResult(
                    success=True,
                    data={
                        "source": result.get("source", "verified_docs"),
                        "found": False,
                        "documents": [],
                        "results": [],
                    },
                    message=f"'{query}'와 관련된 문서를 찾을 수 없습니다.",
                )

            return ToolResult(
                success=True,
                data={
                    "source": result.get("source", "verified_docs"),
                    "found": True,
                    "documents": result.get("documents", [])[:effective_limit],
                    "results": result.get("documents", [])[:effective_limit],
                    "source_tables": result.get("source_tables", []),
                },
                message=f"'{query}' 관련 문서를 {len(result.get('documents', []))}개 찾았습니다.",
            )

        except Exception as e:
            logger.error(
                "[BaseballAgent] Document search tool error: error_type=%s",
                type(e).__name__,
            )
            return ToolResult(
                success=False, data={}, message=f"문서 검색 도구 실행 중 오류 발생: {e}"
            )

    def _tool_get_current_datetime(self, **kwargs) -> ToolResult:
        """현재 날짜 및 시간 조회 도구"""
        try:
            datetime_info = get_current_datetime()
            return ToolResult(
                success=True,
                data=datetime_info,
                message=f"현재 시간은 {datetime_info['formatted_date']} {datetime_info['formatted_time']}입니다.",
            )
        except Exception as e:
            logger.error("Current datetime tool error: error_type=%s", type(e).__name__)
            return ToolResult(
                success=False, data={}, message=f"현재 시간 조회 중 오류 발생: {e}"
            )

    def _tool_get_baseball_season_info(self, **kwargs) -> ToolResult:
        """현재 야구 시즌 정보 조회 도구"""
        try:
            season_info = get_baseball_season_info()
            return ToolResult(
                success=True,
                data=season_info,
                message=f"현재 {season_info['current_year']}년 야구 시즌은 '{season_info['season_status']}' 상태입니다.",
            )
        except Exception as e:
            logger.error(
                "Baseball season info tool error: error_type=%s", type(e).__name__
            )
            return ToolResult(
                success=False, data={}, message=f"야구 시즌 정보 조회 중 오류 발생: {e}"
            )

    def _load_team_name_mapping(self) -> Dict[str, str]:
        """팀 ID와 팀명 매핑을 로드합니다."""
        runtime = getattr(self, "_runtime", None)
        if runtime is not None:
            shared_cache = runtime.get_team_name_cache()
            if shared_cache is not None:
                self._team_name_cache = shared_cache
                return shared_cache

        if self._team_name_cache is not None:
            return self._team_name_cache

        mapping = dict(TEAM_CODE_TO_NAME)

        resolver = getattr(getattr(self, "db_query_tool", None), "team_resolver", None)
        if resolver is not None:
            for team_code, display_name in getattr(
                resolver, "code_to_name", {}
            ).items():
                if isinstance(team_code, str) and isinstance(display_name, str):
                    mapping[team_code] = display_name

            for alias in getattr(resolver, "name_to_canonical", {}).keys():
                if not isinstance(alias, str) or not alias.strip():
                    continue
                display_name = resolver.display_name(alias)
                if isinstance(display_name, str) and display_name.strip():
                    mapping[alias] = display_name

        self._team_name_cache = mapping
        if runtime is not None:
            runtime.set_team_name_cache(mapping)
        return mapping

    def _convert_team_id_to_name(self, team_id: str) -> str:
        """팀 ID를 팀명으로 변환합니다."""
        if not team_id:
            return team_id

        db_query_tool = getattr(self, "db_query_tool", None)
        if db_query_tool is not None and hasattr(db_query_tool, "get_team_name"):
            try:
                resolved_name = db_query_tool.get_team_name(team_id)
            except Exception as exc:
                logger.debug(
                    "[BaseballAgent] Failed to resolve team name via DatabaseQueryTool error_type=%s",
                    type(exc).__name__,
                )
            else:
                if (
                    isinstance(resolved_name, str)
                    and resolved_name.strip()
                    and resolved_name != team_id
                ):
                    return resolved_name

        mapping = self._load_team_name_mapping()
        return mapping.get(team_id, team_id)

    def _format_game_info_with_team_names(
        self, game_info: Dict[str, Any]
    ) -> Dict[str, Any]:
        """게임 정보에서 팀 ID를 팀명으로 변환하여 포맷팅합니다."""
        formatted = game_info.copy()

        if "home_team" in formatted:
            formatted["home_team_name"] = self._convert_team_id_to_name(
                formatted["home_team"]
            )
        if "away_team" in formatted:
            formatted["away_team_name"] = self._convert_team_id_to_name(
                formatted["away_team"]
            )

        return formatted

    def _format_league_type_to_korean(self, league_type: str) -> str:
        """리그 타입을 한국어로 변환합니다."""
        league_mapping = {
            "korean_series": "한국시리즈",
            "regular_season": "정규시즌",
            "postseason": "포스트시즌",
            "wild_card": "와일드카드",
            "semi_playoff": "준플레이오프",
            "playoff": "플레이오프",
        }
        return league_mapping.get(league_type, league_type)

    def _format_game_status_to_korean(self, status: str) -> Optional[str]:
        """게임 상태를 한국어로 변환하거나 불필요한 상태는 제거합니다."""
        normalized = str(status or "").strip().upper()
        # COMPLETED 같은 과거 경기 상태는 표시하지 않음 (이미 지난 경기이므로)
        status_mapping = {
            "COMPLETED": "",  # 완료된 경기는 상태 표시하지 않음
            "DRAW": "무승부",
            "SCHEDULED": "예정",
            "LIVE": "진행 중",
            "DELAYED": "지연됨",
            "SUSPENDED": "중단됨",
            "CANCELLED": "취소됨",
            "POSTPONED": "연기됨",
            "UNRESOLVED_MISSING": "결과 확인 중",
        }
        formatted_status = status_mapping.get(normalized, status)
        return formatted_status if formatted_status else None

    def _format_stadium_name(self, stadium: str) -> str:
        """경기장명을 사용자 친화적으로 포맷팅합니다."""
        if not stadium:
            return stadium

        # 경기장명 정규화
        stadium_mapping = {
            "광주": "광주-기아 챔피언스 필드",
            "잠실": "잠실야구장",
            "문학": "인천 SSG 랜더스필드",
            "대구": "대구 삼성 라이온즈 파크",
            "창원": "창원 NC 파크",
            "수원": "수원 KT 위즈 파크",
            "고척": "고척 스카이돔",
            "사직": "사직야구장",
        }

        return stadium_mapping.get(stadium, stadium)

    async def _tool_get_season_final_game_date(
        self, year: int, league_type: str = "korean_series"
    ) -> ToolResult:
        """시즌 마지막 경기 정보 조회 도구 (날짜 + 경기 결과)"""
        try:
            # 1단계: 마지막 경기 날짜 조회
            date_result = await self.game_query_tool.get_season_final_game_date(
                year, league_type
            )

            if date_result["error"]:
                return ToolResult(
                    success=False,
                    data=date_result,
                    message=f"마지막 경기 날짜 조회 오류: {date_result['error']}",
                )

            if not date_result["found"]:
                return ToolResult(
                    success=True,
                    data=date_result,
                    message=f"{year}년 {league_type}의 마지막 경기 날짜를 찾을 수 없습니다.",
                )

            final_date = date_result["final_game_date"]

            # 2단계: 해당 날짜의 경기 결과 조회
            games_result = await self.game_query_tool.get_games_by_date(final_date)

            combined_result = {
                "year": year,
                "league_type": league_type,
                "final_date": final_date,
                "games": games_result.get("games", []),
                "total_games": games_result.get("total_games", 0),
            }

            if games_result.get("found") and games_result.get("games"):
                game_info = []
                formatted_games = []

                # 리그 타입을 한국어로 변환
                league_name_korean = self._format_league_type_to_korean(league_type)

                for game in games_result["games"]:
                    # 팀명 매핑 적용
                    formatted_game = self._format_game_info_with_team_names(game)
                    formatted_games.append(formatted_game)

                    # 팀명을 사용한 게임 정보 생성
                    away_name = formatted_game.get(
                        "away_team_name", formatted_game["away_team"]
                    )
                    home_name = formatted_game.get(
                        "home_team_name", formatted_game["home_team"]
                    )

                    # 경기장명 포맷팅
                    stadium_name = self._format_stadium_name(game.get("stadium", ""))

                    # 게임 상태 포맷팅 (COMPLETED는 표시하지 않음)
                    game_status = self._format_game_status_to_korean(
                        game.get("game_status", "")
                    )

                    # 기본 경기 정보
                    game_desc = f"{away_name} {game['away_score']}-{game['home_score']} {home_name}"

                    # 경기장 정보 추가
                    if stadium_name:
                        game_desc += f" ({stadium_name})"

                    # 상태 정보 추가 (COMPLETED가 아닌 경우에만)
                    if game_status:
                        game_desc += f" - {game_status}"

                    game_info.append(game_desc)

                # combined_result에도 formatted_games 추가
                combined_result["formatted_games"] = formatted_games

                message = (
                    f"{year}년 {league_name_korean} 마지막 경기 ({final_date}):\n"
                    + "\n".join(game_info)
                )
            else:
                league_name_korean = self._format_league_type_to_korean(league_type)
                message = f"{year}년 {league_name_korean}의 마지막 경기 날짜는 {final_date}이지만 경기 상세 정보를 찾을 수 없습니다."

            return ToolResult(success=True, data=combined_result, message=message)

        except Exception as e:
            logger.error("Final game tool error: error_type=%s", type(e).__name__)
            return ToolResult(
                success=False, data={}, message=f"도구 실행 중 오류 발생: {e}"
            )

    async def _tool_get_game_lineup(
        self, game_id: str = None, date: str = None, team_name: str = None
    ) -> ToolResult:
        """경기 라인업 조회 도구"""
        try:
            result = await self.game_query_tool.get_game_lineup(
                game_id, date, team_name
            )

            if result.get("error"):
                return ToolResult(
                    success=False,
                    data=result,
                    message=f"라인업 조회 오류: {result['error']}",
                )

            if not result["found"]:
                query_info = f"ID: {game_id}" if game_id else f"날짜: {date}"
                if team_name:
                    query_info += f", 팀: {team_name}"
                return ToolResult(
                    success=True,
                    data=result,
                    message=f"{query_info}에 대한 라인업 정보를 찾을 수 없습니다.",
                )

            return ToolResult(
                success=True,
                data=result,
                message=f"라인업 조회를 성공했습니다. ({len(result['lineups'])}명의 선수)",
            )

        except Exception as e:
            logger.error("Lineup tool error: error_type=%s", type(e).__name__)
            return ToolResult(
                success=False, data={}, message=f"도구 실행 중 오류 발생: {e}"
            )

    async def _tool_search_regulations(self, query: str) -> ToolResult:
        """KBO 규정 검색 도구"""
        try:
            result = await self.regulation_query_tool.search_regulation(query)

            if result["error"]:
                return ToolResult(
                    success=False,
                    data=result,
                    message=f"규정 검색 오류: {result['error']}",
                )

            if not result["found"]:
                return ToolResult(
                    success=True,
                    data=result,
                    message=f"'{query}' 관련 규정을 찾을 수 없습니다.",
                )

            return ToolResult(
                success=True,
                data=result,
                message=f"'{query}' 관련 규정을 {result['total_found']}개 찾았습니다.",
            )

        except Exception as e:
            logger.error(
                "Regulation search tool error: error_type=%s", type(e).__name__
            )
            return ToolResult(
                success=False, data={}, message=f"도구 실행 중 오류 발생: {e}"
            )

    async def _tool_get_regulations_by_category(self, category: str) -> ToolResult:
        """규정 카테고리별 조회 도구"""
        try:
            result = await self.regulation_query_tool.get_regulation_by_category(
                category
            )

            if result["error"]:
                return ToolResult(
                    success=False,
                    data=result,
                    message=f"카테고리 조회 오류: {result['error']}",
                )

            if not result["found"]:
                return ToolResult(
                    success=True,
                    data=result,
                    message=f"'{category}' 카테고리의 규정을 찾을 수 없습니다.",
                )

            return ToolResult(
                success=True,
                data=result,
                message=f"'{category}' 카테고리 규정을 {result['total_found']}개 조회했습니다.",
            )

        except Exception as e:
            logger.error(
                "Regulation category tool error: error_type=%s", type(e).__name__
            )
            return ToolResult(
                success=False, data={}, message=f"도구 실행 중 오류 발생: {e}"
            )

    async def _tool_get_game_box_score(
        self,
        game_id: str = None,
        date: str = None,
        home_team: str = None,
        away_team: str = None,
    ) -> ToolResult:
        """경기 박스스코어 조회 도구"""
        try:
            result = await self.game_query_tool.get_game_box_score(
                game_id, date, home_team, away_team
            )

            if result["error"]:
                return ToolResult(
                    success=False,
                    data=result,
                    message=f"박스스코어 조회 오류: {result['error']}",
                )

            if not result["found"]:
                return ToolResult(
                    success=True,
                    data=result,
                    message="조건에 맞는 경기를 찾을 수 없습니다. 날짜나 팀명을 확인해주세요.",
                )

            return ToolResult(
                success=True,
                data=result,
                message=f"{result['total_games']}개 경기의 박스스코어를 성공적으로 조회했습니다.",
            )

        except Exception as e:
            logger.error("Game box score tool error: error_type=%s", type(e).__name__)
            return ToolResult(
                success=False, data={}, message=f"도구 실행 중 오류 발생: {e}"
            )

    async def _tool_get_games_by_date(self, date: str, **kwargs) -> ToolResult:
        """날짜별 경기 조회 도구"""
        try:
            team = kwargs.get("team", None)
            result = await self.game_query_tool.get_games_by_date(date, team)

            if result["error"]:
                return ToolResult(
                    success=False,
                    data=result,
                    message=f"날짜별 경기 조회 오류: {result['error']}",
                )

            if not result["found"]:
                return ToolResult(
                    success=True,
                    data=result,
                    message=f"{date}에 경기가 없습니다."
                    + (f" ({team} 팀 포함)" if team else ""),
                )

            return ToolResult(
                success=True,
                data=result,
                message=f"{date}에 {result['total_games']}개 경기를 성공적으로 조회했습니다.",
            )

        except Exception as e:
            logger.error("Games by date tool error: error_type=%s", type(e).__name__)
            return ToolResult(
                success=False, data={}, message=f"도구 실행 중 오류 발생: {e}"
            )

    async def _tool_get_schedule(
        self, start_date: str, end_date: str, team: str | None = None, **kwargs
    ) -> ToolResult:
        """기간별 경기 일정 조회 도구"""
        del kwargs
        try:
            result = await self.game_query_tool.get_schedule(start_date, end_date, team)

            if result["error"]:
                return ToolResult(
                    success=False,
                    data=result,
                    message=f"기간 경기 일정 조회 오류: {result['error']}",
                )

            if not result["found"]:
                return ToolResult(
                    success=True,
                    data=result,
                    message=(
                        f"{start_date}부터 {end_date}까지 잡힌 경기가 없습니다."
                        + (f" ({team} 팀 포함)" if team else "")
                    ),
                )

            return ToolResult(
                success=True,
                data=result,
                message=(
                    f"{start_date}부터 {end_date}까지 "
                    f"{result['total_games']}개 경기를 조회했습니다."
                    + (
                        " 500건까지만 표시했으며 나머지 결과가 있습니다."
                        if result.get("truncated")
                        else ""
                    )
                ),
            )

        except Exception as e:
            logger.error("Schedule range tool error: error_type=%s", type(e).__name__)
            return ToolResult(
                success=False, data={}, message=f"도구 실행 중 오류 발생: {e}"
            )

    async def _tool_get_recent_games_by_team(
        self,
        team_name: str,
        limit: int = 5,
        year: int | None = None,
    ) -> ToolResult:
        """팀 최근 경기 조회 도구"""
        try:
            result = await self.game_query_tool.get_team_recent_games(
                team_name, limit, year
            )

            if result["error"]:
                return ToolResult(
                    success=False,
                    data=result,
                    message=f"최근 경기 조회 오류: {result['error']}",
                )

            if not result["found"]:
                return ToolResult(
                    success=True,
                    data=result,
                    message=f"{team_name} 팀의 최근 경기 기록을 찾을 수 없습니다.",
                )

            return ToolResult(
                success=True,
                data=result,
                message=f"{team_name} 팀의 최근 {len(result['games'])}경기 기록을 성공적으로 조회했습니다.",
            )

        except Exception as e:
            logger.error(
                "Team recent games tool error: error_type=%s", type(e).__name__
            )
            return ToolResult(
                success=False, data={}, message=f"도구 실행 중 오류 발생: {e}"
            )
