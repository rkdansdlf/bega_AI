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


class BaseballAgentToolsMixin:
    def _register_tools(self):
        """사용 가능한 도구들을 등록합니다."""

        # 선수 개별 통계 조회 도구
        self.tool_caller.register_tool(
            "get_player_stats",
            "선수의 개별 시즌 통계를 실제 DB에서 조회합니다. 타율, 홈런, ERA 등 개인 기록 질문에 사용하세요.",
            {
                "player_name": "선수명 (부분 매칭 가능)",
                "year": "시즌 년도",
                "position": "batting(타자), pitching(투수), 또는 both(둘다, 기본값)",
            },
            self._tool_get_player_stats,
        )

        # 선수 통산 통계 조회 도구
        self.tool_caller.register_tool(
            "get_career_stats",
            "선수의 통산(커리어) 통계를 실제 DB에서 조회합니다. '통산', '총', '전체' 기록 질문에 사용하세요.",
            {
                "player_name": "선수명 (부분 매칭 가능)",
                "position": "batting(타자), pitching(투수), 또는 both(둘다, 기본값)",
            },
            self._tool_get_career_stats,
        )

        # 리더보드/순위 조회 도구
        self.tool_caller.register_tool(
            "get_leaderboard",
            "특정 통계 지표의 순위/리더보드를 실제 DB에서 조회합니다. 최대 100건까지 지원하며 '최고', '상위', '1위' 등의 질문에 사용하세요.",
            {
                "stat_name": "통계 지표명 (ops, era, home_runs, 타율, 홈런 등)",
                "year": "시즌 년도",
                "position": "batting(타자) 또는 pitching(투수)",
                "team_filter": "특정 팀만 조회 (선택적, 예: KIA, LG)",
                "limit": "상위 몇 건까지 (1~100 정수, 선택적, 기본 10)",
            },
            self._tool_get_leaderboard,
        )

        # 선수 존재 여부 확인 도구
        self.tool_caller.register_tool(
            "validate_player",
            "선수가 해당 연도에 실제로 기록이 있는지 DB에서 확인합니다. 선수명 오타나 존재하지 않는 선수 질문 시 사용하세요.",
            {
                "player_name": "선수명",
                "year": "시즌 년도 (기본값: current_year = {current_year})",
            },
            self._tool_validate_player,
        )

        # 팀 요약 정보 조회 도구
        self.tool_caller.register_tool(
            "get_team_summary",
            "특정 팀의 시즌 성적, 경기 기록 요약, 주요 선수 정보를 조회합니다. '삼성 경기 기록 어때?', '롯데 잘해?' 등의 질문에 사용하세요.",
            {"team_name": "팀명 (KIA, LG, 두산 등)", "year": "시즌 년도"},
            self._tool_get_team_summary,
        )

        # 팀 심층 지표 조회 도구 (과부하 진단용)
        self.tool_caller.register_tool(
            "get_team_advanced_metrics",
            "팀의 전반적인 성적 순위(ERA 1위 등)와 불펜 과부하 지표(Bullpen Share)를 조회합니다. 팀의 강/약점 분석 및 '과부하' 여부를 판단할 때 반드시 사용하세요.",
            {"team_name": "팀명 (KIA, LG, 두산 등)", "year": "시즌 년도"},
            self._tool_get_team_advanced_metrics,
        )

        self.tool_caller.register_tool(
            "get_team_tough_matchups",
            "팀이 해당 시즌 상대전적에서 가장 고전한 상대를 조회합니다. '누구만 만나면 꼬이는지', '까다로운 팀' 질문에 사용하세요.",
            {
                "team_name": "팀명 (KIA, LG, 두산 등)",
                "year": "시즌 년도",
                "limit": "상위 몇 팀까지 (선택적, 기본 3팀)",
            },
            self._tool_get_team_tough_matchups,
        )

        self.tool_caller.register_tool(
            "get_team_fielding_error_games",
            "팀의 실책/수비 관련 경기 요약 장면을 조회합니다. 수비 실책 때문에 흔들린 경기 질문에 사용하세요.",
            {
                "team_name": "팀명 (KIA, LG, 두산 등)",
                "year": "시즌 년도",
                "limit": "상위 몇 경기까지 (선택적, 기본 5경기)",
            },
            self._tool_get_team_fielding_error_games,
        )

        # 포지션 정보 조회 도구
        self.tool_caller.register_tool(
            "get_position_info",
            "포지션 약어를 전체 포지션명으로 변환합니다. 포지션 관련 질문에 사용하세요.",
            {
                "position_abbr": "포지션 약어 (지, 타, 주, 중, 좌, 우, 一, 二, 三, 유, 포)"
            },
            self._tool_get_position_info,
        )

        # 팀 기본 정보 조회 도구
        self.tool_caller.register_tool(
            "get_team_basic_info",
            "팀의 기본 정보를 조회합니다. 홈구장, 마스코트, 창단연도 등의 질문에 사용하세요.",
            {"team_name": "팀명 (KIA, LG, 두산 등)"},
            self._tool_get_team_basic_info,
        )

        # 수비 통계 조회 도구
        self.tool_caller.register_tool(
            "get_defensive_stats",
            "선수의 수비 통계를 조회합니다. 수비율, 오류, 어시스트 등의 질문에 사용하세요.",
            {"player_name": "선수명", "year": "시즌 년도 (선택적, 생략하면 통산)"},
            self._tool_get_defensive_stats,
        )

        # 구속 데이터 조회 도구
        self.tool_caller.register_tool(
            "get_velocity_data",
            "투수의 구속 데이터를 조회합니다. 직구, 변화구 구속 등의 질문에 사용하세요.",
            {
                "player_name": "선수명",
                "year": "시즌 년도 (선택적, 생략하면 최근 데이터)",
            },
            self._tool_get_velocity_data,
        )

        # 고급 통계 조회 도구 (신규)
        self.tool_caller.register_tool(
            "get_advanced_stats",
            "선수의 고급 통계(ERA+, OPS+, FIP, QS 등)를 조회합니다. 전문가 수준의 분석이나 세부 지표 질문에 사용하세요.",
            {
                "player_name": "선수명",
                "year": "시즌 년도",
                "position": "batting(타자), pitching(투수), 또는 both(둘다, 기본값)",
            },
            self._tool_get_advanced_stats,
        )

        self.tool_caller.register_tool(
            "get_player_position_average_comparison",
            "선수의 시즌 기록을 같은 주 포지션 선수 평균과 비교합니다. '같은 포지션 선수와 비교' 질문에 사용하세요.",
            {
                "player_name": "선수명",
                "year": "시즌 년도",
                "min_plate_appearances": "포지션 평균 표본 최소 타석 (선택적, 기본 100)",
            },
            self._tool_get_player_position_average_comparison,
        )

        # KBO 규정 검색 도구
        self.tool_caller.register_tool(
            "search_regulations",
            "KBO 규정을 검색합니다. 야구 규칙, 제도, 판정 기준 등의 질문에 사용하세요.",
            {"query": "검색할 규정 내용 (예: 타이브레이크, FA 조건, 인필드 플라이)"},
            self._tool_search_regulations,
        )

        # 규정 카테고리별 조회 도구
        self.tool_caller.register_tool(
            "get_regulations_by_category",
            "특정 카테고리의 규정들을 조회합니다. 체계적인 규정 설명이 필요할 때 사용하세요.",
            {
                "category": "규정 카테고리 (basic, player, game, technical, discipline, postseason, special, terms)"
            },
            self._tool_get_regulations_by_category,
        )

        # 경기 박스스코어 조회 도구
        self.tool_caller.register_tool(
            "get_game_box_score",
            "특정 경기의 박스스코어와 상세 정보를 SQL로 조회합니다. 경기 결과, 박스스코어, 이닝별 득점, '7회에 몇 점 났어?' 같은 질문에 우선 사용하세요.",
            {
                "game_id": "경기 고유 ID (선택적)",
                "date": "경기 날짜 (YYYY-MM-DD, 선택적)",
                "home_team": "홈팀명 (선택적)",
                "away_team": "원정팀명 (선택적)",
            },
            self._tool_get_game_box_score,
        )

        # 날짜별 경기 조회 도구
        self.tool_caller.register_tool(
            "get_games_by_date",
            "특정 날짜의 모든 경기를 조회합니다. '오늘 경기', '어제 경기' 등의 질문에 사용하세요.",
            {"date": "경기 날짜 (YYYY-MM-DD)"},
            self._tool_get_games_by_date,
        )

        self.tool_caller.register_tool(
            "get_schedule",
            "특정 기간의 경기 일정을 조회합니다. 날짜는 YYYY-MM-DD 형식이어야 하고 최대 31일 범위만 허용됩니다. 결과는 최대 500건이며 초과 시 data.truncated가 true입니다. '4월 28일부터 4월 30일까지 경기표' 같은 질문에 사용하세요.",
            {
                "start_date": "조회 시작 날짜 (유효한 YYYY-MM-DD)",
                "end_date": "조회 종료 날짜 (유효한 YYYY-MM-DD, 시작일 포함 최대 31일)",
                "team": "팀명 (선택적)",
            },
            self._tool_get_schedule,
        )

        # 팀 최근 경기 조회 도구 (신규 추가)
        self.tool_caller.register_tool(
            "get_recent_games_by_team",
            "특정 팀의 최근 경기 기록을 조회합니다. '최근 5경기', '최근 성적', '요즘 경기 결과' 등의 질문에 사용하세요.",
            {
                "team_name": "팀명 (예: KT, KIA, LG)",
                "limit": "조회할 경기 수 (선택적, 기본값 5)",
                "year": "시즌 연도 (선택적)",
            },
            self._tool_get_recent_games_by_team,
        )

        # 경기 라인업 조회 도구
        self.tool_caller.register_tool(
            "get_game_lineup",
            "특정 경기의 선발 라인업(타순, 포지션, 선수명)을 조회합니다. '누가 나와?', '라인업 알려줘', '선발 누구요?' 등의 질문에 사용하세요.",
            {
                "game_id": "경기 고유 ID (선택적)",
                "date": "경기 날짜 (YYYY-MM-DD, 선택적)",
                "team_name": "팀명 (선택적)",
            },
            self._tool_get_game_lineup,
        )

        # 팀 간 직접 대결 조회 도구
        self.tool_caller.register_tool(
            "get_head_to_head",
            "두 팀 간의 직접 대결 기록을 조회합니다. 맞대결 성적, 승부 현황 등의 질문에 사용하세요.",
            {
                "team1": "팀1 이름",
                "team2": "팀2 이름",
                "year": "시즌 년도 (선택적)",
                "limit": "최근 몇 경기까지 (선택적, 기본 10경기)",
            },
            self._tool_get_head_to_head,
        )

        # 선수 경기 성적 조회 도구
        self.tool_caller.register_tool(
            "get_player_game_performance",
            "특정 선수의 개별 경기 성적을 조회합니다. 특정 경기에서의 선수 활약 등의 질문에 사용하세요.",
            {
                "player_name": "선수명",
                "date": "경기 날짜 (선택적)",
                "recent_games": "최근 몇 경기까지 (선택적, 기본 5경기)",
            },
            self._tool_get_player_game_performance,
        )

        # 선수 비교 도구
        self.tool_caller.register_tool(
            "compare_players",
            "두 선수의 통계를 비교 분석합니다. 'A vs B', 'A와 B 중 누가' 등 선수 비교 질문에 사용하세요.",
            {
                "player1": "첫 번째 선수명",
                "player2": "두 번째 선수명",
                "comparison_type": "career(통산 비교, 기본값) 또는 season(특정 시즌 비교)",
                "year": "특정 시즌 비교 시 연도 (선택적)",
                "position": "batting(타자), pitching(투수), 또는 both(둘다, 기본값)",
            },
            self._tool_compare_players,
        )

        # 시즌 마지막 경기 정보 조회 도구 (통합 버전)
        self.tool_caller.register_tool(
            "get_season_final_game_date",
            "특정 시즌의 마지막 경기 날짜와 경기 결과를 한 번에 조회합니다. '마지막 경기', '최종전', '한국시리즈 마지막', '작년 마지막 경기 결과' 등의 질문에 사용하세요.",
            {
                "year": "시즌 년도",
                "league_type": "'regular_season'(정규시즌) 또는 'korean_series'(한국시리즈, 기본값)",
            },
            self._tool_get_season_final_game_date,
        )

        # 팀 순위 조회 도구
        self.tool_caller.register_tool(
            "get_team_rank",
            "특정 시즌의 팀 최종 순위를 조회합니다. '몇 등', '순위', '시즌 마무리' 등의 질문에 사용하세요.",
            {"team_name": "팀명 (예: 'KIA', '기아', 'SSG')", "year": "시즌 년도"},
            self._tool_get_team_rank,
        )

        self.tool_caller.register_tool(
            "get_team_by_rank",
            "특정 시즌 정규시즌에서 몇 위를 한 팀이 누구인지 조회합니다. '2024년 3위 팀', '작년 1위 팀' 같은 질문에 사용하세요.",
            {
                "year": "시즌 년도",
                "rank": "조회할 최종 순위",
                "season_phase": "'regular'(기본값) 또는 'regular_season'",
            },
            self._tool_get_team_by_rank,
        )

        self.tool_caller.register_tool(
            "get_team_standings",
            "특정 시즌의 팀별 순위, 승패, 승률, 승차 표를 조회합니다.",
            {
                "year": "시즌 년도",
                "as_of_date": "기준 날짜 (YYYY-MM-DD, 선택적)",
            },
            self._tool_get_team_standings,
        )

        self.tool_caller.register_tool(
            "get_team_metric_leaderboard",
            "팀 단위 공격/투수/수비/주루 지표 리더보드를 조회합니다. 팀별 홈런, 득점, 실점, 실책, 타율, OPS 같은 질문에 사용하세요.",
            {
                "metric_name": "팀 지표명 (runs, runs_allowed, home_runs, stolen_bases, errors, avg, obp, slg, ops, era 등)",
                "year": "시즌 년도",
                "limit": "상위 몇 팀까지 (선택적, 기본 10팀)",
                "sort_order": "DESC 또는 ASC (선택적)",
            },
            self._tool_get_team_metric_leaderboard,
        )

        self.tool_caller.register_tool(
            "get_team_form_table",
            "팀 흐름 표를 조회합니다. 최근 10경기, 홈/원정 승률, 연승/연패 질문에 사용하세요.",
            {
                "year": "시즌 년도",
                "form_type": "recent, home_away, streak 중 하나",
                "team_name": "팀명 (선택적)",
                "recent_limit": "최근 몇 경기 기준 (선택적, 기본 10)",
                "as_of_date": "기준 날짜 (YYYY-MM-DD, 선택적)",
                "limit": "상위 몇 팀까지 (선택적, 기본 10팀)",
            },
            self._tool_get_team_form_table,
        )

        self.tool_caller.register_tool(
            "get_team_comparison",
            "두 팀의 순위, OPS, ERA, 최근 흐름, 불펜 비중을 DB 기준으로 비교합니다. 'LG와 KT를 비교해줘' 같은 명시 팀 비교 질문에 사용하세요.",
            {
                "team1": "첫 번째 팀명",
                "team2": "두 번째 팀명",
                "year": "시즌 년도",
                "recent_limit": "최근 몇 경기 기준 (선택적, 기본 10)",
            },
            self._tool_get_team_comparison,
        )

        # 모든 대회에서 실제 팀 경기 행을 확인하는 도구
        self.tool_caller.register_tool(
            "get_team_last_game",
            "특정 팀의 시즌 내 모든 대회에서 마지막 완료 경기를 조회하고 DB의 실제 대회 코드를 반환합니다. 팀 순위로 대회를 추정하거나 다른 팀의 경기로 대체하지 않습니다.",
            {"team_name": "팀명 (예: 'SSG', '기아', 'KIA')", "year": "시즌 년도"},
            self._tool_get_team_last_game,
        )

        # 한국시리즈 우승팀 조회 도구
        self.tool_caller.register_tool(
            "get_korean_series_winner",
            """특정 시즌의 한국시리즈 우승팀을 조회합니다.

다음 질문에서 반드시 사용하세요:
- '우승팀', '챔피언', '한국시리즈 우승' 등의 질문
- '작년 우승팀', '지난해 챔피언' (시간 확인 후 연도 변환하여 호출)
- 'X년 우승팀은?' 

이 도구는 한국시리즈 마지막 경기의 승리팀을 자동으로 식별하여 우승팀을 판단합니다.""",
            {"year": "시즌 년도"},
            self._tool_get_korean_series_winner,
        )

        # 시즌 수상자 조회 도구
        self.tool_caller.register_tool(
            "get_award_winners",
            "특정 시즌의 MVP, 신인왕, 골든글러브 등 수상자를 조회합니다. '2025 MVP 누구야?', '신인왕 알려줘' 같은 질문에 사용하세요.",
            {
                "year": "시즌 년도",
                "award_type": "수상 종류 (mvp, rookie, golden_glove, korean_series_mvp, all_star_mvp)",
            },
            self._tool_get_award_winners,
        )

        # 현재 날짜 및 시간 조회 도구
        self.tool_caller.register_tool(
            "get_current_datetime",
            """현재 날짜와 시간을 한국 시간 기준으로 조회합니다.

다음 상황에서 반드시 이 도구를 먼저 사용해야 합니다:
- '작년', '지난해', '올해', '금년' 등 상대적 시간 표현이 포함된 질문
- '오늘', '지금' 등 현재 시점 기준 질문
- 우승팀, 시즌 기록 등에서 정확한 연도가 필요한 질문
- 예: '작년 우승팀은?' → 먼저 현재 날짜 확인하여 '작년' = '2024년'임을 파악

중요: 상대적 시간 표현이 있으면 절대적 연도로 변환하기 위해 반드시 이 도구를 호출하세요.""",
            {},
            self._tool_get_current_datetime,
        )

        self.tool_caller.register_tool(
            "get_baseball_season_info",
            "현재 KBO 야구 시즌 정보 조회합니다. '지금 야구 시즌이야?', '현재 시즌 상태는?' 등의 질문에 사용하세요.",
            {},
            self._tool_get_baseball_season_info,
        )

        # 문서 검색 도구 (신규 추가)
        self.tool_caller.register_tool(
            "search_documents",
            "KBO/야구 설명형 문서와 지식 베이스를 검색합니다. 'ABS가 뭐야?', 'wRC+ 뜻', '마스코트', '응원 문화' 같은 설명형 질문에 사용하세요.",
            {
                "query": "검색할 질문 또는 키워드",
                "limit": "반환할 최대 결과 수 (선택적, 기본값 10)",
            },
            self._tool_search_documents,
        )

        self.tool_caller.register_tool(
            "get_regulations",
            "규정/용어/설명형 질문은 search_documents와 동일하게 검색하세요.",
            {
                "query": "검색할 질문 또는 키워드",
                "limit": "반환할 최대 결과 수 (선택적, 기본값 5)",
            },
            self._tool_search_documents,
        )

        # WPA(승리 확률) 계산 도구 (신규 추가)
        self.tool_caller.register_tool(
            "calculate_win_probability",
            "특정 경기 상황(이닝, 점수차, 주자, 아웃)에서의 승리 확률을 계산합니다. '9회말 무사 1루 승률은?', '이 상황에서 역전 확률은?' 등의 질문에 사용하세요.",
            {
                "inning": "이닝 (1-12)",
                "is_top": "초/말 여부 (true=초, false=말)",
                "score_diff": "점수차 (홈팀 기준, 홈스코어 - 원정스코어)",
                "outs": "아웃 카운트 (0-2)",
                "runner_on_1st": "1루 주자 유무 (true/false)",
                "runner_on_2nd": "2루 주자 유무 (true/false)",
                "runner_on_3rd": "3루 주자 유무 (true/false)",
            },
            self._tool_calculate_win_probability,
        )

        # 승부 예측 도구 (신규 추가: Agentic Reasoning)
        self.tool_caller.register_tool(
            "predict_matchup",
            "투수와 타자의 맞대결 승부를 예측합니다. '류현진 vs 김도영', '오늘 대결 누가 이길까?' 등의 질문에 사용하세요. 단순 비교가 아닌 승리 확률을 추론합니다.",
            {
                "pitcher_name": "투수 이름",
                "batter_name": "타자 이름",
                "year": "기준 연도 (기본값: 현재)",
            },
            self._tool_predict_matchup,
        )

        # WPA 리더보드 조회 도구
        self.tool_caller.register_tool(
            "get_player_wpa_leaders",
            "가장 높은 WPA(승리 확률 기여도)를 기록한 선수를 조회합니다. '클러치 히터', '해결사', 'WPA 1위' 등의 질문에 사용하세요.",
            {
                "year": "조회할 시즌 (기본값: current_year)",
                "limit": "조회할 상위 선수 수 (기본값: 10)",
                "team_name": "특정 팀 필터링 (선택 사항)",
            },
            self._tool_get_player_wpa_leaders,
        )

        # 클러치 상황 조회 도구
        self.tool_caller.register_tool(
            "get_clutch_moments",
            "특정 경기에서 승부의 결정적인 순간(WPA 변화가 컸던 순간)들을 조회합니다. '승부처가 언제였어?', '어떤 상황이 결정적이었어?' 등의 질문에 사용하세요.",
            {
                "game_id": "경기 ID",
                "limit": "조회할 상위 상황 수 (기본값: 5)",
            },
            self._tool_get_clutch_moments,
        )

        # 선수 개별 WPA 통계 조회 도구
        self.tool_caller.register_tool(
            "get_player_wpa_stats",
            "특정 선수의 WPA 관련 통계를 상세 조회합니다. '김도영 선수가 중요한 순간에 잘 쳤어?', '이 선수의 WPA 어때?' 등의 질문에 사용하세요.",
            {
                "player_name": "선수 명",
                "year": "조회할 시즌 (기본값: current_year)",
            },
            self._tool_get_player_wpa_stats,
        )

        # 불펜 가용성 확인 도구 (신규 추가: Game Strategy)
        self.tool_caller.register_tool(
            "check_bullpen_availability",
            "특정 팀의 불펜 투수 가용성을 확인합니다. '오늘 LG 불펜 누구 나올 수 있어?', '투수 혹사 상태 확인해줘' 등의 질문에 사용하세요.",
            {
                "team_name": "팀 이름",
                "date": "기준 날짜 (YYYY-MM-DD, 생략 시 오늘)",
            },
            self._tool_check_bullpen,
        )

        # 투수 교체 추천 도구 (신규 추가: Game Strategy)
        self.tool_caller.register_tool(
            "recommend_pitcher_change",
            "경기 상황에 맞는 구원 투수를 추천합니다. '지금 누구 올려야 해?', '좌타자 상대로 누구 낼까?' 등의 질문에 사용하세요.",
            {
                "team_name": "팀 이름",
                "situation": "경기 상황 (winning_close, losing, lefty_batter 등)",
            },
            self._tool_recommend_pitcher,
        )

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
                or not _LEADERBOARD_LIMIT_MIN <= limit <= _LEADERBOARD_LIMIT_MAX
            ):
                return ToolResult(
                    success=False,
                    data={
                        "error": "INVALID_LEADERBOARD_LIMIT",
                        "minimum": _LEADERBOARD_LIMIT_MIN,
                        "maximum": _LEADERBOARD_LIMIT_MAX,
                    },
                    message=(
                        "도구 가드레일: 리더보드 조회 limit은 "
                        f"{_LEADERBOARD_LIMIT_MIN}~{_LEADERBOARD_LIMIT_MAX} 사이의 "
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
