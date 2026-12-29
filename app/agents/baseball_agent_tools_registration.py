"""Tool schema registration mixin extracted from `baseball_agent_tools.py`."""

from __future__ import annotations


class BaseballAgentToolsRegistrationMixin:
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
