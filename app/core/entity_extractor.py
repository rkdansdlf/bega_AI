"""
질문에서 핵심 엔티티(Entity)를 추출하여 메타데이터 필터링을 위한 정보를 제공하는 모듈입니다.

이 모듈은 사용자의 질문에서 연도, 팀명, 선수명, 통계 지표 등을 자동으로 인식하여
RAG 검색 시 효과적인 메타데이터 필터를 구성할 수 있도록 도와줍니다.
"""

import re
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
import logging
from difflib import SequenceMatcher

from app.core.time import kst_today

logger = logging.getLogger(__name__)


@dataclass
class EntityFilter:
    """질문에서 추출된 엔티티 정보를 저장하는 필터 클래스"""

    season_year: Optional[int] = None  # 시즌 연도 (예: 2025)
    team_id: Optional[str] = None  # 팀 식별자 (예: "LG", "KIA")
    player_name: Optional[str] = None  # 선수 이름 (예: "김현수")
    stat_type: Optional[str] = None  # 통계 지표 (예: "ops", "era")
    position_type: Optional[str] = None  # 포지션 타입 ('pitcher', 'batter')
    league_type: Optional[str] = None  # 리그 타입 (None이면 모든 리그 검색)
    award_type: Optional[str] = None  # 수상 유형 (예: "mvp", "golden_glove")
    movement_type: Optional[str] = None  # 이적 유형 (예: "fa", "trade")
    game_date: Optional[str] = None  # 경기 날짜 (예: "2025-05-10")
    position_code: Optional[str] = None  # 표준 포지션 코드 (예: "1B", "SS", "PH")
    stat_leader: Optional[Dict[str, str]] = (
        None  # 통계 리더 정보 (예: {"stat_name": "home_runs", "position": "batting"})
    )
    invalid_season_year: Optional[int] = None  # 명시됐지만 지원 범위를 벗어난 연도


# KBO 팀명 매핑 테이블 (사용자 입력 → 실제 DB team_id)
TEAM_MAPPING = {
    # KIA (DB: KIA)
    "KIA": "KIA",
    "기아": "KIA",
    "타이거즈": "KIA",
    "기아타이거즈": "KIA",
    "HT": "KIA",
    # LG (DB: LG)
    "LG": "LG",
    "엘지": "LG",
    "트윈스": "LG",
    "LG트윈스": "LG",
    # 두산 (DB: DB)
    "두산": "DB",
    "베어스": "DB",
    "두산베어스": "DB",
    "DO": "DB",
    "OB": "DB",
    # 롯데 (DB: LT)
    "롯데": "LT",
    "자이언츠": "LT",
    "롯데자이언츠": "LT",
    "거인": "LT",
    # 삼성 (DB: SS)
    "삼성": "SS",
    "라이온즈": "SS",
    "삼성라이온즈": "SS",
    "사자": "SS",
    # 키움 (DB: KH)
    "키움": "KH",
    "히어로즈": "KH",
    "키움 히어로즈": "KH",
    "영웅": "KH",
    "넥센": "KH",
    "넥센히어로즈": "KH",
    "KI": "KH",
    "NX": "KH",
    "WO": "KH",
    # 한화 (DB: HH)
    "한화": "HH",
    "이글스": "HH",
    "한화이글스": "HH",
    "독수리": "HH",
    # KT (DB: KT)
    "KT": "KT",
    "위즈": "KT",
    "KT위즈": "KT",
    "케이티": "KT",
    # NC (DB: NC)
    "NC": "NC",
    "다이노스": "NC",
    "NC다이노스": "NC",
    "공룡": "NC",
    "엔씨": "NC",
    # SSG 랜더스 (DB: SSG)
    "SSG": "SSG",
    "SK": "SSG",
    "랜더스": "SSG",
    "SSG랜더스": "SSG",
    "에스에스지": "SSG",
}

# 야구 통계 지표 매핑 테이블 (사용자 입력 → 표준 지표명)
STAT_MAPPING = {
    # 타자 지표
    "OPS": "ops",
    "ops": "ops",
    "출루율+장타율": "ops",
    "타율": "avg",
    "AVG": "avg",
    "평균": "avg",
    "홈런": "home_runs",
    "HR": "home_runs",
    "hr": "home_runs",
    "방고": "home_runs",
    "타점": "rbi",
    "RBI": "rbi",
    "rbi": "rbi",
    "도루": "stolen_bases",
    "SB": "stolen_bases",
    "sb": "stolen_bases",
    "WAR": "war",
    "war": "war",
    "대체선수대비승수": "war",
    "wRC+": "wrc_plus",
    "wrc+": "wrc_plus",
    "득점권 타율": "scoring_position_avg",
    "득점권타율": "scoring_position_avg",
    "득타율": "scoring_position_avg",
    "승률": "win_rate",
    "홈 승률": "home_win_rate",
    "홈경기 승률": "home_win_rate",
    "안방 승률": "home_win_rate",
    # 투수 지표
    "ERA": "era",
    "era": "era",
    "평균자책": "era",
    "평균자책점": "era",
    "방어율": "era",
    "WHIP": "whip",
    "whip": "whip",
    "승수": "wins",
    "W": "wins",
    "win": "wins",
    "세이브": "saves",
    "SV": "saves",
    "save": "saves",
    "삼진": "strikeouts",
    "K": "strikeouts",
    "SO": "strikeouts",
    "이닝": "innings_pitched",
    "IP": "innings_pitched",
    "ip": "innings_pitched",
    "승률": "win_rate",
    "WPCT": "win_rate",
    "득점권타율": "ops_risp",  # 임시로 ops_risp 또는 별도 필드 정의 필요
}

# 야구 포지션 및 역할 매핑 테이블 (유형별 분류)
POSITION_MAPPING = {
    "투수": "pitcher",
    "pitcher": "pitcher",
    "피처": "pitcher",
    "선발": "pitcher",
    "선발투수": "pitcher",
    "SP": "pitcher",
    "불펜": "pitcher",
    "릴리프": "pitcher",
    "RP": "pitcher",
    "마무리": "pitcher",
    "타자": "batter",
    "batter": "batter",
    "배터": "batter",
    "내야수": "batter",
    "외야수": "batter",
    "포수": "batter",
    "1B": "batter",
    "2B": "batter",
    "3B": "batter",
    "SS": "batter",
    "LF": "batter",
    "CF": "batter",
    "RF": "batter",
    "DH": "batter",
    "C": "batter",
    "P": "pitcher",
}

# 한국어 포지션 명칭 → 표준 코드 매핑
POSITION_NAME_TO_CODE = {
    "1루수": "1B",
    "일루수": "1B",
    "2루수": "2B",
    "이루수": "2B",
    "3루수": "3B",
    "삼루수": "3B",
    "유격수": "SS",
    "좌익수": "LF",
    "중견수": "CF",
    "우익수": "RF",
    "지명타자": "DH",
    "지타": "DH",
    "포수": "C",
    "투수": "P",
    "대타": "PH",
    "대주자": "PR",
}

# 한자/약어 → 한국어 명칭 매핑 (baseball.py와 동기화)
POS_ABBR_TO_NAME = {
    "一": "1루수",
    "二": "2루수",
    "三": "3루수",
    "유": "유격수",
    "좌": "좌익수",
    "우": "우익수",
    "중": "중견수",
    "포": "포수",
    "투": "투수",
    "타": "대타",
    "지": "지명타자",
    "주": "대주자",
}

# 리그 타입 매핑 테이블 (사용자 입력 → 표준 리그명)
LEAGUE_TYPE_MAPPING = {
    # 포스트시즌 (더 구체적인 것들을 먼저)
    "포스트시즌": "포스트시즌",
    "후기리그": "포스트시즌",
    # 한국시리즈
    "한국시리즈": "한국시리즈",
    "코리안시리즈": "한국시리즈",
    "KS": "한국시리즈",
    "시리즈": "한국시리즈",
    "우승결정전": "한국시리즈",
    # 와일드카드
    "와일드카드": "와일드카드",
    "wildcard": "와일드카드",
    "WC": "와일드카드",
    # 준플레이오프
    "준플레이오프": "준플레이오프",
    "준PO": "준플레이오프",
    # 플레이오프 (일반)
    "플레이오프": "플레이오프",
    "PO": "플레이오프",
    # 정규시즌 (가장 일반적인 것은 마지막에)
    "정규시즌": "정규시즌",
    "레귤러시즌": "정규시즌",
}

# 수상 유형 매핑 테이블 (사용자 입력 → 표준 수상명)
# 주의: 통계 리더(홈런왕, 다승왕 등)는 STAT_LEADER_MAPPING으로 분리됨.
# get_award_winners 툴(awards 테이블)이 아닌 get_leaderboard 툴로 라우팅해야 올바른
# 결과를 반환하기 때문입니다.
AWARD_MAPPING = {
    # 더 구체적인 MVP 계열을 먼저 매칭
    "한국시리즈 MVP": "korean_series_mvp",
    "한국시리즈 mvp": "korean_series_mvp",
    "한국시리즈 엠브이피": "korean_series_mvp",
    "코리안시리즈 MVP": "korean_series_mvp",
    "코리안시리즈 mvp": "korean_series_mvp",
    "코리안시리즈 엠브이피": "korean_series_mvp",
    "KS MVP": "korean_series_mvp",
    "KS mvp": "korean_series_mvp",
    "KS 엠브이피": "korean_series_mvp",
    "올스타전 MVP": "all_star_mvp",
    "올스타전 mvp": "all_star_mvp",
    "올스타전 엠브이피": "all_star_mvp",
    "올스타 MVP": "all_star_mvp",
    "올스타 mvp": "all_star_mvp",
    "올스타 엠브이피": "all_star_mvp",
    "All-Star MVP": "all_star_mvp",
    "all-star mvp": "all_star_mvp",
    # MVP (정식 수상)
    "MVP": "mvp",
    "엠브이피": "mvp",
    "최우수선수": "mvp",
    "mvp": "mvp",
    # 신인왕
    "신인왕": "rookie",
    "신인상": "rookie",
    "루키": "rookie",
    # 골든글러브
    "골든글러브": "golden_glove",
    "골글": "golden_glove",
    "황금장갑": "golden_glove",
    # 타이틀 (공식 수상 — 리그에서 수여하는 타격왕 트로피 등)
    "타격왕": "batting_title",
}

# 통계 리더 매핑 테이블 (사용자 입력 → get_leaderboard 파라미터)
# AWARD_MAPPING에서 분리된 이유: 해당 키워드들은 awards 테이블이 아닌
# player_season_batting/pitching 테이블에서 조회해야 정확한 데이터를 반환합니다.
# chat_intent_router.py 의 stat_leader fast-path 가 이 정보를 사용해
# get_leaderboard 툴로 직접 라우팅합니다.
STAT_LEADER_MAPPING: Dict[str, Dict[str, str]] = {
    # ── 타자 부문 ────────────────────────────────────────────────────────────
    # 홈런
    "홈런왕": {"stat_name": "home_runs", "position": "batting"},
    "홈런 1위": {"stat_name": "home_runs", "position": "batting"},
    "홈런 가장 많이": {"stat_name": "home_runs", "position": "batting"},
    "최다 홈런": {"stat_name": "home_runs", "position": "batting"},
    "최다홈런": {"stat_name": "home_runs", "position": "batting"},
    # 타율
    "타율왕": {"stat_name": "avg", "position": "batting"},
    "타율 1위": {"stat_name": "avg", "position": "batting"},
    "최고 타율": {"stat_name": "avg", "position": "batting"},
    "타율 가장 높": {"stat_name": "avg", "position": "batting"},
    # 타점
    "타점왕": {"stat_name": "rbi", "position": "batting"},
    "타점 1위": {"stat_name": "rbi", "position": "batting"},
    "최다 타점": {"stat_name": "rbi", "position": "batting"},
    "타점 가장 많이": {"stat_name": "rbi", "position": "batting"},
    # 도루
    "도루왕": {"stat_name": "stolen_bases", "position": "batting"},
    "도루 1위": {"stat_name": "stolen_bases", "position": "batting"},
    "최다 도루": {"stat_name": "stolen_bases", "position": "batting"},
    "도루 가장 많이": {"stat_name": "stolen_bases", "position": "batting"},
    # 안타
    "안타왕": {"stat_name": "hits", "position": "batting"},
    "안타 1위": {"stat_name": "hits", "position": "batting"},
    "최다 안타": {"stat_name": "hits", "position": "batting"},
    "최다안타": {"stat_name": "hits", "position": "batting"},
    "안타 가장 많이": {"stat_name": "hits", "position": "batting"},
    # 기타 타자 지표
    "장타왕": {"stat_name": "slg", "position": "batting"},
    "장타율 1위": {"stat_name": "slg", "position": "batting"},
    "최고 장타율": {"stat_name": "slg", "position": "batting"},
    "출루율 1위": {"stat_name": "obp", "position": "batting"},
    "OPS 1위": {"stat_name": "ops", "position": "batting"},
    "ops 1위": {"stat_name": "ops", "position": "batting"},
    "득점 1위": {"stat_name": "runs", "position": "batting"},
    "최다 득점": {"stat_name": "runs", "position": "batting"},
    "삼진이 많은 타자": {"stat_name": "strikeouts", "position": "batting"},
    "타자 삼진 1위": {"stat_name": "strikeouts", "position": "batting"},
    "도루 성공률 1위": {"stat_name": "sb_success_rate", "position": "batting"},
    # ── 투수 부문 ────────────────────────────────────────────────────────────
    # 승
    "다승왕": {"stat_name": "wins", "position": "pitching"},
    "다승 1위": {"stat_name": "wins", "position": "pitching"},
    "최다승": {"stat_name": "wins", "position": "pitching"},
    "최다 승": {"stat_name": "wins", "position": "pitching"},
    # ERA / 방어율 / 평균자책점
    "방어율왕": {"stat_name": "era", "position": "pitching"},
    "방어율 1위": {"stat_name": "era", "position": "pitching"},
    "평균자책점 1위": {"stat_name": "era", "position": "pitching"},
    "평균자책점 최저": {"stat_name": "era", "position": "pitching"},
    "최저 방어율": {"stat_name": "era", "position": "pitching"},
    "최저 평균자책점": {"stat_name": "era", "position": "pitching"},
    "ERA 1위": {"stat_name": "era", "position": "pitching"},
    "피안타율 1위": {"stat_name": "avg_against", "position": "pitching"},
    "최저 피안타율": {"stat_name": "avg_against", "position": "pitching"},
    "피안타율이 낮은": {"stat_name": "avg_against", "position": "pitching"},
    "피안타율 낮은": {"stat_name": "avg_against", "position": "pitching"},
    "이닝 소화 1위": {"stat_name": "innings_pitched", "position": "pitching"},
    "이닝 소화가 많은": {"stat_name": "innings_pitched", "position": "pitching"},
    "이닝을 많이": {"stat_name": "innings_pitched", "position": "pitching"},
    "최다 이닝": {"stat_name": "innings_pitched", "position": "pitching"},
    "완투 1위": {"stat_name": "complete_games", "position": "pitching"},
    "완투는 누가": {"stat_name": "complete_games", "position": "pitching"},
    "완투한 투수": {"stat_name": "complete_games", "position": "pitching"},
    "완봉 1위": {"stat_name": "shutouts", "position": "pitching"},
    "완봉은 누가": {"stat_name": "shutouts", "position": "pitching"},
    "완봉한 투수": {"stat_name": "shutouts", "position": "pitching"},
    # 탈삼진
    "탈삼진왕": {"stat_name": "strikeouts", "position": "pitching"},
    "탈삼진 1위": {"stat_name": "strikeouts", "position": "pitching"},
    "최다 탈삼진": {"stat_name": "strikeouts", "position": "pitching"},
    "탈삼진 가장 많이": {"stat_name": "strikeouts", "position": "pitching"},
    # 세이브
    "세이브왕": {"stat_name": "saves", "position": "pitching"},
    "세이브 1위": {"stat_name": "saves", "position": "pitching"},
    "최다 세이브": {"stat_name": "saves", "position": "pitching"},
    "세이브 가장 많이": {"stat_name": "saves", "position": "pitching"},
    # 홀드
    "홀드왕": {"stat_name": "holds", "position": "pitching"},
    "최다 홀드": {"stat_name": "holds", "position": "pitching"},
}

# 선수 이동 유형 매핑 테이블 (사용자 입력 → 표준 이동 유형)
MOVEMENT_MAPPING = {
    # FA
    "FA": "fa",
    "에프에이": "fa",
    "자유계약": "fa",
    "fa": "fa",
    # 트레이드
    "트레이드": "trade",
    "교환": "trade",
    "맞트레이드": "trade",
    # 드래프트
    "드래프트": "draft",
    "신인드래프트": "draft",
    "지명": "draft",
    "1차지명": "draft",
    # 외국인 선수
    "외국인": "foreign",
    "용병": "foreign",
    "외인": "foreign",
    # 기타
    "방출": "release",
    "웨이버": "release",
    "은퇴": "retirement",
    "현역은퇴": "retirement",
    "군보류": "military",
    "군입대": "military",
    "복귀": "return",
    "군복귀": "return",
}


def _extract_explicit_year_tokens(query: str) -> List[int]:
    """명시된 4자리 이상 연도 토큰을 범위 판정 전 그대로 추출합니다."""
    pattern = (
        r"(?<!\d)(\d{4,})(?=년|년도|시즌|\s|$|[-~～–—]\s*\d{4}|"
        r"[,，.。:：!?](?=\s|$|[가-힣A-Za-z]))"
    )
    return [int(match.group(1)) for match in re.finditer(pattern, query)]


def is_supported_season_year(year: int) -> bool:
    return 1982 <= year <= kst_today().year + 5


def build_invalid_season_year_message(year: int) -> str:
    """명시된 시즌 연도가 지원 범위를 벗어났을 때 표시할 안내입니다."""
    min_year = 1982
    max_year = kst_today().year + 5
    return (
        f"요청하신 {year}년은 KBO 시즌 조회 가능 범위 "
        f"({min_year}~{max_year}년)에 포함되지 않습니다. "
        "조회할 연도를 확인해 다시 질문해 주세요."
    )


def extract_year(query: str) -> Optional[int]:
    """질문에서 연도를 추출합니다. (4자리 및 2자리 연도 지원)"""
    current_year = kst_today().year

    # 명시된 4자리 연도는 범위 밖이어도 2자리 연도로 다시 해석하지 않습니다.
    explicit_years = _extract_explicit_year_tokens(query)
    if explicit_years:
        return next(
            (year for year in explicit_years if is_supported_season_year(year)),
            None,
        )

    # 2. 2자리 연도 패턴 ("25년", "99시즌")
    short_year_patterns = [
        r"(?<!\d)(\d{2})(?!\d)년",
        r"(?<!\d)(\d{2})(?!\d)시즌",
        r"(?<!\d)(\d{2})(?!\d)년도",
    ]

    for pattern in short_year_patterns:
        match = re.search(pattern, query)
        if match:
            short_year = int(match.group(1))
            # KBO 문맥에 따른 연도 변환 (82~99: 1900년대, 00~현재+5: 2000년대)
            if 82 <= short_year <= 99:
                return 1900 + short_year
            elif 0 <= short_year <= (current_year + 5) % 100:
                return 2000 + short_year
            # 그 외(예: "50년")는 나이 등일 수 있으므로 무시

    # 3. 상대적 연도 표현
    if re.search(r"재작년", query):
        return current_year - 2
    elif re.search(r"(작년|지난해)", query):
        return current_year - 1
    elif re.search(r"(올해|금년|이번해|이번\s*시즌|올\s*시즌)", query):
        return current_year
    elif re.search(r"내년", query):
        return current_year + 1

    return None


def extract_team(query: str) -> Optional[str]:
    """질문에서 팀명을 추출합니다."""
    # 모든 팀 이름/별칭을 체크
    for team_variant, standard_id in TEAM_MAPPING.items():
        if team_variant in query:
            return standard_id
    return None


def extract_stat_type(query: str) -> Optional[str]:
    """질문에서 통계 지표를 추출합니다."""
    for stat_variant, standard_stat in sorted(
        STAT_MAPPING.items(), key=lambda item: len(item[0]), reverse=True
    ):
        # 한 글자 또는 두 글자 약어인 경우 단어 경계 확인 (예: 'K', 'W', 'SV')
        if len(stat_variant) <= 2 and stat_variant.isupper():
            # KBO 내의 K 등은 무시하도록 단어 경계 또는 전후 맥락 확인
            pattern = rf"\b{re.escape(stat_variant)}\b"
            if re.search(pattern, query):
                return standard_stat
            continue

        if stat_variant in query:
            return standard_stat
    return None


def extract_position_type(query: str) -> Optional[str]:
    """질문에서 포지션/역할 유형(투수/타자)을 추출합니다."""
    # 1. 포지션 매핑 테이블에서 직접 매칭
    for pos_variant, standard_pos in POSITION_MAPPING.items():
        if pos_variant in query:
            return standard_pos

    # 2. 개별 포지션 코드를 통해 역추적 (batter/pitcher)
    pos_code = extract_position_code(query)
    if pos_code:
        if pos_code == "P":
            return "pitcher"
        return "batter"

    return None


def extract_position_code(query: str) -> Optional[str]:
    """질문에서 구체적인 포지션 코드(1B, SS 등)를 추출하여 표준화합니다."""
    # 1. 풀네임 및 약어 검색
    for name in POSITION_NAME_TO_CODE.keys():
        if name in query:
            return POSITION_NAME_TO_CODE[name]

    for abbr in POS_ABBR_TO_NAME.keys():
        if len(abbr) == 1 and "가" <= abbr <= "힣":
            explicit_abbreviation = re.search(
                rf"(?:포지션|수비 위치|선수 포지션)\s*[:은는이가]?\s*{re.escape(abbr)}(?![가-힣])",
                query,
            )
            if not explicit_abbreviation:
                continue
        if abbr in query:
            name = POS_ABBR_TO_NAME[abbr]
            return POSITION_NAME_TO_CODE.get(name)

    # 2. 텍스트 직접 분석 및 표준화
    # 정규표현식으로 타순+포지션 형태(예: "9번타자", "1루수") 등은 이미 위에서 처리됨
    # "타일", "지타" 같은 복합어도 처리 필요 시 standardize_position 활용 가능

    return None


def standardize_position(position_str: str) -> Optional[str]:
    """
    다양한 포지션 표현(Hanja, Hangul, Full Name)을 표준 코드("1B", "SS", "P" 등)로 변환합니다.
    예: "一" -> "1B", "타一" -> "PH", "유격수" -> "SS"
    """
    if not position_str:
        return None

    position_str = position_str.strip()

    # 1. 이미 표준 코드인 경우
    if position_str.upper() in POSITION_NAME_TO_CODE.values():
        return position_str.upper()

    # 2. 한국어 풀네임인 경우
    if position_str in POSITION_NAME_TO_CODE:
        return POSITION_NAME_TO_CODE[position_str]

    # 3. 한자/약어 처리 (baseball.py 로직 차용)
    if len(position_str) == 1:
        name = POS_ABBR_TO_NAME.get(position_str)
        if name:
            return POSITION_NAME_TO_CODE.get(name)

    if len(position_str) == 2:
        first = position_str[0]
        second = position_str[1]
        # 서브 포지션(대타, 대주자 등)이 있으면 서브 포지션을 우선시 (PH, PR)
        if first in ["타", "주", "지"] and second in POS_ABBR_TO_NAME:
            name = POS_ABBR_TO_NAME.get(first)
            if name:
                return POSITION_NAME_TO_CODE.get(name)

    # 4. 키워드 매칭
    for name, code in POSITION_NAME_TO_CODE.items():
        if name in position_str:
            return code

    return None


def extract_league_type(query: str) -> Optional[str]:
    """질문에서 리그 타입을 추출합니다."""
    # 직접적인 리그 타입 매핑 확인
    for league_variant, standard_league in LEAGUE_TYPE_MAPPING.items():
        if league_variant in query:
            return standard_league

    # 특별한 키워드로 리그 타입 추론
    # "마지막 경기"는 보통 포스트시즌(한국시리즈)을 의미
    if re.search(r"(마지막\s*경기|최종\s*경기|우승\s*경기)", query):
        return "한국시리즈"

    # "결승"이나 "우승" 관련은 한국시리즈
    if re.search(r"(결승|우승|챔피언)", query):
        return "한국시리즈"

    # 명시적으로 정규시즌이 아닌 경우 판단
    postseason_indicators = [
        r"(플레이오프|PO)",
        r"(포스트시즌)",
        r"(와일드카드)",
        r"(준\s*플레이오프)",
    ]

    for indicator in postseason_indicators:
        if re.search(indicator, query):
            return "포스트시즌"

    return None


def extract_award_type(query: str) -> Optional[str]:
    """질문에서 수상 유형을 추출합니다."""
    for award_variant, standard_award in AWARD_MAPPING.items():
        if award_variant in query:
            return standard_award

    # 수상 관련 키워드 추가 탐지
    if re.search(r"(수상|상을?\s*받|상을?\s*탔)", query):
        return "any"  # 어떤 수상이든

    return None


def extract_stat_leader(query: str) -> Optional[Dict[str, str]]:
    """통계 리더 쿼리 감지 → {"stat_name": ..., "position": ...} 반환.

    STAT_LEADER_MAPPING에 정의된 키워드(홈런왕, 다승왕 등)가 포함된 경우
    get_leaderboard 툴로 라우팅하기 위한 정보를 반환합니다.
    awards 테이블이 아닌 player_season_batting/pitching 테이블 기반이므로
    extract_award_type보다 우선 적용되어야 합니다.
    """
    for keyword, info in sorted(
        STAT_LEADER_MAPPING.items(), key=lambda item: len(item[0]), reverse=True
    ):
        if keyword in query:
            return info
    return None


def extract_movement_type(query: str) -> Optional[str]:
    """질문에서 선수 이동/이적 유형을 추출합니다."""
    movement_query = re.sub(r"1차\s*지명\s*타자", "1차지명", query)
    movement_query = re.sub(r"지명\s*타자", "", movement_query)
    for movement_variant, standard_movement in MOVEMENT_MAPPING.items():
        if movement_variant in movement_query:
            return standard_movement

    # 이적 관련 키워드 추가 탐지
    if re.search(r"(이적|영입|계약)", query):
        return "any"  # 어떤 이동이든

    return None


def extract_game_date(query: str) -> Optional[str]:
    """질문에서 경기 날짜를 추출합니다."""
    import datetime as dt

    today = kst_today()

    # 1. 상대적 날짜 표현
    if re.search(r"(어제|지난\s*경기)", query):
        return (today - dt.timedelta(days=1)).isoformat()
    elif re.search(r"(오늘|금일)", query):
        return today.isoformat()
    elif re.search(r"(그저께|그제)", query):
        return (today - dt.timedelta(days=2)).isoformat()
    elif re.search(r"(내일)", query):
        return (today + dt.timedelta(days=1)).isoformat()

    # 2. YYYY-MM-DD 또는 YYYY.MM.DD 패턴
    date_patterns = [
        r"(\d{4})[-.\/](\d{1,2})[-.\/](\d{1,2})",  # 2025-04-12, 2025/4/12
    ]

    for pattern in date_patterns:
        match = re.search(pattern, query)
        if match:
            year, month, day = match.groups()
            try:
                parsed_date = dt.date(int(year), int(month), int(day))
                return parsed_date.isoformat()
            except ValueError:
                continue

    # 3. MM월 DD일 패턴 (현재 연도 가정)
    month_day_pattern = r"(\d{1,2})월\s*(\d{1,2})일"
    match = re.search(month_day_pattern, query)
    if match:
        month, day = match.groups()
        try:
            # 현재 연도로 가정, 미래 날짜면 작년으로
            parsed_date = dt.date(today.year, int(month), int(day))
            if parsed_date > today:
                parsed_date = dt.date(today.year - 1, int(month), int(day))
            return parsed_date.isoformat()
        except ValueError:
            pass

    return None


# 외국인 선수명 목록 (2024-2025 시즌 주요 선수들)
# 모듈 로드 시 1회만 정렬하여 매 호출마다 sorted() 비용을 제거
_FOREIGN_PLAYERS: frozenset = frozenset(
    {
        # 타자
        "디아즈",
        "무니에",
        "소크라테스",
        "로사리오",
        "나바로",
        "페렐",
        "말라도나비치",
        "오리엘리",
        "수아레즈",
        "알카트라즈",
        "리베르",
        "라모스",
        "하스",
        "맥가리",
        "바나거즈",
        "루이즈",
        "무라타",
        "우싱",
        "오캬마",
        "이치히라",
        "페르난데스",
        # 투수
        "폰세",
        "플라허티",
        "하이데이",
        "드뤼",
        "윌커슨",
        "켈리",
        "반헤켄",
        "라우덴밀크",
        "울리시스",
        "멘데스",
        "가르시아",
        "반레",
        "도미",
        "바비",
        "키쇼",
        "이구치",
        "미야자키",
        "코야마",
        "리처드",
        "캐슬",
        "에스피노",
    }
)
# 긴 이름부터 매칭해야 부분 매칭 오류를 방지할 수 있으므로 길이 내림차순 정렬
_FOREIGN_PLAYERS_SORTED: list = sorted(_FOREIGN_PLAYERS, key=len, reverse=True)
_KOREAN_PARTICLES = [
    "의",
    "가",
    "은",
    "는",
    "을",
    "를",
    "이",
    "에",
    "에서",
    "로",
    "으로",
    "와",
    "과",
]
_PLAYER_NAME_PATTERNS = [
    r"(?<![\w])([가-힣]{2,4}?)(?:에서|으로|의|가|은|는|을|를|이|에|로|와|과)",
    r"(?<![\w])([가-힣]{2,4})(?=\s|$|[^가-힣])",
]
_PLAYER_NAME_COMMON_TERMS = {
    "선수",
    "타자",
    "투수",
    "순위",
    "랭킹",
    "기록",
    "기록돼",
    "기록법",
    "성적",
    "끝내기",
    "출전",
    "집계",
    "무실점",
    "자동",
    "보크",
    "여부",
    "낫아웃",
    "인필드",
    "희생번트",
    "제외돼",
    "콜드게임",
    "퀄리티",
    "스타트",
    "계산법",
    "주루방해",
    "타격방해",
    "홀드",
    "성립",
    "처리해",
    "지명",
    "경기",
    "시즌",
    "시즌별",
    "이닝",
    "이닝별",
    "타율",
    "자책점",
    "비자책점",
    "처리",
    "처리돼",
    "산식",
    "블로킹",
    "관련",
    "승리투수",
    "요건",
    "폭투",
    "포일",
    "취소되",
    "진루",
    "대타",
    "대주자",
    "퓨처스",
    "인정",
    "출루",
    "기준",
    "실책",
    "출루율",
    "방어율",
    "파울",
    "점수",
    "타순",
    "타순별",
    "구장",
    "구장별",
    "경기장",
    "비디오",
    "판독",
    "시프트",
    "최고",
    "최저",
    "가장",
    "제일",
    "상위",
    "하위",
    "전체",
    "리그",
    "야구",
    "야구장",
    "야구장별",
    "올해",
    "작년",
    "금년",
    "내년",
    "내후년",
    "지난",
    "이번",
    "다음",
    "이번주",
    "다음주",
    "지난주",
    "이번달",
    "다음달",
    "지난달",
    "이번주말",
    "다음주말",
    "금주",
    "모레",
    "주말",
    "주중",
    "평일",
    "월요일",
    "화요일",
    "수요일",
    "목요일",
    "금요일",
    "토요일",
    "일요일",
    "연휴",
    "남은",
    "프로야구",
    "요즘",
    "직전",
    "전반기",
    "후반기",
    "상반기",
    "하반기",
    "정규",
    "포스트",
    "가을야구",
    "개막전",
    "올스타전",
    "오늘자",
    "내일자",
    "팀별",
    "한국",
    "상대팀",
    "많이",
    "이긴",
    "우천",
    "선발",
    "많은",
    "예정된",
    "예측",
    "지표",
    "리그별",
    "횟수",
    "전적",
    "로테",
    "로테이션",
    "마무리",
    "후반부",
    "월드",
    "베이스",
    "볼넷",
    "평균",
    "통산",
    "개수",
    "몇개",
    "몇점",
    "몇승",
    "몇패",
    "시절",
    "때문",
    "대표내년",
    "재작년",
    "지난해",
    "역대",
    "연도별",
    "월별",
    "어제",
    "오늘",
    "내일",
    "최근",
    "현재",
    "마지막",
    "최종",
    "결승",
    "우승",
    "준우승",
    "시합",
    "대결",
    "승리",
    "패배",
    "무승부",
    "연장",
    "취소",
    "종료",
    "시작",
    "우승팀",
    "챔피언",
    "등수",
    "순위표",
    "주요",
    "선수단",
    "로스터",
    "라인업",
    "명단",
    "구단",
    "감독",
    "코치",
    "홈런",
    "안타",
    "득점",
    "실점",
    "승률",
    "세이브",
    "타점",
    "출루율",
    "장타율",
    "도루",
    "삼진",
    "타수",
    "타석",
    "등판",
    "완투",
    "조건",
    "자격",
    "규정",
    "규칙",
    "제도",
    "방법",
    "방식",
    "기준",
    "정보",
    "내용",
    "결과",
    "현황",
    "상황",
    "전망",
    "예상",
    "분석",
    "강점",
    "약점",
    "소식",
    "뉴스",
    "발표",
    "공식",
    "확정",
    "변경",
    "연기",
    "어디",
    "누구",
    "누가",
    "뭐야",
    "어디야",
    "언제",
    "어떻게",
    "왜",
    "무엇",
    "얼마",
    "몇",
    "어떤",
    "무슨",
    "정해",
    "잘했어",
    "해야",
    "낮은",
    "팀",
    "팀은",
    "팀이",
    "팀들",
    "강해",
    "이겼어",
    "이길",
    "이름",
    "용어",
    "나와",
    "뭐가",
    "개야",
    "경기야",
    "홈런왕",
    "좋은",
    "중요해",
    "계산",
    "설명",
    "이길까",
    "가능성",
    "던지려면",
    "찾는",
    "많은지",
    "투수들",
    "포수",
    "내야수",
    "외야수",
    "유격수",
    "중견수",
    "좌익수",
    "우익수",
    "올스타",
    "신인왕",
    "골든글러브",
    "외국인",
    "베스트",
    "엠브이피",
    "타이틀",
    "트레이드",
    "이적",
    "영입",
    "방출",
    "등록",
    "말소",
    "계약",
    "연봉",
    "알려줘",
    "설명해줘",
    "분석해줘",
    "비교해줘",
    "정리해줘",
    "평가해줘",
    "보여줘",
    "부탁해",
    "어딨어",
    "누구야",
    "정규시즌",
    "평균자책",
    "평균자책점",
    "포스트시즌",
    "준플레이오프",
    "플레이오프",
    "한국시리즈",
    "와일드카드",
    "얼마나",
    "어때",
    "어떠니",
    "궁금해",
    "그려줘",
    "표",
    "상대",
    "원정",
    "특정",
    "승부",
    "위가",
    "묶어서",
    "각각",
    "같은",
    "같이",
    "보면",
    "비교",
    "유형",
    "포지션",
    "비교하면",
    "데이터",
    "기준",
    "기준으",
    "통계",
    "중에",
    "있을",
    "주자",
    "좋아",
    "상황별",
    "수비",
    "흐름",
    "실책",
    "타격",
    "타격별",
    "생산성",
    "공격",
    "주루",
    "실수",
    "불펜",
    "던진",
    "홈경기",
    "계산해",
    "득점권",
    "지금",
    "일정",
    "교체",
    "초반",
    "역할",
    "차이",
    "더블플레",
    "어느",
    "쪽이",
    "중요한",
    "지명타자",
    "스트라",
    "존을",
    "승차",
    "진행돼",
    "초보",
    "보기",
    "쉽게",
    "미치",
    "영향",
    "병살",
    "병살타",
    "고의사구",
    "경우",
    "경우별",
    "크기",
    "따라",
    "폭에",
    "리드",
    "수의",
    "관계",
    "달라",
    "달라져",
    "정하고",
    "비교해",
    "희생플라",
    "인정돼",
    "남아",
    "반영되",
    "구분",
    "다른",
    "막으려면",
    "순연",
    "위치별",
    "자세",
    "바꾸",
    "연장전",
    "승부치기",
    "신인",
    "엔트리",
    "타이",
    "브레",
    "브레이커",
    "타이밍",
    "하나",
    "수가",
    "외야",
    "위치",
    "사구",
    "후보",
    "나왔",
    "번트",
    "성공률",
    "연속",
    "진출",
    "선발투수",
    "휴식일",
    "기록지",
    "순서",
    "의미",
    "클러치",
    "견제",
    "내야",
    "플라",
    "플라이",
    "선언",
    "행동",
    "등급",
    "판정",
    "운영",
    "드래프트",
    "절차",
    "국가대표",
    "잔여",
    "어린",
    "심판",
    "수신호",
    "조절법",
}
_PLAYER_NAME_INVALID_SUFFIXES = ("해줘", "해주세요", "해봐", "일까", "인가", "하면")


def _strip_player_name_particle(candidate: str) -> str:
    if candidate in _FOREIGN_PLAYERS:
        return candidate
    for particle in sorted(_KOREAN_PARTICLES, key=len, reverse=True):
        if candidate.endswith(particle) and len(candidate) > len(particle) + 1:
            return candidate[: -len(particle)]
    return candidate


def extract_player_names(query: str, limit: int = 4) -> List[str]:
    """질문에서 여러 선수명을 순서대로 추출합니다."""
    if not query or limit <= 0:
        return []

    query_normalized = query
    for particle in _KOREAN_PARTICLES:
        query_normalized = query_normalized.replace(particle, "")

    ordered_matches: List[Tuple[int, str]] = []
    foreign_player_spans: List[Tuple[int, int]] = []
    for player in _FOREIGN_PLAYERS_SORTED:
        query_matches = list(re.finditer(re.escape(player), query))
        if query_matches:
            ordered_matches.append((query_matches[0].start(), player))
            foreign_player_spans.extend(match.span() for match in query_matches)
            continue
        normalized_index = query_normalized.find(player)
        if normalized_index >= 0:
            ordered_matches.append((normalized_index, player))

    for pattern in _PLAYER_NAME_PATTERNS:
        for match in re.finditer(pattern, query):
            candidate_start, candidate_end = match.span(1)
            if any(
                candidate_start < foreign_end and candidate_end > foreign_start
                for foreign_start, foreign_end in foreign_player_spans
            ):
                continue
            ordered_matches.append((match.start(1), match.group(1)))

    ordered_matches.sort(key=lambda item: item[0])

    player_names: List[str] = []
    seen: set[str] = set()
    for _, match in ordered_matches:
        candidate = _strip_player_name_particle(match)
        if (
            candidate in seen
            or candidate in TEAM_MAPPING
            or candidate in STAT_MAPPING
            or candidate in _PLAYER_NAME_COMMON_TERMS
            or candidate.endswith(_PLAYER_NAME_INVALID_SUFFIXES)
        ):
            continue
        player_names.append(candidate)
        seen.add(candidate)
        if len(player_names) >= limit:
            break

    return player_names


def extract_player_name(query: str) -> Optional[str]:
    """
    질문에서 선수명을 추출합니다.
    한국어 이름과 외국인 선수명을 모두 인식합니다.
    """
    player_names = extract_player_names(query, limit=1)
    return player_names[0] if player_names else None


def normalize_player_name(name: str) -> str:
    """선수명을 정규화합니다. (공백 제거, 소문자 변환 등)"""
    if not name:
        return ""

    # 한국어 조사 제거
    korean_particles = [
        "의",
        "가",
        "은",
        "는",
        "을",
        "를",
        "이",
        "에",
        "에서",
        "로",
        "으로",
        "와",
        "과",
    ]
    normalized = name
    for particle in korean_particles:
        normalized = normalized.replace(particle, "")

    # 공백 제거 및 소문자 변환 (외국인 선수명 고려)
    normalized = re.sub(r"\s+", "", normalized).strip()

    return normalized


def calculate_name_similarity(name1: str, name2: str) -> float:
    """두 선수명 간의 유사도를 계산합니다. (0.0 ~ 1.0)"""
    if not name1 or not name2:
        return 0.0

    norm_name1 = normalize_player_name(name1).lower()
    norm_name2 = normalize_player_name(name2).lower()

    if norm_name1 == norm_name2:
        return 1.0

    # SequenceMatcher를 사용한 유사도 계산
    similarity = SequenceMatcher(None, norm_name1, norm_name2).ratio()

    # 부분 문자열 매칭 보너스
    if norm_name1 in norm_name2 or norm_name2 in norm_name1:
        similarity = max(similarity, 0.8)

    # 한글 이름의 경우 2글자 이상 일치하면 높은 점수
    if len(norm_name1) >= 2 and len(norm_name2) >= 2:
        if norm_name1[:2] == norm_name2[:2]:  # 성이 같은 경우
            similarity = max(similarity, 0.7)

    return similarity


def find_similar_player_names(
    query_name: str, known_players: List[str], threshold: float = 0.6
) -> List[Tuple[str, float]]:
    """
    주어진 선수명과 유사한 선수들을 찾습니다.

    Args:
        query_name: 검색할 선수명
        known_players: 알려진 선수명 목록
        threshold: 유사도 임계값 (기본값: 0.6)

    Returns:
        (선수명, 유사도) 튜플 리스트 (유사도 높은 순으로 정렬)
    """
    if not query_name or not known_players:
        return []

    similarities = []
    for player in known_players:
        similarity = calculate_name_similarity(query_name, player)
        if similarity >= threshold:
            similarities.append((player, similarity))

    # 유사도 높은 순으로 정렬
    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities


def extract_player_name_with_fuzzy_matching(
    query: str, known_players: Optional[List[str]] = None
) -> Optional[str]:
    """
    퍼지 매칭을 활용한 고급 선수명 추출.

    Args:
        query: 검색 쿼리
        known_players: 알려진 선수명 목록 (없으면 기본 추출만 수행)

    Returns:
        추출된 선수명 (가장 유사도가 높은 것)
    """
    # 1. 기본 선수명 추출
    extracted_name = extract_player_name(query)
    if not extracted_name:
        return None

    # 2. 알려진 선수 목록이 없으면 기본 추출 결과 반환
    if not known_players:
        return extracted_name

    # 3. 정확히 일치하는 선수가 있으면 반환
    if extracted_name in known_players:
        return extracted_name

    # 4. 유사한 선수명 찾기
    similar_players = find_similar_player_names(
        extracted_name, known_players, threshold=0.7
    )

    if similar_players:
        best_match, similarity = similar_players[0]
        logger.info(
            "[PlayerNameMatcher] similar player match found similarity=%.3f",
            similarity,
        )
        return best_match

    # 5. 유사한 선수가 없으면 원본 반환
    return extracted_name


def is_ranking_query(query: str) -> bool:
    """랭킹/순위 관련 질문인지 판단합니다."""
    ranking_keywords = [
        "순위",
        "랭킹",
        "상위",
        "하위",
        "1위",
        "2위",
        "3위",
        "4위",
        "5위",
        "최고",
        "최저",
        "가장",
        "제일",
        "톱",
        "TOP",
        "베스트",
        "worst",
        "명",
        "리스트",
        "목록",
    ]
    return any(keyword in query for keyword in ranking_keywords)


def is_regulation_query(query: str) -> bool:
    """규정/제도/룰 관련 질문인지 판단합니다."""
    regulation_keywords = [
        "규정",
        "제도",
        "룰",
        "규칙",
        "법",
        "가이드",
        "매뉴얼",
        "원칙",
        "시스템",
        "조항",
        "쿼터",
    ]
    return any(keyword in query for keyword in regulation_keywords)


def extract_ranking_count(query: str) -> Optional[int]:
    """순위 질문에서 요청된 개수를 추출합니다."""
    # "상위 5명", "10위까지", "톱 3" 등의 패턴
    count_patterns = [
        r"상위\s*(\d+)",
        r"(\d+)명",
        r"(\d+)위까지",
        r"톱\s*(\d+)",
        r"TOP\s*(\d+)",
        r"베스트\s*(\d+)",
    ]

    for pattern in count_patterns:
        match = re.search(pattern, query)
        if match:
            count = int(match.group(1))
            return min(count, 20)  # 최대 20명까지 제한

    # 숫자가 명시되지 않은 경우 기본값
    if is_ranking_query(query):
        return 5

    return None


def extract_entities_from_query(query: str) -> EntityFilter:
    """질문에서 모든 엔티티를 추출하여 EntityFilter 객체로 반환합니다."""
    logger.info("[EntityExtractor] Extracting entities query_chars=%d", len(query))

    entity_filter = EntityFilter()

    # 각 엔티티 추출
    explicit_years = _extract_explicit_year_tokens(query)
    entity_filter.season_year = extract_year(query)
    entity_filter.invalid_season_year = next(
        (year for year in explicit_years if not is_supported_season_year(year)),
        None,
    )
    entity_filter.team_id = extract_team(query)
    entity_filter.player_name = extract_player_name(query)
    entity_filter.stat_type = extract_stat_type(query)
    entity_filter.position_type = extract_position_type(query)
    entity_filter.position_code = extract_position_code(query)
    entity_filter.league_type = extract_league_type(query)
    entity_filter.award_type = extract_award_type(query)
    entity_filter.movement_type = extract_movement_type(query)
    entity_filter.game_date = extract_game_date(query)
    # stat_leader는 award_type보다 우선: 홈런왕/다승왕 등은 awards 테이블이 아닌
    # player_season_batting/pitching 테이블에서 조회해야 합니다.
    entity_filter.stat_leader = extract_stat_leader(query)

    # 로깅
    logger.info(
        "[EntityExtractor] Extracted entity fields year=%s team=%s player=%s stat=%s "
        "position=%s league=%s award=%s stat_leader=%s movement=%s game_date=%s position_code=%s",
        entity_filter.season_year is not None,
        entity_filter.team_id is not None,
        entity_filter.player_name is not None,
        entity_filter.stat_type is not None,
        entity_filter.position_type is not None,
        entity_filter.league_type is not None,
        entity_filter.award_type is not None,
        entity_filter.stat_leader is not None,
        entity_filter.movement_type is not None,
        entity_filter.game_date is not None,
        entity_filter.position_code is not None,
    )

    return entity_filter


def convert_to_db_filters(entity_filter: EntityFilter) -> Dict[str, Any]:
    """EntityFilter를 데이터베이스 검색용 필터 딕셔너리로 변환합니다."""
    filters: Dict[str, Any] = {}

    # 시즌 연도 필터
    if entity_filter.season_year:
        filters["season_year"] = entity_filter.season_year

    # 팀 필터
    if entity_filter.team_id:
        filters["team_id"] = entity_filter.team_id

    # 리그 타입 필터 (특정 리그가 감지된 경우에만 적용)
    if entity_filter.league_type:
        filters["meta.league"] = entity_filter.league_type

    # 수상 유형 필터
    if entity_filter.award_type and entity_filter.award_type != "any":
        filters["meta.award_type"] = entity_filter.award_type
        # 수상 관련 질문은 awards 테이블에서 검색
        filters["source_table"] = "awards"

    # 선수 이동 유형 필터
    if entity_filter.movement_type and entity_filter.movement_type != "any":
        filters["meta.movement_type"] = entity_filter.movement_type
        # 이동 관련 질문은 player_movements 테이블에서 검색
        filters["source_table"] = "player_movements"

    # 경기 날짜 필터
    if entity_filter.game_date:
        filters["meta.game_date"] = entity_filter.game_date

    # 포지션별 테이블 필터링 (다른 필터가 없을 때만)
    if "source_table" not in filters:
        if entity_filter.position_type == "pitcher":
            filters["source_table"] = "player_season_pitching"
        elif entity_filter.position_type == "batter":
            filters["source_table"] = "player_season_batting"

    return filters


def enhance_search_strategy(query: str) -> Dict[str, Any]:
    """
    질문을 분석하여 검색 전략을 결정합니다.

    Returns:
        strategy: 검색 전략과 파라미터를 포함한 딕셔너리
    """
    entity_filter = extract_entities_from_query(query)
    db_filters = convert_to_db_filters(entity_filter)

    # 규정 관련 질문이면 특정 테이블 및 메타데이터 필터링 해제 (문서 검색 허용)
    if is_regulation_query(query):
        logger.info(
            "[EntityExtractor] Regulation query detected; unsetting restrictive filters query_chars=%d",
            len(query),
        )
        db_filters.pop("source_table", None)
        db_filters.pop("meta.movement_type", None)
        db_filters.pop("meta.award_type", None)

    strategy = {
        "entity_filter": entity_filter,
        "db_filters": db_filters,
        "is_ranking_query": is_ranking_query(query),
        "ranking_count": extract_ranking_count(query),
        "search_limit": 15,  # 기본 검색 제한
    }

    # 랭킹 쿼리인 경우 검색 제한 증가
    if strategy["is_ranking_query"]:
        strategy["search_limit"] = max(20, (strategy["ranking_count"] or 5) * 3)

    # 특정 선수에 대한 질문인 경우 검색 제한 감소
    if entity_filter.player_name:
        strategy["search_limit"] = 10

    logger.info(
        "[EntityExtractor] Search strategy prepared ranking=%s search_limit=%d filter_keys=%s",
        strategy["is_ranking_query"],
        strategy["search_limit"],
        sorted(strategy["db_filters"]),
    )

    return strategy
