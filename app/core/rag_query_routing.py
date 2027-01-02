"""RAG 질의 분류, 에이전트 패스트패스 휴리스틱 및 일반 대화 응답 모듈."""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

_FORCE_AGENT_FAST_PATH_KEYWORDS = (
    "홈런왕",
    "홈런 1위",
    "최다 홈런",
    "최다홈런",
    "최다안타",
    "안타왕",
    "안타 1위",
    "승률 흐름",
    "현재 순위",
    "상대 전적",
    "상대전적",
    "유독 꼬이",
    "수비 실책",
    "실책 때문에",
    "같은 포지션",
)
_FORCE_TEAM_ANALYSIS_FAST_PATH_KEYWORDS = (
    "팀 타율",
    "팀 평균자책점",
    "팀 평균자책",
    "팀 era",
    "타선",
    "마운드",
    "선발진",
    "선발",
    "불펜",
    "홈런 생산력",
    "도루",
    "주루",
    "가을야구",
    "플레이오프",
    "플옵",
    "홈 경기",
    "원정 경기",
    "승패 흐름",
    "순위와 승패",
    "패턴",
    "최근",
    "5경기",
    "10경기",
    "흐름",
    "득점",
    "강점",
    "약점",
    "전력",
    "상태",
    "페이스",
    "폼",
    "가능성",
    "무너진",
    "대표 경기",
    "최다 득점",
    "역전승",
    "리드를 지킨",
    "중심타선",
)
_FORCE_PLAYER_FAST_PATH_KEYWORDS = (
    "시즌 성적",
    "주요 기록",
    "기록도",
    "강점",
    "약점",
    "같은 포지션",
    "타자야",
    "투수야",
    "타율",
    "ops",
    "홈런",
    "안타",
    "타점",
    "도루",
    "출루율",
    "장타율",
    "평균자책",
    "평균 자책",
    "era",
    "whip",
    "다승",
    "세이브",
    "홀드",
    "탈삼진",
)


# --- Intent-branching keyword sets (frozenset for O(1) lookup) ---
# 각 메서드(`_is_statistical_query`, `_is_regulation_query`, `_is_game_query`,
# `_is_game_flow_narrative_query`, `_is_general_conversation`)가 매 요청마다
# 키워드 list를 새로 만들지 않도록 모듈 레벨 상수로 추출.
# 모두 query.lower() 기준으로 substring match에 사용된다.
_STAT_CHITCHAT_KEYWORDS = frozenset(
    {
        "안녕",
        "누구",
        "좋아해",
        "응원",
        "날씨",
        "어때",
        "뭐해",
        "어디",
        "언제",
        "왜",
        "어떻게",
        "고마워",
        "미안",
        "반가워",
        "잘가",
        "소개",
        "설명",
        "도움",
        "기능",
        "사용법",
    }
)
_STATISTICAL_KEYWORDS = frozenset(
    {
        "타율",
        "홈런",
        "타점",
        "득점",
        "ops",
        "era",
        "방어율",
        "whip",
        "승",
        "패",
        "세이브",
        "홀드",
        "삼진",
        "볼넷",
        "출루율",
        "장타율",
        "wrc+",
        "war",
        "fip",
        "babip",
        "몇위",
        "순위",
        "1위",
        "최고",
        "상위",
        "리더",
        "기록",
        "통계",
        "성적",
        "몇개",
        "몇점",
        "얼마나",
        "vs",
        "대",
        "비교",
        "누가",
        "더",
        "뛰어난",
        "우수한",
        "좋은",
        "맞대결",
    }
)
_STAT_SPECIFIC_REQUEST_WORDS = frozenset(
    {
        "알려줘",
        "궁금",
        "얼마",
        "몇",
        "는",
        "은",
        "의",
    }
)
_STAT_CORE_INDICATORS = frozenset(
    {
        "타율",
        "홈런",
        "ops",
        "era",
        "방어율",
    }
)
# 규정 청크가 저장된 source_table 목록. similarity_search의 source_table_in 필터에 사용.
_REGULATION_SOURCES: frozenset[str] = frozenset(
    {
        "markdown_docs",
        "kbo_regulations",
        "kbo_definitions",
    }
)
_GAME_KEYWORDS = frozenset(
    {
        "경기",
        "게임",
        "박스스코어",
        "스코어",
        "결과",
        "이닝별",
        "이닝별 득점",
        "몇 점",
        "7회",
        "8회",
        "9회",
        "연장",
        "오늘",
        "어제",
        "내일",
        "날짜",
        "언제",
        "몇일",
        "며칠",
        "vs",
        "대",
        "맞대결",
        "직접대결",
        "상대전적",
        "시리즈",
        "승부",
        "이겼",
        "졌",
        "무승부",
        "점수",
        "승리",
        "패배",
        "홈",
        "원정",
        "away",
        "home",
        "구장에서",
        "에서",
        "몇점",
        "득점",
        "실점",
        "타점",
        "안타",
        "홈런친",
        "투구",
        "선발",
        "등판",
        "세이브",
        "홀드",
        "승",
        "패",
    }
)
# Game query 보조: 날짜 패턴 (미리 컴파일)
_GAME_DATE_PATTERNS = (
    re.compile(r"\d{4}-\d{1,2}-\d{1,2}"),  # 2025-10-15
    re.compile(r"\d{1,2}/\d{1,2}"),  # 10/15
    re.compile(r"\d{1,2}월\s*\d{1,2}일"),  # 10월 15일
    re.compile(r"오늘|어제|내일|모레|그저께"),
)
# Game query 보조: 팀 vs 팀 (case-insensitive, 미리 컴파일)
_GAME_TEAM_VS_PATTERN = re.compile(
    r"(KIA|HT|LG|DB|DO|OB|두산|LT|롯데|SS|삼성|KH|KI|WO|NX|키움|HH|한화|KT|NC|SSG|SK)"
    r".*(vs|대|vs\.|대전|맞대결).*"
    r"(KIA|HT|LG|DB|DO|OB|두산|LT|롯데|SS|삼성|KH|KI|WO|NX|키움|HH|한화|KT|NC|SSG|SK)",
    re.IGNORECASE,
)
_GAME_FLOW_NARRATIVE_KEYWORDS = frozenset(
    {
        "경기 흐름",
        "흐름 요약",
        "승부처",
        "언제 갈렸어",
        "언제 갈렸",
        "역전",
        "동점 흐름",
        "초중후반 득점",
        "득점 양상",
    }
)
_GENERAL_BASEBALL_KEYWORDS = frozenset(
    {
        "ops",
        "wrc+",
        "war",
        "era",
        "whip",
        "babip",
        "fip",
        "골든글러브",
        "fa",
        "신인왕",
        "mvp",
        "타율",
        "방어율",
        "출루율",
        "장타율",
        "자책점",
        "세이브",
        "홀드",
        "승리투수",
        "뜻",
        "의미",
        "정의",
        "계산",
        "어떻게",
        "무엇",
        "기준",
        # 통계 질문 키워드 추가
        "홈런",
        "타점",
        "득점",
        "승",
        "패",
        "삼진",
        "볼넷",
        "몇위",
        "순위",
        "1위",
        "최고",
        "상위",
        "리더",
        "기록",
        "통계",
        "성적",
        "몇개",
        "몇점",
        "얼마나",
        "얼마",
        "vs",
        "대",
        "비교",
        "누가",
        "더",
        "뛰어난",
        "우수한",
        "좋은",
        "맞대결",
        "시즌",
        "년",
        "연도",
    }
)
_GENERAL_CONVERSATION_KEYWORDS = frozenset(
    {
        "안녕",
        "누구",
        "좋아해",
        "응원",
        "날씨",
        "어때",
        "뭐해",
        "고마워",
        "미안",
        "반가워",
        "잘가",
        "소개",
        "도움",
        "기능",
        "사용법",
    }
)


def is_statistical_query(
    query: str,
    entity_filter: Any,
    *,
    log: Optional[logging.Logger] = None,
) -> bool:
    """질문이 구체적인 통계 조회인지 판단합니다."""
    active_logger = log or logger
    query_lower = query.lower()

    # 1단계: 일반 대화인지 확인 (우선순위 높음)
    is_chitchat = any(keyword in query_lower for keyword in _STAT_CHITCHAT_KEYWORDS)
    if is_chitchat and not any(
        keyword in query_lower for keyword in _STATISTICAL_KEYWORDS
    ):
        return False

    # 2단계: 통계 키워드 확인
    has_stat_keywords = any(keyword in query_lower for keyword in _STATISTICAL_KEYWORDS)

    # 3단계: 구체적인 데이터 요청인지 확인
    has_specific_request = (
        entity_filter.player_name
        or entity_filter.stat_type
        or "년" in query
        or any(word in query_lower for word in _STAT_SPECIFIC_REQUEST_WORDS)
        or "?" in query
        or "몇" in query
        or "어떻게" in query
        or any(stat in query_lower for stat in _STAT_CORE_INDICATORS)
    )

    result = bool(has_stat_keywords and has_specific_request)

    if active_logger.isEnabledFor(logging.DEBUG):
        active_logger.debug(
            "[RAG] _is_statistical_query debug: query_chars=%d, "
            "has_stat_keywords=%s, has_specific_request=%s, "
            "has_player_name=%s, has_stat_type=%s, result=%s",
            len(query),
            has_stat_keywords,
            has_specific_request,
            bool(entity_filter.player_name),
            bool(entity_filter.stat_type),
            result,
        )
    return result


def is_game_query(query: str) -> bool:
    """질문이 경기 데이터 관련인지 판단합니다."""
    query_lower = query.lower()
    has_game_keywords = any(keyword in query_lower for keyword in _GAME_KEYWORDS)
    has_date_pattern = any(p.search(query_lower) for p in _GAME_DATE_PATTERNS)
    has_team_vs_pattern = bool(_GAME_TEAM_VS_PATTERN.search(query))
    return has_game_keywords or has_date_pattern or has_team_vs_pattern


def is_game_flow_narrative_query(query: str) -> bool:
    """경기 흐름·승부처 서술형 질문인지 판단합니다."""
    query_lower = query.lower()
    return any(keyword in query_lower for keyword in _GAME_FLOW_NARRATIVE_KEYWORDS)


def should_force_agent_fast_path(query: str, entity_filter: Any) -> bool:
    """전용 DB 도구가 있는 질문은 RAG 임베딩 비용 없이 에이전트 경로를 우선합니다."""
    if getattr(entity_filter, "stat_leader", None):
        return True
    query_lower = query.lower()
    if (
        getattr(entity_filter, "player_name", None)
        and not getattr(entity_filter, "team_id", None)
        and any(keyword in query_lower for keyword in _FORCE_PLAYER_FAST_PATH_KEYWORDS)
    ):
        return True
    if getattr(entity_filter, "team_id", None) and any(
        keyword in query_lower for keyword in _FORCE_TEAM_ANALYSIS_FAST_PATH_KEYWORDS
    ):
        return True
    return any(keyword in query_lower for keyword in _FORCE_AGENT_FAST_PATH_KEYWORDS)


def is_general_conversation(query: str) -> bool:
    """야구/통계와 무관한 일반 대화인지 판단합니다."""
    query_lower = query.lower()
    if any(keyword in query_lower for keyword in _GENERAL_BASEBALL_KEYWORDS):
        return False
    return any(keyword in query_lower for keyword in _GENERAL_CONVERSATION_KEYWORDS)


_KNOWLEDGE_RESPONSES: Dict[str, str] = {
    "ops": "OPS는 출루율(OBP)과 장타율(SLG)을 더한 값입니다.\n- 계산법: OPS = 출루율 + 장타율\n- 좋은 OPS: 0.800 이상\n- 뛰어난 OPS: 0.900 이상\n- 최고 수준 OPS: 1.000 이상\n\nOPS는 타자의 종합적인 공격력을 나타내는 대표적인 지표입니다.",
    "wrc+": "wRC+는 가중출루율을 기반으로 한 공격력 지표입니다.\n- 100이 평균 (리그 평균 대비 100%)\n- 120이면 리그 평균보다 20% 우수\n- 80이면 리그 평균보다 20% 부족\n\nwRC+는 볼파크와 리그 환경을 보정한 정확한 공격력 지표입니다.",
    "war": "WAR(Wins Above Replacement)는 대체 선수 대비 승수 기여도입니다.\n- WAR 2: 평균 주전급\n- WAR 5: 올스타급\n- WAR 8+: MVP급\n\nWAR은 선수의 종합적인 가치를 하나의 숫자로 나타내는 가장 포괄적인 지표입니다.",
    "era": "ERA(자책점평균)는 투수가 9이닝당 내주는 자책점 수입니다.\n- 계산법: (자책점 × 9) ÷ 투구이닝\n- 좋은 ERA: 4.00 미만\n- 뛰어난 ERA: 3.00 미만\n- 최고 수준 ERA: 2.50 미만",
    "whip": "WHIP는 투수가 이닝당 내주는 안타와 볼넷의 합계입니다.\n- 계산법: (피안타 + 볼넷) ÷ 투구이닝\n- 좋은 WHIP: 1.30 미만\n- 뛰어난 WHIP: 1.20 미만\n- 최고 수준 WHIP: 1.10 미만",
}

_CONVERSATION_RESPONSES: Dict[str, str] = {
    "안녕": "안녕하세요! 저는 KBO 리그 데이터 분석가 BEGA입니다. KBO 야구 통계에 대해 궁금한 것이 있으시면 언제든 물어보세요!",
    "누구": "저는 KBO 리그 전문 데이터 분석가 'BEGA'입니다. 한국 프로야구의 각종 통계와 기록을 정확하게 분석해드립니다.",
    "좋아": "네, 저는 야구를 정말 좋아합니다! 특히 KBO 리그의 흥미진진한 경기와 선수들의 기록을 분석하는 것이 제 전문 분야입니다.",
    "응원": "저는 모든 KBO 팀을 공정하게 분석합니다! 어떤 팀을 응원하시든 정확하고 객관적인 데이터를 제공해드릴게요.",
    "날씨": "죄송하지만 날씨 정보는 제공하지 않습니다. 저는 KBO 야구 통계 전문 분석가입니다. 야구 관련 질문이 있으시면 언제든 물어보세요!",
    "도움": "저는 다음과 같은 도움을 드릴 수 있습니다:\n- 선수 개인 통계 조회\n- 팀별 순위 및 기록 분석\n- 야구 지표 설명\n- KBO 리그 역사적 기록 비교\n\n궁금한 야구 통계가 있으시면 언제든 말씀해주세요!",
    "기능": "제 주요 기능은 다음과 같습니다:\n1. 선수 개인 성적 분석 (타율, 홈런, ERA 등)\n2. 팀 순위 및 리더보드 조회\n3. 고급 야구 지표 계산 및 설명\n4. 시즌별, 연도별 기록 비교\n\n구체적인 야구 통계 질문을 해보세요!",
}

_DEFAULT_CONVERSATION_RESPONSE = """안녕하세요! 저는 KBO 리그 데이터 분석가 'BEGA'입니다.

KBO 야구와 관련된 다음과 같은 질문들을 도와드릴 수 있습니다:
- "2025년 김도영 타율은?"
- "홈런왕 TOP 5는?"
- "LG 트윈스 주요 선수는?"
- "OPS가 뭐야?"

야구 통계에 대해 궁금한 것이 있으시면 언제든 물어보세요!"""


def build_general_conversation_result(
    query: str,
    *,
    log: Optional[logging.Logger] = None,
) -> Dict[str, Any]:
    """일반 대화 및 기본 야구 지표 설명 응답을 생성합니다."""
    active_logger = log or logger
    active_logger.info("[RAG] Handling general conversation query_chars=%d", len(query))
    query_lower = query.lower()

    for keyword, response in _KNOWLEDGE_RESPONSES.items():
        if keyword in query_lower:
            return {
                "answer": response,
                "citations": [],
                "intent": "knowledge_explanation",
                "retrieved": [],
                "strategy": "knowledge_handler",
                "verified": True,
            }

    for keyword, response in _CONVERSATION_RESPONSES.items():
        if keyword in query_lower:
            return {
                "answer": response,
                "citations": [],
                "intent": "general_conversation",
                "retrieved": [],
                "strategy": "conversation_handler",
                "verified": True,
            }

    active_logger.info(
        "[RAG] _handle_general_conversation fallback query_chars=%d", len(query)
    )
    return {
        "answer": _DEFAULT_CONVERSATION_RESPONSE,
        "citations": [],
        "intent": "general_conversation",
        "retrieved": [],
        "strategy": "conversation_handler",
        "verified": True,
    }
