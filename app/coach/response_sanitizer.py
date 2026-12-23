"""Response sanitization, entity grounding, language polish, and output guards for AI Coach.

Extracted from ``app/routers/coach.py``. Re-exported from there so existing
callers and tests keep working unchanged. Helpers that still live in the router
are looked up on it at call time, which avoids circular imports.
"""

from __future__ import annotations

from copy import deepcopy
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from ..core.coach_grounding import (
    _collect_response_text_segments,
    collect_numeric_tokens,
)
from .deterministic import (
    _build_deterministic_coach_response,
    _build_deterministic_headline,
    _build_deterministic_markdown,
)
from .evidence_assessment import (
    _is_completed_review,
    _is_scheduled_partial_context,
)
from .evidence_collector import _clean_summary_text, _normalize_name_token
from .models import GameEvidence


def _router():
    from ..routers import coach as _coach

    return _coach


def _collect_allowed_entity_names(
    evidence: GameEvidence,
    tool_results: Dict[str, Any],
) -> Set[str]:
    names: Set[str] = {
        evidence.home_team_name,
        evidence.away_team_name,
        evidence.home_team_code,
        evidence.away_team_code or "",
    }
    for name in [
        evidence.home_pitcher,
        evidence.away_pitcher,
        *evidence.home_lineup,
        *evidence.away_lineup,
    ]:
        normalized = _normalize_name_token(name)
        if normalized:
            names.add(normalized)
    for team_key in ("home", "away"):
        summary = tool_results.get(team_key, {}).get("summary", {})
        for bucket in ("top_batters", "top_pitchers"):
            for item in summary.get(bucket, [])[:8]:
                normalized = _normalize_name_token(item.get("player_name"))
                if normalized:
                    names.add(normalized)
        form_signals = tool_results.get(team_key, {}).get("player_form_signals", {})
        for bucket in ("batters", "pitchers"):
            for item in form_signals.get(bucket, [])[:4]:
                normalized = _normalize_name_token(item.get("player_name"))
                if normalized:
                    names.add(normalized)
    # All WPA clutch moments (not just top 6) for broader coverage
    clutch_moments = _router()._clutch_moments(tool_results)
    for item in clutch_moments:
        for key in ("batter_name", "pitcher_name"):
            normalized = _normalize_name_token(item.get(key))
            if normalized:
                names.add(normalized)
    # Head-to-head matchup player names (starting pitchers, key batters)
    matchup = tool_results.get("matchup", {}) or {}
    for game in (matchup.get("games") or [])[:10]:
        if isinstance(game, dict):
            for key in (
                "home_pitcher",
                "away_pitcher",
                "player_name",
                "batter_name",
                "pitcher_name",
                "winning_pitcher",
                "losing_pitcher",
                "save_pitcher",
            ):
                normalized = _normalize_name_token(game.get(key))
                if normalized:
                    names.add(normalized)
    for item in evidence.summary_items:
        for token in _collect_grounding_candidates(str(item or "")):
            if token in COMMON_ENTITY_STOPWORDS or token in ENGLISH_ENTITY_STOPWORDS:
                continue
            names.add(token)
    return {name for name in names if name}


COMMON_ENTITY_STOPWORDS = {
    "정규시즌",
    "포스트시즌",
    "한국시리즈",
    "와일드카드",
    "준플레이오프",
    "플레이오프",
    "선발",
    "불펜",
    "타선",
    "라인업",
    "최근",
    "경기",
    "분석",
    "브리핑",
    "시리즈",
    "실데이터",
    "관전",
    "포인트",
    "리그",
    "평균",
    "상태",
    "공격력",
    "경기력",
    "장타력",
    "수비력",
    "기동력",
    "집중력",
    "박진감",
    "선발진",
    "선취점",
    "소화력",
    "소화해",
    "연장전",
    "최하위",
    "반격할",
    "최소한",
    "유사한",
    "유사해",
    "고위험",
    "저위험",
    "부족으",
    "공개될",
}
ENGLISH_ENTITY_STOPWORDS = {
    "Raw",
    "JSON",
    "Coach",
    "Note",
    "Home",
    "Away",
    "Matchup",
    "Recent",
    "Season",
    "Series",
    "Regular",
    "Postseason",
}
GENERIC_ENTITY_ROLE_PREFIXES = ("선수", "타자", "투수")
PLAYER_CONTEXT_KEYWORDS = (
    "승부처",
    "타석",
    "타자",
    "투수",
    "선발",
    "불펜",
    "라인업",
    "타순",
    "출루",
    "장타",
    "홈런",
    "안타",
    "타격",
    "타격감",
    "구위",
    "등판",
    "실점",
    "삼진",
    "볼넷",
    "OPS",
    "ERA",
    "WPA",
    "클러치",
    "폼",
    "마운드",
)
PLAYER_NAME_PRECEDING_CUES = (
    "결승타",
    "결승포",
    "결승홈런",
    "적시타",
    "홈런",
    "안타",
    "타점",
    "장타",
    "출루",
    "선발",
    "불펜",
    "타자",
    "투수",
    "포수",
    "내야수",
    "외야수",
    "대타",
    "대주자",
)
PLAYER_NAME_FOLLOWING_CUES = (
    "OPS",
    "wRC+",
    "타석",
    "장타",
    "출루",
    "홈런",
    "안타",
    "타점",
    "볼넷",
    "삼진",
    "컨디션",
    "폼",
    "중심",
    "대응",
    "출전",
    "등판",
    "공략",
)
KOREAN_SURNAME_PATTERN = (
    "김|이|박|최|정|강|조|윤|장|임|한|오|서|신|권|황|안|송|류|전|고|문|양|"
    "손|배|백|허|유|남|심|노|하|곽|성|차|주|우|구|민|진|지|엄|채|원|천|"
    "방|공|현|함|변|염|여|추|도|소|석|선|설|마|길|표|명|기|반|왕|금|옥|"
    "육|인|맹|제|모|온|계|탁|국|연|어|은|편|용|예|경|봉|사|부|황보|독고|"
    "제갈|서문|남궁"
)
KOREAN_PLAYER_NAME_BASE_RE = re.compile(rf"^(?:{KOREAN_SURNAME_PATTERN})[가-힣]{{2}}$")
ENGLISH_PLAYER_NAME_RE = re.compile(r"\b[A-Z][a-z]{2,}\b")
KOREAN_PARTICLE_SUFFIXES = (
    "이",
    "가",
    "은",
    "는",
    "을",
    "를",
    "와",
    "과",
    "도",
    "만",
    "의",
    "에",
    "께",
    "로",
)
ENTITY_REPLACEMENT_SUFFIXES = (
    "으로",
    "에게",
    "께",
    "이",
    "가",
    "은",
    "는",
    "을",
    "를",
    "와",
    "과",
    "도",
    "만",
    "의",
    "에",
    "로",
)
TEAM_CODE_SUFFIXES = tuple(dict.fromkeys(KOREAN_PARTICLE_SUFFIXES + ("보다",)))
TEAM_DISPLAY_ALIASES_BY_CODE: Dict[str, Tuple[str, ...]] = {
    "KIA": ("기아",),
    "LG": ("LG",),
    "SSG": ("SSG", "SK"),
    "NC": ("NC",),
    "DB": ("두산",),
    "KT": ("KT",),
    "LT": ("롯데",),
    "SS": ("삼성",),
    "HH": ("한화",),
    "KH": ("키움", "넥센"),
}
ENTITY_SUFFIX_PLACEHOLDERS = {
    "으로": "핵심 선수로",
    "에게": "핵심 선수에게",
    "께": "핵심 선수께",
    "이": "핵심 선수가",
    "가": "핵심 선수가",
    "은": "핵심 선수는",
    "는": "핵심 선수는",
    "을": "핵심 선수를",
    "를": "핵심 선수를",
    "와": "핵심 선수와",
    "과": "핵심 선수와",
    "도": "핵심 선수도",
    "만": "핵심 선수만",
    "의": "핵심 선수의",
    "에": "핵심 선수에",
    "로": "핵심 선수로",
}
PLACEHOLDER_LITERAL_PATTERN = re.compile(
    r"(?:\bNone%|\bNone\b|\bN/A\b|\bn/a\b|\bnull\b|\bundefined\b|\bNaN\b|\bnan\b)"
)
TEAM_ZERO_RECORD_PLACEHOLDER_PATTERN = re.compile(
    r"([가-힣A-Za-z]{2,})\s*0승\s*0패(?=\s*/|\s*$)"
)
ZERO_RECORD_PLACEHOLDER_PATTERN = re.compile(r"0승\s*0패")
DUPLICATE_PLACEHOLDER_PHRASE_PATTERN = re.compile(r"데이터 부족(?:와|과)\s*데이터 부족")
UNSUPPORTED_RECENT_FORM_CLAUSE_PATTERN = re.compile(
    r"[^,.!?\n]*최근\s*(?:경기|흐름)[^,.!?\n]*"
    r"(?:승리|패배|연승|연패|승패|상승세|하락세|호조|부진)[^,.!?\n]*(?:[,.!?]\s*|$)"
)
UNSUPPORTED_RECENT_FORM_REPLACEMENTS = (
    (
        re.compile(r"최근 경기에서 승리를 거두지 못하고 있으며,\s*"),
        "최근 흐름 근거가 부족하며 ",
    ),
    (
        re.compile(r"최근 경기에서 승리를 거두지 못해도\s*"),
        "최근 흐름 근거가 부족하지만 ",
    ),
    (
        re.compile(r"최근 경기에서 연패 흐름이라도\s*"),
        "최근 흐름 근거가 부족하지만 ",
    ),
    (
        re.compile(r"최근 흐름이 하락세라\s*"),
        "최근 흐름 근거가 부족하며 ",
    ),
    (
        re.compile(r"최근 흐름이 상승세라\s*"),
        "최근 흐름 근거가 부족하며 ",
    ),
)
NON_KOREAN_CJK_PATTERN = re.compile(r"[\u4E00-\u9FFF]+")
LANGUAGE_ARTIFACT_REPLACEMENTS = (
    ("정규시즌开幕", "정규시즌 개막"),
    ("대구개막", "대구 개막"),
    ("중盤", "중반"),
    ("中盤", "중반"),
    ("也无法 확인하여", "도 확인할 수 없어"),
    ("也无法", "도"),
    ("开幕", "개막"),
)
SCHEDULED_PARTIAL_TONE_REPLACEMENTS = (
    ("압도적 득실 마진", "뚜렷한 득실 마진"),
    ("압도적인 득실 마진", "뚜렷한 득실 마진"),
    ("압도적 우위", "뚜렷한 우세 흐름"),
    ("압도적인 우위", "우세 흐름"),
    ("압도적인 최근 승리 흐름", "뚜렷한 최근 우세 흐름"),
    ("압도적인 승리 흐름", "뚜렷한 우세 흐름"),
    ("압도적인 최근 흐름", "뚜렷한 최근 우세 흐름"),
    ("압도적인 득실 마진 우위", "뚜렷한 득실 마진 우위"),
    ("압도적으로 높습니다.", "확연히 앞섭니다."),
    ("압도적인 우위를 점하며", "우세 흐름을 보이며"),
    ("압도적인 우위로", "우세 흐름으로"),
    ("뚜렷한 우세 흐름는 명확하나", "우세 흐름은 확인되나"),
    ("우위는 명확하나", "우세 흐름은 확인되나"),
    ("승리 가능성을 높이지만", "우세 흐름을 뒷받침하지만"),
    ("승리 가능성을 높입니다.", "우세 흐름을 뒷받침합니다."),
    ("승리 가능성을 높일 수 있습니다.", "우세 흐름을 뒷받침할 수 있습니다."),
    ("실제 경기 결과에 영향을 줄 수 있습니다.", "경기 흐름에 영향을 줄 수 있습니다."),
    ("유리세를 확보했습니다.", "우세 흐름을 보입니다."),
    ("유리세를 점하고 있으나", "우세 흐름을 보이고 있으나"),
    ("유리세를 점하고", "우세 흐름을 보이며"),
    ("유리세를 확보", "우세 흐름을 보임"),
    ("유리세 확보", "우세 흐름"),
    ("유리세", "우세 흐름"),
    ("승기를 잡아야 합니다.", "우세 흐름을 이어가야 합니다."),
    ("승기를 잡아야", "우세 흐름을 이어가야"),
    ("우세한 흐름을 보입니다.", "우세 흐름을 보입니다."),
    ("경기 전 유리세", "경기 전 우세 흐름"),
)
SCHEDULED_REVIEW_LANGUAGE_REPLACEMENTS = (
    ("WPA/PA", "운영 지표"),
    ("선발 대결 분석 불가능합니다", "선발 맞대결은 발표 이후 보강해야 합니다"),
    ("선발 대결 분석 불가능", "선발 맞대결은 발표 이후 보강 필요"),
    ("선발 정보가 완전히 확정되지 않아", "공식 선발 발표 전이라"),
    ("선발 정보가 확정되지 않아", "공식 선발 발표 전이라"),
    ("선발 정보가 완전히 확정되지 않았습니다", "공식 선발 발표 전입니다"),
    ("선발 정보가 확정되지 않았습니다", "공식 선발 발표 전입니다"),
    ("선발 미확정으로", "공식 선발 발표 전이라"),
    ("선발 미발표로", "공식 선발 발표 전이라"),
    ("선발 미확정", "공식 선발 발표 전"),
    ("선발 미발표", "공식 선발 발표 전"),
    ("핵심 선수 활용", "핵심 전력 운용"),
    ("승부처로 작용했으나", "승부 변수로 볼 수 있으나"),
    ("승부처로 작용했지만", "승부 변수로 남지만"),
    ("클러치 성과", "승부처 대응"),
    ("승부처 대응가", "승부처 대응이"),
    ("클러치", "승부처"),
    ("WPA 변동", "운영 변동"),
    ("WPA", "운영 지표"),
    ("초반 선취점 이후", "초반 흐름에서"),
    ("초반 리드를 확보했으나", "초반 흐름을 선점하고 있으나"),
    ("우세를 보였으나", "우세 흐름을 보이고 있으나"),
    ("전환할 수 있었습니다.", "전환할 수 있습니다."),
    ("중요했습니다.", "중요한 변수입니다."),
    ("관전자에게는", "관전 포인트로는"),
)
SCHEDULED_USER_FACING_REPLACEMENTS = (
    ("하이 레버리지", "접전 후반"),
    ("고레버리지", "접전 후반"),
    ("운영 변수", "경기 후반 변수"),
    ("승부처", "핵심 구간"),
    ("불펜 핵심 선수", "불펜 핵심 자원"),
    ("최근 WPA 변동", "최근 운영 지표"),
    ("최근 운영 변동", "최근 운영 지표"),
    ("데이터 결여", "데이터 부족"),
    ("후반전 대응력", "경기 후반 대응력"),
    ("비교 불가능", "비교가 어렵습니다"),
    ("전략 비교 미가능", "전략 비교가 어렵습니다"),
    ("## 결과 진단", "## 코치 판단"),
    ("## 결과를 가른 이유", "## 왜 중요한가"),
    ("## 다시 볼 장면", "## 체크 포인트"),
    ("불펜 비중에 대한 공식 데이터가 없어", "불펜 운용 관련 공식 데이터가 없어"),
    ("불펜 비중 데이터가 없으며", "불펜 운용 데이터가 부족하며"),
    ("불펜 비중 데이터가 결여됨", "불펜 운용 데이터가 부족함"),
    ("불펜 비중 데이터가 결여되어", "불펜 운용 근거가 제한돼"),
    ("불펜 비중이 데이터 부족으로", "불펜 운용 근거가 제한돼"),
    ("불펜 비중이 데이터 부족", "불펜 운용 근거가 제한적"),
    ("비교 불가하다", "비교가 어렵다"),
    ("비교할 수 없다", "비교가 어렵다"),
    ("판단을 할 수 없다", "판단이 어렵다"),
    ("판단할 수 없다", "판단이 어렵다"),
    ("실제로 어떻게 활용되는지", "실제로 어떻게 쓰이는지"),
    ("실제로 어떻게 쓰이는지 확인한다.", "실제로 어떻게 쓰이는지 확인해야 합니다."),
    ("실제 대응력", "실전 대응력"),
    ("## 결론", "## 코치 판단"),
)
RESPONSE_LANGUAGE_QUALITY_REPLACEMENTS = (
    ("대구개막", "대구 개막"),
    ("오프ensive", "공격"),
    ("offensive", "공격"),
    ("양팀 데이터 부족 비중", "양 팀 모두 데이터 부족"),
    ("양팀", "양 팀"),
    ("경기 경기 후반", "경기 후반"),
    ("고레버리지", "접전 후반"),
    ("불펜 비중 확인 필요", "불펜 운용 정보 확인 필요"),
    ("불펜 비중 데이터가 부족하여", "불펜 운용 데이터가 부족하여"),
    ("불펜 비중 데이터 부족으로", "불펜 운용 데이터 부족으로"),
    ("불펜 비중 데이터 부족", "불펜 운용 데이터 부족"),
    ("불펜 비중 정보가 없어", "불펜 운용 정보가 없어"),
    ("불펜 비중 정보 없음", "불펜 운용 정보 없음"),
    ("불펜 비중이 공개되지 않아", "불펜 운용 정보가 공개되지 않아"),
    ("선발 발표 시", "선발 발표 후"),
    ("실제 결과로 연결했으나", "우세 흐름으로 이어질 수 있으나"),
    ("불펜 부재", "불펜 정보 부족"),
    ("정보 부족로", "정보 부족으로"),
    ("긍분위기", "긍정적인 분위기"),
    ("승부를 갈릴 수", "승부가 갈릴 수"),
    ("핵심 선수 가능성", "주도 가능성"),
    ("핵심 선수 미공개", "핵심 전력 정보 미공개"),
    ("핵심 선수 예측 가능 여부", "핵심 전력 윤곽 확인 필요"),
    ("핵심 선수 예측", "핵심 전력 윤곽 판단"),
    ("핵심 선수 여부", "핵심 전력 여부"),
    ("불펜으로 핵심 선수는", "불펜 운용은"),
    ("불펜으로 핵심 선수가", "불펜 운용이"),
    ("불펜으로 핵심 선수은", "불펜 운용은"),
    ("불펜으로 핵심 선수을", "불펜 운용을"),
    ("불펜으로 핵심 선수를", "불펜 운용을"),
    ("불펜으로 핵심 선수", "불펜 운용"),
    ("불펜 미정형", "불펜 변수"),
    ("경기 후반 접전 후반 상황", "경기 후반 접전 상황"),
    ("핵심 구간는", "핵심 구간은"),
    ("핵심 구간가", "핵심 구간이"),
    ("핵심 구간를", "핵심 구간을"),
    ("walk-off", "결승타"),
    ("late inning", "경기 후반"),
)
RESPONSE_LANGUAGE_QUALITY_REGEX_REPLACEMENTS = (
    (re.compile(r"(?<![가-힣A-Za-z])선발\s+선발(?=\s|$)"), "선발"),
    (re.compile(r"예측 불가능"), "예측이 어렵습니다"),
    (re.compile(r"([가-힣])\.(?=[A-Za-z가-힣])"), r"\1 "),
    (
        re.compile(
            r"([A-Za-z]{2,5}\s+[가-힣]*?(?:랜더스|이글스|라이온즈|트윈스|베어스|위즈|다이노스|타이거즈|자이언츠|히어로즈|드래곤즈|이글|트윈|베어|위자드|다이노|타이거|자이언트|히어로))이(?=\s)"
        ),
        r"\1가",
    ),
    (
        re.compile(
            r"([가-힣]*?(?:랜더스|이글스|라이온즈|트윈스|베어스|위즈|다이노스|타이거즈|자이언츠|히어로즈|드래곤즈|이글|트윈|베어|위자드|다이노|타이거|자이언트|히어로))이(?=\s)"
        ),
        r"\1가",
    ),
    (
        re.compile(
            r"([가-힣]*?(?:랜더스|이글스|라이온즈|트윈스|베어스|위즈|다이노스|타이거즈|자이언츠|히어로즈|드래곤즈|이글|트윈|베어|위자드|다이노|타이거|자이언트|히어로))은(?=\s)"
        ),
        r"\1는",
    ),
    (
        re.compile(
            r"([A-Za-z]{2,5}\s+[가-힣]*?(?:랜더스|이글스|라이온즈|트윈스|베어스|위즈|다이노스|타이거즈|자이언츠|히어로즈|드래곤즈|이글|트윈|베어|위자드|다이노|타이거|자이언트|히어로))을(?=\s)"
        ),
        r"\1를",
    ),
    (
        re.compile(
            r"([가-힣]*?(?:랜더스|이글스|라이온즈|트윈스|베어스|위즈|다이노스|타이거즈|자이언츠|히어로즈|드래곤즈|이글|트윈|베어|위자드|다이노|타이거|자이언트|히어로))을(?=\s)"
        ),
        r"\1를",
    ),
    (
        re.compile(
            r"([A-Za-z]{2,5}\s+[가-힣]*?(?:랜더스|이글스|라이온즈|트윈스|베어스|위즈|다이노스|타이거즈|자이언츠|히어로즈|드래곤즈|이글|트윈|베어|위자드|다이노|타이거|자이언트|히어로))과(?=\s)"
        ),
        r"\1와",
    ),
    (
        re.compile(
            r"([가-힣]*?(?:랜더스|이글스|라이온즈|트윈스|베어스|위즈|다이노스|타이거즈|자이언츠|히어로즈|드래곤즈|이글|트윈|베어|위자드|다이노|타이거|자이언트|히어로))과(?=\s)"
        ),
        r"\1와",
    ),
)
UNCONFIRMED_LINEUP_ARTIFACT_MARKERS = (
    "상위 타선",
    "상위 타순",
    "핵심 선수",
)
COMPLETED_RESULT_DIRECTION_MARKERS = (
    "승리",
    "이겼",
    "잡았",
    "가져갔",
    "웃었",
    "실제 결과로 연결",
    "승부처를 확보",
    "경기를 가져",
    "승부를 가져",
    "흐름을 굳혔",
    "결과를 만들",
)
# 예정 경기 응답에서 '이미 끝난 경기'처럼 결과를 단정하는 표현(정규화 후 형식 변형 무관 매칭).
# 결과-프레이밍에 한정 → 일반 과거시제·최근 폼 서술은 매칭하지 않음(오탐 억제).
SCHEDULED_REVIEW_PATTERNS = (
    ("결과진단", re.compile(r"결과\s*진단")),
    ("결과를가른", re.compile(r"결과\s*를?\s*가른")),
    ("실제전환점", re.compile(r"실제\s*전환점")),
    ("다시볼장면", re.compile(r"다시\s*볼\s*장면")),
    ("우위확정", re.compile(r"우위\s*확정")),
    ("승패리뷰", re.compile(r"(승리|패배)\s*리뷰")),
)
# 양 선발이 확정됐는데도 '미확정/불가' 류 모순 표현(선발 정보 충돌).
SCHEDULED_STARTER_CONFLICT_PATTERNS = (
    ("확정되지", re.compile(r"선발\s*정보가?\s*(완전히\s*)?확정되지")),
    ("미확정", re.compile(r"선발\s*[가-힣]?\s*미확정")),
    ("미발표", re.compile(r"선발\s*[가-힣]?\s*미발표")),
    ("분석불가", re.compile(r"선발\s*(대결\s*)?분석\s*불가")),
    ("평가제한", re.compile(r"선발\s*맞?대결.{0,6}평가.{0,6}제한")),
)


def _normalize_allowed_names_for_grounding(allowed_names: Set[str]) -> Set[str]:
    normalized: Set[str] = set()
    for raw_name in allowed_names:
        clean_name = _normalize_name_token(raw_name)
        if not clean_name:
            continue
        normalized.add(clean_name)
        normalized.add(clean_name.lower())
        for token in re.split(r"[\s,/()]+", clean_name):
            token = token.strip()
            if not token:
                continue
            normalized.add(token)
            normalized.add(token.lower())
    return normalized


def _collect_grounding_candidates(text: str) -> Set[str]:
    candidates: Set[str] = set()
    for token in re.findall(r"[가-힣]{2,6}", text):
        normalized = token
        if any(
            normalized.startswith(prefix) for prefix in GENERIC_ENTITY_ROLE_PREFIXES
        ):
            continue
        normalized = _strip_entity_suffix(normalized)
        if (
            KOREAN_PLAYER_NAME_BASE_RE.fullmatch(normalized)
            and normalized[-1] not in KOREAN_PARTICLE_SUFFIXES
        ):
            candidates.add(normalized)
            continue
    for token in ENGLISH_PLAYER_NAME_RE.findall(text):
        if token in ENGLISH_ENTITY_STOPWORDS:
            continue
        candidates.add(token)
    return candidates


def _strip_entity_suffix(token: str) -> str:
    normalized = str(token or "").strip()
    if len(normalized) < 3:
        return normalized
    suffixes = sorted(
        set(ENTITY_REPLACEMENT_SUFFIXES) | set(KOREAN_PARTICLE_SUFFIXES),
        key=len,
        reverse=True,
    )
    for suffix in suffixes:
        if normalized.endswith(suffix) and len(normalized) - len(suffix) >= 2:
            normalized = normalized[: -len(suffix)]
            break
    return normalized


def _segment_has_name_like_usage(segment: str, token: str) -> bool:
    if not segment or not token:
        return False
    escaped_token = re.escape(token)
    particle_pattern = "|".join(
        re.escape(suffix)
        for suffix in sorted(KOREAN_PARTICLE_SUFFIXES, key=len, reverse=True)
    )
    preceding_pattern = "|".join(
        re.escape(cue)
        for cue in sorted(PLAYER_NAME_PRECEDING_CUES, key=len, reverse=True)
    )
    following_pattern = "|".join(
        re.escape(cue)
        for cue in sorted(PLAYER_NAME_FOLLOWING_CUES, key=len, reverse=True)
    )
    patterns = (
        rf"{escaped_token}(?:{particle_pattern})(?=[^가-힣A-Za-z]|$)",
        rf"(?:{preceding_pattern})\s+{escaped_token}(?=[^가-힣A-Za-z]|$)",
        rf"{escaped_token}(?=\s*(?:{following_pattern})(?:[^가-힣A-Za-z]|$))",
        rf"{escaped_token}\s*\(",
    )
    return any(re.search(pattern, segment) for pattern in patterns)


def _segment_has_player_context(segment: str, token: str) -> bool:
    if not segment or not token:
        return False
    start = 0
    while True:
        index = segment.find(token, start)
        if index == -1:
            return False
        window = segment[max(0, index - 12) : index + len(token) + 12]
        if any(
            keyword in window for keyword in PLAYER_CONTEXT_KEYWORDS
        ) and _segment_has_name_like_usage(segment, token):
            return True
        start = index + len(token)


def _find_disallowed_entities(
    response_data: Dict[str, Any],
    allowed_names: Set[str],
    *,
    min_occurrences: int = 2,
    allow_empty_allowed_names: bool = False,
) -> List[str]:
    if not allowed_names and not allow_empty_allowed_names:
        return []
    allowed_lookup = (
        _normalize_allowed_names_for_grounding(allowed_names)
        if allowed_names
        else set()
    )
    text_segments = [
        str(response_data.get("headline") or ""),
        str(response_data.get("detailed_markdown") or ""),
        str(response_data.get("coach_note") or ""),
        str(response_data.get("analysis", {}).get("summary") or ""),
        str(response_data.get("analysis", {}).get("verdict") or ""),
        " ".join(response_data.get("analysis", {}).get("strengths", []) or []),
        " ".join(response_data.get("analysis", {}).get("weaknesses", []) or []),
        " ".join(response_data.get("analysis", {}).get("why_it_matters", []) or []),
        " ".join(response_data.get("analysis", {}).get("swing_factors", []) or []),
        " ".join(response_data.get("analysis", {}).get("watch_points", []) or []),
        " ".join(response_data.get("analysis", {}).get("uncertainty", []) or []),
    ]
    text_segments = [segment for segment in text_segments if segment]
    if not text_segments:
        return []

    token_occurrences: Dict[str, int] = {}
    for segment in text_segments:
        for token in _collect_grounding_candidates(segment):
            if not _segment_has_player_context(segment, token):
                continue
            token_occurrences[token] = token_occurrences.get(token, 0) + 1

    disallowed_tokens: List[str] = []
    for token, occurrences in token_occurrences.items():
        if token in COMMON_ENTITY_STOPWORDS:
            continue
        if token in allowed_lookup or token.lower() in allowed_lookup:
            continue
        if token.endswith("즈") or token.endswith("스") or token.endswith("스파크"):
            continue
        if occurrences < max(1, int(min_occurrences)):
            continue
        disallowed_tokens.append(token)
    return list(dict.fromkeys(disallowed_tokens))


def _collect_confirmed_lineup_entity_names(evidence: GameEvidence) -> Set[str]:
    names: Set[str] = set()
    for raw_name in (
        list(evidence.home_lineup)
        + list(evidence.away_lineup)
        + [evidence.home_pitcher, evidence.away_pitcher]
    ):
        normalized = _normalize_name_token(raw_name)
        if normalized:
            names.add(normalized)
    return names


def _find_unconfirmed_lineup_named_players(
    response_data: Dict[str, Any],
    protected_names: Set[str],
) -> List[str]:
    false_positive_tokens = {"변수지"}
    protected_lookup = _normalize_allowed_names_for_grounding(protected_names)
    text_segments = [
        str(response_data.get("headline") or ""),
        str(response_data.get("detailed_markdown") or ""),
        str(response_data.get("coach_note") or ""),
        str(response_data.get("analysis", {}).get("summary") or ""),
        str(response_data.get("analysis", {}).get("verdict") or ""),
        " ".join(response_data.get("analysis", {}).get("strengths", []) or []),
        " ".join(response_data.get("analysis", {}).get("weaknesses", []) or []),
        " ".join(response_data.get("analysis", {}).get("why_it_matters", []) or []),
        " ".join(response_data.get("analysis", {}).get("swing_factors", []) or []),
        " ".join(response_data.get("analysis", {}).get("watch_points", []) or []),
        " ".join(response_data.get("analysis", {}).get("uncertainty", []) or []),
    ]
    for metric in response_data.get("key_metrics", []) or []:
        if not isinstance(metric, dict):
            continue
        text_segments.append(str(metric.get("label") or ""))
        text_segments.append(str(metric.get("value") or ""))

    candidate_patterns = (
        re.compile(
            r"([가-힣]{2,6})\s*(?:와|과)\s*([가-힣]{2,6})(?=\s*(?:비교|의\s+시즌\s+OPS\s+비교|를\s+동시에\s+막아야))"
        ),
        re.compile(r"([가-힣]{2,6})(?=\(OPS\s*[0-9.]+\))"),
        re.compile(r"([가-힣]{2,6})(?=\(wRC\+\s*[0-9.]+\))"),
        re.compile(r"([가-힣]{2,6})(?=\s+OPS\s*[0-9.]+)"),
        re.compile(r"([가-힣]{2,6})(?=\s+폼)"),
        re.compile(r"([가-힣]{2,6})(?=\s*(?:와|과)\s+[^.\n]{0,20}?상위 타선\s+폼)"),
        re.compile(r"([가-힣]{2,6})(?=의\s+(?:높은\s+)?wRC\+)"),
        re.compile(
            r"([가-힣]{2,6})(?=의\s+[^.\n]{0,24}?(?:OPS|wRC\+|폼|타석|장타|출루))"
        ),
        re.compile(r"([가-힣]{2,6})(?=\s+첫\s+타석)"),
        re.compile(r"([가-힣]{2,6})(?=\s+장타)"),
        re.compile(r"([가-힣]{2,6})(?=\s+출루(?:율| 여부)?)"),
        re.compile(r"([가-힣]{2,6})(?=\s+중심\s+대응)"),
        re.compile(r"([가-힣]{2,6})(?=\s+컨디션)"),
        re.compile(r"([가-힣]{2,6})(?=의\s+시즌\s+OPS\s+비교)"),
    )

    tokens: List[str] = []
    for segment in text_segments:
        if not segment:
            continue
        for pattern in candidate_patterns:
            for match in pattern.finditer(segment):
                for raw_token in match.groups():
                    token = _normalize_name_token(raw_token)
                    if not token:
                        continue
                    if token in false_positive_tokens:
                        continue
                    if token in COMMON_ENTITY_STOPWORDS:
                        continue
                    if token in protected_lookup or token.lower() in protected_lookup:
                        continue
                    if (
                        token.endswith("즈")
                        or token.endswith("스")
                        or token.endswith("스파크")
                    ):
                        continue
                    tokens.append(token)
    return list(dict.fromkeys(tokens))


def _cleanup_unconfirmed_lineup_player_placeholders(
    response_data: Dict[str, Any],
) -> Dict[str, Any]:
    cleaned = deepcopy(response_data)

    def _cleanup_text(value: Any) -> Any:
        if not isinstance(value, str):
            return value
        updated = value
        updated = re.sub(
            r"핵심 선수 OPS [0-9.]+\s*/\s*핵심 선수 OPS [0-9.]+",
            "라인업 미확정으로 개별 타자 비교 보류",
            updated,
        )
        updated = re.sub(
            r"핵심 선수\(OPS [0-9.]+\)",
            "상위 타선",
            updated,
        )
        updated = re.sub(
            r"핵심 선수\(wRC\+\s*[0-9.]+\)",
            "상위 타선",
            updated,
        )
        updated = re.sub(
            r"핵심 선수의 높은 wRC\+\s*[0-9.]+\s*및 OPS\s*[0-9.]+",
            "상위 타선의 높은 생산성",
            updated,
        )
        updated = re.sub(
            r"핵심 선수의\s+[^.\n]{0,24}?(?:OPS|wRC\+|폼)\s*\(?[0-9.]*\)?",
            "상위 타선의 핵심 생산성",
            updated,
        )
        updated = updated.replace(
            "핵심 선수 등 상위 타선의 생산성",
            "상위 타선의 생산성",
        )
        updated = updated.replace("핵심 선수", "상위 타선")
        updated = updated.replace("상위 타선와", "상위 타선과")
        updated = updated.replace("상위 타선를", "상위 타선을")
        updated = updated.replace("상위 타선 수 없으며", "파악할 수 없으며")
        updated = updated.replace(
            "개별 상위 타선 폼 비교 보류", "개별 타자 폼 비교 보류"
        )
        updated = updated.replace("극단적인 타격 상위 타선", "극단적인 타격 생산성")
        updated = updated.replace(
            "한화 이글스 양 팀 상위 타선 폼 유지 여부", "양 팀 상위 타선 폼 유지 여부"
        )
        updated = updated.replace("경기 경기 후반", "경기 후반")
        updated = updated.replace("핵심 구간가", "핵심 구간이")
        updated = updated.replace(
            "상위 타선 등 상위 타선의 생산성", "상위 타선의 생산성"
        )
        updated = updated.replace("상위 타선 등 상위 타선", "상위 타선")
        updated = updated.replace(
            "상위 타선과 상위 타선 폼 유지 여부", "양 팀 상위 타선 폼 유지 여부"
        )
        updated = updated.replace(
            "상위 타선와 상위 타선 폼 유지 여부", "양 팀 상위 타선 폼 유지 여부"
        )
        updated = re.sub(
            r"상위 타선\s*(?:와|과)\s+[A-Za-z가-힣\s]{0,20}?상위 타선\s+폼 유지 여부",
            "양 팀 상위 타선 폼 유지 여부",
            updated,
        )
        updated = re.sub(
            r"상위 타선\(wRC\+\s*[0-9.]+\)\s*(?:와|과)\s*상위 타선\(wRC\+\s*[0-9.]+\)",
            "양 팀 상위 타선",
            updated,
        )
        updated = re.sub(
            r"상위 타선\(wRC\+\s*[0-9.]+\)\s*(?:와|과)\s*상위 타선의 타격 흐름 지속 여부",
            "양 팀 상위 타선의 타격 흐름 지속 여부",
            updated,
        )
        updated = re.sub(
            r"[A-Za-z가-힣\s]{0,16}양 팀 상위 타선 폼 유지 여부",
            "양 팀 상위 타선 폼 유지 여부",
            updated,
        )
        updated = re.sub(
            r"((?:[A-Za-z]{2,5}\s+)?[가-힣]+(?:\s+[가-힣]+)?\s+상위 타선)\s+극단적인 타격 생산성",
            r"\1의 극단적인 타격 생산성",
            updated,
        )
        updated = updated.replace("상위 타선과 상위 타선 비교", "양 팀 상위 타선 비교")
        updated = updated.replace("상위 타선와 상위 타선 비교", "양 팀 상위 타선 비교")
        updated = updated.replace(
            "상위 타선과 상위 타선의 시즌 OPS 비교", "양 팀 상위 타선의 시즌 OPS 비교"
        )
        updated = updated.replace(
            "상위 타선와 상위 타선의 시즌 OPS 비교", "양 팀 상위 타선의 시즌 OPS 비교"
        )
        updated = updated.replace(
            "상위 타선과 상위 타선을 동시에 막아야 합니다.",
            "양 팀 상위 타선을 함께 제어해야 합니다.",
        )
        updated = updated.replace(
            "상위 타선와 상위 타선을 동시에 막아야 합니다.",
            "양 팀 상위 타선을 함께 제어해야 합니다.",
        )
        updated = re.sub(r"\s{2,}", " ", updated).strip()
        return updated

    for key in ("headline", "coach_note", "detailed_markdown"):
        cleaned[key] = _cleanup_text(cleaned.get(key))

    for metric in cleaned.get("key_metrics", []) or []:
        if not isinstance(metric, dict):
            continue
        metric["label"] = _cleanup_text(metric.get("label"))
        metric["value"] = _cleanup_text(metric.get("value"))
        metric_label = str(metric.get("label") or "")
        metric_value = str(metric.get("value") or "")
        if metric_value == "라인업 미확정으로 개별 타자 비교 보류":
            metric["label"] = "상위 타선 생산성"
        elif "상위 타선" in metric_label and (
            "폼" in metric_label
            or "점수" in metric_value
            or "OPS" in metric_label
            or "wRC+" in metric_label
        ):
            metric["label"] = "상위 타선 흐름"
            metric["value"] = "라인업 미확정으로 개별 타자 폼 비교 보류"
        elif (
            "OPS" in metric_value or "wRC+" in metric_value
        ) and "상위 타선" in metric_value:
            metric["label"] = "상위 타선 생산성"
            metric["value"] = "라인업 미확정으로 개별 타자 비교 보류"

    analysis = cleaned.get("analysis")
    if isinstance(analysis, dict):
        for key in ("summary", "verdict"):
            analysis[key] = _cleanup_text(analysis.get(key))
        for key in (
            "strengths",
            "weaknesses",
            "why_it_matters",
            "swing_factors",
            "watch_points",
            "uncertainty",
        ):
            items = analysis.get(key)
            if isinstance(items, list):
                analysis[key] = [_cleanup_text(item) for item in items]
        risks = analysis.get("risks")
        if isinstance(risks, list):
            for risk in risks:
                if isinstance(risk, dict):
                    risk["description"] = _cleanup_text(risk.get("description"))

    return cleaned


def _sanitize_scheduled_unconfirmed_lineup_entities(
    response_data: Dict[str, Any],
    *,
    evidence: GameEvidence,
    grounding_reasons: List[str],
    tool_results: Optional[Dict[str, Any]] = None,
    resolved_focus: Optional[List[str]] = None,
) -> Dict[str, Any]:
    if (
        evidence.game_status_bucket != "SCHEDULED"
        or "missing_lineups" not in grounding_reasons
    ):
        return response_data

    cleaned = _cleanup_unconfirmed_lineup_player_placeholders(response_data)
    confirmed_names = _collect_confirmed_lineup_entity_names(evidence)
    protected_names = set(confirmed_names)
    protected_names.update(
        filter(
            None,
            (
                _normalize_name_token(evidence.home_team_name),
                _normalize_name_token(evidence.away_team_name),
            ),
        )
    )
    disallowed_entities = _find_disallowed_entities(
        response_data,
        protected_names,
        min_occurrences=1,
        allow_empty_allowed_names=True,
    )
    named_players = _find_unconfirmed_lineup_named_players(
        response_data, protected_names
    )
    disallowed_entities = [
        token for token in disallowed_entities if token not in {"변수지"}
    ]
    disallowed_entities = [
        token
        for token in disallowed_entities
        if token in named_players
        or KOREAN_PLAYER_NAME_BASE_RE.fullmatch(token)
        or ENGLISH_PLAYER_NAME_RE.fullmatch(token)
    ]
    disallowed_entities.extend(named_players)
    disallowed_entities = list(dict.fromkeys(disallowed_entities))
    if not disallowed_entities:
        return _repair_scheduled_unconfirmed_lineup_artifacts(
            cleaned,
            evidence=evidence,
            grounding_reasons=grounding_reasons,
            tool_results=tool_results,
            resolved_focus=resolved_focus,
        )

    sanitized = _sanitize_response_disallowed_entities(
        cleaned,
        disallowed_entities,
    )
    sanitized = _cleanup_unconfirmed_lineup_player_placeholders(sanitized)
    return _repair_scheduled_unconfirmed_lineup_artifacts(
        sanitized,
        evidence=evidence,
        grounding_reasons=grounding_reasons,
        tool_results=tool_results,
        resolved_focus=resolved_focus,
    )


def _response_contains_unconfirmed_lineup_artifacts(
    response_data: Dict[str, Any],
) -> bool:
    for candidate in _router()._iter_response_text_candidates(response_data):
        text = str(candidate or "").strip()
        if not text:
            continue
        if any(marker in text for marker in UNCONFIRMED_LINEUP_ARTIFACT_MARKERS):
            return True
    return False


def _split_result_anchor_sentences(text: str) -> List[str]:
    parts = re.split(r"[\n.!?]+", str(text or ""))
    return [part.strip() for part in parts if part and part.strip()]


def _team_has_result_direction(
    response_data: Dict[str, Any],
    team_name: Optional[str],
) -> bool:
    team = _normalize_name_token(team_name)
    if not team:
        return False
    candidates = [
        str(response_data.get("headline") or ""),
        str(response_data.get("coach_note") or ""),
        str(response_data.get("detailed_markdown") or ""),
        str(response_data.get("analysis", {}).get("summary") or ""),
        str(response_data.get("analysis", {}).get("verdict") or ""),
    ]
    for candidate in candidates:
        for sentence in _split_result_anchor_sentences(candidate):
            if team in sentence and any(
                marker in sentence for marker in COMPLETED_RESULT_DIRECTION_MARKERS
            ):
                return True
    return False


def _ensure_completed_result_metric(
    response_data: Dict[str, Any],
    evidence: GameEvidence,
) -> Dict[str, Any]:
    metric = _router()._completed_result_metric(evidence)
    if not metric:
        return response_data
    updated = deepcopy(response_data)
    existing_metrics = [
        item
        for item in (updated.get("key_metrics") or [])
        if isinstance(item, dict)
        and str(item.get("label") or "").strip() not in {"최종 스코어", "경기 결과"}
    ]
    updated["key_metrics"] = [metric, *existing_metrics][:5]
    return updated


def _completed_payload_needs_result_anchor(
    response_data: Dict[str, Any],
    evidence: GameEvidence,
) -> bool:
    if not _is_completed_review(evidence):
        return False
    scoreline = _router()._completed_scoreline_text(evidence)
    if not scoreline:
        return False
    if _router()._completed_game_is_draw(evidence):
        return "무승부" not in " ".join(
            _router()._iter_response_text_candidates(response_data)
        )

    winner_name = _router()._completed_winner_name(evidence)
    loser_name = _router()._completed_loser_name(evidence)
    if not winner_name:
        return False
    if not _team_has_result_direction(response_data, winner_name):
        return True
    if loser_name and _team_has_result_direction(response_data, loser_name):
        return True
    return False


def _enforce_completed_result_anchor(
    response_data: Dict[str, Any],
    *,
    evidence: GameEvidence,
    tool_results: Optional[Dict[str, Any]] = None,
    resolved_focus: Optional[List[str]] = None,
    grounding_warnings: Optional[List[str]] = None,
) -> Dict[str, Any]:
    if not _is_completed_review(evidence):
        return response_data

    updated = _ensure_completed_result_metric(response_data, evidence)
    if not tool_results or not _completed_payload_needs_result_anchor(
        updated, evidence
    ):
        return updated

    repaired = _build_deterministic_coach_response(
        evidence,
        tool_results,
        resolved_focus=resolved_focus,
        grounding_warnings=grounding_warnings,
    )
    if str(updated.get("sentiment") or "").strip():
        repaired["sentiment"] = updated["sentiment"]
    return repaired


def _repair_scheduled_unconfirmed_lineup_artifacts(
    response_data: Dict[str, Any],
    *,
    evidence: GameEvidence,
    grounding_reasons: List[str],
    tool_results: Optional[Dict[str, Any]] = None,
    resolved_focus: Optional[List[str]] = None,
) -> Dict[str, Any]:
    if (
        evidence.game_status_bucket != "SCHEDULED"
        or "missing_lineups" not in grounding_reasons
    ):
        return response_data

    cleaned = _cleanup_unconfirmed_lineup_player_placeholders(response_data)
    if not _response_contains_unconfirmed_lineup_artifacts(cleaned) or not tool_results:
        return cleaned

    repaired = deepcopy(cleaned)
    repaired_analysis = _router()._build_scheduled_team_level_deterministic_analysis(
        evidence, tool_results
    )
    repaired["analysis"] = repaired_analysis
    repaired[
        "key_metrics"
    ] = _router()._build_scheduled_team_level_deterministic_metrics(
        evidence, tool_results
    )
    repaired["detailed_markdown"] = _build_deterministic_markdown(
        evidence,
        tool_results,
        resolved_focus=resolved_focus,
    )
    repaired["coach_note"] = _rebuild_scheduled_coach_note(repaired_analysis) or (
        repaired_analysis.get("verdict") or repaired_analysis.get("summary") or ""
    )
    headline = str(repaired.get("headline") or "")
    if any(marker in headline for marker in UNCONFIRMED_LINEUP_ARTIFACT_MARKERS):
        repaired["headline"] = _build_deterministic_headline(evidence, tool_results)

    repaired = _normalize_response_markdown_layout(repaired)
    repaired = _cleanup_response_language_quality(repaired)
    repaired = _polish_scheduled_partial_response(
        repaired,
        game_status_bucket=evidence.game_status_bucket,
        grounding_reasons=grounding_reasons,
    )
    return repaired


def _replace_disallowed_entity_names(text: str, disallowed_tokens: List[str]) -> str:
    updated = str(text or "")
    if not updated or not disallowed_tokens:
        return updated

    for token in sorted(disallowed_tokens, key=len, reverse=True):
        escaped = re.escape(token)
        suffix_pattern = "|".join(
            re.escape(suffix)
            for suffix in sorted(ENTITY_REPLACEMENT_SUFFIXES, key=len, reverse=True)
        )
        korean_pattern = re.compile(
            rf"(?<![가-힣A-Za-z]){escaped}(?P<suffix>{suffix_pattern})?"
        )

        def _replace_korean(match: re.Match[str]) -> str:
            suffix = match.group("suffix") or ""
            return ENTITY_SUFFIX_PLACEHOLDERS.get(suffix, "핵심 선수")

        updated = korean_pattern.sub(_replace_korean, updated)
        updated = re.sub(rf"\b{escaped}\b", "핵심 선수", updated)

    return updated


def _sanitize_response_disallowed_entities(
    response_data: Dict[str, Any],
    disallowed_tokens: List[str],
) -> Dict[str, Any]:
    sanitized = deepcopy(response_data)
    if not disallowed_tokens:
        return sanitized

    for key in ("headline", "detailed_markdown", "coach_note"):
        value = sanitized.get(key)
        if isinstance(value, str):
            sanitized[key] = _replace_disallowed_entity_names(value, disallowed_tokens)

    for metric in sanitized.get("key_metrics", []) or []:
        if not isinstance(metric, dict):
            continue
        for key in ("label", "value"):
            value = metric.get(key)
            if isinstance(value, str):
                metric[key] = _replace_disallowed_entity_names(value, disallowed_tokens)

    analysis = sanitized.get("analysis")
    if isinstance(analysis, dict):
        for key in ("summary", "verdict"):
            value = analysis.get(key)
            if isinstance(value, str):
                analysis[key] = _replace_disallowed_entity_names(
                    value, disallowed_tokens
                )
        for key in (
            "strengths",
            "weaknesses",
            "why_it_matters",
            "swing_factors",
            "watch_points",
            "uncertainty",
        ):
            items = analysis.get(key)
            if isinstance(items, list):
                analysis[key] = [
                    (
                        _replace_disallowed_entity_names(item, disallowed_tokens)
                        if isinstance(item, str)
                        else item
                    )
                    for item in items
                ]
        risks = analysis.get("risks")
        if isinstance(risks, list):
            for risk in risks:
                if isinstance(risk, dict) and isinstance(risk.get("description"), str):
                    risk["description"] = _replace_disallowed_entity_names(
                        risk["description"], disallowed_tokens
                    )

    return sanitized


def _replace_placeholder_literals(text: str) -> str:
    updated = PLACEHOLDER_LITERAL_PATTERN.sub("데이터 부족", str(text or ""))
    updated = updated.replace("数据 부족", "데이터 부족")
    return _cleanup_placeholder_phrase(updated)


def _cleanup_placeholder_phrase(text: str) -> str:
    updated = str(text or "")
    updated = updated.replace("데이터 부족라", "데이터 부족해")
    updated = updated.replace("데이터 부족로", "데이터 부족으로")
    updated = updated.replace("데이터 부족가", "데이터 부족이")
    updated = updated.replace("데이터 부족와", "데이터 부족과")
    updated = DUPLICATE_PLACEHOLDER_PHRASE_PATTERN.sub("결측 데이터", updated)
    return updated


def _cleanup_language_artifacts(text: str) -> str:
    updated = str(text or "")
    for source, replacement in LANGUAGE_ARTIFACT_REPLACEMENTS:
        updated = updated.replace(source, replacement)
    updated = NON_KOREAN_CJK_PATTERN.sub("", updated)
    updated = re.sub(r"\s{2,}", " ", updated)
    return updated.strip()


def _cleanup_unsupported_recent_form_text(text: str) -> str:
    updated = str(text or "")
    replaced = False
    for pattern, replacement in UNSUPPORTED_RECENT_FORM_REPLACEMENTS:
        updated, count = pattern.subn(replacement, updated)
        replaced = replaced or count > 0
    if not replaced:
        updated = UNSUPPORTED_RECENT_FORM_CLAUSE_PATTERN.sub(
            "최근 흐름 근거가 부족합니다.", updated
        )
    updated = updated.replace("근거가 부족하며 불펜", "근거가 부족하며 불펜")
    updated = re.sub(r"\s{2,}", " ", updated)
    return updated.strip()


def _replace_team_code_with_display_name(
    text: str,
    *,
    team_code: Optional[str],
    display_name: Optional[str],
) -> str:
    updated = str(text or "")
    code = str(team_code or "").strip()
    name = str(display_name or "").strip()
    if not updated or not code or not name:
        return updated

    escaped_code = re.escape(code)
    prefix_pattern = rf"\b{escaped_code}\b"
    protected_suffix = ""
    if name.upper().startswith(f"{code.upper()} "):
        protected_suffix = name[len(code) :].strip()
        if protected_suffix:
            prefix_pattern = rf"\b{escaped_code}\b(?!\s*{re.escape(protected_suffix)})"

    for suffix in sorted(set(TEAM_CODE_SUFFIXES), key=len, reverse=True):
        particle_pattern = rf"\b{escaped_code}{re.escape(suffix)}"
        if protected_suffix:
            particle_pattern += rf"(?!\s*{re.escape(protected_suffix)})"
        updated = re.sub(particle_pattern, f"{name}{suffix}", updated)
    return re.sub(prefix_pattern, name, updated)


def _replace_team_alias_with_display_name(
    text: str,
    *,
    aliases: Tuple[str, ...],
    display_name: Optional[str],
) -> str:
    updated = str(text or "")
    name = str(display_name or "").strip()
    if not updated or not name or not aliases:
        return updated

    suffix_pattern = "|".join(
        re.escape(suffix)
        for suffix in sorted(set(TEAM_CODE_SUFFIXES), key=len, reverse=True)
    )
    for alias in aliases:
        token = str(alias or "").strip()
        if not token or token == name:
            continue
        escaped_token = re.escape(token)
        protected_suffix = ""
        if name.startswith(f"{token} "):
            protected_suffix = name[len(token) :].strip()

        particle_pattern = (
            rf"(?<![가-힣A-Za-z]){escaped_token}(?P<suffix>{suffix_pattern})?(?!\s*{re.escape(protected_suffix)})"
            if protected_suffix
            else rf"(?<![가-힣A-Za-z]){escaped_token}(?P<suffix>{suffix_pattern})?"
        )

        def _replace_alias(match: re.Match[str]) -> str:
            suffix = match.group("suffix") or ""
            return f"{name}{suffix}"

        updated = re.sub(particle_pattern, _replace_alias, updated)
    return updated


def _unwrap_bracketed_team_display_name(
    text: str,
    *,
    team_code: Optional[str],
    display_name: Optional[str],
    aliases: Tuple[str, ...],
) -> str:
    updated = str(text or "")
    name = str(display_name or "").strip()
    if not updated or not name:
        return updated

    bracket_tokens: List[str] = [name]
    code = str(team_code or "").strip()
    if code:
        bracket_tokens.append(code)
    for alias in aliases:
        token = str(alias or "").strip()
        if token:
            bracket_tokens.append(token)

    for token in dict.fromkeys(bracket_tokens):
        updated = updated.replace(f"[{token}]", name)
    return updated


def _normalize_response_team_display(
    response_data: Dict[str, Any],
    *,
    evidence: GameEvidence,
) -> Dict[str, Any]:
    normalized = deepcopy(response_data)

    def _normalize_text(value: Any) -> Any:
        if not isinstance(value, str):
            return value
        updated = value
        updated = _unwrap_bracketed_team_display_name(
            updated,
            team_code=evidence.home_team_code,
            display_name=evidence.home_team_name,
            aliases=TEAM_DISPLAY_ALIASES_BY_CODE.get(evidence.home_team_code, ()),
        )
        updated = _replace_team_code_with_display_name(
            updated,
            team_code=evidence.home_team_code,
            display_name=evidence.home_team_name,
        )
        updated = _replace_team_alias_with_display_name(
            updated,
            aliases=TEAM_DISPLAY_ALIASES_BY_CODE.get(evidence.home_team_code, ()),
            display_name=evidence.home_team_name,
        )
        updated = _unwrap_bracketed_team_display_name(
            updated,
            team_code=evidence.away_team_code,
            display_name=evidence.away_team_name,
            aliases=TEAM_DISPLAY_ALIASES_BY_CODE.get(evidence.away_team_code, ()),
        )
        updated = _replace_team_code_with_display_name(
            updated,
            team_code=evidence.away_team_code,
            display_name=evidence.away_team_name,
        )
        updated = _replace_team_alias_with_display_name(
            updated,
            aliases=TEAM_DISPLAY_ALIASES_BY_CODE.get(evidence.away_team_code, ()),
            display_name=evidence.away_team_name,
        )
        return updated

    for key in ("headline", "detailed_markdown", "coach_note"):
        normalized[key] = _normalize_text(normalized.get(key))

    for metric in normalized.get("key_metrics", []) or []:
        if not isinstance(metric, dict):
            continue
        metric["label"] = _normalize_text(metric.get("label"))
        metric["value"] = _normalize_text(metric.get("value"))

    analysis = normalized.get("analysis")
    if isinstance(analysis, dict):
        for key in ("summary", "verdict"):
            analysis[key] = _normalize_text(analysis.get(key))
        for key in (
            "strengths",
            "weaknesses",
            "why_it_matters",
            "swing_factors",
            "watch_points",
            "uncertainty",
        ):
            items = analysis.get(key)
            if isinstance(items, list):
                analysis[key] = [_normalize_text(item) for item in items]
        risks = analysis.get("risks")
        if isinstance(risks, list):
            for risk in risks:
                if isinstance(risk, dict):
                    risk["description"] = _normalize_text(risk.get("description"))

    return normalized


def _cleanup_response_language_quality(
    response_data: Dict[str, Any],
) -> Dict[str, Any]:
    cleaned = deepcopy(response_data)

    def _cleanup_text(value: Any, *, markdown: bool = False) -> Any:
        if not isinstance(value, str):
            return value
        updated = value
        for source, replacement in RESPONSE_LANGUAGE_QUALITY_REPLACEMENTS:
            updated = updated.replace(source, replacement)
        for pattern, replacement in RESPONSE_LANGUAGE_QUALITY_REGEX_REPLACEMENTS:
            updated = pattern.sub(replacement, updated)
        updated = re.sub(r"[^\S\n]{2,}", " ", updated)
        updated = updated.strip()
        if markdown:
            updated = _normalize_detailed_markdown_layout(updated)
        return updated

    for key in ("headline", "coach_note"):
        cleaned[key] = _cleanup_text(cleaned.get(key))

    cleaned["detailed_markdown"] = _cleanup_text(
        cleaned.get("detailed_markdown"), markdown=True
    )

    for metric in cleaned.get("key_metrics", []) or []:
        if not isinstance(metric, dict):
            continue
        metric["label"] = _cleanup_text(metric.get("label"))
        metric["value"] = _cleanup_text(metric.get("value"))

    analysis = cleaned.get("analysis")
    if isinstance(analysis, dict):
        for key in ("summary", "verdict"):
            analysis[key] = _cleanup_text(analysis.get(key))
        for key in (
            "strengths",
            "weaknesses",
            "why_it_matters",
            "swing_factors",
            "watch_points",
            "uncertainty",
        ):
            items = analysis.get(key)
            if isinstance(items, list):
                analysis[key] = [_cleanup_text(item) for item in items]
        risks = analysis.get("risks")
        if isinstance(risks, list):
            for risk in risks:
                if isinstance(risk, dict):
                    risk["description"] = _cleanup_text(risk.get("description"))

    return cleaned


def _normalize_guard_text(response_payload: Dict[str, Any]) -> str:
    """가드 매칭용 정규화: 응답 텍스트 세그먼트를 모아 마크다운 마커/구두점 제거 + 공백 축약.

    json.dumps(줄바꿈 escape·JSON 키 포함) 대신 실제 텍스트만 대상으로 해, 헤더 레벨/공백/
    구두점 변형과 무관하게 결과-프레이밍 표현을 잡는다.
    """
    text = " ".join(_collect_response_text_segments(response_payload or {}))
    text = re.sub(r"[#*>`~_\-]+", " ", text)
    text = re.sub(r"[.,!?;:()\[\]\"'“”‘’·]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _scheduled_output_guard_reasons(
    response_payload: Dict[str, Any],
    evidence: GameEvidence,
) -> List[str]:
    if str(evidence.game_status_bucket or "").upper() != "SCHEDULED":
        return []

    normalized = _normalize_guard_text(response_payload)
    reasons: List[str] = []
    for name, pattern in SCHEDULED_REVIEW_PATTERNS:
        if pattern.search(normalized):
            reasons.append(f"review_marker:{name}")

    if evidence.home_pitcher and evidence.away_pitcher:
        for name, pattern in SCHEDULED_STARTER_CONFLICT_PATTERNS:
            if pattern.search(normalized):
                reasons.append(f"starter_conflict:{name}")

    return list(dict.fromkeys(reasons))


def _normalized_text_key(value: Optional[str]) -> str:
    text = _clean_summary_text(value)
    if not text:
        return ""
    text = re.sub(r"[.,!?;:()\[\]\"'`“”‘’·]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _texts_are_redundant(left: Optional[str], right: Optional[str]) -> bool:
    left_key = _normalized_text_key(left)
    right_key = _normalized_text_key(right)
    if not left_key or not right_key:
        return False
    return left_key == right_key or left_key in right_key or right_key in left_key


def _prefixed_sentence(prefix: str, candidate: Optional[str]) -> Optional[str]:
    text = _clean_summary_text(candidate)
    if not text:
        return None
    if text.startswith(prefix):
        return _router()._ensure_sentence(text)
    return _router()._ensure_sentence(f"{prefix} {text}")


def _scheduled_verdict_candidate(analysis: Dict[str, Any]) -> Optional[str]:
    swing_factors = analysis.get("swing_factors") or []
    if isinstance(swing_factors, list):
        for item in swing_factors:
            sentence = _prefixed_sentence("핵심 변수는", str(item or "").strip())
            if sentence:
                return sentence

    why_it_matters = analysis.get("why_it_matters") or []
    if isinstance(why_it_matters, list):
        for item in why_it_matters:
            sentence = _router()._ensure_sentence(str(item or "").strip())
            if sentence:
                return sentence

    watch_points = analysis.get("watch_points") or []
    if isinstance(watch_points, list):
        for item in watch_points:
            sentence = _prefixed_sentence("관전 포인트는", str(item or "").strip())
            if sentence:
                return sentence

    uncertainty = analysis.get("uncertainty") or []
    if isinstance(uncertainty, list):
        for item in uncertainty:
            sentence = _prefixed_sentence("확인 전까지는", str(item or "").strip())
            if sentence:
                return sentence

    return None


def _rebuild_scheduled_coach_note(analysis: Dict[str, Any]) -> str:
    note_parts: List[str] = []

    watch_points = analysis.get("watch_points") or []
    if isinstance(watch_points, list) and watch_points:
        _router()._append_distinct_note_part(
            note_parts, _prefixed_sentence("관전 포인트는", str(watch_points[0]))
        )

    uncertainty = analysis.get("uncertainty") or []
    if isinstance(uncertainty, list) and uncertainty:
        _router()._append_distinct_note_part(
            note_parts, _prefixed_sentence("확인 포인트는", str(uncertainty[0]))
        )

    swing_factors = analysis.get("swing_factors") or []
    if isinstance(swing_factors, list) and swing_factors:
        _router()._append_distinct_note_part(
            note_parts, _router()._ensure_sentence(str(swing_factors[0]))
        )

    verdict = _clean_summary_text(analysis.get("verdict"))
    if verdict:
        _router()._append_distinct_note_part(note_parts, verdict)

    return _router()._build_compact_coach_note(note_parts, max_length=180)


def _polish_scheduled_partial_response(
    response_data: Dict[str, Any],
    *,
    game_status_bucket: str,
    grounding_reasons: List[str],
) -> Dict[str, Any]:
    if str(game_status_bucket or "").upper() != "SCHEDULED":
        return response_data

    polished = deepcopy(response_data)

    def _polish_text(value: Any, *, markdown: bool = False) -> Any:
        if not isinstance(value, str):
            return value
        updated = value
        for source, replacement in SCHEDULED_REVIEW_LANGUAGE_REPLACEMENTS:
            updated = updated.replace(source, replacement)
        for source, replacement in SCHEDULED_USER_FACING_REPLACEMENTS:
            updated = updated.replace(source, replacement)
        for source, replacement in RESPONSE_LANGUAGE_QUALITY_REPLACEMENTS:
            updated = updated.replace(source, replacement)
        for pattern, replacement in RESPONSE_LANGUAGE_QUALITY_REGEX_REPLACEMENTS:
            updated = pattern.sub(replacement, updated)
        updated = _cleanup_placeholder_phrase(updated)
        updated = updated.replace("핵심 자원와", "핵심 자원과")
        bullpen_copy_markers = (
            "데이터 부족",
            "데이터 결측",
            "공식 데이터",
            "예측하기 어렵",
            "판단하기 어렵",
            "미확정",
        )
        if "불펜 비중" in updated and any(
            marker in updated for marker in bullpen_copy_markers
        ):
            updated = updated.replace("불펜 비중", "불펜 운용")
        updated = re.sub(r"[^\S\n]{2,}", " ", updated).strip()
        if markdown:
            updated = _normalize_detailed_markdown_layout(updated)
        return updated

    for key in ("headline", "coach_note"):
        polished[key] = _polish_text(polished.get(key))

    polished["detailed_markdown"] = _polish_text(
        polished.get("detailed_markdown"),
        markdown=True,
    )

    for metric in polished.get("key_metrics", []) or []:
        if not isinstance(metric, dict):
            continue
        metric["label"] = _polish_text(metric.get("label"))
        metric["value"] = _polish_text(metric.get("value"))
        metric_label = _clean_summary_text(str(metric.get("label") or ""))
        metric_value = _clean_summary_text(str(metric.get("value") or ""))
        if metric_label == "불펜 비중" and (
            not metric_value
            or "데이터 부족" in metric_value
            or "비교가 어렵다" in metric_value
            or "정보 부족" in metric_value
            or "미확정" in metric_value
            or "결측" in metric_value
        ):
            metric["label"] = "불펜 운용"

    analysis = polished.get("analysis")
    if isinstance(analysis, dict):
        for key in ("summary", "verdict"):
            analysis[key] = _polish_text(analysis.get(key))
        for key in (
            "strengths",
            "weaknesses",
            "why_it_matters",
            "swing_factors",
            "watch_points",
            "uncertainty",
        ):
            items = analysis.get(key)
            if isinstance(items, list):
                analysis[key] = [_polish_text(item) for item in items]
        risks = analysis.get("risks")
        if isinstance(risks, list):
            for risk in risks:
                if isinstance(risk, dict):
                    risk["description"] = _polish_text(risk.get("description"))

        if _texts_are_redundant(
            str(analysis.get("summary") or ""),
            str(analysis.get("verdict") or ""),
        ):
            candidate_verdict = _scheduled_verdict_candidate(analysis)
            if candidate_verdict and not _texts_are_redundant(
                str(analysis.get("summary") or ""), candidate_verdict
            ):
                analysis["verdict"] = candidate_verdict

        coach_note = str(polished.get("coach_note") or "")
        if (
            not coach_note
            or _texts_are_redundant(coach_note, str(analysis.get("summary") or ""))
            or _texts_are_redundant(coach_note, str(analysis.get("verdict") or ""))
            or len(_normalized_text_key(coach_note)) < 24
        ):
            rebuilt_note = _rebuild_scheduled_coach_note(analysis)
            if rebuilt_note:
                polished["coach_note"] = rebuilt_note

    return polished


def _normalize_detailed_markdown_layout(text: str) -> str:
    updated = str(text or "").replace("\r\n", "\n")
    if not updated:
        return updated
    for header in _router()._all_focus_section_headers():
        updated = re.sub(
            rf"(?m)^\s*[-*]\s*\*{{1,2}}\s*\n+\s*({re.escape(header)})\*{{1,2}}\s*:\s*(.+?)\s*$",
            r"\1\n- \2",
            updated,
        )
        updated = re.sub(
            rf"(?m)^\s*[-*]\s*\*{{0,2}}\s*({re.escape(header)})\*{{1,2}}\s*:\s*(.+?)\s*$",
            r"\1\n- \2",
            updated,
        )
        updated = re.sub(
            rf"(?m)^({re.escape(header)})\*{{1,2}}\s*:\s*(.+?)\s*$",
            r"\1\n- \2",
            updated,
        )
        updated = re.sub(
            rf"(?m)^({re.escape(header)})\s*:\s*(.+?)\s*$",
            r"\1\n- \2",
            updated,
        )
    updated = re.sub(r"(?<!^)(?<!\n)\s*(##\s+)", r"\n\n\1", updated)
    updated = re.sub(r"(?m)^\-\s*$\n?", "", updated)
    updated = re.sub(r"\n{3,}", "\n\n", updated)
    lines = [line.rstrip() for line in updated.split("\n")]
    return "\n".join(lines).strip()


def _normalize_response_markdown_layout(
    response_data: Dict[str, Any],
) -> Dict[str, Any]:
    normalized = deepcopy(response_data)
    normalized["detailed_markdown"] = _normalize_detailed_markdown_layout(
        normalized.get("detailed_markdown") or ""
    )
    return normalized


def _soften_scheduled_partial_tone(
    response_data: Dict[str, Any],
    *,
    game_status_bucket: str,
    grounding_reasons: List[str],
) -> Dict[str, Any]:
    if not _is_scheduled_partial_context(game_status_bucket, grounding_reasons):
        return response_data

    softened = deepcopy(response_data)

    def _soften_text(value: Any) -> Any:
        if not isinstance(value, str):
            return value
        updated = value
        for source, replacement in SCHEDULED_PARTIAL_TONE_REPLACEMENTS:
            updated = updated.replace(source, replacement)
        for source, replacement in SCHEDULED_REVIEW_LANGUAGE_REPLACEMENTS:
            updated = updated.replace(source, replacement)
        return updated

    for key in ("headline", "detailed_markdown", "coach_note"):
        softened[key] = _soften_text(softened.get(key))

    analysis = softened.get("analysis")
    if isinstance(analysis, dict):
        for key in ("summary", "verdict"):
            analysis[key] = _soften_text(analysis.get(key))
        for key in (
            "strengths",
            "weaknesses",
            "why_it_matters",
            "swing_factors",
            "watch_points",
            "uncertainty",
        ):
            items = analysis.get(key)
            if isinstance(items, list):
                analysis[key] = [_soften_text(item) for item in items]
        risks = analysis.get("risks")
        if isinstance(risks, list):
            for risk in risks:
                if isinstance(risk, dict):
                    risk["description"] = _soften_text(risk.get("description"))

    for metric in softened.get("key_metrics", []) or []:
        if isinstance(metric, dict):
            metric["label"] = _soften_text(metric.get("label"))
            metric["value"] = _soften_text(metric.get("value"))

    return softened


def _sanitize_response_placeholders(
    response_data: Dict[str, Any],
    *,
    used_evidence: List[str],
) -> Dict[str, Any]:
    sanitized = deepcopy(response_data)
    recent_form_available = any(
        evidence_key in used_evidence
        for evidence_key in ("team_recent_form", "opponent_recent_form")
    )

    def _sanitize_text(value: Any) -> Any:
        if not isinstance(value, str):
            return value
        updated = _replace_placeholder_literals(value)
        if not recent_form_available:
            updated = TEAM_ZERO_RECORD_PLACEHOLDER_PATTERN.sub(
                r"\1 데이터 부족", updated
            )
            updated = ZERO_RECORD_PLACEHOLDER_PATTERN.sub("데이터 부족", updated)
            updated = _cleanup_placeholder_phrase(updated)
            updated = _cleanup_unsupported_recent_form_text(updated)
        return _cleanup_language_artifacts(updated)

    for key in ("headline", "detailed_markdown", "coach_note"):
        sanitized[key] = _sanitize_text(sanitized.get(key))

    for metric in sanitized.get("key_metrics", []) or []:
        if not isinstance(metric, dict):
            continue
        metric["label"] = _sanitize_text(metric.get("label"))
        metric["value"] = _sanitize_text(metric.get("value"))

    analysis = sanitized.get("analysis")
    if isinstance(analysis, dict):
        for key in ("summary", "verdict"):
            analysis[key] = _sanitize_text(analysis.get(key))
        for key in (
            "strengths",
            "weaknesses",
            "why_it_matters",
            "swing_factors",
            "watch_points",
            "uncertainty",
        ):
            items = analysis.get(key)
            if isinstance(items, list):
                analysis[key] = [_sanitize_text(item) for item in items]
        risks = analysis.get("risks")
        if isinstance(risks, list):
            for risk in risks:
                if isinstance(risk, dict):
                    risk["description"] = _sanitize_text(risk.get("description"))

    return sanitized


def _text_contains_unsupported_numeric_claim(
    value: Any, unsupported_tokens: Set[str]
) -> bool:
    if not isinstance(value, str) or not value.strip() or not unsupported_tokens:
        return False
    return bool(collect_numeric_tokens(value) & unsupported_tokens)


def _strip_unsupported_numeric_lines(text: str, unsupported_tokens: Set[str]) -> str:
    if not text.strip():
        return text

    if "\n" in text:
        kept_lines: List[str] = []
        for raw_line in text.splitlines():
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("## "):
                kept_lines.append(raw_line)
                continue
            if _text_contains_unsupported_numeric_claim(raw_line, unsupported_tokens):
                continue
            kept_lines.append(raw_line)
        return _normalize_detailed_markdown_layout("\n".join(kept_lines))

    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    kept_sentences = [
        sentence
        for sentence in sentences
        if sentence
        and not _text_contains_unsupported_numeric_claim(sentence, unsupported_tokens)
    ]
    if kept_sentences:
        return " ".join(kept_sentences).strip()
    return ""


def _repair_analysis_fields_after_numeric_sanitization(
    response_data: Dict[str, Any],
) -> Dict[str, Any]:
    repaired = deepcopy(response_data)
    analysis = repaired.get("analysis")
    if not isinstance(analysis, dict):
        return repaired

    candidates = _router()._iter_response_text_candidates(repaired)
    fallback_text = next((item for item in candidates if item.strip()), "")

    summary = str(analysis.get("summary") or "").strip()
    verdict = str(analysis.get("verdict") or "").strip()
    coach_note = str(repaired.get("coach_note") or "").strip()

    if not summary and fallback_text:
        analysis["summary"] = fallback_text
        summary = fallback_text
    if not verdict and (summary or fallback_text):
        analysis["verdict"] = summary or fallback_text
        verdict = analysis["verdict"]
    if not coach_note and (verdict or summary or fallback_text):
        repaired["coach_note"] = verdict or summary or fallback_text

    return repaired


def _sanitize_response_unsupported_numeric_claims(
    response_data: Dict[str, Any],
    *,
    unsupported_tokens: List[str],
) -> Dict[str, Any]:
    sanitized = deepcopy(response_data)
    token_set = {token for token in unsupported_tokens if token}
    if not token_set:
        return sanitized

    for key in ("headline", "coach_note"):
        value = sanitized.get(key)
        if isinstance(value, str):
            sanitized[key] = _strip_unsupported_numeric_lines(value, token_set)

    detailed_markdown = sanitized.get("detailed_markdown")
    if isinstance(detailed_markdown, str):
        sanitized["detailed_markdown"] = _strip_unsupported_numeric_lines(
            detailed_markdown, token_set
        )

    key_metrics = sanitized.get("key_metrics") or []
    if isinstance(key_metrics, list):
        sanitized["key_metrics"] = [
            metric
            for metric in key_metrics
            if not (
                isinstance(metric, dict)
                and (
                    _text_contains_unsupported_numeric_claim(
                        metric.get("label"), token_set
                    )
                    or _text_contains_unsupported_numeric_claim(
                        metric.get("value"), token_set
                    )
                )
            )
        ]

    analysis = sanitized.get("analysis")
    if isinstance(analysis, dict):
        for key in ("summary", "verdict"):
            value = analysis.get(key)
            if isinstance(value, str):
                analysis[key] = _strip_unsupported_numeric_lines(value, token_set)
        for key in (
            "strengths",
            "weaknesses",
            "why_it_matters",
            "swing_factors",
            "watch_points",
            "uncertainty",
        ):
            items = analysis.get(key)
            if isinstance(items, list):
                analysis[key] = [
                    item
                    for item in items
                    if not _text_contains_unsupported_numeric_claim(item, token_set)
                ]
        risks = analysis.get("risks")
        if isinstance(risks, list):
            analysis["risks"] = [
                risk
                for risk in risks
                if not (
                    isinstance(risk, dict)
                    and _text_contains_unsupported_numeric_claim(
                        risk.get("description"), token_set
                    )
                )
            ]

    sanitized = _repair_analysis_fields_after_numeric_sanitization(sanitized)
    sanitized["detailed_markdown"] = _normalize_detailed_markdown_layout(
        sanitized.get("detailed_markdown") or ""
    )
    return sanitized


def _response_mentions_disallowed_entities(
    response_data: Dict[str, Any],
    allowed_names: Set[str],
) -> bool:
    return bool(_find_disallowed_entities(response_data, allowed_names))
