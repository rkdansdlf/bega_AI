"""Side-effect free retrieval post-processing helpers for the RAG pipeline."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from app.core.retrieval_policy import annotate_relaxation

TEAM_MAP = {
    "KIA": "KIA 타이거즈",
    "HT": "KIA 타이거즈",
    "기아": "KIA 타이거즈",
    "LG": "LG 트윈스",
    "DB": "두산 베어스",
    "DO": "두산 베어스",
    "OB": "두산 베어스",
    "두산": "두산 베어스",
    "롯데": "롯데 자이언츠",
    "삼성": "삼성 라이온즈",
    "키움": "키움 히어로즈",
    "KH": "키움 히어로즈",
    "KI": "키움 히어로즈",
    "WO": "키움 히어로즈",
    "NX": "키움 히어로즈",
    "한화": "한화 이글스",
    "KT": "KT 위즈",
    "NC": "NC 다이노스",
    "SSG": "SSG 랜더스",
    "SK": "SSG 랜더스",
}
_RRF_QUERY_TOKEN_PATTERN = re.compile(r"[0-9A-Za-z가-힣+#]+")
_RRF_STOPWORDS = frozenset(
    {
        "알려줘",
        "알려",
        "말해줘",
        "말해",
        "해줘",
        "해주세요",
        "좀",
        "대한",
        "대해",
        "관련",
        "무엇",
        "뭐",
        "어떤",
        "누구",
        "the",
        "a",
        "an",
        "tell",
        "me",
        "about",
    }
)
_RRF_MAX_QUERY_TOKENS = 4
_RRF_LOG_PREVIEW_LEN = 140
_DEFINITION_CONTEXT_MARKERS: frozenset[str] = frozenset(
    {"컬럼", "테이블", "스키마", "extra_stats"}
)
_REGULATION_KEYWORDS = frozenset(
    {
        "규정",
        "규칙",
        "룰",
        "조항",
        "가능해",
        "허용",
        "금지",
        "벌칙",
        "징계",
        "반칙",
        "파울",
        "아웃",
        "세이프",
        "스트라이크",
        "볼",
        "홈런",
        "인플레이",
        "타이브레이크",
        "지명타자",
        "연장전",
        "콜드게임",
        "더블헤더",
        "비디오판독",
        "FA",
        "자유계약",
        "외국인선수",
        "몇명까지",
        "드래프트",
        "트레이드",
        "도박",
        "폭력",
        "약물",
        "심판",
        "모독",
        "퇴장",
        "플레이오프",
        "포스트시즌",
        "와일드카드",
        "웨이버",
        "한국시리즈",
        "몇팀",
        "보크",
        "방해",
        "인필드플라이",
        "그라운드룰",
        "몸에맞는공",
        "용어",
        "뜻",
        "의미",
        "정의",
        "설명",
        "조건",
        "언제적용",
        "세이브조건",
        "승리투수",
        "왕",
        "홈런왕",
        "득점왕",
        "순위",
        # 통계 지표(wrc+, ops, era, whip, babip, war, fip)는 제거:
        # → _STATISTICAL_KEYWORDS에 이미 포함되어 있고,
        #   규정 쿼리 오탐 시 source_table_in 필터로 통계 청크가 제외되는 문제 방지.
    }
)


def _build_retrieval_event_filter(
    final_filters: Dict[str, Any],
    *,
    actual_filters: Optional[Dict[str, Any]] = None,
    fallback_used: bool = False,
    fallback_stage: Optional[str] = "none",
) -> Dict[str, Any]:
    event_filter = dict(final_filters or {})
    event_filter["original_filters"] = dict(final_filters or {})
    event_filter["actual_filters"] = dict(
        actual_filters if actual_filters is not None else final_filters or {}
    )
    event_filter["fallback_used"] = bool(fallback_used)
    event_filter["fallback_stage"] = fallback_stage or "none"
    event_filter.update(
        annotate_relaxation(final_filters or {}, event_filter["actual_filters"])
    )
    return event_filter


def _build_citations(docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    citations: List[Dict[str, Any]] = []
    for doc in docs:
        citation = {
            "id": doc.get("id"),
            "title": doc.get("title", ""),
            "source_table": doc.get("source_table"),
            "source_row_id": doc.get("source_row_id"),
            "source_type": doc.get("source_type"),
            "source_uri": doc.get("source_uri"),
            "topic_key": doc.get("topic_key")
            or (doc.get("meta") or {}).get("topic_key"),
            "similarity": doc.get("similarity"),
            "combined_score": doc.get("combined_score"),
            "quality_score": doc.get("quality_score"),
            "valid_from": doc.get("valid_from"),
            "valid_to": doc.get("valid_to"),
            "expires_at": doc.get("expires_at"),
        }
        citations.append(
            {key: value for key, value in citation.items() if value is not None}
        )
    return citations


def _is_regulation_query_text(query: str) -> bool:
    query_lower = str(query or "").lower()
    if any(marker in query_lower for marker in _DEFINITION_CONTEXT_MARKERS):
        return False
    query_nospace = query_lower.replace(" ", "")
    return any(
        keyword in query_lower or keyword in query_nospace
        for keyword in _REGULATION_KEYWORDS
    )


def _context_source_priority(
    query: str, *, is_regulation: Optional[bool] = None
) -> Dict[str, int]:
    regulation_query = (
        _is_regulation_query_text(query) if is_regulation is None else is_regulation
    )
    if regulation_query:
        return {
            "kbo_regulations": 0,
            "kbo_definitions": 1,
            "markdown_docs": 2,
        }
    query_lower = str(query or "").lower()
    if any(marker in query_lower for marker in _DEFINITION_CONTEXT_MARKERS):
        return {
            "kbo_definitions": 0,
            "markdown_docs": 1,
            "kbo_regulations": 2,
        }
    return {"markdown_docs": 0, "kbo_definitions": 1, "kbo_regulations": 2}


def _sort_docs_for_context(
    docs: List[Dict[str, Any]], *, is_regulation: bool, query: str = ""
) -> List[Dict[str, Any]]:
    """Order retrieved context without overriding semantic relevance within a source."""
    source_priority = _context_source_priority(
        query,
        is_regulation=is_regulation,
    )
    return sorted(
        docs,
        key=lambda doc: source_priority.get(str(doc.get("source_table") or ""), 3),
    )


def _preview_text(value: str, max_len: int = _RRF_LOG_PREVIEW_LEN) -> str:
    text = (value or "").strip()
    if len(text) <= max_len:
        return text
    return text[:max_len] + "..."


def _append_unique_term(terms: List[str], seen: set[str], term: Any) -> None:
    normalized = str(term).strip()
    if not normalized:
        return
    key = normalized.lower()
    if key in seen:
        return
    seen.add(key)
    terms.append(normalized)


def _build_rrf_keyword(query: str, entity_filter: Optional[Any]) -> str:
    terms: List[str] = []
    seen: set[str] = set()

    if entity_filter is not None:
        player_name = getattr(entity_filter, "player_name", None)
        team_id = getattr(entity_filter, "team_id", None)
        season_year = getattr(entity_filter, "season_year", None)

        if player_name:
            _append_unique_term(terms, seen, player_name)
        if team_id:
            _append_unique_term(terms, seen, TEAM_MAP.get(str(team_id), str(team_id)))
        if season_year:
            _append_unique_term(terms, seen, season_year)

        for attr in (
            "stat_type",
            "award_type",
            "movement_type",
            "position_type",
            "game_date",
        ):
            value = getattr(entity_filter, attr, None)
            if value in (None, "", "any"):
                continue
            _append_unique_term(terms, seen, value)

    query_tokens_added = 0
    for token in _RRF_QUERY_TOKEN_PATTERN.findall(query):
        normalized = token.strip()
        lowered = normalized.lower()
        if (
            not normalized
            or lowered in _RRF_STOPWORDS
            or (len(normalized) == 1 and not normalized.isdigit())
        ):
            continue
        _append_unique_term(terms, seen, normalized)
        query_tokens_added += 1
        if query_tokens_added >= _RRF_MAX_QUERY_TOKENS:
            break

    if not terms:
        return query
    return " ".join(terms)
