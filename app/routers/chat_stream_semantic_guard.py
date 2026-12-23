"""Semantic cache guard, signature extraction, and serialization helpers for chat_stream.

Extracted from `app/routers/chat_stream.py` to isolate deterministic semantic-cache
safety gates (year/game-type/team/player/source-tier matching) and safe JSON
serialization from SSE streaming and DB cache orchestration. Re-exported from
`app/routers/chat_stream.py` for backward import compatibility.
"""

from __future__ import annotations

import json
import math
import re
from datetime import date, datetime
from typing import Any, Dict, List, Optional

from ..core.chat_cost_metrics import classify_chat_question_type
from ..core.entity_extractor import extract_player_names
from ..tools.team_code_resolver import CANONICAL_CODES, TeamCodeResolver
from .chat_stream_text import _normalize_cache_guard_text

# 일시적 내부 오류 메시지는 캐시하지 않습니다.
_NON_CACHEABLE_RESPONSE_MARKERS = (
    "질문 분석 중 오류가 발생했습니다.",
    "답변 생성 중 오류가 발생했습니다.",
    "서버 오류가 발생했습니다.",
    "잠시 후 다시 시도해주세요.",
    "질문 분석 중 오류가 발생했습니다",
    "답변 생성 중 오류가 발생했습니다",
    "서버 오류가 발생했습니다",
    "잠시 후 다시 시도해주세요",
    # 제로히트/정보없음 응답: 데이터가 나중에 인제스트되면 캐시된 정보없음 응답이
    # 계속 서빙되는 stale cache 문제를 방지한다. 서빙 시점에도 감지되면 캐시를 자동 삭제.
    "저장된 KBO 데이터에서는 관련 근거를 찾지 못했습니다",
    "현재 연결된 자료만으로는 질문에 대해 확인된 답을 만들지 못했습니다",
    "추정하지 않고 확인된 범위에서만 말씀드리겠습니다",
    "현재 연결된 자료",
    "자료만으로는",
    "단정하기 어렵",
    "Unknown",
)


def _is_non_cacheable_response(response_text: str) -> bool:
    normalized = _normalize_cache_guard_text(response_text)
    if not normalized:
        return True
    compact_markers = tuple(
        _normalize_cache_guard_text(marker)
        for marker in _NON_CACHEABLE_RESPONSE_MARKERS
    )
    return any(
        marker in normalized for marker in _NON_CACHEABLE_RESPONSE_MARKERS
    ) or any(marker in normalized for marker in compact_markers)


_TEAM_RESOLVER: TeamCodeResolver | None = None


def _get_team_resolver() -> TeamCodeResolver:
    global _TEAM_RESOLVER
    if _TEAM_RESOLVER is None:
        _TEAM_RESOLVER = TeamCodeResolver()
    return _TEAM_RESOLVER


def _coerce_filters_dict(filters: Any) -> Dict[str, Any]:
    if isinstance(filters, dict):
        return dict(filters)
    if isinstance(filters, str):
        try:
            parsed = json.loads(filters)
        except json.JSONDecodeError:
            return {}
        return dict(parsed) if isinstance(parsed, dict) else {}
    return {}


def _extract_semantic_guard_years(text: str, filters: Dict[str, Any]) -> set[int]:
    years = {
        int(match) for match in re.findall(r"(?<!\d)(19[8-9]\d|20[0-5]\d)(?!\d)", text)
    }
    for key, value in filters.items():
        if "year" not in str(key).lower() and "season" not in str(key).lower():
            continue
        values = value if isinstance(value, (list, tuple, set)) else [value]
        for item in values:
            try:
                year = int(str(item).strip())
            except (TypeError, ValueError):
                continue
            if 1982 <= year <= 2059:
                years.add(year)
    return years


def _extract_semantic_guard_game_types(text: str, filters: Dict[str, Any]) -> set[str]:
    normalized = text.upper()
    game_types: set[str] = set()
    if any(token in normalized for token in ("REGULAR", "정규", "페넌트")):
        game_types.add("REGULAR")
    if any(token in normalized for token in ("PRE", "시범")):
        game_types.add("PRE")
    if any(
        token in normalized for token in ("POST", "포스트", "가을", "KS", "한국시리즈")
    ):
        game_types.add("POST")

    for key, value in filters.items():
        lowered_key = str(key).lower()
        if "game_type" not in lowered_key and "league_type" not in lowered_key:
            continue
        values = value if isinstance(value, (list, tuple, set)) else [value]
        for item in values:
            raw = str(item or "").strip().upper()
            if raw in {"REGULAR", "PRE", "POST"}:
                game_types.add(raw)
            elif raw in {"0", "REG"}:
                game_types.add("REGULAR")
            elif raw == "1":
                game_types.add("PRE")
            elif raw in {"2", "3", "4", "5"}:
                game_types.add("POST")
    return game_types


def _extract_semantic_guard_teams(text: str, filters: Dict[str, Any]) -> set[str]:
    resolver = _get_team_resolver()
    teams: set[str] = set()
    text_upper = text.upper()

    for raw_name, canonical in resolver.name_to_canonical.items():
        if canonical not in CANONICAL_CODES:
            continue
        name = str(raw_name or "").strip()
        if not name:
            continue
        if re.search(r"[가-힣\s]", name):
            if name in text:
                teams.add(canonical)
            continue
        pattern = rf"(?<![A-Z0-9]){re.escape(name.upper())}(?![A-Z0-9])"
        if re.search(pattern, text_upper):
            teams.add(canonical)

    for key, value in filters.items():
        if "team" not in str(key).lower():
            continue
        values = value if isinstance(value, (list, tuple, set)) else [value]
        for item in values:
            canonical = resolver.resolve_canonical(str(item or ""))
            if canonical in CANONICAL_CODES:
                teams.add(canonical)
    return teams


def _extract_semantic_guard_players(
    text: str, filters: Dict[str, Any], *, question_type: str
) -> set[str]:
    players = (
        set(extract_player_names(text, limit=8))
        if question_type in {"player_analysis", "multi_player_narrative"}
        else set()
    )
    for key, value in filters.items():
        if "player" not in str(key).lower():
            continue
        values = value if isinstance(value, (list, tuple, set)) else [value]
        for item in values:
            normalized = str(item or "").strip()
            if normalized:
                players.add(normalized)
    return players


def _extract_semantic_guard_source_tier(
    filters: Dict[str, Any], source_tier: Any = None
) -> Optional[str]:
    raw = source_tier
    if raw is None:
        raw = filters.get("source_tier") or filters.get("expected_source_tier")
    normalized = str(raw or "").strip().lower()
    return normalized or None


def _build_semantic_guard_signature(
    *,
    question: str,
    filters: Any,
    source_tier: Any = None,
) -> Dict[str, Any]:
    filters_dict = _coerce_filters_dict(filters)
    question_type = classify_chat_question_type(question)
    return {
        "teams": sorted(_extract_semantic_guard_teams(question, filters_dict)),
        "players": sorted(
            _extract_semantic_guard_players(
                question,
                filters_dict,
                question_type=question_type,
            )
        ),
        "years": sorted(_extract_semantic_guard_years(question, filters_dict)),
        "game_types": sorted(
            _extract_semantic_guard_game_types(question, filters_dict)
        ),
        "source_tier": _extract_semantic_guard_source_tier(filters_dict, source_tier),
        "question_type": question_type,
    }


def _semantic_guard_dimension_matches(left: List[Any], right: List[Any]) -> bool:
    if not left and not right:
        return True
    return left == right


def _semantic_cache_quality_gate(
    *,
    question: str,
    filters: Optional[Dict[str, Any]],
    cached: Dict[str, Any],
) -> tuple[bool, Optional[str]]:
    current = _build_semantic_guard_signature(
        question=question,
        filters=filters,
    )
    cached_signature = _build_semantic_guard_signature(
        question=str(cached.get("question_text") or ""),
        filters=cached.get("filters_json"),
        source_tier=cached.get("source_tier"),
    )

    for key in ("teams", "players", "years", "game_types"):
        if not _semantic_guard_dimension_matches(current[key], cached_signature[key]):
            return False, f"{key}_mismatch"

    if current["question_type"] != cached_signature["question_type"]:
        return False, "question_type_mismatch"

    current_source_tier = current.get("source_tier")
    cached_source_tier = cached_signature.get("source_tier")
    if cached_source_tier in {"cache", "semantic_cache"}:
        return False, "source_tier_cache_reuse"
    if (
        current_source_tier
        and cached_source_tier
        and current_source_tier != cached_source_tier
    ):
        return False, "source_tier_mismatch"

    return True, None


def _safe_serialize(obj: Any) -> Any:
    """JSON 직렬화 가능한 형태로 객체를 변환합니다."""
    if obj is None:
        return None
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if hasattr(obj, "to_dict"):
        return _safe_serialize(obj.to_dict())
    if isinstance(obj, dict):
        return {key: _safe_serialize(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_serialize(item) for item in obj]
    if hasattr(obj, "__dict__"):
        return {key: _safe_serialize(value) for key, value in obj.__dict__.items()}
    return str(obj)


def _result_model_name(payload: Any) -> Optional[str]:
    if not isinstance(payload, dict):
        return None
    perf = payload.get("perf")
    if not isinstance(perf, dict):
        return None
    model = str(perf.get("model") or "").strip()
    return model or None
