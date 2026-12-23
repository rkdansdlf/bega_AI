"""Player-name normalization and extraction for BaseballStatisticsAgent."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from app.core.entity_extractor import extract_player_names

from app.agents.planner_prompts import PLAYER_LLM_MULTI_NAME_CAP

INVALID_PLAYER_NAME_TOKENS = {
    "보면",
    "요약",
    "흐름",
    "강점",
    "약점",
    "리스크",
    "페이스",
    "어때",
    "가을야구",
    "플레이오프",
    "분석",
    "시즌",
    "최근",
    "젊은",
    "포지션",
    "비교하면",
    "데이터",
    "기준",
    "기준으",
}
PLAYER_NAME_NORMALIZATION_SUFFIXES = (
    "묶음으로",
    "묶음은",
    "묶음을",
    "라인으로",
    "라인은",
    "라인을",
    "축으로",
    "축에서",
    "축은",
    "축을",
    "처럼",
    "같은",
    "같이",
    "으로는",
    "으로",
    "이라고",
    "이라",
    "라고",
    "에게는",
    "에게",
    "에서",
    "과",
    "와",
    "을",
    "를",
    "은",
    "는",
    "이",
    "가",
    "도",
    "만",
)


class PlayerNameNormalizationMixin:
    def _normalize_player_name_candidate(self, raw_name: Any) -> str:
        name = str(raw_name or "").strip()
        if not name:
            return ""

        name = re.sub(r"^[\s\"'“”‘’\[\]\(\),./]+|[\s\"'“”‘’\[\]\(\),./]+$", "", name)
        if not name:
            return ""

        normalized = name
        for suffix in PLAYER_NAME_NORMALIZATION_SUFFIXES:
            if normalized.endswith(suffix):
                candidate = normalized[: -len(suffix)].strip()
                if len(candidate) >= 2:
                    normalized = candidate
                    break

        normalized = re.sub(
            r"^[\s\"'“”‘’\[\]\(\),./]+|[\s\"'“”‘’\[\]\(\),./]+$",
            "",
            normalized,
        )
        if len(normalized) >= 2:
            return normalized
        return name

    def _extract_llm_planner_player_name(self, entity_filter: Any) -> Optional[str]:
        for attr_name in ("player_name", "person_name", "name"):
            value = getattr(entity_filter, attr_name, None)
            if isinstance(value, str) and value.strip():
                normalized = self._normalize_player_name_candidate(value)
                if normalized:
                    return normalized
        return None

    def _extract_llm_planner_player_names(
        self, query: str, entity_filter: Any
    ) -> List[str]:
        player_names: List[str] = []
        seen: set[str] = set()

        delimited_names: List[str] = []
        query_segments = [
            segment.strip() for segment in re.split(r"[,/]", query) if segment.strip()
        ]
        if len(query_segments) >= 2:
            for segment in query_segments[: PLAYER_LLM_MULTI_NAME_CAP * 2]:
                first_token = re.split(r"\s+", segment, maxsplit=1)[0]
                normalized_name = self._normalize_player_name_candidate(first_token)
                if (
                    len(normalized_name) < 2
                    or normalized_name in INVALID_PLAYER_NAME_TOKENS
                    or normalized_name in delimited_names
                ):
                    continue
                delimited_names.append(normalized_name)
                if len(delimited_names) >= PLAYER_LLM_MULTI_NAME_CAP:
                    break

        explicit_player_name = self._extract_llm_planner_player_name(entity_filter)
        extracted_names = (
            delimited_names
            if len(delimited_names) >= 2
            else extract_player_names(query, limit=PLAYER_LLM_MULTI_NAME_CAP)
        )
        for raw_name in [explicit_player_name, *extracted_names]:
            name = self._normalize_player_name_candidate(raw_name)
            if len(name) < 2 or name in INVALID_PLAYER_NAME_TOKENS or name in seen:
                continue
            player_names.append(name)
            seen.add(name)
            if len(player_names) >= PLAYER_LLM_MULTI_NAME_CAP:
                break

        return player_names

    def _has_explicit_player_name(self, entity_filter: Any) -> bool:
        player_name = self._extract_llm_planner_player_name(entity_filter)
        return (
            isinstance(player_name, str)
            and len(player_name) >= 2
            and player_name not in INVALID_PLAYER_NAME_TOKENS
        )

    def _extract_player_name_batch(self, parameters: Dict[str, Any]) -> List[str]:
        raw_names = parameters.get("player_names")
        if not isinstance(raw_names, list):
            return []

        normalized: List[str] = []
        seen: set[str] = set()
        for value in raw_names:
            name = self._normalize_player_name_candidate(value)
            if len(name) < 2 or name in INVALID_PLAYER_NAME_TOKENS or name in seen:
                continue
            normalized.append(name)
            seen.add(name)
            if len(normalized) >= PLAYER_LLM_MULTI_NAME_CAP:
                break
        return normalized
