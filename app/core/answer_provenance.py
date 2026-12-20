"""Preserve answer provenance and fill missing identifiers from verified DB evidence."""

from __future__ import annotations

from typing import Any, Mapping

_DB_TIERS = {"db", "canonical_db", "database"}
_NON_DB_SOURCES = {
    "docs",
    "document",
    "documents",
    "search_documents",
    "verified_docs",
    "markdown_docs",
    "kbo_definitions",
    "kbo_regulations",
    "web",
    "web_search",
    "news",
    "official_api",
    "failed",
    "error",
    "cache",
    "predefined",
    "builtin_knowledge",
    "builtin_latest",
    "internal_static",
    "static_kbo_faq",
    "operator_data",
    "semantic_cache",
    "none",
    "mixed",
}


def _is_db_source(source: Mapping[str, Any]) -> bool:
    """Reject explicitly non-DB or failed entries even under a DB answer tier."""
    if source.get("verified") is not True or source.get("error"):
        return False
    for field in ("source_tier", "tier"):
        value = source.get(field)
        if value is not None and (
            not isinstance(value, str) or value.strip().lower() not in _DB_TIERS
        ):
            return False
    for field in ("source", "tool", "id"):
        value = source.get(field)
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in _NON_DB_SOURCES or any(
                normalized.startswith(f"{blocked}{separator}")
                for blocked in _NON_DB_SOURCES
                for separator in (".", ":", "/", "_", "-")
            ):
                return False
    return True


def fill_db_answer_sources(result: Mapping[str, Any]) -> dict[str, Any]:
    """Fill an empty answer source list without changing verification status."""
    payload = dict(result)
    if (
        payload.get("answer_sources")
        or payload.get("verified") is not True
        or payload.get("cancelled")
        or payload.get("error")
        or payload.get("fallback_answer_used")
    ):
        return payload
    tier = payload.get("source_tier")
    if not isinstance(tier, str) or tier.strip().lower() not in _DB_TIERS:
        return payload
    sources = payload.get("data_sources")
    if not isinstance(sources, list):
        return payload
    identifiers: list[str] = []
    for source in sources:
        if not isinstance(source, Mapping) or not _is_db_source(source):
            continue
        count = source.get("data_points")
        if type(count) is not int or count <= 0:
            continue
        identifier = source.get("id") or source.get("tool")
        if isinstance(identifier, str) and identifier.strip():
            identifier = identifier.strip()
            if identifier not in identifiers:
                identifiers.append(identifier)
                if len(identifiers) == 5:
                    break
    if identifiers:
        payload["answer_sources"] = [
            {
                "source_tier": "db",
                "title": None,
                "source_name": identifier,
                "url": None,
                "published_at": None,
            }
            for identifier in identifiers
        ]
    return payload
