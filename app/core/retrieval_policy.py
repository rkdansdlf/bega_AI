"""Retrieval filter safety policy.

Two guarantees live here:

1. Only known ``rag_chunks`` columns / ``meta.*`` JSON keys may become SQL
   identifiers. Filter *values* are always parameterised, but the key is
   interpolated, so it must come from an allowlist.
2. Retrieval fallback may relax *how* we search (``source_table``) but never
   *who/when* we search for (player, team, season) on factual queries —
   otherwise a "2025 KIA" question can be answered from 2024 LG chunks.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from .placeholder_players import mentions_placeholder_player

RETRIEVABLE_INDEX_STATUSES: Tuple[str, ...] = ("ACTIVE", "INDEXED")

ALLOWED_FILTER_COLUMNS = frozenset(
    {
        "season_year",
        "season_id",
        "league_type_code",
        "team_id",
        "player_id",
        "source_table",
        "source_type",
        "topic_key",
        "source_row_id",
    }
)
ALLOWED_JSON_COLUMNS = {"meta": "metadata", "metadata": "metadata"}
_JSON_KEY_RE = re.compile(r"^[A-Za-z0-9_]{1,64}$")

# Keys identifying the entity a factual answer is about. Never relaxed.
CORE_ENTITY_KEYS = ("player_id", "team_id", "season_year")
# Intents whose answers are not about a specific player/team/season.
RELAXABLE_INTENTS = frozenset(
    {"knowledge_explanation", "baseball_explainer", "general_conversation"}
)


class InvalidRetrievalFilter(ValueError):
    """Raised when a retrieval filter key is not on the allowlist."""


def resolve_filter_column(key: str) -> Tuple[str, Optional[str]]:
    """Return ``(sql_column, json_key_or_None)`` for an allowlisted filter key."""
    if not isinstance(key, str):
        raise InvalidRetrievalFilter(f"filter key must be str: {key!r}")
    if "." in key:
        json_field, json_key = key.split(".", 1)
        column = ALLOWED_JSON_COLUMNS.get(json_field)
        if column is None or not _JSON_KEY_RE.match(json_key):
            raise InvalidRetrievalFilter(f"unsupported filter key: {key!r}")
        return column, json_key
    if key not in ALLOWED_FILTER_COLUMNS:
        raise InvalidRetrievalFilter(f"unsupported filter key: {key!r}")
    return key, None


def protected_filter_keys(
    filters: Mapping[str, Any], *, intent: str = "", is_regulation: bool = False
) -> frozenset:
    """Filter keys that fallback must not remove for this query."""
    if is_regulation or intent in RELAXABLE_INTENTS:
        return frozenset()
    return frozenset(k for k in CORE_ENTITY_KEYS if filters.get(k) is not None)


def relaxed_fields(
    original: Mapping[str, Any], effective: Optional[Mapping[str, Any]]
) -> list:
    """Filter keys present in ``original`` but missing from ``effective``."""
    effective = effective or {}
    return sorted(k for k in original if k not in effective)


def assert_core_constraints_kept(
    original: Mapping[str, Any],
    effective: Optional[Mapping[str, Any]],
    protected: Iterable[str],
) -> None:
    dropped = set(relaxed_fields(original, effective)) & set(protected)
    if dropped:
        raise AssertionError(f"core entity constraints relaxed: {sorted(dropped)}")


def annotate_relaxation(
    original: Mapping[str, Any], effective: Optional[Mapping[str, Any]]
) -> Dict[str, Any]:
    fields = relaxed_fields(original, effective)
    return {"constraint_relaxed": bool(fields), "relaxed_fields": fields}


def index_status_visible_sql(column: str = "index_status") -> str:
    """Allowlist SQL predicate for ``rag_chunks.index_status``.

    Matches KBO_playwright's ``rag_index_lifecycle`` contract and Oracle RAG
    retrieval: only ``ACTIVE`` and ``INDEXED`` rows are retrievable. Legacy rows
    with ``NULL`` (predating ``005_rag_index_consistency.sql`` / ``010``) are
    treated as ``ACTIVE`` per the backfill contract, while ``PENDING``,
    ``STALE``, ``REINDEX_REQUIRED``, ``DELETE_PENDING``, ``TOMBSTONED``,
    ``DELETED``, ``PURGED``, and blank strings are all excluded.
    """
    allowed = ", ".join(f"'{status}'" for status in RETRIEVABLE_INDEX_STATUSES)
    return f"COALESCE({column}, 'ACTIVE') IN ({allowed})"


def active_chunk_visibility_clauses(
    *,
    include_index_status: bool = True,
    table_alias: Optional[str] = None,
) -> Tuple[str, ...]:
    """Canonical PostgreSQL WHERE predicates for retrievable ``rag_chunks`` rows.

    All predicates are parameter-free so they can be shared across vector,
    hybrid RRF, document exact-term, and regulation lookup queries without
    shifting positional bind parameters.
    """
    prefix = f"{table_alias}." if table_alias else ""
    clauses: List[str] = [
        f"COALESCE({prefix}is_active, true) = true",
        f"({prefix}expires_at IS NULL OR {prefix}expires_at > now())",
        f"({prefix}valid_from IS NULL OR {prefix}valid_from <= now())",
        f"({prefix}valid_to IS NULL OR {prefix}valid_to > now())",
        f"COALESCE(LOWER({prefix}meta->>'kbo_cleanup_tombstoned'), 'false') <> 'true'",
    ]
    if include_index_status:
        clauses.append(index_status_visible_sql(f"{prefix}index_status"))
    return tuple(clauses)


def _coerce_utc_datetime(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return (
            value.astimezone(timezone.utc)
            if value.tzinfo is not None
            else value.replace(tzinfo=timezone.utc)
        )
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
        return (
            parsed.astimezone(timezone.utc)
            if parsed.tzinfo is not None
            else parsed.replace(tzinfo=timezone.utc)
        )
    return None


def is_chunk_row_retrievable(
    row: Mapping[str, Any], *, now: Optional[datetime] = None
) -> bool:
    """Defense-in-depth Python check matching ``active_chunk_visibility_clauses``.

    Rows lacking lifecycle keys (e.g. narrow projections) are treated as
    already filtered by SQL; any lifecycle field present on the row is strictly
    validated before citations or prompt context are built.
    """
    reference_now = (
        now.astimezone(timezone.utc)
        if isinstance(now, datetime) and now.tzinfo is not None
        else (
            now.replace(tzinfo=timezone.utc)
            if isinstance(now, datetime)
            else datetime.now(timezone.utc)
        )
    )

    if mentions_placeholder_player(row):
        return False

    if "is_active" in row and row["is_active"] is False:
        return False

    if "index_status" in row:
        raw_status = row["index_status"]
        effective_status = "ACTIVE" if raw_status is None else str(raw_status).strip()
        if effective_status not in RETRIEVABLE_INDEX_STATUSES:
            return False

    valid_from = _coerce_utc_datetime(row.get("valid_from"))
    if valid_from is not None and valid_from > reference_now:
        return False

    valid_to = _coerce_utc_datetime(row.get("valid_to"))
    if valid_to is not None and valid_to <= reference_now:
        return False

    expires_at = _coerce_utc_datetime(row.get("expires_at"))
    if expires_at is not None and expires_at <= reference_now:
        return False

    for meta_key in ("meta", "metadata"):
        meta = row.get(meta_key)
        if isinstance(meta, Mapping):
            tombstoned = meta.get("kbo_cleanup_tombstoned")
            if tombstoned is True or str(tombstoned or "").strip().lower() == "true":
                return False

    return True


def filter_retrievable_chunks(
    rows: Iterable[Dict[str, Any]], *, now: Optional[datetime] = None
) -> List[Dict[str, Any]]:
    """Return only chunks satisfying the authoritative retrieval lifecycle policy."""
    return [row for row in rows if is_chunk_row_retrievable(row, now=now)]
