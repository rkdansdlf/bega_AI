"""Canonical KBO game_status contract shared with KBO_playwright and bega_backend.

Canonical statuses written by ``KBO_playwright/src/utils/game_status.py``:
- ``SCHEDULED``: upcoming game (never aggregated as completed)
- ``LIVE``, ``DELAYED``, ``SUSPENDED``: in-progress / interrupted (never completed)
- ``COMPLETED``: finished game with a winner
- ``DRAW``: finished tied game (included in completed-game aggregations)
- ``CANCELLED``, ``POSTPONED``: non-played terminal states (never completed)
- ``UNRESOLVED_MISSING``: past scheduled game whose upstream record could not
  be confirmed (distinct from a missing DB row; never aggregated as completed)
"""

from __future__ import annotations

from typing import Tuple

CANONICAL_GAME_STATUSES: Tuple[str, ...] = (
    "SCHEDULED",
    "LIVE",
    "DELAYED",
    "SUSPENDED",
    "COMPLETED",
    "DRAW",
    "CANCELLED",
    "POSTPONED",
    "UNRESOLVED_MISSING",
)

# Canonical finished-game statuses plus legacy DB aliases (excluding legacy 'S'
# scheduled/start code, LIVE, CANCELLED, POSTPONED, and UNRESOLVED_MISSING).
COMPLETED_GAME_STATUSES: Tuple[str, ...] = (
    "COMPLETED",
    "DRAW",
    "FINAL",
    "FINISHED",
    "DONE",
    "END",
    "E",
    "F",
    "TIE",
    "D",
)


def completed_game_status_sql(table_alias: str = "g") -> str:
    """Return an ANSI-SQL predicate selecting completed/draw games only."""
    prefix = f"{table_alias}." if table_alias else ""
    literals = ", ".join(f"'{status}'" for status in COMPLETED_GAME_STATUSES)
    return f"UPPER(TRIM(COALESCE({prefix}game_status, ''))) IN ({literals})"
