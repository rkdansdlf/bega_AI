"""Temporary block for fabricated ``타자대표_YYYY`` / ``투수대표_YYYY`` players.

The baseball source DB holds 36 invented players (1983-2000) whose identical
season lines rank among real leaders. Until the data owner removes them they
must not reach search results, leaderboards, or averages. This only hides rows;
it never repairs or replaces a value.

Remove this module and its call sites once
``docs/operations/cross-team-duplicate-season-data-work-order-2026-12-23.md``
(root repo), task 1, is complete.
"""

import re
from typing import Any, Mapping

PLACEHOLDER_NAME_RE = re.compile(r"(?:타자|투수)대표_[0-9]{4}")
# {year}01 is the fabricated batter, {year}11 the fabricated pitcher.
PLACEHOLDER_PLAYER_IDS = tuple(
    year * 100 + suffix for year in range(1983, 2001) for suffix in (1, 11)
)
_ID_LIST_SQL = ", ".join(f"'{player_id}'" for player_id in PLACEHOLDER_PLAYER_IDS)


def real_player_sql(column: str = "player_id") -> str:
    """Parameter-free predicate, valid on PostgreSQL and Oracle.

    Compares as text so it works whether the column is numeric or a string.
    """
    return f"CAST({column} AS VARCHAR(20)) NOT IN ({_ID_LIST_SQL})"


def mentions_placeholder_player(row: Mapping[str, Any]) -> bool:
    """True when a chunk's title or text names a fabricated player."""
    return any(
        PLACEHOLDER_NAME_RE.search(str(row.get(key) or ""))
        for key in ("title", "content")
    )
