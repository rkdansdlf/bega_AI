"""Constants and player-id helpers shared by DatabaseQueryTool and its mixins."""

from __future__ import annotations

from typing import Any

from app.core import kbo_metrics

_LEAGUE_CONTEXT = kbo_metrics.LeagueContext()
_DUPLICATE_PLAYER_ID_CANONICAL_MAP = {59359: 56632}
_PLAYER_SEASON_REGULAR_LEAGUE = "REGULAR"
_PLAYER_SEASON_KBO1_LEVEL = "KBO1"


def _canonical_player_id_expr(column: str) -> str:
    cases = " ".join(
        f"WHEN {int(duplicate_id)} THEN {int(canonical_id)}"
        for duplicate_id, canonical_id in _DUPLICATE_PLAYER_ID_CANONICAL_MAP.items()
    )
    return f"(CASE {column} {cases} ELSE {column} END)"


def _canonical_player_id_value(player_id: Any) -> Any:
    try:
        return _DUPLICATE_PLAYER_ID_CANONICAL_MAP.get(int(player_id), player_id)
    except (TypeError, ValueError):
        return player_id
