#!/usr/bin/env python3
"""Step 1 (read-only): decision CSV for cross-team duplicate player-season pairs.

Buckets and default decisions:
  same_franchise   keep the modern code (DB over OB)
  one_game_team    keep the row whose team appears in regular-season game stats
  multi_game_team  keep both (mid-season trade); review if stats are identical
  no_evidence      keep both as UNRESOLVED

A row is only marked for retirement when dropping it loses no statistic
(EXACT / SURVIVOR_SUPERSET over every stat column). Groups of three or more rows
pairs without a clear modern code, and placeholder players (타자대표_1983) always go
to REVIEW_REQUIRED.

Usage:
    python scripts/generate_cross_team_decision_csv.py \
        --baseball-db-url "$AI_BASEBALL_DB_URL" \
        --rag-db-url "$POSTGRES_DB_URL" \
        --output reports/cross_team_duplicate_decisions.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.cross_team_duplicates_common import (  # noqa: E402
    GAME_STATS_TABLES,
    LEGACY_TO_MODERN_TEAM,
    SeasonRow,
    connect,
    count_active_chunks,
    evidence_bucket,
    fetch_duplicate_pairs,
    fetch_player_names,
    fetch_regular_game_teams,
    is_placeholder_player,
    load_franchise_map,
    stat_differences,
)

CSV_COLUMNS = [
    "table_name",
    "player_id",
    "player_name",
    "season",
    "league",
    "level",
    "group_size",
    "row_a_id",
    "row_a_team_code",
    "row_a_canonical_team",
    "row_a_effective_team",
    "row_a_franchise_id",
    "row_b_id",
    "row_b_team_code",
    "row_b_canonical_team",
    "row_b_effective_team",
    "row_b_franchise_id",
    "evidence_bucket",
    "game_teams_found",
    "stat_diff_status",
    "stat_diff_columns",
    "decision",
    "survivor_row_id",
    "retire_row_id",
    "survivor_team",
    "retire_team",
    "retire_active_rag_chunks",
    "survivor_active_rag_chunks",
    "rag_action",
    "notes",
]
SAFE_STAT_STATUSES = {"EXACT", "SURVIVOR_SUPERSET"}


def _pick_modern_survivor(
    a: SeasonRow, b: SeasonRow
) -> Optional[Tuple[SeasonRow, SeasonRow]]:
    """Prefer the modern code; None when neither code nor canonical decides."""
    for attribute in ("effective_team", "team_code"):
        a_legacy = getattr(a, attribute) in LEGACY_TO_MODERN_TEAM
        b_legacy = getattr(b, attribute) in LEGACY_TO_MODERN_TEAM
        if a_legacy != b_legacy:
            return (b, a) if a_legacy else (a, b)
    return None


def _same_recorded_totals(a: SeasonRow, b: SeasonRow) -> bool:
    """True when every stat both rows record is equal: not a per-club split."""
    return all(
        value == b.stats.get(column)
        for column, value in a.stats.items()
        if column != "extra_stats"
        and value is not None
        and b.stats.get(column) is not None
    )


def evaluate_pair(
    a: SeasonRow,
    b: SeasonRow,
    game_teams: Set[str],
    rag_counts: Mapping[str, int],
    player_name: str = "",
) -> Dict[str, Any]:
    bucket, matched = evidence_bucket(asdict(a), asdict(b), game_teams)
    chosen: Optional[Tuple[SeasonRow, SeasonRow]] = None
    if bucket == "same_franchise":
        chosen = _pick_modern_survivor(a, b)
    elif bucket == "one_game_team":
        chosen = (a, b) if matched == ["A"] else (b, a)

    survivor, retire = chosen if chosen else (None, None)
    kept, dropped = chosen if chosen else (a, b)
    stat_diff, stat_columns = stat_differences(kept.stats, dropped.stats)

    if bucket == "no_evidence":
        decision, notes = "UNRESOLVED", "keep both until an operator verifies"
    elif bucket == "multi_game_team":
        if _same_recorded_totals(a, b):
            decision = "REVIEW_REQUIRED"
            notes = "both clubs carry the same season totals; per-club split is missing"
        else:
            decision, notes = "KEEP_BOTH_TRADE", "mid-season trade"
    elif chosen is None:
        decision = "REVIEW_REQUIRED"
        notes = "same franchise but no modern/legacy code decides the survivor"
    elif stat_diff not in SAFE_STAT_STATUSES:
        decision = "REVIEW_REQUIRED"
        notes = f"retiring {retire.team_code} would lose or contradict stats"
    else:
        decision = "RETIRE_ROW_B" if retire is b else "RETIRE_ROW_A"
        notes = f"keep {survivor.team_code}, retire {retire.team_code}"

    if a.group_size > 2 and decision != "UNRESOLVED":
        decision = "REVIEW_REQUIRED"
        notes = f"{a.group_size} rows in this player-season; {notes}"

    if is_placeholder_player(player_name):
        # Retiring one alias would leave fabricated statistics behind.
        decision = "REVIEW_REQUIRED"
        notes = "MANUAL_BASEBALL_DATA_REQUIRED: placeholder player, not a real record"

    retire_rag = rag_counts.get(retire.row_id, 0) if retire else 0
    survivor_rag = rag_counts.get(survivor.row_id, 0) if survivor else 0
    rag_action = "NONE"
    if decision.startswith("RETIRE_") and retire_rag:
        rag_action = (
            "TRANSITION_ONLY" if survivor_rag else "REINDEX_SURVIVOR_THEN_TRANSITION"
        )

    record: Dict[str, Any] = {
        "table_name": a.table_name,
        "player_id": a.player_id,
        "player_name": player_name,
        "season": a.season,
        "league": a.league,
        "level": a.level,
        "group_size": a.group_size,
        "evidence_bucket": bucket,
        "game_teams_found": "|".join(sorted(game_teams)),
        "stat_diff_status": stat_diff,
        "stat_diff_columns": "|".join(stat_columns),
        "decision": decision,
        "survivor_row_id": survivor.row_id if survivor else "",
        "retire_row_id": retire.row_id if retire else "",
        "survivor_team": survivor.effective_team if survivor else "",
        "retire_team": retire.effective_team if retire else "",
        "retire_active_rag_chunks": retire_rag,
        "survivor_active_rag_chunks": survivor_rag,
        "rag_action": rag_action,
        "notes": notes,
    }
    for prefix, row in (("row_a", a), ("row_b", b)):
        record[f"{prefix}_id"] = row.row_id
        record[f"{prefix}_team_code"] = row.team_code
        record[f"{prefix}_canonical_team"] = row.canonical_team_code
        record[f"{prefix}_effective_team"] = row.effective_team
        record[f"{prefix}_franchise_id"] = (
            "" if row.franchise_id is None else row.franchise_id
        )
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description="Cross-team duplicate decision CSV")
    parser.add_argument(
        "--baseball-db-url",
        default=os.getenv("AI_BASEBALL_DB_URL") or os.getenv("POSTGRES_DB_URL"),
    )
    parser.add_argument(
        "--rag-db-url",
        default=os.getenv("AI_RAG_DB_URL") or os.getenv("POSTGRES_DB_URL"),
        help="Defaults to the baseball DB URL when omitted",
    )
    parser.add_argument(
        "--output", default="reports/cross_team_duplicate_decisions.csv"
    )
    args = parser.parse_args()
    if not args.baseball_db_url:
        print("ERROR: --baseball-db-url is required.", file=sys.stderr)
        return 1

    records: List[Dict[str, Any]] = []
    with (
        connect(args.baseball_db_url, readonly=True) as baseball_conn,
        connect(args.rag_db_url or args.baseball_db_url, readonly=True) as rag_conn,
    ):
        franchise_map = load_franchise_map(baseball_conn)
        for table, game_table in GAME_STATS_TABLES.items():
            pairs = fetch_duplicate_pairs(baseball_conn, table, franchise_map)
            game_teams = fetch_regular_game_teams(
                baseball_conn, game_table, {(a.player_id, a.season) for a, _ in pairs}
            )
            rag_counts = count_active_chunks(
                rag_conn,
                table,
                {r.row_id: r.chunk_keys() for pair in pairs for r in pair},
            )
            names = fetch_player_names(baseball_conn, {a.player_id for a, _ in pairs})
            records.extend(
                evaluate_pair(
                    a,
                    b,
                    game_teams.get((a.player_id, a.season), set()),
                    rag_counts,
                    names.get(a.player_id, ""),
                )
                for a, b in pairs
            )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(records)

    print(f"Wrote {len(records)} pairs to {out_path}")
    for column in ("evidence_bucket", "decision", "stat_diff_status", "rag_action"):
        print(f"  By {column}: {dict(Counter(r[column] for r in records))}")
    # Shows, e.g., DB/OB pairs that landed outside same_franchise.
    by_team_pair = Counter(
        (
            "/".join(sorted((r["row_a_team_code"], r["row_b_team_code"]))),
            r["evidence_bucket"],
        )
        for r in records
    )
    print("  By raw team pair and bucket:")
    for (teams, bucket), count in sorted(by_team_pair.items()):
        print(f"    {teams:<9} {bucket:<16} {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
