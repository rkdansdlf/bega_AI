#!/usr/bin/env python3
"""Resolve Step 1 UNRESOLVED cross-team pairs with operator-provided KBO records.

Reads and writes CSV files only: no database and no network access. An operator
looks the records up and types them into the template.

    python scripts/resolve_unresolved_cross_team_csv.py export-template \
        --decision-csv reports/cross_team_duplicate_decisions.csv \
        --output reports/unresolved_external_lookup_template.csv

Fill ``official_team_codes`` (every club the player played for in that regular
season, e.g. ``KIA`` or ``LG|SSG``) and ``source_url``, then:

    python scripts/resolve_unresolved_cross_team_csv.py merge \
        --decision-csv reports/cross_team_duplicate_decisions.csv \
        --external-csv reports/unresolved_external_lookup_filled.csv \
        --output reports/cross_team_duplicate_decisions_enriched.csv

The output feeds retire_cross_team_duplicates.py. A row is marked for retirement
only under the Step 1 rules; anything doubtful stays UNRESOLVED or becomes
REVIEW_REQUIRED.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.cross_team_duplicates_common import franchise_code  # noqa: E402
from scripts.generate_cross_team_decision_csv import (  # noqa: E402
    SAFE_STAT_STATUSES,
)

KEY_COLUMNS = ("table_name", "player_id", "season", "league", "level")
TEMPLATE_COLUMNS = [
    *KEY_COLUMNS,
    "row_a_id",
    "row_a_effective_team",
    "row_b_id",
    "row_b_effective_team",
    "stat_diff_status",
    "official_team_codes",
    "source_url",
    "reviewer_note",
]
# Step 1 records the status with row A kept; keeping row B reverses it.
SWAPPED_STATUS = {
    "SURVIVOR_SUPERSET": "RETIRE_SUPERSET",
    "RETIRE_SUPERSET": "SURVIVOR_SUPERSET",
}

Key = Tuple[str, ...]
Evidence = Tuple[FrozenSet[str], str, str]  # teams, source_url, reviewer_note


def _read(path: Path, required: Sequence[str]) -> Tuple[List[str], List[Dict]]:
    # utf-8-sig: spreadsheet programs add a BOM when saving CSV.
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        columns = list(reader.fieldnames or [])
        missing = sorted(set(required) - set(columns))
        if missing:
            raise ValueError(f"{path} lacks columns {missing}")
        return columns, [
            {key: (value or "").strip() for key, value in row.items() if key}
            for row in reader
        ]


def _write(path: Path, columns: Sequence[str], rows: Sequence[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _key(row: Dict[str, str]) -> Key:
    return tuple(row[column] for column in KEY_COLUMNS)


def cmd_export_template(args: argparse.Namespace) -> int:
    _, rows = _read(Path(args.decision_csv), [*TEMPLATE_COLUMNS[:10], "decision"])
    template = [
        {column: row.get(column, "") for column in TEMPLATE_COLUMNS}
        for row in rows
        if row["decision"] == "UNRESOLVED"
    ]
    _write(Path(args.output), TEMPLATE_COLUMNS, template)
    print(f"Exported {len(template)} UNRESOLVED row(s) to {args.output}")
    return 0


def _load_evidence(path: Path) -> Dict[Key, Evidence]:
    _, rows = _read(path, [*KEY_COLUMNS, "official_team_codes", "source_url"])
    evidence: Dict[Key, Evidence] = {}
    for row in rows:
        teams = frozenset(
            franchise_code(token)
            for token in re.split(r"[|,;/\s]+", row["official_team_codes"])
            if token
        )
        if not teams:
            continue
        key = _key(row)
        if key in evidence and evidence[key][0] != teams:
            raise ValueError(f"{path} has contradicting team codes for {key}")
        evidence[key] = (teams, row["source_url"], row.get("reviewer_note", ""))
    return evidence


def _resolve(row: Dict[str, str], evidence: Optional[Evidence]) -> str:
    """Update one UNRESOLVED row in place and return the outcome name."""
    if evidence is None:
        return "no_external_record"
    teams, source, note = evidence
    official = "|".join(sorted(teams))
    suffix = f" [source={source}]" + (f" ({note})" if note else "")

    def unresolved(reason: str, outcome: str) -> str:
        row["notes"] = f"{reason}{suffix}"
        return outcome

    if (row["league"], row["level"]) != ("REGULAR", "KBO1"):
        return unresolved(
            "regular-season records do not cover this league/level", "not_covered"
        )
    if not re.match(r"https?://\S+$", source):
        return unresolved("source_url is missing or not a URL", "no_source")
    team_a = franchise_code(row["row_a_effective_team"])
    team_b = franchise_code(row["row_b_effective_team"])
    matched = [team for team in (team_a, team_b) if team in teams]
    if not matched:
        return unresolved(
            f"external_mismatch: official={official} matches neither row", "mismatch"
        )

    row["evidence_bucket"] = (
        "external_verified_multi_team"
        if len(matched) == 2
        else "external_verified_one_team"
    )
    row["rag_action"] = "NONE"

    def review(reason: str) -> str:
        row["decision"] = "REVIEW_REQUIRED"
        row["notes"] = f"external_verified: {reason}{suffix}"
        return "review_required"

    if teams - {team_a, team_b}:
        return review(
            f"MANUAL_BASEBALL_DATA_REQUIRED: official={official} includes a club "
            "with no row in this pair"
        )
    if int(row.get("group_size") or 2) > 2:
        return review(f"{row['group_size']} rows in this player-season")

    if len(matched) == 2:
        # Without a true conflict both rows may hold the same season totals.
        if (
            row["stat_diff_status"] != "CONFLICT"
            or row.get("stat_diff_columns") == "extra_stats"
        ):
            return review(f"both clubs ({official}) but no per-club split is visible")
        row["decision"] = "KEEP_BOTH_TRADE"
        row["notes"] = f"external_verified: mid-season trade ({official}){suffix}"
        return "keep_both_trade"

    keep, drop = ("a", "b") if team_a in teams else ("b", "a")
    if keep == "b":
        status = row["stat_diff_status"]
        row["stat_diff_status"] = SWAPPED_STATUS.get(status, status)
    row["survivor_row_id"] = row[f"row_{keep}_id"]
    row["retire_row_id"] = row[f"row_{drop}_id"]
    row["survivor_team"] = row[f"row_{keep}_effective_team"]
    row["retire_team"] = row[f"row_{drop}_effective_team"]
    if row["stat_diff_status"] not in SAFE_STAT_STATUSES:
        return review(
            f"retiring {row['retire_team']} would lose or contradict stats "
            f"({row['stat_diff_status']})"
        )
    row["decision"] = f"RETIRE_ROW_{drop.upper()}"
    row["rag_action"] = "VERIFY_LIVE_IN_STEP2"
    row["notes"] = f"external_verified: keep {row['survivor_team']}{suffix}"
    return f"retire_row_{drop}"


def cmd_merge(args: argparse.Namespace) -> int:
    columns, rows = _read(
        Path(args.decision_csv),
        [
            *TEMPLATE_COLUMNS[:10],
            "decision",
            "group_size",
            "evidence_bucket",
            "stat_diff_columns",
            "survivor_row_id",
            "retire_row_id",
            "survivor_team",
            "retire_team",
            "rag_action",
            "notes",
        ],
    )
    evidence = _load_evidence(Path(args.external_csv))
    stats: Counter = Counter(
        _resolve(row, evidence.get(_key(row)))
        for row in rows
        if row["decision"] == "UNRESOLVED"
    )
    _write(Path(args.output), columns, rows)
    print(f"Wrote {len(rows)} row(s) to {args.output}")
    print(f"  UNRESOLVED outcomes: {dict(stats)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resolve UNRESOLVED cross-team pairs with operator records"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export-template", help="Write the operator fill-in CSV")
    export.set_defaults(handler=cmd_export_template)
    merge = sub.add_parser("merge", help="Merge the filled CSV into the decisions")
    merge.set_defaults(handler=cmd_merge)
    merge.add_argument("--external-csv", required=True)
    for command in (export, merge):
        command.add_argument("--decision-csv", required=True)
        command.add_argument("--output", required=True)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
