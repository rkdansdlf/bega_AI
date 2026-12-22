#!/usr/bin/env python3
"""Step 4 (read-only): verify that cross-team duplicates stay resolved.

Fails (exit 2) when any of these hold:
  - a same_franchise or one_game_team pair remains
  - no_evidence pairs exceed --max-unresolved
  - an active RAG chunk points at a season row that does not exist
  - DELETE_PENDING chunks remain (--fail-on-delete-pending)
  - a migration 012 trigger is missing or disabled (--require-db-guards)
  - a retired row, its chunks, or its survivor contradict --backup-dir
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import psycopg  # noqa: E402

from scripts.cross_team_duplicates_common import (  # noqa: E402
    ACTIVE_CHUNK_SQL,
    GAME_STATS_TABLES,
    SEASON_TABLES,
    chunk_source_keys,
    connect,
    count_active_chunks,
    evidence_bucket,
    fetch_duplicate_pairs,
    fetch_regular_game_teams,
    is_known_source_row_id,
    load_franchise_map,
    strip_part,
)

BASEBALL_TRIGGERS = (
    "trg_guard_psb_same_franchise_dup",
    "trg_guard_psp_same_franchise_dup",
)
RAG_TRIGGERS = ("trg_guard_rag_chunks_retired_season_source",)
SAMPLE_LIMIT = 20


def _open_readonly(db_url: str) -> psycopg.Connection:
    return connect(db_url, readonly=True)


def _load_franchise_map(conn: psycopg.Connection) -> Dict[str, int]:
    return load_franchise_map(conn)


def _fetch_duplicate_pairs(
    conn: psycopg.Connection, table: str, franchise_map: Dict[str, int]
) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    pairs = fetch_duplicate_pairs(conn, table, franchise_map)
    return [(asdict(a), asdict(b)) for a, b in pairs]


def _fetch_regular_game_teams(
    conn: psycopg.Connection, table: str, keys: Set[Tuple[Any, int]]
) -> Dict[Tuple[Any, int], Set[str]]:
    return fetch_regular_game_teams(conn, table, keys)


def _live_keys(conn: psycopg.Connection, table: str) -> Dict[str, List[str]]:
    """Chunk source keys of every season row, by row id."""
    rows = conn.execute(
        f"SELECT id, player_id, season, team_code, league FROM {table}"
    ).fetchall()
    return {str(row["id"]): chunk_source_keys(*row.values()) for row in rows}


def _audit_rag_orphans_and_pending(
    baseball_conn: psycopg.Connection, rag_conn: psycopg.Connection
) -> Dict[str, Any]:
    orphans: Dict[str, int] = {}
    pending: Dict[str, int] = {}
    unparsed: Dict[str, int] = {}
    samples: List[Dict[str, str]] = []
    for table in SEASON_TABLES:
        chunks = rag_conn.execute(
            f"SELECT source_row_id FROM rag_chunks "
            f"WHERE source_table = %s AND {ACTIVE_CHUNK_SQL}",
            (table,),
        ).fetchall()
        live = {k for keys in _live_keys(baseball_conn, table).values() for k in keys}
        sources = [chunk["source_row_id"] for chunk in chunks]
        known = [source for source in sources if is_known_source_row_id(source)]
        missing = [source for source in known if strip_part(source) not in live]
        orphans[table] = len(missing)
        unparsed[table] = len(sources) - len(known)
        samples += [
            {"source_table": table, "source_row_id": source}
            for source in missing[:SAMPLE_LIMIT]
        ]
        pending[table] = rag_conn.execute(
            "SELECT COUNT(*) AS n FROM rag_chunks "
            "WHERE source_table = %s AND index_status = 'DELETE_PENDING'",
            (table,),
        ).fetchone()["n"]
    return {
        "orphan_active_chunks_by_table": orphans,
        "orphan_active_chunks_total": sum(orphans.values()),
        "orphan_samples": samples,
        "unparsed_active_chunks_by_table": unparsed,
        "delete_pending_by_table": pending,
        "delete_pending_total": sum(pending.values()),
    }


def _check_db_guards_installed(
    baseball_conn: psycopg.Connection, rag_conn: psycopg.Connection
) -> Dict[str, bool]:
    result: Dict[str, bool] = {}
    for conn, names in ((baseball_conn, BASEBALL_TRIGGERS), (rag_conn, RAG_TRIGGERS)):
        rows = conn.execute(
            "SELECT tgname FROM pg_trigger "
            "WHERE NOT tgisinternal AND tgenabled <> 'D' AND tgname = ANY(%s)",
            (list(names),),
        ).fetchall()
        installed = {row["tgname"] for row in rows}
        result.update({name: name in installed for name in names})
    return result


def _check_backup(
    baseball_conn: psycopg.Connection, rag_conn: psycopg.Connection, backup_dir: str
) -> List[str]:
    path = Path(backup_dir) / "backup_manifest.json"
    items = json.loads(path.read_text(encoding="utf-8"))["items"]
    problems: List[str] = []
    for table in SEASON_TABLES:
        mine = [item for item in items if item["table_name"] == table]
        retired = {item["retire_row_id"] for item in mine}
        survivors = {item["survivor_row_id"] for item in mine}
        live = _live_keys(baseball_conn, table)
        existing = set(live)
        keys = {row_id: live[row_id] for row_id in survivors & existing}
        for item in mine:
            row = item["retire_row_snapshot"]
            keys[item["retire_row_id"]] = chunk_source_keys(
                *(row[c] for c in ("id", "player_id", "season", "team_code", "league"))
            )
        active = count_active_chunks(rag_conn, table, keys)
        for row_id in sorted(retired & existing):
            problems.append(f"{table} id={row_id}: retired row still exists")
        for row_id in sorted(survivors - existing):
            problems.append(f"{table} id={row_id}: survivor row is missing")
        for row_id in sorted(i for i in retired if active.get(i)):
            problems.append(f"{table} id={row_id}: retired row has active chunks")
        for item in mine:
            survivor_id = item["survivor_row_id"]
            if item["retire_rag_snapshots"] and not active.get(survivor_id):
                problems.append(f"{table} id={survivor_id}: survivor has no chunk")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description="Cross-team duplicate re-audit")
    parser.add_argument(
        "--baseball-db-url",
        default=os.getenv("AI_BASEBALL_DB_URL") or os.getenv("POSTGRES_DB_URL"),
    )
    parser.add_argument(
        "--rag-db-url",
        default=os.getenv("AI_RAG_DB_URL") or os.getenv("POSTGRES_DB_URL"),
        help="Defaults to --baseball-db-url",
    )
    parser.add_argument("--max-unresolved", type=int)
    parser.add_argument("--fail-on-delete-pending", action="store_true")
    parser.add_argument("--require-db-guards", action="store_true")
    parser.add_argument("--backup-dir")
    parser.add_argument("--output", default="reports/cross_team_reaudit.json")
    args = parser.parse_args()
    if not args.baseball_db_url:
        print("ERROR: --baseball-db-url is required.", file=sys.stderr)
        return 1

    buckets: Counter = Counter()
    remaining: List[Dict[str, Any]] = []
    with (
        _open_readonly(args.baseball_db_url) as baseball_conn,
        _open_readonly(args.rag_db_url or args.baseball_db_url) as rag_conn,
    ):
        franchise_map = _load_franchise_map(baseball_conn)
        for table, game_table in GAME_STATS_TABLES.items():
            pairs = _fetch_duplicate_pairs(baseball_conn, table, franchise_map)
            game_teams = _fetch_regular_game_teams(
                baseball_conn,
                game_table,
                {(a["player_id"], a["season"]) for a, _ in pairs},
            )
            for a, b in pairs:
                teams = game_teams.get((a["player_id"], a["season"]), set())
                bucket, _ = evidence_bucket(a, b, teams)
                buckets[bucket] += 1
                if bucket in ("same_franchise", "one_game_team"):
                    remaining.append(
                        {
                            "table_name": table,
                            "player_id": a["player_id"],
                            "season": a["season"],
                            "bucket": bucket,
                            "row_ids": [a["row_id"], b["row_id"]],
                            "teams": [a["team_code"], b["team_code"]],
                        }
                    )
        rag_audit = _audit_rag_orphans_and_pending(baseball_conn, rag_conn)
        guards = _check_db_guards_installed(baseball_conn, rag_conn)
        backup_problems = (
            _check_backup(baseball_conn, rag_conn, args.backup_dir)
            if args.backup_dir
            else []
        )

    failures: List[str] = []
    for bucket in ("same_franchise", "one_game_team"):
        if buckets[bucket]:
            failures.append(f"{buckets[bucket]} {bucket} pair(s) remain")
    if args.max_unresolved is not None and buckets["no_evidence"] > args.max_unresolved:
        failures.append(
            f"{buckets['no_evidence']} unresolved pairs exceed {args.max_unresolved}"
        )
    if rag_audit["orphan_active_chunks_total"]:
        failures.append(
            f"{rag_audit['orphan_active_chunks_total']} orphan active RAG chunk(s)"
        )
    if args.fail_on_delete_pending and rag_audit["delete_pending_total"]:
        failures.append(
            f"{rag_audit['delete_pending_total']} DELETE_PENDING chunk(s) remain"
        )
    missing_guards = sorted(name for name, ok in guards.items() if not ok)
    if args.require_db_guards and missing_guards:
        failures.append(f"missing DB guards: {', '.join(missing_guards)}")
    failures.extend(backup_problems)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "passed": not failures,
        "failures": failures,
        "pairs_by_bucket": dict(buckets),
        "remaining_pairs": remaining,
        "rag": rag_audit,
        "db_guards": guards,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(f"{'PASS' if not failures else 'FAIL'}: {out_path}")
    print(f"  pairs by bucket: {dict(buckets)}")
    for failure in failures:
        print(f"  - {failure}")
    return 2 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
