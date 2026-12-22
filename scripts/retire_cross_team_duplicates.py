#!/usr/bin/env python3
"""Step 2: retire approved cross-team duplicates with backup and rollback.

Consumes the CSV from generate_cross_team_decision_csv.py. Only RETIRE_ROW_A and
RETIRE_ROW_B are processed, and nothing is written without ``--apply``.

Order of work:
  preflight  lock both rows, re-check identity, stats and survivor RAG coverage
  backup     backup_manifest.json (rows + chunk states), before any mutation
  phase A    retired row's chunks -> DELETE_PENDING (hidden from retrieval)
  phase B    delete the retired season rows in one transaction
  phase C    chunks -> DELETED (skipped with --stop-at-delete-pending)

The season tables are owned by the crawler: align its writer first, or it can
insert the retired alias rows again.

Usage:
    python scripts/retire_cross_team_duplicates.py apply \
        --decision-csv reports/cross_team_duplicate_decisions.csv \
        --baseball-db-url "$AI_BASEBALL_DB_URL" --rag-db-url "$POSTGRES_DB_URL" \
        --backup-dir reports/cross_team_retire [--apply]
    python scripts/retire_cross_team_duplicates.py finalize-pending \
        --backup-dir reports/cross_team_retire --rag-db-url "$POSTGRES_DB_URL" [--apply]
    python scripts/retire_cross_team_duplicates.py rollback \
        --backup-dir reports/cross_team_retire \
        --baseball-db-url "$AI_BASEBALL_DB_URL" --rag-db-url "$POSTGRES_DB_URL" [--apply]
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import shlex
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import psycopg  # noqa: E402
from psycopg import sql  # noqa: E402

from scripts.cross_team_duplicates_common import (  # noqa: E402
    ACTIVE_CHUNK_SQL,
    SEASON_TABLES,
    chunk_source_keys,
    connect,
    effective_team,
    norm_code,
    stat_differences,
    table_columns,
)

CHUNK_KEY_COLUMNS = ("id", "player_id", "season", "team_code", "league")
RETIRE_DECISIONS = {"RETIRE_ROW_A", "RETIRE_ROW_B"}
UNSAFE_STAT_STATUSES = {"CONFLICT", "RETIRE_SUPERSET"}


@dataclass(frozen=True)
class RetirementTarget:
    table_name: str
    player_id: str
    season: int
    evidence_bucket: str
    decision: str
    stat_diff_status: str
    survivor_row_id: str
    retire_row_id: str
    survivor_team: str
    retire_team: str


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        # str() of Decimal/date/datetime/UUID is valid PostgreSQL input.
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)
        f.flush()
        os.fsync(f.fileno())
    tmp_path.replace(path)


def _load_manifest(backup_dir: str) -> Dict[str, Any]:
    path = Path(backup_dir) / "backup_manifest.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _load_targets_from_csv(csv_path: Path) -> Tuple[List[RetirementTarget], Counter]:
    targets: List[RetirementTarget] = []
    skipped: Counter = Counter()
    seen: Counter = Counter()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for raw in csv.DictReader(f):
            row = {key: (value or "").strip() for key, value in raw.items() if key}
            decision = row.get("decision", "")
            if decision not in RETIRE_DECISIONS:
                skipped[decision or "EMPTY"] += 1
                continue
            table = row["table_name"]
            survivor_id, retire_id = row["survivor_row_id"], row["retire_row_id"]
            if table not in SEASON_TABLES:
                raise ValueError(f"Unsupported table_name in CSV: {table!r}")
            if not survivor_id or not retire_id or survivor_id == retire_id:
                raise ValueError(f"Invalid survivor/retire row ids in CSV: {row}")
            seen.update([(table, survivor_id), (table, retire_id)])
            targets.append(
                RetirementTarget(
                    table_name=table,
                    player_id=row["player_id"],
                    season=int(row["season"]),
                    evidence_bucket=row.get("evidence_bucket", ""),
                    decision=decision,
                    stat_diff_status=row.get("stat_diff_status", ""),
                    survivor_row_id=survivor_id,
                    retire_row_id=retire_id,
                    survivor_team=norm_code(row["survivor_team"]),
                    retire_team=norm_code(row["retire_team"]),
                )
            )
    repeated = sorted(key for key, count in seen.items() if count > 1)
    if repeated:
        raise ValueError(f"Rows used by more than one retirement: {repeated}")
    return targets, skipped


def _get_table_columns(conn: psycopg.Connection, table_name: str) -> List[str]:
    return table_columns(conn, table_name)


def _fetch_season_row(
    conn: psycopg.Connection, table_name: str, row_id: str, *, lock: bool
) -> Optional[Dict[str, Any]]:
    query = sql.SQL("SELECT * FROM {} WHERE id = %s::bigint").format(
        sql.Identifier(table_name)
    )
    if lock:
        query += sql.SQL(" FOR UPDATE")
    return conn.execute(query, (row_id,)).fetchone()


def _fetch_active_chunks(
    rag_conn: psycopg.Connection, table_name: str, row: Dict[str, Any]
) -> List[Dict[str, Any]]:
    return rag_conn.execute(
        f"""
        SELECT id, source_table, source_row_id, index_status, is_active
          FROM rag_chunks
         WHERE source_table = %s
           AND regexp_replace(source_row_id, '#part[0-9]+$', '') = ANY(%s)
           AND {ACTIVE_CHUNK_SQL}
         ORDER BY id
        """,
        (table_name, chunk_source_keys(*(row[key] for key in CHUNK_KEY_COLUMNS))),
    ).fetchall()


def _run_reindex_command(template: str, target: RetirementTarget) -> None:
    cmd = [
        part.format(
            table=target.table_name,
            player_id=target.player_id,
            season=target.season,
            survivor_row_id=target.survivor_row_id,
            survivor_team=target.survivor_team,
        )
        for part in shlex.split(template)
    ]
    print(f"  [reindex] {target.table_name} id={target.survivor_row_id}")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Reindex command failed (rc={proc.returncode}) for "
            f"{target.table_name} id={target.survivor_row_id}: {proc.stderr.strip()}"
        )


def _update_rag_status(
    rag_conn: psycopg.Connection, chunk_ids: Sequence[Any], new_status: str
) -> int:
    if not chunk_ids:
        return 0
    return rag_conn.execute(
        """
        UPDATE rag_chunks
           SET index_status = %s, is_active = false, updated_at = now()
         WHERE id = ANY(%s)
        """,
        (new_status, list(chunk_ids)),
    ).rowcount


def _restore_rag_chunks(
    rag_conn: psycopg.Connection, manifest_items: Sequence[Dict[str, Any]]
) -> int:
    restored = 0
    for item in manifest_items:
        for chunk in item["retire_rag_snapshots"]:
            restored += rag_conn.execute(
                """
                UPDATE rag_chunks
                   SET index_status = %s, is_active = %s, updated_at = now()
                 WHERE id = %s
                """,
                (chunk["index_status"], chunk["is_active"], chunk["id"]),
            ).rowcount
    return restored


def _delete_season_row(
    baseball_conn: psycopg.Connection, table_name: str, row_id: str
) -> int:
    query = sql.SQL("DELETE FROM {} WHERE id = %s::bigint").format(
        sql.Identifier(table_name)
    )
    return baseball_conn.execute(query, (row_id,)).rowcount


def _restore_season_row(baseball_conn: psycopg.Connection, item: Dict[str, Any]) -> int:
    """Re-insert a snapshot; PostgreSQL converts every value to its column type."""
    table = item["table_name"]
    if table not in SEASON_TABLES:
        raise ValueError(f"Unsupported table_name in manifest: {table!r}")
    snapshot = item["retire_row_snapshot"]
    query = sql.SQL(
        "INSERT INTO {table} ({cols}) SELECT {cols} "
        "FROM json_populate_record(NULL::{table}, %s::json) "
        "ON CONFLICT (id) DO NOTHING"
    ).format(
        table=sql.Identifier(table),
        cols=sql.SQL(", ").join(sql.Identifier(column) for column in snapshot),
    )
    return baseball_conn.execute(query, (json.dumps(snapshot),)).rowcount


def _preflight(
    target: RetirementTarget,
    baseball_conn: psycopg.Connection,
    rag_conn: psycopg.Connection,
    args: argparse.Namespace,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Return (ready item, None) or (None, blocked item)."""

    def blocked(reason: str, detail: str) -> Tuple[None, Dict[str, Any]]:
        return None, {"target": asdict(target), "reason": reason, "detail": detail}

    # Locks are held until phase B commits, so the snapshot cannot go stale.
    survivor = _fetch_season_row(
        baseball_conn, target.table_name, target.survivor_row_id, lock=args.apply
    )
    retire = _fetch_season_row(
        baseball_conn, target.table_name, target.retire_row_id, lock=args.apply
    )
    if survivor is None or retire is None:
        return blocked(
            "ROW_MISSING_DRIFT",
            f"survivor_exists={survivor is not None}, retire_exists={retire is not None}",
        )
    for row, team in (
        (survivor, target.survivor_team),
        (retire, target.retire_team),
    ):
        live_team = effective_team(row.get("canonical_team_code"), row["team_code"])
        live = (str(row["player_id"]), int(row["season"]), live_team)
        if live != (target.player_id, target.season, team):
            return blocked("ROW_IDENTITY_DRIFT", f"id={row['id']} is now {live}")

    # An operator may approve an unsafe pair by editing the CSV decision, but only
    # for the stat status they reviewed.
    status, columns = stat_differences(survivor, retire)
    if status in UNSAFE_STAT_STATUSES and status != target.stat_diff_status:
        return blocked("STAT_DRIFT", f"live stat_diff={status} on {columns}")

    retire_chunks = _fetch_active_chunks(rag_conn, target.table_name, retire)
    survivor_chunks = _fetch_active_chunks(rag_conn, target.table_name, survivor)
    if retire_chunks and not survivor_chunks and not args.allow_rag_gap:
        if args.apply and args.reindex_cmd:
            _run_reindex_command(args.reindex_cmd, target)
            survivor_chunks = _fetch_active_chunks(
                rag_conn, target.table_name, survivor
            )
        if not survivor_chunks:
            return blocked(
                "BLOCKED_SURVIVOR_RAG_MISSING",
                f"retire has {len(retire_chunks)} active chunk(s), survivor has 0",
            )
    return {
        "table_name": target.table_name,
        "player_id": target.player_id,
        "season": target.season,
        "survivor_row_id": target.survivor_row_id,
        "retire_row_id": target.retire_row_id,
        "survivor_team": target.survivor_team,
        "retire_team": target.retire_team,
        "retire_row_snapshot": retire,
        "retire_rag_snapshots": retire_chunks,
    }, None


def cmd_apply(args: argparse.Namespace) -> int:
    csv_path = Path(args.decision_csv)
    targets, skipped = _load_targets_from_csv(csv_path)
    print(f"Loaded {len(targets)} retirement target(s); ignored {dict(skipped)}")
    if not targets:
        return 0

    manifest_path = Path(args.backup_dir) / "backup_manifest.json"
    report_path = Path(args.backup_dir) / "execution_report.json"
    if args.apply and manifest_path.exists():
        # Overwriting would destroy the only rollback source of an earlier run.
        print(
            f"ERROR: {manifest_path} exists; use a new --backup-dir.", file=sys.stderr
        )
        return 1

    readonly = not args.apply
    with (
        connect(args.baseball_db_url, readonly=readonly) as baseball_conn,
        connect(args.rag_db_url or args.baseball_db_url, readonly=readonly) as rag_conn,
    ):
        if not {"index_status", "is_active"} <= set(
            _get_table_columns(rag_conn, "rag_chunks")
        ):
            print(
                "ERROR: rag_chunks lacks index_status/is_active; apply migrations "
                "005 and 010 first.",
                file=sys.stderr,
            )
            return 1

        ready: List[Dict[str, Any]] = []
        blocked: List[Dict[str, Any]] = []
        for target in targets:
            item, problem = _preflight(target, baseball_conn, rag_conn, args)
            if item:
                ready.append(item)
            else:
                blocked.append(problem)

        chunk_ids = [c["id"] for item in ready for c in item["retire_rag_snapshots"]]
        seasons = sorted({item["season"] for item in ready})
        report: Dict[str, Any] = {
            "mode": "apply" if args.apply else "dry_run",
            "generated_at": _now(),
            "decision_csv": str(csv_path),
            "ready_count": len(ready),
            "retiring_active_rag_chunks": len(chunk_ids),
            "blocked_count": len(blocked),
            "blocked_items": blocked,
            "affected_seasons": seasons,
            "affected_player_ids": sorted({item["player_id"] for item in ready}),
        }
        print(
            f"Preflight: ready={len(ready)}, retiring_chunks={len(chunk_ids)}, "
            f"blocked={dict(Counter(b['reason'] for b in blocked))}"
        )
        if blocked and not args.skip_blocked:
            report["mode"] += "_aborted"
            _write_json_atomic(report_path, report)
            print(
                f"ABORT: blocked items, see {report_path}. Resolve them or pass "
                "--skip-blocked.",
                file=sys.stderr,
            )
            return 2
        if not args.apply:
            _write_json_atomic(report_path, report)
            print(f"DRY-RUN complete, no DB changes. Report: {report_path}")
            return 0
        if not ready:
            print("Nothing ready to retire.")
            return 0

        _write_json_atomic(
            manifest_path, {"version": 1, "created_at": _now(), "items": ready}
        )
        print(f"Backup manifest: {manifest_path}")

        _update_rag_status(rag_conn, chunk_ids, "DELETE_PENDING")
        rag_conn.commit()
        print(f"Phase A: {len(chunk_ids)} chunk(s) DELETE_PENDING")

        try:
            for item in ready:
                deleted = _delete_season_row(
                    baseball_conn, item["table_name"], item["retire_row_id"]
                )
                if deleted != 1:
                    raise RuntimeError(
                        f"expected 1 deleted row for {item['table_name']} "
                        f"id={item['retire_row_id']}, got {deleted}"
                    )
            baseball_conn.commit()
        except Exception as exc:
            baseball_conn.rollback()
            print(f"ERROR in phase B, reverting phase A: {exc}", file=sys.stderr)
            _restore_rag_chunks(rag_conn, ready)
            rag_conn.commit()
            return 1
        print(f"Phase B: {len(ready)} season row(s) deleted")

        if args.stop_at_delete_pending:
            print("Paused at DELETE_PENDING; run finalize-pending after verification.")
        else:
            _update_rag_status(rag_conn, chunk_ids, "DELETED")
            rag_conn.commit()
            print(f"Phase C: {len(chunk_ids)} chunk(s) DELETED")

    report["stopped_at_delete_pending"] = bool(args.stop_at_delete_pending)
    _write_json_atomic(report_path, report)
    print(f"Execution report: {report_path}")
    print(
        f"FOLLOW-UP for seasons {seasons}: rerun populate_stat_rankings.py and "
        "populate_team_derived_aggregates.py with --season, and invalidate "
        "coach_analysis_cache and the chat caches."
    )
    return 0


def cmd_finalize_pending(args: argparse.Namespace) -> int:
    items = _load_manifest(args.backup_dir)["items"]
    chunk_ids = [c["id"] for item in items for c in item["retire_rag_snapshots"]]
    print(f"{len(chunk_ids)} chunk(s) to move DELETE_PENDING -> DELETED")
    if not args.apply:
        print("DRY-RUN complete. Pass --apply to finalize.")
        return 0
    with connect(args.rag_db_url or args.baseball_db_url, readonly=False) as rag_conn:
        updated = rag_conn.execute(
            """
            UPDATE rag_chunks SET index_status = 'DELETED', updated_at = now()
             WHERE id = ANY(%s) AND index_status = 'DELETE_PENDING'
            """,
            (chunk_ids,),
        ).rowcount
    print(f"Finalized {updated} chunk(s).")
    return 0


def cmd_rollback(args: argparse.Namespace) -> int:
    items = _load_manifest(args.backup_dir)["items"]
    chunks = sum(len(item["retire_rag_snapshots"]) for item in items)
    print(f"Rollback plan: {len(items)} season row(s), {chunks} chunk(s)")
    if not args.apply:
        print("DRY-RUN complete. Pass --apply to roll back.")
        return 0
    with (
        connect(args.baseball_db_url, readonly=False) as baseball_conn,
        connect(args.rag_db_url or args.baseball_db_url, readonly=False) as rag_conn,
    ):
        # Migration 012 would otherwise reject the alias rows being restored.
        baseball_conn.execute(
            "SELECT set_config('bega.skip_duplicate_guard', 'on', true)"
        )
        rows = sum(_restore_season_row(baseball_conn, item) for item in items)
        baseball_conn.commit()
        restored = _restore_rag_chunks(rag_conn, items)
        rag_conn.commit()
    print(f"Rollback committed: season rows={rows}, chunks={restored}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Retire cross-team duplicate season rows with rollback"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    commands = {
        "apply": (cmd_apply, "Retire approved rows and transition RAG chunks"),
        "finalize-pending": (cmd_finalize_pending, "DELETE_PENDING -> DELETED"),
        "rollback": (cmd_rollback, "Restore rows and chunk states from the manifest"),
    }
    for name, (handler, help_text) in commands.items():
        p = subparsers.add_parser(name, help=help_text)
        p.set_defaults(handler=handler)
        p.add_argument(
            "--baseball-db-url",
            default=os.getenv("AI_BASEBALL_DB_URL") or os.getenv("POSTGRES_DB_URL"),
        )
        p.add_argument(
            "--rag-db-url",
            default=os.getenv("AI_RAG_DB_URL") or os.getenv("POSTGRES_DB_URL"),
            help="Defaults to --baseball-db-url",
        )
        p.add_argument("--backup-dir", required=True)
        p.add_argument(
            "--apply", action="store_true", help="Write changes (default: dry-run)"
        )
    p_apply = subparsers.choices["apply"]
    p_apply.add_argument("--decision-csv", required=True)
    p_apply.add_argument(
        "--reindex-cmd",
        help="Run when the survivor has no active chunk; placeholders: {table}, "
        "{player_id}, {season}, {survivor_row_id}, {survivor_team}",
    )
    p_apply.add_argument("--allow-rag-gap", action="store_true")
    p_apply.add_argument("--skip-blocked", action="store_true")
    p_apply.add_argument("--stop-at-delete-pending", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    needs_baseball = args.command != "finalize-pending"
    if not args.baseball_db_url and (needs_baseball or not args.rag_db_url):
        print("ERROR: database URL is required.", file=sys.stderr)
        return 1
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
