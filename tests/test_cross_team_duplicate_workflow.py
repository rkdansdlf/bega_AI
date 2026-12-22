"""Cross-team duplicate workflow: decision rules plus real-PostgreSQL behaviour.

The PostgreSQL tests are skipped unless ``TEST_PGVECTOR_URL`` is set. They create
and drop their own database on that server and never touch the one in the URL.
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
from dataclasses import asdict
from pathlib import Path
from unittest import mock
from uuid import uuid4

import psycopg
import pytest
from psycopg import conninfo, sql

from scripts import audit_cross_team_duplicates as step4
from scripts import cross_team_duplicates_common as common
from scripts import generate_cross_team_decision_csv as step1
from scripts import retire_cross_team_duplicates as step2

ROOT = Path(__file__).resolve().parents[1]
MIGRATION = ROOT / "app/db/migrations/012_cross_team_duplicate_guard.sql"
URL = os.getenv("TEST_PGVECTOR_URL")
needs_pg = pytest.mark.skipif(not URL, reason="TEST_PGVECTOR_URL not set")


def _row(row_id, team, canonical="", franchise_id=None, stats=None, **extra):
    return common.SeasonRow(
        row_id=row_id,
        table_name="player_season_batting",
        player_id=10001,
        season=2018,
        league=extra.pop("league", "REGULAR"),
        level="KBO1",
        team_code=team,
        canonical_team_code=canonical,
        effective_team=common.effective_team(canonical, team),
        franchise_id=franchise_id,
        stats={"games": 100, "hits": 110} if stats is None else stats,
        **extra,
    )


# --- Step 1 decisions ---------------------------------------------------------


@pytest.mark.parametrize(
    "survivor_chunks,action",
    [(0, "REINDEX_SURVIVOR_THEN_TRANSITION"), (1, "TRANSITION_ONLY")],
)
def test_same_franchise_prefers_modern_code(survivor_chunks, action):
    result = step1.evaluate_pair(
        _row("10", "DB", franchise_id=3),
        _row("11", "OB", franchise_id=3),
        set(),
        {"10": survivor_chunks, "11": 2},
    )
    assert result["evidence_bucket"] == "same_franchise"
    assert result["decision"] == "RETIRE_ROW_B"
    assert (result["survivor_row_id"], result["retire_row_id"]) == ("10", "11")
    assert result["rag_action"] == action


@pytest.mark.parametrize(
    "db_stats,ob_stats,status",
    [
        ({"games": 95}, {"games": 100}, "CONFLICT"),
        ({"games": 95, "hbp": None}, {"games": 95, "hbp": 2}, "RETIRE_SUPERSET"),
    ],
)
def test_stat_loss_blocks_auto_retire(db_stats, ob_stats, status):
    result = step1.evaluate_pair(
        _row("10", "DB", stats=db_stats), _row("11", "OB", stats=ob_stats), set(), {}
    )
    assert result["stat_diff_status"] == status
    assert result["decision"] == "REVIEW_REQUIRED"
    assert result["rag_action"] == "NONE"


def test_two_legacy_codes_need_review_instead_of_arbitrary_tie_break():
    result = step1.evaluate_pair(_row("1", "NX"), _row("2", "WO"), set(), {})
    assert result["evidence_bucket"] == "same_franchise"
    assert result["decision"] == "REVIEW_REQUIRED"


def test_wrong_canonical_code_does_not_merge_two_clubs():
    # Real case: traded HH/KIA player whose KIA row carries canonical HH.
    result = step1.evaluate_pair(
        _row("1", "HH", "HH", 1), _row("2", "KIA", "HH", 1), {"HH", "KIA"}, {}
    )
    assert result["evidence_bucket"] == "multi_game_team"
    assert result["decision"] == "REVIEW_REQUIRED"  # identical season totals


def test_placeholder_players_are_never_auto_retired():
    pair = (_row("1", "DB"), _row("2", "OB"))
    result = step1.evaluate_pair(*pair, set(), {}, "타자대표_1983")
    assert result["decision"] == "REVIEW_REQUIRED"
    assert "MANUAL_BASEBALL_DATA_REQUIRED" in result["notes"]
    assert step1.evaluate_pair(*pair, set(), {}, "김대표")["decision"] == "RETIRE_ROW_B"


@pytest.mark.parametrize("game_team", ["SSG", "SK"])
def test_one_game_team_matches_through_franchise_aliases(game_team):
    result = step1.evaluate_pair(_row("20", "LG"), _row("21", "SSG"), {game_team}, {})
    assert result["evidence_bucket"] == "one_game_team"
    assert result["decision"] == "RETIRE_ROW_A"
    assert result["survivor_team"] == "SSG"


def test_regular_games_are_not_evidence_for_postseason_rows():
    result = step1.evaluate_pair(
        _row("20", "LG", league="PLAYOFF"),
        _row("21", "SSG", league="PLAYOFF"),
        {"LG"},
        {},
    )
    assert result["decision"] == "UNRESOLVED"


def test_multi_game_team_distinguishes_trade_from_identical_rows():
    a = _row("30", "LG", stats={"games": 40})
    teams = {"LG", "SSG"}
    trade = step1.evaluate_pair(a, _row("31", "SSG", stats={"games": 60}), teams, {})
    same = step1.evaluate_pair(a, _row("31", "SSG", stats={"games": 40}), teams, {})
    sparse = _row("31", "SSG", stats={"games": 40, "holds": 3, "extra_stats": {"x": 1}})
    assert trade["decision"] == "KEEP_BOTH_TRADE"
    assert step1.evaluate_pair(a, sparse, teams, {})["decision"] == "REVIEW_REQUIRED"
    assert same["decision"] == "REVIEW_REQUIRED"


def test_no_evidence_stays_unresolved():
    result = step1.evaluate_pair(_row("40", "KIA"), _row("41", "NC"), set(), {"40": 1})
    assert result["decision"] == "UNRESOLVED"
    assert result["rag_action"] == "NONE"


def test_groups_of_three_are_never_auto_retired():
    result = step1.evaluate_pair(
        _row("1", "DB", group_size=3), _row("2", "OB", group_size=3), set(), {}
    )
    assert result["decision"] == "REVIEW_REQUIRED"


def test_source_row_id_contract_matches_both_writers():
    from scripts.ingest_from_kbo import build_canonical_source_row_id

    keys = _row("11", "OB").chunk_keys()
    assert build_canonical_source_row_id({"id": 11}, "player_season_batting") in keys
    assert "10001_2018_OB_REGULAR" in keys  # crawler indexer
    assert "10001_2018_NA_REGULAR" in _row("12", "").chunk_keys()
    assert common.strip_part("id=11#part2") in keys
    assert common.is_known_source_row_id("10001_2018_OB_KOREAN_SERIES#part1")
    assert not common.is_known_source_row_id("player_id=1|season=2018")


def test_sql_and_python_franchise_maps_match():
    text = MIGRATION.read_text(encoding="utf-8")
    pairs = dict(re.findall(r"WHEN '(\w+)'\s+THEN '(\w+)'", text))
    assert pairs == common.LEGACY_TO_MODERN_TEAM


def test_guard_migration_is_opt_in():
    script = (ROOT / "scripts/migrate_ai_runtime_schema.sh").read_text(encoding="utf-8")
    gate = script.index('case "${CROSS_TEAM_DUPLICATE_GUARD_ENABLED:-false}"')
    assert script.index("012_cross_team_duplicate_guard.sql") > gate


# --- Step 2 CSV loading -------------------------------------------------------


def _write_csv(path, **overrides):
    row = {
        "table_name": "player_season_batting",
        "player_id": "101",
        "season": "2018",
        "evidence_bucket": "same_franchise",
        "decision": "RETIRE_ROW_B",
        "stat_diff_status": "EXACT",
        "survivor_row_id": "10",
        "retire_row_id": "11",
        "survivor_team": "DB",
        "retire_team": "OB",
        **overrides,
    }
    rows = [
        row,
        {**row, "decision": "UNRESOLVED"},
        {**row, "decision": "KEEP_BOTH_TRADE"},
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_load_targets_only_selects_retire_decisions(tmp_path):
    targets, skipped = step2._load_targets_from_csv(_write_csv(tmp_path / "d.csv"))
    assert [t.retire_row_id for t in targets] == ["11"]
    assert skipped == {"UNRESOLVED": 1, "KEEP_BOTH_TRADE": 1}


def test_load_targets_rejects_a_row_used_twice(tmp_path):
    path = _write_csv(tmp_path / "d.csv")
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join([*lines, lines[1]]), encoding="utf-8")
    with pytest.raises(ValueError, match="more than one retirement"):
        step2._load_targets_from_csv(path)


# --- Step 4 gate --------------------------------------------------------------


def _run_gate(tmp_path, pairs, orphans, pending, guard_ok):
    out = tmp_path / "reaudit.json"
    argv = [
        "audit",
        "--baseball-db-url",
        "x",
        "--rag-db-url",
        "x",
        "--output",
        str(out),
    ]
    argv += [
        "--max-unresolved",
        "36",
        "--fail-on-delete-pending",
        "--require-db-guards",
    ]
    conn = mock.MagicMock()
    conn.__enter__.return_value = conn
    rag = {"orphan_active_chunks_total": orphans, "delete_pending_total": pending}
    with (
        mock.patch.object(sys, "argv", argv),
        mock.patch.object(step4, "_open_readonly", return_value=conn),
        mock.patch.object(step4, "_load_franchise_map", return_value={}),
        mock.patch.object(
            step4,
            "_fetch_duplicate_pairs",
            side_effect=lambda c, t, f: pairs if t.endswith("batting") else [],
        ),
        mock.patch.object(step4, "_fetch_regular_game_teams", return_value={}),
        mock.patch.object(step4, "_audit_rag_orphans_and_pending", return_value=rag),
        mock.patch.object(
            step4, "_check_db_guards_installed", return_value={"trg": guard_ok}
        ),
    ):
        rc = step4.main()
    return rc, json.loads(out.read_text(encoding="utf-8"))


def test_reaudit_passes_when_all_invariants_hold(tmp_path):
    rc, report = _run_gate(tmp_path, [], 0, 0, True)
    assert (rc, report["passed"], report["failures"]) == (0, True, [])


def test_reaudit_reports_every_violation(tmp_path):
    pair = (asdict(_row("10", "DB")), asdict(_row("11", "OB")))
    rc, report = _run_gate(tmp_path, [pair], 2, 1, False)
    assert rc == 2
    assert len(report["failures"]) == 4


# --- Real PostgreSQL ----------------------------------------------------------

SCHEMA = """
CREATE TABLE teams(team_id varchar(10) PRIMARY KEY, franchise_id int);
INSERT INTO teams VALUES
    ('DB',3),('OB',3),('LG',1),('SSG',2),('SK',2),('KIA',4),('NC',5);
CREATE TABLE player_basic(player_id int PRIMARY KEY, name varchar(50));
CREATE TABLE kbo_seasons(
    season_id int PRIMARY KEY, season_year int, league_type_code int);
INSERT INTO kbo_seasons VALUES (1,2018,0),(2,2018,1);
CREATE TABLE game(game_id varchar(20) PRIMARY KEY, game_date date, season_id int);
INSERT INTO game VALUES ('REG','2018-05-01',1),('PRE','2018-03-10',2);
CREATE TABLE game_batting_stats(
    id serial PRIMARY KEY, game_id varchar(20), team_code varchar(10), player_id int);
CREATE TABLE game_pitching_stats(LIKE game_batting_stats INCLUDING ALL);
CREATE TABLE player_season_batting(
    id serial PRIMARY KEY, player_id int, season int, league varchar(16),
    level varchar(16), source varchar(16), team_code varchar(10),
    canonical_team_code varchar(10),
    games int, hits int, hbp int, avg float, extra_stats json,
    created_at timestamp DEFAULT now(), updated_at timestamp DEFAULT now(),
    UNIQUE (player_id, season, league, level, team_code));
CREATE TABLE player_season_pitching(LIKE player_season_batting INCLUDING ALL);
CREATE TABLE rag_chunks(
    id bigserial PRIMARY KEY, source_table text, source_row_id text, content text,
    is_active boolean DEFAULT true, index_status varchar(24) DEFAULT 'ACTIVE',
    updated_at timestamptz DEFAULT now(), UNIQUE (source_table, source_row_id));
INSERT INTO player_season_batting
    (id, player_id, season, league, level, team_code, games, avg, extra_stats)
VALUES
    (10,101,2018,'REGULAR','KBO1','DB',100,0.301,'{"xr":1}'),
    (11,101,2018,'REGULAR','KBO1','OB',100,0.301,'{"xr":1}'),
    (20,102,2018,'REGULAR','KBO1','LG',40,0.250,NULL),
    (21,102,2018,'REGULAR','KBO1','SSG',60,0.260,NULL),
    (30,103,2018,'REGULAR','KBO1','KIA',5,NULL,NULL),
    (31,103,2018,'REGULAR','KBO1','NC',5,NULL,NULL),
    (40,104,2018,'REGULAR','KBO1','LG',7,NULL,NULL),
    (41,104,2018,'REGULAR','KBO1','NC',7,NULL,NULL);
SELECT setval('player_season_batting_id_seq', 1000);
INSERT INTO game_batting_stats(game_id, team_code, player_id) VALUES
    ('REG','LG',102),('REG','SK',102),('PRE','KIA',103),('REG','LG',104);
INSERT INTO rag_chunks(source_table, source_row_id) VALUES
    ('player_season_batting','id=10'),
    ('player_season_batting','id=11#part1'),('player_season_batting','101_2018_OB_REGULAR'),
    ('player_season_batting','id=40'),('player_season_batting','id=41');
"""


@pytest.fixture
def db():
    name = f"cross_team_test_{uuid4().hex[:12]}"
    with psycopg.connect(URL, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        try:
            url = conninfo.make_conninfo(URL, dbname=name)
            with psycopg.connect(url, autocommit=True) as conn:
                conn.execute(SCHEMA)
                yield url, conn
        finally:
            admin.execute(
                sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name))
            )


def _run(module, url, *argv):
    dbs = ["--baseball-db-url", url, "--rag-db-url", url]
    with mock.patch.object(sys, "argv", ["prog", *map(str, argv), *dbs]):
        return module.main()


def _state(conn):
    rows = conn.execute("SELECT * FROM player_season_batting ORDER BY id").fetchall()
    chunks = conn.execute(
        "SELECT source_row_id, index_status, is_active FROM rag_chunks ORDER BY id"
    ).fetchall()
    return rows, chunks


def _decide(url, tmp_path):
    path = tmp_path / "decisions.csv"
    assert _run(step1, url, "--output", path) == 0
    with path.open(encoding="utf-8") as f:
        return path, {r["player_id"]: r for r in csv.DictReader(f)}


@needs_pg
def test_pg_decisions_from_real_tables(db, tmp_path):
    _, records = _decide(db[0], tmp_path)
    assert {k: r["decision"] for k, r in records.items()} == {
        "101": "RETIRE_ROW_B",
        "102": "KEEP_BOTH_TRADE",
        "103": "UNRESOLVED",  # preseason appearance is not evidence
        "104": (
            "RETIRE_ROW_A"
            if records["104"]["row_a_team_code"] == "NC"
            else "RETIRE_ROW_B"
        ),
    }
    assert records["101"]["retire_active_rag_chunks"] == "2"
    assert records["101"]["rag_action"] == "TRANSITION_ONLY"


@needs_pg
def test_pg_retire_audit_and_rollback_round_trip(db, tmp_path):
    url, conn = db
    before = _state(conn)
    path, _ = _decide(url, tmp_path)
    backup = tmp_path / "backup"
    apply_args = ("apply", "--decision-csv", path, "--backup-dir", backup)

    assert _run(step2, url, *apply_args) == 0
    assert _state(conn) == before

    assert _run(step2, url, *apply_args, "--stop-at-delete-pending", "--apply") == 0
    rows, chunks = _state(conn)
    assert [r[0] for r in rows] == [10, 20, 21, 30, 31, 40]
    assert [c for c in chunks if "11#" in c[0] or "_OB_" in c[0]] == [
        ("id=11#part1", "DELETE_PENDING", False),
        ("101_2018_OB_REGULAR", "DELETE_PENDING", False),
    ]
    conn.execute(MIGRATION.read_text(encoding="utf-8"))
    gate = ("--output", tmp_path / "audit.json", "--max-unresolved", "1")
    gate += ("--fail-on-delete-pending", "--require-db-guards", "--backup-dir", backup)
    assert _run(step4, url, *gate) == 2
    assert _run(step2, url, "finalize-pending", "--backup-dir", backup, "--apply") == 0
    assert _run(step4, url, *gate) == 0

    assert _run(step2, url, *apply_args, "--apply") == 1  # keeps the first backup
    assert _run(step2, url, "rollback", "--backup-dir", backup, "--apply") == 0
    assert _state(conn) == before


@needs_pg
def test_pg_blocks_missing_survivor_chunks_and_stat_drift(db, tmp_path):
    url, conn = db
    path, _ = _decide(url, tmp_path)
    conn.execute("DELETE FROM rag_chunks WHERE source_row_id = 'id=10'")
    conn.execute("UPDATE player_season_batting SET hbp = 9 WHERE id = 41")
    before = _state(conn)
    backup = tmp_path / "backup"
    args = ("apply", "--decision-csv", path, "--backup-dir", backup, "--apply")
    assert _run(step2, url, *args) == 2
    assert _state(conn) == before
    assert not (backup / "backup_manifest.json").exists()
    report = json.loads((backup / "execution_report.json").read_text(encoding="utf-8"))
    assert {b["reason"] for b in report["blocked_items"]} == {
        "BLOCKED_SURVIVOR_RAG_MISSING",
        "STAT_DRIFT",
    }


@needs_pg
def test_pg_phase_b_failure_restores_chunks(db, tmp_path):
    url, conn = db
    path, _ = _decide(url, tmp_path)
    conn.execute(
        "CREATE TABLE child(id int REFERENCES player_season_batting(id));"
        "INSERT INTO child VALUES (11)"
    )
    before = _state(conn)
    args = ("--decision-csv", path, "--backup-dir", tmp_path / "b", "--apply")
    assert _run(step2, url, "apply", *args) == 1
    assert _state(conn) == before


@needs_pg
def test_pg_season_guard_blocks_aliases_but_not_normal_writes(db):
    _, conn = db
    for _ in range(2):  # idempotent
        conn.execute(MIGRATION.read_text(encoding="utf-8"))
    upsert = (
        "INSERT INTO player_season_batting"
        "(player_id, season, league, level, team_code, games) "
        "VALUES (%s, 2018, 'REGULAR', 'KBO1', %s, 1) "
        "ON CONFLICT (player_id, season, league, level, team_code) "
        "DO UPDATE SET games = EXCLUDED.games"
    )
    conn.execute(upsert, (102, "LG"))  # existing row, normal crawler upsert
    conn.execute(upsert, (102, "NC"))  # trade to another franchise
    conn.execute(  # trade whose canonical code wrongly names the old club
        "INSERT INTO player_season_batting"
        "(player_id, season, league, level, team_code, canonical_team_code) "
        "VALUES (102, 2018, 'REGULAR', 'KBO1', 'KIA', 'LG')"
    )
    conn.execute("UPDATE player_season_batting SET games = 101 WHERE id = 11")
    with pytest.raises(psycopg.errors.UniqueViolation, match="alias duplicate"):
        conn.execute(upsert, (102, "SK"))
    with pytest.raises(psycopg.errors.UniqueViolation, match="alias duplicate"):
        conn.execute("UPDATE player_season_batting SET team_code = 'MBC' WHERE id = 21")
    with conn.transaction():
        conn.execute("SET LOCAL bega.skip_duplicate_guard = 'on'")
        conn.execute(upsert, (102, "SK"))


@needs_pg
def test_pg_rag_guard_blocks_only_missing_rows(db):
    _, conn = db
    conn.execute(
        "INSERT INTO rag_chunks(source_table, source_row_id) "
        "VALUES ('player_season_batting', 'id=888')"
    )
    conn.execute(MIGRATION.read_text(encoding="utf-8"))
    insert = "INSERT INTO rag_chunks(source_table, source_row_id) VALUES (%s, %s)"
    conn.execute(insert, ("player_season_batting", "id=20#part1"))
    conn.execute(insert, ("player_season_batting", "102_2018_LG_REGULAR"))
    conn.execute(
        "INSERT INTO player_season_batting(player_id, season, league, level) "
        "VALUES (105, 2018, 'REGULAR', 'KBO1')"
    )
    conn.execute(insert, ("player_season_batting", "105_2018_NA_REGULAR"))
    conn.execute(insert, ("kbo_regulations", "id=999"))
    conn.execute("UPDATE rag_chunks SET content = 'x' WHERE source_row_id = 'id=888'")
    with pytest.raises(psycopg.errors.ForeignKeyViolation, match="RAG guard"):
        conn.execute(insert, ("player_season_batting", "id=999#part1"))
    with pytest.raises(psycopg.errors.ForeignKeyViolation, match="RAG guard"):
        conn.execute(insert, ("player_season_batting", "102_2018_OB_REGULAR"))
