"""Merging operator-provided records into Step 1 UNRESOLVED pairs."""

from __future__ import annotations

import argparse
import csv

import pytest

from scripts import cross_team_duplicates_common as common
from scripts import generate_cross_team_decision_csv as step1
from scripts import resolve_unresolved_cross_team_csv as resolve
from scripts import retire_cross_team_duplicates as step2

SOURCE = "https://example.invalid/record"
FULL = {"hits": 10, "rbi": 5}
PARTIAL = {"hits": 10, "rbi": None}


def _row(row_id, team, stats=FULL, *, level="KBO1", group_size=2):
    return common.SeasonRow(
        row_id=row_id,
        table_name="player_season_batting",
        player_id=1,
        season=2001,
        league="REGULAR",
        level=level,
        team_code=team,
        canonical_team_code=team,
        effective_team=team,
        franchise_id=None,
        stats=stats,
        group_size=group_size,
    )


def _pair(a, b):
    record = step1.evaluate_pair(a, b, set(), {})
    assert record["decision"] == "UNRESOLVED"
    return record


def _write(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _read(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _run(tmp_path, records, fills, *, encoding="utf-8"):
    """Export the template, fill its lines in order, merge; return (rc, out path)."""
    decisions, template, out = (
        tmp_path / name for name in ("decisions.csv", "template.csv", "out.csv")
    )
    _write(decisions, step1.CSV_COLUMNS, records)
    assert (
        resolve.main(
            ["export-template", "--decision-csv", str(decisions)]
            + ["--output", str(template)]
        )
        == 0
    )
    lines = _read(template)
    for line, (teams, source) in zip(lines, fills):
        line.update(official_team_codes=teams, source_url=source)
    with template.open("w", newline="", encoding=encoding) as f:
        writer = csv.DictWriter(f, fieldnames=resolve.TEMPLATE_COLUMNS)
        writer.writeheader()
        writer.writerows(lines)
    rc = resolve.main(
        ["merge", "--decision-csv", str(decisions)]
        + ["--external-csv", str(template), "--output", str(out)]
    )
    return rc, out


def _merge(tmp_path, a, b, teams, source=SOURCE):
    rc, out = _run(tmp_path, [_pair(a, b)], [(teams, source)])
    assert rc == 0
    return _read(out)[0]


@pytest.mark.parametrize(
    "a_stats,b_stats,official,decision,survivor,status",
    [
        (FULL, FULL, "LG", "RETIRE_ROW_B", "10", "EXACT"),
        (FULL, PARTIAL, "LG", "RETIRE_ROW_B", "10", "SURVIVOR_SUPERSET"),
        # Keeping row B reverses the direction Step 1 recorded.
        (PARTIAL, FULL, "KT", "RETIRE_ROW_A", "11", "SURVIVOR_SUPERSET"),
    ],
)
def test_single_official_team_retires_the_other_row(
    tmp_path, a_stats, b_stats, official, decision, survivor, status
):
    row = _merge(
        tmp_path, _row("10", "LG", a_stats), _row("11", "KT", b_stats), official
    )
    assert row["decision"] == decision
    assert row["survivor_row_id"] == survivor
    assert row["stat_diff_status"] == status
    assert SOURCE in row["notes"]


@pytest.mark.parametrize(
    "a_stats,b_stats,official,status",
    [
        (PARTIAL, FULL, "LG", "RETIRE_SUPERSET"),
        (FULL, PARTIAL, "KT", "RETIRE_SUPERSET"),
    ],
)
def test_retiring_the_fuller_row_needs_review(
    tmp_path, a_stats, b_stats, official, status
):
    row = _merge(
        tmp_path, _row("10", "LG", a_stats), _row("11", "KT", b_stats), official
    )
    assert row["decision"] == "REVIEW_REQUIRED"
    assert row["stat_diff_status"] == status


def test_step2_blocks_when_the_survivor_loses_a_stat_after_merge(tmp_path, monkeypatch):
    rc, out = _run(
        tmp_path,
        [_pair(_row("10", "LG", PARTIAL), _row("11", "KT", FULL))],
        [("KT", SOURCE)],
    )
    assert rc == 0
    target = step2._load_targets_from_csv(out)[0][0]
    live = {
        "11": {"id": 11, "player_id": 1, "season": 2001, "team_code": "KT", **PARTIAL},
        "10": {"id": 10, "player_id": 1, "season": 2001, "team_code": "LG", **FULL},
    }
    monkeypatch.setattr(
        step2, "_fetch_season_row", lambda conn, table, row_id, lock: live[row_id]
    )
    monkeypatch.setattr(step2, "_fetch_active_chunks", lambda conn, table, row: [])
    args = argparse.Namespace(apply=False, allow_rag_gap=False, reindex_cmd=None)

    ready, blocked = step2._preflight(target, None, None, args)

    assert ready is None
    assert blocked["reason"] == "STAT_DRIFT"


@pytest.mark.parametrize(
    "b_stats,decision",
    [
        ({"hits": 3, "rbi": 1}, "KEEP_BOTH_TRADE"),
        (FULL, "REVIEW_REQUIRED"),
        (PARTIAL, "REVIEW_REQUIRED"),
        ({**FULL, "extra_stats": {"note": 1}}, "REVIEW_REQUIRED"),
    ],
)
def test_both_official_teams(tmp_path, b_stats, decision):
    row = _merge(tmp_path, _row("10", "LG"), _row("11", "KT", b_stats), "LG|KT")
    assert row["decision"] == decision
    assert row["retire_row_id"] == ""


@pytest.mark.parametrize("official", ["LG|SSG", "LG|KT|SSG"])
def test_official_team_without_a_row_needs_review(tmp_path, official):
    row = _merge(tmp_path, _row("10", "LG"), _row("11", "KT"), official)
    assert row["decision"] == "REVIEW_REQUIRED"
    assert row["retire_row_id"] == ""
    assert "MANUAL_BASEBALL_DATA_REQUIRED" in row["notes"]


def test_group_of_three_is_never_retired(tmp_path):
    row = _merge(
        tmp_path,
        _row("10", "LG", group_size=3),
        _row("11", "KT", group_size=3),
        "LG",
    )
    assert row["decision"] == "REVIEW_REQUIRED"
    assert row["retire_row_id"] == ""


@pytest.mark.parametrize(
    "level,official,source",
    [
        ("KBO2", "LG", SOURCE),  # regular-season records say nothing about Futures
        ("KBO1", "LG", ""),
        ("KBO1", "LG", "KBO 기록실"),
        ("KBO1", "SSG", SOURCE),
    ],
)
def test_unusable_evidence_stays_unresolved(tmp_path, level, official, source):
    row = _merge(
        tmp_path,
        _row("10", "LG", level=level),
        _row("11", "KT", level=level),
        official,
        source,
    )
    assert row["decision"] == "UNRESOLVED"
    assert row["retire_row_id"] == ""


def test_legacy_codes_use_the_shared_mapping(tmp_path):
    row = _merge(tmp_path, _row("10", "LOT"), _row("11", "KT"), "LT")
    assert row["decision"] == "RETIRE_ROW_B"


def test_template_saved_with_bom_still_merges(tmp_path):
    rc, out = _run(
        tmp_path,
        [_pair(_row("10", "LG"), _row("11", "KT"))],
        [("LG", SOURCE)],
        encoding="utf-8-sig",
    )
    assert rc == 0
    assert _read(out)[0]["decision"] == "RETIRE_ROW_B"


def test_contradicting_lines_for_one_player_season_abort(tmp_path):
    a, b, c = (
        _row(i, team, group_size=3)
        for i, team in (("10", "LG"), ("11", "KT"), ("12", "NC"))
    )
    rc, out = _run(
        tmp_path, [_pair(a, b), _pair(a, c)], [("LG", SOURCE), ("KT", SOURCE)]
    )
    assert rc == 1
    assert not out.exists()
