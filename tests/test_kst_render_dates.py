from __future__ import annotations

import os
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from app.core.time import kst_today
from app.core.renderers import baseball as baseball_renderer
from scripts import audit_rag_chunk_source_drift as audit_script
from scripts import ingest_from_kbo as ingest_script

AI_ROOT = Path(__file__).resolve().parents[1]
UTC_TO_KST_NEXT_DAY = datetime(2026, 10, 18, 21, 39, tzinfo=timezone.utc)


def test_kst_today_switches_date_at_kst_midnight() -> None:
    before_midnight_utc = datetime(2026, 10, 18, 14, 59, 59, tzinfo=timezone.utc)
    at_midnight_utc = datetime(2026, 10, 18, 15, 0, tzinfo=timezone.utc)

    assert kst_today(before_midnight_utc) == date(2026, 10, 18)
    assert kst_today(at_midnight_utc) == date(2026, 10, 19)
    assert kst_today(UTC_TO_KST_NEXT_DAY) == date(2026, 10, 19)


def test_renderer_uses_kst_date_when_no_date_is_supplied(
    monkeypatch: Any,
) -> None:
    expected = kst_today(UTC_TO_KST_NEXT_DAY)
    monkeypatch.setattr(
        baseball_renderer,
        "kst_today",
        lambda: kst_today(UTC_TO_KST_NEXT_DAY),
        raising=False,
    )

    assert baseball_renderer._today_fallback(None) == expected.isoformat()
    rendered = baseball_renderer.render_batting_season(
        {"season_year": 2026, "team_name": "LG", "player_name": "테스트 선수"},
        today_str=None,
    )
    assert f"기준일 {expected.isoformat()}" in rendered


def test_ingestion_passes_kst_date_to_row_renderers(monkeypatch: Any) -> None:
    expected = kst_today(UTC_TO_KST_NEXT_DAY)
    monkeypatch.setattr(
        ingest_script,
        "kst_today",
        lambda: kst_today(UTC_TO_KST_NEXT_DAY),
        raising=False,
    )
    prepared_tasks: list[Any] = []

    class Cursor:
        def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
            self.rows = rows or []

        def __enter__(self) -> Cursor:
            return self

        def __exit__(self, *_: Any) -> None:
            return None

        def execute(self, *_: Any, **__: Any) -> None:
            return None

        def fetchmany(self, _size: int) -> list[dict[str, Any]]:
            rows, self.rows = self.rows, []
            return rows

    class Connection:
        def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
            self.rows = rows or []

        def cursor(self, **__: Any) -> Cursor:
            rows, self.rows = self.rows, []
            return Cursor(rows)

        def commit(self) -> None:
            return None

    monkeypatch.setattr(ingest_script, "get_settings", lambda: object())
    monkeypatch.setattr(
        ingest_script,
        "resolve_primary_key_columns",
        lambda *_: ["team_id"],
    )
    monkeypatch.setattr(
        ingest_script,
        "build_select_query",
        lambda *_args, **_kwargs: ("SELECT team_id FROM teams", ()),
    )
    monkeypatch.setattr(
        ingest_script,
        "execute_source_select",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(ingest_script, "_cursor_column_names", lambda _cursor: set())
    monkeypatch.setattr(
        ingest_script,
        "validate_required_source_columns",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        ingest_script,
        "build_source_row_id",
        lambda *_args, **_kwargs: "team_id=LG",
    )

    def prepare_rows(tasks: Any, **_: Any) -> tuple[list[list[dict[str, Any]]], str]:
        prepared_tasks.extend(tasks)
        return ([[] for _ in tasks], "thread")

    monkeypatch.setattr(ingest_script, "_prepare_rows_for_engine", prepare_rows)
    monkeypatch.setattr(ingest_script, "flush_chunks", lambda *_args, **_kwargs: 0)

    ingest_script.ingest_table(
        Connection([{"team_id": "LG"}]),
        Connection(),
        "teams",
        limit=None,
        embed_batch_size=32,
        read_batch_size=10,
        season_year=None,
        since=None,
        use_legacy_renderer=False,
        skip_embedding=True,
        max_concurrency=1,
        commit_interval=100,
        parallel_engine="thread",
        workers=1,
        row_stale_cleanup="off",
        stats={},
    )

    assert prepared_tasks
    assert prepared_tasks[0][-1] == expected.isoformat()


def test_source_drift_audit_uses_kst_default_and_preserves_override() -> None:
    audit_check = """
from datetime import datetime, timezone
from app.core.time import kst_today
from scripts import audit_rag_chunk_source_drift as audit

utc_instant = datetime(2026, 10, 18, 21, 39, tzinfo=timezone.utc)
audit.kst_today = lambda: kst_today(utc_instant)
assert audit.resolve_today("") == "2026-10-19"
assert audit.resolve_today(" 2026-01-02 ") == "2026-01-02"
"""
    env = os.environ.copy()
    env["BEGA_SKIP_APP_INIT"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", audit_check],
        cwd=AI_ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_source_drift_cli_override_reaches_row_renderer(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    override = "2026-01-02"
    rendered_contents: list[str] = []
    reports: list[dict[str, Any]] = []
    target = SimpleNamespace(table="player_season_batting", year=2026)

    class Connection:
        def __enter__(self) -> Connection:
            return self

        def __exit__(self, *_: Any) -> None:
            return None

        def rollback(self) -> None:
            return None

    def capture_source_chunks(
        _source_conn: Any,
        _target: Any,
        *,
        settings: Any,
        read_batch_size: int,
        use_legacy_renderer: bool,
        today_str: str,
    ) -> Any:
        payloads = audit_script._build_chunk_payload_dicts_for_row(
            "player_season_batting",
            {"season_year": 2026, "team_name": "LG", "player_name": "테스트 선수"},
            "player_id=1",
            use_legacy_renderer=use_legacy_renderer,
            today_str=today_str,
        )
        rendered_contents.extend(payload["content"] for payload in payloads)
        yield None, "captured-render", None

    monkeypatch.setattr(audit_script, "_require_psycopg", lambda: None)
    monkeypatch.setattr(
        audit_script,
        "psycopg",
        SimpleNamespace(connect=lambda _url: Connection()),
    )
    monkeypatch.setattr(
        audit_script, "_configure_read_only_session", lambda _conn: None
    )
    monkeypatch.setattr(audit_script, "get_settings", lambda: object())
    monkeypatch.setattr(
        audit_script, "resolve_db_urls", lambda _args: ("source", "dest")
    )
    monkeypatch.setattr(audit_script, "build_audit_targets", lambda *_args: [target])
    monkeypatch.setattr(
        audit_script, "iter_source_expected_chunks", capture_source_chunks
    )
    monkeypatch.setattr(
        audit_script, "fetch_actual_chunks", lambda *_args, **_kwargs: {}
    )
    monkeypatch.setattr(
        audit_script,
        "compare_target_chunks",
        lambda target, **_kwargs: {
            "table": target.table,
            "year": target.year,
            "expected_chunks": 0,
            "actual_chunks": 0,
            "active_actual_chunks": 0,
            "finding_counts": {},
            "skipped_expected": {},
        },
    )
    monkeypatch.setattr(
        audit_script, "summarize_results", lambda _rows: {"status": "pass"}
    )
    monkeypatch.setattr(
        audit_script,
        "runtime_snapshot",
        lambda _settings, *, today_str: {"today": today_str},
    )
    monkeypatch.setattr(
        audit_script,
        "write_json",
        lambda _path, payload: reports.append(payload),
    )
    monkeypatch.setattr(ingest_script, "get_settings", lambda: object())
    monkeypatch.setattr(
        ingest_script,
        "smart_chunks",
        lambda content, *, settings: [content],
    )
    monkeypatch.setattr(
        audit_script.sys,
        "argv",
        [
            "audit_rag_chunk_source_drift.py",
            "--today",
            override,
            "--output",
            str(tmp_path / "report.json"),
        ],
    )

    assert audit_script.main() == 0
    assert reports[0]["runtime"]["today"] == override
    assert any(f"기준일 {override}" in content for content in rendered_contents)
