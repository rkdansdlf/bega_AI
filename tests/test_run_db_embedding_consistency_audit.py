from __future__ import annotations

import argparse
from pathlib import Path

from scripts import run_db_embedding_consistency_audit as runner


def _args(**overrides):
    values = {
        "start_year": 2018,
        "end_year": 2026,
        "mode": "all",
        "source_env_file": "",
        "source_db_url": "",
        "dest_env_file": "",
        "dest_db_url": "",
        "sample_limit": 20,
        "read_batch_size": 500,
        "today": "",
        "use_legacy_renderer": False,
        "output_dir": "reports",
        "timestamp": "20260612T010203Z",
        "python_executable": "/venv/bin/python",
        "skip_embedding_256_audit": False,
        "skip_triage": False,
        "triage_fail_on": "never",
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_build_artifact_paths_uses_planned_output_names(tmp_path: Path) -> None:
    artifacts = runner.build_artifact_paths(tmp_path, "20260612T010203Z")

    assert artifacts.coverage_json.name == "db_embedding_coverage_20260612T010203Z.json"
    assert artifacts.coverage_csv.name == "db_embedding_coverage_20260612T010203Z.csv"
    assert artifacts.storage_json.name == "rag_storage_audit_20260612T010203Z.json"
    assert artifacts.source_drift_json.name == "rag_source_drift_20260612T010203Z.json"
    assert artifacts.source_drift_csv.name == "rag_source_drift_20260612T010203Z.csv"
    assert artifacts.triage_json.name == "db_embedding_triage_20260612T010203Z.json"
    assert (
        artifacts.triage_csv.name == "db_embedding_triage_actions_20260612T010203Z.csv"
    )
    assert artifacts.triage_md.name == "db_embedding_triage_handoff_20260612T010203Z.md"
    assert (
        artifacts.summary_md.name
        == "db_embedding_consistency_summary_20260612T010203Z.md"
    )


def test_build_steps_passes_scope_and_db_args(tmp_path: Path) -> None:
    args = _args(
        source_env_file="source.env",
        dest_env_file="dest.env",
        source_db_url="postgresql://source",
        dest_db_url="postgresql://dest",
        today="2026-06-12",
        use_legacy_renderer=True,
    )
    artifacts = runner.build_artifact_paths(tmp_path, "20260612T010203Z")

    steps = runner.build_steps(args, artifacts)

    coverage = next(step for step in steps if step.name == "coverage").command
    source_drift = next(step for step in steps if step.name == "source_drift").command
    triage = next(step for step in steps if step.name == "triage").command
    assert "--start-year" in coverage
    assert coverage[coverage.index("--end-year") + 1] == "2026"
    assert coverage[coverage.index("--source-env-file") + 1] == "source.env"
    assert coverage[coverage.index("--dest-db-url") + 1] == "postgresql://dest"
    assert source_drift[source_drift.index("--today") + 1] == "2026-06-12"
    assert "--use-legacy-renderer" in source_drift
    assert triage[triage.index("--coverage-report") + 1] == str(artifacts.coverage_json)
    assert triage[triage.index("--source-drift-report") + 1] == str(
        artifacts.source_drift_json
    )
    assert triage[triage.index("--timestamp") + 1] == "20260612T010203Z"


def test_build_steps_can_skip_triage(tmp_path: Path) -> None:
    args = _args(skip_triage=True)
    artifacts = runner.build_artifact_paths(tmp_path, "20260612T010203Z")

    steps = runner.build_steps(args, artifacts)

    assert not any(step.name == "triage" for step in steps)


def test_render_markdown_summary_redacts_db_urls(tmp_path: Path) -> None:
    args = _args(source_db_url="postgresql://secret-source")
    artifacts = runner.build_artifact_paths(tmp_path, "20260612T010203Z")
    artifacts.coverage_json.write_text(
        '{"rows":[{"status":"MISSING"}]}', encoding="utf-8"
    )
    artifacts.storage_json.write_text(
        '{"summary":{"missing_embedding":1,"missing_content_hash":2}}',
        encoding="utf-8",
    )
    artifacts.embedding_summary_json.write_text(
        '{"status":"warning"}', encoding="utf-8"
    )
    artifacts.source_drift_json.write_text(
        '{"summary":{"status":"fail","drift_total":3}}',
        encoding="utf-8",
    )
    artifacts.triage_json.write_text(
        '{"summary":{"status":"needs_action","action_count":4,"critical_count":2}}',
        encoding="utf-8",
    )
    result = runner.StepResult(
        name="coverage",
        command=[
            "/venv/bin/python",
            "scripts/verify_embedding_coverage.py",
            "--source-db-url",
            "postgresql://secret-source",
        ],
        returncode=1,
        stdout="",
        stderr="",
    )

    markdown = runner.render_markdown_summary(
        generated_at="2026-06-12T00:00:00Z",
        args=args,
        artifacts=artifacts,
        results=[result],
    )

    assert "postgresql://secret-source" not in markdown
    assert "--source-db-url <redacted>" in markdown
    assert "coverage_non_ok_targets: 1" in markdown
    assert "source_drift_total: 3" in markdown
    assert "triage_action_count: 4" in markdown
    assert "triage_critical_count: 2" in markdown
