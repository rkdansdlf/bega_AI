from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.summarize_canonical_guard_profile import UNAVAILABLE, main

SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "summarize_canonical_guard_profile.py"
)


def _sample_phase(offset: float) -> dict[str, object]:
    return {
        "operations": {
            "team_summary": {
                "count": 10,
                "total_seconds": round(1.5 + offset, 4),
                "p50_seconds": round(0.12 + offset, 4),
                "p95_seconds": round(0.31 + offset, 4),
                "max_seconds": round(0.45 + offset, 4),
            },
            "team_advanced_metrics": {
                "count": 10,
                "total_seconds": round(2.25 + offset, 4),
                "p50_seconds": round(0.2 + offset, 4),
                "p95_seconds": round(0.4 + offset, 4),
                "max_seconds": round(0.55 + offset, 4),
            },
            "team_last_game_date": {
                "count": 10,
                "total_seconds": round(0.75 + offset, 4),
                "p50_seconds": round(0.05 + offset, 4),
                "p95_seconds": round(0.11 + offset, 4),
                "max_seconds": round(0.19 + offset, 4),
            },
        },
        "db_queries": {
            "team_summary": {
                "count": 28,
                "failed": 0,
                "seconds": round(1.1 + offset, 4),
            },
            "team_advanced_metrics": {
                "count": 18,
                "failed": 1,
                "seconds": round(2.0 + offset, 4),
            },
            "team_last_game_date": {
                "count": 10,
                "failed": 2,
                "seconds": round(0.6 + offset, 4),
            },
        },
    }


def _full_report() -> dict[str, object]:
    return {
        "db_host": "secret-db.internal:5432",
        "input": {"matrix_workers": 4},
        "outside_regression": {
            "runtime_seconds": 123.45,
            "profile": {
                "dual": _sample_phase(0.0),
                "canonical_only": _sample_phase(1.0),
                "comparison_seconds": 0.0432,
            },
        },
        "evaluation": {"outside_regression": {"runtime_seconds": 123.45}},
    }


def test_full_report_renders_all_required_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    report_path = tmp_path / "outside_window_regression.json"
    report_path.write_text(json.dumps(_full_report()), encoding="utf-8")
    monkeypatch.setenv("INSTALL_SECONDS", "14")
    monkeypatch.setenv("REPORT_SECONDS", "180")

    exit_code = main([str(report_path)])
    output = capsys.readouterr().out

    assert exit_code == 0
    assert output.startswith("## Canonical Guard Timings")
    assert "| Dependency install (seconds) | 14 |" in output
    assert "| Report command (seconds) | 180 |" in output
    assert "| Report runtime (seconds) | 123.45 |" in output
    assert "| Matrix workers | 4 |" in output
    assert "| Comparison (seconds) | 0.0432 |" in output
    assert "| dual | team_summary | 10 | 1.5 | 0.12 | 0.31 | 0.45 |" in output
    assert (
        "| canonical_only | team_last_game_date | 10 | 1.75 | 1.05 | 1.11 | 1.19 |"
        in output
    )
    assert "| dual | team_summary | 28 | 0 | 1.1 |" in output
    assert "| dual | team_advanced_metrics | 18 | 1 | 2.0 |" in output
    assert "| canonical_only | team_last_game_date | 10 | 2 | 1.6 |" in output


def test_runtime_seconds_falls_back_to_evaluation_section(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = {
        "input": {"matrix_workers": 2},
        "outside_regression": {"runtime_seconds": None},
        "evaluation": {"outside_regression": {"runtime_seconds": 87.65}},
    }
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setenv("INSTALL_SECONDS", "0")
    monkeypatch.setenv("REPORT_SECONDS", "0")

    exit_code = main([str(report_path)])
    output = capsys.readouterr().out

    assert exit_code == 0
    assert "| Dependency install (seconds) | 0 |" in output
    assert "| Report command (seconds) | 0 |" in output
    assert "| Report runtime (seconds) | 87.65 |" in output
    assert "| Matrix workers | 2 |" in output


def test_missing_file_returns_zero_and_marks_unavailable(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.json"
    env = {
        **os.environ,
        "INSTALL_SECONDS": "10",
        "REPORT_SECONDS": "20",
    }
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), str(missing_path)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )

    assert proc.returncode == 0
    assert "## Canonical Guard Timings" in proc.stdout
    assert "| Dependency install (seconds) | 10 |" in proc.stdout
    assert "| Report command (seconds) | 20 |" in proc.stdout
    assert f"| Report runtime (seconds) | {UNAVAILABLE} |" in proc.stdout
    assert f"| Comparison (seconds) | {UNAVAILABLE} |" in proc.stdout


@pytest.mark.parametrize("content", ["", "   \n", "{not-json", "[1, 2, 3]", "null"])
def test_empty_or_invalid_json_returns_zero_and_marks_unavailable(
    tmp_path: Path,
    content: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    report_path = tmp_path / "broken.json"
    report_path.write_text(content, encoding="utf-8")
    monkeypatch.delenv("INSTALL_SECONDS", raising=False)
    monkeypatch.delenv("REPORT_SECONDS", raising=False)

    exit_code = main([str(report_path)])
    output = capsys.readouterr().out

    assert exit_code == 0
    assert f"| Dependency install (seconds) | {UNAVAILABLE} |" in output
    assert f"| Report command (seconds) | {UNAVAILABLE} |" in output
    assert f"| Report runtime (seconds) | {UNAVAILABLE} |" in output
    assert f"| dual | team_summary | {UNAVAILABLE} |" in output


def test_missing_profile_or_partial_fields_render_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = {
        "input": {"matrix_workers": True},
        "outside_regression": {
            "runtime_seconds": 42.1,
            "profile": {
                "dual": {
                    "operations": {"team_summary": {"count": 5}},
                    "db_queries": {},
                }
            },
        },
    }
    report_path = tmp_path / "partial.json"
    report_path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setenv("INSTALL_SECONDS", "12")
    monkeypatch.setenv("REPORT_SECONDS", "99")

    exit_code = main([str(report_path)])
    output = capsys.readouterr().out

    assert exit_code == 0
    assert f"| Matrix workers | {UNAVAILABLE} |" in output
    assert "| Report runtime (seconds) | 42.1 |" in output
    assert (
        f"| dual | team_summary | 5 | {UNAVAILABLE} | {UNAVAILABLE} | {UNAVAILABLE} | {UNAVAILABLE} |"
        in output
    )
    assert (
        f"| canonical_only | team_summary | {UNAVAILABLE} | {UNAVAILABLE} | {UNAVAILABLE} |"
        in output
    )


@pytest.mark.parametrize("bad_value", ["", "   ", "abc", "nan", "inf", "-5", "1_0"])
def test_non_numeric_or_missing_env_vars_render_unavailable(
    tmp_path: Path,
    bad_value: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    report_path = tmp_path / "empty_report.json"
    report_path.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("INSTALL_SECONDS", bad_value)
    monkeypatch.delenv("REPORT_SECONDS", raising=False)

    exit_code = main([str(report_path)])
    output = capsys.readouterr().out

    assert exit_code == 0
    assert f"| Dependency install (seconds) | {UNAVAILABLE} |" in output
    assert f"| Report command (seconds) | {UNAVAILABLE} |" in output


def test_never_leaks_db_host_dsn_or_fatal_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    secret_host = "prod-secret-pg.internal"
    secret_dsn = (
        "postgresql://guard_ro:supersecretpass@prod-secret-pg.internal:5432/bega"
    )
    secret_error = "OperationalError: password authentication failed for guard_ro"
    payload = {
        "db_host": secret_host,
        "fatal_error": f"{secret_error} ({secret_dsn})",
        "input": {"matrix_workers": 4},
        "outside_regression": {
            "runtime_seconds": None,
            "profile": None,
            "error_diff_samples": [{"dual_error": secret_dsn}],
        },
    }
    report_path = tmp_path / "fatal.json"
    report_path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setenv("INSTALL_SECONDS", "5")
    monkeypatch.setenv("REPORT_SECONDS", "7")

    exit_code = main([str(report_path)])
    output = capsys.readouterr().out

    assert exit_code == 0
    assert secret_host not in output
    assert secret_dsn not in output
    assert secret_error not in output
    assert "supersecretpass" not in output
    assert "OperationalError" not in output


def test_extreme_inputs_still_exit_zero(tmp_path: Path) -> None:
    huge_int = "9" * 400
    report_path = tmp_path / "huge.json"
    report_path.write_text(
        '{"outside_regression": {"runtime_seconds": '
        + huge_int
        + ', "profile": {"comparison_seconds": -0.0}}}',
        encoding="utf-8",
    )
    env = {**os.environ, "INSTALL_SECONDS": "9" * 5000, "REPORT_SECONDS": "-0"}
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), str(report_path)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )

    assert proc.returncode == 0
    assert f"| Report runtime (seconds) | {huge_int} |" in proc.stdout
    assert "| Comparison (seconds) | 0 |" in proc.stdout
    assert f"| Dependency install (seconds) | {UNAVAILABLE} |" in proc.stdout
    assert "| Report command (seconds) | 0.0 |" in proc.stdout


def test_bad_cli_arguments_still_exit_zero() -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--unknown-option"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0
    assert "## Canonical Guard Timings" in proc.stdout
