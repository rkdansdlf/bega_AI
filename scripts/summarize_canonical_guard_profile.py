#!/usr/bin/env python3
"""Render a GitHub Step Summary for the canonical guard nightly profile."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import math
import os
from pathlib import Path
import re
from typing import Any

UNAVAILABLE = "측정 불가"
PHASES: tuple[str, ...] = ("dual", "canonical_only")
OPERATIONS: tuple[str, ...] = (
    "team_summary",
    "team_advanced_metrics",
    "team_last_game_date",
)


def _format_numeric(value: Any, *, integer_only: bool = False) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return UNAVAILABLE
    if isinstance(value, float) and not math.isfinite(value):
        return UNAVAILABLE
    if value < 0:
        return UNAVAILABLE
    if value == 0:
        value = 0
    if integer_only:
        if isinstance(value, int):
            return str(value)
        if value.is_integer():
            return str(int(value))
        return UNAVAILABLE
    return str(value)


def _parse_env_seconds(raw: str | None) -> str:
    if raw is None:
        return UNAVAILABLE
    stripped = raw.strip()
    if not stripped or "_" in stripped:
        return UNAVAILABLE
    try:
        if re.fullmatch(r"[0-9]+", stripped):
            return str(int(stripped))
        parsed = float(stripped)
    except ValueError:
        return UNAVAILABLE
    if not math.isfinite(parsed) or parsed < 0:
        return UNAVAILABLE
    if parsed == 0:
        parsed = 0.0
    return str(parsed)


def _extract_mapping(parent: Any, key: str) -> Mapping[str, Any]:
    if not isinstance(parent, Mapping):
        return {}
    value = parent.get(key)
    return value if isinstance(value, Mapping) else {}


def _load_report(report_path: Path | None) -> Mapping[str, Any]:
    if report_path is None:
        return {}
    try:
        if not report_path.is_file():
            return {}
        raw = report_path.read_text(encoding="utf-8")
        if not raw.strip():
            return {}
        parsed = json.loads(raw)
    except (OSError, UnicodeDecodeError, ValueError, RecursionError):
        return {}
    return parsed if isinstance(parsed, Mapping) else {}


def _extract_runtime_seconds(report: Mapping[str, Any]) -> str:
    outside = _extract_mapping(report, "outside_regression")
    formatted = _format_numeric(outside.get("runtime_seconds"))
    if formatted != UNAVAILABLE:
        return formatted
    eval_outside = _extract_mapping(
        _extract_mapping(report, "evaluation"), "outside_regression"
    )
    return _format_numeric(eval_outside.get("runtime_seconds"))


def render_summary(
    report: Mapping[str, Any],
    *,
    install_seconds: str | None,
    report_seconds: str | None,
) -> str:
    """Render Markdown timing and SQL query summary without echoing error/host strings."""
    install_display = _parse_env_seconds(install_seconds)
    report_display = _parse_env_seconds(report_seconds)
    input_section = _extract_mapping(report, "input")
    matrix_workers = _format_numeric(
        input_section.get("matrix_workers"), integer_only=True
    )
    runtime_display = _extract_runtime_seconds(report)
    outside = _extract_mapping(report, "outside_regression")
    profile = _extract_mapping(outside, "profile")
    comparison_display = _format_numeric(profile.get("comparison_seconds"))

    lines = [
        "## Canonical Guard Timings",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Dependency install (seconds) | {install_display} |",
        f"| Report command (seconds) | {report_display} |",
        f"| Report runtime (seconds) | {runtime_display} |",
        f"| Matrix workers | {matrix_workers} |",
        f"| Comparison (seconds) | {comparison_display} |",
        "",
        "### Matrix Operation Timings",
        "",
        "| Phase | Operation | Calls | Total (s) | p50 (s) | p95 (s) | Max (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for phase in PHASES:
        phase_profile = _extract_mapping(profile, phase)
        operations = _extract_mapping(phase_profile, "operations")
        for operation in OPERATIONS:
            metric = _extract_mapping(operations, operation)
            count = _format_numeric(metric.get("count"), integer_only=True)
            total = _format_numeric(metric.get("total_seconds"))
            p50 = _format_numeric(metric.get("p50_seconds"))
            p95 = _format_numeric(metric.get("p95_seconds"))
            max_seconds = _format_numeric(metric.get("max_seconds"))
            lines.append(
                f"| {phase} | {operation} | {count} | {total} | {p50} | {p95} | {max_seconds} |"
            )

    lines.extend(
        [
            "",
            "### Database SQL Queries",
            "",
            "| Phase | Operation | SQL Calls | Failed | Cumulative SQL (s) |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )

    for phase in PHASES:
        phase_profile = _extract_mapping(profile, phase)
        queries = _extract_mapping(phase_profile, "db_queries")
        for operation in OPERATIONS:
            stats = _extract_mapping(queries, operation)
            count = _format_numeric(stats.get("count"), integer_only=True)
            failed = _format_numeric(stats.get("failed"), integer_only=True)
            seconds = _format_numeric(stats.get("seconds"))
            lines.append(f"| {phase} | {operation} | {count} | {failed} | {seconds} |")

    lines.extend(
        [
            "",
            "Note: Cumulative SQL seconds may exceed wall-clock elapsed time when matrix workers run in parallel.",
        ]
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Summarize canonical guard regression timings and SQL query counts."
    )
    parser.add_argument(
        "report_path",
        nargs="?",
        default=None,
        help="Path to the outside_window_regression JSON report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Print the summary. Always returns 0 so the ``if: always()`` step keeps the job result."""
    try:
        args = build_parser().parse_args(list(argv) if argv is not None else None)
        report_path = Path(args.report_path) if args.report_path else None
        report = _load_report(report_path)
        summary = render_summary(
            report,
            install_seconds=os.environ.get("INSTALL_SECONDS"),
            report_seconds=os.environ.get("REPORT_SECONDS"),
        )
    except (
        Exception,
        SystemExit,
    ):  # noqa: BLE001 - the summary step must never fail the job
        summary = render_summary({}, install_seconds=None, report_seconds=None)
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
