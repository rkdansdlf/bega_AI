"""Render stage-level timings from the AI smoke regression runner."""

from __future__ import annotations

import re
from collections.abc import Sequence

_STAGE_NAME_PATTERN = re.compile(r"[a-z][a-z0-9_]*\Z")


def parse_stage_timings(entries: Sequence[str]) -> list[tuple[str, int]]:
    """Parse ordered ``stage=seconds`` values emitted by the shell runner."""
    timings: list[tuple[str, int]] = []
    for entry in entries:
        stage, separator, raw_seconds = entry.partition("=")
        if (
            not separator
            or not _STAGE_NAME_PATTERN.fullmatch(stage)
            or not raw_seconds.isdecimal()
        ):
            raise ValueError(f"Invalid smoke stage timing: {entry!r}")
        timings.append((stage, int(raw_seconds)))
    return timings


def render_stage_timing_rows(timings: Sequence[tuple[str, int]]) -> list[str]:
    """Render an ordered Markdown table for smoke stage durations."""
    return [
        "| Stage | Duration (seconds) |",
        "| --- | ---: |",
        *(f"| {stage} | {seconds} |" for stage, seconds in timings),
    ]
