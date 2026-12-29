#!/usr/bin/env python3
"""Compare local ingestion preprocessing with synthetic rows and no database access."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def synthetic_tasks(count: int) -> list[tuple]:
    """Build explicitly synthetic input for the existing row renderer."""
    return [
        (
            "player_season_batting",
            {
                "player_id": f"TEST-{index}",
                "player_name": "TEST PLAYER",
                "team_name": "TEST TEAM",
                "season_year": 2000,
                "avg": 0.300,
                "ops": 0.800,
                "obp": 0.350,
                "slg": 0.450,
                "games": 100,
                "plate_appearances": 400,
                "home_runs": 10,
                "hits": 100,
                "at_bats": 350,
                "walks": 40,
                "hbp": 5,
                "doubles": 20,
                "triples": 2,
                "sacrifice_flies": 5,
            },
            f"player_id=TEST-{index}|season_year=2000",
            False,
            "2000-01-01",
        )
        for index in range(count)
    ]


def exception_chain(exc: Exception) -> str:
    """Keep the underlying interpreter import failure visible in the report."""
    messages = []
    current: BaseException | None = exc
    while current is not None:
        detail = str(current)
        if "Traceback (most recent call last)" in detail:
            detail = next(
                (
                    line
                    for line in detail.splitlines()
                    if line.startswith(
                        ("ImportError:", "ModuleNotFoundError:", "RuntimeError:")
                    )
                ),
                "worker initialization failed",
            )
        messages.append(f"{type(current).__name__}: {detail}")
        current = current.__cause__
    return " <- ".join(messages)


def run_benchmark(sizes: list[int], workers: int, repetitions: int) -> dict[str, Any]:
    """Measure the existing renderer and probe isolated interpreters without writing data."""
    os.environ["BEGA_EXPLICIT_ENV_ONLY"] = "1"
    os.environ["BEGA_SKIP_APP_INIT"] = "1"
    from scripts.ingest_from_kbo import (
        _prepare_rows_with_thread_engine,
        _prepare_single_row_task,
    )

    try:
        from concurrent.futures import InterpreterPoolExecutor
    except ImportError:
        InterpreterPoolExecutor = None

    report: dict[str, Any] = {
        "python": sys.version.split()[0],
        "gil_enabled": getattr(sys, "_is_gil_enabled", lambda: None)(),
        "workers": workers,
        "repetitions": repetitions,
        "input": "synthetic player_season_batting rows",
        "results": [],
    }
    interpreter_available = InterpreterPoolExecutor is not None
    interpreter_error = (
        None if interpreter_available else "InterpreterPoolExecutor unavailable"
    )
    for size in sizes:
        tasks = synthetic_tasks(size)
        reference = _prepare_rows_with_thread_engine(tasks, 1)
        if not all(reference):
            raise RuntimeError("synthetic rows did not produce payloads")
        timings: dict[str, list[float]] = {"serial": [], "thread": []}
        if interpreter_available:
            timings["subinterpreter"] = []
        for repetition in range(repetitions):
            engines = list(timings)
            if repetition % 2:
                engines.reverse()
            for engine in engines:
                started = time.perf_counter()
                try:
                    if engine == "subinterpreter":
                        with InterpreterPoolExecutor(max_workers=workers) as pool:
                            result = list(pool.map(_prepare_single_row_task, tasks))
                    else:
                        result = _prepare_rows_with_thread_engine(
                            tasks, 1 if engine == "serial" else workers
                        )
                except Exception as exc:
                    if engine != "subinterpreter":
                        raise
                    interpreter_error = exception_chain(exc)
                    interpreter_available = False
                    timings.pop("subinterpreter", None)
                    continue
                elapsed = (time.perf_counter() - started) * 1000
                if result != reference:
                    raise RuntimeError(f"{engine} output differs from serial output")
                timings[engine].append(round(elapsed, 3))
        medians = {
            key: round(statistics.median(values), 3) for key, values in timings.items()
        }
        report["results"].append(
            {
                "rows": size,
                "median_ms": medians,
                "samples_ms": timings,
                "speedup_vs_serial": {
                    key: round(medians["serial"] / value, 3)
                    for key, value in medians.items()
                    if key != "serial" and value > 0
                },
                "subinterpreter_error": interpreter_error,
            }
        )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=[100, 1000, 5000])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.rows) < 1 or args.workers < 1 or args.repetitions < 1:
        parser.error("rows, workers and repetitions must be positive")
    rendered = json.dumps(
        run_benchmark(args.rows, args.workers, args.repetitions), indent=2
    )
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
