#!/usr/bin/env python3
"""
Validate team-code runtime policy for canonical window and outside-window fallback.

Usage:
  python scripts/verify_canonical_transition.py --mode all
  python scripts/verify_canonical_transition.py --mode canonical_window --output /tmp/window.json
  python scripts/verify_canonical_transition.py --mode outside_regression --outside-years 2001-2009,2018-2020
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from math import ceil
import os
from pathlib import Path
import re
import sys
import time
from typing import (
    Any,
    AsyncContextManager,
    Awaitable,
    Callable,
    Dict,
    Iterable,
    List,
    Tuple,
    TypedDict,
    TypeVar,
    cast,
)

import psycopg

# Avoid importing full FastAPI app while reusing app modules.
os.environ.setdefault("PYTEST_CURRENT_TEST", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.tools.database_query import DatabaseQueryTool, clear_coach_cache
from app.tools.game_query import GameQueryTool

CANONICAL_TEAMS = ["SS", "LT", "LG", "DB", "KIA", "KH", "HH", "SSG", "NC", "KT"]
LEGACY_CODES = [
    "SK",
    "OB",
    "HT",
    "WO",
    "DO",
    "KI",
    "KW",
    "NX",
    "SL",
    "BE",
    "MBC",
    "LOT",
]
PROFILE_OPERATIONS = (
    "team_summary",
    "team_advanced_metrics",
    "team_last_game_date",
)
ProfileResult = TypeVar("ProfileResult")


@dataclass
class QueryStats:
    count: int = 0
    failed: int = 0
    seconds: float = 0.0


class ProfileSamples(dict[str, list[float]]):
    def __init__(self) -> None:
        super().__init__({operation: [] for operation in PROFILE_OPERATIONS})
        self.query_stats = {operation: QueryStats() for operation in PROFILE_OPERATIONS}


_active_query_stats: ContextVar[QueryStats | None] = ContextVar(
    "canonical_guard_query_stats", default=None
)


async def _profile_query(result: Awaitable[ProfileResult]) -> ProfileResult:
    stats = _active_query_stats.get()
    if stats is None:
        return await result
    started = time.perf_counter()
    stats.count += 1
    try:
        return await result
    except BaseException:
        stats.failed += 1
        raise
    finally:
        stats.seconds += time.perf_counter() - started


class ProfiledAsyncCursor(psycopg.AsyncCursor):
    async def execute(self, query: Any, params: Any = None, **kwargs: Any) -> Any:
        return await _profile_query(super().execute(query, params, **kwargs))


class ProfileCall(TypedDict):
    operation: str
    context: str
    seconds: float


def _new_operation_profile() -> ProfileSamples:
    return ProfileSamples()


async def _await_profiled(
    samples: ProfileSamples,
    operation: str,
    result: Awaitable[ProfileResult],
    *,
    context: str,
    calls: List[ProfileCall] | None = None,
) -> ProfileResult:
    started = time.perf_counter()
    print(f"[profile] start operation={operation} {context}", flush=True)
    token = _active_query_stats.set(samples.query_stats[operation])
    try:
        value = await result
    except BaseException:
        elapsed = time.perf_counter() - started
        samples[operation].append(elapsed)
        print(
            f"[profile] failed operation={operation} {context} seconds={elapsed:.4f}",
            flush=True,
        )
        raise
    finally:
        _active_query_stats.reset(token)
    elapsed = time.perf_counter() - started
    samples[operation].append(elapsed)
    if calls is not None:
        calls.append({"operation": operation, "context": context, "seconds": elapsed})
    print(
        f"[profile] ok operation={operation} {context} seconds={elapsed:.4f}",
        flush=True,
    )
    return value


def _summarize_operation_profile(
    samples: ProfileSamples, *, calls: List[ProfileCall] | None = None
) -> Dict[str, object]:
    operations: Dict[str, object] = {}
    for operation in PROFILE_OPERATIONS:
        ordered = sorted(samples.get(operation, []))
        count = len(ordered)
        if count:
            p50_index = max(0, ceil(count * 0.50) - 1)
            p95_index = max(0, ceil(count * 0.95) - 1)
            total_seconds = sum(ordered)
            p50_seconds = ordered[p50_index]
            p95_seconds = ordered[p95_index]
            max_seconds = ordered[-1]
        else:
            total_seconds = p50_seconds = p95_seconds = max_seconds = 0.0
        operations[operation] = {
            "count": count,
            "total_seconds": round(total_seconds, 4),
            "p50_seconds": round(p50_seconds, 4),
            "p95_seconds": round(p95_seconds, 4),
            "max_seconds": round(max_seconds, 4),
        }

    result: Dict[str, object] = {
        "operation_count": sum(
            len(samples.get(operation, [])) for operation in PROFILE_OPERATIONS
        ),
        "operation_seconds_total": round(
            sum(sum(samples.get(operation, [])) for operation in PROFILE_OPERATIONS),
            4,
        ),
        "operations": operations,
        "db_queries": {
            operation: {
                "count": stats.count,
                "failed": stats.failed,
                "seconds": round(stats.seconds, 4),
            }
            for operation, stats in samples.query_stats.items()
        },
    }
    if calls is not None:
        result["slowest_calls"] = [
            {**call, "seconds": round(call["seconds"], 4)}
            for call in sorted(calls, key=lambda call: call["seconds"], reverse=True)[
                :10
            ]
        ]
    return result


def parse_year_ranges(spec: str) -> List[int]:
    years: List[int] = []
    for chunk in spec.split(","):
        token = chunk.strip()
        if not token:
            continue
        if "-" in token:
            start_s, end_s = token.split("-", 1)
            start = int(start_s.strip())
            end = int(end_s.strip())
            if start <= end:
                years.extend(range(start, end + 1))
            else:
                years.extend(range(start, end - 1, -1))
            continue
        years.append(int(token))
    return sorted(set(years))


@contextmanager
def temporary_team_code_env(
    *,
    read_mode: str,
    window_start: int,
    window_end: int,
    outside_mode: str,
):
    keys = [
        "TEAM_CODE_READ_MODE",
        "TEAM_CODE_CANONICAL_WINDOW_START",
        "TEAM_CODE_CANONICAL_WINDOW_END",
        "TEAM_CODE_OUTSIDE_WINDOW_MODE",
    ]
    previous = {k: os.environ.get(k) for k in keys}
    os.environ["TEAM_CODE_READ_MODE"] = read_mode
    os.environ["TEAM_CODE_CANONICAL_WINDOW_START"] = str(window_start)
    os.environ["TEAM_CODE_CANONICAL_WINDOW_END"] = str(window_end)
    os.environ["TEAM_CODE_OUTSIDE_WINDOW_MODE"] = outside_mode
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _dsn_host(dsn: str) -> str | None:
    try:
        host = psycopg.conninfo.conninfo_to_dict(dsn).get("host")
    except (psycopg.Error, ValueError):
        return None
    return host if host and re.fullmatch(r"[A-Za-z0-9_.:-]+", host) else None


def _sanitize_report_errors(value: object) -> object:
    """Keep database error messages out of published reports."""
    if isinstance(value, dict):
        return {
            key: (
                "database_query_error"
                if key in {"error", "dual_error", "canonical_error"} and item
                else _sanitize_report_errors(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_sanitize_report_errors(item) for item in value]
    return value


def _safe_int(value: object, default: int = 0) -> int:
    try:
        if value is None:
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def evaluate_canonical_window(
    output: Dict[str, object],
    *,
    strict_canonical_window: bool,
    strict_legacy_residual: bool,
) -> Dict[str, object]:
    canonical = output.get("canonical_window")
    checks: List[Dict[str, object]] = []

    if not isinstance(canonical, dict):
        checks.extend(
            [
                {
                    "name": "canonical_window_result_present",
                    "passed": False,
                    "enforced": strict_canonical_window,
                    "details": "canonical_window result missing",
                },
                {
                    "name": "legacy_residual_result_present",
                    "passed": False,
                    "enforced": strict_legacy_residual,
                    "details": "legacy_residuals missing",
                },
            ]
        )
        failed_required = [
            c["name"] for c in checks if c["enforced"] and not c["passed"]
        ]
        return {
            "passed": len(failed_required) == 0,
            "strict_canonical_window": strict_canonical_window,
            "strict_legacy_residual": strict_legacy_residual,
            "failed_required_checks": failed_required,
            "failed_optional_checks": [
                c["name"] for c in checks if (not c["enforced"]) and (not c["passed"])
            ],
            "checks": checks,
            "cases": 0,
            "all_ok": 0,
            "legacy_residual_total": 0,
            "runtime_seconds": None,
        }

    totals = canonical.get("totals", {})
    if not isinstance(totals, dict):
        totals = {}
    cases = _safe_int(totals.get("cases"))
    all_ok = _safe_int(totals.get("all_ok"))
    all_cases_ok = cases > 0 and all_ok == cases

    legacy_residuals = canonical.get("legacy_residuals", {})
    if isinstance(legacy_residuals, dict):
        legacy_residual_total = sum(_safe_int(v) for v in legacy_residuals.values())
    else:
        legacy_residual_total = 0

    checks.extend(
        [
            {
                "name": "canonical_window_all_cases_ok",
                "passed": all_cases_ok,
                "enforced": strict_canonical_window,
                "details": f"all_ok={all_ok}, cases={cases}",
            },
            {
                "name": "legacy_residual_total_zero",
                "passed": legacy_residual_total == 0,
                "enforced": strict_legacy_residual,
                "details": f"legacy_residual_total={legacy_residual_total}",
            },
        ]
    )

    failed_required = [c["name"] for c in checks if c["enforced"] and not c["passed"]]
    failed_optional = [
        c["name"] for c in checks if (not c["enforced"]) and (not c["passed"])
    ]
    return {
        "passed": len(failed_required) == 0,
        "strict_canonical_window": strict_canonical_window,
        "strict_legacy_residual": strict_legacy_residual,
        "failed_required_checks": failed_required,
        "failed_optional_checks": failed_optional,
        "checks": checks,
        "cases": cases,
        "all_ok": all_ok,
        "legacy_residual_total": legacy_residual_total,
        "runtime_seconds": canonical.get("runtime_seconds"),
    }


def evaluate_outside_regression(
    output: Dict[str, object],
    *,
    strict_outside_regression: bool,
) -> Dict[str, object]:
    outside = output.get("outside_regression")
    checks: List[Dict[str, object]] = []

    if not isinstance(outside, dict):
        checks.append(
            {
                "name": "outside_regression_result_present",
                "passed": False,
                "enforced": strict_outside_regression,
                "details": "outside_regression result missing",
            }
        )
        failed_required = [
            c["name"] for c in checks if c["enforced"] and not c["passed"]
        ]
        return {
            "passed": len(failed_required) == 0,
            "strict_outside_regression": strict_outside_regression,
            "failed_required_checks": failed_required,
            "failed_optional_checks": [
                c["name"] for c in checks if (not c["enforced"]) and (not c["passed"])
            ],
            "checks": checks,
            "total_cases": 0,
            "additional_miss_count": 0,
            "error_diff_count": 0,
            "runtime_seconds": None,
        }

    additional_miss_count = _safe_int(outside.get("additional_miss_count"))
    error_diff_count = _safe_int(outside.get("error_diff_count"))
    total_cases = _safe_int(outside.get("total_cases"))

    checks.extend(
        [
            {
                "name": "outside_additional_miss_zero",
                "passed": additional_miss_count == 0,
                "enforced": strict_outside_regression,
                "details": f"additional_miss_count={additional_miss_count}",
            },
            {
                "name": "outside_error_diff_zero",
                "passed": error_diff_count == 0,
                "enforced": strict_outside_regression,
                "details": f"error_diff_count={error_diff_count}",
            },
        ]
    )

    failed_required = [c["name"] for c in checks if c["enforced"] and not c["passed"]]
    failed_optional = [
        c["name"] for c in checks if (not c["enforced"]) and (not c["passed"])
    ]
    return {
        "passed": len(failed_required) == 0,
        "strict_outside_regression": strict_outside_regression,
        "failed_required_checks": failed_required,
        "failed_optional_checks": failed_optional,
        "checks": checks,
        "total_cases": total_cases,
        "additional_miss_count": additional_miss_count,
        "error_diff_count": error_diff_count,
        "runtime_seconds": outside.get("runtime_seconds"),
    }


def _append_github_step_summary(lines: List[str]) -> None:
    summary_path = os.getenv("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    path = Path(summary_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
        handle.write("\n")


def _build_step_summary(output: Dict[str, object]) -> List[str]:
    lines: List[str] = [
        "## Canonical Guard Summary",
        "",
    ]

    canonical_eval = output.get("evaluation", {}).get("canonical_window")
    canonical_result = output.get("canonical_window")
    if isinstance(canonical_eval, dict) and isinstance(canonical_result, dict):
        lines.extend(
            [
                "### Canonical Window",
                "",
                "| key | value |",
                "|---|---:|",
                f"| cases | {canonical_eval.get('cases', 0)} |",
                f"| all_ok | {canonical_eval.get('all_ok', 0)} |",
                f"| legacy_residual_total | {canonical_eval.get('legacy_residual_total', 0)} |",
                f"| runtime_seconds | {canonical_eval.get('runtime_seconds', canonical_result.get('runtime_seconds'))} |",
                f"| passed | {canonical_eval.get('passed')} |",
                "",
            ]
        )
        failed_required = canonical_eval.get("failed_required_checks") or []
        if failed_required:
            lines.append(f"- required_failures: {', '.join(map(str, failed_required))}")
        failed_optional = canonical_eval.get("failed_optional_checks") or []
        if failed_optional:
            lines.append(f"- optional_failures: {', '.join(map(str, failed_optional))}")
        if failed_required or failed_optional:
            lines.append("")

    outside_eval = output.get("evaluation", {}).get("outside_regression")
    if isinstance(outside_eval, dict):
        lines.extend(
            [
                "### Outside Regression",
                "",
                "| key | value |",
                "|---|---:|",
                f"| total_cases | {outside_eval.get('total_cases', 0)} |",
                f"| additional_miss_count | {outside_eval.get('additional_miss_count', 0)} |",
                f"| error_diff_count | {outside_eval.get('error_diff_count', 0)} |",
                f"| runtime_seconds | {outside_eval.get('runtime_seconds')} |",
                f"| strict_enforced | {outside_eval.get('strict_outside_regression')} |",
                f"| passed | {outside_eval.get('passed')} |",
                "",
            ]
        )

    outside_result = output.get("outside_regression")
    if isinstance(outside_result, dict):
        lines.extend(
            [
                "#### Outside Regression Query Counts",
                "",
                "| key | value |",
                "|---|---:|",
                f"| dual_found | {outside_result.get('dual_found_total', 'unknown')} |",
                f"| canonical_found | {outside_result.get('canonical_found_total', 'unknown')} |",
                f"| dual_query_errors | {outside_result.get('dual_error_total', 'unknown')} |",
                f"| canonical_query_errors | {outside_result.get('canonical_error_total', 'unknown')} |",
                "",
            ]
        )
    profile = (
        outside_result.get("profile") if isinstance(outside_result, dict) else None
    )
    if isinstance(profile, dict):
        lines.extend(
            [
                "#### Outside Regression Operation Profile",
                "",
                "| phase | operation | calls | total seconds | p50 seconds | p95 seconds | max seconds |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for phase in ("dual", "canonical_only"):
            phase_profile = profile.get(phase)
            if not isinstance(phase_profile, dict):
                continue
            operations = phase_profile.get("operations")
            if not isinstance(operations, dict):
                continue
            for operation in PROFILE_OPERATIONS:
                metric = operations.get(operation)
                if not isinstance(metric, dict):
                    continue
                lines.append(
                    f"| {phase} | {operation} | {metric.get('count', 0)} | "
                    f"{metric.get('total_seconds', 0)} | {metric.get('p50_seconds', 0)} | "
                    f"{metric.get('p95_seconds', 0)} | {metric.get('max_seconds', 0)} |"
                )
        lines.extend(
            [
                f"| comparison | aggregate and diff | 1 | {profile.get('comparison_seconds', 0)} | - | - | - |",
                "",
            ]
        )
        lines.extend(
            [
                "#### Outside Regression Database Queries",
                "",
                "| phase | operation | executions | failed | execute seconds |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for phase in ("dual", "canonical_only"):
            phase_profile = profile.get(phase)
            if not isinstance(phase_profile, dict):
                continue
            queries = phase_profile.get("db_queries")
            if not isinstance(queries, dict):
                continue
            for operation in PROFILE_OPERATIONS:
                stats = queries.get(operation)
                if isinstance(stats, dict):
                    lines.append(
                        f"| {phase} | {operation} | {stats.get('count', 0)} | "
                        f"{stats.get('failed', 0)} | {stats.get('seconds', 0)} |"
                    )
        lines.append("")
        lines.extend(
            [
                "#### Slowest Outside Regression Calls",
                "",
                "| operation | case | seconds |",
                "|---|---|---:|",
            ]
        )
        for phase in ("dual", "canonical_only"):
            phase_profile = profile.get(phase)
            if not isinstance(phase_profile, dict):
                continue
            for call in phase_profile.get("slowest_calls", []):
                if not isinstance(call, dict):
                    continue
                context = " ".join(str(call.get("context", "")).splitlines()).replace(
                    "|", "\\|"
                )
                lines.append(
                    f"| {call.get('operation', '')} | {context} | {call.get('seconds', 0)} |"
                )
        lines.append("")

    if output.get("fatal_error"):
        lines.extend(
            [
                "### Fatal Error",
                "",
                f"- {output['fatal_error']}",
                "",
            ]
        )

    return lines


def _resolve_database_url() -> str:
    from_guard_env = os.getenv("CANONICAL_GUARD_DB_URL_RO")
    if from_guard_env and from_guard_env.strip():
        return from_guard_env.strip()
    return get_settings().database_url


async def _run_matrix(
    conn: psycopg.AsyncConnection,
    *,
    teams: Iterable[str],
    years: Iterable[int],
    profile_samples: ProfileSamples,
    profile_calls: List[ProfileCall],
    phase: str,
    connection_factory: (
        Callable[[], AsyncContextManager[psycopg.AsyncConnection]] | None
    ) = None,
    workers: int = 1,
) -> Dict[Tuple[int, str, str], Dict[str, object]]:
    if not 1 <= workers <= 4:
        raise ValueError("matrix workers must be between 1 and 4")
    clear_coach_cache()
    team_list, year_list = list(teams), list(years)
    cases = [(year, team) for year in year_list for team in team_list]
    rows: Dict[Tuple[int, str, str], Dict[str, object]] = {}

    async def run_case(db_tool, game_tool, year, team):
        summary = await _await_profiled(
            profile_samples,
            "team_summary",
            db_tool.get_team_summary(team, year),
            context=f"phase={phase} year={year} team={team}",
            calls=profile_calls,
        )
        advanced = await _await_profiled(
            profile_samples,
            "team_advanced_metrics",
            db_tool.get_team_advanced_metrics(team, year),
            context=f"phase={phase} year={year} team={team}",
            calls=profile_calls,
        )
        last_game = await _await_profiled(
            profile_samples,
            "team_last_game_date",
            game_tool.get_team_last_game_date(team, year, "regular_season"),
            context=f"phase={phase} year={year} team={team}",
            calls=profile_calls,
        )

        rows[(year, team, "summary")] = {
            "found": bool(summary.get("found")),
            "error": summary.get("error"),
        }
        rows[(year, team, "advanced")] = {
            "found": bool(advanced.get("found")),
            "error": advanced.get("error"),
        }
        rows[(year, team, "last_game")] = {
            "found": bool(last_game.get("found")),
            "error": last_game.get("error"),
        }

    if workers == 1 or not cases:
        db_tool, game_tool = DatabaseQueryTool(conn), GameQueryTool(conn)
        for year, team in cases:
            await run_case(db_tool, game_tool, year, team)
    else:
        if connection_factory is None:
            raise ValueError("parallel matrix requires a connection factory")
        pending = iter(cases)
        # Initialize the shared team mapping once on this report's database
        # before constructing workers. Otherwise each tool can start its own
        # mapping query while the shared cache is still empty.
        primary_tool = DatabaseQueryTool(conn)
        await primary_tool._ensure_team_mappings_loaded()
        mapping_loaded = not primary_tool.mapping_dependency_degraded

        async def worker(worker_conn, db_tool):
            game_tool = GameQueryTool(worker_conn)
            if mapping_loaded:
                # An empty mapping is also a successful read. The service
                # cache intentionally does not retain empty results.
                db_tool._mapping_load_pending = False
                game_tool._mapping_load_pending = False
            for year, team in pending:
                await run_case(db_tool, game_tool, year, team)

        async def extra_worker():
            async with connection_factory() as worker_conn:
                await worker(worker_conn, DatabaseQueryTool(worker_conn))

        async with asyncio.TaskGroup() as group:
            group.create_task(worker(conn, primary_tool))
            for _ in range(min(workers, len(cases)) - 1):
                group.create_task(extra_worker())

    return {
        (year, team, operation): rows[(year, team, operation)]
        for year, team in cases
        for operation in ("summary", "advanced", "last_game")
    }


@asynccontextmanager
async def _reuse_matrix_connections(connection_factory, workers):
    """Reuse additional read-only connections across the two sequential phases."""
    if workers == 1:
        yield None
        return
    if connection_factory is None:
        raise ValueError("parallel matrix requires a connection factory")
    if not 2 <= workers <= 4:
        raise ValueError("matrix workers must be between 1 and 4")
    available = asyncio.Queue()
    async with AsyncExitStack() as stack:
        for _ in range(workers - 1):
            available.put_nowait(await stack.enter_async_context(connection_factory()))

        @asynccontextmanager
        async def lease():
            conn = await available.get()
            try:
                yield conn
            finally:
                available.put_nowait(conn)

        yield lease


async def run_canonical_window_smoke(
    conn: psycopg.AsyncConnection,
    *,
    teams: List[str],
    years: List[int],
    window_start: int,
    window_end: int,
    outside_mode: str,
) -> Dict[str, object]:
    started = time.time()
    result: Dict[str, object] = {
        "years": years,
        "teams": teams,
        "totals": {
            "cases": 0,
            "summary_ok": 0,
            "advanced_ok": 0,
            "last_game_ok": 0,
            "all_ok": 0,
        },
        "failures": [],
        "legacy_residuals": {},
        "profile": None,
        "runtime_seconds": None,
    }

    with temporary_team_code_env(
        read_mode="canonical_only",
        window_start=window_start,
        window_end=window_end,
        outside_mode=outside_mode,
    ):
        clear_coach_cache()
        db_tool = DatabaseQueryTool(conn)
        game_tool = GameQueryTool(conn)
        profile_samples = _new_operation_profile()

        for year in years:
            for team in teams:
                result["totals"]["cases"] += 1

                summary = await _await_profiled(
                    profile_samples,
                    "team_summary",
                    db_tool.get_team_summary(team, year),
                    context=f"phase=canonical_window year={year} team={team}",
                )
                advanced = await _await_profiled(
                    profile_samples,
                    "team_advanced_metrics",
                    db_tool.get_team_advanced_metrics(team, year),
                    context=f"phase=canonical_window year={year} team={team}",
                )
                last_game = await _await_profiled(
                    profile_samples,
                    "team_last_game_date",
                    game_tool.get_team_last_game_date(team, year, "regular_season"),
                    context=f"phase=canonical_window year={year} team={team}",
                )

                ok_summary = bool(summary.get("found")) and not summary.get("error")
                ok_advanced = bool(advanced.get("found")) and not advanced.get("error")
                ok_last = bool(last_game.get("found")) and not last_game.get("error")

                if ok_summary:
                    result["totals"]["summary_ok"] += 1
                if ok_advanced:
                    result["totals"]["advanced_ok"] += 1
                if ok_last:
                    result["totals"]["last_game_ok"] += 1
                if ok_summary and ok_advanced and ok_last:
                    result["totals"]["all_ok"] += 1
                else:
                    result["failures"].append(
                        {
                            "year": year,
                            "team": team,
                            "summary": {
                                "found": bool(summary.get("found")),
                                "error": summary.get("error"),
                            },
                            "advanced": {
                                "found": bool(advanced.get("found")),
                                "error": advanced.get("error"),
                            },
                            "last_game": {
                                "found": bool(last_game.get("found")),
                                "error": last_game.get("error"),
                            },
                        }
                    )

        result["profile"] = _summarize_operation_profile(profile_samples)

        queries = {
            "game": """
                SELECT COUNT(*)::bigint
                FROM game g
                JOIN kbo_seasons ks ON g.season_id = ks.season_id
                WHERE ks.season_year BETWEEN %s AND %s
                  AND (
                    g.home_team = ANY(%s)
                    OR g.away_team = ANY(%s)
                    OR g.winning_team = ANY(%s)
                  )
            """,
            "player_season_batting": """
                SELECT COUNT(*)::bigint
                FROM player_season_batting
                WHERE season BETWEEN %s AND %s
                  AND team_code = ANY(%s)
            """,
            "player_season_pitching": """
                SELECT COUNT(*)::bigint
                FROM player_season_pitching
                WHERE season BETWEEN %s AND %s
                  AND team_code = ANY(%s)
            """,
            "game_lineups": """
                SELECT COUNT(*)::bigint
                FROM game_lineups gl
                JOIN game g ON gl.game_id = g.game_id
                JOIN kbo_seasons ks ON g.season_id = ks.season_id
                WHERE ks.season_year BETWEEN %s AND %s
                  AND gl.team_code = ANY(%s)
            """,
            "game_batting_stats": """
                SELECT COUNT(*)::bigint
                FROM game_batting_stats gs
                JOIN game g ON gs.game_id = g.game_id
                JOIN kbo_seasons ks ON g.season_id = ks.season_id
                WHERE ks.season_year BETWEEN %s AND %s
                  AND gs.team_code = ANY(%s)
            """,
            "game_pitching_stats": """
                SELECT COUNT(*)::bigint
                FROM game_pitching_stats gs
                JOIN game g ON gs.game_id = g.game_id
                JOIN kbo_seasons ks ON g.season_id = ks.season_id
                WHERE ks.season_year BETWEEN %s AND %s
                  AND gs.team_code = ANY(%s)
            """,
            "team_daily_roster": """
                SELECT COUNT(*)::bigint
                FROM team_daily_roster
                WHERE EXTRACT(YEAR FROM roster_date) BETWEEN %s AND %s
                  AND team_code = ANY(%s)
            """,
        }

        async with conn.cursor() as cur:
            for table, query in queries.items():
                if table == "game":
                    await cur.execute(
                        query,
                        (
                            window_start,
                            window_end,
                            LEGACY_CODES,
                            LEGACY_CODES,
                            LEGACY_CODES,
                        ),
                    )
                else:
                    await cur.execute(query, (window_start, window_end, LEGACY_CODES))
                row = await cur.fetchone()
                result["legacy_residuals"][table] = int(row[0])

    result["runtime_seconds"] = round(time.time() - started, 2)
    return result


async def run_outside_window_regression(
    conn: psycopg.AsyncConnection,
    *,
    teams: List[str],
    years: List[int],
    window_start: int,
    window_end: int,
    outside_mode: str,
    connection_factory: (
        Callable[[], AsyncContextManager[psycopg.AsyncConnection]] | None
    ) = None,
    workers: int = 1,
) -> Dict[str, object]:
    started = time.time()
    result: Dict[str, object] = {
        "years": years,
        "teams": teams,
        "total_cases": len(years) * len(teams) * 3,
        "dual_found_total": 0,
        "canonical_found_total": 0,
        "dual_error_total": 0,
        "canonical_error_total": 0,
        "additional_miss_count": 0,
        "additional_hit_count": 0,
        "error_diff_count": 0,
        "additional_miss_samples": [],
        "additional_hit_samples": [],
        "error_diff_samples": [],
        "runtime_seconds": None,
    }

    async with _reuse_matrix_connections(connection_factory, workers) as lease:
        with temporary_team_code_env(
            read_mode="dual",
            window_start=window_start,
            window_end=window_end,
            outside_mode=outside_mode,
        ):
            dual_samples = _new_operation_profile()
            dual_calls: List[ProfileCall] = []
            dual = await _run_matrix(
                conn,
                teams=teams,
                years=years,
                profile_samples=dual_samples,
                profile_calls=dual_calls,
                phase="dual",
                connection_factory=lease,
                workers=workers,
            )

        with temporary_team_code_env(
            read_mode="canonical_only",
            window_start=window_start,
            window_end=window_end,
            outside_mode=outside_mode,
        ):
            canonical_samples = _new_operation_profile()
            canonical_calls: List[ProfileCall] = []
            canonical = await _run_matrix(
                conn,
                teams=teams,
                years=years,
                profile_samples=canonical_samples,
                profile_calls=canonical_calls,
                phase="canonical_only",
                connection_factory=lease,
                workers=workers,
            )

    comparison_started = time.perf_counter()
    additional_miss = []
    additional_hit = []
    error_diff = []

    for key, dual_row in dual.items():
        canonical_row = canonical[key]

        if dual_row["error"]:
            result["dual_error_total"] += 1
        if canonical_row["error"]:
            result["canonical_error_total"] += 1
        if dual_row["found"]:
            result["dual_found_total"] += 1
        if canonical_row["found"]:
            result["canonical_found_total"] += 1

        if dual_row["found"] and (not canonical_row["found"]):
            additional_miss.append(
                {
                    "year": key[0],
                    "team": key[1],
                    "fn": key[2],
                    "dual_error": dual_row["error"],
                    "canonical_error": canonical_row["error"],
                }
            )
        if (not dual_row["found"]) and canonical_row["found"]:
            additional_hit.append({"year": key[0], "team": key[1], "fn": key[2]})
        if dual_row["error"] != canonical_row["error"]:
            error_diff.append(
                {
                    "year": key[0],
                    "team": key[1],
                    "fn": key[2],
                    "dual_error": dual_row["error"],
                    "canonical_error": canonical_row["error"],
                }
            )

    result["additional_miss_count"] = len(additional_miss)
    result["additional_hit_count"] = len(additional_hit)
    result["error_diff_count"] = len(error_diff)
    result["additional_miss_samples"] = additional_miss[:20]
    result["additional_hit_samples"] = additional_hit[:20]
    result["error_diff_samples"] = error_diff[:20]
    result["profile"] = {
        "dual": _summarize_operation_profile(dual_samples, calls=dual_calls),
        "canonical_only": _summarize_operation_profile(
            canonical_samples, calls=canonical_calls
        ),
        "comparison_seconds": round(time.perf_counter() - comparison_started, 4),
    }
    result["runtime_seconds"] = round(time.time() - started, 2)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify canonical window runtime policy and outside-window fallback."
    )
    parser.add_argument(
        "--matrix-workers",
        type=int,
        choices=range(1, 5),
        default=4,
        help="Maximum read-only connections for outside-window matrix (1 runs sequentially).",
    )
    parser.add_argument(
        "--mode",
        choices=["all", "canonical_window", "outside_regression"],
        default="all",
    )
    parser.add_argument(
        "--window-start",
        type=int,
        default=2021,
        help="Canonical window start year.",
    )
    parser.add_argument(
        "--window-end",
        type=int,
        default=2025,
        help="Canonical window end year.",
    )
    parser.add_argument(
        "--outside-mode",
        choices=["dual", "canonical_only"],
        default="dual",
        help="Mode for years outside canonical window when read mode is canonical_only.",
    )
    parser.add_argument(
        "--outside-years",
        default="2001-2009,2018-2020",
        help="Outside-window year ranges for dual-vs-canonical regression checks.",
    )
    parser.add_argument(
        "--teams",
        default=",".join(CANONICAL_TEAMS),
        help="Comma-separated canonical team codes.",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Optional output JSON file path.",
    )
    parser.add_argument(
        "--strict-canonical-window",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail when canonical window matrix has any miss/error.",
    )
    parser.add_argument(
        "--strict-legacy-residual",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail when legacy residual rows are greater than 0.",
    )
    parser.add_argument(
        "--strict-outside-regression",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Fail on outside-window regression miss/error diffs.",
    )
    return parser


@asynccontextmanager
async def _read_only_matrix_connection(database_url: str):
    async with await psycopg.AsyncConnection.connect(
        database_url, autocommit=True, cursor_factory=ProfiledAsyncCursor
    ) as conn:
        await conn.execute("SET default_transaction_read_only = on")
        yield conn


async def _async_main(args: argparse.Namespace) -> int:
    teams = [token.strip() for token in args.teams.split(",") if token.strip()]
    window_years = list(
        range(
            min(args.window_start, args.window_end),
            max(args.window_start, args.window_end) + 1,
        )
    )
    outside_years = parse_year_ranges(args.outside_years)

    database_url = _resolve_database_url()
    output: Dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "db_host": _dsn_host(database_url),
        "input": {
            "mode": args.mode,
            "window_start": args.window_start,
            "window_end": args.window_end,
            "outside_mode": args.outside_mode,
            "window_years": window_years,
            "outside_years": outside_years,
            "teams": teams,
            "matrix_workers": args.matrix_workers,
            "strict_canonical_window": args.strict_canonical_window,
            "strict_legacy_residual": args.strict_legacy_residual,
            "strict_outside_regression": args.strict_outside_regression,
        },
    }
    exit_code = 0

    try:
        async with await psycopg.AsyncConnection.connect(
            database_url,
            autocommit=True,
            cursor_factory=ProfiledAsyncCursor,
        ) as conn:
            # The fallback DSN may have write privileges. Keep report queries
            # read-only without holding a long-running transaction open.
            await conn.execute("SET default_transaction_read_only = on")
            if args.mode in {"all", "canonical_window"}:
                output["canonical_window"] = await run_canonical_window_smoke(
                    conn,
                    teams=teams,
                    years=window_years,
                    window_start=args.window_start,
                    window_end=args.window_end,
                    outside_mode=args.outside_mode,
                )

            if args.mode in {"all", "outside_regression"}:
                output["outside_regression"] = await run_outside_window_regression(
                    conn,
                    teams=teams,
                    years=outside_years,
                    window_start=args.window_start,
                    window_end=args.window_end,
                    outside_mode=args.outside_mode,
                    workers=args.matrix_workers,
                    connection_factory=lambda: _read_only_matrix_connection(
                        database_url
                    ),
                )
    except Exception as exc:
        output["fatal_error"] = type(exc).__name__
        exit_code = 1

    evaluations: Dict[str, object] = {}
    if args.mode in {"all", "canonical_window"}:
        canonical_eval = evaluate_canonical_window(
            output,
            strict_canonical_window=args.strict_canonical_window,
            strict_legacy_residual=args.strict_legacy_residual,
        )
        evaluations["canonical_window"] = canonical_eval
        if not canonical_eval["passed"]:
            exit_code = 1

    if args.mode in {"all", "outside_regression"}:
        outside_eval = evaluate_outside_regression(
            output,
            strict_outside_regression=args.strict_outside_regression,
        )
        evaluations["outside_regression"] = outside_eval
        if not outside_eval["passed"]:
            exit_code = 1

    output["evaluation"] = evaluations
    output = cast(Dict[str, object], _sanitize_report_errors(output))

    rendered = json.dumps(output, ensure_ascii=False, indent=2)
    print(rendered)

    if args.output:
        out_path = Path(args.output).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
        print(f"Wrote report: {out_path}")

    _append_github_step_summary(_build_step_summary(output))
    return exit_code


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
