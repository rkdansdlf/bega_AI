"""Compare the Guard CLI against the existing disposable PostgreSQL fixture."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit


def validate_disposable_url(url: str) -> str:
    try:
        parsed = urlsplit(url)
        valid = (
            parsed.scheme in {"postgres", "postgresql"}
            and parsed.hostname in {"127.0.0.1", "localhost", "::1"}
            and parsed.port is not None
            and parsed.port > 0
            and parsed.path == "/guardtest"
            and not parsed.query
            and not parsed.fragment
        )
    except ValueError:
        valid = False
    if not valid:
        raise ValueError(
            "A loopback PostgreSQL guardtest URL with an explicit port is required"
        )
    return url


def stable_result(report: dict) -> dict:
    return {
        key: value
        for key, value in report["outside_regression"].items()
        if key not in {"runtime_seconds", "profile"}
    }


async def benchmark(url: str) -> dict:
    validate_disposable_url(url)
    for key in tuple(os.environ):
        if key.startswith("PG"):
            del os.environ[key]
    os.environ["BEGA_EXPLICIT_ENV_ONLY"] = "1"
    os.environ["TEST_PGVECTOR_URL"] = url
    from test_canonical_matrix_payloads_pg import matrix_connections

    root = Path(__file__).resolve().parents[1]
    fixture = matrix_connections.__wrapped__()
    try:
        connection = await anext(fixture)
        async with connection() as conn:
            cursor = await conn.execute("SELECT current_schema()")
            schema = (await cursor.fetchone())[0]
        if not re.fullmatch(r"test_matrix_[a-f0-9]{32}", schema):
            raise RuntimeError("Unexpected fixture schema")
        env = {key: os.environ[key] for key in ("PATH", "HOME") if key in os.environ}
        env.update(
            PGOPTIONS=f"-c search_path={schema}",
            BEGA_EXPLICIT_ENV_ONLY="1",
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONPATH=str(root),
            CANONICAL_GUARD_DB_URL_RO=url,
        )
        runs = []
        reference = None
        with tempfile.TemporaryDirectory(prefix="guard-cli-") as directory:
            for workers in (1, 4, 4, 1, 1, 4):
                output = Path(directory) / "report.json"
                command = [
                    sys.executable,
                    str(root / "scripts/verify_canonical_transition.py"),
                    "--mode",
                    "outside_regression",
                    "--matrix-workers",
                    str(workers),
                    "--outside-years",
                    "2022",
                    "--window-start",
                    "2023",
                    "--window-end",
                    "2025",
                    "--teams",
                    "SSG,KT,LG,NC",
                    "--no-strict-outside-regression",
                    "--output",
                    str(output),
                ]
                started = time.perf_counter()
                result = await asyncio.to_thread(
                    subprocess.run,
                    command,
                    cwd=root,
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=120,
                )
                elapsed = time.perf_counter() - started
                if result.returncode:
                    raise RuntimeError(
                        f"Guard CLI exited with code {result.returncode}"
                    )
                report = json.loads(output.read_text(encoding="utf-8"))
                stable = stable_result(report)
                if reference is None:
                    reference = stable
                elif stable != reference:
                    raise RuntimeError("Guard results differ between runs")
                outside = report["outside_regression"]
                runs.append(
                    {
                        "workers": workers,
                        "wall_seconds": round(elapsed, 4),
                        "report_seconds": outside["runtime_seconds"],
                        "profile": outside["profile"],
                    }
                )
        return {
            "identical": True,
            "fixture": "test_canonical_matrix_payloads_pg.py",
            "cases_per_phase": reference["total_cases"],
            "runs": runs,
            "wall_median_seconds": {
                str(w): round(
                    statistics.median(
                        r["wall_seconds"] for r in runs if r["workers"] == w
                    ),
                    4,
                )
                for w in (1, 4)
            },
        }
    finally:
        await fixture.aclose()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        url = validate_disposable_url(os.environ.get("TEST_PGVECTOR_URL", ""))
        result = asyncio.run(benchmark(url))
    except Exception as exc:
        print(
            f"Benchmark failed ({type(exc).__name__}); check the disposable DB configuration.",
            file=sys.stderr,
        )
        return 1
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
