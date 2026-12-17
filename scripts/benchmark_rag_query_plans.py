"""Measure the real PostgreSQL RAG retrieval path in isolated Docker containers.

Uses cached images only. Both containers share a network namespace with no
external network. The database is temporary and no database URL is accepted.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import random
import secrets
import subprocess
import sys
import time
from typing import Any
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
PG_IMAGE = "pgvector/pgvector:pg16"
AI_IMAGE = "kbo-platform-local-ai-chatbot:latest"
DEFAULT_ROWS = 10000
QUERY_COUNT = 8
DIM = 1536


def parse_rows(value: str | int) -> int:
    """Bound synthetic dataset size to avoid accidental resource exhaustion."""
    rows = int(value)
    if not 1000 <= rows <= 100000:
        raise ValueError("rows must be between 1000 and 100000")
    return rows


def compare_ids(exact: list[int], approximate: list[int]) -> float | None:
    """Return overlap against the exact result set, including short results."""
    return len(set(exact) & set(approximate)) / len(set(exact)) if exact else None


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def summarize_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize end-to-end retrieval time and overlap without hiding empty rows."""
    if not samples:
        raise ValueError("No query samples")
    durations = [float(sample["duration_ms"]) for sample in samples]
    recalls = [sample["recall"] for sample in samples if sample["recall"] is not None]
    return {
        "queries": len(samples),
        "p50_ms": round(_percentile(durations, 0.50), 4),
        "p95_ms": round(_percentile(durations, 0.95), 4),
        "mean_recall": round(sum(recalls) / len(recalls), 4) if recalls else None,
        "empty_results": sum(sample["returned"] == 0 for sample in samples),
        "short_results": sum(sample["returned"] < 10 for sample in samples),
        "exact_empty": len(samples) - len(recalls),
    }


def _run(
    args: list[str], *, env: dict[str, str] | None = None, source: str | None = None
) -> str:
    return subprocess.run(
        args,
        input=source,
        env=env,
        text=True,
        capture_output=True,
        check=True,
        timeout=900,
    ).stdout


def _sql(container: str, source: str) -> str:
    return _run(
        [
            "docker",
            "exec",
            "-i",
            container,
            "psql",
            "-X",
            "-qAt",
            "-U",
            "postgres",
            "-v",
            "ON_ERROR_STOP=1",
        ],
        source=source,
    )


def run_isolated(rows: int) -> dict[str, Any]:
    """Create a disposable database and run the application in its namespace."""
    container = f"codex-rag-plans-{uuid4().hex}"
    password = secrets.token_urlsafe(32)
    env = {**os.environ, "POSTGRES_PASSWORD": password, "BENCH_PASSWORD": password}
    try:
        _run(
            [
                "docker",
                "run",
                "-d",
                "--pull=never",
                "--rm",
                "--network",
                "none",
                "--tmpfs",
                "/var/lib/postgresql/data",
                "--name",
                container,
                "-e",
                "POSTGRES_PASSWORD",
                PG_IMAGE,
            ],
            env=env,
        )
        for _ in range(90):
            try:
                _run(
                    [
                        "docker",
                        "exec",
                        container,
                        "pg_isready",
                        "-h",
                        "127.0.0.1",
                        "-U",
                        "postgres",
                    ]
                )
                break
            except subprocess.CalledProcessError:
                time.sleep(1)
        else:
            raise RuntimeError("PostgreSQL startup timed out")
        for path in (
            "app/db/schema.sql",
            "app/db/migrations/007_rag_embedding_generations.sql",
            "app/db/migrations/009_rag_chunk_embeddings.sql",
        ):
            _sql(container, (ROOT / path).read_text(encoding="utf-8"))
        output = _run(
            [
                "docker",
                "run",
                "--rm",
                "--pull=never",
                "--network",
                f"container:{container}",
                "--read-only",
                "--tmpfs",
                "/tmp",
                "--mount",
                f"type=bind,src={ROOT / 'app'},dst=/work/app,readonly",
                "--mount",
                f"type=bind,src={Path(__file__).resolve()},dst=/work/benchmark.py,readonly",
                "-e",
                "BENCH_PASSWORD",
                "-e",
                f"BENCH_ROWS={parse_rows(rows)}",
                "-e",
                "BEGA_EXPLICIT_ENV_ONLY=true",
                "-e",
                "BEGA_SKIP_APP_INIT=1",
                "-e",
                "PYTHONDONTWRITEBYTECODE=1",
                "-e",
                "PYTHONPATH=/work",
                "--entrypoint",
                "python",
                AI_IMAGE,
                "/work/benchmark.py",
                "--worker",
            ],
            env=env,
        )
        return json.loads(output)
    finally:
        try:
            subprocess.run(
                ["docker", "stop", container],
                capture_output=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            print(f"Check for remaining container {container}", file=sys.stderr)


def _plan_summary(plan: list[dict[str, Any]]) -> dict[str, Any]:
    root = plan[0]["Plan"]

    def walk(node: dict[str, Any]) -> list[dict[str, Any]]:
        return [node, *(child for sub in node.get("Plans", []) for child in walk(sub))]

    nodes = walk(root)
    return {
        "nodes": [node["Node Type"] for node in nodes],
        "indexes": sorted(
            {node["Index Name"] for node in nodes if "Index Name" in node}
        ),
        "execution_ms": plan[0]["Execution Time"],
        "shared_hit_blocks": root.get("Shared Hit Blocks", 0),
        "shared_read_blocks": root.get("Shared Read Blocks", 0),
    }


async def worker() -> dict[str, Any]:
    """Execute real retrieval SQL only inside the isolated worker container."""
    if not Path("/.dockerenv").exists() or not os.getenv("BENCH_PASSWORD"):
        raise RuntimeError(
            "Worker requires the isolated container and temporary password"
        )
    row_count = parse_rows(os.environ.get("BENCH_ROWS", DEFAULT_ROWS))

    import psycopg
    from app.config import Settings
    from app.core import embedding_generations as generations
    from app.core import retrieval
    from app.core.rag_storage import content_hash

    class RecordingCursor(psycopg.AsyncCursor):
        last_query: tuple[str, Any] | None = None

        async def execute(self, query: Any, params: Any = None, **kwargs: Any) -> Any:
            if (
                isinstance(query, str)
                and "FROM rag_chunk_embeddings e JOIN rag_chunks r" in query
            ):
                if not query.lstrip().startswith("EXPLAIN"):
                    type(self).last_query = (query, params)
            return await super().execute(query, params, **kwargs)

    settings = Settings(
        _env_file=None,
        rag_embedding_store="generations",
        rag_generation_cache_ttl_s=0,
        retrieval_statement_timeout_ms=60000,
    )
    async with await psycopg.AsyncConnection.connect(
        host="127.0.0.1",
        dbname="postgres",
        user="postgres",
        password=os.environ["BENCH_PASSWORD"],
        autocommit=True,
        cursor_factory=RecordingCursor,
        prepare_threshold=None,
    ) as conn:
        await conn.execute("SELECT setseed(0.42)")
        await conn.execute(
            "INSERT INTO rag_embedding_generations "
            "(generation_id, embedding_model, embedding_dim, embedding_version, status) "
            "VALUES ('bench_a', 'synthetic', %s, 1, 'ACTIVE'), ('bench_b', 'synthetic_b', %s, 1, 'RETIRED')",
            (DIM, DIM),
        )
        hashes = [
            content_hash("benchmark token alpha"),
            content_hash("benchmark token beta"),
        ]
        await conn.execute(
            """INSERT INTO rag_chunks
               (season_year, team_id, player_id, source_table, source_row_id, content,
                content_hash, index_status)
               SELECT 2000 + (i / 5) %% 4, 'T' || (i %% 5), 'P' || ((i / 20) %% 10),
                      'bench_text', i::text,
                      CASE WHEN i %% 2 = 0 THEN 'benchmark token alpha' ELSE 'benchmark token beta' END,
                      CASE WHEN i %% 2 = 0 THEN %s ELSE %s END,
                      CASE WHEN i %% 23 = 0 THEN 'STALE' ELSE 'ACTIVE' END
               FROM generate_series(1, %s) i""",
            (hashes[0], hashes[1], row_count),
        )
        await conn.execute(
            """INSERT INTO rag_chunk_embeddings (generation_id, chunk_id, embedding, content_hash)
               SELECT 'bench_a', r.id,
                      ARRAY(SELECT (random() * 2 - 1 + r.id * 0)::real
                            FROM generate_series(1, %s))::vector,
                      CASE WHEN r.id %% 19 = 0 THEN 'stale' ELSE r.content_hash END
               FROM rag_chunks r""",
            (DIM,),
        )
        await conn.execute(
            """INSERT INTO rag_chunk_embeddings (generation_id, chunk_id, embedding, content_hash)
               SELECT 'bench_b', chunk_id, embedding, content_hash
               FROM rag_chunk_embeddings WHERE generation_id = 'bench_a' AND chunk_id % 10 = 0"""
        )
        cur = await conn.execute(
            "SELECT count(DISTINCT md5(embedding::text)) FROM rag_chunk_embeddings "
            "WHERE generation_id = 'bench_a'"
        )
        if (await cur.fetchone())[0] != row_count:
            raise RuntimeError("Synthetic embeddings are not distinct")
        await generations.build_generation_index(conn, "bench_a")
        await conn.execute("ANALYZE rag_chunks")
        await conn.execute("ANALYZE rag_chunk_embeddings")

        rng = random.Random(42)
        vectors = [[rng.uniform(-1, 1) for _ in range(DIM)] for _ in range(QUERY_COUNT)]
        cases = {
            "unfiltered": ({}, None),
            "season_team": ({"season_year": 2001, "team_id": "T2"}, None),
            "entity_filtered": (
                {
                    "season_year": 2001,
                    "team_id": "T2",
                    "player_id": "P3",
                    "source_table": "bench_text",
                },
                None,
            ),
            "hybrid_filtered": ({"season_year": 2001, "team_id": "T2"}, "alpha"),
        }
        results = {}
        for name, (filters, keyword) in cases.items():
            exact_ids = []
            for vector in vectors:
                async with conn.transaction():
                    await conn.execute("SET LOCAL enable_indexscan = off")
                    await conn.execute("SET LOCAL enable_bitmapscan = off")
                    rows = await retrieval.similarity_search(
                        conn,
                        vector,
                        limit=10,
                        filters=filters,
                        keyword=keyword,
                        settings=settings,
                    )
                    exact_ids.append([row["id"] for row in rows])
            for planner in ("default", "sort_disabled", "sort_disabled_iterative"):
                for ef in (
                    (100,) if planner == "sort_disabled_iterative" else (40, 100, 400)
                ):
                    current = settings.model_copy(
                        update={"retrieval_hnsw_ef_search": ef}
                    )
                    samples = []
                    plan_summary = None
                    for vector, exact in zip(vectors, exact_ids):
                        RecordingCursor.last_query = None
                        async with conn.transaction():
                            if planner != "default":
                                # Diagnostic only. Never apply this setting to production.
                                await conn.execute("SET LOCAL enable_sort = off")
                            if planner == "sort_disabled_iterative":
                                await conn.execute(
                                    "SET LOCAL hnsw.iterative_scan = strict_order"
                                )
                                await conn.execute(
                                    "SET LOCAL hnsw.max_scan_tuples = 20000"
                                )
                            started = time.perf_counter()
                            rows = await retrieval.similarity_search(
                                conn,
                                vector,
                                limit=10,
                                filters=filters,
                                keyword=keyword,
                                settings=current,
                            )
                            elapsed = (time.perf_counter() - started) * 1000
                            if RecordingCursor.last_query is None:
                                raise RuntimeError("RAG SQL was not captured")
                            if plan_summary is None:
                                query, params = RecordingCursor.last_query
                                cur = await conn.execute(
                                    "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + query,
                                    params,
                                )
                                plan_summary = _plan_summary((await cur.fetchone())[0])
                        samples.append(
                            {
                                "duration_ms": elapsed,
                                "returned": len(rows),
                                "recall": compare_ids(
                                    exact, [row["id"] for row in rows]
                                ),
                            }
                        )
                    results[f"{name}/{planner}/ef_search={ef}"] = {
                        **summarize_samples(samples),
                        "first_plan": plan_summary,
                    }
        cur = await conn.execute(
            "SELECT current_setting('server_version'), extversion "
            "FROM pg_extension WHERE extname = 'vector'"
        )
        postgres_version, vector_version = await cur.fetchone()
        return {
            "postgres_version": postgres_version,
            "pgvector_version": vector_version,
            "rows": row_count,
            "dimensions": DIM,
            "queries_per_case": QUERY_COUNT,
            "results": results,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=parse_rows, default=DEFAULT_ROWS)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        result = asyncio.run(worker()) if args.worker else run_isolated(args.rows)
        print(json.dumps(result, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"RAG benchmark failed ({type(exc).__name__})", file=sys.stderr)
        if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
            print(exc.stderr[-2000:], file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
