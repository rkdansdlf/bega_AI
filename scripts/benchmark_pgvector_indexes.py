"""Compare pgvector indexes in a disposable, network-isolated PostgreSQL container.

Requires a locally cached pgvector/pgvector:pg16 image. Prints JSON to stdout.
The benchmark uses synthetic vectors and never reads a database URL.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from collections.abc import Iterator
from typing import Any
from uuid import uuid4

IMAGE = "pgvector/pgvector:pg16"

SETUP_SQL = """
CREATE EXTENSION vector;
SELECT setseed(0.42);
CREATE TABLE corpus AS
SELECT i AS id,
       ARRAY(SELECT (random() * 2 - 1 + i * 0)::real
             FROM generate_series(1, 1536))::vector(1536) AS embedding
FROM generate_series(1, 10000) AS i;
CREATE TABLE queries AS
SELECT i AS id,
       ARRAY(SELECT (random() * 2 - 1 + i * 0)::real
             FROM generate_series(1, 1536))::vector(1536) AS embedding
FROM generate_series(1, 20) AS i;
CREATE TABLE hnsw_corpus AS TABLE corpus;
CREATE TABLE ivf_corpus AS TABLE corpus;
ANALYZE corpus;
ANALYZE queries;
ANALYZE hnsw_corpus;
ANALYZE ivf_corpus;
"""

MEASURE_SQL = """
CREATE FUNCTION measure_index(tbl text, setting text, val text) RETURNS jsonb
LANGUAGE plpgsql AS $$
DECLARE
    q record;
    truth int[];
    hits int[];
    durations float8[] := '{}';
    recalls float8[] := '{}';
    started_at timestamptz;
    current_plan jsonb;
    first_plan jsonb;
    matched int;
BEGIN
    PERFORM set_config(setting, val, false);
    FOR q IN SELECT id, embedding FROM queries ORDER BY id LOOP
        SELECT array_agg(id) INTO truth FROM (
            SELECT id FROM corpus ORDER BY embedding <=> q.embedding LIMIT 10
        ) AS exact;
        started_at := clock_timestamp();
        EXECUTE format(
            'SELECT array_agg(id) FROM (SELECT id FROM %I
             ORDER BY embedding::halfvec(1536) <=> $1::halfvec(1536) LIMIT 10) s',
            tbl
        ) INTO hits USING q.embedding;
        durations := array_append(
            durations, extract(epoch FROM clock_timestamp() - started_at) * 1000
        );
        SELECT count(*) INTO matched FROM unnest(hits) AS h WHERE h = ANY(truth);
        recalls := array_append(recalls, matched / 10.0);
        IF q.id = 1 THEN
            EXECUTE format(
                'EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) SELECT id FROM %I
                 ORDER BY embedding::halfvec(1536) <=> $1::halfvec(1536) LIMIT 10',
                tbl
            ) INTO current_plan USING q.embedding;
            first_plan := current_plan;
        END IF;
    END LOOP;
    RETURN jsonb_build_object(
        'p50_ms', (SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY v)
                   FROM unnest(durations) v),
        'p95_ms', (SELECT percentile_cont(0.95) WITHIN GROUP (ORDER BY v)
                   FROM unnest(durations) v),
        'recall_at_10', (SELECT avg(v) FROM unnest(recalls) v),
        'plan', first_plan
    );
END $$;
"""


def _plan_nodes(node: dict[str, Any]) -> Iterator[dict[str, Any]]:
    yield node
    for child in node.get("Plans", []):
        yield from _plan_nodes(child)


def summarize_plan(plan: list[dict[str, Any]], index_name: str) -> dict[str, Any]:
    """Summarize an EXPLAIN JSON result and reject missing plan evidence."""
    if not plan or not isinstance(plan[0].get("Plan"), dict):
        raise ValueError("Missing EXPLAIN plan")
    root = plan[0]["Plan"]
    if not root.get("Node Type"):
        raise ValueError("Missing EXPLAIN node type")
    nodes = list(_plan_nodes(root))
    return {
        "plan_nodes": [node["Node Type"] for node in nodes],
        "index_used": any(node.get("Index Name") == index_name for node in nodes),
        "plan_execution_ms": plan[0].get("Execution Time"),
        "shared_hit_blocks": root.get("Shared Hit Blocks", 0),
        "shared_read_blocks": root.get("Shared Read Blocks", 0),
    }


def _docker(*args: str, source: str | None = None) -> str:
    result = subprocess.run(
        ["docker", *args],
        input=source,
        text=True,
        capture_output=True,
        timeout=600,
        check=True,
    )
    return result.stdout


def _sql(container: str, source: str) -> str:
    return _docker(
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
        source=source,
    )


def run_benchmark() -> dict[str, Any]:
    """Run only against a newly created container with no network or volumes."""
    container = f"codex-pgvector-bench-{uuid4().hex}"
    try:
        _docker(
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
            "POSTGRES_HOST_AUTH_METHOD=trust",
            IMAGE,
        )
        for _ in range(90):
            try:
                _docker(
                    "exec", container, "pg_isready", "-h", "127.0.0.1", "-U", "postgres"
                )
                break
            except subprocess.CalledProcessError:
                time.sleep(1)
        else:
            raise RuntimeError("PostgreSQL startup timed out")

        _sql(container, SETUP_SQL)
        for table, expected in (("corpus", 10000), ("queries", 20)):
            count = int(
                _sql(container, f"SELECT count(DISTINCT embedding::text) FROM {table};")
            )
            if count != expected:
                raise RuntimeError(
                    f"{table} contains {count} distinct vectors, expected {expected}"
                )

        builds = {}
        indexes = (
            (
                "hnsw",
                "CREATE INDEX bench_hnsw ON hnsw_corpus USING hnsw "
                "((embedding::halfvec(1536)) halfvec_cosine_ops) WITH (m=16, ef_construction=64);",
            ),
            (
                "ivfflat",
                "CREATE INDEX bench_ivf ON ivf_corpus USING ivfflat "
                "((embedding::halfvec(1536)) halfvec_cosine_ops) WITH (lists=100);",
            ),
        )
        for label, statement in indexes:
            started = time.monotonic()
            _sql(container, "SET maintenance_work_mem='128MB'; " + statement)
            builds[label] = round(time.monotonic() - started, 3)

        _sql(container, MEASURE_SQL)
        results = {}
        for table, setting, index, values in (
            ("hnsw_corpus", "hnsw.ef_search", "bench_hnsw", (40, 100, 200, 400, 800)),
            ("ivf_corpus", "ivfflat.probes", "bench_ivf", (1, 5, 10, 20, 50, 100)),
        ):
            for value in values:
                data = json.loads(
                    _sql(
                        container,
                        f"SELECT measure_index('{table}', '{setting}', '{value}');",
                    )
                )
                data.update(summarize_plan(data.pop("plan"), index))
                results[f"{setting}={value}"] = {
                    key: round(item, 4) if isinstance(item, float) else item
                    for key, item in data.items()
                }

        sizes = json.loads(
            _sql(
                container,
                "SELECT json_build_object('hnsw_bytes', pg_relation_size('bench_hnsw'), "
                "'ivfflat_bytes', pg_relation_size('bench_ivf'));",
            )
        )
        return {
            "postgres": "16",
            "rows": 10000,
            "dimensions": 1536,
            "queries": 20,
            "k": 10,
            "hnsw": {"m": 16, "ef_construction": 64},
            "ivfflat": {"lists": 100},
            "build_seconds": builds,
            "sizes": sizes,
            "results": results,
        }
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


def main() -> int:
    try:
        print(json.dumps(run_benchmark(), indent=2))
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"Benchmark failed ({type(exc).__name__})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
