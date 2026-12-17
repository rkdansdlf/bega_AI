"""Rehearse AI PostgreSQL backup and restore in an isolated disposable container."""

from __future__ import annotations

import json
import os
from pathlib import Path
import secrets
import subprocess
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "pgvector/pgvector:pg16"
MIGRATIONS = (
    "001_ai_runtime_cache.sql",
    "003_ai_ingest_orchestration.sql",
    "004_ai_ingest_checkpoints.sql",
    "005_rag_runtime_compatibility.sql",
    "006_chat_cache_provenance.sql",
    "007_rag_embedding_generations.sql",
    "008_rag_answer_feedback.sql",
    "009_rag_chunk_embeddings.sql",
    "010_rag_chunks_index_status.sql",
    "011_coach_failed_cache_metrics_index.sql",
)
CHECK_SQL = """
SELECT json_build_object(
    'chunks', (SELECT count(*) FROM rag_chunks WHERE source_table = 'restore_rehearsal'),
    'vector_dimensions', (SELECT vector_dims(embedding) FROM rag_chunks WHERE source_table = 'restore_rehearsal'),
    'coach_rows', (SELECT count(*) FROM coach_analysis_cache WHERE cache_key = 'restore-rehearsal'),
    'tables', (SELECT count(*) FROM pg_tables WHERE schemaname = 'public'),
    'invalid_indexes', (SELECT count(*) FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid
        JOIN pg_namespace n ON n.oid = c.relnamespace WHERE n.nspname = 'public' AND NOT i.indisvalid),
    'vector_extension', (SELECT extversion FROM pg_extension WHERE extname = 'vector')
);
"""


def _run(
    args: list[str], *, stage: str, **kwargs: object
) -> subprocess.CompletedProcess:
    result = subprocess.run(args, stderr=subprocess.PIPE, check=False, **kwargs)
    if result.returncode:
        raise RuntimeError(f"{stage} failed (exit {result.returncode})")
    return result


def main() -> int:
    name = f"kbo-ai-restore-rehearsal-{uuid.uuid4().hex}"
    environment = {**os.environ, "POSTGRES_PASSWORD": secrets.token_hex(24)}
    started = False
    try:
        _run(
            [
                "docker",
                "run",
                "-d",
                "--rm",
                "--pull=never",
                "--network",
                "none",
                "--tmpfs",
                "/var/lib/postgresql/data",
                "--name",
                name,
                "-e",
                "POSTGRES_PASSWORD",
                IMAGE,
            ],
            stage="isolated container startup",
            env=environment,
            stdout=subprocess.PIPE,
        )
        started = True
        for _ in range(60):
            ready = subprocess.run(
                [
                    "docker",
                    "exec",
                    name,
                    "pg_isready",
                    "-h",
                    "127.0.0.1",
                    "-U",
                    "postgres",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            if ready.returncode == 0:
                break
            time.sleep(1)
        else:
            raise RuntimeError("isolated PostgreSQL readiness timed out")

        def psql(sql: bytes, database: str) -> bytes:
            return _run(
                [
                    "docker",
                    "exec",
                    "-i",
                    name,
                    "psql",
                    "-U",
                    "postgres",
                    "-d",
                    database,
                    "-v",
                    "ON_ERROR_STOP=1",
                    "-qAt",
                ],
                stage="isolated SQL",
                input=sql,
                stdout=subprocess.PIPE,
            ).stdout

        psql((ROOT / "app/db/schema.sql").read_bytes(), "postgres")
        for migration in MIGRATIONS:
            psql((ROOT / "app/db/migrations" / migration).read_bytes(), "postgres")
        psql(
            b"""
            INSERT INTO rag_chunks (source_table, source_row_id, content, embedding)
            VALUES ('restore_rehearsal', 'test-1', 'synthetic restore fixture',
                    array_fill(0.01::real, ARRAY[1536])::vector);
            INSERT INTO coach_analysis_cache
                (cache_key, team_id, year, prompt_version, model_name, status)
            VALUES ('restore-rehearsal', 'TEST', 2000, 'test', 'test', 'FAILED');
        """,
            "postgres",
        )
        source = json.loads(psql(CHECK_SQL.encode(), "postgres"))
        with tempfile.TemporaryFile() as archive:
            _run(
                [
                    "docker",
                    "exec",
                    name,
                    "pg_dump",
                    "-U",
                    "postgres",
                    "-Fc",
                    "postgres",
                ],
                stage="backup",
                stdout=archive,
            )
            archive.seek(0)
            _run(
                ["docker", "exec", name, "createdb", "-U", "postgres", "restored"],
                stage="empty restore target creation",
                stdout=subprocess.DEVNULL,
            )
            _run(
                [
                    "docker",
                    "exec",
                    "-i",
                    name,
                    "pg_restore",
                    "-U",
                    "postgres",
                    "-d",
                    "restored",
                    "--exit-on-error",
                    "--no-owner",
                    "--no-privileges",
                ],
                stage="restore",
                stdin=archive,
                stdout=subprocess.DEVNULL,
            )
        restored = json.loads(psql(CHECK_SQL.encode(), "restored"))
        if (
            source != restored
            or source["chunks"] != 1
            or source["vector_dimensions"] != 1536
            or source["coach_rows"] != 1
            or source["invalid_indexes"] != 0
            or not source["vector_extension"]
        ):
            raise RuntimeError("restored schema or fixture verification failed")
        print(json.dumps({"result": "PASS", "verified": restored}))
        return 0
    finally:
        if started:
            subprocess.run(
                ["docker", "stop", name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )


if __name__ == "__main__":
    raise SystemExit(main())
