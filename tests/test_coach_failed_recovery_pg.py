"""Exercise the existing recovery loop against a session-local PostgreSQL table."""

from contextlib import asynccontextmanager
import os
from types import SimpleNamespace

import pytest

psycopg = pytest.importorskip("psycopg")

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(
        not os.getenv("TEST_PGVECTOR_URL"),
        reason="TEST_PGVECTOR_URL must point to a disposable PostgreSQL database",
    ),
]


async def test_recovery_only_releases_old_retryable_failures_up_to_limit(monkeypatch):
    from app import deps
    from app.routers.coach import COACH_CACHE_MAX_RETRYABLE_ATTEMPTS

    class StopLoop(Exception):
        pass

    async with await psycopg.AsyncConnection.connect(
        os.environ["TEST_PGVECTOR_URL"], autocommit=True
    ) as conn:
        await conn.execute("""
            CREATE TEMP TABLE coach_analysis_cache (
                cache_key text PRIMARY KEY, status text NOT NULL, error_code text,
                attempt_count integer NOT NULL, updated_at timestamptz NOT NULL
            )
            """)
        await conn.execute("SET search_path TO pg_temp")
        cursor = await conn.execute(
            "SELECT 'coach_analysis_cache'::regclass = 'pg_temp.coach_analysis_cache'::regclass"
        )
        assert (await cursor.fetchone()) == (True,)
        await conn.execute(
            """
            INSERT INTO coach_analysis_cache VALUES
              ('cancelled', 'FAILED', 'stream_cancelled', %s, now() - interval '5 hours'),
              ('normalized', 'FAILED', E'\tCOACH_LLM_TIMEOUT\n', %s, now() - interval '4 hours'),
              ('oldest', 'FAILED', 'coach_llm_timeout', %s, now() - interval '3 hours'),
              ('old', 'FAILED', 'coach_llm_timeout', %s, now() - interval '2 hours'),
              ('recent', 'FAILED', 'coach_llm_timeout', %s, now()),
              ('retry_wait', 'FAILED', 'coach_llm_timeout', 1, now() - interval '2 hours'),
              ('permanent', 'FAILED', 'non_retryable_internal_error', %s, now() - interval '2 hours'),
              ('pending', 'PENDING', 'coach_llm_timeout', %s, now() - interval '2 hours'),
              ('completed', 'COMPLETED', 'coach_llm_timeout', %s, now() - interval '2 hours')
            """,
            (COACH_CACHE_MAX_RETRYABLE_ATTEMPTS,) * 8,
        )
        await conn.execute(
            "INSERT INTO coach_analysis_cache VALUES "
            "(%s, 'FAILED', %s, %s, now() - interval '6 hours'), "
            "(%s, 'FAILED', %s, %s, now() - interval '7 hours')",
            (
                "unicode_normalized",
                "\u00a0COACH_LLM_TIMEOUT\u3000",
                COACH_CACHE_MAX_RETRYABLE_ATTEMPTS,
                "unicode_cancelled",
                "\u00a0STREAM_CANCELLED\u3000",
                COACH_CACHE_MAX_RETRYABLE_ATTEMPTS,
            ),
        )

        class Pool:
            @asynccontextmanager
            async def connection(self):
                yield conn

        async def run_one_cycle(_seconds):
            nonlocal sleeps
            sleeps += 1
            if sleeps > 1:
                raise StopLoop

        sleeps = 0
        settings = SimpleNamespace(
            coach_failed_recovery_interval_seconds=60,
            coach_failed_recovery_cooldown_seconds=3600,
            coach_failed_recovery_max_rows_per_cycle=2,
        )
        monkeypatch.setattr(deps, "get_settings", lambda: settings)
        monkeypatch.setattr(deps, "get_connection_pool", lambda: Pool())
        monkeypatch.setattr(deps, "asyncio", SimpleNamespace(sleep=run_one_cycle))
        with pytest.raises(StopLoop):
            await deps._coach_failed_cache_recovery_loop()

        cursor = await conn.execute("SELECT cache_key FROM coach_analysis_cache")
        remaining = {row[0] for row in await cursor.fetchall()}
        assert remaining == {
            "cancelled",
            "unicode_cancelled",
            "oldest",
            "old",
            "recent",
            "retry_wait",
            "permanent",
            "pending",
            "completed",
        }
