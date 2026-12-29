"""Runtime metrics for Coach FAILED_LOCKED cache backlog."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
import os
import uuid

import pytest


def test_sql_error_code_trim_characters_match_python_strip():
    from app.coach.cache import COACH_ERROR_CODE_WHITESPACE

    assert set(COACH_ERROR_CODE_WHITESPACE) == {
        chr(code) for code in range(0x110000) if chr(code).isspace()
    }


AI_ROOT = Path(__file__).resolve().parents[1]


class _MetricChild:
    def __init__(
        self, parent: "_Metric", labels: tuple[tuple[str, str], ...] = ()
    ) -> None:
        self.parent = parent
        self.labels = labels

    def set(self, value: float) -> None:
        self.parent.values[self.labels] = float(value)

    def inc(self, amount: float = 1.0) -> None:
        self.parent.values[self.labels] = (
            self.parent.values.get(self.labels, 0.0) + amount
        )


class _Metric:
    def __init__(self, initial: float = 0.0) -> None:
        self.values: dict[tuple[tuple[str, str], ...], float] = {(): initial}

    def labels(self, **labels: str) -> _MetricChild:
        key = tuple(sorted((name, str(value)) for name, value in labels.items()))
        self.values.setdefault(key, 0.0)
        return _MetricChild(self, key)

    def set(self, value: float) -> None:
        self.values[()] = float(value)

    def inc(self, amount: float = 1.0) -> None:
        self.values[()] = self.values.get((), 0.0) + amount


class _FakeCursor:
    def __init__(self, rows: list[tuple[object, ...]]) -> None:
        self.rows = rows
        self.query = ""
        self.params: tuple[object, ...] = ()

    async def __aenter__(self) -> "_FakeCursor":
        return self

    async def __aexit__(self, *_args: object) -> None:
        return None

    async def execute(self, query: str, params: tuple[object, ...] = ()) -> None:
        self.query = query
        self.params = params

    def __aiter__(self) -> "_FakeCursor":
        self._rows = iter(self.rows)
        return self

    async def __anext__(self) -> tuple[object, ...]:
        try:
            return next(self._rows)
        except StopIteration:
            raise StopAsyncIteration from None


class _FakeConnection:
    def __init__(self, rows: list[tuple[object, ...]]) -> None:
        self.cursor_value = _FakeCursor(rows)

    @asynccontextmanager
    async def transaction(self):
        yield

    def cursor(self, *, name: str) -> _FakeCursor:
        assert name == "coach_failed_cache_metrics"
        return self.cursor_value


class _FakePool:
    def __init__(self, connection: _FakeConnection) -> None:
        self.connection_value = connection

    @asynccontextmanager
    async def connection(self):
        yield self.connection_value


def _install_metrics(monkeypatch, *, last_success: float = 0.0):
    from app.observability import metrics

    backlog = _Metric()
    success = _Metric()
    last_success_metric = _Metric(last_success)
    errors = _Metric()
    monkeypatch.setattr(metrics, "AI_COACH_FAILED_LOCKED_CACHE_ENTRIES", backlog)
    monkeypatch.setattr(metrics, "AI_COACH_FAILED_LOCKED_CACHE_POLL_SUCCESS", success)
    monkeypatch.setattr(
        metrics,
        "AI_COACH_FAILED_LOCKED_CACHE_POLL_LAST_SUCCESS_TIMESTAMP_SECONDS",
        last_success_metric,
    )
    monkeypatch.setattr(
        metrics, "AI_COACH_FAILED_LOCKED_CACHE_POLL_ERRORS_TOTAL", errors
    )
    return backlog, success, last_success_metric, errors


def test_failed_cache_metrics_have_a_partial_managed_runtime_index() -> None:
    index_name = "idx_coach_cache_failed_metrics"
    migration_name = "011_coach_failed_cache_metrics_index.sql"
    schema_sql = (AI_ROOT / "app/db/schema.sql").read_text(encoding="utf-8").lower()
    migration_sql = (
        (AI_ROOT / "app/db/migrations" / migration_name)
        .read_text(encoding="utf-8")
        .lower()
    )
    migration_runner = (AI_ROOT / "scripts/migrate_ai_runtime_schema.sh").read_text(
        encoding="utf-8"
    )

    for sql in (schema_sql, migration_sql):
        assert index_name in sql
        assert "on coach_analysis_cache" in sql
        assert "where status = 'failed'" in sql
    assert "create index concurrently if not exists" in migration_sql
    assert "pg_index" in migration_sql
    assert "indisvalid" in migration_sql
    assert "indisready" in migration_sql
    assert "pg_get_indexdef" in migration_sql
    assert "pg_get_expr" in migration_sql
    assert "raise exception" in migration_sql
    assert "drop index" not in migration_sql
    assert "\\gexec" not in migration_sql
    assert migration_name in migration_runner


@pytest.mark.asyncio
async def test_poll_counts_only_locked_rows_with_allowlisted_failure_labels(
    monkeypatch,
) -> None:
    from app import deps
    from app.coach.cache import COACH_ERROR_CODE_WHITESPACE
    from app.routers.coach import ALLOWED_COACH_CACHE_ERROR_CODES

    rows = [
        ("coach_llm_timeout", 1),
        ("non_retryable_internal_error", 1),
        ("unknown", 1),
    ]
    connection = _FakeConnection(rows)
    monkeypatch.setattr(deps, "get_connection_pool", lambda: _FakePool(connection))
    backlog, success, last_success, errors = _install_metrics(monkeypatch)

    await deps._poll_coach_failed_cache_metrics_once()

    samples = {
        dict(labels).get("failure_reason"): value
        for labels, value in backlog.values.items()
        if labels
    }
    assert samples["coach_llm_timeout"] == 1
    assert samples["non_retryable_internal_error"] == 1
    assert samples["unknown"] == 1
    assert samples["empty_response"] == 0
    assert samples["stream_cancelled"] == 0
    assert set(samples) == ALLOWED_COACH_CACHE_ERROR_CODES | {"unknown"}
    assert success.values[()] == 1
    assert last_success.values[()] > 0
    assert errors.values[()] == 0

    normalized_sql = " ".join(connection.cursor_value.query.split()).lower()
    assert "count(*)" in normalized_sql
    assert "where status = 'failed'" in normalized_sql
    assert "attempt_count >= %s" in normalized_sql
    assert "group by 1" in normalized_sql
    assert connection.cursor_value.params[0] == COACH_ERROR_CODE_WHITESPACE
    assert set(connection.cursor_value.params[1]) == ALLOWED_COACH_CACHE_ERROR_CODES
    assert all(
        field not in normalized_sql
        for field in ("cache_key", "team_id", "year", "question")
    )


@pytest.mark.asyncio
async def test_poll_failure_marks_unavailable_and_preserves_last_snapshot(
    monkeypatch,
) -> None:
    from app import deps

    class BrokenPool:
        @asynccontextmanager
        async def connection(self):
            raise RuntimeError("database unavailable")
            yield

    monkeypatch.setattr(deps, "get_connection_pool", lambda: BrokenPool())
    backlog, success, last_success, errors = _install_metrics(
        monkeypatch, last_success=123.0
    )
    backlog.labels(failure_reason="coach_llm_timeout").set(4)

    await deps._poll_coach_failed_cache_metrics_once()

    assert success.values[()] == 0
    assert last_success.values[()] == 123.0
    assert backlog.values[(("failure_reason", "coach_llm_timeout"),)] == 4
    assert errors.values[()] == 1


@pytest.mark.asyncio
async def test_failed_cache_metrics_loop_polls_every_minute(monkeypatch) -> None:
    from app import deps

    polls = 0
    sleeps: list[float] = []

    async def poll_once() -> None:
        nonlocal polls
        polls += 1

    async def cancel_after_first_poll(seconds: float) -> None:
        sleeps.append(seconds)
        raise asyncio.CancelledError

    monkeypatch.setattr(deps, "_poll_coach_failed_cache_metrics_once", poll_once)
    monkeypatch.setattr(deps.asyncio, "sleep", cancel_after_first_poll)

    with pytest.raises(asyncio.CancelledError):
        await deps._coach_failed_cache_metrics_loop()

    assert polls == 1
    assert sleeps == [60]


@pytest.mark.asyncio
@pytest.mark.skipif(
    not os.getenv("TEST_PGVECTOR_URL"),
    reason="TEST_PGVECTOR_URL must point to a disposable PostgreSQL database",
)
async def test_poll_uses_psycopg_server_cursor_with_autocommit(monkeypatch) -> None:
    from psycopg_pool import AsyncConnectionPool

    from app import deps

    schema_name = f"coach_metrics_{uuid.uuid4().hex[:12]}"
    pool = AsyncConnectionPool(
        conninfo=os.environ["TEST_PGVECTOR_URL"],
        min_size=1,
        max_size=1,
        open=False,
        kwargs={"autocommit": True},
    )
    backlog, success, _last_success, _errors = _install_metrics(monkeypatch)
    monkeypatch.setattr(deps, "get_connection_pool", lambda: pool)
    await pool.open()
    try:
        async with pool.connection() as conn:
            await conn.execute(f'CREATE SCHEMA "{schema_name}"')
            await conn.execute(f'SET search_path TO "{schema_name}"')
            await conn.execute("""
                CREATE TABLE coach_analysis_cache (
                    status text NOT NULL,
                    error_code text,
                    attempt_count integer,
                    updated_at timestamptz
                )
                """)
            await conn.execute("""
                INSERT INTO coach_analysis_cache
                    (status, error_code, attempt_count, updated_at)
                VALUES
                    ('FAILED', 'non_retryable_internal_error', 1, now()),
                    ('FAILED', 'coach_llm_timeout', 3, now()),
                    ('FAILED', 'coach_llm_timeout', 2, now() - interval '90 seconds'),
                    ('FAILED', 'stream_cancelled', 3, now()),
                    ('FAILED', 'unknown_raw_error', 1, now())
                """)
            await conn.execute(
                "INSERT INTO coach_analysis_cache VALUES (%s, %s, %s, now()), (%s, %s, %s, now())",
                (
                    "FAILED",
                    "\tstream_cancelled\n",
                    3,
                    "FAILED",
                    "\tcoach_llm_timeout\n",
                    3,
                ),
            )
            await conn.execute(
                "INSERT INTO coach_analysis_cache VALUES (%s, %s, %s, now()), (%s, %s, %s, now())",
                (
                    "FAILED",
                    "\u00a0STREAM_CANCELLED\u3000",
                    3,
                    "FAILED",
                    "\u00a0COACH_LLM_TIMEOUT\u3000",
                    3,
                ),
            )

        await deps._poll_coach_failed_cache_metrics_once()

        assert (
            backlog.values[(("failure_reason", "non_retryable_internal_error"),)] == 1
        )
        assert backlog.values[(("failure_reason", "coach_llm_timeout"),)] == 3
        assert backlog.values[(("failure_reason", "unknown"),)] == 1
        assert success.values[()] == 1
    finally:
        async with pool.connection() as conn:
            await conn.execute("SET search_path TO public")
            await conn.execute(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE')
        await pool.close()
