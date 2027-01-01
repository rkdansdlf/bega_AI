from __future__ import annotations

import asyncio
from datetime import UTC, datetime
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID

import psycopg
from psycopg_pool import PoolTimeout
import pytest
from fastapi import HTTPException

from app import deps
from app.core.background_tasks import spawn_background_task


class _PoolTimeoutPool:
    def get_stats(self):
        return {"requests_waiting": 3, "pool_available": 0}

    def connection(self):
        class _Ctx:
            async def __aenter__(self_inner):
                raise PoolTimeout("timed out waiting for pool")

            async def __aexit__(self_inner, exc_type, exc, tb):
                return False

        return _Ctx()


class _OperationalErrorPool:
    def get_stats(self):
        return {"requests_waiting": 2, "pool_available": 1}

    def connection(self):
        class _Ctx:
            async def __aenter__(self_inner):
                raise psycopg.OperationalError("could not connect")

            async def __aexit__(self_inner, exc_type, exc, tb):
                return False

        return _Ctx()


def test_snapshot_connection_pool_stats_includes_configured_limits() -> None:
    snapshot = deps._snapshot_connection_pool_stats(_PoolTimeoutPool())

    assert snapshot["min_size"] == deps.DB_POOL_MIN_SIZE
    assert snapshot["max_size"] == deps.DB_POOL_MAX_SIZE
    assert snapshot["pool_available"] is True
    assert snapshot["stats"]["requests_waiting"] == 3


def test_get_connection_pool_checks_connection_before_borrow(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class _FakeConnectionPool:
        check_connection = object()

        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(deps, "_connection_pool", None)
    monkeypatch.setattr(
        deps,
        "get_settings",
        lambda: type("_Settings", (), {"database_url": "postgresql://example/db"})(),
    )
    monkeypatch.setattr(deps, "AsyncConnectionPool", _FakeConnectionPool)

    pool = deps.get_connection_pool()

    assert isinstance(pool, _FakeConnectionPool)
    assert captured["check"] is _FakeConnectionPool.check_connection
    monkeypatch.setattr(deps, "_connection_pool", None)


def test_general_and_ingest_pools_are_distinct_and_bounded(monkeypatch) -> None:
    captured = []

    class _FakeConnectionPool:
        check_connection = object()

        def __init__(self, **kwargs):
            captured.append(kwargs)

    monkeypatch.setattr(deps, "_connection_pool", None)
    monkeypatch.setattr(deps, "_ingest_connection_pool", None, raising=False)
    monkeypatch.setattr(
        deps,
        "get_settings",
        lambda: SimpleNamespace(database_url="postgresql://example/db"),
    )
    monkeypatch.setattr(deps, "AsyncConnectionPool", _FakeConnectionPool)

    general_pool = deps.get_connection_pool()
    ingest_pool = deps.get_ingest_connection_pool()

    assert general_pool is not ingest_pool
    assert captured[0]["min_size"] == 1
    assert captured[0]["max_size"] == 16
    assert captured[1]["min_size"] == 1
    assert captured[1]["max_size"] == 2


def test_vector_index_readiness_rejects_invalid_concurrent_index() -> None:
    report = deps._vector_index_readiness(
        (
            False,
            True,
            "hnsw",
            "public",
            "rag_chunks",
            "CREATE INDEX idx ON public.rag_chunks USING hnsw "
            "((embedding::halfvec(1536)) halfvec_cosine_ops)",
        ),
        expected_index="idx_rag_chunks_embedding_halfvec_hnsw",
        quantization="halfvec",
    )

    assert report["ready"] is False
    assert report["reason"] == "invalid_or_unexpected_definition"


def test_vector_index_readiness_accepts_valid_halfvec_hnsw_definition() -> None:
    report = deps._vector_index_readiness(
        (
            True,
            True,
            "hnsw",
            "public",
            "rag_chunks",
            "CREATE INDEX idx ON public.rag_chunks USING hnsw "
            "((embedding::halfvec(1536)) halfvec_cosine_ops)",
        ),
        expected_index="idx_rag_chunks_embedding_halfvec_hnsw",
        quantization="halfvec",
    )

    assert report["ready"] is True


def test_optional_release_model_failure_does_not_degrade_core_readiness() -> None:
    checks = {
        "db_general": {"ready": True},
        "model_configuration": {"ready": True},
        "release_decision_model_circuit": {
            "ready": False,
            "required": False,
        },
    }

    assert deps._required_checks_ready(checks) is True


def test_required_pool_startup_closes_both_pools_on_failure(monkeypatch) -> None:
    class _LifecyclePool:
        def __init__(self, failure=None):
            self.failure = failure
            self.opened = False
            self.closed = False

        async def open(self, *, wait, timeout):
            assert wait is True
            assert timeout == 10.0
            if self.failure is not None:
                raise self.failure
            self.opened = True

        async def close(self):
            self.closed = True

        def get_stats(self):
            return {"pool_available": 0}

    general_pool = _LifecyclePool()
    ingest_pool = _LifecyclePool(RuntimeError("ingest pool unavailable"))
    baseball_pool = _LifecyclePool()
    rag_pool = _LifecyclePool()
    monkeypatch.setattr(deps, "_connection_pool", general_pool)
    monkeypatch.setattr(deps, "_ingest_connection_pool", ingest_pool, raising=False)
    monkeypatch.setattr(deps, "_baseball_connection_pool", baseball_pool)
    monkeypatch.setattr(deps, "_rag_connection_pool", rag_pool)
    monkeypatch.setattr(deps, "_prepare_schema", AsyncMock())

    with pytest.raises(RuntimeError, match="ingest pool unavailable"):
        asyncio.run(
            deps._prepare_required_database_pools(
                SimpleNamespace(ai_db_schema_mode="managed")
            )
        )

    assert general_pool.opened is True
    assert general_pool.closed is True
    assert ingest_pool.closed is True
    assert baseball_pool.closed is True
    assert rag_pool.closed is True
    assert deps._connection_pool is None
    assert deps._ingest_connection_pool is None


def test_required_pool_startup_preserves_open_error_when_pool_close_fails(
    monkeypatch,
) -> None:
    class PoolOpenError(RuntimeError):
        pass

    class PoolCloseError(RuntimeError):
        pass

    class _LifecyclePool:
        def __init__(self, *, open_error=None, close_error=None):
            self.open_error = open_error
            self.close_error = close_error
            self.close_calls = 0

        async def open(self, *, wait, timeout):
            assert wait is True
            assert timeout == 10.0
            if self.open_error is not None:
                raise self.open_error

        async def close(self):
            self.close_calls += 1
            if self.close_error is not None:
                raise self.close_error

        def get_stats(self):
            return {"pool_available": 0}

    open_error = PoolOpenError("ingest pool unavailable")
    general_pool = _LifecyclePool()
    ingest_pool = _LifecyclePool(
        open_error=open_error,
        close_error=PoolCloseError("secret close detail"),
    )
    baseball_pool = _LifecyclePool()
    rag_pool = _LifecyclePool()
    monkeypatch.setattr(deps, "_connection_pool", general_pool)
    monkeypatch.setattr(deps, "_ingest_connection_pool", ingest_pool)
    monkeypatch.setattr(deps, "_baseball_connection_pool", baseball_pool)
    monkeypatch.setattr(deps, "_rag_connection_pool", rag_pool)
    monkeypatch.setattr(deps, "_prepare_schema", AsyncMock())

    with pytest.raises(PoolOpenError) as raised:
        asyncio.run(
            deps._prepare_required_database_pools(
                SimpleNamespace(ai_db_schema_mode="managed")
            )
        )

    assert raised.value is open_error
    assert ingest_pool.close_calls == 1
    assert general_pool.close_calls == 1
    assert baseball_pool.close_calls == 1
    assert rag_pool.close_calls == 1


@pytest.mark.asyncio
async def test_lifespan_retries_pool_close_after_startup_cleanup_failure(
    monkeypatch,
) -> None:
    class _LifecyclePool:
        def __init__(self, *, open_error=None, fail_close_once=False):
            self.open_error = open_error
            self.fail_close_once = fail_close_once
            self.open_calls = 0
            self.close_calls = 0

        async def open(self, *, wait, timeout):
            self.open_calls += 1
            assert wait is True
            assert timeout == 10.0
            if self.open_error is not None:
                raise self.open_error

        async def close(self):
            self.close_calls += 1
            if self.fail_close_once and self.close_calls == 1:
                raise RuntimeError("synthetic close failure")

        def get_stats(self):
            return {"pool_available": 0}

    general_pool = _LifecyclePool()
    ingest_pool = _LifecyclePool()
    baseball_pool = _LifecyclePool(open_error=RuntimeError("baseball open failed"))
    rag_pool = _LifecyclePool(fail_close_once=True)
    settings = SimpleNamespace(
        ai_db_schema_mode="managed",
        coach_failed_recovery_enabled=False,
        ingest_worker_enabled=False,
    )

    monkeypatch.setattr(deps, "get_settings", lambda: settings)
    monkeypatch.setattr(deps, "load_clf", lambda: None)
    monkeypatch.setattr(deps, "get_connection_pool", lambda: general_pool)
    monkeypatch.setattr(deps, "get_ingest_connection_pool", lambda: ingest_pool)
    monkeypatch.setattr(deps, "get_baseball_connection_pool", lambda: baseball_pool)
    monkeypatch.setattr(deps, "get_rag_connection_pool", lambda: rag_pool)
    monkeypatch.setattr(deps, "_connection_pool", general_pool)
    monkeypatch.setattr(deps, "_ingest_connection_pool", ingest_pool)
    monkeypatch.setattr(deps, "_baseball_connection_pool", baseball_pool)
    monkeypatch.setattr(deps, "_rag_connection_pool", rag_pool)
    monkeypatch.setattr(deps, "_prepare_schema", AsyncMock())
    monkeypatch.setattr(deps, "close_shared_httpx_clients", AsyncMock())

    from app.routers import coach

    monkeypatch.setattr(coach, "cancel_auto_brief_background_tasks", AsyncMock())

    with pytest.raises(RuntimeError, match="baseball open failed"):
        async with deps.lifespan(None):
            pytest.fail("startup failure must prevent entering the lifespan")

    assert [
        pool.close_calls
        for pool in (general_pool, ingest_pool, baseball_pool, rag_pool)
    ] == [1, 1, 1, 2]
    assert deps._connection_pool is None
    assert deps._ingest_connection_pool is None
    assert deps._baseball_connection_pool is None
    assert deps._rag_connection_pool is None


@pytest.mark.asyncio
async def test_lifespan_cancels_request_background_tasks_before_closing_pools(
    monkeypatch,
) -> None:
    background: list[asyncio.Task[object]] = []
    cancelled_at_close: list[bool] = []

    class _Pool:
        async def open(self, *, wait, timeout):
            pass

        async def close(self):
            cancelled_at_close.append(background[0].cancelled())

        def get_stats(self):
            return {"pool_available": 0}

    for name in (
        "_connection_pool",
        "_ingest_connection_pool",
        "_baseball_connection_pool",
        "_rag_connection_pool",
    ):
        pool = _Pool()
        monkeypatch.setattr(deps, name, pool)
        monkeypatch.setattr(deps, f"get{name}", lambda pool=pool: pool)

    settings = SimpleNamespace(
        ai_db_schema_mode="managed",
        metrics_enabled=False,
        coach_failed_recovery_enabled=False,
        ingest_worker_enabled=False,
    )
    monkeypatch.setattr(deps, "get_settings", lambda: settings)
    monkeypatch.setattr(deps, "load_clf", lambda: None)
    monkeypatch.setattr(deps, "_initialize_shared_baseball_agent_runtime", lambda: None)
    monkeypatch.setattr(deps, "_chat_cache_cleanup_loop", AsyncMock())
    monkeypatch.setattr(deps, "_db_pool_metrics_loop", AsyncMock())
    monkeypatch.setattr(deps, "_prepare_schema", AsyncMock())
    monkeypatch.setattr(deps, "close_shared_httpx_clients", AsyncMock())

    from app.routers import coach

    monkeypatch.setattr(coach, "cancel_auto_brief_background_tasks", AsyncMock())

    async with deps.lifespan(None):
        background.append(
            spawn_background_task(asyncio.Event().wait(), label="lifespan_test")
        )

    assert cancelled_at_close == [True, True, True, True]


def test_close_ingest_pool_is_idempotent(monkeypatch) -> None:
    class _ClosablePool:
        def __init__(self):
            self.close_calls = 0

        async def close(self):
            self.close_calls += 1

    pool = _ClosablePool()
    monkeypatch.setattr(deps, "_ingest_connection_pool", pool, raising=False)

    asyncio.run(deps.close_ingest_connection_pool())
    asyncio.run(deps.close_ingest_connection_pool())

    assert pool.close_calls == 1
    assert deps._ingest_connection_pool is None


@pytest.mark.parametrize(
    ("pool_attribute", "closer_name"),
    [
        ("_connection_pool", "close_connection_pool"),
        ("_ingest_connection_pool", "close_ingest_connection_pool"),
        ("_rag_connection_pool", "close_rag_connection_pool"),
        ("_baseball_connection_pool", "close_baseball_connection_pool"),
    ],
)
def test_pool_close_failure_keeps_pool_available_for_retry(
    monkeypatch, pool_attribute, closer_name
) -> None:
    class _CloseFailsOnce:
        def __init__(self):
            self.close_calls = 0

        async def close(self):
            self.close_calls += 1
            if self.close_calls == 1:
                raise RuntimeError("synthetic close failure")

    pool = _CloseFailsOnce()
    monkeypatch.setattr(deps, pool_attribute, pool)
    close_pool = getattr(deps, closer_name)

    async def run_test() -> None:
        with pytest.raises(RuntimeError, match="synthetic close failure"):
            await close_pool()

        assert getattr(deps, pool_attribute) is pool

        await close_pool()

    asyncio.run(run_test())

    assert pool.close_calls == 2
    assert getattr(deps, pool_attribute) is None


def test_ingest_heartbeat_does_not_acquire_busy_general_pool(monkeypatch) -> None:
    lease_expires_at = datetime(2026, 7, 18, 6, 0, tzinfo=UTC)
    run_id = UUID("44444444-4444-4444-8444-444444444444")

    class _BusyGeneralPool:
        def __init__(self):
            self.connection_calls = 0

        def connection(self):
            self.connection_calls += 1
            raise AssertionError("general pool must not serve ingest heartbeat")

    class _Cursor:
        def __init__(self, row):
            self.row = row

        async def fetchone(self):
            return self.row

    class _Connection:
        def __init__(self):
            self.calls = 0

        def transaction(self):
            return _ConnectionContext(self)

        async def execute(self, statement, params):
            self.calls += 1
            if self.calls == 1:
                assert "FOR UPDATE" in statement
                assert params == (run_id,)
                return _Cursor((run_id,))
            assert "lease_expires_at > clock_timestamp()" in statement
            assert params[1] == run_id
            return _Cursor({"lease_expires_at": lease_expires_at})

    class _ConnectionContext:
        def __init__(self, connection=None):
            self.connection = connection or _Connection()

        async def __aenter__(self):
            return self.connection

        async def __aexit__(self, exc_type, exc, traceback):
            return False

    class _AvailableIngestPool:
        def __init__(self):
            self.connection_calls = 0

        def connection(self):
            self.connection_calls += 1
            return _ConnectionContext()

    general_pool = _BusyGeneralPool()
    ingest_pool = _AvailableIngestPool()
    settings = SimpleNamespace(
        ingest_worker_lease_seconds=120,
        ingest_worker_max_recovery_attempts=1,
    )
    monkeypatch.setattr(deps, "get_settings", lambda: settings)
    monkeypatch.setattr(deps, "get_connection_pool", lambda: general_pool)
    monkeypatch.setattr(deps, "get_ingest_connection_pool", lambda: ingest_pool)

    store = deps.get_ingest_run_store()
    renewed_until = asyncio.run(store.heartbeat(run_id, "worker-1"))

    assert renewed_until == lease_expires_at
    assert general_pool.connection_calls == 0
    assert ingest_pool.connection_calls == 1


def test_get_db_connection_logs_pool_stats_on_pool_timeout(monkeypatch, caplog) -> None:
    monkeypatch.setattr(deps, "get_connection_pool", lambda: _PoolTimeoutPool())
    caplog.set_level(logging.ERROR)

    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(deps.get_db_connection().__anext__())

    assert excinfo.value.status_code == 503
    assert "Connection unavailable error_type=PoolTimeout" in caplog.text
    assert "pool_stats=" in caplog.text
    assert '"requests_waiting": 3' in caplog.text


def test_get_db_connection_logs_pool_stats_on_operational_error(
    monkeypatch, caplog
) -> None:
    monkeypatch.setattr(deps, "get_connection_pool", lambda: _OperationalErrorPool())
    caplog.set_level(logging.ERROR)

    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(deps.get_db_connection().__anext__())

    assert excinfo.value.status_code == 503
    assert "Connection unavailable error_type=OperationalError" in caplog.text
    assert "pool_stats=" in caplog.text
    assert '"requests_waiting": 2' in caplog.text
