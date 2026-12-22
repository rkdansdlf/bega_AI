"""Database pool budget configuration tests."""

import asyncio
import logging
from types import SimpleNamespace

import pytest

from app.config import Settings


def test_default_pool_allocation_fits_budget(monkeypatch) -> None:
    for name in (
        "AI_DB_POOL_MAX_SIZE",
        "AI_INGEST_DB_POOL_MAX_SIZE",
        "AI_BASEBALL_DB_POOL_MAX_SIZE",
        "AI_RAG_DB_POOL_MAX_SIZE",
        "AI_DB_CONNECTION_BUDGET",
    ):
        monkeypatch.delenv(name, raising=False)

    settings = Settings()

    assert settings.configured_db_connection_total == 32
    settings.validate_database_pool_budget()


def test_pool_allocation_over_budget_fails_fast(monkeypatch) -> None:
    monkeypatch.setenv("AI_DB_POOL_MAX_SIZE", "20")
    monkeypatch.setenv("AI_DB_CONNECTION_BUDGET", "20")

    settings = Settings()

    with pytest.raises(RuntimeError, match="exceeds AI_DB_CONNECTION_BUDGET"):
        settings.validate_database_pool_budget()


def test_baseball_pool_minimum_cannot_exceed_maximum() -> None:
    settings = Settings(baseball_db_pool_min_size=7, baseball_db_pool_max_size=6)

    with pytest.raises(RuntimeError, match="baseball pool minimum"):
        settings.validate_database_pool_budget()


def test_pool_factories_use_configured_limits(monkeypatch) -> None:
    from app import deps

    settings = Settings(
        app_env="test",
        rag_profile="test",
        rag_backend="postgres",
        ai_rag_db_url="postgresql://local:local@postgres:5432/test",
        ingest_worker_enabled=False,
        db_pool_max_size=11,
        ingest_db_pool_max_size=2,
        baseball_db_pool_max_size=5,
        baseball_db_pool_min_size=0,
        rag_db_pool_max_size=7,
        db_connection_budget=25,
    )
    created: list[tuple[int, int, str | None, bool]] = []

    def fake_create(*, min_size: int, max_size: int, conninfo=None, read_only=False):
        created.append((min_size, max_size, conninfo, read_only))
        return object()

    monkeypatch.setattr(deps, "get_settings", lambda: settings)
    monkeypatch.setattr(deps, "_create_async_connection_pool", fake_create)
    monkeypatch.setattr(
        deps, "_format_connection_pool_stats", lambda *args, **kwargs: {}
    )
    monkeypatch.setattr(deps, "_connection_pool", None)
    monkeypatch.setattr(deps, "_ingest_connection_pool", None)
    monkeypatch.setattr(deps, "_baseball_connection_pool", None)
    monkeypatch.setattr(deps, "_rag_connection_pool", None)

    deps.get_connection_pool()
    deps.get_ingest_connection_pool()
    deps.get_baseball_connection_pool()
    deps.get_rag_connection_pool()

    assert [entry[1] for entry in created] == [11, 2, 5, 7]
    assert created[2][0] == 0
    assert [entry[3] for entry in created] == [False, False, True, False]


def test_read_only_async_pool_sets_postgresql_session_option(monkeypatch) -> None:
    from app import deps

    captured: dict[str, object] = {}

    class FakePool:
        check_connection = object()

        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(deps, "AsyncConnectionPool", FakePool)
    monkeypatch.setattr(
        deps,
        "get_settings",
        lambda: SimpleNamespace(database_url="postgresql://local:local@db/test"),
    )

    deps._create_async_connection_pool(min_size=1, max_size=1, read_only=True)

    pool_kwargs = captured["kwargs"]
    assert isinstance(pool_kwargs, dict)
    assert pool_kwargs["options"] == "-c default_transaction_read_only=on"
    assert pool_kwargs["target_session_attrs"] == "read-only"
    assert pool_kwargs["autocommit"] is True


def test_read_only_async_pool_preserves_existing_postgresql_options(
    monkeypatch,
) -> None:
    from app import deps

    captured: dict[str, object] = {}

    class FakePool:
        check_connection = object()

        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(deps, "AsyncConnectionPool", FakePool)
    monkeypatch.setattr(
        deps,
        "get_settings",
        lambda: SimpleNamespace(database_url="postgresql://local:local@db/test"),
    )

    deps._create_async_connection_pool(
        min_size=1,
        max_size=1,
        conninfo=(
            "postgresql://reader:secret@db.example:5432/kbo"
            "?options=-c%20statement_timeout%3D5000"
        ),
        read_only=True,
    )

    pool_kwargs = captured["kwargs"]
    assert isinstance(pool_kwargs, dict)
    assert pool_kwargs["options"] == (
        "-c statement_timeout=5000 -c default_transaction_read_only=on"
    )


def test_local_stack_rejects_oracle_baseball_url(monkeypatch) -> None:
    from app import deps

    monkeypatch.setenv("APP_ENV", "local")
    monkeypatch.setenv("LOCAL_STACK_POSTGRES_ONLY", "true")
    monkeypatch.setenv(
        "AI_BASEBALL_DB_URL",
        "oracle+oracledb://reader:secret@db.example/service",
    )
    settings = Settings()
    monkeypatch.setattr(deps, "get_settings", lambda: settings)
    monkeypatch.setattr(deps, "_baseball_connection_pool", None)

    with pytest.raises(RuntimeError, match="requires a PostgreSQL"):
        deps.get_baseball_connection_pool()


@pytest.mark.asyncio
async def test_db_pool_metrics_loop_publishes_all_pool_metrics(monkeypatch) -> None:
    from app import deps
    from app.observability import metrics

    settings = SimpleNamespace(
        db_pool_max_size=16,
        ingest_db_pool_max_size=2,
        baseball_db_pool_max_size=6,
        rag_db_pool_max_size=8,
    )

    class FakePool:
        def __init__(self, **stats: int) -> None:
            self.stats = stats

        def get_stats(self) -> dict[str, int]:
            return self.stats

    class FakeGauge:
        def __init__(self) -> None:
            self.samples: list[tuple[dict[str, str], float]] = []

        def labels(self, **labels: str) -> SimpleNamespace:
            return SimpleNamespace(
                set=lambda value: self.samples.append((labels, value))
            )

    pools = {
        "general": FakePool(pool_max=16, pool_available=3),
        "ingest": FakePool(pool_max=2, pool_available=1),
        "baseball": FakePool(pool_max=6, pool_available=4),
        "rag": FakePool(pool_max=8, pool_available=5),
    }
    gauge = FakeGauge()
    sleep_calls = 0

    async def sleep_until_one_cycle_finishes(_interval: int) -> None:
        nonlocal sleep_calls
        sleep_calls += 1
        if sleep_calls > 1:
            raise asyncio.CancelledError

    monkeypatch.setattr(deps, "get_settings", lambda: settings)
    monkeypatch.setattr(deps, "get_connection_pool", lambda: pools["general"])
    monkeypatch.setattr(deps, "get_ingest_connection_pool", lambda: pools["ingest"])
    monkeypatch.setattr(deps, "get_baseball_connection_pool", lambda: pools["baseball"])
    monkeypatch.setattr(deps, "get_rag_connection_pool", lambda: pools["rag"])
    monkeypatch.setattr(metrics, "AI_DB_POOL_SIZE", gauge)
    monkeypatch.setattr(deps.asyncio, "sleep", sleep_until_one_cycle_finishes)

    with pytest.raises(asyncio.CancelledError):
        await deps._db_pool_metrics_loop(interval_seconds=1)

    assert len(gauge.samples) == 24
    assert {labels["pool"] for labels, _ in gauge.samples} == set(pools)
    assert ({"pool": "baseball", "state": "max"}, 6.0) in gauge.samples


class _SyntheticPool:
    def __init__(self) -> None:
        self.connection_count = 0

    def connection(self):
        self.connection_count += 1
        return self

    async def __aenter__(self):
        return object()

    async def __aexit__(self, *_args):
        return False


@pytest.mark.parametrize(
    ("tool_type", "method_name", "once_method_name", "args"),
    [
        ("document", "search_documents", "_search_documents_once", ("규정", 5)),
        ("regulation", "search_regulation", "_search_regulation_once", ("규정", 5)),
        (
            "regulation",
            "get_regulation_by_category",
            "_get_regulation_by_category_once",
            ("basic", 5),
        ),
        (
            "regulation",
            "validate_regulation_reference",
            "_validate_regulation_reference_once",
            ("01-1",),
        ),
    ],
)
def test_rag_search_and_closed_connection_retry_use_rag_pool(
    monkeypatch, tool_type, method_name, once_method_name, args
) -> None:
    async def run_test() -> None:
        from app import deps
        from app.tools.document_query import DocumentQueryTool
        from app.tools.regulation_query import RegulationQueryTool

        rag_pool = _SyntheticPool()
        cache_pool = _SyntheticPool()
        monkeypatch.setattr(deps, "get_rag_connection_pool", lambda: rag_pool)
        monkeypatch.setattr(deps, "get_connection_pool", lambda: cache_pool)

        tool_class = (
            DocumentQueryTool if tool_type == "document" else RegulationQueryTool
        )
        tool = tool_class(connection=None)
        attempts = []
        successful_result = {
            "search_documents": [],
            "search_regulation": ([], None),
            "get_regulation_by_category": [],
            "validate_regulation_reference": None,
        }[method_name]

        async def search_once(connection, *search_args):
            attempts.append((connection, search_args))
            if len(attempts) == 1:
                raise RuntimeError("connection is closed")
            return successful_result

        monkeypatch.setattr(tool, once_method_name, search_once)

        await getattr(tool, method_name)(*args)

        assert rag_pool.connection_count == 2
        assert cache_pool.connection_count == 0
        assert len(attempts) == 2
        assert attempts[0][1] == args
        assert attempts[1][1] == args

    asyncio.run(run_test())


def test_unscoped_retry_helper_keeps_the_cache_pool_default(monkeypatch) -> None:
    async def run_test() -> None:
        from app import deps
        from app.tools.pooled_connection import run_with_fresh_connection_retry

        rag_pool = _SyntheticPool()
        cache_pool = _SyntheticPool()
        monkeypatch.setattr(deps, "get_rag_connection_pool", lambda: rag_pool)
        monkeypatch.setattr(deps, "get_connection_pool", lambda: cache_pool)

        async def operation(_connection):
            return "ok"

        result = await run_with_fresh_connection_retry(
            connection=None,
            operation=operation,
            logger=logging.getLogger(__name__),
            retry_warning_message="retrying synthetic operation",
        )

        assert result == "ok"
        assert cache_pool.connection_count == 1
        assert rag_pool.connection_count == 0

    asyncio.run(run_test())
