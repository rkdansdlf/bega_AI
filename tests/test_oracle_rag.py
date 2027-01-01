from __future__ import annotations

import asyncio
import gc
import logging
import time
import weakref
from types import SimpleNamespace

import pytest

import app.core.oracle_rag as oracle_rag_module
from app.core.oracle_rag import (
    OracleRagConnection,
    OracleRagPool,
    _bind_filter_clauses,
    _fuse_oracle_results,
    _oracle_connect_args,
    _search_tokens,
    oracle_exact_document_search,
    oracle_similarity_search,
    oracle_rag_readiness,
    upsert_oracle_rag_chunks,
)


class _Cursor:
    def __init__(self, rows: list[tuple[object, ...]], names: list[str]) -> None:
        self.rows = rows
        self.description = [SimpleNamespace(name=name) for name in names]
        self.executed: list[tuple[str, object]] = []

    async def execute(self, sql: str, params=None) -> None:  # noqa: ANN001
        self.executed.append((sql, params))

    async def executemany(self, sql: str, params) -> None:  # noqa: ANN001
        self.executed.append((sql, params))

    async def fetchall(self) -> list[tuple[object, ...]]:
        return self.rows

    async def fetchone(self) -> tuple[object, ...] | None:
        return self.rows[0] if self.rows else None

    async def close(self) -> None:
        return None


class _Connection:
    def __init__(self, cursor: _Cursor) -> None:
        self.cursor_instance = cursor
        self.commits = 0

    async def cursor(self):  # noqa: ANN201
        return self.cursor_instance

    async def commit(self) -> None:
        self.commits += 1

    async def rollback(self) -> None:
        return None


class _ConnectionHandle:
    def __init__(self) -> None:
        self.closed = asyncio.Event()

    async def close(self) -> None:
        self.closed.set()


class _InitializedPool:
    def __init__(self) -> None:
        self.closed = asyncio.Event()
        self.close_calls = 0

    async def close(self) -> None:
        self.close_calls += 1
        self.closed.set()


class _FailOnceInitializedPool(_InitializedPool):
    def __init__(self) -> None:
        super().__init__()
        self.first_close_attempt = asyncio.Event()

    async def close(self) -> None:
        self.close_calls += 1
        self.first_close_attempt.set()
        if self.close_calls == 1:
            raise RuntimeError("synthetic transient close failure")
        self.closed.set()


class _DelayedAcquirePool:
    def __init__(self) -> None:
        self.connection = _ConnectionHandle()
        self.acquire_started = asyncio.Event()
        self.allow_acquire_to_finish = asyncio.Event()
        self.release_completed = asyncio.Event()
        self.closed = asyncio.Event()
        self.forced = False
        self.released: list[object] = []

    async def acquire(self) -> object:
        self.acquire_started.set()
        try:
            await self.allow_acquire_to_finish.wait()
        except asyncio.CancelledError:
            # Model a driver operation that returns after the caller's
            # deadline/cancellation has already fired.
            await self.allow_acquire_to_finish.wait()
        return self.connection

    def release(self, connection: object) -> None:
        self.released.append(connection)
        self.release_completed.set()

    async def close(self, *, force: bool = False) -> None:
        self.forced = force
        self.closed.set()


class _DelayedReleasePool(_DelayedAcquirePool):
    def __init__(self) -> None:
        super().__init__()
        self.release_started = asyncio.Event()
        self.allow_release_to_finish = asyncio.Event()

    async def release(self, connection: object) -> None:
        self.released.append(connection)
        self.release_started.set()
        await self.allow_release_to_finish.wait()
        self.release_completed.set()


class _DelayedClosePool(_DelayedAcquirePool):
    def __init__(self) -> None:
        super().__init__()
        self.close_started = asyncio.Event()
        self.allow_close_to_finish = asyncio.Event()
        self.close_calls = 0

    async def close(self, *, force: bool = False) -> None:
        self.forced = force
        self.close_calls += 1
        self.close_started.set()
        await self.allow_close_to_finish.wait()
        self.closed.set()


class _CompletedAcquirePool:
    def __init__(self) -> None:
        self.connection = object()
        self.release_completed = asyncio.Event()
        self.released: list[object] = []
        self.acquire_calls = 0

    def acquire(self) -> asyncio.Future[object]:
        self.acquire_calls += 1
        completed = asyncio.get_running_loop().create_future()
        completed.set_result(self.connection)
        return completed

    def release(self, connection: object) -> None:
        self.released.append(connection)
        self.release_completed.set()


class _StallingAcquirePool(_CompletedAcquirePool):
    async def acquire(self) -> object:
        asyncio.get_running_loop().call_soon(time.sleep, 0.05)
        return self.connection


class _LifecycleLockAcquirePool(_CompletedAcquirePool):
    def __init__(self, owner: OracleRagPool) -> None:
        super().__init__()
        self.owner = owner
        self.lock_acquired = asyncio.Event()
        self.release_lock = asyncio.Event()

    async def acquire(self) -> object:
        asyncio.get_running_loop().call_soon(
            asyncio.create_task, self._hold_lifecycle_lock()
        )
        return self.connection

    async def _hold_lifecycle_lock(self) -> None:
        async with self.owner._pool_lifecycle_lock:
            self.lock_acquired.set()
            await self.release_lock.wait()


def test_oracle_url_is_translated_without_logging_credentials() -> None:
    args = _oracle_connect_args(
        "oracle+oracledb://rag_user:p%40ss@adb_high?service_name=ignored"
    )

    assert args["user"] == "rag_user"
    assert args["password"] == "p@ss"
    assert args["dsn"] == "adb_high/ignored"


def test_oracle_wallet_password_is_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TNS_ADMIN", "/wallet")
    monkeypatch.delenv("OCI_WALLET_PASSWORD", raising=False)

    args = _oracle_connect_args("oracle+oracledb://rag_user:db-pass@adb_high")

    assert "wallet_password" not in args

    monkeypatch.setenv("OCI_WALLET_PASSWORD", "wallet-pass")
    args = _oracle_connect_args("oracle+oracledb://rag_user:db-pass@adb_high")

    assert args["wallet_password"] == "wallet-pass"


def test_oracle_filter_builder_parameterizes_source_and_metadata_filters() -> None:
    clauses, params = _bind_filter_clauses(
        {
            "season_year": 2025,
            "source_table_in": ["player_basic", "awards"],
            "_exclude_source_tables": "game_inning_scores",
            "meta.league": "정규시즌",
        }
    )

    assert "season_year = :filter_season_year" in clauses
    assert "source_table IN (:included_source_0, :included_source_1)" in clauses
    assert "source_table <> :excluded_source_0" in clauses
    metadata_clause = next(
        clause for clause in clauses if clause.startswith("JSON_VALUE")
    )
    metadata_bind = metadata_clause.rsplit(":", maxsplit=1)[-1]
    assert metadata_clause.startswith("JSON_VALUE(meta, '$.league') = :")
    assert params["filter_season_year"] == 2025
    assert params[metadata_bind] == "정규시즌"


def test_oracle_filter_builder_maps_league_type_code_to_writer_column() -> None:
    clauses, params = _bind_filter_clauses({"league_type_code": "KBO"})

    assert "league_type_code = :filter_league_type_code" in clauses
    assert params["filter_league_type_code"] == "KBO"


@pytest.mark.asyncio
async def test_oracle_similarity_search_renders_native_vector_results() -> None:
    cursor = _Cursor(
        [
            (
                7,
                "선수",
                "내용",
                "player_basic",
                "p:7",
                '{"document_type":"profile"}',
                "hash",
                "rag-v1",
                "ACTIVE",
                None,
                None,
                0.125,
            )
        ],
        [
            "ID",
            "TITLE",
            "CONTENT",
            "SOURCE_TABLE",
            "SOURCE_ROW_ID",
            "META",
            "CONTENT_HASH",
            "INDEX_VERSION",
            "INDEX_STATUS",
            "INDEXED_AT",
            "UPDATED_AT",
            "DISTANCE",
        ],
    )
    connection = OracleRagConnection(_Connection(cursor))

    rows = await oracle_similarity_search(
        connection,
        [0.1, 0.2, 0.3],
        limit=3,
        filters={"source_table": "player_basic"},
        keyword=None,
    )

    assert rows[0]["source_table"] == "player_basic"
    assert rows[0]["meta"] == {"document_type": "profile"}
    assert rows[0]["similarity"] == pytest.approx(0.875)
    assert "VECTOR_DISTANCE" in cursor.executed[0][0]


def test_oracle_sparse_tokens_and_rrf_fusion_preserve_shared_identity() -> None:
    assert _search_tokens("선수는 경기에서") == ["선수", "경기"]

    dense = [
        {
            "id": 1,
            "source_table": "player_basic",
            "source_row_id": "1",
            "similarity": 0.9,
        },
        {
            "id": 2,
            "source_table": "player_basic",
            "source_row_id": "2",
            "similarity": 0.8,
        },
    ]
    sparse = [
        {
            "id": 2,
            "source_table": "player_basic",
            "source_row_id": "2",
            "similarity": 0.0,
        },
        {"id": 3, "source_table": "awards", "source_row_id": "3", "similarity": 0.0},
    ]

    rows = _fuse_oracle_results(dense, sparse, limit=3, intent="stats_lookup")

    assert rows[0]["id"] == 2
    assert rows[0]["vector_rank"] == 2
    assert rows[0]["keyword_rank"] == 1
    assert rows[2]["id"] == 3


@pytest.mark.asyncio
async def test_oracle_readiness_uses_native_dimension_function() -> None:
    cursor = _Cursor(
        [(10, 10, 0, 10, 1, 10, 10)],
        [
            "TOTAL_ROWS",
            "VECTOR_ROWS",
            "MISSING_ROWS",
            "MATCHING_DIM_ROWS",
            "VALID_INDEX_ROWS",
            "RETRIEVABLE_ROWS",
            "ACTIVE_GENERATION_ROWS",
        ],
    )
    connection = OracleRagConnection(_Connection(cursor))

    result = await oracle_rag_readiness(connection)

    assert result["ready"] is True
    assert "VECTOR_DIMENSION_COUNT" in cursor.executed[0][0]


@pytest.mark.asyncio
async def test_oracle_upsert_merges_vectors_and_commits() -> None:
    cursor = _Cursor([(1,)], [])
    raw = _Connection(cursor)
    connection = OracleRagConnection(raw)
    records = [
        (
            1,
            "p:1",
            "선수",
            "검색 가능한 내용",
            {"content_hash": "hash", "metadata": {"source_type": "profile"}},
        )
    ]

    count = await upsert_oracle_rag_chunks(
        connection,
        source_table="player_basic",
        records=records,
        embeddings=[[0.1, 0.2, 0.3]],
        season_year=2025,
        league_type_code="KBO",
        player_id="1",
    )

    assert count == 1
    assert raw.commits == 1
    assert "MERGE INTO rag_chunks" in cursor.executed[0][0]
    assert cursor.executed[0][1]["source_table"] == "player_basic"
    assert cursor.executed[0][1]["league_type_code"] == "KBO"
    assert "target.league_type_code = :league_type_code" in cursor.executed[0][0]
    insert_clause = cursor.executed[0][0].split("WHEN NOT MATCHED THEN INSERT", 1)[1]
    assert "league_type_code" in insert_clause
    assert ":league_type_code" in insert_clause
    assert "INSERT INTO rag_chunk_terms" in cursor.executed[-1][0]


@pytest.mark.asyncio
async def test_oracle_upsert_league_code_change_null_and_retry_keep_one_identity() -> (
    None
):
    cursor = _Cursor([(1,)], [])
    raw = _Connection(cursor)
    connection = OracleRagConnection(raw)
    records = [
        (
            1,
            "league:1",
            "리그 문서",
            "검색 가능한 리그 문서 내용",
            {"content_hash": "hash", "metadata": {}},
        )
    ]

    for league_type_code in ("KBO", "KBO", "FUTURES", None):
        count = await upsert_oracle_rag_chunks(
            connection,
            source_table="league_document",
            records=records,
            embeddings=[[0.1, 0.2, 0.3]],
            league_type_code=league_type_code,
        )
        assert count == 1

    merge_calls = [
        (sql, params)
        for sql, params in cursor.executed
        if "MERGE INTO rag_chunks" in sql
    ]
    assert len(merge_calls) == 4
    assert [params["league_type_code"] for _, params in merge_calls] == [
        "KBO",
        "KBO",
        "FUTURES",
        None,
    ]
    assert all(
        "target.source_row_id = incoming.source_row_id" in sql for sql, _ in merge_calls
    )
    assert raw.commits == 4


@pytest.mark.asyncio
async def test_oracle_exact_document_search_parses_meta_json() -> None:
    cursor = _Cursor(
        [
            (
                9,
                "KBO 규정",
                "경기 운영 조항",
                "kbo_regulations",
                "reg-9",
                '{"document_type":"rule","regulation_code":"제42조"}',
                1.0,
                1.0,
            )
        ],
        [
            "ID",
            "TITLE",
            "CONTENT",
            "SOURCE_TABLE",
            "SOURCE_ROW_ID",
            "META",
            "SIMILARITY",
            "COMBINED_SCORE",
        ],
    )
    connection = OracleRagConnection(_Connection(cursor))

    rows = await oracle_exact_document_search(
        connection,
        ["규정"],
        limit=5,
        source_tables=("kbo_regulations", "markdown_docs"),
    )

    assert rows[0]["meta"] == {
        "document_type": "rule",
        "regulation_code": "제42조",
    }
    assert rows[0]["metadata"] == rows[0]["meta"]
    assert "DBMS_LOB.INSTR" in cursor.executed[0][0]


@pytest.mark.asyncio
async def test_oracle_pool_open_timeout_closes_late_async_initialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = OracleRagPool("oracle://user:password@service")
    created_pool = _InitializedPool()
    factory_started = asyncio.Event()
    factory_cancelled = asyncio.Event()
    allow_factory_to_finish = asyncio.Event()

    async def create_pool_async(**_kwargs):  # noqa: ANN003
        factory_started.set()
        try:
            await allow_factory_to_finish.wait()
        except asyncio.CancelledError:
            factory_cancelled.set()
            await allow_factory_to_finish.wait()
        return created_pool

    monkeypatch.setattr(
        oracle_rag_module,
        "oracledb",
        SimpleNamespace(create_pool_async=create_pool_async),
    )

    timeout = 0.01
    loop = asyncio.get_running_loop()
    started_at = loop.time()
    opening = asyncio.create_task(pool.open(timeout=timeout))
    try:
        await asyncio.wait_for(factory_started.wait(), timeout=1)
        await asyncio.wait_for(factory_cancelled.wait(), timeout=1)
        completed, _ = await asyncio.wait({opening}, timeout=0.05)
        returned_promptly = opening in completed
        return_latency = loop.time() - started_at
    finally:
        allow_factory_to_finish.set()
        result = await asyncio.gather(opening, return_exceptions=True)

    assert returned_promptly, "pool open waited for a cancellation-resistant factory"
    assert return_latency < timeout + 0.05
    assert isinstance(result[0], TimeoutError)
    assert pool._pool is None
    await asyncio.wait_for(created_pool.closed.wait(), timeout=1)
    assert created_pool.close_calls == 1


@pytest.mark.asyncio
async def test_oracle_pool_open_cancellation_closes_late_async_initialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = OracleRagPool("oracle://user:password@service")
    created_pool = _InitializedPool()
    factory_started = asyncio.Event()
    factory_cancelled = asyncio.Event()
    allow_factory_to_finish = asyncio.Event()

    async def create_pool_async(**_kwargs):  # noqa: ANN003
        factory_started.set()
        try:
            await allow_factory_to_finish.wait()
        except asyncio.CancelledError:
            factory_cancelled.set()
            await allow_factory_to_finish.wait()
        return created_pool

    monkeypatch.setattr(
        oracle_rag_module,
        "oracledb",
        SimpleNamespace(create_pool_async=create_pool_async),
    )

    opening = asyncio.create_task(pool.open(timeout=1))
    try:
        await asyncio.wait_for(factory_started.wait(), timeout=1)
        opening.cancel()
        await asyncio.wait_for(factory_cancelled.wait(), timeout=1)
        completed, _ = await asyncio.wait({opening}, timeout=0.05)
        cancelled_promptly = opening in completed
    finally:
        allow_factory_to_finish.set()
        result = await asyncio.gather(opening, return_exceptions=True)

    assert cancelled_promptly, "cancelled pool open waited for its factory"
    assert isinstance(result[0], asyncio.CancelledError)
    assert pool._pool is None
    await asyncio.wait_for(created_pool.closed.wait(), timeout=1)
    assert created_pool.close_calls == 1


@pytest.mark.asyncio
async def test_oracle_pool_open_rejects_sync_pool_created_after_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = OracleRagPool("oracle://user:password@service")
    created_pool = _InitializedPool()

    def create_pool_async(**_kwargs):  # noqa: ANN003
        time.sleep(0.03)
        return created_pool

    monkeypatch.setattr(
        oracle_rag_module,
        "oracledb",
        SimpleNamespace(create_pool_async=create_pool_async),
    )

    with pytest.raises(TimeoutError):
        await pool.open(timeout=0.005)

    assert pool._pool is None
    await asyncio.wait_for(created_pool.closed.wait(), timeout=1)
    assert created_pool.close_calls == 1


@pytest.mark.asyncio
async def test_oracle_pool_open_rechecks_deadline_after_lifecycle_lock_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = OracleRagPool("oracle://user:password@service")
    created_pool = _InitializedPool()
    factory_returned = asyncio.Event()

    def create_pool_async(**_kwargs):  # noqa: ANN003
        factory_returned.set()
        return created_pool

    monkeypatch.setattr(
        oracle_rag_module,
        "oracledb",
        SimpleNamespace(create_pool_async=create_pool_async),
    )
    await pool._pool_lifecycle_lock.acquire()
    opening = asyncio.create_task(pool.open(timeout=0.01))
    try:
        await asyncio.wait_for(factory_returned.wait(), timeout=1)
        await asyncio.sleep(0.02)
    finally:
        pool._pool_lifecycle_lock.release()

    with pytest.raises(TimeoutError):
        await opening
    assert pool._pool is None
    await asyncio.wait_for(created_pool.closed.wait(), timeout=1)
    assert created_pool.close_calls == 1


@pytest.mark.asyncio
async def test_oracle_pool_close_drains_and_retries_late_initialization_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = OracleRagPool("oracle://user:password@service")
    created_pool = _FailOnceInitializedPool()
    factory_started = asyncio.Event()
    factory_cancelled = asyncio.Event()
    allow_factory_to_finish = asyncio.Event()

    async def create_pool_async(**_kwargs):  # noqa: ANN003
        factory_started.set()
        try:
            await allow_factory_to_finish.wait()
        except asyncio.CancelledError:
            factory_cancelled.set()
            await allow_factory_to_finish.wait()
        return created_pool

    monkeypatch.setattr(
        oracle_rag_module,
        "oracledb",
        SimpleNamespace(create_pool_async=create_pool_async),
    )

    opening = asyncio.create_task(pool.open(timeout=0.01))
    await asyncio.wait_for(factory_started.wait(), timeout=1)
    await asyncio.wait_for(factory_cancelled.wait(), timeout=1)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(opening, timeout=0.1)

    closing = asyncio.create_task(pool.close(timeout=1))
    try:
        await asyncio.sleep(0)
        assert not closing.done()
        allow_factory_to_finish.set()
        await asyncio.wait_for(closing, timeout=1)
    finally:
        allow_factory_to_finish.set()
        if not closing.done():
            await asyncio.gather(closing, return_exceptions=True)

    assert pool._pool is None
    assert created_pool.closed.is_set()
    assert created_pool.close_calls == 2


@pytest.mark.asyncio
async def test_oracle_pool_checkout_deadline_releases_a_late_connection() -> None:
    pool = OracleRagPool("oracle://user:password@service")
    delayed_pool = _DelayedAcquirePool()
    pool._pool = delayed_pool
    entered = asyncio.Event()

    async def _borrow() -> None:
        async with pool.connection(timeout=0.01):
            entered.set()

    checkout = asyncio.create_task(_borrow())
    await asyncio.wait_for(delayed_pool.acquire_started.wait(), timeout=1)
    try:
        completed, _ = await asyncio.wait({checkout}, timeout=1)
        assert checkout in completed, "checkout exceeded its configured deadline"
        with pytest.raises(TimeoutError):
            await checkout
        assert not entered.is_set()
        assert delayed_pool.released == []
    finally:
        delayed_pool.allow_acquire_to_finish.set()
        if not checkout.done():
            await asyncio.gather(checkout, return_exceptions=True)

    await asyncio.wait_for(delayed_pool.release_completed.wait(), timeout=1)
    assert delayed_pool.released == [delayed_pool.connection]


@pytest.mark.asyncio
async def test_oracle_pool_checkout_cancellation_releases_a_late_connection() -> None:
    pool = OracleRagPool("oracle://user:password@service")
    delayed_pool = _DelayedAcquirePool()
    pool._pool = delayed_pool
    entered = asyncio.Event()

    async def _borrow() -> None:
        async with pool.connection(timeout=1):
            entered.set()

    checkout = asyncio.create_task(_borrow())
    await asyncio.wait_for(delayed_pool.acquire_started.wait(), timeout=1)
    checkout.cancel()
    try:
        completed, _ = await asyncio.wait({checkout}, timeout=1)
        assert checkout in completed, "cancelled checkout did not stop promptly"
        with pytest.raises(asyncio.CancelledError):
            await checkout
        assert not entered.is_set()
        assert delayed_pool.released == []
    finally:
        delayed_pool.allow_acquire_to_finish.set()
        if not checkout.done():
            await asyncio.gather(checkout, return_exceptions=True)

    await asyncio.wait_for(delayed_pool.release_completed.wait(), timeout=1)
    assert delayed_pool.released == [delayed_pool.connection]


@pytest.mark.asyncio
async def test_oracle_pool_checkout_deadline_does_not_start_after_expiry() -> None:
    pool = OracleRagPool("oracle://user:password@service")
    completed_pool = _CompletedAcquirePool()
    pool._pool = completed_pool
    entered = asyncio.Event()

    async def _borrow() -> None:
        async with pool.connection(timeout=0):
            entered.set()

    with pytest.raises(TimeoutError):
        await _borrow()

    assert not entered.is_set()
    assert completed_pool.acquire_calls == 0
    assert completed_pool.released == []


@pytest.mark.asyncio
async def test_oracle_pool_checkout_deadline_rejects_result_after_loop_stall() -> None:
    pool = OracleRagPool("oracle://user:password@service")
    stalling_pool = _StallingAcquirePool()
    pool._pool = stalling_pool
    entered = asyncio.Event()

    async def _borrow() -> None:
        async with pool.connection(timeout=0.01):
            entered.set()

    with pytest.raises(TimeoutError):
        await _borrow()

    assert not entered.is_set()
    await asyncio.wait_for(stalling_pool.release_completed.wait(), timeout=1)
    assert stalling_pool.released == [stalling_pool.connection]


@pytest.mark.asyncio
async def test_oracle_pool_checkout_deadline_includes_open_lock_wait() -> None:
    pool = OracleRagPool("oracle://user:password@service")
    await pool._open_lock.acquire()

    async def _borrow() -> None:
        async with pool.connection(timeout=0.01):
            pytest.fail("checkout must not pass a timed-out open lock")

    try:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(_borrow(), timeout=1)
        assert pool._pool is None
    finally:
        pool._open_lock.release()


@pytest.mark.asyncio
async def test_oracle_pool_checkout_deadline_includes_lifecycle_lock_wait() -> None:
    pool = OracleRagPool("oracle://user:password@service")
    blocking_pool = _LifecycleLockAcquirePool(pool)
    pool._pool = blocking_pool
    entered = asyncio.Event()

    async def _borrow() -> None:
        async with pool.connection(timeout=0.02):
            entered.set()

    try:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(_borrow(), timeout=1)
        assert not entered.is_set()
        await asyncio.wait_for(blocking_pool.lock_acquired.wait(), timeout=1)
    finally:
        blocking_pool.release_lock.set()

    await asyncio.wait_for(blocking_pool.release_completed.wait(), timeout=1)
    assert blocking_pool.released == [blocking_pool.connection]


@pytest.mark.asyncio
async def test_oracle_pool_checkout_cancellation_during_lifecycle_lock_wait_releases() -> (
    None
):
    pool = OracleRagPool("oracle://user:password@service")
    blocking_pool = _LifecycleLockAcquirePool(pool)
    pool._pool = blocking_pool

    async def _borrow() -> None:
        async with pool.connection(timeout=1):
            pytest.fail("cancelled checkout must not enter its context")

    checkout = asyncio.create_task(_borrow())
    await asyncio.wait_for(blocking_pool.lock_acquired.wait(), timeout=1)
    checkout.cancel()
    try:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(checkout, timeout=1)
    finally:
        blocking_pool.release_lock.set()

    await asyncio.wait_for(blocking_pool.release_completed.wait(), timeout=1)
    assert blocking_pool.released == [blocking_pool.connection]
    assert pool._acquire_tasks == {}


@pytest.mark.asyncio
async def test_oracle_pool_close_defers_until_late_acquire_is_released() -> None:
    pool = OracleRagPool("oracle://user:password@service")
    delayed_pool = _DelayedReleasePool()
    pool._pool = delayed_pool

    async def _borrow(target_pool: OracleRagPool) -> None:
        async with target_pool.connection(timeout=0.01):
            pytest.fail("timed-out checkout must not enter its context")

    checkout = asyncio.create_task(_borrow(pool))
    await asyncio.wait_for(delayed_pool.acquire_started.wait(), timeout=1)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(checkout, timeout=1)

    close_task = asyncio.create_task(pool.close(timeout=1))
    try:
        await asyncio.sleep(0)
        assert not delayed_pool.closed.is_set()
        delayed_pool.allow_acquire_to_finish.set()
        await asyncio.wait_for(delayed_pool.release_started.wait(), timeout=1)
        assert not delayed_pool.closed.is_set()
        delayed_pool.allow_release_to_finish.set()
        await asyncio.wait_for(close_task, timeout=1)
    finally:
        delayed_pool.allow_acquire_to_finish.set()
        delayed_pool.allow_release_to_finish.set()
        if not close_task.done():
            await asyncio.gather(close_task, return_exceptions=True)

    await asyncio.wait_for(delayed_pool.release_completed.wait(), timeout=1)
    await asyncio.wait_for(delayed_pool.closed.wait(), timeout=1)
    assert delayed_pool.released == [delayed_pool.connection]


@pytest.mark.asyncio
async def test_oracle_pool_close_forces_shutdown_after_cleanup_deadline() -> None:
    pool = OracleRagPool("oracle://user:password@service")
    pool_ref = weakref.ref(pool)
    delayed_pool = _DelayedAcquirePool()
    pool._pool = delayed_pool

    async def _borrow(target_pool: OracleRagPool) -> None:
        async with target_pool.connection(timeout=0.01):
            pytest.fail("timed-out checkout must not enter its context")

    checkout = asyncio.create_task(_borrow(pool))
    await asyncio.wait_for(delayed_pool.acquire_started.wait(), timeout=1)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(checkout, timeout=1)

    try:
        await asyncio.wait_for(pool.close(timeout=0.01), timeout=1)
        assert delayed_pool.closed.is_set()
        assert delayed_pool.forced
        assert pool._acquire_tasks == {}
        assert pool._late_acquire_tasks == {}
    finally:
        delayed_pool.allow_acquire_to_finish.set()

    await asyncio.wait_for(delayed_pool.connection.closed.wait(), timeout=1)
    assert delayed_pool.released == []
    del checkout
    del pool
    gc.collect()
    assert pool_ref() is None


@pytest.mark.asyncio
async def test_oracle_pool_close_waits_for_active_checkout_release() -> None:
    pool = OracleRagPool("oracle://user:password@service")
    delayed_pool = _DelayedReleasePool()
    delayed_pool.allow_acquire_to_finish.set()
    pool._pool = delayed_pool
    entered = asyncio.Event()
    allow_checkout_to_finish = asyncio.Event()

    async def _borrow() -> None:
        async with pool.connection(timeout=1):
            entered.set()
            await allow_checkout_to_finish.wait()

    checkout = asyncio.create_task(_borrow())
    await asyncio.wait_for(entered.wait(), timeout=1)
    close_task = asyncio.create_task(pool.close(timeout=1))
    try:
        await asyncio.sleep(0)
        assert not delayed_pool.closed.is_set()
        assert not close_task.done()
        allow_checkout_to_finish.set()
        await asyncio.wait_for(delayed_pool.release_started.wait(), timeout=1)
        assert not delayed_pool.closed.is_set()
        delayed_pool.allow_release_to_finish.set()
        await asyncio.wait_for(asyncio.gather(checkout, close_task), timeout=1)
    finally:
        allow_checkout_to_finish.set()
        delayed_pool.allow_release_to_finish.set()
        if not checkout.done() or not close_task.done():
            await asyncio.gather(checkout, close_task, return_exceptions=True)

    await asyncio.wait_for(delayed_pool.closed.wait(), timeout=1)
    assert delayed_pool.released == [delayed_pool.connection]


@pytest.mark.asyncio
async def test_oracle_pool_close_cancellation_keeps_pool_retryable() -> None:
    pool = OracleRagPool("oracle://user:password@service")
    delayed_pool = _DelayedReleasePool()
    delayed_pool.allow_acquire_to_finish.set()
    pool._pool = delayed_pool
    entered = asyncio.Event()
    allow_checkout_to_finish = asyncio.Event()

    async def _borrow() -> None:
        async with pool.connection(timeout=1):
            entered.set()
            await allow_checkout_to_finish.wait()

    checkout = asyncio.create_task(_borrow())
    close_task: asyncio.Task[None] | None = None
    try:
        await asyncio.wait_for(entered.wait(), timeout=1)
        close_task = asyncio.create_task(pool.close(timeout=1))
        deadline = asyncio.get_running_loop().time() + 1
        while pool._pool is not None and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0)

        assert pool._pool is None
        assert not close_task.done()
        close_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(close_task, timeout=1)
        assert pool._pool is delayed_pool
    finally:
        allow_checkout_to_finish.set()
        delayed_pool.allow_release_to_finish.set()
        if close_task is not None and not close_task.done():
            close_task.cancel()
            await asyncio.gather(close_task, return_exceptions=True)
        if not checkout.done():
            await asyncio.gather(checkout, return_exceptions=True)

    await pool.close(timeout=1)
    await asyncio.wait_for(delayed_pool.closed.wait(), timeout=1)


@pytest.mark.asyncio
async def test_oracle_pool_close_cancellation_during_pool_close_is_retryable() -> None:
    pool = OracleRagPool("oracle://user:password@service")
    delayed_pool = _DelayedClosePool()
    pool._pool = delayed_pool

    close_task = asyncio.create_task(pool.close(timeout=1))
    try:
        await asyncio.wait_for(delayed_pool.close_started.wait(), timeout=1)
        assert pool._pool is None
        close_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(close_task, timeout=1)
        assert pool._pool is delayed_pool
    finally:
        delayed_pool.allow_close_to_finish.set()
        if not close_task.done():
            close_task.cancel()
            await asyncio.gather(close_task, return_exceptions=True)

    await pool.close(timeout=1)
    assert delayed_pool.close_calls == 2
    await asyncio.wait_for(delayed_pool.closed.wait(), timeout=1)


@pytest.mark.asyncio
async def test_oracle_pool_force_close_cancellation_keeps_pool_retryable() -> None:
    pool = OracleRagPool("oracle://user:password@service")
    delayed_pool = _DelayedClosePool()
    delayed_pool.allow_acquire_to_finish.set()
    pool._pool = delayed_pool
    entered = asyncio.Event()
    allow_checkout_to_finish = asyncio.Event()

    async def _borrow() -> None:
        async with pool.connection(timeout=1):
            entered.set()
            await allow_checkout_to_finish.wait()

    checkout = asyncio.create_task(_borrow())
    close_task: asyncio.Task[None] | None = None
    try:
        await asyncio.wait_for(entered.wait(), timeout=1)
        close_task = asyncio.create_task(pool.close(timeout=0.01))
        await asyncio.wait_for(delayed_pool.close_started.wait(), timeout=1)
        assert delayed_pool.forced
        close_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(close_task, timeout=1)
        assert pool._pool is delayed_pool
    finally:
        allow_checkout_to_finish.set()
        delayed_pool.allow_close_to_finish.set()
        if close_task is not None and not close_task.done():
            close_task.cancel()
            await asyncio.gather(close_task, return_exceptions=True)
        if not checkout.done():
            await asyncio.gather(checkout, return_exceptions=True)

    await pool.close(timeout=1)
    assert delayed_pool.close_calls == 2
    await asyncio.wait_for(delayed_pool.closed.wait(), timeout=1)


@pytest.mark.asyncio
async def test_oracle_pool_checkout_deadline_is_not_blocked_by_async_release() -> None:
    pool = OracleRagPool("oracle://user:password@service")
    delayed_pool = _DelayedReleasePool()
    delayed_pool.allow_acquire_to_finish.set()
    pool._pool = delayed_pool

    async def _borrow_once() -> None:
        async with pool.connection(timeout=1):
            pass

    first_checkout = asyncio.create_task(_borrow_once())
    await asyncio.wait_for(delayed_pool.release_started.wait(), timeout=1)
    second_entered = asyncio.Event()

    async def _borrow_again() -> None:
        async with pool.connection(timeout=0.25):
            second_entered.set()

    second_checkout = asyncio.create_task(_borrow_again())
    try:
        await asyncio.wait_for(second_entered.wait(), timeout=1)
        assert not first_checkout.done()
    finally:
        delayed_pool.allow_release_to_finish.set()

    await asyncio.wait_for(asyncio.gather(first_checkout, second_checkout), timeout=1)
    assert len(delayed_pool.released) == 2


@pytest.mark.asyncio
async def test_oracle_dense_failure_does_not_log_exception_text(
    monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    sentinel = "synthetic private Oracle connection detail"

    async def fail_acquire(_connection):
        raise RuntimeError(sentinel)

    monkeypatch.setattr(oracle_rag_module, "acquire_cursor", fail_acquire)

    with caplog.at_level(logging.ERROR, logger="app.core.oracle_rag"):
        with pytest.raises(oracle_rag_module.DBRetrievalError):
            await oracle_rag_module._oracle_dense_similarity_search(
                None,
                [0.1, 0.2, 0.3],
                result_limit=1,
            )

    assert "RuntimeError" in caplog.text
    assert sentinel not in caplog.text


@pytest.mark.asyncio
async def test_oracle_sparse_failure_keeps_dense_results_without_logging_error(
    monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    sentinel = "synthetic private sparse query detail"
    dense_rows = [{"id": 1, "content": "synthetic dense result"}]

    async def dense_results(*_args, **_kwargs):
        return dense_rows

    async def fail_sparse(*_args, **_kwargs):
        raise RuntimeError(sentinel)

    monkeypatch.setattr(
        oracle_rag_module, "_oracle_dense_similarity_search", dense_results
    )
    monkeypatch.setattr(oracle_rag_module, "_oracle_sparse_search", fail_sparse)

    with caplog.at_level(logging.WARNING, logger="app.core.oracle_rag"):
        rows = await oracle_rag_module._oracle_similarity_search_rows(
            None,
            [0.1, 0.2, 0.3],
            limit=1,
            filters=None,
            keyword="synthetic query",
            document_type=None,
            game_date=None,
            intent="",
            active_index_version=None,
        )

    assert rows == dense_rows
    assert "RuntimeError" in caplog.text
    assert sentinel not in caplog.text


def test_late_connection_close_tasks_are_retained_until_done() -> None:
    from app.core import oracle_rag

    async def _run() -> None:
        release = asyncio.Event()
        closed: list[str] = []

        class _Connection:
            def __init__(self, name: str) -> None:
                self.name = name

            async def close(self) -> None:
                await release.wait()
                closed.append(self.name)

        loop = asyncio.get_running_loop()
        without_owner = loop.create_future()
        without_owner.set_result(_Connection("without_owner"))
        oracle_rag._close_completed_oracle_acquire(without_owner)

        without_pool = loop.create_future()
        without_pool.set_result(_Connection("without_pool"))
        owner = oracle_rag.OracleRagPool.__new__(oracle_rag.OracleRagPool)
        owner._acquire_tasks = {}
        owner._late_acquire_tasks = {}
        owner._handled_acquire_tasks = set()
        owner._finish_late_acquire(without_pool, lambda: None)

        tasks = set(oracle_rag._connection_close_tasks)
        assert len(tasks) == 2

        release.set()
        await asyncio.gather(*tasks)
        await asyncio.sleep(0)
        assert sorted(closed) == ["without_owner", "without_pool"]
        assert not oracle_rag._connection_close_tasks

    asyncio.run(_run())
