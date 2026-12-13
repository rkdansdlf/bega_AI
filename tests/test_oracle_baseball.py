from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from app.agents.baseball_agent import BaseballStatisticsAgent
from app.core.oracle_baseball import (
    OracleBaseballPool,
    QueryDialect,
    is_oracle_baseball_connection,
)
from app.core.oracle_rag import OracleRagConnection
from app.tools.game_query import GameQueryTool

# ---------------------------------------------------------------------------
# QueryDialect
# ---------------------------------------------------------------------------


def test_postgres_dialect_bind_returns_positional_placeholder() -> None:
    dialect = QueryDialect(is_oracle=False)

    token = dialect.bind("LG")

    assert token == "%s"
    assert dialect.execute_args() == ["LG"]


def test_oracle_dialect_bind_returns_named_placeholder() -> None:
    dialect = QueryDialect(is_oracle=True)

    token = dialect.bind("LG", hint="team")

    assert token == ":team1"
    assert dialect.execute_args() == {"team1": "LG"}


def test_postgres_in_any_uses_a_single_array_bind() -> None:
    dialect = QueryDialect(is_oracle=False)

    fragment = dialect.in_any("g.home_team", ["LG", "HH", "OB"])

    assert fragment == "g.home_team = ANY(%s)"
    assert dialect.execute_args() == [["LG", "HH", "OB"]]


def test_oracle_in_any_expands_to_one_bind_per_value() -> None:
    dialect = QueryDialect(is_oracle=True)

    fragment = dialect.in_any("g.home_team", ["LG", "HH"], hint="v")

    assert fragment == "g.home_team IN (:v1, :v2)"
    assert dialect.execute_args() == {"v1": "LG", "v2": "HH"}


def test_in_any_with_no_values_matches_nothing_on_both_dialects() -> None:
    assert QueryDialect(is_oracle=False).in_any("g.home_team", []) == "1 = 0"
    assert QueryDialect(is_oracle=True).in_any("g.home_team", []) == "1 = 0"


def test_postgres_date_eq_uses_date_cast() -> None:
    dialect = QueryDialect(is_oracle=False)

    fragment = dialect.date_eq("g.game_date", "2025-10-01")

    assert fragment == "DATE(g.game_date) = %s"
    assert dialect.execute_args() == ["2025-10-01"]


def test_oracle_date_eq_uses_trunc_and_to_date() -> None:
    dialect = QueryDialect(is_oracle=True)

    fragment = dialect.date_eq("g.game_date", "2025-10-01", hint="d")

    assert fragment == "TRUNC(g.game_date) = TO_DATE(:d1, 'YYYY-MM-DD')"
    assert dialect.execute_args() == {"d1": "2025-10-01"}


def test_postgres_bind_date_is_a_plain_bind() -> None:
    dialect = QueryDialect(is_oracle=False)

    assert dialect.bind_date("2025-10-01") == "%s"
    assert dialect.execute_args() == ["2025-10-01"]


def test_oracle_bind_date_wraps_to_date() -> None:
    """Oracle has no implicit string->DATE conversion for bind variables — a
    bare bind against a DATE column raises ORA-01861. This is exactly the
    gap `BETWEEN`/`<` comparisons had before they used ``bind_date`` — only
    caught by running against a live ADB, since a fake cursor never
    validates a bind against a real DATE column."""
    dialect = QueryDialect(is_oracle=True)

    token = dialect.bind_date("2025-10-01", hint="d")

    assert token == "TO_DATE(:d1, 'YYYY-MM-DD')"
    assert dialect.execute_args() == {"d1": "2025-10-01"}


def test_postgres_limit_is_a_bound_literal() -> None:
    dialect = QueryDialect(is_oracle=False)

    assert dialect.limit(5) == "LIMIT %s"
    assert dialect.execute_args() == [5]


def test_oracle_limit_uses_fetch_first_rows_only() -> None:
    dialect = QueryDialect(is_oracle=True)

    fragment = dialect.limit(5, hint="lim")

    assert fragment == "FETCH FIRST :lim1 ROWS ONLY"
    assert dialect.execute_args() == {"lim1": 5}


def test_bind_order_matches_sql_text_order_for_postgres() -> None:
    """psycopg's %s is positional — params must line up with SQL left-to-right,
    not with the order dialect methods happen to be called in Python."""
    dialect = QueryDialect(is_oracle=False)
    home = dialect.in_any("g.home_team", ["LG"])
    away = dialect.in_any("g.away_team", ["HH"])
    sql = f"WHERE {home} AND {away}"

    assert sql == "WHERE g.home_team = ANY(%s) AND g.away_team = ANY(%s)"
    assert dialect.execute_args() == [["LG"], ["HH"]]


# ---------------------------------------------------------------------------
# is_oracle_baseball_connection / OracleBaseballPool
# ---------------------------------------------------------------------------


def test_is_oracle_baseball_connection_detects_the_shared_oracle_marker() -> None:
    assert is_oracle_baseball_connection(OracleRagConnection(object())) is True
    assert is_oracle_baseball_connection(SimpleNamespace()) is False


def test_oracle_baseball_pool_reports_closed_stats_before_open() -> None:
    pool = OracleBaseballPool("oracle+oracledb://user:pw@adb_medium", max_size=4)

    assert pool.backend == "oracle"
    assert pool.get_stats() == {"pool_open": False}


@pytest.mark.asyncio
async def test_oracle_baseball_pool_open_accepts_sync_pool_return(monkeypatch) -> None:
    import app.core.oracle_baseball as oracle_baseball

    pool = OracleBaseballPool("oracle+oracledb://user:pw@adb_medium", max_size=4)
    fake_pool = SimpleNamespace(get_stats=lambda: {"opened": True})
    calls = []

    def create_pool_async(**kwargs):
        calls.append(kwargs)
        return fake_pool

    monkeypatch.setattr(
        oracle_baseball,
        "oracledb",
        SimpleNamespace(create_pool_async=create_pool_async),
    )

    await pool.open()
    await pool.open()

    assert pool._pool is fake_pool
    assert pool.get_stats() == {"opened": True}
    assert len(calls) == 1
    assert calls[0]["max"] == 4


@pytest.mark.asyncio
async def test_oracle_baseball_pool_open_accepts_awaitable_pool_return(
    monkeypatch,
) -> None:
    import app.core.oracle_baseball as oracle_baseball

    pool = OracleBaseballPool("oracle+oracledb://user:pw@adb_medium", max_size=3)
    fake_pool = SimpleNamespace(get_stats=lambda: {"opened": True})

    async def create_pool_async(**_kwargs):
        return fake_pool

    monkeypatch.setattr(
        oracle_baseball,
        "oracledb",
        SimpleNamespace(create_pool_async=create_pool_async),
    )

    await pool.open(timeout=1)

    assert pool._pool is fake_pool


@pytest.mark.asyncio
async def test_oracle_baseball_pool_connection_timeout_closes_late_pool_open(
    monkeypatch,
) -> None:
    import app.core.oracle_baseball as oracle_baseball

    pool = OracleBaseballPool("oracle+oracledb://user:pw@adb_medium")
    fake_pool = _FakeOraclePool()
    creation_started = asyncio.Event()
    allow_creation = asyncio.Event()

    async def create_pool_async(**_kwargs):
        creation_started.set()
        try:
            await allow_creation.wait()
        except asyncio.CancelledError:
            # Model a driver factory that finishes after the caller times out.
            await allow_creation.wait()
        return fake_pool

    monkeypatch.setattr(
        oracle_baseball,
        "oracledb",
        SimpleNamespace(create_pool_async=create_pool_async),
    )

    async def checkout() -> None:
        async with pool.connection(timeout=0.01):
            pytest.fail("checkout must time out while the pool is opening")

    checkout_task = asyncio.create_task(checkout())
    await asyncio.wait_for(creation_started.wait(), timeout=0.5)
    completed, _ = await asyncio.wait({checkout_task}, timeout=0.1)
    if checkout_task not in completed:
        allow_creation.set()
        fake_pool.allow_acquire.set()
        try:
            await asyncio.wait_for(checkout_task, timeout=0.5)
        finally:
            pytest.fail("connection timeout was not applied while opening the pool")

    with pytest.raises(TimeoutError):
        await checkout_task

    assert fake_pool.close_calls == []
    allow_creation.set()
    await asyncio.wait_for(fake_pool.close_completed.wait(), timeout=0.5)
    await asyncio.wait_for(pool._activity_idle.wait(), timeout=0.5)
    assert fake_pool.close_calls == [False]
    assert pool._pool is None


@pytest.mark.asyncio
async def test_oracle_baseball_pool_open_cancellation_closes_late_pool(
    monkeypatch,
) -> None:
    import app.core.oracle_baseball as oracle_baseball

    pool = OracleBaseballPool("oracle+oracledb://user:pw@adb_medium")
    fake_pool = _FakeOraclePool()
    creation_started = asyncio.Event()
    allow_creation = asyncio.Event()

    async def create_pool_async(**_kwargs):
        creation_started.set()
        try:
            await allow_creation.wait()
        except asyncio.CancelledError:
            await allow_creation.wait()
        return fake_pool

    monkeypatch.setattr(
        oracle_baseball,
        "oracledb",
        SimpleNamespace(create_pool_async=create_pool_async),
    )
    open_task = asyncio.create_task(pool.open())
    await creation_started.wait()
    open_task.cancel()
    await asyncio.sleep(0)
    allow_creation.set()

    with pytest.raises(asyncio.CancelledError):
        await open_task
    await asyncio.wait_for(fake_pool.close_completed.wait(), timeout=0.5)
    await asyncio.wait_for(pool._activity_idle.wait(), timeout=0.5)

    assert pool._pool is None
    assert fake_pool.close_calls == [False]


@pytest.mark.asyncio
async def test_oracle_baseball_pool_open_cancellation_after_creation_closes_pool(
    monkeypatch,
) -> None:
    import app.core.oracle_baseball as oracle_baseball

    class _ControlledLifecycleLock:
        def __init__(self) -> None:
            self.lock = asyncio.Lock()
            self.acquire_count = 0
            self.publish_waiting = asyncio.Event()

        async def acquire(self) -> bool:
            self.acquire_count += 1
            if self.acquire_count == 2:
                self.publish_waiting.set()
            return await self.lock.acquire()

        def release(self) -> None:
            self.lock.release()

        def locked(self) -> bool:
            return self.lock.locked()

        async def __aenter__(self):
            await self.acquire()
            return self

        async def __aexit__(self, *_args) -> None:
            self.release()

    pool = OracleBaseballPool("oracle+oracledb://user:pw@adb_medium")
    lifecycle_lock = _ControlledLifecycleLock()
    pool._lifecycle_lock = lifecycle_lock
    fake_pool = _FakeOraclePool()
    creation_started = asyncio.Event()
    allow_creation = asyncio.Event()

    async def create_pool_async(**_kwargs):
        creation_started.set()
        await allow_creation.wait()
        return fake_pool

    monkeypatch.setattr(
        oracle_baseball,
        "oracledb",
        SimpleNamespace(create_pool_async=create_pool_async),
    )
    open_task = asyncio.create_task(pool.open())
    await creation_started.wait()
    await lifecycle_lock.lock.acquire()
    allow_creation.set()
    await lifecycle_lock.publish_waiting.wait()

    try:
        assert not open_task.done()
        open_task.cancel()
    finally:
        lifecycle_lock.lock.release()

    with pytest.raises(asyncio.CancelledError):
        await open_task
    await asyncio.wait_for(fake_pool.close_completed.wait(), timeout=0.5)
    await asyncio.wait_for(pool._activity_idle.wait(), timeout=0.5)

    assert pool._pool is None
    assert fake_pool.close_calls == [False]


@pytest.mark.asyncio
async def test_oracle_baseball_pool_open_deadline_does_not_wait_for_pool_cleanup(
    monkeypatch,
) -> None:
    import app.core.oracle_baseball as oracle_baseball

    pool = OracleBaseballPool("oracle+oracledb://user:pw@adb_medium")
    fake_pool = _DelayedCloseFakeOraclePool()
    creation_started = asyncio.Event()
    allow_creation = asyncio.Event()

    async def create_pool_async(**_kwargs):
        creation_started.set()
        await allow_creation.wait()
        return fake_pool

    remaining_values = iter((1.0, 1.0, 1.0, 0.0))
    pool._remaining = lambda _deadline: next(remaining_values)
    monkeypatch.setattr(
        oracle_baseball,
        "oracledb",
        SimpleNamespace(create_pool_async=create_pool_async),
    )
    open_task = asyncio.create_task(pool.open(timeout=1))

    try:
        await creation_started.wait()
        allow_creation.set()
        completed, _ = await asyncio.wait({open_task}, timeout=0.5)
        assert open_task in completed, "expired open waited for pool cleanup"
        with pytest.raises(TimeoutError):
            await open_task
        await asyncio.wait_for(fake_pool.close_started.wait(), timeout=0.5)
        assert not fake_pool.close_completed.is_set()
    finally:
        allow_creation.set()
        fake_pool.allow_close.set()
        if not open_task.done():
            await asyncio.gather(open_task, return_exceptions=True)

    await asyncio.wait_for(fake_pool.close_completed.wait(), timeout=0.5)
    await asyncio.wait_for(pool._activity_idle.wait(), timeout=0.5)
    assert pool._pool is None


@pytest.mark.asyncio
async def test_oracle_baseball_pool_close_times_out_while_pool_open_is_pending(
    monkeypatch,
) -> None:
    import app.core.oracle_baseball as oracle_baseball

    pool = OracleBaseballPool("oracle+oracledb://user:pw@adb_medium")
    fake_pool = _FakeOraclePool()
    creation_started = asyncio.Event()
    allow_creation = asyncio.Event()

    async def create_pool_async(**_kwargs):
        creation_started.set()
        await allow_creation.wait()
        return fake_pool

    monkeypatch.setattr(
        oracle_baseball,
        "oracledb",
        SimpleNamespace(create_pool_async=create_pool_async),
    )
    open_task = asyncio.create_task(pool.open())
    await asyncio.wait_for(creation_started.wait(), timeout=0.5)

    try:
        close_task = asyncio.create_task(pool.close(timeout=0.01))
        completed, _ = await asyncio.wait({close_task}, timeout=0.1)
        assert close_task in completed, "close waited beyond its deadline"
        with pytest.raises(TimeoutError):
            await close_task
        assert pool._pool is None

        allow_creation.set()
        with pytest.raises(RuntimeError, match="closed while opening"):
            await open_task
        await asyncio.wait_for(fake_pool.close_completed.wait(), timeout=0.5)
        await asyncio.wait_for(pool._activity_idle.wait(), timeout=0.5)
        assert pool._pool is None
    finally:
        allow_creation.set()
        if not open_task.done():
            await asyncio.gather(open_task, return_exceptions=True)


class _FakeOraclePool:
    def __init__(self) -> None:
        self.connection = _FakePooledConnection()
        self.acquire_started = asyncio.Event()
        self.acquire_completed = asyncio.Event()
        self.allow_acquire = asyncio.Event()
        self.released: list[object] = []
        self.release_completed = asyncio.Event()
        self.close_calls: list[bool] = []
        self.close_completed = asyncio.Event()

    async def acquire(self) -> object:
        self.acquire_started.set()
        try:
            await self.allow_acquire.wait()
        except asyncio.CancelledError:
            # Model a driver acquire that completes after caller cancellation.
            await self.allow_acquire.wait()
        self.acquire_completed.set()
        return self.connection

    async def release(self, connection: object) -> None:
        self.released.append(connection)
        self.release_completed.set()

    async def close(self, *, force: bool = False) -> None:
        self.close_calls.append(force)
        self.close_completed.set()


class _FakePooledConnection:
    def __init__(self) -> None:
        self.close_calls = 0
        self.close_completed = asyncio.Event()

    async def close(self) -> None:
        self.close_calls += 1
        self.close_completed.set()


class _ImmediateFakeOraclePool(_FakeOraclePool):
    async def acquire(self) -> object:
        self.acquire_started.set()
        return self.connection


class _DelayedCloseFakeOraclePool(_FakeOraclePool):
    def __init__(self) -> None:
        super().__init__()
        self.close_started = asyncio.Event()
        self.allow_close = asyncio.Event()

    async def close(self, *, force: bool = False) -> None:
        self.close_calls.append(force)
        self.close_started.set()
        await self.allow_close.wait()
        self.close_completed.set()


class _FailOnceCloseFakeOraclePool(_ImmediateFakeOraclePool):
    async def close(self, *, force: bool = False) -> None:
        self.close_calls.append(force)
        if len(self.close_calls) == 1:
            raise RuntimeError("synthetic driver close failure")
        self.close_completed.set()


class _TimeoutOnceCloseFakeOraclePool(_ImmediateFakeOraclePool):
    async def close(self, *, force: bool = False) -> None:
        self.close_calls.append(force)
        if len(self.close_calls) == 1:
            raise TimeoutError("synthetic driver close timeout")
        self.close_completed.set()


@pytest.mark.asyncio
async def test_oracle_baseball_pool_connection_timeout_covers_acquire_and_releases_late_result() -> (
    None
):
    pool = OracleBaseballPool("oracle+oracledb://user:pw@adb_medium")
    fake_pool = _FakeOraclePool()
    pool._pool = fake_pool

    async def checkout() -> None:
        async with pool.connection(timeout=0.01):
            pytest.fail("checkout must time out before yielding a late connection")

    checkout_task = asyncio.create_task(checkout())
    await fake_pool.acquire_started.wait()
    completed, _ = await asyncio.wait({checkout_task}, timeout=0.1)
    if checkout_task not in completed:
        fake_pool.allow_acquire.set()
        await checkout_task
        pytest.fail("connection timeout was not applied to pool.acquire()")

    with pytest.raises(TimeoutError):
        await checkout_task

    assert fake_pool.released == []
    fake_pool.allow_acquire.set()
    await asyncio.wait_for(fake_pool.release_completed.wait(), timeout=0.5)
    assert fake_pool.released == [fake_pool.connection]


@pytest.mark.asyncio
async def test_oracle_baseball_pool_connection_cancellation_releases_late_result() -> (
    None
):
    pool = OracleBaseballPool("oracle+oracledb://user:pw@adb_medium")
    fake_pool = _FakeOraclePool()
    pool._pool = fake_pool

    async def checkout() -> None:
        async with pool.connection():
            pytest.fail("a cancelled checkout must not yield its late connection")

    checkout_task = asyncio.create_task(checkout())
    await fake_pool.acquire_started.wait()
    checkout_task.cancel()
    await asyncio.sleep(0)

    assert fake_pool.released == []
    fake_pool.allow_acquire.set()
    with pytest.raises(asyncio.CancelledError):
        await checkout_task
    await asyncio.wait_for(fake_pool.release_completed.wait(), timeout=0.5)
    await asyncio.wait_for(pool._activity_idle.wait(), timeout=0.5)
    assert fake_pool.released == [fake_pool.connection]


@pytest.mark.asyncio
async def test_oracle_baseball_pool_connection_cancellation_after_acquire_releases_result() -> (
    None
):
    pool = OracleBaseballPool("oracle+oracledb://user:pw@adb_medium")
    fake_pool = _FakeOraclePool()
    pool._pool = fake_pool

    class _ObservedLock:
        def __init__(self) -> None:
            self.lock = asyncio.Lock()
            self.observe_next_acquire = False
            self.next_acquire_started = asyncio.Event()

        async def acquire(self) -> bool:
            if self.observe_next_acquire:
                self.observe_next_acquire = False
                self.next_acquire_started.set()
            return await self.lock.acquire()

        def release(self) -> None:
            self.lock.release()

        def locked(self) -> bool:
            return self.lock.locked()

        async def __aenter__(self):
            await self.acquire()
            return self

        async def __aexit__(self, *_args: object) -> None:
            self.release()

    observed_lock = _ObservedLock()
    pool._lifecycle_lock = observed_lock

    async def checkout() -> None:
        async with pool.connection():
            pytest.fail("cancelled checkout must not yield its acquired connection")

    checkout_task = asyncio.create_task(checkout())
    await fake_pool.acquire_started.wait()
    await observed_lock.lock.acquire()
    observed_lock.observe_next_acquire = True
    fake_pool.allow_acquire.set()
    await observed_lock.next_acquire_started.wait()

    checkout_task.cancel()
    await asyncio.sleep(0)
    observed_lock.release()

    with pytest.raises(asyncio.CancelledError):
        await checkout_task
    await asyncio.wait_for(fake_pool.release_completed.wait(), timeout=0.5)
    await asyncio.wait_for(pool._activity_idle.wait(), timeout=0.5)

    assert fake_pool.released == [fake_pool.connection]


@pytest.mark.asyncio
async def test_oracle_baseball_pool_open_deadline_covers_initial_lifecycle_lock() -> (
    None
):
    pool = OracleBaseballPool("oracle+oracledb://user:pw@adb_medium")
    pool._pool = _ImmediateFakeOraclePool()
    await pool._lifecycle_lock.acquire()

    open_task = asyncio.create_task(pool.open(timeout=0.01))
    completed, _ = await asyncio.wait({open_task}, timeout=0.1)
    completed_before_release = open_task in completed
    pool._lifecycle_lock.release()

    with pytest.raises(TimeoutError):
        await open_task
    assert completed_before_release


@pytest.mark.asyncio
async def test_oracle_baseball_pool_connection_deadline_covers_lifecycle_lock() -> None:
    pool = OracleBaseballPool("oracle+oracledb://user:pw@adb_medium")
    pool._pool = _ImmediateFakeOraclePool()
    await pool._lifecycle_lock.acquire()

    async def checkout() -> None:
        async with pool.connection(timeout=0.01):
            pytest.fail("checkout must time out while waiting on lifecycle state")

    checkout_task = asyncio.create_task(checkout())
    completed, _ = await asyncio.wait({checkout_task}, timeout=0.1)
    completed_before_release = checkout_task in completed
    pool._lifecycle_lock.release()

    with pytest.raises(TimeoutError):
        await checkout_task
    assert completed_before_release


@pytest.mark.asyncio
async def test_oracle_baseball_pool_close_deadline_covers_lifecycle_lock() -> None:
    pool = OracleBaseballPool("oracle+oracledb://user:pw@adb_medium")
    pool._pool = _ImmediateFakeOraclePool()
    await pool._lifecycle_lock.acquire()

    close_task = asyncio.create_task(pool.close(timeout=0.01))
    completed, _ = await asyncio.wait({close_task}, timeout=0.1)
    completed_before_release = close_task in completed
    pool._lifecycle_lock.release()

    with pytest.raises(TimeoutError):
        await close_task
    assert completed_before_release
    assert pool._pool is not None


@pytest.mark.asyncio
async def test_oracle_baseball_pool_close_schedules_force_cleanup_if_deadline_lock_is_contended() -> (
    None
):
    class _LockHoldingIdleSignal:
        def __init__(self, lifecycle_lock: asyncio.Lock) -> None:
            self.lifecycle_lock = lifecycle_lock
            self.lock_acquired = asyncio.Event()

        def is_set(self) -> bool:
            return False

        async def wait(self) -> None:
            await self.lifecycle_lock.acquire()
            self.lock_acquired.set()
            await asyncio.Future()

    pool = OracleBaseballPool("oracle+oracledb://user:pw@adb_medium")
    fake_pool = _ImmediateFakeOraclePool()
    pool._pool = fake_pool
    pool._active = 1
    pool._activity_idle = _LockHoldingIdleSignal(pool._lifecycle_lock)

    close_task = asyncio.create_task(pool.close(timeout=0.01))
    await pool._activity_idle.lock_acquired.wait()
    with pytest.raises(TimeoutError):
        await close_task

    assert pool._pool is fake_pool
    assert fake_pool.close_calls == []

    pool._lifecycle_lock.release()
    await asyncio.wait_for(fake_pool.close_completed.wait(), timeout=0.5)

    assert fake_pool.close_calls == [True]
    assert pool._pool is None


@pytest.mark.asyncio
async def test_oracle_baseball_pool_connection_timeout_covers_pool_open_lock(
    monkeypatch,
) -> None:
    import app.core.oracle_baseball as oracle_baseball

    pool = OracleBaseballPool("oracle+oracledb://user:pw@adb_medium")
    fake_pool = _ImmediateFakeOraclePool()
    factory_calls = 0

    def create_pool_async(**_kwargs):
        nonlocal factory_calls
        factory_calls += 1
        return fake_pool

    monkeypatch.setattr(
        oracle_baseball,
        "oracledb",
        SimpleNamespace(create_pool_async=create_pool_async),
    )
    await pool._open_lock.acquire()

    async def checkout() -> None:
        async with pool.connection(timeout=0.01):
            pytest.fail("checkout must time out while waiting to open the pool")

    checkout_task = asyncio.create_task(checkout())
    completed, _ = await asyncio.wait({checkout_task}, timeout=0.1)
    if checkout_task not in completed:
        pool._open_lock.release()
        await checkout_task
        pytest.fail("connection timeout was not applied while waiting for open lock")

    with pytest.raises(TimeoutError):
        await checkout_task
    assert factory_calls == 0
    pool._open_lock.release()


@pytest.mark.asyncio
async def test_oracle_baseball_pool_close_waits_for_checked_out_connection() -> None:
    pool = OracleBaseballPool("oracle+oracledb://user:pw@adb_medium")
    fake_pool = _ImmediateFakeOraclePool()
    pool._pool = fake_pool

    async with pool.connection() as connection:
        assert connection.raw_connection is fake_pool.connection
        close_task = asyncio.create_task(pool.close(timeout=0.5))
        await asyncio.sleep(0)
        assert fake_pool.close_calls == []

    await close_task

    assert fake_pool.released == [fake_pool.connection]
    assert fake_pool.close_calls == [False]


@pytest.mark.asyncio
async def test_oracle_baseball_pool_close_timeout_force_closes_checked_out_connection() -> (
    None
):
    pool = OracleBaseballPool("oracle+oracledb://user:pw@adb_medium")
    fake_pool = _ImmediateFakeOraclePool()
    pool._pool = fake_pool

    async with pool.connection():
        with pytest.raises(TimeoutError):
            await pool.close(timeout=0.01)
        await fake_pool.close_completed.wait()
        assert fake_pool.close_calls == [True]
        assert fake_pool.released == []

    assert fake_pool.released == []
    assert fake_pool.connection.close_calls == 1


@pytest.mark.asyncio
async def test_oracle_baseball_pool_close_forces_and_closes_late_acquire() -> None:
    pool = OracleBaseballPool("oracle+oracledb://user:pw@adb_medium")
    fake_pool = _FakeOraclePool()
    pool._pool = fake_pool

    async def checkout() -> None:
        async with pool.connection():
            pytest.fail("a forced-closed pool must not yield a late connection")

    checkout_task = asyncio.create_task(checkout())
    await fake_pool.acquire_started.wait()

    with pytest.raises(TimeoutError):
        await pool.close(timeout=0.01)
    await asyncio.wait_for(fake_pool.close_completed.wait(), timeout=0.5)
    assert fake_pool.close_calls == [True]

    fake_pool.allow_acquire.set()
    with pytest.raises(RuntimeError, match="closed during acquire"):
        await checkout_task
    await asyncio.wait_for(fake_pool.connection.close_completed.wait(), timeout=0.5)

    assert fake_pool.released == []
    assert fake_pool.connection.close_calls == 1


@pytest.mark.asyncio
async def test_oracle_baseball_pool_close_cancellation_during_pool_close_is_retryable() -> (
    None
):
    pool = OracleBaseballPool("oracle+oracledb://user:pw@adb_medium")
    fake_pool = _DelayedCloseFakeOraclePool()
    pool._pool = fake_pool

    close_task = asyncio.create_task(pool.close(timeout=1))
    await asyncio.wait_for(fake_pool.close_started.wait(), timeout=0.5)
    assert pool._pool is None

    close_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await close_task
    assert pool._pool is fake_pool

    fake_pool.allow_close.set()
    await pool.close(timeout=1)

    assert fake_pool.close_calls == [False]
    assert fake_pool.close_completed.is_set()


@pytest.mark.asyncio
async def test_oracle_baseball_pool_close_timeout_covers_driver_close_and_can_retry() -> (
    None
):
    pool = OracleBaseballPool("oracle+oracledb://user:pw@adb_medium")
    fake_pool = _DelayedCloseFakeOraclePool()
    pool._pool = fake_pool

    close_task = asyncio.create_task(pool.close(timeout=0.01))
    await asyncio.wait_for(fake_pool.close_started.wait(), timeout=0.5)
    with pytest.raises(TimeoutError):
        await close_task

    assert pool._pool is fake_pool
    assert pool._closing is True
    assert pool._pool_close_task is not None
    assert fake_pool.close_calls == [False]

    with pytest.raises(TimeoutError):
        await pool.close(timeout=0.01)
    assert fake_pool.close_calls == [False]

    fake_pool.allow_close.set()
    await pool.close(timeout=0.5)
    assert pool._pool is None
    assert pool._closing is False
    assert fake_pool.close_calls == [False]
    assert fake_pool.close_completed.is_set()


@pytest.mark.asyncio
async def test_oracle_baseball_pool_restores_state_after_driver_close_timeout() -> None:
    pool = OracleBaseballPool("oracle+oracledb://user:pw@adb_medium")
    fake_pool = _TimeoutOnceCloseFakeOraclePool()
    pool._pool = fake_pool

    with pytest.raises(TimeoutError, match="synthetic driver close timeout"):
        await pool.close(timeout=0.5)

    assert pool._pool is fake_pool
    assert pool._closing is False
    assert pool._pool_close_task is None

    await pool.close(timeout=0.5)

    assert pool._pool is None
    assert fake_pool.close_calls == [False, False]
    assert fake_pool.close_completed.is_set()


@pytest.mark.asyncio
async def test_oracle_baseball_pool_restores_state_after_driver_close_failure() -> None:
    pool = OracleBaseballPool("oracle+oracledb://user:pw@adb_medium")
    fake_pool = _FailOnceCloseFakeOraclePool()
    pool._pool = fake_pool

    with pytest.raises(RuntimeError, match="synthetic driver close failure"):
        await pool.close(timeout=0.5)

    assert pool._pool is fake_pool
    assert pool._closing is False
    assert pool._pool_close_task is None

    await pool.close(timeout=0.5)

    assert pool._pool is None
    assert pool._closing is False
    assert fake_pool.close_calls == [False, False]
    assert fake_pool.close_completed.is_set()


@pytest.mark.asyncio
async def test_oracle_baseball_pool_close_cancellation_while_draining_is_retryable() -> (
    None
):
    pool = OracleBaseballPool("oracle+oracledb://user:pw@adb_medium")
    fake_pool = _ImmediateFakeOraclePool()
    pool._pool = fake_pool

    async with pool.connection():
        close_task = asyncio.create_task(pool.close(timeout=1))
        await asyncio.sleep(0)
        assert pool._closing is True
        close_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await close_task
        assert pool._pool is fake_pool
        assert pool._closing is False
        assert fake_pool.close_calls == []

    await pool.close(timeout=1)

    assert fake_pool.close_calls == [False]
    assert fake_pool.released == [fake_pool.connection]
    assert fake_pool.close_completed.is_set()


# ---------------------------------------------------------------------------
# GameQueryTool against a fake Oracle connection
# ---------------------------------------------------------------------------


class _FakeOracleCursor:
    def __init__(self, rows: list[tuple], names: list[str]) -> None:
        self.rows = rows
        self.description = [(name,) for name in names]
        self.executed: list[tuple[str, object]] = []

    async def execute(self, sql: str, params=None) -> None:  # noqa: ANN001
        self.executed.append((sql, params))

    async def fetchall(self):
        return self.rows

    async def fetchone(self):
        return self.rows[0] if self.rows else None

    async def close(self) -> None:
        return None


class _FakeOracleRawConnection:
    def __init__(self, cursor: _FakeOracleCursor) -> None:
        self._cursor = cursor

    def cursor(self):
        # oracledb's real AsyncConnection.cursor() is a plain method, not a
        # coroutine (confirmed against a live ADB with oracledb 4.0.2) — an
        # async fake here would mask the exact bug that shipped once.
        return self._cursor


class _FakePostgresCursor:
    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows
        self.executed: list[tuple[str, object]] = []

    async def execute(self, sql: str, params=None) -> None:  # noqa: ANN001
        self.executed.append((sql, params))

    async def fetchall(self):
        return self.rows

    async def close(self) -> None:
        return None


class _FakePostgresConnection:
    def __init__(self, cursor: _FakePostgresCursor) -> None:
        self._cursor = cursor

    def cursor(self, *, row_factory=None):  # noqa: ANN001
        return self._cursor


def _postgres_game_query_tool(
    rows: list[dict],
) -> tuple[GameQueryTool, _FakePostgresCursor]:
    cursor = _FakePostgresCursor(rows)
    tool = GameQueryTool(_FakePostgresConnection(cursor))
    tool._mapping_load_pending = False
    return tool, cursor


def _oracle_game_query_tool(
    rows: list[tuple], names: list[str]
) -> tuple[GameQueryTool, _FakeOracleCursor]:
    cursor = _FakeOracleCursor(rows, names)
    raw_connection = _FakeOracleRawConnection(cursor)
    tool = GameQueryTool(OracleRagConnection(raw_connection))
    tool._mapping_load_pending = False  # skip the team-mapping DB round trip
    return tool, cursor


@pytest.mark.asyncio
async def test_game_query_tool_detects_an_oracle_connection() -> None:
    tool, _ = _oracle_game_query_tool([], [])

    assert tool._is_oracle is True


@pytest.mark.asyncio
async def test_get_games_by_date_builds_oracle_sql_and_maps_rows_to_dicts() -> None:
    columns = [
        "game_id",
        "game_date",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
        "game_status",
        "stadium",
        "winning_team",
        "home_pitcher",
        "away_pitcher",
    ]
    row = ("G1", "2025-10-01", "LG", "HH", 5, 2, "COMPLETED", "잠실", "LG", "P1", "P2")
    tool, cursor = _oracle_game_query_tool([row], columns)

    result = await tool.get_games_by_date("2025-10-01")

    assert result["found"] is True
    assert result["games"][0]["game_id"] == "G1"
    assert result["games"][0][
        "home_team_name"
    ]  # `_format_game_response` ran on a plain dict

    sql, params = cursor.executed[0]
    assert "TO_DATE(:d1, 'YYYY-MM-DD')" in sql
    assert "= ANY(" not in sql
    assert isinstance(params, dict)
    assert params == {"d1": "2025-10-01"}


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_date", ["2026-02-30", "2026-2-03", "2026-W09-1"])
async def test_get_games_by_date_rejects_invalid_date_before_any_database_access(
    invalid_date: str,
) -> None:
    tool, cursor = _oracle_game_query_tool([], [])
    tool._mapping_load_pending = True

    async def unexpected_mapping_load() -> None:
        raise AssertionError("invalid game date must be rejected before DB access")

    tool._load_team_mappings = unexpected_mapping_load

    result = await tool.get_games_by_date(invalid_date)

    assert result["error"].startswith("INVALID_GAME_DATE:")
    assert result["games"] == []
    assert tool._mapping_load_pending is True
    assert cursor.executed == []


@pytest.mark.asyncio
async def test_get_team_recent_games_expands_any_into_oracle_in_list_and_binds_limit() -> (
    None
):
    tool, cursor = _oracle_game_query_tool([], [])
    tool.get_team_variants = lambda *_args, **_kwargs: ["LG", "엘지"]  # noqa: ARG005

    await tool.get_team_recent_games("LG", limit=3)

    sql, params = cursor.executed[0]
    assert "IN (:v1, :v2)" in sql
    assert "IN (:v3, :v4)" in sql
    assert "FETCH FIRST :lim" in sql
    assert 3 in params.values()
    assert isinstance(params, dict)


@pytest.mark.asyncio
async def test_get_head_to_head_keeps_case_and_where_binds_in_sql_order() -> None:
    tool, cursor = _oracle_game_query_tool([], [])
    tool.get_team_variants = lambda team, *_a, **_k: [team]  # noqa: ARG005

    await tool.get_head_to_head("LG", "HH", year=2025, limit=5)

    sql, params = cursor.executed[0]
    # CASE renders before WHERE in the SELECT, so its binds must be registered
    # first — this is the exact ordering bug class positional `%s` binding
    # would hit if the two were built out of sequence.
    case_index = sql.index("CASE")
    where_index = sql.index("WHERE")
    assert case_index < where_index
    assert isinstance(params, dict)


@pytest.mark.asyncio
async def test_get_schedule_wraps_between_dates_in_to_date() -> None:
    """Regression test: BETWEEN used a bare bind for the two date literals
    before ``bind_date`` existed, which raises ORA-01861 against a real
    Oracle DATE column — confirmed against a live ADB, not reproducible with
    a fake cursor since nothing there validates bind types."""
    tool, cursor = _oracle_game_query_tool([], [])

    result = await tool.get_schedule("2026-07-20", "2026-07-21")

    sql, params = cursor.executed[0]
    assert "BETWEEN TO_DATE(:d1, 'YYYY-MM-DD') AND TO_DATE(:d2, 'YYYY-MM-DD')" in sql
    assert params == {"d1": "2026-07-20", "d2": "2026-07-21", "lim3": 501}
    assert "FETCH FIRST :lim3 ROWS ONLY" in sql
    assert result["truncated"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("start_date", "end_date"),
    [
        ("2026-2-01", "2026-02-02"),
        ("2026-W05-1", "2026-02-02"),
        ("2026-02-30", "2026-03-01"),
        ("2026-02-02", "2026-02-01"),
    ],
)
async def test_get_schedule_rejects_invalid_iso_or_reversed_range_before_query(
    start_date: str, end_date: str
) -> None:
    tool, cursor = _oracle_game_query_tool([], [])

    result = await tool.get_schedule(start_date, end_date)

    assert result["error"].startswith("INVALID_SCHEDULE_RANGE:")
    assert result["games"] == []
    assert result["truncated"] is False
    assert cursor.executed == []


@pytest.mark.asyncio
async def test_get_schedule_rejects_more_than_31_calendar_days_before_query() -> None:
    tool, cursor = _oracle_game_query_tool([], [])

    result = await tool.get_schedule("2026-01-01", "2026-02-01")

    assert result["error"].startswith("SCHEDULE_RANGE_TOO_WIDE:")
    assert cursor.executed == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("start_date", "end_date", "error_prefix"),
    [
        ("2026-02-30", "2026-03-01", "INVALID_SCHEDULE_RANGE:"),
        ("2026-01-01", "2026-02-01", "SCHEDULE_RANGE_TOO_WIDE:"),
    ],
)
async def test_get_schedule_rejects_range_before_pending_team_mapping_load(
    start_date: str, end_date: str, error_prefix: str
) -> None:
    tool, cursor = _oracle_game_query_tool([], [])
    tool._mapping_load_pending = True

    async def unexpected_mapping_load() -> None:
        raise AssertionError("invalid schedule range must not load team mappings")

    tool._load_team_mappings = unexpected_mapping_load

    result = await tool.get_schedule(start_date, end_date)

    assert result["error"].startswith(error_prefix)
    assert tool._mapping_load_pending is True
    assert cursor.executed == []


@pytest.mark.asyncio
async def test_get_schedule_accepts_31_calendar_days() -> None:
    tool, cursor = _oracle_game_query_tool([], [])

    result = await tool.get_schedule("2026-01-01", "2026-01-31")

    assert result["error"] is None
    assert len(cursor.executed) == 1
    assert cursor.executed[0][1] == {
        "d1": "2026-01-01",
        "d2": "2026-01-31",
        "lim3": 501,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("row_count", "expected_truncated"),
    [(500, False), (501, True)],
)
async def test_get_schedule_returns_at_most_500_rows_and_marks_truncation(
    row_count: int, expected_truncated: bool
) -> None:
    names = [
        "game_id",
        "game_date",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
        "game_status",
        "stadium",
        "winning_team",
    ]
    rows = [
        (f"G{index}", "2026-07-20", "LG", "HH", 0, 0, "SCHEDULED", None, None)
        for index in range(row_count)
    ]
    tool, cursor = _oracle_game_query_tool(rows, names)

    result = await tool.get_schedule("2026-07-20", "2026-07-21")

    assert len(cursor.executed) == 1
    assert result["found"] is True
    assert result["total_games"] == 500
    assert len(result["games"]) == 500
    assert result["truncated"] is expected_truncated


@pytest.mark.asyncio
async def test_get_schedule_uses_postgres_binds_and_501_row_probe() -> None:
    rows = [
        {
            "game_id": f"G{index}",
            "game_date": "2026-07-20",
            "home_team": "LG",
            "away_team": "HH",
            "home_score": 0,
            "away_score": 0,
            "game_status": "SCHEDULED",
            "stadium": None,
            "winning_team": None,
        }
        for index in range(501)
    ]
    tool, cursor = _postgres_game_query_tool(rows)

    result = await tool.get_schedule("2026-07-20", "2026-07-21")

    sql, params = cursor.executed[0]
    assert "g.game_date BETWEEN %s AND %s" in sql
    assert "LIMIT %s" in sql
    assert params == ["2026-07-20", "2026-07-21", 501]
    assert len(result["games"]) == 500
    assert result["total_games"] == 500
    assert result["truncated"] is True


@pytest.mark.asyncio
async def test_get_head_to_head_wraps_as_of_game_date_in_to_date() -> None:
    tool, cursor = _oracle_game_query_tool([], [])
    tool.get_team_variants = lambda team, *_a, **_k: [team]  # noqa: ARG005

    await tool.get_head_to_head("LG", "HH", limit=5, as_of_game_date="2026-07-01")

    sql, params = cursor.executed[0]
    assert "g.game_date < TO_DATE(" in sql
    assert "2026-07-01" in params.values()
    assert "FETCH FIRST" in sql


@pytest.mark.asyncio
async def test_team_last_game_searches_all_competitions_for_the_requested_team() -> (
    None
):
    columns = [
        "game_id",
        "game_date",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
        "game_status",
        "stadium",
        "league_type_code",
    ]
    row = (
        "SYNTHETIC-POSTSEASON-2",
        "2026-10-24",
        "LG",
        "SS",
        4,
        2,
        "DRAW",
        "Synthetic Stadium",
        7,
    )
    tool, cursor = _oracle_game_query_tool([row], columns)
    tool.get_team_variants = lambda *_args, **_kwargs: ["LG", "엘지"]

    result = await tool.get_team_last_game_date("LG", 2026, "all")

    assert result["found"] is True
    assert result["game"]["game_id"] == "SYNTHETIC-POSTSEASON-2"
    assert result["last_game_date"] == "2026-10-24"
    assert result["league_type_code"] == 7

    sql, params = cursor.executed[0]
    assert "ks.season_year = :p1" in sql
    assert "ks.league_type_code =" not in sql
    assert "g.home_team IN (:v2, :v3)" in sql
    assert "g.away_team IN (:v4, :v5)" in sql
    assert "UPPER(TRIM(COALESCE(g.game_status, ''))) IN" in sql
    assert "'COMPLETED'" in sql
    assert "'DRAW'" in sql
    assert "'FINAL'" in sql
    assert "ORDER BY g.game_date DESC, g.game_id DESC" in sql
    assert "FETCH FIRST :lim6 ROWS ONLY" in sql
    assert params == {
        "p1": 2026,
        "v2": "LG",
        "v3": "엘지",
        "v4": "LG",
        "v5": "엘지",
        "lim6": 1,
    }


@pytest.mark.asyncio
async def test_team_last_game_returns_manual_data_contract_when_team_has_no_game() -> (
    None
):
    tool, _ = _oracle_game_query_tool([], [])
    tool.get_team_variants = lambda *_args, **_kwargs: ["LG"]
    agent = object.__new__(BaseballStatisticsAgent)
    agent.game_query_tool = tool

    result = await agent._tool_get_team_last_game("LG", 2026)

    assert result.success is False
    assert result.data["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert result.data["manual_data_required"]["required_fields"] == [
        "team_id",
        "game_id",
        "game_date",
        "league_type_code",
        "completed_game_result",
    ]
    assert "MANUAL_BASEBALL_DATA_REQUIRED" in result.message


def test_team_last_game_renderer_does_not_fall_back_without_matching_game() -> None:
    agent = object.__new__(BaseballStatisticsAgent)

    assert (
        agent._build_team_last_game_date_chat_answer(
            {"team_name": "LG", "year": 2026, "last_game_date": "2026-10-24"}
        )
        is None
    )


def test_player_game_performance_requires_internal_data_instead_of_mock_records() -> (
    None
):
    tool, cursor = _oracle_game_query_tool([], [])
    agent = object.__new__(BaseballStatisticsAgent)
    agent.game_query_tool = tool

    result = agent._tool_get_player_game_performance(
        "SYNTHETIC_PLAYER", date="2025-04-01", recent_games=5
    )

    assert result.success is False
    assert result.data["error"] == "MANUAL_BASEBALL_DATA_REQUIRED"
    assert result.data["performances"] == []
    assert result.data["is_in_lineup_today"] is None
    assert result.data["found"] is False
    assert result.data["total_games"] == 0
    assert "경기 ID와 기준일" in result.message
    assert cursor.executed == []
