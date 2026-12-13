"""Oracle-backed baseball read boundary.

The crawler (KBO_playwright) owns the baseball tables in both PostgreSQL and
Oracle ADB — same columns, same shapes, different SQL dialect. So unlike RAG
(where the Oracle path uses a genuinely different storage model — native
VECTOR vs. pgvector — see ``oracle_rag.py``), baseball reads only need their
*SQL text* translated: array-membership binds, ``LIMIT``, and date truncation
differ between psycopg and oracledb, but the tables and business logic do
not. That is why this module holds a small dialect-aware query builder
instead of a parallel set of query functions — duplicating ~700 lines of
``GameQueryTool`` per dialect would drift the two copies apart.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from contextlib import asynccontextmanager
from time import monotonic
from typing import Any, AsyncIterator, Sequence

from .oracle_rag import (
    OracleRagConnection,
    _oracle_connect_args,
    is_oracle_rag_connection,
)

try:
    import oracledb
except ModuleNotFoundError:  # pragma: no cover
    oracledb = None  # type: ignore[assignment]

# Re-exported so callers only need one import for "is this connection Oracle".
# The check itself (``connection.backend == "oracle"``) isn't RAG-specific;
# ``oracle_rag.py`` just happens to be where the marker was defined first.
is_oracle_baseball_connection = is_oracle_rag_connection
_logger = logging.getLogger(__name__)


class OracleBaseballPool:
    """Lazy async connection pool for the Oracle baseball datasource.

    Mirrors ``OracleRagPool``'s lifecycle shape exactly (same ``open``/
    ``connection``/``close``/``get_stats`` contract) so ``deps.py`` can treat
    both the RAG and baseball Oracle pools identically. Kept as a separate
    class rather than a shared one so the two domains can size and fail
    independently — a baseball ADB outage should not touch RAG capacity.
    """

    backend = "oracle"

    def __init__(self, conninfo: str, *, max_size: int = 6) -> None:
        self.conninfo = conninfo
        self.max_size = max(1, int(max_size))
        self._pool: Any = None
        self._open_lock = asyncio.Lock()
        self._close_lock = asyncio.Lock()
        self._lifecycle_lock = asyncio.Lock()
        self._activity_idle = asyncio.Event()
        self._activity_idle.set()
        self._active = 0
        self._closing = False
        self._closing_pool: Any = None
        self._pool_close_task: asyncio.Task[None] | None = None
        self._generation = 0
        self._background_tasks: set[asyncio.Future[Any]] = set()

    @staticmethod
    def _deadline(timeout: float | None) -> float | None:
        return None if timeout is None else monotonic() + max(0.0, timeout)

    @staticmethod
    def _remaining(deadline: float | None) -> float | None:
        return None if deadline is None else max(0.0, deadline - monotonic())

    async def _acquire_lock(self, lock: asyncio.Lock, deadline: float | None) -> None:
        remaining = self._remaining(deadline)
        if remaining is None:
            await lock.acquire()
        elif remaining <= 0:
            raise TimeoutError("Oracle baseball pool operation timed out")
        else:
            await asyncio.wait_for(lock.acquire(), timeout=remaining)

    @asynccontextmanager
    async def _hold_lifecycle_lock(self, deadline: float | None) -> AsyncIterator[None]:
        remaining = self._remaining(deadline)
        if remaining is None:
            await self._lifecycle_lock.acquire()
        elif remaining == 0:
            if self._lifecycle_lock.locked():
                raise TimeoutError("Oracle baseball pool operation timed out")
            await self._lifecycle_lock.acquire()
        else:
            await asyncio.wait_for(self._lifecycle_lock.acquire(), timeout=remaining)
        try:
            yield
        finally:
            self._lifecycle_lock.release()

    def _track_background_task(self, task: asyncio.Future[Any]) -> None:
        self._background_tasks.add(task)

        def on_done(completed: asyncio.Future[Any]) -> None:
            self._background_tasks.discard(completed)
            if completed.cancelled():
                return
            error = completed.exception()
            if error is not None:
                _logger.error(
                    "Oracle baseball pool cleanup failed",
                    exc_info=(type(error), error, error.__traceback__),
                )

        task.add_done_callback(on_done)

    def _start_activity_locked(self) -> None:
        self._active += 1
        self._activity_idle.clear()

    async def _finish_activity(self) -> None:
        async with self._lifecycle_lock:
            self._active -= 1
            if self._active == 0:
                self._activity_idle.set()

    @staticmethod
    async def _close_pool(pool: Any, *, force: bool = False) -> None:
        result = pool.close(force=True) if force else pool.close()
        if inspect.isawaitable(result):
            await result

    async def _close_pool_with_state(self, pool: Any, *, force: bool) -> None:
        task = asyncio.current_task()
        try:
            await self._close_pool(pool, force=force)
        except BaseException:
            async with self._lifecycle_lock:
                if self._pool_close_task is task:
                    self._pool = pool
                    self._closing_pool = None
                    self._pool_close_task = None
                    self._closing = False
            raise
        else:
            async with self._lifecycle_lock:
                if self._pool_close_task is task:
                    self._pool = None
                    self._closing_pool = None
                    self._pool_close_task = None
                    self._closing = False

    @staticmethod
    async def _close_raw_connection(connection: Any) -> None:
        close = getattr(connection, "close", None)
        if not callable(close):
            return
        result = close()
        if inspect.isawaitable(result):
            await result

    async def _release_raw_connection(self, pool: Any, connection: Any) -> None:
        async with self._lifecycle_lock:
            pool_is_current = self._pool is pool and self._pool_close_task is None
        if pool_is_current:
            result = pool.release(connection)
            if inspect.isawaitable(result):
                await result
        else:
            await self._close_raw_connection(connection)

    async def _finish_checkout(self, pool: Any, connection: Any) -> None:
        try:
            await self._release_raw_connection(pool, connection)
        finally:
            await self._finish_activity()

    def _schedule_late_pool_close(self, future: asyncio.Future[Any]) -> None:
        async def cleanup(completed: asyncio.Future[Any]) -> None:
            try:
                pool = completed.result()
            except BaseException:
                pass
            else:
                await self._close_pool(pool)
            finally:
                await self._finish_activity()

        future.add_done_callback(
            lambda completed: self._track_background_task(
                asyncio.create_task(cleanup(completed))
            )
        )
        future.cancel()

    def _schedule_pool_close(self, pool: Any) -> None:
        async def cleanup() -> None:
            try:
                await self._close_pool(pool)
            finally:
                await self._finish_activity()

        self._track_background_task(asyncio.create_task(cleanup()))

    def _schedule_close_after_lifecycle_lock(self) -> None:
        async def cleanup() -> None:
            async with self._lifecycle_lock:
                pool = self._pool
                if pool is None:
                    self._closing_pool = None
                    self._pool_close_task = None
                    self._closing = False
                    return
                force = not self._activity_idle.is_set()
                self._pool = None
                self._closing_pool = pool

            await self._close_pool_with_state(pool, force=force)

        task = asyncio.create_task(cleanup())
        self._pool_close_task = task
        self._track_background_task(task)

    def _schedule_late_connection_release(
        self, future: asyncio.Future[Any], pool: Any
    ) -> None:
        async def cleanup(completed: asyncio.Future[Any]) -> None:
            try:
                connection = completed.result()
            except BaseException:
                pass
            else:
                await self._release_raw_connection(pool, connection)
            finally:
                await self._finish_activity()

        future.add_done_callback(
            lambda completed: self._track_background_task(
                asyncio.create_task(cleanup(completed))
            )
        )
        future.cancel()

    async def open(self, *, wait: bool = True, timeout: float | None = None) -> None:
        del wait
        deadline = self._deadline(timeout)
        if self._pool is not None:
            async with self._hold_lifecycle_lock(deadline):
                if self._closing:
                    raise RuntimeError("Oracle baseball pool is closing")
                if self._pool is not None:
                    return
        await self._acquire_lock(self._open_lock, deadline)
        deferred_activity = False
        try:
            async with self._hold_lifecycle_lock(deadline):
                if self._closing:
                    raise RuntimeError("Oracle baseball pool is closing")
                if self._pool is not None:
                    return
                if oracledb is None:
                    raise RuntimeError(
                        "oracledb is required when AI_BASEBALL_DB_URL uses Oracle"
                    )
                generation = self._generation
                self._start_activity_locked()

            try:
                created = oracledb.create_pool_async(
                    **_oracle_connect_args(self.conninfo),
                    min=1,
                    max=self.max_size,
                    increment=1,
                )
                if inspect.isawaitable(created):
                    future = asyncio.ensure_future(created)
                    remaining = self._remaining(deadline)
                    try:
                        if remaining is None:
                            created = await asyncio.shield(future)
                        elif remaining <= 0:
                            deferred_activity = True
                            self._schedule_late_pool_close(future)
                            raise TimeoutError(
                                "Oracle baseball pool operation timed out"
                            )
                        else:
                            done, _ = await asyncio.wait({future}, timeout=remaining)
                            if future not in done:
                                deferred_activity = True
                                self._schedule_late_pool_close(future)
                                raise TimeoutError(
                                    "Oracle baseball pool operation timed out"
                                )
                            created = future.result()
                    except asyncio.CancelledError:
                        deferred_activity = True
                        self._schedule_late_pool_close(future)
                        raise

                if self._remaining(deadline) == 0:
                    deferred_activity = True
                    self._schedule_pool_close(created)
                    raise TimeoutError("Oracle baseball pool operation timed out")

                try:
                    async with self._hold_lifecycle_lock(deadline):
                        publish = not self._closing and generation == self._generation
                        if publish:
                            self._pool = created
                except BaseException:
                    deferred_activity = True
                    self._schedule_pool_close(created)
                    raise
                if not publish:
                    deferred_activity = True
                    self._schedule_pool_close(created)
                    raise RuntimeError("Oracle baseball pool closed while opening")
            finally:
                if not deferred_activity:
                    await self._finish_activity()
        finally:
            self._open_lock.release()

    @asynccontextmanager
    async def connection(
        self, timeout: float | None = None
    ) -> AsyncIterator[OracleRagConnection]:
        deadline = self._deadline(timeout)
        if self._pool is None:
            await self.open(timeout=self._remaining(deadline))
        remaining = self._remaining(deadline)
        if remaining == 0:
            raise TimeoutError("Oracle baseball connection timed out")

        async with self._hold_lifecycle_lock(deadline):
            if self._closing:
                raise RuntimeError("Oracle baseball pool is closing")
            pool = self._pool
            if pool is None:
                raise RuntimeError("Oracle baseball pool is not open")
            self._start_activity_locked()

        deferred_activity = False
        raw_connection: Any = None
        raw_connection_acquired = False
        try:
            acquired = pool.acquire()
            if inspect.isawaitable(acquired):
                future = asyncio.ensure_future(acquired)
                remaining = self._remaining(deadline)
                try:
                    if remaining is None:
                        raw_connection = await asyncio.shield(future)
                    elif remaining <= 0:
                        deferred_activity = True
                        self._schedule_late_connection_release(future, pool)
                        raise TimeoutError("Oracle baseball connection timed out")
                    else:
                        done, _ = await asyncio.wait({future}, timeout=remaining)
                        if future not in done:
                            deferred_activity = True
                            self._schedule_late_connection_release(future, pool)
                            raise TimeoutError("Oracle baseball connection timed out")
                        raw_connection = future.result()
                except asyncio.CancelledError:
                    deferred_activity = True
                    self._schedule_late_connection_release(future, pool)
                    raise
                raw_connection_acquired = True
            else:
                raw_connection = acquired
                raw_connection_acquired = True

            async with self._hold_lifecycle_lock(deadline):
                pool_is_current = self._pool is pool
            if not pool_is_current:
                deferred_activity = True
                self._track_background_task(
                    asyncio.create_task(self._finish_checkout(pool, raw_connection))
                )
                raise RuntimeError("Oracle baseball pool closed during acquire")

            if self._remaining(deadline) == 0:
                deferred_activity = True
                self._track_background_task(
                    asyncio.create_task(self._finish_checkout(pool, raw_connection))
                )
                raise TimeoutError("Oracle baseball connection timed out")

            deferred_activity = True
            try:
                yield OracleRagConnection(raw_connection)
            finally:
                cleanup = asyncio.create_task(
                    self._finish_checkout(pool, raw_connection)
                )
                self._track_background_task(cleanup)
                await asyncio.shield(cleanup)
        except BaseException:
            if not deferred_activity:
                if raw_connection_acquired:
                    deferred_activity = True
                    self._track_background_task(
                        asyncio.create_task(self._finish_checkout(pool, raw_connection))
                    )
                else:
                    await self._finish_activity()
            raise

    async def close(self, *, timeout: float | None = 10.0) -> None:
        deadline = self._deadline(timeout)
        await self._acquire_lock(self._close_lock, deadline)
        close_task: asyncio.Task[None] | None = None
        try:
            async with self._hold_lifecycle_lock(deadline):
                self._closing = True
                self._generation += 1
                close_task = self._pool_close_task

            if close_task is None and not self._activity_idle.is_set():
                remaining = self._remaining(deadline)
                if remaining is None:
                    await self._activity_idle.wait()
                elif remaining > 0:
                    try:
                        await asyncio.wait_for(
                            self._activity_idle.wait(), timeout=remaining
                        )
                    except TimeoutError:
                        pass

            if close_task is None:
                try:
                    async with self._hold_lifecycle_lock(deadline):
                        pool = self._pool
                        if pool is None:
                            if self._active > 0:
                                raise TimeoutError(
                                    "Oracle baseball pool operation timed out"
                                )
                            self._closing = False
                            return
                        force = not self._activity_idle.is_set()
                        remaining = self._remaining(deadline)
                        if not force and remaining is not None and remaining <= 0:
                            raise TimeoutError(
                                "Oracle baseball pool operation timed out"
                            )
                        self._pool = None
                        self._closing_pool = pool
                        close_task = asyncio.create_task(
                            self._close_pool_with_state(pool, force=force)
                        )
                        self._pool_close_task = close_task
                        self._track_background_task(close_task)
                except BaseException:
                    if close_task is None and not self._activity_idle.is_set():
                        self._schedule_close_after_lifecycle_lock()
                    raise

            remaining = self._remaining(deadline)
            if remaining is None:
                await asyncio.shield(close_task)
            elif remaining <= 0:
                if not close_task.done():
                    raise TimeoutError("Oracle baseball pool operation timed out")
                close_task.result()
            else:
                completed, _ = await asyncio.wait({close_task}, timeout=remaining)
                if close_task not in completed:
                    raise TimeoutError("Oracle baseball pool operation timed out")
                close_task.result()
        except BaseException:
            if close_task is not None and self._pool_close_task is close_task:
                self._pool = self._closing_pool
                self._closing = True
            raise
        finally:
            if self._pool_close_task is None:
                self._closing = False
            self._close_lock.release()

    def get_stats(self) -> dict[str, Any]:
        pool = self._pool
        if pool is None:
            return {"pool_open": False}
        get_stats = getattr(pool, "get_stats", None)
        return get_stats() if callable(get_stats) else {"pool_open": True}


class QueryDialect:
    """Accumulates one query's placeholders/params in the active SQL dialect.

    psycopg binds positional ``%s`` against a list; oracledb binds named
    ``:name`` against a dict. ``= ANY(%s)`` (a single array bind) has no
    Oracle equivalent, so on Oracle it expands to ``IN (:v1, :v2, ...)`` —
    one bind per value.

    One instance per logical query (not per ``GameQueryTool`` call — a
    method that runs several queries builds a fresh dialect for each), so
    params never leak between unrelated ``cursor.execute`` calls.
    """

    def __init__(self, is_oracle: bool) -> None:
        self.is_oracle = is_oracle
        self.params: list[Any] = []
        self.named_params: dict[str, Any] = {}
        self._counter = 0

    def _name(self, hint: str) -> str:
        self._counter += 1
        return f"{hint}{self._counter}"

    def bind(self, value: Any, hint: str = "p") -> str:
        """Register one scalar value; return its placeholder token."""
        if self.is_oracle:
            name = self._name(hint)
            self.named_params[name] = value
            return f":{name}"
        self.params.append(value)
        return "%s"

    def in_any(self, column: str, values: Sequence[Any], hint: str = "v") -> str:
        """Return a WHERE fragment matching ``column`` against ``values``."""
        values = list(values)
        if not values:
            # Same as PostgreSQL's `= ANY('{}')`: matches nothing.
            return "1 = 0"
        if self.is_oracle:
            tokens = [self.bind(value, hint) for value in values]
            return f"{column} IN ({', '.join(tokens)})"
        return f"{column} = ANY({self.bind(values, hint)})"

    def bind_date(self, value: Any, hint: str = "d") -> str:
        """Register a 'YYYY-MM-DD' string for comparison against a DATE
        column; return the token to embed in the SQL fragment.

        Oracle has no implicit string->DATE conversion for bind variables —
        a bare bind against a DATE column raises ORA-01861 ('literal does
        not match format string') unless the session's NLS_DATE_FORMAT
        happens to match. This only surfaced against a live ADB; the
        fake-cursor unit tests never bind against a real DATE column so they
        can't catch it. PostgreSQL accepts the ISO string directly, so this
        is a no-op wrapper there — psycopg does the cast.
        """
        token = self.bind(value, hint)
        if self.is_oracle:
            return f"TO_DATE({token}, 'YYYY-MM-DD')"
        return token

    def date_eq(self, column: str, value: Any, hint: str = "d") -> str:
        """Return a WHERE fragment matching the date part of ``column``."""
        if self.is_oracle:
            return f"TRUNC({column}) = {self.bind_date(value, hint)}"
        return f"DATE({column}) = {self.bind(value, hint)}"

    def limit(self, n: Any, hint: str = "lim") -> str:
        """Return a trailing row-limit clause for ``n`` rows."""
        if self.is_oracle:
            return f"FETCH FIRST {self.bind(n, hint)} ROWS ONLY"
        return f"LIMIT {self.bind(n, hint)}"

    def execute_args(self) -> Any:
        """Return the argument shape ``cursor.execute()`` expects."""
        return self.named_params if self.is_oracle else self.params
