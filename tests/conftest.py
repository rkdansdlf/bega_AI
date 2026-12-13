import os
import sys
from types import ModuleType
from unittest.mock import MagicMock

import pytest

from app.config import get_settings

# Pillow/PIL is an optional runtime dependency (vision endpoints only).
# Provide a lightweight stub so tests can import app.routers.vision
# in environments where Pillow is not installed.
if "PIL" not in sys.modules:
    _pil_stub = ModuleType("PIL")
    _pil_stub.Image = MagicMock()
    sys.modules["PIL"] = _pil_stub
    sys.modules["PIL.Image"] = MagicMock()


# ---------------------------------------------------------------------------
# Settings/env isolation
#
# Keep settings-backed tests independent of environment changes made during
# collection or by another test. Include vector settings and the complete DB
# URL fallback chain, plus the ingest-worker alias used by explicit Settings
# constructor tests.
_ENV_BASELINE_KEYS = (
    "AI_VECTOR_QUANTIZATION",
    "EMBED_DIM",
    "EMBED_MODEL",
    "OCI_DB_URL",
    "POSTGRES_DB_URL",
    "SUPABASE_DB_URL",
    "AI_RAG_DB_URL",
    "AI_BASEBALL_DB_URL",
    "AI_INGEST_WORKER_ENABLED",
)
_env_baseline: dict[str, str | None] = {}


def _clear_settings_cache() -> None:
    try:
        get_settings.cache_clear()
    except AttributeError:
        # Keep tests resilient across versions of get_settings helper.
        pass


def pytest_configure(config):
    os.environ.setdefault("POSTGRES_DB_URL", "postgresql://localhost:5432/postgres")

    # pytest_configure runs before test modules are collected/imported, so the
    # environment here is still free of import-time pollution.
    for key in _ENV_BASELINE_KEYS:
        _env_baseline[key] = os.environ.get(key)

    _clear_settings_cache()


@pytest.fixture(autouse=True)
def _reset_settings_state():
    """Restore the captured env baseline and reset cached settings per test."""
    for key, value in _env_baseline.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    _clear_settings_cache()
    yield
    _clear_settings_cache()


# ---------------------------------------------------------------------------
# Shared async DB fakes (§4 psycopg3 async hot-path migration)
#
# Phases 1–2 convert RAG vector search and chat_cache to native async psycopg3.
# These fakes mirror the existing sync ``_DummyConnection``/``_DummyCursor``
# patterns but support the async protocol (``async with`` cursors, awaitable
# execute/fetch). Use ``make_async_db(rows)`` to build a connection/pool pair.
# ---------------------------------------------------------------------------


class FakeAsyncCursor:
    """Async cursor stub. Captures executed SQL and returns preset rows."""

    def __init__(self, rows=None):
        self._rows = list(rows or [])
        self.executed: list[tuple] = []

    async def execute(self, query, params=None):
        self.executed.append((query, params))
        return self

    async def fetchall(self):
        return list(self._rows)

    async def fetchone(self):
        return self._rows[0] if self._rows else None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class FakeAsyncConnection:
    """Async connection stub yielding ``FakeAsyncCursor``."""

    def __init__(self, rows=None):
        self._rows = list(rows or [])
        self.closed = False
        self.last_cursor: FakeAsyncCursor | None = None

    def cursor(self, *args, **kwargs):
        self.last_cursor = FakeAsyncCursor(self._rows)
        return self.last_cursor

    async def execute(self, query, params=None):
        # psycopg3 shorthand: ``(await conn.execute(...)).fetchone()``
        cur = FakeAsyncCursor(self._rows)
        await cur.execute(query, params)
        self.last_cursor = cur
        return cur

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _FakeAsyncConnCtx:
    def __init__(self, conn):
        self._conn = conn

    async def __aenter__(self):
        return self._conn

    async def __aexit__(self, *exc):
        return False


class FakeAsyncPool:
    """Async connection-pool stub. ``async with pool.connection() as conn``."""

    def __init__(self, conn):
        self._conn = conn

    def connection(self):
        return _FakeAsyncConnCtx(self._conn)

    async def open(self, *args, **kwargs):
        return None

    async def close(self, *args, **kwargs):
        return None

    def get_stats(self):
        return {}


@pytest.fixture
def make_async_db():
    """Factory: ``conn, pool = make_async_db(rows)`` for async DB-path tests."""

    def _factory(rows=None):
        conn = FakeAsyncConnection(rows)
        return conn, FakeAsyncPool(conn)

    return _factory
