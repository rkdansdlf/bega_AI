from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import pytest

from app.routers import coach_auto_brief_ops
from scripts import batch_coach_matchup_cache


def test_batch_coach_uses_dedicated_sync_connection_pool(monkeypatch) -> None:
    created: list[dict] = []
    expected_pool = object()

    def fake_pool(**kwargs):
        created.append(kwargs)
        return expected_pool

    monkeypatch.setattr(
        batch_coach_matchup_cache,
        "ConnectionPool",
        fake_pool,
        raising=False,
    )
    monkeypatch.setattr(
        batch_coach_matchup_cache,
        "get_settings",
        lambda: SimpleNamespace(database_url="postgresql://internal/test"),
        raising=False,
    )
    monkeypatch.setattr(
        batch_coach_matchup_cache,
        "_sync_connection_pool",
        None,
        raising=False,
    )

    actual_pool = batch_coach_matchup_cache._get_connection_pool()

    assert actual_pool is expected_pool
    assert created == [
        {
            "conninfo": "postgresql://internal/test",
            "min_size": 1,
            "max_size": 4,
            "open": True,
            "kwargs": {
                "autocommit": True,
                "target_session_attrs": "read-write",
                "options": "-c search_path=public,security,extensions",
            },
        }
    ]


@pytest.mark.asyncio
async def test_ops_health_offloads_sync_collection_to_threadpool(monkeypatch) -> None:
    expected_snapshot = object()
    threadpool_calls: list[tuple[object, dict]] = []

    def fake_build(**kwargs):
        return expected_snapshot

    async def fake_run_in_threadpool(function, **kwargs):
        threadpool_calls.append((function, kwargs))
        return function(**kwargs)

    monkeypatch.setattr(
        coach_auto_brief_ops,
        "build_auto_brief_health_snapshot",
        fake_build,
    )
    monkeypatch.setattr(
        coach_auto_brief_ops,
        "run_in_threadpool",
        fake_run_in_threadpool,
        raising=False,
    )

    result = await coach_auto_brief_ops.get_auto_brief_health(
        window="custom",
        start_date=date(2026, 7, 12),
        end_date=date(2026, 7, 12),
        sample_size=3,
        _=None,
    )

    assert result is expected_snapshot
    assert threadpool_calls == [
        (
            fake_build,
            {
                "window": "custom",
                "start": date(2026, 7, 12),
                "end": date(2026, 7, 12),
                "sample_size": 3,
            },
        )
    ]


def test_batch_coach_closes_dedicated_sync_pool(monkeypatch) -> None:
    class FakePool:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    pool = FakePool()
    monkeypatch.setattr(
        batch_coach_matchup_cache,
        "_sync_connection_pool",
        pool,
        raising=False,
    )

    batch_coach_matchup_cache._close_sync_connection_pool()

    assert pool.closed is True
    assert batch_coach_matchup_cache._sync_connection_pool is None
