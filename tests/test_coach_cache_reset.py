"""Tests for the operator-facing Coach cache reset endpoint + async helper.

Covers ``POST /coach/cache/reset`` validation/auth and
``_reset_failed_coach_cache_rows`` deletion safety rules.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.config import get_settings
from app.routers import coach as coach_router


# --------------------------------------------------------------------------- #
# Scripted async connection/pool doubles
# --------------------------------------------------------------------------- #
class _Result:
    def __init__(self, *, rows=None, rowcount=0):
        self._rows = list(rows or [])
        self.rowcount = rowcount

    async def fetchall(self):
        return self._rows

    async def fetchone(self):
        return self._rows[0] if self._rows else None


class _ConnCtx:
    def __init__(self, conn):
        self._conn = conn

    async def __aenter__(self):
        return self._conn

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _ScriptedConn:
    def __init__(self, results):
        self._results = list(results)
        self.executed = []
        self.commits = 0

    async def execute(self, sql, params=None):
        self.executed.append((sql, params))
        if not self._results:
            raise AssertionError(f"Unexpected SQL execute: {sql}")
        return self._results.pop(0)

    async def commit(self):
        self.commits += 1


class _Pool:
    def __init__(self, conn):
        self._conn = conn

    def connection(self):
        return _ConnCtx(self._conn)


def _now():
    return datetime.now(timezone.utc)


# --------------------------------------------------------------------------- #
# _reset_failed_coach_cache_rows helper
# --------------------------------------------------------------------------- #
def test_reset_single_cache_key_deletes_failed_row():
    conn = _ScriptedConn(
        [
            _Result(rows=[("ck1", "FAILED", "empty_response", _now(), None, None)]),
            _Result(rowcount=1),  # DELETE
        ]
    )

    stats = asyncio.run(
        coach_router._reset_failed_coach_cache_rows(_Pool(conn), cache_key="ck1")
    )

    assert stats["deleted_failed_rows"] == 1
    assert stats["matched_rows"] == 1
    assert stats["missing_cache_row_count"] == 0
    assert conn.commits == 1


def test_reset_missing_cache_key_reports_missing():
    conn = _ScriptedConn([_Result(rows=[])])  # SELECT only, no DELETE

    stats = asyncio.run(
        coach_router._reset_failed_coach_cache_rows(_Pool(conn), cache_key="nope")
    )

    assert stats["missing_cache_row_count"] == 1
    assert stats["deleted_failed_rows"] == 0
    assert conn.commits == 1


def test_reset_completed_cache_key_is_skipped_not_deleted():
    conn = _ScriptedConn(
        [
            _Result(rows=[("ck", "COMPLETED", None, _now(), None, None)]),
        ]
    )  # no DELETE expected

    stats = asyncio.run(
        coach_router._reset_failed_coach_cache_rows(_Pool(conn), cache_key="ck")
    )

    assert stats["completed_skipped_count"] == 1
    assert stats["deleted_failed_rows"] == 0


def test_reset_batch_protects_active_pending_and_clears_failed_and_stale():
    now = _now()
    # Row tuple order matches SELECT: cache_key, status, error_code, updated_at,
    # lease_expires_at, last_heartbeat_at.
    rows = [
        (
            "c_failed",
            "FAILED",
            "empty_response",
            now - timedelta(seconds=600),
            None,
            None,
        ),
        # active PENDING: lease still valid -> protected
        ("c_active", "PENDING", None, now, now + timedelta(seconds=120), now),
        # stale PENDING: lease expired -> deletable
        (
            "c_stale",
            "PENDING",
            None,
            now - timedelta(seconds=600),
            now - timedelta(seconds=120),
            None,
        ),
    ]
    conn = _ScriptedConn(
        [
            _Result(rows=rows),
            _Result(rowcount=2),  # DELETE (failed + stale)
        ]
    )

    stats = asyncio.run(
        coach_router._reset_failed_coach_cache_rows(
            _Pool(conn), team_id="LG", year=2025
        )
    )

    assert stats["deleted_failed_rows"] == 1
    assert stats["deleted_stale_pending_rows"] == 1
    assert stats["active_pending_blocked_count"] == 1
    assert conn.commits == 1


def test_reset_retryable_only_skips_non_retryable_failed():
    conn = _ScriptedConn(
        [
            _Result(
                rows=[
                    ("ck", "FAILED", "grounding_validation_failed", _now(), None, None)
                ]
            ),
        ]
    )  # non-retryable -> no DELETE

    stats = asyncio.run(
        coach_router._reset_failed_coach_cache_rows(
            _Pool(conn), cache_key="ck", retryable_only=True
        )
    )

    assert stats["non_retryable_skipped_count"] == 1
    assert stats["deleted_failed_rows"] == 0


# --------------------------------------------------------------------------- #
# POST /coach/cache/reset endpoint
# --------------------------------------------------------------------------- #
def _build_client():
    app = FastAPI()
    app.include_router(coach_router.router)
    return app, TestClient(app)


def test_reset_endpoint_requires_cache_key_or_team_year(monkeypatch):
    app, client = _build_client()
    app.dependency_overrides[coach_router.require_ai_internal_token] = lambda: None

    resp = client.post("/coach/cache/reset", json={})

    assert resp.status_code == 400


def test_reset_endpoint_rejects_out_of_range_year(monkeypatch):
    app, client = _build_client()
    app.dependency_overrides[coach_router.require_ai_internal_token] = lambda: None

    resp = client.post("/coach/cache/reset", json={"team_id": "LG", "year": 1800})

    assert resp.status_code == 400


def test_reset_endpoint_rejects_unsupported_team(monkeypatch):
    app, client = _build_client()
    app.dependency_overrides[coach_router.require_ai_internal_token] = lambda: None

    resp = client.post("/coach/cache/reset", json={"team_id": "ZZ", "year": 2025})

    assert resp.status_code == 400


def test_reset_endpoint_returns_stats_on_success(monkeypatch):
    app, client = _build_client()
    app.dependency_overrides[coach_router.require_ai_internal_token] = lambda: None
    monkeypatch.setattr(coach_router, "get_connection_pool", lambda: object())

    captured = {}

    async def _fake_reset(pool, **kwargs):
        captured.update(kwargs)
        return {"deleted_failed_rows": 3, "matched_rows": 3}

    monkeypatch.setattr(coach_router, "_reset_failed_coach_cache_rows", _fake_reset)

    resp = client.post("/coach/cache/reset", json={"cache_key": "abc123"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["meta"]["deleted_failed_rows"] == 3
    assert captured["cache_key"] == "abc123"


def test_reset_endpoint_resolves_team_canonical(monkeypatch):
    app, client = _build_client()
    app.dependency_overrides[coach_router.require_ai_internal_token] = lambda: None
    monkeypatch.setattr(coach_router, "get_connection_pool", lambda: object())

    captured = {}

    async def _fake_reset(pool, **kwargs):
        captured.update(kwargs)
        return {"deleted_failed_rows": 0, "matched_rows": 0}

    monkeypatch.setattr(coach_router, "_reset_failed_coach_cache_rows", _fake_reset)

    resp = client.post("/coach/cache/reset", json={"team_id": "LG", "year": 2025})

    assert resp.status_code == 200
    assert captured["team_id"] in coach_router.CANONICAL_CODES
    assert captured["year"] == 2025


# --------------------------------------------------------------------------- #
# Config: recovery loop is opt-in (disabled by default)
# --------------------------------------------------------------------------- #
def test_failed_recovery_loop_disabled_by_default():
    settings = get_settings()
    assert settings.coach_failed_recovery_enabled is False
