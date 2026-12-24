"""Delegated Coach stream phases must close immediately when the client disconnects.

The outer ``event_generator`` re-yields events from the Phase 0/1-2/3 async
generators. When the client disconnects while it is suspended at ``yield event``,
the delegated generator must be ``aclose()``d right away (via
``contextlib.aclosing``) instead of being left to the async-generator finalizer.
"""

import asyncio
import gc
import sys
from contextlib import suppress

import pytest

from coach_test_support import _build_game_evidence, _install_coach_endpoint_cache_hit

_CACHED_PAYLOAD = {
    "headline": "cached",
    "sentiment": "neutral",
    "key_metrics": [],
    "analysis": {
        "summary": "cached",
        "strengths": [],
        "weaknesses": [],
        "risks": [],
    },
    "detailed_markdown": "cached",
    "coach_note": "cached",
}


def _evidence():
    return _build_game_evidence(
        game_row_found=True,
        season_year=2026,
        season_id=202600,
        game_id="20260718SSHH0",
        game_date="2026-07-18",
        game_status="SCHEDULED",
        game_status_bucket="SCHEDULED",
        league_type_code=0,
    )


def _payload(coach_router):
    return coach_router.AnalyzeRequest(
        home_team_id="SS",
        away_team_id="HH",
        game_id="20260718SSHH0",
        analysis_type=coach_router.COACH_ANALYSIS_TYPE_PREVIEW,
        league_context={
            "season": 202600,
            "season_year": 2026,
            "game_date": "2026-07-18",
            "league_type": "REGULAR",
            "league_type_code": 0,
        },
    )


def _capture_event_generator(monkeypatch, coach_router) -> dict:
    captured: dict = {}

    def fake_versioned_event_source(events, **_kwargs):
        captured["events"] = events
        return events

    monkeypatch.setattr(
        coach_router, "versioned_event_source", fake_versioned_event_source
    )
    return captured


async def _open_stream(coach_router, agent, captured):
    await coach_router.analyze_team(_payload(coach_router), agent, None, None)
    return captured["events"]


async def _disconnect(stream, mode: str) -> None:
    """Simulate a client disconnect while the generator is suspended at yield."""
    if mode == "aclose":
        await stream.aclose()
        return
    with suppress(asyncio.CancelledError, StopAsyncIteration):
        await stream.athrow(asyncio.CancelledError)


class _FinalizerRecorder:
    """Record async generators handed to the loop's asyncgen finalizer (GC path)."""

    def __init__(self) -> None:
        self.names: list[str] = []
        self._previous = None

    def __enter__(self) -> "_FinalizerRecorder":
        self._previous = sys.get_asyncgen_hooks()
        previous_finalizer = self._previous.finalizer

        def finalizer(agen):
            self.names.append(getattr(agen, "__name__", ""))
            if previous_finalizer is not None:
                previous_finalizer(agen)

        sys.set_asyncgen_hooks(self._previous.firstiter, finalizer)
        return self

    def __exit__(self, *_exc) -> None:
        sys.set_asyncgen_hooks(*self._previous)


async def _drain_finalizers() -> None:
    gc.collect()
    for _ in range(3):
        await asyncio.sleep(0)


def _track_phase_close(monkeypatch, coach_router, module, name, on_close) -> None:
    original = getattr(module, name)

    async def wrapper(*args, **kwargs):
        inner = original(*args, **kwargs)
        try:
            async for event in inner:
                yield event
        finally:
            await inner.aclose()
            on_close(args)

    monkeypatch.setattr(coach_router, name, wrapper)


def _setup_phase0_hit(monkeypatch, coach_router, attempt_count: int = 3) -> dict:
    async def claim_cache_generation(**_kwargs):
        return "HIT", dict(_CACHED_PAYLOAD), None, None, attempt_count

    stored: dict = {}

    async def store_failed_cache(**kwargs):
        stored.update(kwargs)
        return {"outcome": "updated"}

    monkeypatch.setattr(coach_router, "_claim_cache_generation", claim_cache_generation)
    monkeypatch.setattr(coach_router, "_store_failed_cache", store_failed_cache)
    return stored


async def _advance_to_phase0_hit_event(stream) -> None:
    first = await stream.__anext__()
    assert first["event"] == "status"
    hit = await stream.__anext__()
    assert "분석 데이터를 불러옵니다" in hit["data"]


@pytest.mark.parametrize("mode", ["aclose", "cancel"])
def test_phase0_disconnect_closes_cache_phase_before_outer_finally(
    monkeypatch, mode
) -> None:
    from app.routers import coach as coach_router
    import app.coach.stream_cache_phase as cache_phase

    agent = _install_coach_endpoint_cache_hit(monkeypatch, _evidence())
    captured = _capture_event_generator(monkeypatch, coach_router)
    _setup_phase0_hit(monkeypatch, coach_router)

    order: list[str] = []
    _track_phase_close(
        monkeypatch,
        coach_router,
        cache_phase,
        "_stream_coach_cache_phase",
        lambda _args: order.append("cache_phase_closed"),
    )
    original_cancel_heartbeat = coach_router._cancel_heartbeat_task

    async def cancel_heartbeat(task):
        # event_generator's outermost ``finally``.
        order.append("outer_finally")
        return await original_cancel_heartbeat(task)

    monkeypatch.setattr(coach_router, "_cancel_heartbeat_task", cancel_heartbeat)

    async def run() -> None:
        stream = await _open_stream(coach_router, agent, captured)
        await _advance_to_phase0_hit_event(stream)
        await _disconnect(stream, mode)
        assert order[:2] == ["cache_phase_closed", "outer_finally"], order

    asyncio.run(run())


def test_phase0_cancel_persists_updated_cache_attempt_count(monkeypatch) -> None:
    from app.routers import coach as coach_router

    agent = _install_coach_endpoint_cache_hit(monkeypatch, _evidence())
    captured = _capture_event_generator(monkeypatch, coach_router)
    stored = _setup_phase0_hit(monkeypatch, coach_router, attempt_count=3)

    async def run() -> None:
        stream = await _open_stream(coach_router, agent, captured)
        await _advance_to_phase0_hit_event(stream)
        await _disconnect(stream, "cancel")
        # Without the fix the outer ``finally`` copied the initial value (0).
        assert stored.get("attempt_count") == 3, stored

    asyncio.run(run())


def _setup_phase3_llm(monkeypatch, coach_router) -> dict:
    monkeypatch.setenv("COACH_STREAM_PREVIEW_ENABLED", "1")

    async def claim_cache_generation(**_kwargs):
        return "MISS_GENERATE", None, None, None, 1

    async def heartbeat(**_kwargs):
        await asyncio.Event().wait()

    async def execute_tools(*_args, **_kwargs):
        return {}

    state = {"provider_closed": False}

    async def provider(**_kwargs):
        try:
            yield '{"headline": "partial'
            await asyncio.Event().wait()
        finally:
            state["provider_closed"] = True

    monkeypatch.setattr(coach_router, "_claim_cache_generation", claim_cache_generation)
    monkeypatch.setattr(coach_router, "_heartbeat_cache_lease", heartbeat)
    monkeypatch.setattr(coach_router, "_execute_coach_tools_parallel", execute_tools)
    monkeypatch.setattr(
        coach_router,
        "_should_short_circuit_to_deterministic_response",
        lambda *_args, **_kwargs: False,
    )
    monkeypatch.setattr(coach_router, "get_coach_llm_generator", lambda: provider)
    return state


async def _advance_to_phase3_preview_chunk(stream) -> None:
    for _ in range(12):
        event = await asyncio.wait_for(stream.__anext__(), timeout=5)
        if event.get("event") == "preview_chunk":
            return
    raise AssertionError("preview_chunk not reached")


@pytest.mark.parametrize("mode", ["aclose", "cancel"])
def test_phase3_disconnect_closes_llm_phase_and_producer_immediately(
    monkeypatch, mode
) -> None:
    from app.routers import coach as coach_router
    import app.coach.stream_llm_phase as llm_phase

    agent = _install_coach_endpoint_cache_hit(monkeypatch, _evidence())
    captured = _capture_event_generator(monkeypatch, coach_router)
    state = _setup_phase3_llm(monkeypatch, coach_router)

    closed: list[str] = []
    _track_phase_close(
        monkeypatch,
        coach_router,
        llm_phase,
        "_stream_coach_llm_phase",
        lambda _args: closed.append("llm_phase_closed"),
    )

    async def run() -> None:
        with _FinalizerRecorder() as finalized:
            stream = await _open_stream(coach_router, agent, captured)
            await _advance_to_phase3_preview_chunk(stream)
            await _disconnect(stream, mode)
            assert closed == ["llm_phase_closed"]
            assert state["provider_closed"] is True
            await _drain_finalizers()
            assert "wrapper" not in finalized.names, finalized.names
            assert "_iterate_coach_llm_with_keepalive" not in finalized.names

    asyncio.run(run())


def test_phase12_disconnect_closes_deterministic_phase_immediately(
    monkeypatch,
) -> None:
    from app.routers import coach as coach_router
    import app.coach.stream_deterministic_phase as det_phase

    agent = _install_coach_endpoint_cache_hit(monkeypatch, _evidence())
    captured = _capture_event_generator(monkeypatch, coach_router)
    _setup_phase3_llm(monkeypatch, coach_router)

    closed: list[str] = []
    _track_phase_close(
        monkeypatch,
        coach_router,
        det_phase,
        "_stream_coach_deterministic_phase",
        lambda _args: closed.append("deterministic_phase_closed"),
    )

    async def run() -> None:
        stream = await _open_stream(coach_router, agent, captured)
        await stream.__anext__()
        event = await stream.__anext__()
        assert "분석 자료를 조회하고 있습니다" in event["data"]
        await stream.aclose()
        assert closed == ["deterministic_phase_closed"]

    asyncio.run(run())
