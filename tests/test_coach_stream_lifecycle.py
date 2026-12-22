"""Exercise Coach stream cleanup and idle deadlines without a model provider."""

import asyncio

import pytest

from app.routers.coach import _iterate_coach_llm_with_keepalive


def _events(provider, *, idle_timeout=0.3):
    return _iterate_coach_llm_with_keepalive(
        coach_llm=provider,
        messages=[{"role": "user", "content": "test"}],
        max_tokens=8,
        heartbeat_seconds=0.1,
        idle_timeout_seconds=idle_timeout,
    )


def test_heartbeat_does_not_reset_idle_deadline_after_first_chunk() -> None:
    async def run() -> None:
        cleaned = asyncio.Event()
        events = []

        async def provider(**_kwargs):
            try:
                yield "first"
                await asyncio.Event().wait()
            finally:
                cleaned.set()

        async def consume() -> None:
            async for event in _events(provider):
                events.append(event)

        with pytest.raises(TimeoutError, match="coach_llm_stream_timeout"):
            await asyncio.wait_for(consume(), timeout=2)
        assert {"type": "chunk", "chunk": "first"} in events
        assert any(
            event.get("message") for event in events if event["type"] == "status"
        )
        assert cleaned.is_set()

    asyncio.run(run())


def test_closing_consumer_cancels_provider() -> None:
    async def run() -> None:
        cleaned = asyncio.Event()

        async def provider(**_kwargs):
            try:
                yield "first"
                await asyncio.Event().wait()
            finally:
                cleaned.set()

        stream = _events(provider)
        async for event in stream:
            if event["type"] == "chunk":
                break
        await stream.aclose()
        assert cleaned.is_set()

    asyncio.run(run())


def test_provider_error_propagates_after_partial_output() -> None:
    async def run() -> None:
        events = []

        async def provider(**_kwargs):
            yield "first"
            raise ValueError("provider failed")

        with pytest.raises(ValueError, match="provider failed"):
            async for event in _events(provider):
                events.append(event)
        assert events[-1] == {"type": "chunk", "chunk": "first"}

    asyncio.run(run())
