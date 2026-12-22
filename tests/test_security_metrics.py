"""security_metrics.py 단위 테스트.

record_security_event() 와 get_security_event_counters() 순수 카운터 로직을 검증한다.
전역 _events dict를 autouse fixture로 초기화해 테스트 간 상태 격리를 보장한다.
"""

from __future__ import annotations

import pytest

from app.core.security_metrics import (
    _events,
    get_security_event_counters,
    record_security_event,
)


@pytest.fixture(autouse=True)
def _clear_events():
    _events.clear()
    yield
    _events.clear()


# ── TestRecordSecurityEvent ───────────────────────────────────────────────────


class TestRecordSecurityEvent:
    def test_first_call_returns_one(self):
        assert record_security_event("TEST_EVENT") == 1

    def test_same_key_accumulates(self):
        record_security_event("TEST_EVENT", endpoint="/chat", detail="x")
        result = record_security_event("TEST_EVENT", endpoint="/chat", detail="x")
        assert result == 2

    def test_different_endpoint_separate_counter(self):
        record_security_event("EVENT", endpoint="/a")
        count = record_security_event("EVENT", endpoint="/b")
        assert count == 1

    def test_different_event_separate_counter(self):
        record_security_event("EVENT_A")
        count = record_security_event("EVENT_B")
        assert count == 1

    def test_empty_endpoint_and_detail_allowed(self):
        result = record_security_event("EVENT", endpoint="", detail="")
        assert result == 1

    def test_returns_int(self):
        result = record_security_event("SOME_EVENT")
        assert isinstance(result, int)

    def test_multiple_events_accumulate_independently(self):
        for _ in range(5):
            record_security_event("FLOOD", endpoint="/api")
        assert _events[("FLOOD", "/api", "")] == 5


# ── TestGetSecurityEventCounters ──────────────────────────────────────────────


class TestGetSecurityEventCounters:
    def test_empty_state_returns_empty_dict(self):
        result = get_security_event_counters()
        assert result == {}

    def test_recorded_event_appears_in_snapshot(self):
        record_security_event("RATE_LIMIT", endpoint="/chat", detail="test")
        snap = get_security_event_counters()
        assert "RATE_LIMIT|/chat|test" in snap

    def test_key_format_is_pipe_separated(self):
        record_security_event("EVT", endpoint="/path", detail="info")
        snap = get_security_event_counters()
        assert "EVT|/path|info" in snap

    def test_empty_endpoint_and_detail_produce_double_pipe(self):
        record_security_event("EVT")
        snap = get_security_event_counters()
        assert "EVT||" in snap

    def test_count_matches_recorded_count(self):
        record_security_event("E")
        record_security_event("E")
        record_security_event("E")
        snap = get_security_event_counters()
        assert snap["E||"] == 3

    def test_returns_dict(self):
        assert isinstance(get_security_event_counters(), dict)
