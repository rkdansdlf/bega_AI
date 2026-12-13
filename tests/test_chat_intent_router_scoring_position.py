from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from app.agents.chat_intent_router import ChatIntent, ChatIntentRouter
from app.core.entity_extractor import EntityFilter


def _router() -> ChatIntentRouter:
    return ChatIntentRouter(
        resolve_reference_year=lambda _query, _entity_filter: 2025,
        detect_team_alias=lambda _query: None,
        resolve_award_query_type=lambda _query, _entity_filter: None,
        build_team_tool_calls=lambda *_args, **_kwargs: [],
        fast_path_enabled=True,
        fast_path_scope="all",
    )


@pytest.mark.parametrize(
    "query",
    [
        "득점권 타율 순위",
        "득점권타율 랭킹",
        "RISP batting average ranking",
    ],
)
def test_scoring_position_average_requests_manual_data_without_leaderboard_query(
    query: str,
) -> None:
    decision = _router().resolve(query, EntityFilter())

    assert decision.intent is ChatIntent.UNSUPPORTED
    assert decision.tool_calls == []
    assert decision.metric_policy == "manual_baseball_data_required"
    assert decision.grounding_mode == "manual_data_request"
    assert decision.fallback_reason == "manual_baseball_data_required"
    assert decision.direct_answer is not None
    assert decision.direct_answer.startswith("MANUAL_BASEBALL_DATA_REQUIRED:")


def test_general_runs_leaderboard_keeps_supported_fast_path() -> None:
    decision = _router().resolve("득점 순위", EntityFilter())

    assert decision.intent is ChatIntent.LEADERBOARD_LOOKUP
    assert len(decision.tool_calls) == 1
    assert decision.tool_calls[0].tool_name == "get_leaderboard"
    assert decision.tool_calls[0].parameters["stat_name"] == "runs"
    assert decision.tool_calls[0].parameters["position"] == "batting"


@pytest.mark.parametrize(
    ("query", "expected_date"),
    [
        ("내일 경기 일정", "2026-09-21"),
        ("모레 경기 일정", "2026-09-22"),
        ("내일 모레 경기 일정", "2026-09-22"),
    ],
)
def test_schedule_router_resolves_relative_dates_without_prefix_collision(
    monkeypatch, query: str, expected_date: str
) -> None:
    router = _router()
    frozen_now = datetime(2026, 9, 20, 12, 0, tzinfo=ZoneInfo("Asia/Seoul"))
    monkeypatch.setattr(router, "_now", lambda: frozen_now)

    decision = router.resolve(query, EntityFilter())

    assert decision.intent is ChatIntent.SCHEDULE_LOOKUP
    assert len(decision.tool_calls) == 1
    assert decision.tool_calls[0].tool_name == "get_games_by_date"
    assert decision.tool_calls[0].parameters["date"] == expected_date
