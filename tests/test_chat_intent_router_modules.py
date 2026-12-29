"""chat_intent_router 책임 분리 믹스인 모듈 단위 테스트."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from app.agents.chat_intent_router import ChatIntent, ChatIntentRouter
from app.agents.chat_intent_router_builders import ChatIntentBuildersMixin
from app.agents.chat_intent_router_classifiers import ChatIntentClassifiersMixin
from app.agents.chat_intent_router_specs import ChatIntentSpecsMixin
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


def test_router_composes_extracted_mixins() -> None:
    router = _router()
    assert isinstance(router, ChatIntentClassifiersMixin)
    assert isinstance(router, ChatIntentSpecsMixin)
    assert isinstance(router, ChatIntentBuildersMixin)


def test_specs_mixin_extracts_relative_dates_and_leaderboard_spec(monkeypatch) -> None:
    router = _router()
    frozen_now = datetime(2026, 9, 20, 12, 0, tzinfo=ZoneInfo("Asia/Seoul"))
    monkeypatch.setattr(router, "_now", lambda: frozen_now)

    assert router._extract_date("내일 경기 일정", "내일 경기 일정") == "2026-09-21"
    assert router._extract_date("모레 경기 일정", "모레 경기 일정") == "2026-09-22"

    assert router._resolve_leaderboard_spec("평균자책점 순위") == ("pitching", "era")


def test_classifiers_mixin_detects_scoring_position_and_regulation_queries() -> None:
    router = _router()
    assert router._is_scoring_position_average_query("득점권 타율 순위") is True
    assert router._is_scoring_position_average_query("득점 순위") is False
    assert router._is_box_score_query("2025-05-01 박스스코어 알려줘") is True
    assert router._is_vague_followup_query("이어서") is True


def test_builders_mixin_builds_schedule_bundle_tool_calls() -> None:
    router = _router()
    calls = router._build_schedule_bundle_tool_calls(
        query_lower="경기 일정과 선발 라인업 알려줘",
        extracted_date="2026-09-21",
        game_id=None,
        team_name=None,
    )
    assert [call.tool_name for call in calls] == [
        "get_games_by_date",
        "get_game_lineup",
        "get_game_box_score",
    ]
    assert all(call.parameters == {"date": "2026-09-21"} for call in calls)


def test_resolve_end_to_end_keeps_existing_intent_contract() -> None:
    decision = _router().resolve("득점 순위", EntityFilter())
    assert decision.intent is ChatIntent.LEADERBOARD_LOOKUP
    assert len(decision.tool_calls) == 1
    assert decision.tool_calls[0].tool_name == "get_leaderboard"
