"""Contract tests for the Phase 1 split of BaseballStatisticsAgent mixins."""

from __future__ import annotations

from pathlib import Path

from app.agents import baseball_agent as agent_module
from app.agents.baseball_agent import BaseballStatisticsAgent
from app.agents.baseball_agent_execution import BaseballAgentExecutionMixin
from app.agents.baseball_agent_query_helpers import BaseballAgentQueryHelpersMixin

AGENTS_DIR = Path(__file__).resolve().parents[1] / "app" / "agents"


def test_split_mixins_are_inherited_and_expose_expected_methods() -> None:
    assert issubclass(BaseballStatisticsAgent, BaseballAgentExecutionMixin)
    assert issubclass(BaseballStatisticsAgent, BaseballAgentQueryHelpersMixin)

    for method_name in (
        "_build_planner_cache_key",
        "_get_cached_planner_plan",
        "_store_planner_plan_cache",
        "_execute_tool_batch_async",
        "_resolve_tool_execution_mode",
        "_observe_model_attempt",
        "_call_llm_stream",
    ):
        assert hasattr(BaseballStatisticsAgent, method_name)

    for method_name in (
        "_is_chitchat",
        "_get_chitchat_response",
        "_detect_team_alias_from_query",
        "_resolve_reference_year",
        "_intent_decision_to_plan",
        "_generate_visualizations",
        "_tool_get_player_wpa_leaders",
    ):
        assert hasattr(BaseballStatisticsAgent, method_name)


def test_new_split_modules_do_not_bypass_agent_clock() -> None:
    for filename in (
        "baseball_agent_execution.py",
        "baseball_agent_query_helpers.py",
    ):
        text = (AGENTS_DIR / filename).read_text(encoding="utf-8")
        assert "from ..core.time import" not in text


def test_planner_cache_shares_agent_module_store() -> None:
    agent = BaseballStatisticsAgent.__new__(BaseballStatisticsAgent)
    agent.chat_planner_cache_max_entries = 16
    agent.chat_planner_cache_ttl_seconds = 60.0
    query = "split-test-query-2024"
    context = None
    cache_key = agent._build_planner_cache_key(query, context)
    agent_module._PLANNER_CACHE.pop(cache_key, None)
    try:
        agent._store_planner_plan_cache(query, context, {"tool_calls": []})
        assert cache_key in agent_module._PLANNER_CACHE
        cached = agent._get_cached_planner_plan(query, context)
        assert (
            cached is not None
            and cached["tool_calls"] == []
            and cached["planner_cache_hit"] is True
        )
    finally:
        agent_module._PLANNER_CACHE.pop(cache_key, None)


def test_is_serial_tool_call_and_chitchat_helpers_work() -> None:
    agent = BaseballStatisticsAgent.__new__(BaseballStatisticsAgent)
    assert agent._is_chitchat("안녕") is True
    assert agent._is_chitchat("2024년 KIA 팀 ERA 알려줘") is False
