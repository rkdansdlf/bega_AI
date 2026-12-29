"""Contract tests for the Phase 2 split of BaseballStatisticsAgent mixins."""

from __future__ import annotations

from pathlib import Path

from app.agents.baseball_agent import BaseballStatisticsAgent
from app.agents.baseball_agent_answer_pipeline import BaseballAgentAnswerPipelineMixin
from app.agents.baseball_agent_llm_planner import BaseballAgentLlmPlannerMixin

AGENTS_DIR = Path(__file__).resolve().parents[1] / "app" / "agents"


def test_phase2_mixins_are_inherited_and_expose_expected_methods() -> None:
    assert issubclass(BaseballStatisticsAgent, BaseballAgentLlmPlannerMixin)
    assert issubclass(BaseballStatisticsAgent, BaseballAgentAnswerPipelineMixin)

    assert hasattr(BaseballStatisticsAgent, "_analyze_query_and_plan_tools")
    assert hasattr(BaseballStatisticsAgent, "_analyze_query_with_llm")
    assert hasattr(BaseballStatisticsAgent, "_generate_verified_answer")


def test_phase2_split_modules_do_not_bypass_agent_clock() -> None:
    for filename in (
        "baseball_agent_llm_planner.py",
        "baseball_agent_answer_pipeline.py",
    ):
        text = (AGENTS_DIR / filename).read_text(encoding="utf-8")
        assert "from ..core.time import" not in text
