"""Contract tests for the mixin split of baseball_agent_planning.py."""

from __future__ import annotations

from pathlib import Path

from app.agents.baseball_agent_planning import BaseballAgentPlanningMixin
from app.agents.baseball_agent_planning_fast_path import (
    BaseballAgentPlanningFastPathMixin,
)
from app.agents.baseball_agent_planning_grounding import (
    BaseballAgentPlanningGroundingMixin,
)

AGENTS_DIR = Path(__file__).resolve().parents[1] / "app" / "agents"


def test_planning_mixin_inherits_split_modules() -> None:
    assert issubclass(BaseballAgentPlanningMixin, BaseballAgentPlanningFastPathMixin)
    assert issubclass(BaseballAgentPlanningMixin, BaseballAgentPlanningGroundingMixin)

    for method_name in (
        "_select_llm_planner_prompt",
        "_coerce_tool_calls",
        "_soft_filter_llm_tool_calls",
        "_build_team_fast_path_tool_calls",
        "_build_reference_fast_path_plan",
        "_build_fast_path_plan",
        "_should_use_document_fallback",
        "_resolve_grounding_mode",
        "_build_answer_sources",
        "_resolve_as_of_date",
    ):
        assert hasattr(BaseballAgentPlanningMixin, method_name)


def test_split_planning_modules_do_not_bypass_agent_clock() -> None:
    for filename in (
        "baseball_agent_planning_fast_path.py",
        "baseball_agent_planning_grounding.py",
    ):
        text = (AGENTS_DIR / filename).read_text(encoding="utf-8")
        assert "from ..core.time import" not in text
