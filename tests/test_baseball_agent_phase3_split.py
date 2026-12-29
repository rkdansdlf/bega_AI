"""Contract tests for the Phase 3 split of BaseballStatisticsAgent mixins."""

from __future__ import annotations

from pathlib import Path

from app.agents.baseball_agent import BaseballStatisticsAgent
from app.agents.baseball_agent_stream import BaseballAgentStreamMixin

AGENTS_DIR = Path(__file__).resolve().parents[1] / "app" / "agents"


def test_phase3_mixin_is_inherited_and_exposes_entrypoints() -> None:
    assert issubclass(BaseballStatisticsAgent, BaseballAgentStreamMixin)
    assert hasattr(BaseballStatisticsAgent, "process_query_stream")
    assert hasattr(BaseballStatisticsAgent, "process_query")


def test_phase3_split_module_does_not_bypass_agent_clock() -> None:
    text = (AGENTS_DIR / "baseball_agent_stream.py").read_text(encoding="utf-8")
    assert "from ..core.time import" not in text
