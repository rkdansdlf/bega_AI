"""Contract tests for the mixin split of baseball_agent_answers.py."""

from __future__ import annotations

from pathlib import Path

from app.agents.baseball_agent_answers import BaseballAgentAnswerMixin
from app.agents.baseball_agent_answers_explainer import (
    BaseballAgentExplainerAnswerMixin,
)
from app.agents.baseball_agent_answers_player import BaseballAgentPlayerAnswerMixin

AGENTS_DIR = Path(__file__).resolve().parents[1] / "app" / "agents"


def test_answer_mixin_inherits_split_modules() -> None:
    assert issubclass(BaseballAgentAnswerMixin, BaseballAgentExplainerAnswerMixin)
    assert issubclass(BaseballAgentAnswerMixin, BaseballAgentPlayerAnswerMixin)

    for method_name in (
        "_build_known_explainer_answer",
        "_build_multi_player_narrative_answer",
        "_build_player_comparison_answer",
        "_build_fast_path_answer",
        "_build_regulation_chat_answer",
    ):
        assert hasattr(BaseballAgentAnswerMixin, method_name)


def test_split_answer_modules_do_not_bypass_agent_clock() -> None:
    for filename in (
        "baseball_agent_answers_explainer.py",
        "baseball_agent_answers_player.py",
    ):
        text = (AGENTS_DIR / filename).read_text(encoding="utf-8")
        assert "from ..core.time import" not in text
