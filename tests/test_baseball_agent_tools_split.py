"""Contract tests for the domain mixin split of baseball_agent_tools.py."""

from __future__ import annotations

from pathlib import Path

from app.agents.baseball_agent_tools import (
    TEAM_CODE_TO_NAME,
    BaseballAgentToolsMixin,
    _LEADERBOARD_LIMIT_MAX,
    _LEADERBOARD_LIMIT_MIN,
)
from app.agents.baseball_agent_tools_players import BaseballAgentPlayerToolsMixin
from app.agents.baseball_agent_tools_registration import (
    BaseballAgentToolsRegistrationMixin,
)
from app.agents.baseball_agent_tools_teams import BaseballAgentTeamToolsMixin

AGENTS_DIR = Path(__file__).resolve().parents[1] / "app" / "agents"


def test_tools_mixin_inherits_split_domain_mixins() -> None:
    assert issubclass(BaseballAgentToolsMixin, BaseballAgentToolsRegistrationMixin)
    assert issubclass(BaseballAgentToolsMixin, BaseballAgentPlayerToolsMixin)
    assert issubclass(BaseballAgentToolsMixin, BaseballAgentTeamToolsMixin)
    assert _LEADERBOARD_LIMIT_MIN <= _LEADERBOARD_LIMIT_MAX
    assert "LG" in TEAM_CODE_TO_NAME

    for method_name in (
        "_register_tools",
        "_tool_get_player_stats",
        "_tool_get_leaderboard",
        "_tool_compare_players",
        "_tool_get_team_summary",
        "_tool_get_team_rank",
        "_tool_get_korean_series_winner",
        "_tool_get_award_winners",
    ):
        assert hasattr(BaseballAgentToolsMixin, method_name)


def test_split_tool_modules_do_not_bypass_agent_clock() -> None:
    for filename in (
        "baseball_agent_tools_registration.py",
        "baseball_agent_tools_players.py",
        "baseball_agent_tools_teams.py",
    ):
        text = (AGENTS_DIR / filename).read_text(encoding="utf-8")
        assert "from ..core.time import" not in text
