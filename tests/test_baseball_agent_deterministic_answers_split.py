"""Contract tests for the mixin split of baseball_agent_deterministic_answers.py."""

from __future__ import annotations

from pathlib import Path

from app.agents.baseball_agent_deterministic_answers import (
    BaseballAgentDeterministicAnswerMixin,
    _COUNTING_LEADERBOARD_STATS,
    _LEADERBOARD_QUALITY_TOP_N,
    _leaderboard_data_quality_issue,
)
from app.agents.baseball_agent_deterministic_chat_teams import (
    BaseballAgentDeterministicChatTeamsMixin,
)
from app.agents.baseball_agent_deterministic_stats import (
    BaseballAgentDeterministicStatsMixin,
)

AGENTS_DIR = Path(__file__).resolve().parents[1] / "app" / "agents"


def test_deterministic_mixin_inherits_split_modules() -> None:
    assert issubclass(
        BaseballAgentDeterministicAnswerMixin,
        BaseballAgentDeterministicChatTeamsMixin,
    )
    assert issubclass(
        BaseballAgentDeterministicAnswerMixin,
        BaseballAgentDeterministicStatsMixin,
    )
    assert "home_runs" in _COUNTING_LEADERBOARD_STATS
    assert _LEADERBOARD_QUALITY_TOP_N == 5

    for method_name in (
        "_build_schedule_range_chat_answer",
        "_build_team_standings_chat_answer",
        "_build_korean_series_winner_chat_answer",
        "_build_player_stats_answer",
        "_build_leaderboard_answer",
        "_build_leaderboard_chat_answer",
        "_build_structured_deterministic_answer",
        "_build_chat_reference_answer",
    ):
        assert hasattr(BaseballAgentDeterministicAnswerMixin, method_name)


def test_leaderboard_data_quality_issue_detects_zero_counting_leaders() -> None:
    issue = _leaderboard_data_quality_issue(
        {
            "stat_name": "home_runs",
            "sort_order": "DESC",
            "leaderboard": [{"stat_value": 0} for _ in range(5)],
        }
    )
    assert issue is not None and "home_runs" in issue

    ok = _leaderboard_data_quality_issue(
        {
            "stat_name": "era",
            "sort_order": "ASC",
            "leaderboard": [{"stat_value": 0} for _ in range(5)],
        }
    )
    assert ok is None


def test_split_deterministic_modules_do_not_bypass_agent_clock() -> None:
    for filename in (
        "baseball_agent_deterministic_chat_teams.py",
        "baseball_agent_deterministic_stats.py",
    ):
        text = (AGENTS_DIR / filename).read_text(encoding="utf-8")
        assert "from ..core.time import" not in text
