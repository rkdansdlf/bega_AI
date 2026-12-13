import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.agents.baseball_agent import BaseballStatisticsAgent

LEADERBOARD_PATHS = (
    ("home_runs", "batting"),
    ("strikeouts", "pitching"),
    ("home_win_rate", "batting"),
)


@pytest.mark.parametrize("stat_name,position", LEADERBOARD_PATHS)
@pytest.mark.parametrize(
    "limit",
    (0, 101, 1_000_000, -1, True, 1.5, "100"),
)
def test_invalid_leaderboard_limit_is_rejected_before_database_query(
    stat_name: str, position: str, limit: object
) -> None:
    query = AsyncMock()
    agent = object.__new__(BaseballStatisticsAgent)
    agent.db_query_tool = SimpleNamespace(get_team_leaderboard=query)

    result = asyncio.run(
        agent._tool_get_leaderboard(
            stat_name=stat_name,
            year=2025,
            position=position,
            limit=limit,
        )
    )

    assert result.success is False
    assert result.data["error"] == "INVALID_LEADERBOARD_LIMIT"
    assert result.data["minimum"] == 1
    assert result.data["maximum"] == 100
    query.assert_not_awaited()


@pytest.mark.parametrize("stat_name,position", LEADERBOARD_PATHS)
@pytest.mark.parametrize("limit", (1, 100))
def test_leaderboard_limit_boundaries_reach_database_query(
    stat_name: str, position: str, limit: int
) -> None:
    query = AsyncMock(
        return_value={
            "error": None,
            "found": True,
            "leaderboard": [{"stat_name": stat_name}],
            "season_data_available": True,
        }
    )
    agent = object.__new__(BaseballStatisticsAgent)
    agent.db_query_tool = SimpleNamespace(get_team_leaderboard=query)

    result = asyncio.run(
        agent._tool_get_leaderboard(
            stat_name=stat_name,
            year=2025,
            position=position,
            limit=limit,
        )
    )

    assert result.success is True
    query.assert_awaited_once_with(stat_name, 2025, position, None, limit)
