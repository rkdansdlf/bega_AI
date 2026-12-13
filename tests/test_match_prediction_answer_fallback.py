"""Regression coverage for deterministic match-prediction failure answers."""

import pytest

from app.agents.baseball_agent import BaseballStatisticsAgent
from app.agents.tool_caller import ToolResult


@pytest.mark.parametrize("persona", ["analysis", "chat"])
@pytest.mark.asyncio
async def test_match_prediction_query_failure_uses_matchup_specific_fallback(persona):
    agent = object.__new__(BaseballStatisticsAgent)
    agent._is_team_analysis_query = lambda *_args: False
    agent._source_tier_from_tool_results = lambda *_args: "database"
    agent._resolve_as_of_date = lambda *_args: "2025-10-01"
    agent._build_known_explainer_answer = lambda *_args, **_kwargs: None
    agent._build_known_latest_answer = lambda *_args, **_kwargs: None
    agent._build_direct_leaderboard_answer = lambda *_args, **_kwargs: None
    agent._has_meaningful_tool_results = lambda *_args: False

    result = await agent._generate_verified_answer(
        "2025 SYNTHETIC_PITCHER vs SYNTHETIC_BATTER 상대 전적 타율 예측",
        [
            ToolResult(
                success=False,
                data={"error": "BASEBALL_QUERY_FAILED"},
                message="BASEBALL_QUERY_FAILED: baseball data query failed.",
            )
        ],
        {"persona": persona, "intent": "match_prediction"},
    )

    assert result["verified"] is False
    assert "맞대결 예측" in result["answer"]
    assert "예측을 보류" in result["answer"]
    assert "순위표" not in result["answer"]
    assert "홈런 랭킹" not in result["answer"]
