"""Unit tests for the pure BaseballAgentExplainerAnswerMixin helper."""

from __future__ import annotations

import pytest

from app.agents.baseball_agent_answers_explainer import (
    BaseballAgentExplainerAnswerMixin,
)


@pytest.fixture
def explainer() -> BaseballAgentExplainerAnswerMixin:
    return BaseballAgentExplainerAnswerMixin()


@pytest.mark.parametrize(
    ("query", "expected_keyword"),
    [
        ("BABIP가 뭐야?", "BABIP"),
        ("WHIP 뜻 알려줘", "WHIP"),
        ("QS 기준이 뭐야", "QS"),
        ("체인지업 구종 설명해줘", "체인지업"),
        ("히트 앤 런 작전", "히트앤런"),
        ("필승조 역할", "필승조"),
        ("인필드 플라이 룰", "인필드 플라이"),
        ("보크가 뭐야", "보크"),
        ("낫아웃 상황 설명", "낫아웃"),
        ("프레이밍이 뭐야?", "프레이밍"),
        ("번트 작전 설명", "번트"),
        ("병살타 뜻", "병살타"),
        ("태그업 규칙", "태그업"),
        ("비디오 판독 기준", "비디오 판독"),
        ("승리 투수 조건", "승리투수"),
        ("풀카운트가 뭐야", "풀카운트"),
        ("아웃카운트 개념", "3아웃"),
    ],
)
def test_known_explainer_returns_matching_topic_text(
    explainer: BaseballAgentExplainerAnswerMixin,
    query: str,
    expected_keyword: str,
) -> None:
    answer = explainer._build_known_explainer_answer(
        query,
        grounding_mode="explainer",
        source_tier="general",
    )
    assert answer is not None
    assert expected_keyword in answer


@pytest.mark.parametrize(
    "query",
    [
        "",
        "2025년 KIA 팀 ERA 알려줘",
        "오늘 잠실 경기 몇 시야?",
    ],
)
def test_known_explainer_returns_none_for_non_explainer_queries(
    explainer: BaseballAgentExplainerAnswerMixin,
    query: str,
) -> None:
    assert (
        explainer._build_known_explainer_answer(
            query,
            grounding_mode="explainer",
            source_tier="general",
        )
        is None
    )
