"""app.core.rag_query_routing 순수 분류·패스트패스·일반 대화 단위 테스트."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from app.core.rag_query_routing import (
    build_general_conversation_result,
    is_game_flow_narrative_query,
    is_game_query,
    is_general_conversation,
    is_statistical_query,
    should_force_agent_fast_path,
)


def _entity(**kwargs):
    defaults = {
        "player_name": None,
        "team_id": None,
        "stat_type": None,
        "stat_leader": None,
    }
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


class TestRagQueryRouting(unittest.TestCase):
    def test_statistical_query_distinguishes_chitchat_from_stats(self) -> None:
        self.assertFalse(is_statistical_query("안녕 반가워", _entity()))
        self.assertTrue(
            is_statistical_query(
                "2025년 김도영 타율 알려줘",
                _entity(player_name="김도영", stat_type="batting"),
            )
        )

    def test_game_query_matches_keywords_dates_and_matchups(self) -> None:
        self.assertTrue(is_game_query("2025-10-15 LG vs 두산"))
        self.assertTrue(is_game_query("어제 경기 박스스코어"))
        self.assertFalse(is_game_query("OPS 정의가 뭐야"))

    def test_game_flow_narrative_query_detects_turning_point_phrases(self) -> None:
        self.assertTrue(is_game_flow_narrative_query("이 경기 승부처가 언제 갈렸어?"))
        self.assertFalse(is_game_flow_narrative_query("2025년 홈런왕 누구야"))

    def test_should_force_agent_fast_path_checks_leader_player_team_and_keywords(
        self,
    ) -> None:
        self.assertTrue(
            should_force_agent_fast_path("홈런 1위", _entity(stat_leader="hr"))
        )
        self.assertTrue(
            should_force_agent_fast_path(
                "김도영 시즌 성적", _entity(player_name="김도영")
            )
        )
        self.assertTrue(
            should_force_agent_fast_path("LG 최근 5경기 흐름", _entity(team_id="LG"))
        )
        self.assertTrue(should_force_agent_fast_path("현재 순위 알려줘", _entity()))
        self.assertFalse(should_force_agent_fast_path("KBO 규정 설명해줘", _entity()))

    def test_general_conversation_excludes_baseball_keywords(self) -> None:
        self.assertTrue(is_general_conversation("안녕 누구야?"))
        self.assertFalse(is_general_conversation("안녕 OPS가 뭐야?"))

    def test_build_general_conversation_result_handles_knowledge_chat_and_fallback(
        self,
    ) -> None:
        ops_res = build_general_conversation_result("OPS 설명해줘")
        self.assertEqual(ops_res["intent"], "knowledge_explanation")
        self.assertIn("출루율", ops_res["answer"])

        hi_res = build_general_conversation_result("안녕하세요")
        self.assertEqual(hi_res["intent"], "general_conversation")
        self.assertIn("BEGA", hi_res["answer"])

        fallback_res = build_general_conversation_result("아무 말이나")
        self.assertEqual(fallback_res["strategy"], "conversation_handler")
        self.assertIn("홈런왕 TOP 5", fallback_res["answer"])


if __name__ == "__main__":
    unittest.main()
