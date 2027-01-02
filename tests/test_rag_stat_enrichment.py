"""app.core.rag_stat_enrichment 순수 스코어링·분류·폴백 컨텍스트 단위 테스트."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from app.core.rag_stat_enrichment import (
    EMBEDDING_FAILED_PREFIX,
    MetaWrapper,
    _build_db_unavailable_context,
    _build_embedding_failed_context,
    _history_context_block,
    _history_for_messages,
    process_and_enrich_docs,
    score_stat_doc,
)


class TestRagStatEnrichment(unittest.TestCase):
    def test_meta_wrapper_uses_row_id_and_content_hash(self) -> None:
        w1 = MetaWrapper({"source_row_id": "r1", "content_hash": "h1", "extra": 1})
        w2 = MetaWrapper({"source_row_id": "r1", "content_hash": "h1", "extra": 2})
        w3 = MetaWrapper({"source_row_id": "r1", "content_hash": "h2"})
        self.assertEqual(w1, w2)
        self.assertEqual(hash(w1), hash(w2))
        self.assertNotEqual(w1, w3)

    def test_score_stat_doc_returns_precalculated_score_without_recomputing(
        self,
    ) -> None:
        meta = {"player_name": "Kim", "score": 112.5}
        processed, warning = score_stat_doc("player_season_batting", meta)
        self.assertEqual(processed, meta)
        self.assertIsNone(warning)

    def test_score_stat_doc_filters_low_sample_pitcher_and_batter(self) -> None:
        p_res, p_warn = score_stat_doc(
            "player_season_pitching",
            {"player_name": "RookieP", "innings_pitched": 10.0, "games_started": 0},
        )
        self.assertIsNone(p_res)
        self.assertIn("표본 부족", p_warn or "")

        b_res, b_warn = score_stat_doc(
            "player_season_batting",
            {"player_name": "RookieB", "plate_appearances": 20},
        )
        self.assertIsNone(b_res)
        self.assertIn("표본 부족", b_warn or "")

    def test_process_and_enrich_docs_sorts_and_flags_ambiguous_player_name(
        self,
    ) -> None:
        docs = [
            {
                "source_table": "player_season_pitching",
                "meta": {"player_name": "SameName", "name": "SameName", "score": 12.0},
            },
            {
                "source_table": "player_season_pitching",
                "meta": {"player_name": "Ace", "name": "Ace", "score": 5.0},
            },
            {
                "source_table": "player_season_batting",
                "meta": {"player_name": "SameName", "name": "SameName", "score": 88.0},
            },
            {
                "source_table": "player_season_batting",
                "meta": {"player_name": "Slugger", "name": "Slugger", "score": 120.0},
            },
            {"source_table": "awards", "meta": {"award": "MVP"}},
        ]
        result = process_and_enrich_docs(
            docs,
            2025,
            stat_doc_processor=lambda table, wrapper: (wrapper.meta, None),
            league_context="ctx",
        )
        self.assertEqual([p["name"] for p in result["pitchers"]], ["Ace", "SameName"])
        self.assertEqual(
            [b["name"] for b in result["batters"]], ["Slugger", "SameName"]
        )
        self.assertEqual(len(result["awards"]), 1)
        self.assertTrue(any("SameName" in w for w in result["warnings"]))

    def test_history_and_fallback_context_builders(self) -> None:
        history = [
            {"role": "system", "content": "ignored"},
            {"role": "user", "content": "  안녕  "},
            {"role": "assistant", "content": "반갑습니다"},
        ]
        self.assertEqual(
            _history_for_messages(history),
            [
                {"role": "user", "content": "안녕"},
                {"role": "assistant", "content": "반갑습니다"},
            ],
        )
        block = _history_context_block(history)
        self.assertIn("### 이전 대화 맥락", block)
        self.assertIn("- 사용자: 안녕", block)

        ef = SimpleNamespace(
            season_year=2025, player_name="김도영", team_id="KIA", stat_type="batting"
        )
        db_ctx = _build_db_unavailable_context("김도영 타율", ef, 2025)
        self.assertIn("요청 연도: 2025년", db_ctx)
        self.assertIn("선수명: 김도영", db_ctx)

        emb_ctx = _build_embedding_failed_context("김도영 타율", ef, 2025)
        self.assertIn(EMBEDDING_FAILED_PREFIX, emb_ctx)
        self.assertIn("기준 연도: 2025년", emb_ctx)


if __name__ == "__main__":
    unittest.main()
