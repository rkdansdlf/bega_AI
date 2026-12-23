"""Unit tests for LIVE and DELAYED/RAIN_CANCELLED status handling in AI Coach."""

from __future__ import annotations

import unittest

from app.coach.cache import (
    COMPLETED_CACHE_TTL_SECONDS,
    LIVE_CACHE_TTL_SECONDS,
    VOLATILE_CACHE_TTL_SECONDS,
    _cache_ttl_seconds_for_status_bucket,
)
from app.coach.deterministic import _build_deterministic_headline
from app.coach.models import GameEvidence, GameEvidenceAssessment
from app.routers import coach as coach_router


class CoachLiveAndDelayedStatusTests(unittest.TestCase):
    def test_cache_ttl_uses_short_ttl_for_live_games(self) -> None:
        self.assertEqual(
            _cache_ttl_seconds_for_status_bucket("LIVE"), LIVE_CACHE_TTL_SECONDS
        )
        self.assertEqual(
            _cache_ttl_seconds_for_status_bucket("IN_PROGRESS"), LIVE_CACHE_TTL_SECONDS
        )
        self.assertEqual(
            _cache_ttl_seconds_for_status_bucket("COMPLETED"),
            COMPLETED_CACHE_TTL_SECONDS,
        )
        self.assertEqual(
            _cache_ttl_seconds_for_status_bucket("SCHEDULED"),
            VOLATILE_CACHE_TTL_SECONDS,
        )

    def test_unavailable_status_messages_cover_delayed_and_rain_cancelled(self) -> None:
        self.assertIsNotNone(
            coach_router._get_unavailable_game_status_message("DELAYED")
        )
        self.assertIsNotNone(
            coach_router._get_unavailable_game_status_message("RAIN_CANCELLED")
        )
        self.assertIsNone(coach_router._get_unavailable_game_status_message("LIVE"))

    def test_build_coach_query_frames_live_games_without_live_score_speculation(
        self,
    ) -> None:
        q = coach_router._build_coach_query(
            "LG 트윈스",
            ["batting"],
            opponent_name="삼성 라이온즈",
            game_status_bucket="LIVE",
        )
        self.assertIn("진행 중 경기", q)
        self.assertIn("실시간 이닝이나 스코어는 추정하지 마", q)

    def test_fact_sheet_adds_live_caveat_only_for_live_games(self) -> None:
        assessment = GameEvidenceAssessment(
            used_evidence=["game"],
            root_causes=[],
            expected_data_quality="partial",
            home_pitcher_present=True,
            away_pitcher_present=True,
            lineup_announced=True,
            summary_present=False,
            metadata_present=True,
            series_context_available=False,
        )
        live_ev = GameEvidence(
            game_id="20260726LGSS0",
            game_date="2026-07-26",
            season_year=2026,
            season_id=2026,
            stage_label="REGULAR",
            round_display="정규시즌",
            game_status_bucket="LIVE",
            home_team_code="SS",
            home_team_name="삼성 라이온즈",
            away_team_code="LG",
            away_team_name="LG 트윈스",
            game_row_found=True,
        )
        fs_live = coach_router._build_coach_fact_sheet(live_ev, {}, set(), assessment)
        self.assertIn(coach_router._LIVE_GAME_BASELINE_CAVEAT, fs_live.caveat_lines)

        sched_ev = GameEvidence(
            **{**live_ev.__dict__, "game_status_bucket": "SCHEDULED"}
        )
        fs_sched = coach_router._build_coach_fact_sheet(sched_ev, {}, set(), assessment)
        self.assertNotIn(coach_router._LIVE_GAME_BASELINE_CAVEAT, fs_sched.caveat_lines)

    def test_deterministic_headline_labels_live_games(self) -> None:
        live_ev = GameEvidence(
            game_id="20260726LGSS0",
            game_date="2026-07-26",
            season_year=2026,
            season_id=2026,
            stage_label="REGULAR",
            round_display="정규시즌",
            game_status_bucket="LIVE",
            home_team_code="SS",
            home_team_name="삼성 라이온즈",
            away_team_code="LG",
            away_team_name="LG 트윈스",
            home_pitcher="원태인",
            away_pitcher="임찬규",
            game_row_found=True,
        )
        headline = _build_deterministic_headline(live_ev, {})
        self.assertIn("진행 중 경기 브리핑", headline)


if __name__ == "__main__":
    unittest.main()
