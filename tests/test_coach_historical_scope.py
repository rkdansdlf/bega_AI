"""Unit tests for historical completed-game season-metrics scope caveat in AI Coach."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone, timedelta

from app.coach.models import GameEvidence, GameEvidenceAssessment
from app.routers import coach as coach_router
from app.schemas.coach_tool_payload import CoachTeamPayload

KST = timezone(timedelta(hours=9))


def _sample_evidence(game_date: str, status_bucket: str = "COMPLETED") -> GameEvidence:
    return GameEvidence(
        game_id="20260510LGSS0",
        game_date=game_date,
        season_year=2026,
        season_id=2026,
        stage_label="REGULAR",
        round_display="정규시즌",
        game_status_bucket=status_bucket,
        home_team_code="SS",
        home_team_name="삼성 라이온즈",
        away_team_code="LG",
        away_team_name="LG 트윈스",
        game_row_found=True,
    )


def _sample_assessment() -> GameEvidenceAssessment:
    return GameEvidenceAssessment(
        used_evidence=["game", "kbo_seasons"],
        root_causes=[],
        expected_data_quality="grounded",
        home_pitcher_present=True,
        away_pitcher_present=True,
        lineup_announced=True,
        summary_present=True,
        metadata_present=True,
        series_context_available=False,
    )


class CoachHistoricalMetricsScopeTests(unittest.TestCase):
    def test_is_historical_completed_review_checks_date_and_status(self) -> None:
        now = datetime(2026, 7, 26, 15, 0, tzinfo=KST)
        self.assertTrue(
            coach_router._is_historical_completed_review(
                _sample_evidence("2026-05-10", "COMPLETED"), now=now
            )
        )
        self.assertFalse(
            coach_router._is_historical_completed_review(
                _sample_evidence("2026-07-26", "COMPLETED"), now=now
            )
        )
        self.assertFalse(
            coach_router._is_historical_completed_review(
                _sample_evidence("2026-05-10", "SCHEDULED"), now=now
            )
        )

    def test_fact_sheet_adds_caveat_for_historical_completed_game_with_season_metrics(
        self,
    ) -> None:
        evidence = _sample_evidence("2020-05-10", "COMPLETED")
        tool_results = {
            "home": {"advanced": {"metrics": {"batting": {"ops": 0.782}}}},
            "away": {},
        }
        fact_sheet = coach_router._build_coach_fact_sheet(
            evidence, tool_results, set(), _sample_assessment()
        )
        self.assertIn(
            coach_router._HISTORICAL_SEASON_METRICS_CAVEAT,
            fact_sheet.caveat_lines,
        )

    def test_fact_sheet_skips_caveat_for_scheduled_game(self) -> None:
        evidence = _sample_evidence("2020-05-10", "SCHEDULED")
        tool_results = {
            "home": {"advanced": {"metrics": {"batting": {"ops": 0.782}}}},
            "away": {},
        }
        fact_sheet = coach_router._build_coach_fact_sheet(
            evidence, tool_results, set(), _sample_assessment()
        )
        self.assertNotIn(
            coach_router._HISTORICAL_SEASON_METRICS_CAVEAT,
            fact_sheet.caveat_lines,
        )

    def test_format_coach_context_emits_scope_notice_when_enabled(self) -> None:
        tool_results = {
            "home": {"advanced": {"metrics": {"batting": {"ops": 0.782}}}},
        }
        ctx = coach_router._format_coach_context(
            tool_results, ["batting"], is_historical_completed_review=True
        )
        self.assertIn("### ⏱️ 지표 기준 시점 안내", ctx)
        self.assertIn("시즌 누적 기준", ctx)

    def test_metric_detection_ignores_empty_compressed_payload(self) -> None:
        def compressed(team_data):
            return CoachTeamPayload.from_team_data_dict(
                team_data, team_id="SS"
            ).to_factsheet_dict()

        self.assertFalse(
            coach_router._has_season_cumulative_team_metrics(
                {"home": compressed({}), "away": {"error": "tool_fetch_failed"}}
            )
        )
        self.assertTrue(
            coach_router._has_season_cumulative_team_metrics(
                {
                    "home": compressed(
                        {
                            "player_form_signals": {
                                "batters": [
                                    {
                                        "player_name": "구자욱",
                                        "season_metrics": {"ops": 0.9},
                                    }
                                ]
                            }
                        }
                    )
                }
            )
        )


if __name__ == "__main__":
    unittest.main()
