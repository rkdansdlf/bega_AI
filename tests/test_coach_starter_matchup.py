"""Unit tests for probable starting pitcher stats integration in AI Coach."""

from __future__ import annotations

import unittest
from contextlib import asynccontextmanager
from unittest.mock import patch

from app.coach.models import GameEvidence, GameEvidenceAssessment
from app.routers import coach as coach_router


class CoachStarterMatchupFormattingTests(unittest.TestCase):
    def test_format_starter_pitcher_stats_summary_full_fields(self) -> None:
        summary = coach_router._format_starter_pitcher_stats_summary(
            "LG 트윈스",
            "임찬규",
            {
                "season_year": 2026,
                "games": 14,
                "games_started": 14,
                "wins": 8,
                "losses": 3,
                "era": 2.95,
                "whip": 1.12,
                "innings_pitched": 85.1,
                "strikeouts": 74,
            },
        )
        self.assertEqual(
            summary,
            "LG 트윈스 임찬규 (2026시즌): 14경기(14선발), 8승 3패, ERA 2.95, WHIP 1.12, 85.1이닝, 74탈삼진",
        )

    def test_format_starter_pitcher_stats_summary_returns_none_when_empty(self) -> None:
        self.assertIsNone(
            coach_router._format_starter_pitcher_stats_summary(
                "LG 트윈스", "임찬규", {}
            )
        )
        self.assertIsNone(
            coach_router._format_starter_pitcher_stats_summary(
                "LG 트윈스", "", {"era": 3.1}
            )
        )

    def test_build_coach_fact_sheet_registers_starter_stats_and_numeric_tokens(
        self,
    ) -> None:
        evidence = GameEvidence(
            game_id="20260726LGSS0",
            game_date="2026-07-26",
            season_year=2026,
            season_id=2026,
            stage_label="REGULAR",
            round_display="정규시즌",
            game_status_bucket="SCHEDULED",
            home_team_code="SS",
            home_team_name="삼성 라이온즈",
            away_team_code="LG",
            away_team_name="LG 트윈스",
            home_pitcher="원태인",
            away_pitcher="임찬규",
            game_row_found=True,
        )
        assessment = GameEvidenceAssessment(
            used_evidence=["game", "kbo_seasons"],
            root_causes=["missing_lineups"],
            expected_data_quality="partial",
            home_pitcher_present=True,
            away_pitcher_present=True,
            lineup_announced=False,
            summary_present=False,
            metadata_present=True,
            series_context_available=False,
        )
        tool_results = {
            "home": {},
            "away": {},
            "starter_matchup": {
                "away": {
                    "player_name": "임찬규",
                    "team_code": "LG",
                    "pitching_stats": {
                        "season_year": 2026,
                        "games": 14,
                        "games_started": 14,
                        "wins": 8,
                        "losses": 3,
                        "era": 2.95,
                        "whip": 1.12,
                        "innings_pitched": 85.1,
                        "strikeouts": 74,
                    },
                },
                "home": {
                    "player_name": "원태인",
                    "team_code": "SS",
                    "pitching_stats": {
                        "season_year": 2026,
                        "games": 15,
                        "games_started": 15,
                        "wins": 9,
                        "losses": 4,
                        "era": 3.10,
                        "whip": 1.08,
                        "innings_pitched": 92.0,
                        "strikeouts": 81,
                    },
                },
            },
        }
        fact_sheet = coach_router._build_coach_fact_sheet(
            evidence, tool_results, {"임찬규", "원태인"}, assessment
        )
        joined = "\n".join(fact_sheet.fact_lines)
        self.assertIn("예고 선발 기록", joined)
        self.assertIn("임찬규", joined)
        self.assertIn("ERA 2.95", joined)
        self.assertIn("원태인", joined)
        self.assertIn("ERA 3.10", joined)
        self.assertIn("2.95", fact_sheet.allowed_numeric_tokens)
        self.assertIn("3.10", fact_sheet.allowed_numeric_tokens)

    def test_format_coach_context_includes_starter_section(self) -> None:
        context = coach_router._format_coach_context(
            {
                "starter_matchup": {
                    "away": {
                        "player_name": "임찬규",
                        "pitching_stats": {
                            "era": 2.95,
                            "whip": 1.12,
                            "wins": 8,
                            "losses": 3,
                        },
                    },
                    "home": {
                        "player_name": "원태인",
                        "pitching_stats": {
                            "era": 3.10,
                            "whip": 1.08,
                            "wins": 9,
                            "losses": 4,
                        },
                    },
                }
            },
            ["starter"],
        )
        self.assertIn("### ⚾ 예고 선발 투수 시즌 기록", context)
        self.assertIn("원정 임찬규", context)
        self.assertIn("홈 원태인", context)

    def test_announced_starters_without_stats_keep_confirmed_fact(self) -> None:
        evidence = GameEvidence(
            season_year=2026,
            home_team_code="SS",
            home_team_name="삼성 라이온즈",
            away_team_code="LG",
            away_team_name="LG 트윈스",
            home_pitcher="원태인",
            away_pitcher="임찬규",
        )
        assessment = GameEvidenceAssessment(
            root_causes=[],
            expected_data_quality="partial",
            used_evidence=[],
            home_pitcher_present=True,
            away_pitcher_present=True,
            lineup_announced=False,
            summary_present=False,
            metadata_present=True,
            series_context_available=False,
        )
        fact_sheet = coach_router._build_coach_fact_sheet(
            evidence, {"home": {}, "away": {}}, set(), assessment
        )
        self.assertIn("발표 선발", "\n".join(fact_sheet.fact_lines))
        self.assertNotIn(
            "선발 정보가 완전히 확정되지 않았습니다.", fact_sheet.caveat_lines
        )


class CoachStarterStatsQueryTests(unittest.IsolatedAsyncioTestCase):
    async def test_team_mismatched_pitcher_is_dropped(self) -> None:
        class FakePool:
            @asynccontextmanager
            async def connection(self):
                yield object()

        class FakeQueryTool:
            def __init__(self, _conn) -> None:
                pass

            def get_team_code(self, code):
                return code

            async def get_player_season_stats(self, name, year, position):
                team = "LG" if name == "임찬규" else "KT"
                return {
                    "found": True,
                    "player_name": name,
                    "pitching_stats": {"team_code": team, "era": 2.95},
                }

            def __getattr__(self, _name):
                async def _empty(*args, **kwargs):
                    return {}

                return _empty

        with patch.object(coach_router, "DatabaseQueryTool", FakeQueryTool):
            results = await coach_router._execute_coach_tools_parallel(
                FakePool(),
                "SS",
                2026,
                ["starter"],
                "LG",
                home_pitcher_name="원태인",
                away_pitcher_name="임찬규",
            )

        self.assertEqual(set(results["starter_matchup"]), {"away"})


if __name__ == "__main__":
    unittest.main()
