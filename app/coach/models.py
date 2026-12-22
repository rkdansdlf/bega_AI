"""Dataclass models for AI Coach game evidence and assessments.

Extracted from ``app/routers/coach.py`` (PR 2). Re-exported from
``app/routers/coach.py`` so existing callers and tests keep working unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class EvidenceSeriesState:
    stage_label: str = "REGULAR"
    round_display: str = "정규시즌"
    game_no: Optional[int] = None
    previous_games: int = 0
    confirmed_previous_games: int = 0
    home_team_wins: int = 0
    away_team_wins: int = 0
    series_state_partial: bool = False
    series_state_hint_mismatch: bool = False

    def matchup_label(self) -> str:
        if self.game_no is None:
            return self.round_display
        return f"{self.round_display} {self.game_no}차전"

    def has_confirmed_score(self) -> bool:
        return (
            self.game_no is not None
            and self.previous_games > 0
            and not self.series_state_partial
        )

    def summary_text(self, home_team_name: str, away_team_name: str) -> str:
        if self.game_no is None:
            return f"{self.round_display} 전황 데이터가 없습니다."
        if self.previous_games <= 0:
            return f"{self.matchup_label()} 시작 전입니다."
        if self.series_state_partial:
            return (
                f"{self.matchup_label()}입니다. "
                "시리즈 전적은 DB 이력 부족으로 축약 표시합니다."
            )
        return (
            f"{self.round_display} 시리즈 전적: "
            f"{away_team_name} {self.away_team_wins}승 "
            f"{home_team_name} {self.home_team_wins}승 "
            f"(이번 경기는 {self.game_no}차전)"
        )


@dataclass
class GameEvidence:
    season_year: int
    home_team_code: str
    away_team_code: Optional[str]
    home_team_name: str
    away_team_name: str
    game_id: Optional[str] = None
    game_row_found: bool = False
    season_id: Optional[int] = None
    game_date: Optional[str] = None
    game_status: str = "UNKNOWN"
    game_status_bucket: str = "UNKNOWN"
    league_type_code: Optional[int] = None
    stage_label: str = "REGULAR"
    round_display: str = "정규시즌"
    stage_game_no_hint: Optional[int] = None
    home_score: Optional[int] = None
    away_score: Optional[int] = None
    winning_team_code: Optional[str] = None
    winning_team_name: Optional[str] = None
    home_pitcher: Optional[str] = None
    away_pitcher: Optional[str] = None
    lineup_announced: bool = False
    home_lineup: List[str] = field(default_factory=list)
    away_lineup: List[str] = field(default_factory=list)
    summary_items: List[str] = field(default_factory=list)
    stadium_name: Optional[str] = None
    start_time: Optional[str] = None
    weather: Optional[str] = None
    series_state: Optional[EvidenceSeriesState] = None
    used_evidence: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class GameEvidenceAssessment:
    used_evidence: List[str]
    root_causes: List[str]
    expected_data_quality: str
    home_pitcher_present: bool
    away_pitcher_present: bool
    lineup_announced: bool
    summary_present: bool
    metadata_present: bool
    series_context_available: bool


__all__ = [
    "EvidenceSeriesState",
    "GameEvidence",
    "GameEvidenceAssessment",
]
