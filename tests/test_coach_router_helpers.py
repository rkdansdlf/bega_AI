"""app.routers.coach 순수 헬퍼 함수 단위 테스트.

_read_flag_env, _read_int_env, _grounding_reason_message,
_normalize_grounding_reasons, _merge_grounding_warnings,
_build_fact_line, _safe_int_value, _extract_tool_player_stats,
_player_form_signals, _best_form_signal, _team_form_score,
_form_status_label, _form_status_trend_label,
_summary_item_is_clutch_like, _clutch_moments,
_completed_game_is_draw, _completed_result_margin,
_completed_scoreline_text, _completed_winner_code 를
DB/LLM 없이 검증한다.
"""

from __future__ import annotations

import os
from typing import Any, Dict

import pytest

from app.routers.coach import (
    GameEvidence,
    _best_form_signal,
    _build_fact_line,
    _clutch_moments,
    _completed_game_is_draw,
    _completed_result_margin,
    _completed_scoreline_text,
    _completed_winner_code,
    _extract_tool_player_stats,
    _form_status_label,
    _form_status_trend_label,
    _grounding_reason_message,
    _merge_grounding_warnings,
    _normalize_grounding_reasons,
    _player_form_signals,
    _read_flag_env,
    _read_int_env,
    _safe_int_value,
    _summary_item_is_clutch_like,
    _team_form_score,
)


def _evidence(**kwargs) -> GameEvidence:
    """테스트용 GameEvidence 생성 (최소 필수 필드 기본값 제공)."""
    defaults = dict(
        season_year=2025,
        home_team_code="KIA",
        away_team_code="LG",
        home_team_name="KIA 타이거즈",
        away_team_name="LG 트윈스",
    )
    defaults.update(kwargs)
    return GameEvidence(**defaults)


def _team_data_with_signals(
    batter_score: float | None = None,
    pitcher_score: float | None = None,
) -> Dict[str, Any]:
    """player_form_signals 를 포함하는 team_data 생성 헬퍼."""
    signals: Dict[str, Any] = {}
    if batter_score is not None:
        signals["batters"] = [{"player_name": "타자A", "form_score": batter_score}]
    if pitcher_score is not None:
        signals["pitchers"] = [{"player_name": "투수A", "form_score": pitcher_score}]
    return {"player_form_signals": signals}


# ── TestReadFlagEnv ───────────────────────────────────────────────────────────


class TestReadFlagEnv:
    def test_env_one_returns_true(self, monkeypatch):
        monkeypatch.setenv("TEST_FLAG_ROUND19", "1")
        assert _read_flag_env("TEST_FLAG_ROUND19") is True

    def test_env_true_returns_true(self, monkeypatch):
        monkeypatch.setenv("TEST_FLAG_ROUND19", "true")
        assert _read_flag_env("TEST_FLAG_ROUND19") is True

    def test_env_uppercase_yes_returns_true(self, monkeypatch):
        monkeypatch.setenv("TEST_FLAG_ROUND19", "YES")
        assert _read_flag_env("TEST_FLAG_ROUND19") is True

    def test_env_zero_returns_false(self, monkeypatch):
        monkeypatch.setenv("TEST_FLAG_ROUND19", "0")
        assert _read_flag_env("TEST_FLAG_ROUND19") is False

    def test_unset_env_default_zero_returns_false(self, monkeypatch):
        monkeypatch.delenv("TEST_FLAG_ROUND19", raising=False)
        assert _read_flag_env("TEST_FLAG_ROUND19", "0") is False

    def test_unset_env_default_one_returns_true(self, monkeypatch):
        monkeypatch.delenv("TEST_FLAG_ROUND19", raising=False)
        assert _read_flag_env("TEST_FLAG_ROUND19", "1") is True


# ── TestReadIntEnv ────────────────────────────────────────────────────────────


class TestReadIntEnv:
    def test_env_int_value_returned(self, monkeypatch):
        monkeypatch.setenv("TEST_INT_ROUND19", "42")
        assert _read_int_env("TEST_INT_ROUND19", "0") == 42

    def test_unset_env_returns_default(self, monkeypatch):
        monkeypatch.delenv("TEST_INT_ROUND19", raising=False)
        assert _read_int_env("TEST_INT_ROUND19", "99") == 99

    def test_invalid_env_returns_default(self, monkeypatch):
        monkeypatch.setenv("TEST_INT_ROUND19", "not_an_int")
        assert _read_int_env("TEST_INT_ROUND19", "3000") == 3000

    def test_env_3000(self, monkeypatch):
        monkeypatch.setenv("TEST_INT_ROUND19", "3000")
        assert _read_int_env("TEST_INT_ROUND19", "100") == 3000


# ── TestGroundingReasonMessage ────────────────────────────────────────────────


class TestGroundingReasonMessage:
    def test_known_code_returns_korean_message(self):
        result = _grounding_reason_message("missing_starters")
        assert isinstance(result, str)
        assert len(result) > 5  # 실제 한국어 메시지

    def test_unknown_code_returns_fallback(self):
        result = _grounding_reason_message("unknown_code_xyz")
        assert "보수적" in result  # fallback 메시지에 "보수적" 포함

    def test_empty_code_returns_fallback(self):
        result = _grounding_reason_message("")
        assert isinstance(result, str)
        assert len(result) > 5


# ── TestNormalizeGroundingReasons ─────────────────────────────────────────────


class TestNormalizeGroundingReasons:
    def test_deduplicates_preserving_order(self):
        result = _normalize_grounding_reasons(["a", "a", "b"])
        assert result == ["a", "b"]

    def test_removes_falsy_values(self):
        result = _normalize_grounding_reasons(["a", "", "b", None])  # type: ignore[list-item]
        assert result == ["a", "b"]

    def test_empty_list_returns_empty(self):
        assert _normalize_grounding_reasons([]) == []

    def test_single_value_preserved(self):
        assert _normalize_grounding_reasons(["code"]) == ["code"]


# ── TestMergeGroundingWarnings ────────────────────────────────────────────────


class TestMergeGroundingWarnings:
    def test_adds_reason_message_to_empty_warnings(self):
        result = _merge_grounding_warnings([], ["missing_starters"])
        assert len(result) == 1
        assert isinstance(result[0], str)

    def test_does_not_duplicate_existing_message(self):
        # 같은 코드 두 번 → 메시지 중복 없이 한 번만
        msg = _grounding_reason_message("missing_starters")
        result = _merge_grounding_warnings([msg], ["missing_starters"])
        assert result.count(msg) == 1

    def test_unknown_reason_code_uses_fallback(self):
        result = _merge_grounding_warnings([], ["unknown_code_xyz"])
        assert len(result) == 1

    def test_empty_warnings_and_empty_reasons_returns_empty(self):
        assert _merge_grounding_warnings([], []) == []


# ── TestBuildFactLine ─────────────────────────────────────────────────────────


class TestBuildFactLine:
    def test_label_and_value_returns_formatted(self):
        result = _build_fact_line("홈런", "3개")
        assert result == "홈런: 3개"

    def test_none_value_returns_none(self):
        assert _build_fact_line("레이블", None) is None

    def test_whitespace_only_value_returns_none(self):
        assert _build_fact_line("레이블", "   ") is None

    def test_empty_value_returns_none(self):
        assert _build_fact_line("레이블", "") is None


# ── TestSafeIntValue ──────────────────────────────────────────────────────────


class TestSafeIntValue:
    def test_none_returns_default_zero(self):
        assert _safe_int_value(None) == 0

    def test_string_int_converted(self):
        assert _safe_int_value("42") == 42

    def test_invalid_string_returns_default(self):
        assert _safe_int_value("abc") == 0

    def test_float_truncated_to_int(self):
        assert _safe_int_value(3.7) == 3

    def test_none_with_custom_default(self):
        assert _safe_int_value(None, default=99) == 99

    def test_valid_int_returned(self):
        assert _safe_int_value(7) == 7


# ── TestExtractToolPlayerStats ────────────────────────────────────────────────


class TestExtractToolPlayerStats:
    def test_ops_formatted_3_decimal(self):
        result = _extract_tool_player_stats({"ops": 0.850})
        assert "OPS 0.850" in result

    def test_era_formatted_2_decimal(self):
        result = _extract_tool_player_stats({"era": 3.14})
        assert "ERA 3.14" in result

    def test_home_runs_formatted(self):
        result = _extract_tool_player_stats({"home_runs": 5})
        assert "5HR" in result

    def test_rbi_formatted(self):
        result = _extract_tool_player_stats({"rbi": 30})
        assert "30RBI" in result

    def test_non_dict_returns_empty(self):
        assert _extract_tool_player_stats("not_a_dict") == ""

    def test_four_stats_only_first_three_returned(self):
        result = _extract_tool_player_stats(
            {"ops": 0.800, "era": 3.0, "home_runs": 5, "rbi": 20}
        )
        parts = [p.strip() for p in result.split(",")]
        assert len(parts) == 3


# ── TestPlayerFormSignals ─────────────────────────────────────────────────────


class TestPlayerFormSignals:
    def test_returns_signals_for_valid_key(self):
        td = _team_data_with_signals(batter_score=7.5)
        result = _player_form_signals(td, "batters")
        assert len(result) == 1
        assert result[0]["player_name"] == "타자A"

    def test_missing_key_returns_empty(self):
        td = _team_data_with_signals(batter_score=7.5)
        assert _player_form_signals(td, "pitchers") == []

    def test_no_player_form_signals_returns_empty(self):
        assert _player_form_signals({}, "batters") == []

    def test_non_dict_items_filtered(self):
        td = {"player_form_signals": {"batters": ["not_a_dict", {"valid": True}]}}
        result = _player_form_signals(td, "batters")
        assert len(result) == 1
        assert "valid" in result[0]


# ── TestBestFormSignal ────────────────────────────────────────────────────────


class TestBestFormSignal:
    def test_returns_highest_form_score(self):
        td = {
            "player_form_signals": {
                "batters": [
                    {"form_score": 5.0},
                    {"form_score": 8.0},  # 최고
                    {"form_score": 6.0},
                ]
            }
        }
        result = _best_form_signal(td, "batters")
        assert result is not None
        assert result["form_score"] == 8.0

    def test_empty_signals_returns_none(self):
        assert _best_form_signal({}, "batters") is None

    def test_none_form_score_treated_as_negative(self):
        td = {
            "player_form_signals": {
                "batters": [{"form_score": None}, {"form_score": 3.0}]
            }
        }
        result = _best_form_signal(td, "batters")
        assert result is not None
        assert result["form_score"] == 3.0


# ── TestTeamFormScore ─────────────────────────────────────────────────────────


class TestTeamFormScore:
    def test_average_of_batter_and_pitcher(self):
        td = _team_data_with_signals(batter_score=8.0, pitcher_score=6.0)
        result = _team_form_score(td)
        assert result is not None
        assert abs(result - 7.0) < 0.001

    def test_batter_only_returns_batter_score(self):
        td = _team_data_with_signals(batter_score=7.0)
        result = _team_form_score(td)
        assert result is not None
        assert abs(result - 7.0) < 0.001

    def test_no_signals_returns_none(self):
        assert _team_form_score({}) is None

    def test_none_form_score_in_batters_skipped(self):
        # batter signal with form_score=None → score=None → skipped in _team_form_score
        # only pitchers score of 5.0 contributes
        td = {
            "player_form_signals": {
                "batters": [{"form_score": None}],
                "pitchers": [{"form_score": 5.0}],
            }
        }
        result = _team_form_score(td)
        assert result is not None
        assert abs(result - 5.0) < 0.001


# ── TestFormStatusLabel ───────────────────────────────────────────────────────


class TestFormStatusLabel:
    def test_hot_returns_uptrend(self):
        assert _form_status_label("hot") == "상승"

    def test_cold_returns_downtrend(self):
        assert _form_status_label("cold") == "하락"

    def test_insufficient_returns_sample_shortage(self):
        assert _form_status_label("insufficient") == "표본 부족"

    def test_none_returns_steady(self):
        assert _form_status_label(None) == "보합"

    def test_unknown_returns_steady(self):
        assert _form_status_label("unknown_xyz") == "보합"


# ── TestFormStatusTrendLabel ──────────────────────────────────────────────────


class TestFormStatusTrendLabel:
    def test_hot_returns_uptrend_label(self):
        assert _form_status_trend_label("hot") == "상승세"

    def test_cold_returns_downtrend_label(self):
        assert _form_status_trend_label("cold") == "하락세"

    def test_none_returns_steady_label(self):
        assert _form_status_trend_label(None) == "보합세"


# ── TestSummaryItemIsClutchLike ───────────────────────────────────────────────


class TestSummaryItemIsClutchLike:
    def test_결승_returns_true(self):
        assert _summary_item_is_clutch_like("결승 홈런") is True

    def test_역전_returns_true(self):
        assert _summary_item_is_clutch_like("역전 타점") is True

    def test_끝내기_returns_true(self):
        assert _summary_item_is_clutch_like("끝내기 안타") is True

    def test_세이브_returns_true(self):
        assert _summary_item_is_clutch_like("세이브 성공") is True

    def test_normal_text_returns_false(self):
        assert _summary_item_is_clutch_like("일반 안타") is False

    def test_none_returns_false(self):
        assert _summary_item_is_clutch_like(None) is False

    def test_empty_returns_false(self):
        assert _summary_item_is_clutch_like("") is False


# ── TestClutchMoments ─────────────────────────────────────────────────────────


class TestClutchMoments:
    def test_returns_list_of_dicts(self):
        tool_results = {"clutch_moments": {"moments": [{"wpa": 0.1}]}}
        result = _clutch_moments(tool_results)
        assert result == [{"wpa": 0.1}]

    def test_missing_clutch_moments_returns_empty(self):
        assert _clutch_moments({}) == []

    def test_non_dict_items_filtered(self):
        tool_results = {"clutch_moments": {"moments": ["not_dict", {"valid": True}]}}
        result = _clutch_moments(tool_results)
        assert len(result) == 1


# ── TestCompletedGameIsDraw ───────────────────────────────────────────────────


class TestCompletedGameIsDraw:
    def test_equal_scores_is_draw(self):
        e = _evidence(home_score=3, away_score=3)
        assert _completed_game_is_draw(e) is True

    def test_different_scores_not_draw(self):
        e = _evidence(home_score=4, away_score=3)
        assert _completed_game_is_draw(e) is False

    def test_none_home_score_returns_false(self):
        e = _evidence(home_score=None, away_score=3)
        assert _completed_game_is_draw(e) is False

    def test_none_away_score_returns_false(self):
        e = _evidence(home_score=3, away_score=None)
        assert _completed_game_is_draw(e) is False


# ── TestCompletedResultMargin ─────────────────────────────────────────────────


class TestCompletedResultMargin:
    def test_home_wins_margin(self):
        e = _evidence(home_score=5, away_score=2)
        assert _completed_result_margin(e) == 3

    def test_away_wins_margin(self):
        e = _evidence(home_score=2, away_score=7)
        assert _completed_result_margin(e) == 5

    def test_draw_margin_is_zero(self):
        e = _evidence(home_score=3, away_score=3)
        assert _completed_result_margin(e) == 0

    def test_none_score_returns_none(self):
        e = _evidence(home_score=None, away_score=3)
        assert _completed_result_margin(e) is None


# ── TestCompletedScorelineText ────────────────────────────────────────────────


class TestCompletedScorelineText:
    def test_both_scores_formats_correctly(self):
        e = _evidence(home_score=5, away_score=3)
        result = _completed_scoreline_text(e)
        assert result == "LG 트윈스 3 / KIA 타이거즈 5"

    def test_none_home_score_returns_none(self):
        e = _evidence(home_score=None, away_score=3)
        assert _completed_scoreline_text(e) is None

    def test_none_away_score_returns_none(self):
        e = _evidence(home_score=5, away_score=None)
        assert _completed_scoreline_text(e) is None


# ── TestCompletedWinnerCode ───────────────────────────────────────────────────


class TestCompletedWinnerCode:
    def test_explicit_winning_team_code_returned(self):
        e = _evidence(home_score=3, away_score=1, winning_team_code="KIA")
        assert _completed_winner_code(e) == "KIA"

    def test_home_wins_returns_home_code(self):
        e = _evidence(home_score=5, away_score=3)
        assert _completed_winner_code(e) == "KIA"

    def test_away_wins_returns_away_code(self):
        e = _evidence(home_score=1, away_score=4)
        assert _completed_winner_code(e) == "LG"

    def test_draw_returns_none(self):
        e = _evidence(home_score=3, away_score=3)
        assert _completed_winner_code(e) is None

    def test_none_scores_returns_none(self):
        e = _evidence(home_score=None, away_score=None)
        assert _completed_winner_code(e) is None
