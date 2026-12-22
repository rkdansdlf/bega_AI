"""scripts.batch_coach_matchup_cache 순수 헬퍼 함수 단위 테스트.

parse_years, parse_league_type, parse_focus, parse_request_mode,
parse_target_order, parse_status_bucket_filter, parse_cache_state_filter,
parse_question_override, _is_done_marker, _extract_error_message,
_classify_meta_result, _normalize_status_counts, _sort_targets 를
DB/네트워크 없이 검증한다.
"""

from __future__ import annotations

import pytest

from scripts.batch_coach_matchup_cache import (
    MatchupTarget,
    _classify_meta_result,
    _extract_error_message,
    _is_done_marker,
    _normalize_status_counts,
    _sort_targets,
    parse_cache_state_filter,
    parse_focus,
    parse_league_type,
    parse_question_override,
    parse_request_mode,
    parse_status_bucket_filter,
    parse_target_order,
    parse_years,
)


def _target(game_date: str, game_id: str = "G001") -> MatchupTarget:
    """테스트용 MatchupTarget 생성 (기본값 채움)."""
    return MatchupTarget(
        cache_key=f"key_{game_id}",
        game_id=game_id,
        season_id=1,
        season_year=2025,
        game_date=game_date,
        game_type="R",
        home_team_id="KIA",
        away_team_id="LG",
        league_type_code=0,
        stage_label="REGULAR",
        series_game_no=None,
        game_status_bucket="SCHEDULED",
        starter_signature="",
        lineup_signature="",
        request_focus=["batting"],
        request_mode="manual_detail",
        question_override=None,
    )


# ── TestParseYears ────────────────────────────────────────────────────────────


class TestParseYears:
    def test_single_year_returned(self):
        assert parse_years("2025") == [2025]

    def test_two_years_sorted(self):
        assert parse_years("2024,2025") == [2024, 2025]

    def test_duplicate_years_deduplicated_and_sorted(self):
        assert parse_years("2025,2024,2025") == [2024, 2025]

    def test_empty_string_raises_value_error(self):
        with pytest.raises(ValueError):
            parse_years("")

    def test_non_numeric_raises_value_error(self):
        with pytest.raises((ValueError, AttributeError)):
            parse_years("abc")


# ── TestParseLeagueType ───────────────────────────────────────────────────────


class TestParseLeagueType:
    def test_regular_uppercase_accepted(self):
        assert parse_league_type("REGULAR") == "REGULAR"

    def test_lowercase_post_normalized(self):
        assert parse_league_type("post") == "POST"

    def test_any_accepted(self):
        assert parse_league_type("ANY") == "ANY"

    def test_pre_accepted(self):
        assert parse_league_type("PRE") == "PRE"

    def test_invalid_raises_value_error(self):
        with pytest.raises(ValueError):
            parse_league_type("INVALID")


# ── TestParseFocus ────────────────────────────────────────────────────────────


class TestParseFocus:
    def test_none_returns_normalized_default(self):
        # None → normalize_focus(default=["batting"]) → ["batting"]
        result = parse_focus(None, default=["batting"])
        assert result == ["batting"]

    def test_valid_focus_returned(self):
        result = parse_focus("batting,recent_form", default=["batting"])
        assert "batting" in result
        assert "recent_form" in result

    def test_empty_string_falls_back_to_default(self):
        result = parse_focus("", default=["batting"])
        assert result == ["batting"]

    def test_invalid_focus_falls_back_to_default(self):
        # "pitching" is not in FOCUS_SET → normalize returns []
        # fallback to normalize_focus(default=["batting"]) = ["batting"]
        result = parse_focus("pitching", default=["batting"])
        assert result == ["batting"]


# ── TestParseRequestMode ──────────────────────────────────────────────────────


class TestParseRequestMode:
    def test_manual_detail_accepted(self):
        assert parse_request_mode("manual_detail") == "manual_detail"

    def test_none_defaults_to_manual_detail(self):
        assert parse_request_mode(None) == "manual_detail"

    def test_auto_brief_raises_value_error(self):
        # "auto_brief" is not in VALID_REQUEST_MODES
        with pytest.raises(ValueError):
            parse_request_mode("auto_brief")

    def test_invalid_mode_raises_value_error(self):
        with pytest.raises(ValueError):
            parse_request_mode("invalid_mode")


# ── TestParseTargetOrder ──────────────────────────────────────────────────────


class TestParseTargetOrder:
    def test_asc_accepted(self):
        assert parse_target_order("asc") == "asc"

    def test_desc_accepted(self):
        assert parse_target_order("desc") == "desc"

    def test_none_defaults_to_asc(self):
        assert parse_target_order(None) == "asc"

    def test_random_raises_value_error(self):
        with pytest.raises(ValueError):
            parse_target_order("random")


# ── TestParseStatusBucketFilter ───────────────────────────────────────────────


class TestParseStatusBucketFilter:
    def test_none_returns_any(self):
        assert parse_status_bucket_filter(None) == "ANY"

    def test_scheduled_accepted(self):
        assert parse_status_bucket_filter("SCHEDULED") == "SCHEDULED"

    def test_completed_accepted(self):
        assert parse_status_bucket_filter("COMPLETED") == "COMPLETED"

    def test_invalid_raises_value_error(self):
        with pytest.raises(ValueError):
            parse_status_bucket_filter("INVALID")


# ── TestParseCacheStateFilter ─────────────────────────────────────────────────


class TestParseCacheStateFilter:
    def test_none_returns_any(self):
        assert parse_cache_state_filter(None) == "ANY"

    def test_completed_accepted(self):
        assert parse_cache_state_filter("COMPLETED") == "COMPLETED"

    def test_missing_accepted(self):
        assert parse_cache_state_filter("MISSING") == "MISSING"

    def test_unresolved_accepted(self):
        assert parse_cache_state_filter("UNRESOLVED") == "UNRESOLVED"

    def test_invalid_raises_value_error(self):
        with pytest.raises(ValueError):
            parse_cache_state_filter("INVALID")


# ── TestParseQuestionOverride ─────────────────────────────────────────────────


class TestParseQuestionOverride:
    def test_none_returns_none(self):
        assert parse_question_override(None) is None

    def test_text_with_leading_trailing_spaces_stripped(self):
        assert parse_question_override("  질문입니다  ") == "질문입니다"

    def test_whitespace_only_returns_none(self):
        assert parse_question_override("   ") is None

    def test_multispace_normalized(self):
        result = parse_question_override("질문  텍스트")
        assert result == "질문 텍스트"


# ── TestIsDoneMarker ──────────────────────────────────────────────────────────


class TestIsDoneMarker:
    def test_bracket_done_uppercase(self):
        assert _is_done_marker("[DONE]") is True

    def test_done_lowercase(self):
        assert _is_done_marker("done") is True

    def test_bracket_done_lowercase(self):
        assert _is_done_marker("[done]") is True

    def test_data_string_returns_false(self):
        assert _is_done_marker('{"key": "value"}') is False

    def test_empty_string_returns_false(self):
        assert _is_done_marker("") is False


# ── TestExtractErrorMessage ───────────────────────────────────────────────────


class TestExtractErrorMessage:
    def test_empty_string_returns_none(self):
        assert _extract_error_message("") is None

    def test_json_error_key_extracted(self):
        result = _extract_error_message('{"error": "오류 발생"}')
        assert result == "오류 발생"

    def test_json_message_key_extracted(self):
        result = _extract_error_message('{"message": "메시지"}')
        assert result == "메시지"

    def test_plain_text_returned_as_is(self):
        result = _extract_error_message("plain error text")
        assert result == "plain error text"

    def test_json_detail_key_extracted(self):
        result = _extract_error_message('{"detail": "상세 오류"}')
        assert result == "상세 오류"


# ── TestClassifyMetaResult ────────────────────────────────────────────────────


class TestClassifyMetaResult:
    def test_failed_locked_cache_state(self):
        status, reason = _classify_meta_result({"cache_state": "FAILED_LOCKED"})
        assert status == "failed"
        assert reason == "failed_locked"

    def test_in_progress_returns_pending_wait(self):
        status, reason = _classify_meta_result({"in_progress": True})
        assert status == "in_progress"
        assert reason == "pending_wait"

    def test_cached_true_returns_cache_hit(self):
        status, reason = _classify_meta_result({"cached": True})
        assert status == "skipped"
        assert reason == "cache_hit"

    def test_validation_success_returns_generated(self):
        status, reason = _classify_meta_result({"validation_status": "success"})
        assert status == "generated"
        assert reason == "generated"

    def test_fallback_with_evidence_fallback_mode(self):
        status, reason = _classify_meta_result(
            {
                "validation_status": "fallback",
                "generation_mode": "evidence_fallback",
            }
        )
        assert status == "generated"
        assert reason == "generated_fallback"

    def test_empty_meta_returns_validation_fallback(self):
        status, reason = _classify_meta_result({})
        assert status == "failed"
        assert reason == "validation_fallback"

    def test_failed_locked_takes_priority_over_in_progress(self):
        # cache_state=FAILED_LOCKED checked first
        status, reason = _classify_meta_result(
            {
                "cache_state": "FAILED_LOCKED",
                "in_progress": True,
            }
        )
        assert status == "failed"
        assert reason == "failed_locked"


# ── TestNormalizeStatusCounts ─────────────────────────────────────────────────


class TestNormalizeStatusCounts:
    def test_generated_incremented(self):
        result = _normalize_status_counts([{"status": "generated"}])
        assert result["generated"] == 1

    def test_unknown_status_goes_to_failed(self):
        result = _normalize_status_counts([{"status": "unknown_x"}])
        assert result["failed"] == 1
        assert result["generated"] == 0

    def test_empty_list_all_zero(self):
        result = _normalize_status_counts([])
        assert all(v == 0 for v in result.values())

    def test_skipped_incremented(self):
        result = _normalize_status_counts([{"status": "skipped"}])
        assert result["skipped"] == 1

    def test_mixed_statuses(self):
        results = [
            {"status": "generated"},
            {"status": "skipped"},
            {"status": "in_progress"},
            {"status": "failed"},
        ]
        counts = _normalize_status_counts(results)
        assert counts["generated"] == 1
        assert counts["skipped"] == 1
        assert counts["in_progress"] == 1
        assert counts["failed"] == 1


# ── TestSortTargets ───────────────────────────────────────────────────────────


class TestSortTargets:
    def test_asc_order_sorts_by_date_ascending(self):
        t1 = _target("2025-05-03", "G003")
        t2 = _target("2025-05-01", "G001")
        t3 = _target("2025-05-02", "G002")
        result = _sort_targets([t1, t2, t3], order="asc")
        assert [t.game_date for t in result] == [
            "2025-05-01",
            "2025-05-02",
            "2025-05-03",
        ]

    def test_desc_order_sorts_by_date_descending(self):
        t1 = _target("2025-05-01", "G001")
        t2 = _target("2025-05-02", "G002")
        t3 = _target("2025-05-03", "G003")
        result = _sort_targets([t1, t2, t3], order="desc")
        assert [t.game_date for t in result] == [
            "2025-05-03",
            "2025-05-02",
            "2025-05-01",
        ]

    def test_same_date_secondary_sort_by_game_id(self):
        t_b = _target("2025-05-01", "G002")
        t_a = _target("2025-05-01", "G001")
        result = _sort_targets([t_b, t_a], order="asc")
        assert result[0].game_id == "G001"
        assert result[1].game_id == "G002"
