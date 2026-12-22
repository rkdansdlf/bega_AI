"""coach_grounding.py 단위 테스트.

순수 함수와 불변 데이터클래스만 검증한다. DB·LLM·API 의존성 없음.
"""

from __future__ import annotations

import dataclasses
import pytest

from app.core.coach_grounding import (
    CoachFactSheet,
    CoachGroundingValidationResult,
    _normalize_decimal_text,
    _strip_numeric_token,
    collect_numeric_tokens,
    expand_numeric_token_variants,
    has_grounding_disclaimer,
    response_is_semantically_empty,
)


def _make_fact_sheet(**kwargs) -> CoachFactSheet:
    defaults = dict(
        fact_lines=[],
        caveat_lines=[],
        allowed_entity_names=set(),
        allowed_numeric_tokens=set(),
        supported_fact_count=0,
        starters_confirmed=False,
        lineup_confirmed=False,
        series_context_confirmed=False,
        require_series_context=False,
    )
    defaults.update(kwargs)
    return CoachFactSheet(**defaults)


# ── TestStripNumericToken ─────────────────────────────────────────────────────


class TestStripNumericToken:
    def test_trailing_period_removed(self):
        assert _strip_numeric_token("3.14.") == "3.14"

    def test_trailing_comma_removed(self):
        assert _strip_numeric_token("42,") == "42"

    def test_trailing_paren_removed(self):
        assert _strip_numeric_token("99)") == "99"

    def test_leading_whitespace_stripped(self):
        assert _strip_numeric_token("  5.0") == "5.0"

    def test_no_trailing_punct_unchanged(self):
        assert _strip_numeric_token("3.50") == "3.50"

    def test_empty_string_returns_empty(self):
        assert _strip_numeric_token("") == ""


# ── TestNormalizeDecimalText ──────────────────────────────────────────────────


class TestNormalizeDecimalText:
    def test_integer_string_normalized(self):
        assert _normalize_decimal_text("3") == "3"

    def test_decimal_normalized(self):
        result = _normalize_decimal_text("3.14")
        assert result == "3.14"

    def test_trailing_zeros_stripped(self):
        result = _normalize_decimal_text("3.50")
        assert result == "3.5"

    def test_leading_dot_padded(self):
        result = _normalize_decimal_text(".300")
        assert result == "0.3"

    def test_invalid_text_returns_none(self):
        assert _normalize_decimal_text("invalid") is None

    def test_empty_string_returns_none(self):
        assert _normalize_decimal_text("") is None

    def test_whitespace_only_returns_none(self):
        assert _normalize_decimal_text("   ") is None

    def test_zero_returns_zero(self):
        assert _normalize_decimal_text("0") == "0"


# ── TestCoachFactSheetDataclass ───────────────────────────────────────────────


class TestCoachFactSheetDataclass:
    def test_instantiation_with_defaults(self):
        sheet = _make_fact_sheet()
        assert sheet.supported_fact_count == 0
        assert sheet.starters_confirmed is False

    def test_frozen_raises_on_setattr(self):
        sheet = _make_fact_sheet()
        with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
            sheet.supported_fact_count = 99  # type: ignore[misc]

    def test_fact_lines_stored(self):
        sheet = _make_fact_sheet(fact_lines=["KIA 선발: 양현종"])
        assert "KIA 선발: 양현종" in sheet.fact_lines

    def test_allowed_entity_names_stored(self):
        sheet = _make_fact_sheet(allowed_entity_names={"양현종", "KIA"})
        assert "양현종" in sheet.allowed_entity_names

    def test_reasons_default_empty_list(self):
        sheet = _make_fact_sheet()
        assert sheet.reasons == []

    def test_warnings_default_empty_list(self):
        sheet = _make_fact_sheet()
        assert sheet.warnings == []

    def test_series_context_flags(self):
        sheet = _make_fact_sheet(
            series_context_confirmed=True,
            require_series_context=True,
        )
        assert sheet.series_context_confirmed is True
        assert sheet.require_series_context is True


# ── TestCoachGroundingValidationResult ───────────────────────────────────────


class TestCoachGroundingValidationResult:
    def test_frozen_raises_on_setattr(self):
        result = CoachGroundingValidationResult(warnings=[], reasons=[])
        with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
            result.warnings = ["new"]  # type: ignore[misc]

    def test_valid_result_no_warnings(self):
        result = CoachGroundingValidationResult(warnings=[], reasons=[])
        assert result.warnings == []
        assert result.reasons == []

    def test_unsupported_numeric_tokens_default_empty(self):
        result = CoachGroundingValidationResult(warnings=["w"], reasons=["r"])
        assert result.unsupported_numeric_tokens == []

    def test_result_with_unsupported_tokens(self):
        result = CoachGroundingValidationResult(
            warnings=["수치 문제"],
            reasons=["unsupported_numeric_claim"],
            unsupported_numeric_tokens=["9.99"],
        )
        assert "9.99" in result.unsupported_numeric_tokens


# ── TestHasGroundingDisclaimer ────────────────────────────────────────────────


class TestHasGroundingDisclaimer:
    def test_미정_detected(self):
        assert has_grounding_disclaimer("선발 투수는 미정입니다") is True

    def test_데이터_부족_detected(self):
        assert has_grounding_disclaimer("데이터 부족으로 분석이 어렵습니다") is True

    def test_확인_필요_detected(self):
        assert has_grounding_disclaimer("확인 필요한 지표입니다") is True

    def test_no_disclaimer_returns_false(self):
        assert has_grounding_disclaimer("KIA는 오늘 홈경기를 치릅니다") is False

    def test_empty_text_returns_false(self):
        assert has_grounding_disclaimer("") is False


# ── TestExpandNumericTokenVariants ────────────────────────────────────────────


class TestExpandNumericTokenVariants:
    def test_integer_variants_include_self(self):
        variants = expand_numeric_token_variants("42")
        assert "42" in variants

    def test_decimal_variants_include_normalized(self):
        variants = expand_numeric_token_variants("3.50")
        assert any("3.5" in v for v in variants)

    def test_percent_variants_include_without_percent(self):
        variants = expand_numeric_token_variants("30%")
        assert "30" in variants or any("30" in v for v in variants)

    def test_leading_dot_decimal_variant(self):
        variants = expand_numeric_token_variants(".300")
        assert any("0.3" in v or ".3" in v for v in variants)

    def test_empty_token_returns_empty_set(self):
        assert expand_numeric_token_variants("") == set()


# ── TestCollectNumericTokens ──────────────────────────────────────────────────


class TestCollectNumericTokens:
    def test_extracts_integer(self):
        tokens = collect_numeric_tokens("홈런 42개")
        assert any("42" in t for t in tokens)

    def test_extracts_decimal(self):
        tokens = collect_numeric_tokens("ERA 3.14")
        assert any("3.14" in t for t in tokens)

    def test_empty_text_returns_empty_set(self):
        assert collect_numeric_tokens("") == set()

    def test_no_numbers_returns_empty_set(self):
        assert collect_numeric_tokens("KIA 경기 분석") == set()

    def test_multiple_numbers_extracted(self):
        tokens = collect_numeric_tokens("ERA 3.50 OPS 0.890")
        assert len(tokens) >= 2


# ── TestResponseIsSemanticallEmpty ───────────────────────────────────────────


class TestResponseIsSemanticallEmpty:
    def test_empty_response_detected(self):
        assert response_is_semantically_empty({}) is True

    def test_response_with_headline_not_empty(self):
        assert response_is_semantically_empty({"headline": "KIA 선전 예상"}) is False

    def test_generic_headline_still_empty(self):
        assert response_is_semantically_empty({"headline": "AI 코치 분석 요약"}) is True

    def test_response_with_analysis_summary_not_empty(self):
        data = {"analysis": {"summary": "KIA는 오늘 홈경기에서 유리한 위치"}}
        assert response_is_semantically_empty(data) is False

    def test_response_with_key_metrics_not_empty(self):
        data = {"key_metrics": [{"label": "ERA", "value": "3.50"}]}
        assert response_is_semantically_empty(data) is False
