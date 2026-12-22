"""
coach_grounding.py 검증 함수 직접 단위 테스트 (오프라인).

통합 경로로만 간접 검증되던 핵심 함수(validate_response_against_fact_sheet,
detect_unconfirmed_data_claims, response_numeric_tokens)와 얇게 커버된 엣지
(disclaimer 토큰, semantic-empty, numeric variant)를 직접 검증한다.
"""

import pytest

from app.core.coach_grounding import (
    CoachFactSheet,
    collect_numeric_tokens,
    detect_unconfirmed_data_claims,
    expand_numeric_token_variants,
    has_grounding_disclaimer,
    response_is_semantically_empty,
    response_numeric_tokens,
    validate_response_against_fact_sheet,
)


def _fact_sheet(**kw) -> CoachFactSheet:
    base = dict(
        fact_lines=[],
        caveat_lines=[],
        allowed_entity_names=set(),
        allowed_numeric_tokens=set(),
        supported_fact_count=0,
        starters_confirmed=True,
        lineup_confirmed=True,
        series_context_confirmed=True,
        require_series_context=False,
    )
    base.update(kw)
    return CoachFactSheet(**base)


class TestValidateResponseAgainstFactSheet:
    def test_unsupported_numeric_claim_populates_sorted_tokens(self):
        response = {"headline": "OPS 0.812, 점유율 0.312, 장타 0.890"}
        result = validate_response_against_fact_sheet(
            response, _fact_sheet(allowed_numeric_tokens=set())
        )
        assert "unsupported_numeric_claim" in result.reasons
        assert result.unsupported_numeric_tokens
        # 정렬되어 반환
        assert result.unsupported_numeric_tokens == sorted(
            result.unsupported_numeric_tokens
        )

    def test_supported_numeric_variant_not_flagged(self):
        # 근거 수치를 collect_numeric_tokens 로 확장해 두면 표기 변형(0.30→0.3, 30%→30)은 통과
        allowed = collect_numeric_tokens("0.30") | collect_numeric_tokens("30%")
        response = {"headline": "지표는 0.3 그리고 30 수준"}
        result = validate_response_against_fact_sheet(
            response, _fact_sheet(allowed_numeric_tokens=allowed)
        )
        assert "unsupported_numeric_claim" not in result.reasons

    def test_unconfirmed_lineup_claim(self):
        response = {"detailed_markdown": "오늘 라인업은 톱타자가 핵심입니다"}
        result = validate_response_against_fact_sheet(
            response, _fact_sheet(lineup_confirmed=False)
        )
        assert "unconfirmed_lineup_claim" in result.reasons

    def test_disclaimer_suppresses_lineup_claim(self):
        response = {"detailed_markdown": "라인업은 아직 미발표 상태입니다"}
        result = validate_response_against_fact_sheet(
            response, _fact_sheet(lineup_confirmed=False)
        )
        assert "unconfirmed_lineup_claim" not in result.reasons

    def test_unconfirmed_starter_claim(self):
        response = {"detailed_markdown": "선발 맞대결이 승부를 가릅니다"}
        result = validate_response_against_fact_sheet(
            response, _fact_sheet(starters_confirmed=False)
        )
        assert "unconfirmed_starter_claim" in result.reasons

    def test_unconfirmed_series_claim(self):
        response = {"detailed_markdown": "이번 차전 전적이 중요합니다"}
        result = validate_response_against_fact_sheet(
            response,
            _fact_sheet(require_series_context=True, series_context_confirmed=False),
        )
        assert "unconfirmed_series_claim" in result.reasons

    def test_empty_response_reason(self):
        result = validate_response_against_fact_sheet(
            {"headline": "AI 코치 분석 요약"}, _fact_sheet()
        )
        assert "empty_response" in result.reasons


class TestDetectUnconfirmedDataClaims:
    def test_lineup_warning(self):
        warnings = detect_unconfirmed_data_claims(
            _fact_sheet(lineup_confirmed=False),
            {"detailed_markdown": "라인업은 톱타자가 핵심"},
        )
        assert any("라인업" in w for w in warnings)

    def test_starter_warning(self):
        warnings = detect_unconfirmed_data_claims(
            _fact_sheet(starters_confirmed=False),
            {"detailed_markdown": "선발 맞대결이 핵심"},
        )
        assert any("선발" in w for w in warnings)

    def test_series_warning(self):
        warnings = detect_unconfirmed_data_claims(
            _fact_sheet(require_series_context=True, series_context_confirmed=False),
            {"detailed_markdown": "이번 차전 전적이 중요"},
        )
        assert any("시리즈" in w for w in warnings)

    def test_disclaimer_suppresses_all(self):
        warnings = detect_unconfirmed_data_claims(
            _fact_sheet(
                lineup_confirmed=False,
                starters_confirmed=False,
                require_series_context=True,
                series_context_confirmed=False,
            ),
            {
                "detailed_markdown": "라인업·선발·차전 전적은 모두 미발표라 가능성만 봅니다"
            },
        )
        assert warnings == []


class TestHasGroundingDisclaimer:
    @pytest.mark.parametrize(
        "text",
        [
            "공식 발표 전 단계입니다",
            "선발은 미발표입니다",
            "확정 전이라 보류",
            "아직 확정되지 않았습니다",
            "표현을 제한합니다",
            "보수적으로 봅니다",
            "역전 가능성이 있습니다",
            "강풍이 변수입니다",
        ],
    )
    def test_untested_tokens_detected(self, text):
        assert has_grounding_disclaimer(text) is True

    def test_plain_text_has_no_disclaimer(self):
        assert has_grounding_disclaimer("홍창기가 톱타자로 출전합니다") is False
        assert has_grounding_disclaimer("") is False


class TestResponseSemanticallyEmpty:
    def test_risks_only_is_not_empty(self):
        response = {"analysis": {"risks": [{"description": "불펜 과부하"}]}}
        assert response_is_semantically_empty(response) is False

    def test_generic_headline_with_all_empty_is_empty(self):
        response = {
            "headline": "전략 코치 리뷰",
            "analysis": {
                "summary": "",
                "verdict": "",
                "strengths": [],
                "weaknesses": [],
                "risks": [],
                "why_it_matters": [],
                "swing_factors": [],
                "watch_points": [],
                "uncertainty": [],
            },
            "coach_note": "",
            "detailed_markdown": "",
            "key_metrics": [],
        }
        assert response_is_semantically_empty(response) is True

    def test_key_metric_value_only_is_not_empty(self):
        response = {"key_metrics": [{"label": "", "value": "0.5"}]}
        assert response_is_semantically_empty(response) is False

    def test_real_markdown_content_is_not_empty(self):
        response = {"detailed_markdown": "한화가 선발 구위에서 우위입니다"}
        assert response_is_semantically_empty(response) is False


class TestNumericVariants:
    def test_trailing_zero_decimal_normalizes(self):
        assert "3" in expand_numeric_token_variants("3.000")

    def test_percent_variant_keeps_both_forms(self):
        variants = expand_numeric_token_variants("30.5%")
        assert "30.5" in variants
        assert "30.5%" in variants

    def test_leading_dot_percent_variants(self):
        variants = expand_numeric_token_variants(".812%")
        assert "0.812" in variants
        assert "0.812%" in variants

    def test_collect_numeric_tokens_normalizes(self):
        tokens = collect_numeric_tokens("타율 .300, ERA 3.00")
        assert "0.3" in tokens
        assert "3" in tokens

    def test_response_numeric_tokens_scans_all_fields(self):
        response = {
            "headline": "3.5 ERA",
            "detailed_markdown": "## Stats\n- OPS 0.890",
            "coach_note": "불펜 점유율 0.312",
            "analysis": {"summary": "6승"},
            "key_metrics": [{"value": "0.812"}],
        }
        tokens = response_numeric_tokens(response)
        assert {"3.5", "0.89", "0.312", "6", "0.812"} <= tokens
