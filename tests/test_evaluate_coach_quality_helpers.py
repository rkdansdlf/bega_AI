"""scripts.evaluate_coach_quality 순수 헬퍼 함수 단위 테스트.

_as_int, _as_float, parse_years_csv,
_has_text_items, _markdown_section_count,
_extract_response_meta, _extract_structured_response 를
파일 I/O / 네트워크 없이 검증한다.
"""

from __future__ import annotations

import pytest

from scripts.evaluate_coach_quality import (
    _as_float,
    _as_int,
    _extract_response_meta,
    _extract_structured_response,
    _has_text_items,
    _markdown_section_count,
    parse_years_csv,
)

# ── TestAsInt ─────────────────────────────────────────────────────────────────


class TestAsInt:
    def test_integer_value_returned_as_is(self):
        assert _as_int(42) == 42

    def test_none_returns_default_zero(self):
        assert _as_int(None) == 0

    def test_non_numeric_string_returns_default(self):
        assert _as_int("abc") == 0

    def test_custom_default_used_on_failure(self):
        assert _as_int(None, default=5) == 5

    def test_float_truncated_to_int(self):
        # int(3.9) == 3
        assert _as_int(3.9) == 3


# ── TestAsFloat ───────────────────────────────────────────────────────────────


class TestAsFloat:
    def test_float_returned_as_is(self):
        assert abs(_as_float(3.14) - 3.14) < 1e-9

    def test_none_returns_default_zero(self):
        assert _as_float(None) == 0.0

    def test_non_numeric_string_returns_default(self):
        assert _as_float("bad") == 0.0

    def test_integer_converted_to_float(self):
        assert _as_float(10) == 10.0


# ── TestParseYearsCsv ─────────────────────────────────────────────────────────


class TestParseYearsCsv:
    def test_none_returns_none(self):
        assert parse_years_csv(None) is None

    def test_single_year(self):
        assert parse_years_csv("2024") == {2024}

    def test_multiple_years(self):
        assert parse_years_csv("2023,2024") == {2023, 2024}

    def test_empty_string_returns_empty_set(self):
        # "" → tokens = [] → return set()
        assert parse_years_csv("") == set()

    def test_whitespace_around_years_stripped(self):
        assert parse_years_csv(" 2023 , 2024 ") == {2023, 2024}


# ── TestHasTextItems ──────────────────────────────────────────────────────────


class TestHasTextItems:
    def test_non_empty_string_returns_true(self):
        assert _has_text_items("hello") is True

    def test_empty_string_returns_false(self):
        assert _has_text_items("") is False

    def test_whitespace_only_string_returns_false(self):
        assert _has_text_items("   ") is False

    def test_list_with_content_returns_true(self):
        assert _has_text_items(["hello", "world"]) is True

    def test_empty_list_returns_false(self):
        assert _has_text_items([]) is False

    def test_list_with_only_empty_strings_returns_false(self):
        assert _has_text_items(["", "  "]) is False


# ── TestMarkdownSectionCount ──────────────────────────────────────────────────


class TestMarkdownSectionCount:
    def test_empty_string_returns_zero(self):
        assert _markdown_section_count("") == 0

    def test_single_section(self):
        assert _markdown_section_count("## 핵심 요약") == 1

    def test_multiple_sections(self):
        assert _markdown_section_count("## A\n## B\n## C") == 3

    def test_h1_heading_not_counted(self):
        # "# " (h1) 은 카운트 안 됨, "## " (h2) 만
        assert _markdown_section_count("# 제목\n## 소제목") == 1

    def test_heading_without_space_not_counted(self):
        # "##소제목" (공백 없음) → 미매치
        assert _markdown_section_count("##소제목") == 0


# ── TestExtractResponseMeta ───────────────────────────────────────────────────


class TestExtractResponseMeta:
    def test_meta_in_response_dict(self):
        entry = {"response": {"meta": {"key": "val"}}}
        assert _extract_response_meta(entry) == {"key": "val"}

    def test_fallback_to_top_level_meta(self):
        entry = {"meta": {"other": "val"}}
        assert _extract_response_meta(entry) == {"other": "val"}

    def test_empty_entry_returns_empty_dict(self):
        assert _extract_response_meta({}) == {}

    def test_response_without_meta_falls_back(self):
        # response 있지만 meta 없음 → top-level meta 탐색
        entry = {"response": {"data": "x"}, "meta": {"m": 1}}
        assert _extract_response_meta(entry) == {"m": 1}


# ── TestExtractStructuredResponse ─────────────────────────────────────────────


class TestExtractStructuredResponse:
    def test_top_level_structured_response(self):
        entry = {"structured_response": {"analysis": "ok"}}
        assert _extract_structured_response(entry) == {"analysis": "ok"}

    def test_nested_in_response(self):
        entry = {"response": {"structured_response": {"x": 1}}}
        assert _extract_structured_response(entry) == {"x": 1}

    def test_empty_entry_returns_empty_dict(self):
        assert _extract_structured_response({}) == {}

    def test_nested_in_response_meta(self):
        entry = {"response": {"meta": {"structured_response": {"y": 2}}}}
        assert _extract_structured_response(entry) == {"y": 2}
