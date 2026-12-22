"""
query_normalizer.py 단위 테스트.

full_normalize(), detect_language_mix(), normalize_query(),
correct_spacing() 등 모든 공개 함수를 커버한다.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.query_normalizer import (
    correct_spacing,
    detect_language_mix,
    full_normalize,
    normalize_english_stats,
    normalize_query,
    normalize_romanized_player_names,
    normalize_special_chars,
)

# ── TestFullNormalize ─────────────────────────────────────────────────────────


class TestFullNormalize:
    # 빈 입력

    def test_empty_string_returns_empty(self):
        assert full_normalize("") == ""

    def test_whitespace_only_returns_empty(self):
        assert full_normalize("   ") == ""

    def test_non_string_returns_empty(self):
        assert full_normalize(None) == ""  # type: ignore[arg-type]
        assert full_normalize(123) == ""  # type: ignore[arg-type]

    # 순수 한글 — 변형 없음

    def test_pure_korean_unchanged(self):
        assert full_normalize("두산 베어스 타율") == "두산 베어스 타율"

    def test_korean_with_numbers_unchanged(self):
        assert full_normalize("2024년 홈런왕") == "2024년 홈런왕"

    # 특수문자 제거

    def test_question_mark_removed(self):
        result = full_normalize("KIA타자?")
        assert "?" not in result
        assert "KIA" in result
        assert "타자" in result

    def test_at_sign_and_exclamation_removed(self):
        result = full_normalize("ERA@순위!")
        assert "@" not in result
        assert "!" not in result
        assert "ERA" in result
        assert "순위" in result

    def test_hash_and_percent_removed(self):
        result = full_normalize("#2024 홈런%")
        assert "#" not in result
        assert "%" not in result

    # 한영 공백 추가

    def test_english_korean_spacing_added(self):
        # "KIA타자" → "KIA 타자"
        assert full_normalize("KIA타자") == "KIA 타자"

    def test_korean_english_spacing_added(self):
        # "타자ERA" → "타자 ERA"
        assert full_normalize("타자ERA") == "타자 ERA"

    def test_double_space_collapsed(self):
        assert full_normalize("KIA  타이거즈") == "KIA 타이거즈"

    def test_leading_trailing_space_stripped(self):
        result = full_normalize("  KIA 타자  ")
        assert result == result.strip()

    # 로마자 선수명 → 한글

    def test_romanized_ryu_hyun_jin(self):
        result = full_normalize("ryu hyun-jin ERA")
        assert "류현진" in result
        assert "ERA" in result

    def test_romanized_oh_seung_hwan(self):
        result = full_normalize("oh seung-hwan 세이브")
        assert "오승환" in result
        assert "세이브" in result

    def test_romanized_no_hyphen_variant(self):
        result = full_normalize("ryu hyunjin 통산 기록")
        assert "류현진" in result

    def test_romanized_park_byung_ho(self):
        result = full_normalize("park byung-ho 홈런왕")
        assert "박병호" in result

    def test_romanized_case_insensitive(self):
        result = full_normalize("RYU HYUN-JIN ERA")
        assert "류현진" in result

    # 영문 통계 용어 → 한글

    def test_batting_average_to_korean(self):
        result = full_normalize("batting average 1위")
        assert "타율" in result
        assert "batting average" not in result.lower()

    def test_home_run_to_korean(self):
        result = full_normalize("home run 순위")
        assert "홈런" in result

    def test_home_runs_plural_to_korean(self):
        result = full_normalize("home runs 랭킹")
        assert "홈런" in result

    def test_batter_to_korean(self):
        # "LGbatter" → English stat "batter" → "타자", then spacing
        result = full_normalize("LGbatter")
        assert "타자" in result
        assert "LG" in result

    def test_pitcher_to_korean(self):
        result = full_normalize("KIA pitcher ERA")
        assert "투수" in result

    def test_strikeout_to_korean(self):
        result = full_normalize("strikeout 순위")
        assert "삼진" in result

    # 복합 케이스

    def test_mixed_special_and_romanized(self):
        result = full_normalize("oh seunghwan 세이브!!")
        assert "오승환" in result
        assert "!" not in result

    def test_multiple_spaces_in_middle(self):
        result = full_normalize("KIA   타자   ERA")
        assert "  " not in result  # 연속 공백 없음

    def test_already_normalized_unchanged(self):
        original = "KIA 타이거즈 홈런 순위"
        assert full_normalize(original) == original


# ── TestNormalizeQuery ────────────────────────────────────────────────────────


class TestNormalizeQuery:
    def test_removes_noise_chars(self):
        assert "?" not in normalize_query("KIA 타자?")
        assert "!" not in normalize_query("ERA!")

    def test_collapses_whitespace(self):
        assert normalize_query("KIA   타자") == "KIA 타자"

    def test_strips_leading_trailing(self):
        result = normalize_query("  홈런  ")
        assert result == "홈런"

    def test_empty_returns_empty(self):
        assert normalize_query("") == ""

    def test_none_returns_empty(self):
        assert normalize_query(None) == ""  # type: ignore[arg-type]


# ── TestCorrectSpacing ────────────────────────────────────────────────────────


class TestCorrectSpacing:
    def test_english_before_korean(self):
        result = correct_spacing("LG타자")
        assert result == "LG 타자"

    def test_korean_before_english(self):
        result = correct_spacing("타자ERA")
        assert result == "타자 ERA"

    def test_already_spaced_unchanged(self):
        assert correct_spacing("LG 타자") == "LG 타자"

    def test_pure_korean_unchanged(self):
        assert correct_spacing("두산베어스") == "두산베어스"

    def test_pure_english_unchanged(self):
        assert correct_spacing("KIA ERA") == "KIA ERA"

    def test_empty_unchanged(self):
        assert correct_spacing("") == ""


# ── TestDetectLanguageMix ─────────────────────────────────────────────────────


class TestDetectLanguageMix:
    def test_mixed_korean_english_true(self):
        assert detect_language_mix("KIA 타자") is True

    def test_mixed_lg_era_true(self):
        assert detect_language_mix("LG트윈스 ERA") is True

    def test_pure_korean_false(self):
        assert detect_language_mix("두산 베어스") is False

    def test_pure_english_false(self):
        assert detect_language_mix("ERA OPS WAR") is False

    def test_korean_with_numbers_false(self):
        assert detect_language_mix("2024년 홈런왕") is False

    def test_empty_string_false(self):
        assert detect_language_mix("") is False

    def test_single_english_char_mixed(self):
        assert detect_language_mix("타율 A") is True


# ── TestNormalizeRomanizedPlayerNames ─────────────────────────────────────────


class TestNormalizeRomanizedPlayerNames:
    def test_oh_seung_hwan_with_hyphen(self):
        assert "오승환" in normalize_romanized_player_names("oh seung-hwan")

    def test_oh_seung_hwan_no_hyphen(self):
        assert "오승환" in normalize_romanized_player_names("oh seunghwan 기록")

    def test_ryu_hyun_jin(self):
        assert "류현진" in normalize_romanized_player_names("ryu hyun-jin career")

    def test_unknown_name_unchanged(self):
        original = "john doe 타율"
        assert normalize_romanized_player_names(original) == original

    def test_case_insensitive(self):
        assert "오승환" in normalize_romanized_player_names("OH SEUNG-HWAN")


# ── TestNormalizeEnglishStats ─────────────────────────────────────────────────


class TestNormalizeEnglishStats:
    def test_batting_average(self):
        assert "타율" in normalize_english_stats("batting average")

    def test_home_run(self):
        assert "홈런" in normalize_english_stats("home run 순위")

    def test_batter(self):
        assert "타자" in normalize_english_stats("batter 통계")

    def test_pitcher(self):
        assert "투수" in normalize_english_stats("pitcher ERA")

    def test_unknown_term_unchanged(self):
        original = "slugging percentage 1위"
        assert normalize_english_stats(original) == original

    def test_empty_unchanged(self):
        assert normalize_english_stats("") == ""
