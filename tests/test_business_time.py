"""KST business-clock regression tests."""

from datetime import date, datetime, timezone

import pytest

from app.core.entity_extractor import (
    enhance_search_strategy,
    extract_entities_from_query,
    extract_year,
)
from app.core.time import kst_now, kst_today


def test_kst_date_rolls_over_nine_hours_before_utc_date() -> None:
    instant = datetime(2026, 8, 7, 15, 5, tzinfo=timezone.utc)

    assert kst_today(instant).isoformat() == "2026-08-08"
    assert kst_now(instant).hour == 0


def test_kst_clock_rejects_naive_injected_datetime() -> None:
    try:
        kst_now(datetime(2026, 8, 8, 0, 0))
    except ValueError as exc:
        assert str(exc) == "now must be timezone-aware"
    else:
        raise AssertionError("naive datetimes must not be accepted")


def test_current_season_synonyms_resolve_to_kst_current_year() -> None:
    expected_year = kst_today().year

    for query in ("올해 기록", "금년 기록", "이번 시즌 기록", "올시즌 기록"):
        assert extract_year(query) == expected_year


@pytest.mark.parametrize(
    "query, unsupported_year",
    [
        ("2099년 KBO 기록", 2099),
        ("2500\nLG 타율 순위", 2500),
        ("1800년 KBO 기록", 1800),
        ("1980시즌 기록", 1980),
    ],
)
def test_out_of_range_four_digit_year_is_not_reinterpreted_as_two_digits(
    query: str, unsupported_year: int
) -> None:
    assert extract_year(query) is None
    entity_filter = extract_entities_from_query(query)
    assert entity_filter.season_year is None
    assert entity_filter.invalid_season_year == unsupported_year


@pytest.mark.parametrize(
    "query, unsupported_year",
    [
        ("20299년 KBO 기록", 20299),
        ("20269시즌 KBO 기록", 20269),
    ],
)
def test_long_numeric_season_year_is_not_reinterpreted_from_its_last_two_digits(
    query: str, unsupported_year: int
) -> None:
    assert extract_year(query) is None
    entity_filter = extract_entities_from_query(query)
    assert entity_filter.season_year is None
    assert entity_filter.invalid_season_year == unsupported_year


def test_two_digit_season_years_remain_supported() -> None:
    assert extract_year("99년 KBO 기록") == 1999
    assert extract_year("24시즌 기록") == 2024


@pytest.mark.parametrize(
    "query, expected_year",
    [
        ("재작년 KBO 기록", 2024),
        ("작년 KBO 기록", 2025),
        ("지난해 KBO 기록", 2025),
    ],
)
def test_relative_year_expressions_do_not_match_shorter_terms_first(
    query: str,
    expected_year: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.core.entity_extractor.kst_today",
        lambda: date(2026, 9, 20),
    )

    assert extract_year(query) == expected_year
    assert extract_entities_from_query(query).season_year == expected_year


def test_out_of_range_year_is_detected_before_a_range_separator() -> None:
    entity_filter = extract_entities_from_query("2099~2024년 KBO 기록")

    assert entity_filter.season_year == 2024
    assert entity_filter.invalid_season_year == 2099


@pytest.mark.parametrize(
    "query",
    ["2025, LG 타율 순위", "2025. LG 타율 순위", "2025\nLG 타율 순위"],
)
def test_four_digit_year_followed_by_punctuation_keeps_its_season_filter(
    query: str,
) -> None:
    strategy = enhance_search_strategy(query)

    assert strategy["entity_filter"].season_year == 2025
    assert strategy["db_filters"]["season_year"] == 2025


def test_designated_hitter_stats_keep_batting_search_scope() -> None:
    strategy = enhance_search_strategy("지명타자 타율")

    assert strategy["entity_filter"].position_code == "DH"
    assert strategy["entity_filter"].movement_type is None
    assert strategy["db_filters"]["source_table"] == "player_season_batting"


@pytest.mark.parametrize("query", ["지금 경기 일정", "존재하지않는선수"])
def test_single_character_position_aliases_in_prose_are_ignored(query: str) -> None:
    strategy = enhance_search_strategy(query)

    assert strategy["entity_filter"].position_code is None
    assert strategy["entity_filter"].position_type is None
    assert "source_table" not in strategy["db_filters"]


@pytest.mark.parametrize(
    ("query", "expected_position_code"),
    [("포지션 지", "DH"), ("선수 포지션 유", "SS")],
)
def test_single_character_position_alias_requires_and_accepts_explicit_context(
    query: str, expected_position_code: str
) -> None:
    strategy = enhance_search_strategy(query)

    assert strategy["entity_filter"].position_code == expected_position_code
    assert strategy["db_filters"]["source_table"] == "player_season_batting"


def test_explicit_draft_query_keeps_player_movement_search_scope() -> None:
    strategy = enhance_search_strategy("신인드래프트 지명 기록")

    assert strategy["entity_filter"].movement_type == "draft"
    assert strategy["db_filters"]["source_table"] == "player_movements"


def test_first_round_draft_phrase_is_not_removed_as_designated_hitter() -> None:
    strategy = enhance_search_strategy("1차 지명 타자 기록")

    assert strategy["entity_filter"].movement_type == "draft"
    assert strategy["db_filters"]["source_table"] == "player_movements"
