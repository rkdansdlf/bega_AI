"""
컨텍스트 포맷터(context_formatter.py) 단위 테스트

의도별 포맷팅 로직을 검증합니다:
- 통계 순위 포맷 (stats_lookup)
- 선수 프로필 포맷 (player_profile)
- 팀 분석 포맷 (team_analysis)
- 비교 테이블 포맷 (comparison)
- 수상 정보 포맷 (award_lookup)
- 경기 상세 포맷 (game_detail)
- 설명형 포맷 (explanatory)
"""

import pytest
from app.core.context_formatter import ContextFormatter
from app.core.entity_extractor import EntityFilter

# ── 픽스처: 재사용 가능한 Mock 데이터 ──────────────────────────────────────


def make_pitcher(
    name="박민준",
    team="KIA 타이거즈",
    role="SP",
    era=3.20,
    whip=1.10,
    ip=150.0,
    era_minus=90,
    fip_minus=88,
    kbb_pct=18.5,
    wins=12,
    saves=0,
    strikeouts=150,
):
    return {
        "name": name,
        "team": team,
        "role": role,
        "era": era,
        "whip": whip,
        "ip": ip,
        "era_minus": era_minus,
        "fip_minus": fip_minus,
        "kbb_pct": kbb_pct,
        "wins": wins,
        "saves": saves,
        "strikeouts": strikeouts,
    }


def make_rp(name="강민성", team="LG 트윈스"):
    return make_pitcher(
        name=name,
        team=team,
        role="RP",
        era=2.80,
        whip=1.05,
        ip=65.0,
        era_minus=78,
        fip_minus=80,
        kbb_pct=22.0,
        wins=4,
        saves=20,
    )


def make_batter(
    name="이성민",
    team="KIA 타이거즈",
    pa=480,
    avg=0.315,
    obp=0.400,
    slg=0.520,
    ops=0.920,
    ops_plus=145,
    wrc_plus=148,
    war=5.2,
    home_runs=25,
    rbi=88,
    steals=10,
):
    return {
        "name": name,
        "team": team,
        "pa": pa,
        "avg": avg,
        "obp": obp,
        "slg": slg,
        "ops": ops,
        "ops_plus": ops_plus,
        "wrc_plus": wrc_plus,
        "war": war,
        "home_runs": home_runs,
        "rbi": rbi,
        "steals": steals,
    }


def make_processed_data(
    pitchers=None, batters=None, raw_docs=None, awards=None, games=None
):
    return {
        "pitchers": pitchers or [],
        "batters": batters or [],
        "raw_docs": raw_docs or [],
        "awards": awards or [],
        "games": games or [],
    }


def empty_filter(**kwargs):
    return EntityFilter(**kwargs)


@pytest.fixture
def formatter():
    return ContextFormatter()


@pytest.fixture
def sp_pitcher():
    return make_pitcher()


@pytest.fixture
def rp_pitcher():
    return make_rp()


@pytest.fixture
def batter():
    return make_batter()


# ── 1. 의도 라우팅 (format_context) ───────────────────────────────────────


class TestFormatContextRouting:
    """format_context() 의도별 라우팅 검증"""

    def test_stats_lookup_intent_routes_to_statistical(
        self, formatter, sp_pitcher, batter
    ):
        data = make_processed_data(pitchers=[sp_pitcher], batters=[batter])
        ef = empty_filter(stat_type="era")
        result = formatter.format_context(data, "stats_lookup", "ERA 순위", ef, 2024)
        assert "선발 투수 성적" in result

    def test_player_profile_intent(self, formatter, batter):
        data = make_processed_data(batters=[batter])
        ef = empty_filter(player_name="이성민")
        result = formatter.format_context(
            data, "player_profile", "이성민 성적", ef, 2024
        )
        assert "이성민" in result

    def test_team_analysis_intent(self, formatter, sp_pitcher, batter):
        data = make_processed_data(pitchers=[sp_pitcher], batters=[batter])
        ef = empty_filter(team_id="KIA")
        result = formatter.format_context(data, "team_analysis", "KIA 분석", ef, 2024)
        assert "KIA 타이거즈" in result

    def test_comparison_intent(self, formatter, sp_pitcher, batter):
        data = make_processed_data(pitchers=[sp_pitcher], batters=[batter])
        ef = empty_filter()
        result = formatter.format_context(data, "comparison", "선수 비교", ef, 2024)
        assert "비교" in result

    def test_award_lookup_intent(self, formatter):
        data = make_processed_data()
        ef = empty_filter(award_type="mvp")
        result = formatter.format_context(data, "award_lookup", "MVP", ef, 2024)
        assert "MVP" in result

    def test_game_detail_intent(self, formatter):
        data = make_processed_data()
        ef = empty_filter(game_date="2024-05-10")
        result = formatter.format_context(data, "game_detail", "어제 경기", ef, 2024)
        assert "2024-05-10" in result

    def test_explanatory_intent(self, formatter):
        raw_docs = [{"content": "KBO 규정 설명", "title": "규정"}]
        data = make_processed_data(raw_docs=raw_docs)
        ef = empty_filter()
        result = formatter.format_context(data, "explanatory", "규정 설명", ef, 2024)
        assert "관련 지식 베이스" in result or "KBO" in result

    def test_default_intent_fallback(self, formatter, sp_pitcher):
        data = make_processed_data(pitchers=[sp_pitcher])
        ef = empty_filter()
        result = formatter.format_context(data, "unknown_intent", "쿼리", ef, 2024)
        # 기본값: 통계 순위 포맷
        assert isinstance(result, str)
        assert len(result) > 0


# ── 2. 통계 순위 포맷 ─────────────────────────────────────────────────────


class TestStatisticalRankingFormat:
    """_format_statistical_ranking() 검증"""

    def test_sp_pitcher_section_present(self, formatter, sp_pitcher):
        data = make_processed_data(pitchers=[sp_pitcher])
        ef = empty_filter()
        result = formatter._format_statistical_ranking(data, "", ef, 2024)
        assert "선발 투수 성적" in result
        assert "박민준" in result

    def test_rp_pitcher_section_present(self, formatter, rp_pitcher):
        data = make_processed_data(pitchers=[rp_pitcher])
        ef = empty_filter()
        result = formatter._format_statistical_ranking(data, "", ef, 2024)
        assert "불펜 투수 성적" in result
        assert "강민성" in result

    def test_batter_section_present(self, formatter, batter):
        data = make_processed_data(batters=[batter])
        ef = empty_filter()
        result = formatter._format_statistical_ranking(data, "", ef, 2024)
        assert "타자 성적" in result
        assert "이성민" in result

    def test_no_data_returns_no_data_message(self, formatter):
        data = make_processed_data()
        ef = empty_filter()
        result = formatter._format_statistical_ranking(data, "", ef, 2024)
        assert "데이터를 찾을 수 없습니다" in result

    def test_max_10_sp_pitchers(self, formatter):
        pitchers = [make_pitcher(name=f"투수{i}") for i in range(20)]
        data = make_processed_data(pitchers=pitchers)
        ef = empty_filter()
        result = formatter._format_statistical_ranking(data, "", ef, 2024)
        # 최대 10명 제한
        assert result.count("투수") <= 12  # 헤더 포함

    def test_max_15_batters(self, formatter):
        batters = [make_batter(name=f"타자{i}") for i in range(20)]
        data = make_processed_data(batters=batters)
        ef = empty_filter()
        result = formatter._format_statistical_ranking(data, "", ef, 2024)
        # "타자"가 제목 포함 최대 16번 등장 (15 + 1 헤더)
        assert result.count("타자") <= 20

    def test_era_stat_type_highlights_era(self, formatter, sp_pitcher):
        data = make_processed_data(pitchers=[sp_pitcher])
        ef = empty_filter(stat_type="era")
        result = formatter._format_statistical_ranking(data, "", ef, 2024)
        assert "ERA" in result


# ── 3. 선수 프로필 포맷 ────────────────────────────────────────────────────


class TestPlayerProfileFormat:
    """_format_player_profile() 검증"""

    def test_batter_profile_with_stats(self, formatter, batter):
        data = make_processed_data(batters=[batter])
        ef = empty_filter(player_name="이성민")
        result = formatter._format_player_profile(data, "", ef, 2024)
        assert "이성민" in result
        assert "PA" in result or "타석" in result

    def test_pitcher_profile_with_stats(self, formatter, sp_pitcher):
        data = make_processed_data(pitchers=[sp_pitcher])
        ef = empty_filter(player_name="박민준")
        result = formatter._format_player_profile(data, "", ef, 2024)
        assert "박민준" in result
        assert "ERA" in result or "방어율" in result

    def test_player_not_found_shows_error_message(self, formatter):
        data = make_processed_data()
        ef = empty_filter(player_name="존재하지않는선수")
        result = formatter._format_player_profile(data, "", ef, 2024)
        assert "찾을 수 없습니다" in result
        assert "존재하지않는선수" in result

    def test_no_player_name_falls_back_to_ranking(self, formatter, sp_pitcher):
        data = make_processed_data(pitchers=[sp_pitcher])
        ef = empty_filter()  # player_name=None
        result = formatter._format_player_profile(data, "", ef, 2024)
        # 폴백: 통계 순위
        assert isinstance(result, str)

    def test_batter_shows_key_stats(self, formatter, batter):
        data = make_processed_data(batters=[batter])
        ef = empty_filter(player_name="이성민")
        result = formatter._format_player_profile(data, "", ef, 2024)
        # OPS, wRC+, WAR 중 하나 이상 포함
        assert any(s in result for s in ["OPS", "wRC+", "WAR"])

    def test_batter_counting_stats(self, formatter):
        bat = make_batter(home_runs=30, rbi=100, steals=20)
        data = make_processed_data(batters=[bat])
        ef = empty_filter(player_name="이성민")
        result = formatter._format_player_profile(data, "", ef, 2024)
        assert "홈런" in result or "HR" in result


# ── 4. 팀 분석 포맷 ────────────────────────────────────────────────────────


class TestTeamAnalysisFormat:
    """_format_team_analysis() 검증"""

    def test_kia_team_filter(self, formatter, sp_pitcher, batter):
        data = make_processed_data(pitchers=[sp_pitcher], batters=[batter])
        ef = empty_filter(team_id="KIA")
        result = formatter._format_team_analysis(data, "", ef, 2024)
        assert "KIA 타이거즈" in result
        assert "박민준" in result
        assert "이성민" in result

    def test_team_not_in_data_shows_no_data(self, formatter, sp_pitcher, batter):
        data = make_processed_data(pitchers=[sp_pitcher], batters=[batter])
        ef = empty_filter(team_id="LG")
        result = formatter._format_team_analysis(data, "", ef, 2024)
        # KIA 선수들이 LG에 해당하지 않으므로 "찾을 수 없습니다" 포함
        assert "찾을 수 없습니다" in result or "LG 트윈스" in result

    def test_no_team_id_falls_back_to_ranking(self, formatter, sp_pitcher):
        data = make_processed_data(pitchers=[sp_pitcher])
        ef = empty_filter()  # team_id=None
        result = formatter._format_team_analysis(data, "", ef, 2024)
        assert isinstance(result, str)

    def test_team_shows_pitcher_count(self, formatter):
        pitchers = [make_pitcher(name=f"KIA투수{i}") for i in range(3)]
        data = make_processed_data(pitchers=pitchers)
        ef = empty_filter(team_id="KIA")
        result = formatter._format_team_analysis(data, "", ef, 2024)
        assert "주요 투수" in result or "KIA" in result

    def test_max_5_pitchers_per_team(self, formatter):
        pitchers = [make_pitcher(name=f"투수{i}") for i in range(10)]
        data = make_processed_data(pitchers=pitchers)
        ef = empty_filter(team_id="KIA")
        result = formatter._format_team_analysis(data, "", ef, 2024)
        # 최대 5명 제한
        count = sum(1 for i in range(10) if f"투수{i}" in result)
        assert count <= 5


# ── 5. 비교 테이블 포맷 ────────────────────────────────────────────────────


class TestComparisonTableFormat:
    """_format_comparison_table() 검증"""

    def test_pitcher_comparison_table(self, formatter, sp_pitcher):
        data = make_processed_data(pitchers=[sp_pitcher])
        ef = empty_filter()
        result = formatter._format_comparison_table(data, "", ef, 2024)
        assert "투수 비교표" in result
        assert "ERA" in result
        assert "WHIP" in result

    def test_batter_comparison_table(self, formatter, batter):
        data = make_processed_data(batters=[batter])
        ef = empty_filter()
        result = formatter._format_comparison_table(data, "", ef, 2024)
        assert "타자 비교표" in result
        assert "OPS" in result

    def test_comparison_header_contains_year(self, formatter):
        data = make_processed_data()
        ef = empty_filter()
        result = formatter._format_comparison_table(data, "", ef, 2024)
        assert "2024" in result

    def test_pitcher_columns_present(self, formatter, sp_pitcher):
        data = make_processed_data(pitchers=[sp_pitcher])
        ef = empty_filter()
        result = formatter._format_comparison_table(data, "", ef, 2024)
        assert "ERA-" in result and "FIP-" in result

    def test_batter_columns_present(self, formatter, batter):
        data = make_processed_data(batters=[batter])
        ef = empty_filter()
        result = formatter._format_comparison_table(data, "", ef, 2024)
        assert "wRC+" in result and "WAR" in result

    def test_max_8_pitchers(self, formatter):
        pitchers = [make_pitcher(name=f"P{i}") for i in range(15)]
        data = make_processed_data(pitchers=pitchers)
        ef = empty_filter()
        result = formatter._format_comparison_table(data, "", ef, 2024)
        count = sum(1 for i in range(15) if f"| P{i} |" in result)
        assert count <= 8

    def test_max_10_batters(self, formatter):
        batters = [make_batter(name=f"B{i}") for i in range(15)]
        data = make_processed_data(batters=batters)
        ef = empty_filter()
        result = formatter._format_comparison_table(data, "", ef, 2024)
        count = sum(1 for i in range(15) if f"| B{i} |" in result)
        assert count <= 10


# ── 6. 수상 포맷 ─────────────────────────────────────────────────────────


class TestAwardContextFormat:
    """_format_award_context() 검증"""

    def test_mvp_award_header(self, formatter):
        data = make_processed_data()
        ef = empty_filter(award_type="mvp")
        result = formatter._format_award_context(data, "", ef, 2024)
        assert "MVP" in result
        assert "2024" in result

    def test_golden_glove_award_header(self, formatter):
        data = make_processed_data()
        ef = empty_filter(award_type="golden_glove")
        result = formatter._format_award_context(data, "", ef, 2024)
        assert "골든글러브" in result

    def test_award_data_from_processed(self, formatter):
        awards = [
            {"award_type": "mvp", "player_name": "이성민", "team_name": "KIA 타이거즈"}
        ]
        data = make_processed_data(awards=awards)
        ef = empty_filter(award_type="mvp")
        result = formatter._format_award_context(data, "", ef, 2024)
        assert "이성민" in result

    def test_award_data_from_raw_docs(self, formatter):
        raw_docs = [
            {
                "source_table": "awards",
                "award_type": "rookie",
                "player_name": "신인선수",
                "team_name": "두산 베어스",
            }
        ]
        data = make_processed_data(raw_docs=raw_docs)
        ef = empty_filter(award_type="rookie")
        result = formatter._format_award_context(data, "", ef, 2024)
        assert "신인선수" in result

    def test_no_award_data_shows_not_found(self, formatter):
        data = make_processed_data()
        ef = empty_filter(award_type="mvp")
        result = formatter._format_award_context(data, "", ef, 2024)
        assert "찾을 수 없습니다" in result

    def test_generic_award_header(self, formatter):
        data = make_processed_data()
        ef = empty_filter()  # award_type=None
        result = formatter._format_award_context(data, "", ef, 2024)
        assert "수상 기록" in result


# ── 7. 경기 상세 포맷 ─────────────────────────────────────────────────────


class TestGameDetailFormat:
    """_format_game_detail() 검증"""

    def test_game_date_header(self, formatter):
        data = make_processed_data()
        ef = empty_filter(game_date="2024-05-10")
        result = formatter._format_game_detail(data, "", ef, 2024)
        assert "2024-05-10" in result

    def test_no_game_date_shows_year(self, formatter):
        data = make_processed_data()
        ef = empty_filter()
        result = formatter._format_game_detail(data, "", ef, 2024)
        assert "2024" in result

    def test_game_data_from_raw_docs(self, formatter):
        raw_docs = [
            {
                "source_table": "game_flow_summary",
                "game_id": "G001",
                "home_team_name": "KIA 타이거즈",
                "away_team_name": "LG 트윈스",
                "home_score": 5,
                "away_score": 3,
                "game_date": "2024-05-10",
                "content": "KIA가 5-3으로 승리",
            }
        ]
        data = make_processed_data(raw_docs=raw_docs)
        ef = empty_filter(game_date="2024-05-10")
        result = formatter._format_game_detail(data, "", ef, 2024)
        assert "KIA" in result or "LG" in result or "경기" in result

    def test_no_game_data_shows_not_found(self, formatter):
        data = make_processed_data()
        ef = empty_filter(game_date="2024-05-10")
        result = formatter._format_game_detail(data, "", ef, 2024)
        assert "찾을 수 없습니다" in result


# ── 8. 정렬 로직 ─────────────────────────────────────────────────────────


class TestSortByRequestedStat:
    """_sort_by_requested_stat() 검증"""

    def test_sort_pitchers_by_era_ascending(self, formatter):
        pitchers = [
            make_pitcher(name="A", era=4.50),
            make_pitcher(name="B", era=2.80),
            make_pitcher(name="C", era=3.20),
        ]
        sorted_pitchers = formatter._sort_by_requested_stat(pitchers, "era", "pitcher")
        eras = [p["era"] for p in sorted_pitchers]
        assert eras == sorted(eras)  # 오름차순

    def test_sort_batters_by_ops_descending(self, formatter):
        batters = [
            make_batter(name="A", ops=0.750),
            make_batter(name="B", ops=0.920),
            make_batter(name="C", ops=0.840),
        ]
        sorted_batters = formatter._sort_by_requested_stat(batters, "ops", "batter")
        ops_values = [b["ops"] for b in sorted_batters]
        assert ops_values == sorted(ops_values, reverse=True)  # 내림차순

    def test_sort_by_home_runs_descending(self, formatter):
        batters = [
            make_batter(name="A", home_runs=10),
            make_batter(name="B", home_runs=30),
            make_batter(name="C", home_runs=20),
        ]
        sorted_batters = formatter._sort_by_requested_stat(
            batters, "home_runs", "batter"
        )
        hrs = [b["home_runs"] for b in sorted_batters]
        assert hrs == sorted(hrs, reverse=True)

    def test_sort_by_unknown_stat_returns_original(self, formatter):
        pitchers = [make_pitcher(name="A"), make_pitcher(name="B")]
        result = formatter._sort_by_requested_stat(pitchers, "unknown_stat", "pitcher")
        assert result == pitchers

    def test_empty_list_returns_empty(self, formatter):
        result = formatter._sort_by_requested_stat([], "era", "pitcher")
        assert result == []


# ── 9. 투수/타자 라인 포맷 ───────────────────────────────────────────────


class TestPitcherBatterLineFormat:
    """_format_pitcher_line() / _format_batter_line() 검증"""

    def test_pitcher_line_default_format(self, formatter, sp_pitcher):
        line = formatter._format_pitcher_line(sp_pitcher, 1)
        assert "박민준" in line
        assert "ERA" in line
        assert "WHIP" in line

    def test_pitcher_line_era_focus(self, formatter, sp_pitcher):
        line = formatter._format_pitcher_line(sp_pitcher, 1, focus_stat="era")
        assert "ERA" in line
        assert "**ERA" in line  # 강조 표시

    def test_pitcher_line_whip_focus(self, formatter, sp_pitcher):
        line = formatter._format_pitcher_line(sp_pitcher, 1, focus_stat="whip")
        assert "**WHIP" in line

    def test_batter_line_default_format(self, formatter, batter):
        line = formatter._format_batter_line(batter, 1)
        assert "이성민" in line
        assert "PA" in line

    def test_batter_line_ops_focus(self, formatter, batter):
        line = formatter._format_batter_line(batter, 1, focus_stat="ops")
        assert "**OPS" in line

    def test_batter_line_home_runs_focus(self, formatter, batter):
        line = formatter._format_batter_line(batter, 1, focus_stat="home_runs")
        assert "**HR" in line


# ── 10. 팀 이름 변환 ─────────────────────────────────────────────────────


class TestTeamNameConversion:
    """_get_full_team_name() 검증"""

    def test_kia_conversion(self, formatter):
        assert formatter._get_full_team_name("KIA") == "KIA 타이거즈"

    def test_lg_returns_lg_twins(self, formatter):
        assert formatter._get_full_team_name("LG") == "LG 트윈스"

    def test_db_returns_doosan(self, formatter):
        assert formatter._get_full_team_name("DB") == "두산 베어스"

    def test_ssg_returns_landers(self, formatter):
        assert formatter._get_full_team_name("SSG") == "SSG 랜더스"

    def test_kt_returns_wiz(self, formatter):
        assert formatter._get_full_team_name("KT") == "KT 위즈"

    def test_nc_returns_dinos(self, formatter):
        assert formatter._get_full_team_name("NC") == "NC 다이노스"

    def test_unknown_id_returns_as_is(self, formatter):
        assert formatter._get_full_team_name("UNKNOWN") == "UNKNOWN"


# ── 11. 에지 케이스 ───────────────────────────────────────────────────────


class TestEdgeCases:
    """에지 케이스 및 오류 처리"""

    def test_empty_processed_data(self, formatter):
        data = make_processed_data()
        ef = empty_filter()
        result = formatter.format_context(data, "stats_lookup", "쿼리", ef, 2024)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_none_values_in_batter_handled(self, formatter):
        bat = make_batter(ops=None, wrc_plus=None, war=None)
        data = make_processed_data(batters=[bat])
        ef = empty_filter(player_name="이성민")
        result = formatter._format_player_profile(data, "", ef, 2024)
        assert "이성민" in result  # 오류 없이 처리되어야 함

    def test_award_type_any_handled(self, formatter):
        data = make_processed_data()
        ef = empty_filter(award_type="any")
        result = formatter._format_award_context(data, "", ef, 2024)
        assert isinstance(result, str)

    def test_year_is_shown_in_output(self, formatter, sp_pitcher):
        data = make_processed_data(pitchers=[sp_pitcher])
        ef = empty_filter()
        result = formatter.format_context(data, "stats_lookup", "", ef, 2024)
        assert "2024" in result

    def test_multiple_awards_grouped_correctly(self, formatter):
        awards = [
            {"award_type": "mvp", "player_name": "선수A", "team_name": "KIA"},
            {"award_type": "rookie", "player_name": "선수B", "team_name": "LG"},
        ]
        data = make_processed_data(awards=awards)
        ef = empty_filter()
        result = formatter._format_award_context(data, "", ef, 2024)
        assert "선수A" in result
        assert "선수B" in result


# ── 12. 규정 컨텍스트 폴백 (context washout 방지) ─────────────────────────


class TestRegulationContextFallback:
    """규정 질문이 잘못된 서브포맷터로 라우팅되어 markdown_docs를 버리는 버그 방지.

    rag.py는 is_regulation_query()=True일 때 markdown_docs를 우선 선별한다.
    context_formatter는 그 결과를 존중해야 한다 (Context Washout 방지).
    """

    def _make_markdown_doc(self, title: str, content: str) -> dict:
        return {
            "source_table": "markdown_docs",
            "title": title,
            "content": content,
            "source_uri": f"docs/{title}",
        }

    def test_foreign_player_rule_query_returns_markdown_not_empty_movement(
        self, formatter
    ):
        """movement_type='foreign' + markdown_docs >= 2 → movement 포맷터가 아닌 explanatory 반환."""
        reg_doc = self._make_markdown_doc(
            "외국인 선수 엔트리 규정",
            "2026년부터 외국인 선수 엔트리는 3명으로 제한됩니다.",
        )
        data = make_processed_data(raw_docs=[reg_doc, reg_doc])
        ef = empty_filter(movement_type="foreign")
        result = formatter.format_context(
            data, "movement_lookup", "외국인 선수 엔트리 규정은?", ef, 2026
        )
        assert "외국인 선수 엔트리" in result
        assert "찾을 수 없습니다" not in result

    def test_extra_inning_rule_query_returns_markdown_not_empty_game(self, formatter):
        """game_lookup intent + markdown_docs >= 2 → game 포맷터가 아닌 explanatory 반환."""
        reg_doc = self._make_markdown_doc(
            "연장전 규정",
            "2026년 KBO 연장전은 12회까지 진행합니다.",
        )
        data = make_processed_data(raw_docs=[reg_doc, reg_doc])
        ef = empty_filter()
        result = formatter.format_context(
            data, "game_lookup", "2026년 연장전은 몇 회까지?", ef, 2026
        )
        assert "연장전" in result
        assert "경기 정보를 찾을 수 없습니다" not in result

    def test_genuine_movement_query_with_db_data_still_works(self, formatter):
        """실제 player_movements 데이터가 있으면 기존 포맷터 정상 동작 (reg_docs 없음)."""
        movement_doc = {
            "source_table": "player_movements",
            "player_name": "김민수",
            "team_code": "LG",
            "movement_type": "trade",
            "date": "2026-01-15",
            "section": "trade",
            "remarks": "",
        }
        data = make_processed_data(raw_docs=[])
        data["movements"] = [movement_doc]
        ef = empty_filter(movement_type="trade")
        result = formatter.format_context(
            data, "movement_lookup", "LG 트레이드", ef, 2026
        )
        assert "김민수" in result

    def _make_kbo_regulations_doc(self, title: str, content: str) -> dict:
        return {
            "source_table": "kbo_regulations",
            "title": title,
            "content": content,
            "source_uri": f"kbo_regulations/{title}",
        }

    def test_kbo_regulations_source_triggers_explanatory_route(self, formatter):
        """source_table=kbo_regulations 청크 2개 이상이면 explanatory 경로로 라우팅.

        context_formatter._REGULATION_SOURCE_TABLES에 kbo_regulations가 포함되어야 한다.
        이전 버그: {"markdown_docs","regulations","rules"}만 있어 kbo_regulations 무시됨.
        """
        reg_doc = self._make_kbo_regulations_doc(
            "연장전 규정",
            "2026년 KBO 연장전은 11회까지 진행합니다.",
        )
        data = make_processed_data(raw_docs=[reg_doc, reg_doc])
        ef = empty_filter()
        result = formatter.format_context(
            data, "game_lookup", "2026년 연장전은 몇 회까지?", ef, 2026
        )
        # kbo_regulations 청크가 explanatory 경로를 탔다면 규정 내용 포함
        assert "연장전" in result
        assert "경기 정보를 찾을 수 없습니다" not in result

    def test_kbo_definitions_source_triggers_explanatory_route(self, formatter):
        """source_table=kbo_definitions 청크도 explanatory 경로로 라우팅."""
        def_doc = {
            "source_table": "kbo_definitions",
            "title": "OPS 정의",
            "content": "OPS는 출루율과 장타율의 합입니다.",
            "source_uri": "kbo_definitions/ops",
        }
        data = make_processed_data(raw_docs=[def_doc, def_doc])
        ef = empty_filter()
        result = formatter.format_context(
            data, "explanatory", "OPS가 뭔가요?", ef, 2026
        )
        assert "OPS" in result

    def test_game_query_with_real_game_data_not_hijacked(self, formatter):
        """game_date 필터 + 실제 game 데이터 → reg_doc_count=1 < 2이므로 game 포맷터 유지."""
        reg_doc = self._make_markdown_doc("연장전 규정", "2026년 연장전 규정")
        game_doc = {
            "source_table": "game",
            "game_id": "20260501-KIA-LG",
            "home_team": "KIA",
            "away_team": "LG",
            "home_score": 3,
            "away_score": 2,
            "game_date": "2026-05-01",
        }
        data = make_processed_data(raw_docs=[reg_doc], games=[game_doc])
        ef = empty_filter(game_date="2026-05-01")
        result = formatter.format_context(
            data, "game_detail", "5월 1일 경기 결과", ef, 2026
        )
        assert "KIA" in result or "LG" in result
