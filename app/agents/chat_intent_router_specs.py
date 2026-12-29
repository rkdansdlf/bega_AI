"""ChatIntentRouter 날짜·순위 추출, 스펙 해석 및 명확화 답변 믹스인."""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Optional
from zoneinfo import ZoneInfo

from ..tools.game_query import MAX_SCHEDULE_RANGE_DAYS, parse_strict_iso_date


class ChatIntentSpecsMixin:
    def _now(self) -> datetime:
        try:
            return datetime.now(ZoneInfo("Asia/Seoul"))
        except Exception:
            return datetime.now()

    def _extract_date(self, query: str, query_lower: str) -> Optional[str]:
        now = self._now()

        if "그저께" in query_lower:
            return (now - timedelta(days=2)).strftime("%Y-%m-%d")
        if "어제" in query_lower:
            return (now - timedelta(days=1)).strftime("%Y-%m-%d")

        if "오늘" in query_lower and any(
            keyword in query_lower
            for keyword in ["경기", "일정", "중계", "몇 시", "몇시"]
        ):
            return now.strftime("%Y-%m-%d")

        if any(keyword in query_lower for keyword in ["모레", "내일 모레"]):
            return (now + timedelta(days=2)).strftime("%Y-%m-%d")

        if "내일" in query_lower and any(
            keyword in query_lower for keyword in ["경기", "일정", "중계", "예매"]
        ):
            return (now + timedelta(days=1)).strftime("%Y-%m-%d")

        iso_date_pattern = r"(\d{4})-(\d{1,2})-(\d{1,2})"
        for pattern in [
            r"(20\d{2})년.*?(\d{1,2})월\s*(\d{1,2})일",
            r"(\d{1,2})월\s*(\d{1,2})일",
            iso_date_pattern,
        ]:
            match = re.search(pattern, query)
            if match:
                if pattern == r"(\d{1,2})월\s*(\d{1,2})일":
                    year_str = str(now.year)
                    month_str, day_str = match.groups()
                elif pattern == iso_date_pattern:
                    year_str, month_str, day_str = match.groups()
                    if len(month_str) != 2 or len(day_str) != 2:
                        return None
                else:
                    year_str, month_str, day_str = match.groups()
                normalized_date = f"{year_str}-{month_str.zfill(2)}-{day_str.zfill(2)}"
                parsed_date = parse_strict_iso_date(normalized_date)
                return parsed_date.isoformat() if parsed_date is not None else None
        return None

    def _contains_date_expression(self, query_lower: str) -> bool:
        if any(
            token in query_lower
            for token in ["어제", "그저께", "오늘", "내일", "모레", "내일 모레"]
        ):
            return True
        if re.search(r"\d{1,2}월\s*\d{1,2}일", query_lower):
            return True
        if re.search(r"\d{4}-\d{1,2}-\d{1,2}", query_lower):
            return True
        return False

    def _resolve_subject_type(self, query_lower: str) -> Optional[str]:
        if any(token in query_lower for token in ["투수", "선발", "불펜", "마무리"]):
            return "pitcher"
        if any(token in query_lower for token in ["타자", "타선", "타격"]):
            return "batter"
        return None

    def _extract_rank_lookup(self, query_lower: str) -> Optional[tuple[int, str]]:
        if self._is_runner_up_query(query_lower):
            return None
        if "팀" not in query_lower and "구단" not in query_lower:
            return None
        if any(
            token in query_lower
            for token in [
                "투수",
                "타자",
                "홈런",
                "ops",
                "era",
                "탈삼진",
                "타점",
                "선수",
            ]
        ):
            return None

        if "최하위" in query_lower:
            return 10, "regular"

        match = re.search(r"(?<!\d)(10|[1-9])\s*(등|위)", query_lower)
        if not match:
            return None

        return int(match.group(1)), "regular"

    def _extract_date_range(self, query_lower: str) -> Optional[tuple[str, str]]:
        raw_range = self._extract_raw_date_range(query_lower)
        if raw_range is None:
            return None
        return self._normalize_date_range(*raw_range)

    def _extract_raw_date_range(self, query_lower: str) -> Optional[tuple[str, str]]:
        iso_match = re.search(
            r"\b(20\d{2}-\d{1,2}-\d{1,2})(?=\s*(?:부터|에서|~))\s*"
            r"(?:부터|에서|~)\s*(20\d{2}-\d{1,2}-\d{1,2})(?!\d)",
            query_lower,
        )
        if iso_match:
            return iso_match.group(1), iso_match.group(2)

        korean_match = re.search(
            r"\b(20\d{2})\s*년\s*(\d{1,2})\s*월\s*(\d{1,2})\s*일\s*"
            r"(?:부터|에서|~)\s*"
            r"(?:(20\d{2})\s*년\s*)?"
            r"(?:(\d{1,2})\s*월\s*)?"
            r"(\d{1,2})\s*일",
            query_lower,
        )
        if not korean_match:
            return None

        start_year, start_month, start_day, end_year, end_month, end_day = (
            korean_match.groups()
        )
        end_year = end_year or start_year
        end_month = end_month or start_month
        return (
            f"{start_year}-{start_month.zfill(2)}-{start_day.zfill(2)}",
            f"{end_year}-{end_month.zfill(2)}-{end_day.zfill(2)}",
        )

    def _normalize_date_range(
        self, start_raw: str, end_raw: str
    ) -> Optional[tuple[str, str]]:
        start_date = parse_strict_iso_date(start_raw)
        end_date = parse_strict_iso_date(end_raw)
        if start_date is None or end_date is None:
            return None
        if end_date < start_date:
            return None
        if (end_date - start_date).days + 1 > MAX_SCHEDULE_RANGE_DAYS:
            return None
        return start_date.isoformat(), end_date.isoformat()

    def _is_schedule_range_query(self, query_lower: str) -> bool:
        return any(
            token in query_lower
            for token in ("경기표", "경기 일정", "경기일정", "일정 보여", "일정 알려")
        ) and not any(
            token in query_lower
            for token in (
                "중계",
                "라디오",
                "하이라이트",
                "다시보기",
                "문자중계",
                "알림",
            )
        )

    @staticmethod
    def _is_team_standings_table_query(query_lower: str) -> bool:
        return any(
            token in query_lower
            for token in (
                "현재 kbo 순위",
                "kbo 순위",
                "순위표",
                "전체 순위",
                "전체 팀 순위",
                "팀별 승패",
                "팀별 승률",
                "팀별 승차",
            )
        ) and not any(token in query_lower for token in ("뉴스", "이슈", "소식", "가능성", "후보"))

    def _build_clarification_answer(
        self,
        *,
        query_lower: str,
        team_name: Optional[str],
        player_name: Optional[str],
        game_id: Optional[str],
        extracted_date: Optional[str],
    ) -> Optional[str]:
        if not team_name and any(
            token in query_lower for token in ["이 팀", "우리 팀", "해당 팀"]
        ):
            return "어떤 팀 기준인지 팀명을 같이 알려주세요. 예: LG, KIA, KT처럼 팀명을 붙이면 바로 DB 기준으로 조회하겠습니다."

        comparison_tokens = ["두 선수", "선수 비교", "비교하면", "비교해"]
        has_team_metric_or_form_intent = (
            self._resolve_team_metric_spec(query_lower) is not None
            or self._resolve_team_form_spec(query_lower) is not None
        )
        if (
            not player_name
            and not has_team_metric_or_form_intent
            and any(token in query_lower for token in comparison_tokens)
        ):
            if not re.search(
                r"[가-힣A-Za-z]{2,}\s*(?:과|와|vs|VS)\s*[가-힣A-Za-z]{2,}", query_lower
            ):
                return "비교할 두 선수 이름을 같이 알려주세요. 예: 김도영과 문보경처럼 두 이름이 필요합니다."

        if not team_name and any(
            token in query_lower for token in ["두 팀", "팀 비교", "팀끼리 비교"]
        ):
            return "비교할 두 팀명을 같이 알려주세요. 예: LG와 KT처럼 팀 두 개가 필요합니다."

        game_detail_tokens = [
            "경기 mvp",
            "결승타",
            "승리 투수",
            "패전 투수",
            "세이브",
            "홀드",
            "경기 스코어",
            "경기 점수",
            "경기 하이라이트",
            "핵심 장면",
            "선발 투수",
        ]
        if (
            not game_id
            and not extracted_date
            and not team_name
            and any(token in query_lower for token in game_detail_tokens)
        ):
            return "어느 경기인지 특정할 수 있게 날짜와 팀명 또는 game_id를 같이 알려주세요. 한 날짜에 여러 경기가 있으면 경기별로 나눠서 조회하겠습니다."

        return None

    def _resolve_team_metric_spec(self, query_lower: str) -> Optional[tuple[str, str]]:
        comparison_specs: list[tuple[tuple[str, ...], tuple[str, str]]] = [
            (("불펜 소모", "불펜 과부하"), ("bullpen_share", "DESC")),
            (
                ("불펜 era", "불펜 평균자책", "불펜 비교", "불펜이 좋은"),
                ("bullpen_era", "ASC"),
            ),
            (("선발진 비교", "선발진이 좋은"), ("starter_qs_rate", "DESC")),
            (("타선 비교", "타선이 좋은"), ("ops", "DESC")),
            (("수비 비교", "수비가 좋은", "수비 좋은"), ("fielding_pct", "DESC")),
            (("주루 비교",), ("stolen_bases", "DESC")),
            (("기복이 큰", "기복 큰"), ("run_margin_volatility", "DESC")),
        ]
        for tokens, spec in comparison_specs:
            if any(token in query_lower for token in tokens):
                return spec

        team_context = any(
            token in query_lower
            for token in [
                "팀별",
                "구단별",
                "팀 ",
                "팀은",
                "팀이",
                "구단",
                "공격과 수비",
                "수비가 좋은 팀",
                "수비 좋은 팀",
            ]
        )
        if not team_context:
            return None
        if any(token in query_lower for token in ["순위표", "승패", "승차"]):
            return None

        specs: list[tuple[tuple[str, ...], tuple[str, str]]] = [
            (("공격과 수비", "공수", "전력 균형"), ("overall_profile", "DESC")),
            (("수비가 좋은", "수비 좋은"), ("fielding_pct", "DESC")),
            (("병살타", "병살"), ("double_plays", "DESC")),
            (("실책",), ("errors", "ASC")),
            (("홈런",), ("home_runs", "DESC")),
            (("도루",), ("stolen_bases", "DESC")),
            (
                ("경기당 평균 득점", "경기당 득점", "평균 득점"),
                ("runs_per_game", "DESC"),
            ),
            (
                ("경기당 평균 실점", "경기당 실점", "평균 실점"),
                ("runs_allowed_per_game", "ASC"),
            ),
            (("득점력", "득점"), ("runs", "DESC")),
            (("실점력", "실점"), ("runs_allowed", "ASC")),
            (("출루율", "obp"), ("obp", "DESC")),
            (("장타율", "slg"), ("slg", "DESC")),
            (("ops",), ("ops", "DESC")),
            (("타율", "avg"), ("avg", "DESC")),
            (("평균자책", "평균 자책", "평균자책점", "방어율", "era"), ("era", "ASC")),
        ]
        for tokens, spec in specs:
            if any(token in query_lower for token in tokens):
                return spec
        return None

    def _resolve_team_form_spec(self, query_lower: str) -> Optional[tuple[str, int]]:
        if any(token in query_lower for token in ["원정 승률", "홈/원정", "홈 원정"]):
            return "home_away", 10
        if any(token in query_lower for token in ["연승", "연패"]):
            return "streak", 10
        if any(
            token in query_lower
            for token in ["최근 10경기", "최근10경기", "최근 열 경기"]
        ):
            return "recent", 10
        if any(
            token in query_lower
            for token in ["최근 5경기", "최근5경기", "최근 다섯 경기"]
        ):
            return "recent", 5
        if "최근" in query_lower and any(
            token in query_lower for token in ["성적", "흐름", "승률", "승패", "페이스"]
        ):
            return "recent", 10
        return None

    def _resolve_leaderboard_spec(self, query_lower: str) -> Optional[tuple[str, str]]:
        stat_specs = [
            (("홈경기 승률", "홈 경기 승률", "홈 승률"), ("batting", "home_win_rate")),
            (("도루 성공률", "도루성공률"), ("batting", "sb_success_rate")),
            (("장타율", "slg"), ("batting", "slg")),
            (("출루율", "obp"), ("batting", "obp")),
            (("득점", "runs"), ("batting", "runs")),
            (("삼진이 많은 타자", "타자 삼진"), ("batting", "strikeouts")),
            (("평균자책", "방어율", "era"), ("pitching", "era")),
            (("whip",), ("pitching", "whip")),
            (("탈삼진", "삼진", "strikeout", "strikeouts"), ("pitching", "strikeouts")),
            (("다승", "wins", "승수"), ("pitching", "wins")),
            (("세이브", "saves", "save"), ("pitching", "saves")),
            (("홀드", "holds", "hold"), ("pitching", "holds")),
            (
                ("이닝 소화", "이닝", "innings pitched", "innings_pitched"),
                ("pitching", "innings_pitched"),
            ),
            (
                ("완투", "complete game", "complete_games"),
                ("pitching", "complete_games"),
            ),
            (("완봉", "shutout", "shutouts"), ("pitching", "shutouts")),
            (
                ("피안타율", "avg_against", "batting average against"),
                ("pitching", "avg_against"),
            ),
            (("ops",), ("batting", "ops")),
            (("홈런", "home_runs", "home runs"), ("batting", "home_runs")),
            (("타점", "rbi"), ("batting", "rbi")),
            (("타율", "avg"), ("batting", "avg")),
        ]
        for tokens, spec in stat_specs:
            if any(token in query_lower for token in tokens):
                return spec
        return None

    def _resolve_player_lookup_position(self, query_lower: str) -> str:
        pitching_stat_tokens = [
            "투수",
            "평균자책",
            "평균 자책",
            "평균자책점",
            "방어율",
            "era",
            "whip",
            "세이브",
            "save",
            "홀드",
            "hold",
            "탈삼진",
            "삼진",
            "다승",
            "wins",
        ]
        batting_stat_tokens = [
            "타자",
            "타율",
            "ops",
            "홈런",
            "타점",
            "타석",
            "장타",
            "출루",
            "볼넷",
            "출루율",
            "장타율",
            "안타",
        ]
        has_pitching_signal = any(
            token in query_lower for token in pitching_stat_tokens
        )
        has_batting_signal = any(token in query_lower for token in batting_stat_tokens)
        if has_pitching_signal and has_batting_signal:
            return "both"
        if has_pitching_signal:
            return "pitching"
        if has_batting_signal:
            return "batting"
        return "both"
