"""ChatIntentRouter 도메인·의도 분류 및 엔티티·비교 매처 믹스인."""

from __future__ import annotations

import re
from typing import Any, Optional

from ..core.entity_extractor import (
    STAT_MAPPING,
    TEAM_MAPPING,
    extract_team,
)


class ChatIntentClassifiersMixin:
    def _is_latest_info_query(self, query_lower: str) -> bool:
        temporal_tokens = [
            "오늘",
            "지금",
            "현재",
            "실시간",
            "방금",
            "최신",
            "속보",
            "금일",
            "최근",
            "요즘",
        ]
        latest_subject_tokens = [
            "선발",
            "라인업",
            "엔트리",
            "등록",
            "말소",
            "부상",
            "트레이드",
            "루머",
            "이슈",
            "소식",
            "현황",
            "상황",
            "점수",
            "중계",
            "맞대결",
            "활약",
            "경기",
            "일정",
        ]
        return any(token in query_lower for token in temporal_tokens) and any(
            token in query_lower for token in latest_subject_tokens
        )

    def _is_baseball_explainer_query(self, query_lower: str) -> bool:
        explainer_subjects = [
            "abs",
            "war",
            "wrc+",
            "ops",
            "whip",
            "fip",
            "babip",
            "qs",
            "세이버",
            "지표",
            "전술",
            "전략",
            "포지션",
            "수비 시프트",
            "플래툰",
            "번트",
            "히트앤런",
            "체인지업",
            "슬라이더",
            "커브",
            "직구",
            "피치클락",
            "파크팩터",
            "태그업",
            "인필드 플라이",
            "필승조",
            "포수 리드",
            "체크 스윙",
            "야구 상식",
            "야구 용어",
            "용어",
            "구종",
        ]
        explainer_verbs = [
            "뜻",
            "의미",
            "왜",
            "설명",
            "해설",
            "어떻게",
            "기준",
            "차이",
            "뭐야",
        ]
        return any(token in query_lower for token in explainer_subjects) and any(
            token in query_lower for token in explainer_verbs
        )

    def _is_long_tail_entity_query(self, query_lower: str) -> bool:
        return any(
            token in query_lower
            for token in [
                "마스코트",
                "응원가",
                "별명",
                "엠블럼",
                "유니폼",
                "팬 문화",
                "응원 문화",
                "라이벌",
                "홈구장",
                "구장 분위기",
                "구단 역사",
                "전통",
                "사직",
                "잠실",
                "대구",
                "광주",
                "인천",
                "수원",
                "창원",
                "대전",
            ]
        )

    def _is_baseball_domain_query(
        self,
        query_lower: str,
        team_name: Optional[str],
        player_name: Optional[str],
    ) -> bool:
        if team_name or player_name:
            return True
        baseball_tokens = [
            "야구",
            "kbo",
            "프로야구",
            "투수",
            "타자",
            "홈런",
            "타율",
            "방어율",
            "ops",
            "war",
            "wrc+",
            "whip",
            "라인업",
            "선발",
            "불펜",
            "포수",
            "내야수",
            "외야수",
            "스트라이크",
            "볼넷",
            "삼진",
            "구장",
            "응원가",
        ]
        return any(token in query_lower for token in baseball_tokens)

    def _is_scoring_position_average_query(self, query_lower: str) -> bool:
        compact_query = re.sub(r"\s+", "", query_lower)
        has_scoring_position = "득점권" in compact_query or bool(
            re.search(r"\brisp\b", query_lower)
        )
        has_batting_average = any(
            token in compact_query
            for token in ("타율", "battingaverage", "batting_avg", "avg")
        )
        return has_scoring_position and has_batting_average

    def _is_same_position_comparison_query(self, query_lower: str) -> bool:
        return any(
            phrase in query_lower
            for phrase in [
                "같은 포지션",
                "동일 포지션",
                "포지션 평균",
                "포지션 선수와 비교",
                "포지션 대비",
            ]
        ) and any(token in query_lower for token in ["비교", "어때", "대비"])

    def _is_team_rank_flow_query(self, query_lower: str) -> bool:
        has_rank = any(token in query_lower for token in ["순위", "몇 위", "몇위"])
        has_flow = any(
            token in query_lower
            for token in ["승률", "흐름", "페이스", "최근", "요즘", "승패"]
        )
        return has_rank and has_flow

    def _is_team_tough_matchup_query(self, query_lower: str) -> bool:
        return any(
            token in query_lower for token in ["상대 전적", "상대전적", "맞대결"]
        ) and any(
            token in query_lower
            for token in ["꼬이", "까다로", "어렵", "약한", "고전", "유독"]
        )

    def _is_team_fielding_error_query(self, query_lower: str) -> bool:
        return any(token in query_lower for token in ["실책", "수비"]) and any(
            token in query_lower
            for token in ["날린", "뼈아픈", "경기", "장면", "실점", "패배"]
        )

    def _normalize_player_candidate(self, raw_name: str) -> str:
        cleaned = re.sub(r"\s+", "", str(raw_name or "").strip())
        cleaned = re.sub(r"(선수|타자|투수)$", "", cleaned)
        cleaned = re.sub(r"(은|는|이|가|을|를)$", "", cleaned)
        return cleaned

    def _is_non_player_comparison_candidate(self, candidate: str) -> bool:
        normalized = self._normalize_player_candidate(candidate)
        if len(normalized) < 2:
            return True
        blocked_exact = {
            "경기",
            "원정",
            "홈경기",
            "원정경기",
            "패턴",
            "막히",
            "막히는",
            "흐름",
            "차이",
            "생산력",
            "포지션",
            "비교",
            "비교하면",
            "데이터",
            "기록",
            "성적",
            "볼넷",
            "고의사구",
            "기준",
            "실책",
            "폭투",
            "포일",
            "출루율",
            "ops",
            "득점",
            "홀드",
            "조건",
        }
        if normalized.casefold() in blocked_exact or normalized in STAT_MAPPING:
            return True
        return normalized.endswith(("경기", "패턴", "흐름", "생산력", "포지션"))

    def _extract_player_comparison_names(self, query: str) -> Optional[tuple[str, str]]:
        normalized_query = query.replace("VS", "vs").replace("Vs", "vs")
        patterns = [
            r"([가-힣A-Za-z]{2,20})\s*(?:선수)?\s*(?:와|과|랑|이랑)\s*([가-힣A-Za-z]{2,20})(?:선수)?",
            r"([가-힣A-Za-z]{2,20})\s*vs\.?\s*([가-힣A-Za-z]{2,20})",
        ]
        for pattern in patterns:
            match = re.search(pattern, normalized_query, flags=re.IGNORECASE)
            if not match:
                continue
            candidate1 = self._normalize_player_candidate(match.group(1))
            candidate2 = self._normalize_player_candidate(match.group(2))
            if (
                len(candidate1) < 2
                or len(candidate2) < 2
                or candidate1 == candidate2
                or extract_team(candidate1)
                or extract_team(candidate2)
                or self._is_non_player_comparison_candidate(candidate1)
                or self._is_non_player_comparison_candidate(candidate2)
            ):
                continue
            return candidate1, candidate2
        return None

    def _extract_team_comparison_pair(self, query: str) -> Optional[tuple[str, str]]:
        query_lower = query.lower()
        if not any(token in query_lower for token in ("비교", "vs", "전력")):
            return None

        matches: list[tuple[int, int, str]] = []
        for alias, team_code in TEAM_MAPPING.items():
            alias_lower = alias.lower()
            start = query_lower.find(alias_lower)
            if start < 0:
                continue
            matches.append((start, -len(alias_lower), team_code))

        ordered_codes: list[str] = []
        for _start, _neg_len, team_code in sorted(matches):
            if team_code not in ordered_codes:
                ordered_codes.append(team_code)
            if len(ordered_codes) >= 2:
                return ordered_codes[0], ordered_codes[1]
        return None

    def _is_team_metric_query(
        self,
        query_lower: str,
        team_name: Optional[str],
        player_name: Optional[str],
    ) -> bool:
        del player_name
        if not team_name:
            return False
        if self._is_regulation_query(query_lower):
            return False
        if any(token in query_lower for token in ["팀 내", "팀내"]):
            return False
        if any(
            token in query_lower
            for token in [
                "1위",
                "2위",
                "3위",
                "상위",
                "리더",
                "누가",
                "누구",
                "최고",
                "제일",
                "가장",
            ]
        ):
            return False

        team_context_tokens = ["팀", "구단"]
        team_metric_tokens = [
            "타율",
            "ops",
            "평균자책",
            "평균 자책",
            "평균자책점",
            "방어율",
            "era",
            "홈런",
            "타점",
            "투수진",
            "마운드",
        ]
        has_team_context = bool(team_name) or any(
            token in query_lower for token in team_context_tokens
        )
        return has_team_context and any(
            token in query_lower for token in team_metric_tokens
        )

    def _is_team_analysis_query(
        self,
        query_lower: str,
        team_name: Optional[str],
        extracted_date: Optional[str],
    ) -> bool:
        if not self._fast_path_enabled or self._fast_path_scope != "team":
            return False
        if not team_name:
            return False
        if extracted_date:
            return False
        if self._contains_date_expression(query_lower):
            return False
        if self._is_regulation_query(query_lower):
            return False
        if any(
            keyword in query_lower
            for keyword in ["언제", "날짜", "몇 시", "몇시", "예매", "중계"]
        ):
            return False
        team_analysis_keywords = [
            "분석",
            "요약",
            "장단점",
            "리스크",
            "흐름",
            "추이",
            "전력",
            "강점",
            "약점",
            "진단",
            "시즌",
            "폼",
            "페이스",
            "가을야구",
            "플레이오프",
            "플옵",
            "상태",
            "패턴",
            "꼬이",
            "흔들",
            "침묵",
            "터질",
            "실책",
            "승패",
            "갈아",
            "퍼진",
            "타선",
            "득점",
            "선발",
            "선발진",
            "불펜",
            "수비",
            "상대 전적",
            "상대전적",
            "5경기",
            "10경기",
            "필승조",
            "투수진",
            "마운드",
            "살아난",
            "식은",
            "올라오는",
            "내려가는",
            "믿고",
        ]
        if any(keyword in query_lower for keyword in team_analysis_keywords):
            return True
        if any(
            phrase in query_lower
            for phrase in [
                "어때",
                "가능성",
                "괜찮아",
                "문제",
                "보이니",
                "냉정",
                "현실적으로",
            ]
        ):
            return True
        return any(marker in query_lower for marker in ["최근", "요즘", "폼"]) and any(
            marker in query_lower
            for marker in [
                "득점",
                "타선",
                "선발",
                "선발진",
                "불펜",
                "수비",
                "상대 전적",
                "상대전적",
            ]
        )

    def _is_regulation_query(self, query_lower: str) -> bool:
        return any(
            keyword in query_lower
            for keyword in [
                "규정",
                "규칙",
                "제도",
                "판정",
                "스트라이크존",
                "fa",
                "보상선수",
                "보상 선수",
                "등록일수",
                "선수 등록",
                "드래프트",
                "엔트리",
                "로스터",
                "외국인 선수",
                "외국인선수",
                "부상자",
                "il",
                "육성선수",
                "육성 선수",
                "군보류",
                "임의해지",
                "특수 신분",
            ]
        )

    def _is_runner_up_query(self, query_lower: str) -> bool:
        compact = query_lower.replace(" ", "")
        explicit_runner_up = any(
            keyword in query_lower
            for keyword in [
                "준우승",
                "코시 준우승",
                "한국시리즈 준우승",
                "한국시리즈 2등",
            ]
        )
        series_opponent = ("한국시리즈" in compact or "코시" in compact) and (
            "상대" in compact or "상대팀" in compact
        )
        return explicit_runner_up or series_opponent

    def _is_champion_query(self, query_lower: str) -> bool:
        champion_keywords = [
            "우승팀",
            "챔피언",
            "한국시리즈 우승",
            "코시 우승",
            "우승한 팀",
        ]
        champion_future_keywords = ["가능성", "할까", "할 수", "예상", "예측", "후보"]
        return any(keyword in query_lower for keyword in champion_keywords) and not any(
            keyword in query_lower for keyword in champion_future_keywords
        )

    def _is_vague_followup_query(self, query_lower: str) -> bool:
        normalized = re.sub(r"\s+", "", query_lower.strip())
        return normalized in {
            "그냥답해줘",
            "계속",
            "이어서",
            "한줄로",
            "짧게",
            "결론만",
        }

    def _find_previous_user_question(
        self,
        context: Optional[dict[str, Any]],
        current_query: str,
    ) -> Optional[str]:
        if not isinstance(context, dict):
            return None

        messages = context.get("history")
        if not isinstance(messages, list):
            messages = context.get("messages")
        if not isinstance(messages, list):
            return None

        current_normalized = current_query.strip()
        for item in reversed(messages):
            if not isinstance(item, dict):
                continue
            role = item.get("role") or item.get("sender")
            content = item.get("content") or item.get("text")
            if role != "user" or not isinstance(content, str):
                continue
            normalized = content.strip()
            if not normalized or normalized == current_normalized:
                continue
            if self._is_vague_followup_query(normalized.lower()):
                continue
            return normalized
        return None

    def _is_ambiguous_superlative_query(self, query_lower: str) -> bool:
        if self._resolve_subject_type(query_lower) is None:
            return False
        if self._resolve_leaderboard_spec(query_lower):
            return False
        return any(
            token in query_lower
            for token in ["최고", "제일", "가장", "누가", "누구야", "잘한"]
        )

    def _is_box_score_query(self, query_lower: str) -> bool:
        return any(
            keyword in query_lower
            for keyword in [
                "박스스코어",
                "box score",
                "이닝별",
                "이닝별 득점",
                "몇 점",
                "7회",
                "8회",
                "9회",
                "연장",
            ]
        )

    def _is_game_flow_narrative_query(self, query_lower: str) -> bool:
        return any(
            keyword in query_lower
            for keyword in [
                "경기 흐름",
                "흐름 요약",
                "승부처",
                "언제 갈렸어",
                "언제 갈렸",
                "역전",
                "동점 흐름",
                "초중후반 득점",
                "득점 양상",
            ]
        )

    def _is_team_rank_query(self, query_lower: str) -> bool:
        return any(
            keyword in query_lower
            for keyword in ["순위", "몇 위", "몇위", "승률", "승패"]
        )

    def _is_team_last_game_query(self, query_lower: str) -> bool:
        return any(
            keyword in query_lower
            for keyword in ["마지막 경기", "최근 경기 언제", "최종전"]
        )

    def _is_player_comparison_query(self, query_lower: str) -> bool:
        if any(
            keyword in query_lower
            for keyword in ["승부", "이길까", "맞대결", "대결", "상대전적"]
        ):
            return False
        return any(
            keyword in query_lower
            for keyword in [
                "비교",
                "차이",
                "우위",
                "누가 더",
                "더 낫",
                "더 잘",
                "vs",
            ]
        )

    def _is_player_lookup_query(self, query_lower: str) -> bool:
        return any(
            keyword in query_lower
            for keyword in [
                "성적",
                "기록",
                "타율",
                "ops",
                "홈런",
                "타점",
                "평균자책",
                "평균 자책",
                "평균자책점",
                "방어율",
                "era",
                "whip",
                "세이브",
                "홀드",
                "탈삼진",
                "다승",
                "war",
                "강점",
                "약점",
                "핵심",
                "데이터",
                "비교",
            ]
        )
