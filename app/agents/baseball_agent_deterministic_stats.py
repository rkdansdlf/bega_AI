"""Structured and chat stats/leaderboard answer mixin extracted from `baseball_agent_deterministic_answers.py`."""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional

from ..core.entity_extractor import extract_entities_from_query
from ..tools.team_display import replace_team_codes
from .tool_caller import ToolResult

logger = logging.getLogger("app.agents.baseball_agent")


def _det_module():
    from . import baseball_agent_deterministic_answers as _det

    return _det


class BaseballAgentDeterministicStatsMixin:
    def _build_award_answer(self, data: Dict[str, Any]) -> Optional[str]:
        awards = data.get("awards")
        if not isinstance(awards, list) or not awards:
            return None

        year = self._format_deterministic_metric(data.get("year"))
        requested_type = data.get("award_type")
        top_entries = awards[:5]
        rows = []
        for award in top_entries:
            rows.append(
                "| "
                + f"{self._display_award_type(award.get('award_type'))} | "
                + f"{self._format_deterministic_metric(award.get('player_name'))} | "
                + f"{self._format_deterministic_metric(award.get('team_name') or '-')} | "
                + f"{self._format_deterministic_metric(award.get('position') or '-')} |"
            )

        if requested_type and requested_type != "any" and len(awards) == 1:
            winner = awards[0]
            team_text = f" ({winner['team_name']})" if winner.get("team_name") else ""
            summary = (
                f"{year}년 KBO {self._display_award_type(requested_type)} 수상자는 "
                f"{winner['player_name']}{team_text}입니다."
            )
            detail_lines = [
                f"- 조회된 수상 유형은 {self._display_award_type(requested_type)}입니다.",
                f"- 포지션 표기는 {self._format_deterministic_metric(winner.get('position'))}입니다.",
            ]
        else:
            lead = awards[0]
            summary = (
                f"{year}년 KBO 수상 기록은 {len(awards)}건 확인됐고, "
                f"대표적으로 {self._display_award_type(lead.get('award_type'))}는 "
                f"{self._format_deterministic_metric(lead.get('player_name'))}입니다."
            )
            detail_lines = [
                f"- 요청 연도는 {year}년입니다.",
                f"- 표에는 상위 {len(top_entries)}건만 요약했습니다.",
            ]

        return (
            "## 요약\n"
            f"{summary}\n\n"
            "## 상세 내역\n"
            f"{chr(10).join(detail_lines)}\n\n"
            "## 핵심 지표\n"
            "| 수상 | 선수 | 팀 | 포지션 |\n"
            "| --- | --- | --- | --- |\n"
            f"{chr(10).join(rows)}\n\n"
            "## 인사이트\n"
            "- 수상 질문은 시즌 연도와 상 이름이 함께 들어가면 가장 안정적으로 확인됩니다.\n"
            "- 동일 시즌의 다른 타이틀 홀더가 궁금하면 같은 연도로 바로 이어서 조회하면 됩니다.\n"
            "출처: DB 조회 결과"
        )

    def _build_player_stats_answer(self, data: Dict[str, Any]) -> Optional[str]:
        batting = (
            data.get("batting_stats")
            if isinstance(data.get("batting_stats"), dict)
            else None
        )
        pitching = (
            data.get("pitching_stats")
            if isinstance(data.get("pitching_stats"), dict)
            else None
        )
        if not batting and not pitching:
            return None

        player_name = (
            (batting or {}).get("player_name")
            or (pitching or {}).get("player_name")
            or data.get("player_name")
        )
        season_label = (
            "통산" if data.get("career") else f"{data.get('year', '해당')}시즌"
        )
        rows: List[str] = []
        detail_lines: List[str] = []

        if batting:
            avg_key = "career_avg" if data.get("career") else "avg"
            ops_key = "career_ops" if data.get("career") else "ops"
            hr_key = "total_home_runs" if data.get("career") else "home_runs"
            rbi_key = "total_rbi" if data.get("career") else "rbi"
            rows.extend(
                [
                    f"| 타격 타율 | {self._format_deterministic_metric(batting.get(avg_key))} | {season_label} 타격 지표 |",
                    f"| 타격 OPS | {self._format_deterministic_metric(batting.get(ops_key))} | 장타력/출루 생산성 |",
                    f"| 홈런 | {self._format_deterministic_metric(batting.get(hr_key))} | 장타 생산 |",
                    f"| 타점 | {self._format_deterministic_metric(batting.get(rbi_key))} | 득점 기여 |",
                ]
            )
            detail_lines.append(
                f"- 타격 데이터 기준 팀은 {self._format_deterministic_metric(batting.get('team_name'))}이고, 기준 구간은 {season_label}입니다."
            )

        if pitching:
            era_key = "career_era" if data.get("career") else "era"
            whip_key = "career_whip" if data.get("career") else "whip"
            win_key = "total_wins" if data.get("career") else "wins"
            so_key = "total_strikeouts" if data.get("career") else "strikeouts"
            rows.extend(
                [
                    f"| 투구 ERA | {self._format_deterministic_metric(pitching.get(era_key))} | 실점 억제력 |",
                    f"| 투구 WHIP | {self._format_deterministic_metric(pitching.get(whip_key))} | 주자 허용 지표 |",
                    f"| 승수 | {self._format_deterministic_metric(pitching.get(win_key))} | 승리 기여 |",
                    f"| 삼진 | {self._format_deterministic_metric(pitching.get(so_key))} | 탈삼진 생산 |",
                ]
            )
            detail_lines.append(
                f"- 투구 데이터 기준 팀은 {self._format_deterministic_metric(pitching.get('team_name'))}이고, 기준 구간은 {season_label}입니다."
            )

        rows = rows[:4]
        detail_lines = detail_lines[:2]
        summary = (
            f"{player_name}의 {season_label} 기록은 DB 기준으로 바로 확인 가능합니다."
        )
        if batting and not pitching:
            summary = (
                f"{player_name}의 {season_label} 타격 기록은 "
                f"타율 {self._format_deterministic_metric(batting.get('career_avg' if data.get('career') else 'avg'))}, "
                f"OPS {self._format_deterministic_metric(batting.get('career_ops' if data.get('career') else 'ops'))} 수준입니다."
            )
        elif pitching and not batting:
            summary = (
                f"{player_name}의 {season_label} 투구 기록은 "
                f"ERA {self._format_deterministic_metric(pitching.get('career_era' if data.get('career') else 'era'))}, "
                f"WHIP {self._format_deterministic_metric(pitching.get('career_whip' if data.get('career') else 'whip'))} 기준으로 확인됩니다."
            )

        return (
            "## 요약\n"
            f"{summary}\n\n"
            "## 상세 내역\n"
            f"{chr(10).join(detail_lines) if detail_lines else '- 타격/투구 중 조회 가능한 기록만 반영했습니다.'}\n\n"
            "## 핵심 지표\n"
            "| 항목 | 값 | 해석 |\n"
            "| --- | --- | --- |\n"
            f"{chr(10).join(rows)}\n\n"
            "## 인사이트\n"
            f"- 이 답변은 {season_label} 공식 DB 집계만 사용했습니다.\n"
            "- 타격과 투구가 함께 잡힌 경우, 포지션별 역할 차이는 표 수치로 분리해 보는 편이 정확합니다.\n"
            "출처: DB 조회 결과"
        )

    def _build_leaderboard_answer(self, data: Dict[str, Any]) -> Optional[str]:
        leaderboard = data.get("leaderboard")
        if not isinstance(leaderboard, list) or not leaderboard:
            return None

        is_team_home_win_rate = any(
            isinstance(entry, dict)
            and isinstance(entry.get("details"), dict)
            and entry["details"].get("type") == "team_home_win_rate"
            for entry in leaderboard
        )
        if is_team_home_win_rate:
            top_entries = leaderboard[:3]
            leader = top_entries[0]
            leader_name = leader.get("team_name") or "1위 팀"
            leader_value = self._format_deterministic_metric(leader.get("stat_value"))
            rows = []
            for idx, entry in enumerate(top_entries, start=1):
                details = entry.get("details")
                details = details if isinstance(details, dict) else {}
                rows.append(
                    "| "
                    + f"{idx}위 | "
                    + f"{self._format_deterministic_metric(entry.get('team_name'))} | "
                    + f"{self._format_deterministic_metric(entry.get('stat_value'))} | "
                    + f"{self._format_deterministic_metric(details.get('games'))} | "
                    + f"{self._format_deterministic_metric(details.get('wins'))} |"
                )

            year = self._format_deterministic_metric(data.get("year"))
            team_count = self._format_deterministic_metric(
                data.get("total_qualified_players")
            )
            team_filter = data.get("team_filter")
            detail_lines = [
                f"- 조회 지표는 {year}년 정규시즌 팀 홈 승률 기준입니다.",
                f"- 표에는 상위 {len(top_entries)}개 팀을 요약했고, 전체 대상 팀은 {team_count}개 팀입니다.",
            ]
            if team_filter:
                detail_lines[1] = (
                    f"- 팀 필터는 {team_filter}로 적용됐고, 조회 대상은 {team_count}개 팀입니다."
                )

            return (
                "## 요약\n"
                f"{year}년 정규시즌 팀 홈 승률 리더보드 상단은 "
                f"{leader_name}({leader_value})가 잡힙니다.\n\n"
                "## 상세 내역\n"
                f"{chr(10).join(detail_lines)}\n\n"
                "## 핵심 지표\n"
                "| 순위 | 팀 | 홈 승률 | 홈 경기 | 홈 승리 |\n"
                "| --- | --- | --- | --- | --- |\n"
                f"{chr(10).join(rows)}\n\n"
                "## 인사이트\n"
                "- 홈 승률 계산에서 무승부는 승패 결정 경기의 분모에서 제외됩니다.\n"
                "- 홈 경기 수와 홈 승리 수를 함께 표시해 승률의 표본 규모를 확인할 수 있습니다.\n"
                "출처: DB 조회 결과"
            )

        stat_name = self._format_deterministic_metric(data.get("stat_name"))
        year = self._format_deterministic_metric(data.get("year"))
        position = self._format_deterministic_metric(data.get("position"))
        team_filter = data.get("team_filter")
        top_entries = leaderboard[:3]
        leader = top_entries[0]
        leader_name = leader.get("player_name") or leader.get("team_name") or "1위"
        leader_value = self._format_deterministic_metric(leader.get("stat_value"))
        rows = []
        for idx, entry in enumerate(top_entries, start=1):
            rows.append(
                "| "
                + f"{idx}위 | "
                + f"{self._format_deterministic_metric(entry.get('player_name') or entry.get('team_name'))} | "
                + f"{self._format_deterministic_metric(entry.get('team_name'))} | "
                + f"{self._format_deterministic_metric(entry.get('stat_value'))} |"
            )

        detail_lines = [
            f"- 조회 지표는 {year}년 {position} {stat_name} 기준입니다.",
            f"- 표에는 상위 {len(top_entries)}명만 요약했고, 전체 적격 인원은 {self._format_deterministic_metric(data.get('total_qualified_players'))}명입니다.",
        ]
        if team_filter:
            detail_lines[1] = (
                f"- 팀 필터는 {team_filter}로 적용됐고, 적격 인원은 {self._format_deterministic_metric(data.get('total_qualified_players'))}명입니다."
            )

        return (
            "## 요약\n"
            f"{year}년 {stat_name} 리더보드 상단은 {leader_name}({leader_value})가 잡힙니다.\n\n"
            "## 상세 내역\n"
            f"{chr(10).join(detail_lines)}\n\n"
            "## 핵심 지표\n"
            "| 순위 | 선수/팀 | 소속 | 수치 |\n"
            "| --- | --- | --- | --- |\n"
            f"{chr(10).join(rows)}\n\n"
            "## 인사이트\n"
            f"- {stat_name}처럼 순위형 질문은 상단 3명만 봐도 리그 흐름을 빠르게 읽을 수 있습니다.\n"
            f"- {leader_name}가 선두인 만큼, 비교 질문이면 바로 아래 경쟁자와 격차를 추가 조회하는 방식이 좋습니다.\n"
            "출처: DB 조회 결과"
        )

    def _build_regulation_answer(self, data: Dict[str, Any]) -> Optional[str]:
        """
        KBO 규정 관련 답변을 생성합니다.

        에이전트 외부의 RAG 파이프라인이 검색 결과를 바탕으로 답변할 수 있도록 None을 반환합니다.
        """
        return None

    def _build_games_by_date_answer(self, data: Dict[str, Any]) -> Optional[str]:
        games = data.get("games")
        if not isinstance(games, list):
            return None

        date = self._format_deterministic_metric(data.get("date"))
        if date == "확인 불가":
            return None

        team_filter = self._format_team_display_name(data.get("team_filter"))
        if not games:
            detail_lines = [f"- 조회 날짜는 {date}입니다."]
            if team_filter != "확인 불가":
                detail_lines.append(f"- 팀 필터는 {team_filter} 기준으로 적용됐습니다.")
                summary_line = (
                    f"{date} 일정 중 {team_filter} 기준으로 잡힌 경기는 없습니다."
                )
            else:
                summary_line = f"{date}에는 DB 기준으로 잡힌 KBO 경기가 없습니다."
            detail_lines.append("- 확인된 경기 수는 0경기입니다.")

            return (
                "## 요약\n"
                f"{summary_line}\n\n"
                "## 상세 내역\n"
                f"{chr(10).join(detail_lines)}\n\n"
                "## 핵심 지표\n"
                "| 항목 | 값 |\n"
                "| --- | --- |\n"
                f"| 조회 날짜 | {date} |\n"
                f"| 팀 필터 | {team_filter} |\n"
                "| 확인된 경기 수 | 0 |\n\n"
                "## 인사이트\n"
                "- 해당 날짜에는 편성된 경기가 없는 날일 수 있습니다.\n"
                "- 특정 팀 일정이 필요하면 다른 날짜나 팀명을 같이 지정해 다시 조회하면 됩니다.\n"
                "출처: DB 조회 결과"
            )

        rows = []
        completed_count = 0
        for game in games[:4]:
            status = self._format_deterministic_metric(game.get("game_status"))
            home_score = self._format_deterministic_metric(game.get("home_score"))
            away_score = self._format_deterministic_metric(game.get("away_score"))
            if status == "COMPLETED":
                completed_count += 1
            score_text = (
                f"{away_score}-{home_score}"
                if game.get("home_score") is not None
                and game.get("away_score") is not None
                else "-"
            )
            rows.append(
                "| "
                + f"{self._format_team_display_name(game.get('away_team'))} @ {self._format_team_display_name(game.get('home_team'))} | "
                + f"{score_text} | "
                + f"{status} | "
                + f"{self._format_deterministic_metric(game.get('stadium'))} |"
            )

        detail_lines = [f"- 조회 날짜는 {date}입니다."]
        if team_filter != "확인 불가":
            detail_lines.append(f"- 팀 필터는 {team_filter} 기준으로 적용됐습니다.")
        detail_lines.append(
            f"- 확인된 경기 수는 {len(games)}경기이며, 종료 상태로 잡힌 경기는 {completed_count}경기입니다."
        )

        return (
            "## 요약\n"
            f"{date} 경기 일정/결과는 DB 기준으로 {len(games)}경기 확인됩니다.\n\n"
            "## 상세 내역\n"
            f"{chr(10).join(detail_lines)}\n\n"
            "## 핵심 지표\n"
            "| 경기 | 스코어 | 상태 | 구장 |\n"
            "| --- | --- | --- | --- |\n"
            f"{chr(10).join(rows)}\n\n"
            "## 인사이트\n"
            "- 날짜별 질의는 경기 수와 종료 여부를 먼저 보면 일정 확인과 결과 확인을 한 번에 처리할 수 있습니다.\n"
            "- 특정 팀 흐름이 목적이면 같은 날짜 기준으로 상대팀과 스코어를 이어서 비교하는 게 효율적입니다.\n"
            "출처: DB 조회 결과"
        )

    def _build_team_last_game_date_answer(self, data: Dict[str, Any]) -> Optional[str]:
        if not data.get("last_game_date"):
            return None

        team_name = self._format_team_display_name(data.get("team_name"))
        year = self._format_deterministic_metric(data.get("year"))
        last_game_date = self._format_deterministic_metric(data.get("last_game_date"))

        return (
            "## 요약\n"
            f"{team_name}의 {year}년 마지막 경기 날짜는 {last_game_date}로 확인됩니다.\n\n"
            "## 상세 내역\n"
            f"- 조회 대상 팀은 {team_name}입니다.\n"
            f"- 시즌 기준 연도는 {year}년입니다.\n\n"
            "## 핵심 지표\n"
            "| 항목 | 값 | 비고 |\n"
            "| --- | --- | --- |\n"
            f"| 팀 | {team_name} | 조회 대상 |\n"
            f"| 시즌 | {year} | 기준 연도 |\n"
            f"| 마지막 경기 날짜 | {last_game_date} | 완료 경기 기준 |\n\n"
            "## 인사이트\n"
            "- 마지막 경기 날짜는 시즌 종료 시점 확인이나 포스트시즌 연결 질문의 기준점으로 쓰기 좋습니다.\n"
            "- 상대팀이나 경기 결과까지 필요하면 같은 날짜로 상세 경기 조회를 이어서 붙이면 됩니다.\n"
            "출처: DB 조회 결과"
        )

    def _build_player_stats_chat_answer(self, data: Dict[str, Any]) -> Optional[str]:
        player_name = self._format_deterministic_metric(data.get("player_name"))
        if player_name == "확인 불가":
            return None

        year = self._format_deterministic_metric(data.get("year"))
        team_name = data.get("team_name")
        batting_stats = data.get("batting_stats") or {}
        pitching_stats = data.get("pitching_stats") or {}

        intro = f"{player_name} 기록은 현재 이렇게 보입니다."
        if team_name and year != "확인 불가":
            intro = f"{year}년 {team_name} {player_name} 기록은 현재 이렇게 보입니다."
        elif year != "확인 불가":
            intro = f"{year}년 {player_name} 기록은 현재 이렇게 보입니다."

        lines = [intro]

        if batting_stats:
            batting_bits = []
            avg = self._pick_metric_value(batting_stats, ["avg", "batting_avg"])
            ops = self._pick_metric_value(batting_stats, ["ops"])
            home_runs = self._pick_metric_value(
                batting_stats, ["home_runs", "hr", "homeruns"]
            )
            rbi = self._pick_metric_value(batting_stats, ["rbi", "runs_batted_in"])
            if avg is not None:
                batting_bits.append(f"타율 {avg}")
            if ops is not None:
                batting_bits.append(f"OPS {ops}")
            if home_runs is not None:
                batting_bits.append(f"홈런 {home_runs}")
            if rbi is not None:
                batting_bits.append(f"타점 {rbi}")
            if batting_bits:
                lines.append(
                    f"타격 쪽에서는 {', '.join(batting_bits[:4])} 정도가 바로 눈에 들어옵니다."
                )

        if pitching_stats:
            pitching_bits = []
            era = self._pick_metric_value(pitching_stats, ["era"])
            whip = self._pick_metric_value(pitching_stats, ["whip"])
            wins = self._pick_metric_value(pitching_stats, ["wins", "win"])
            saves = self._pick_metric_value(pitching_stats, ["saves", "save"])
            holds = self._pick_metric_value(pitching_stats, ["holds", "hold"])
            strikeouts = self._pick_metric_value(
                pitching_stats, ["strikeouts", "so", "k"]
            )
            if era is not None:
                pitching_bits.append(f"평균자책 {era}")
            if whip is not None:
                pitching_bits.append(f"WHIP {whip}")
            if wins is not None:
                pitching_bits.append(f"{wins}승")
            if saves is not None:
                pitching_bits.append(f"{saves}세이브")
            if holds is not None:
                pitching_bits.append(f"{holds}홀드")
            if strikeouts is not None:
                pitching_bits.append(f"탈삼진 {strikeouts}")
            if pitching_bits:
                lines.append(
                    f"투수 기록으로 보면 {', '.join(pitching_bits[:4])} 정도로 정리됩니다."
                )

        if len(lines) == 1:
            lines.append(
                "지금 붙은 기록에서는 세부 지표가 충분히 안 잡혀서 시즌과 지표를 같이 물어보면 더 정확하게 볼 수 있습니다."
            )

        return "\n\n".join(lines[:3])

    def _extract_leaderboard_value(self, entry: Dict[str, Any], stat_name: str) -> Any:
        stat_key = str(stat_name or "").lower()
        candidate_keys = [
            "value",
            "stat_value",
            "metric_value",
            stat_key,
            stat_key.replace(" ", "_"),
            "avg",
            "ops",
            "obp",
            "slg",
            "era",
            "home_runs",
            "hits",
            "runs",
            "rbi",
            "stolen_bases",
            "caught_stealing",
            "sb_success_rate",
            "saves",
            "holds",
            "strikeouts",
            "wins",
            "whip",
            "innings_pitched",
            "complete_games",
            "shutouts",
            "avg_against",
            "gdp",
        ]
        for key in candidate_keys:
            if key in entry and entry.get(key) is not None:
                return entry.get(key)
        return "확인 불가"

    def _build_leaderboard_chat_answer(
        self, query: str, data: Dict[str, Any]
    ) -> Optional[str]:
        leaderboard = data.get("leaderboard") or data.get("leaders") or []
        if not leaderboard:
            return None

        quality_issue = _det_module()._leaderboard_data_quality_issue(data)
        if quality_issue:
            season = self._format_deterministic_metric(data.get("year"))
            season_label = f"{season}년" if season != "확인 불가" else "해당 시즌"
            return (
                f"{season_label} 기록 데이터에 확인이 필요합니다. {quality_issue}. "
                "집계가 완전하지 않을 수 있어 순위를 확정할 수 없습니다. "
                "원본 데이터를 점검한 뒤 다시 확인해 주세요."
            )

        decision = self._resolve_chat_intent(query, extract_entities_from_query(query))
        registry_answer = self.chat_renderer_registry.render_leaderboard(
            query, data, decision
        )
        if registry_answer:
            return registry_answer

        year = self._format_deterministic_metric(data.get("year"))
        raw_stat_name = self._format_deterministic_metric(data.get("stat_name"))
        position = str(data.get("position") or "").lower()
        stat_key = re.sub(r"[^a-z0-9가-힣_]+", "", str(raw_stat_name).lower())
        stat_name_map = {
            "era": "평균자책점(ERA)",
            "avg": "타율",
            "battingavg": "타율",
            "ops": "OPS",
            "obp": "출루율",
            "slg": "장타율",
            "hr": "홈런",
            "homeruns": "홈런",
            "home_runs": "홈런",
            "hits": "안타",
            "안타": "안타",
            "runs": "득점",
            "rbi": "타점",
            "stolen_bases": "도루",
            "sb_success_rate": "도루 성공률",
            "wins": "다승",
            "win": "다승",
            "whip": "WHIP",
            "saves": "세이브",
            "save": "세이브",
            "holds": "홀드",
            "hold": "홀드",
            "strikeouts": "탈삼진",
            "so": "탈삼진",
            "innings_pitched": "이닝",
            "innings": "이닝",
            "complete_games": "완투",
            "shutouts": "완봉",
            "avg_against": "피안타율",
            "gdp": "병살타",
            "war": "WAR",
        }
        stat_name = stat_name_map.get(stat_key, raw_stat_name)
        if stat_key == "strikeouts" and position == "batting":
            stat_name = "삼진"
        season_label = f"{year}년" if year != "확인 불가" else "해당 시즌"
        query_lower = query.lower()

        def _player_label(entry: Dict[str, Any]) -> str:
            player_name = self._format_deterministic_metric(
                entry.get("player_name") or entry.get("name")
            )
            team_name = self._format_deterministic_metric(
                entry.get("team_name") or entry.get("team")
            )
            if team_name != "확인 불가":
                return f"{player_name}({team_name})"
            return player_name

        top_entry = leaderboard[0]
        top_player = _player_label(top_entry)
        top_value = self._format_deterministic_metric(
            self._extract_leaderboard_value(top_entry, raw_stat_name)
        )

        asks_superlative = any(
            token in query_lower
            for token in ["최고", "제일", "가장", "누가", "누구야", "잘한"]
        )
        role_label = "선수"
        if "투수" in query_lower:
            role_label = "투수"
        elif "타자" in query_lower:
            role_label = "타자"

        if asks_superlative:
            return (
                f"{season_label} 최고 {role_label}를 한 명만 꼽자면, 지금 조회된 기록에선 "
                f"{stat_name} 기준 1위인 {top_player}입니다.\n\n"
                f"현재 확인된 수치는 {stat_name} {top_value}이고, 지금 답변은 이 지표 하나를 기준으로 잡은 결과입니다.\n\n"
                "다만 '최고'라는 말은 기준에 따라 달라집니다. 원하면 "
                f"{stat_name} 기준, WAR 기준, 팬 체감 기준으로 나눠서 다시 정리해드릴게요."
            )

        intro = f"{season_label} {stat_name} 기준으로 보면 상위권은 이렇게 보입니다."
        lines = [intro]

        for index, entry in enumerate(leaderboard[:3], start=1):
            player_name = _player_label(entry)
            stat_value = self._format_deterministic_metric(
                self._extract_leaderboard_value(entry, raw_stat_name)
            )
            lines.append(
                f"{index}위는 {player_name}이고, {stat_name}은 {stat_value}입니다."
            )

        return "\n\n".join(lines[:4])

    def _build_team_rank_answer(self, data: Dict[str, Any]) -> Optional[str]:
        team_name = self._format_team_display_name(data.get("team_name"))
        year = self._format_deterministic_metric(data.get("year"))
        team_rank = data.get("team_rank") or data.get("season_rank")
        if team_name == "확인 불가" or year == "확인 불가" or not team_rank:
            return None

        wins = self._format_deterministic_metric(data.get("wins"))
        losses = self._format_deterministic_metric(data.get("losses"))
        draws = self._format_deterministic_metric(data.get("draws"))

        return (
            "## 요약\n"
            f"{year}년 정규시즌 {team_rank}위 팀은 {team_name}입니다.\n\n"
            "## 상세 내역\n"
            f"- 시즌 연도는 {year}년입니다.\n"
            f"- 최종 순위는 {team_rank}위입니다.\n\n"
            "## 핵심 지표\n"
            "| 항목 | 값 |\n"
            "| --- | --- |\n"
            f"| 팀 | {team_name} |\n"
            f"| 순위 | {team_rank}위 |\n"
            f"| 승리 | {wins} |\n"
            f"| 패배 | {losses} |\n"
            f"| 무승부 | {draws} |\n\n"
            "## 인사이트\n"
            "- 정규시즌 순위는 포스트시즌 진출 경로와 홈 어드밴티지 해석의 기준이 됩니다.\n"
            "- 같은 시즌 다른 순위 팀도 이어서 조회하면 경쟁 구도를 바로 비교할 수 있습니다.\n"
            "출처: DB 조회 결과"
        )
