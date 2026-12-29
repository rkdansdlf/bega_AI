"""Team, schedule, game, and award chat-answer mixin extracted from `baseball_agent_deterministic_answers.py`."""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional

from ..tools.team_display import replace_team_codes

logger = logging.getLogger("app.agents.baseball_agent")


class BaseballAgentDeterministicChatTeamsMixin:
    def _build_schedule_range_chat_answer(self, data: Dict[str, Any]) -> Optional[str]:
        games = data.get("games") or []
        start_date = self._format_deterministic_metric(data.get("start_date"))
        end_date = self._format_deterministic_metric(data.get("end_date"))
        if start_date == "확인 불가" or end_date == "확인 불가":
            return None

        team_filter = self._format_team_display_name(data.get("team_filter"))
        if not games:
            if team_filter != "확인 불가":
                return (
                    f"{start_date}부터 {end_date}까지 {team_filter} 기준으로 잡힌 경기는 없습니다.\n\n"
                    "DB 기준으로는 해당 기간에 그 팀 일정이 편성되지 않은 상태입니다."
                )
            return (
                f"{start_date}부터 {end_date}까지 DB에 잡힌 KBO 경기는 없습니다.\n\n"
                "현재 일정 자료상 해당 기간에는 편성된 경기가 없는 상태입니다."
            )

        truncated = bool(data.get("truncated"))
        count_summary = (
            f"최대 {len(games)}건까지만 반환됐고, 추가 일정이 있어 "
            "전체 건수는 확인되지 않습니다."
            if truncated
            else f"총 {len(games)}경기 잡혀 있습니다."
        )
        intro = (
            f"{start_date}부터 {end_date}까지 DB 기준으로 KBO 경기는 "
            f"{count_summary}"
        )
        if team_filter != "확인 불가":
            intro = (
                f"{start_date}부터 {end_date}까지 {team_filter} 일정은 "
                f"{count_summary}"
            )

        lines = [intro]
        for game in games[:5]:
            game_date = self._format_deterministic_metric(game.get("game_date"))
            away_team = self._format_team_display_name(game.get("away_team"))
            home_team = self._format_team_display_name(game.get("home_team"))
            stadium = self._format_deterministic_metric(game.get("stadium"))
            status_value = game.get("status") or game.get("game_status")
            status = self._format_game_status_to_korean(
                status_value
            ) or self._format_deterministic_metric(status_value)
            home_score = game.get("home_score")
            away_score = game.get("away_score")
            if home_score is not None and away_score is not None:
                lines.append(
                    f"{game_date} {away_team} 대 {home_team}: {away_score}-{home_score}, {stadium}, {status}"
                )
            else:
                lines.append(
                    f"{game_date} {away_team} 대 {home_team}: {stadium}, {status}"
                )
        if len(games) > 5:
            if truncated:
                lines.append(
                    f"조회된 {len(games)}건 중 나머지 {len(games) - 5}건도 포함됐으며, "
                    "추가 일정은 결과 상한으로 생략됐습니다."
                )
            else:
                lines.append(
                    f"나머지 {len(games) - 5}경기도 같은 기간 일정에 포함돼 있습니다."
                )
        return "\n\n".join(lines)

    def _build_team_standings_chat_answer(self, data: Dict[str, Any]) -> Optional[str]:
        standings = data.get("standings") or []
        if not standings:
            return None

        year = self._format_deterministic_metric(data.get("year"))
        as_of_date = self._format_deterministic_metric(data.get("as_of_date"))
        prefix = f"{year}년 KBO 팀 순위표"
        if as_of_date != "확인 불가":
            prefix += f"는 {as_of_date} 기준"
        prefix += f"으로 {len(standings)}팀이 잡혀 있습니다."

        lines = [prefix]
        for row in standings[:10]:
            rank = self._format_deterministic_metric(row.get("rank"))
            team_name = self._format_team_display_name(row.get("team_name"))
            wins = self._format_deterministic_metric(row.get("wins"))
            losses = self._format_deterministic_metric(row.get("losses"))
            draws = self._format_deterministic_metric(row.get("draws"))
            win_pct = self._format_win_pct(row.get("win_pct"))
            games_behind = self._format_deterministic_metric(row.get("games_behind"))
            lines.append(
                f"{rank}위 {team_name}: {wins}승 {losses}패 {draws}무, 승률 {win_pct}, 승차 {games_behind}"
            )
        return "\n\n".join(lines)

    def _build_team_metric_leaderboard_chat_answer(
        self, data: Dict[str, Any]
    ) -> Optional[str]:
        rows = data.get("team_metric_leaderboard") or []
        if not rows:
            return None

        year = self._format_deterministic_metric(data.get("year"))
        metric_label = self._format_deterministic_metric(
            data.get("metric_label") or data.get("metric_name")
        )
        sort_order = str(data.get("sort_order") or "DESC").upper()
        direction = "높은 순" if sort_order == "DESC" else "낮은 순"
        lines = [
            f"{year}년 팀별 {metric_label}는 DB 기준으로 {direction} 상위권이 이렇게 잡힙니다."
        ]
        for index, row in enumerate(rows[:5], start=1):
            team_name = self._format_team_display_name(
                row.get("team_name") or row.get("team_code")
            )
            value = self._format_deterministic_metric(row.get("stat_value"))
            detail = row.get("details") or {}
            games = detail.get("games")
            games_text = (
                f", {self._format_deterministic_metric(games)}경기 기준"
                if games is not None
                else ""
            )
            lines.append(f"{index}위 {team_name}: {metric_label} {value}{games_text}")
        return "\n\n".join(lines[:6])

    def _build_team_comparison_chat_answer(self, data: Dict[str, Any]) -> Optional[str]:
        teams = data.get("teams") or []
        if len(teams) < 2:
            return None

        year = self._format_deterministic_metric(data.get("year"))
        lines = [f"{year}년 두 팀 비교는 DB 기준으로 이렇게 잡힙니다."]
        for row in teams[:2]:
            team_name = self._format_team_display_name(
                row.get("team_name") or row.get("team_code")
            )
            rank = self._format_deterministic_metric(row.get("rank"))
            wins = self._format_deterministic_metric(row.get("wins"))
            losses = self._format_deterministic_metric(row.get("losses"))
            draws = self._format_deterministic_metric(row.get("draws"))
            win_pct = self._format_win_pct(row.get("win_pct"))
            ops = self._format_deterministic_metric(row.get("ops"))
            era = self._format_deterministic_metric(row.get("era"))
            qs_rate = self._format_deterministic_metric(row.get("qs_rate"))
            bullpen_share = self._format_deterministic_metric(row.get("bullpen_share"))
            recent = row.get("recent") or {}
            recent_text = ""
            if recent:
                recent_wins = self._format_deterministic_metric(recent.get("wins"))
                recent_losses = self._format_deterministic_metric(recent.get("losses"))
                recent_draws = self._format_deterministic_metric(recent.get("draws"))
                recent_pct = self._format_win_pct(recent.get("win_pct"))
                recent_text = (
                    f", 최근 {self._format_deterministic_metric(recent.get('games'))}경기 "
                    f"{recent_wins}승 {recent_losses}패 {recent_draws}무"
                    f"(승률 {recent_pct})"
                )
            lines.append(
                f"{team_name}: {rank}위, {wins}승 {losses}패 {draws}무, 승률 {win_pct}, "
                f"OPS {ops}, 평균자책 {era}, QS 비율 {qs_rate}, 불펜 비중 {bullpen_share}{recent_text}"
            )
        return "\n\n".join(lines[:3])

    def _build_team_form_table_chat_answer(self, data: Dict[str, Any]) -> Optional[str]:
        rows = data.get("form_rows") or []
        if not rows:
            return None

        year = self._format_deterministic_metric(data.get("year"))
        form_type = str(data.get("form_type") or "recent")
        recent_limit = self._format_deterministic_metric(data.get("recent_limit"))
        as_of_date = self._format_deterministic_metric(data.get("as_of_date"))
        suffix = ""
        if as_of_date != "확인 불가":
            suffix = f" ({as_of_date} 기준)"

        if form_type == "home_away":
            lines = [
                f"{year}년 팀별 홈/원정 승률은 DB 기준으로 이렇게 잡힙니다{suffix}."
            ]
            for row in rows[:5]:
                team_name = self._format_team_display_name(
                    row.get("team_name") or row.get("team_code")
                )
                home_pct = self._format_win_pct(row.get("home_win_pct"))
                away_pct = self._format_win_pct(row.get("away_win_pct"))
                lines.append(f"{team_name}: 홈 승률 {home_pct}, 원정 승률 {away_pct}")
            return "\n\n".join(lines[:6])

        if form_type == "streak":
            lines = [
                f"{year}년 현재 연승/연패 흐름은 DB 기준으로 이렇게 잡힙니다{suffix}."
            ]
            for row in rows[:5]:
                team_name = self._format_team_display_name(
                    row.get("team_name") or row.get("team_code")
                )
                streak_type = row.get("streak_type")
                if streak_type == "win":
                    streak_label = "연승"
                elif streak_type == "loss":
                    streak_label = "연패"
                elif streak_type == "draw":
                    streak_label = "연속 무승부"
                else:
                    streak_label = "흐름 확인 불가"
                lines.append(
                    f"{team_name}: {self._format_deterministic_metric(row.get('streak_count'))}{streak_label}"
                )
            return "\n\n".join(lines[:6])

        lines = [
            f"{year}년 최근 {recent_limit}경기 성적은 DB 기준으로 이렇게 잡힙니다{suffix}."
        ]
        for row in rows[:5]:
            team_name = self._format_team_display_name(
                row.get("team_name") or row.get("team_code")
            )
            wins = self._format_deterministic_metric(row.get("wins"))
            losses = self._format_deterministic_metric(row.get("losses"))
            draws = self._format_deterministic_metric(row.get("draws"))
            win_pct = self._format_win_pct(row.get("win_pct"))
            lines.append(f"{team_name}: {wins}승 {losses}패 {draws}무, 승률 {win_pct}")
        return "\n\n".join(lines[:6])

    def _build_games_by_date_chat_answer(self, data: Dict[str, Any]) -> Optional[str]:
        games = data.get("games") or []
        date = self._format_deterministic_metric(data.get("date"))
        if date == "확인 불가":
            return None

        team_filter = self._format_team_display_name(data.get("team_filter"))
        if not games:
            if team_filter != "확인 불가":
                return (
                    f"{date} 일정 중 {team_filter} 기준으로 잡힌 경기는 없습니다.\n\n"
                    "DB 기준으로는 그 날짜에 해당 팀 경기가 편성되지 않은 상태입니다."
                )
            return (
                f"{date} 기준으로 DB에 잡힌 KBO 경기는 없습니다.\n\n"
                "현재 일정 자료상 그 날짜에는 편성된 경기가 없는 상태입니다."
            )

        intro = f"{date} 일정은 DB 기준으로 {len(games)}경기 잡혀 있습니다."
        if team_filter != "확인 불가":
            intro = f"{date} 일정 중 {team_filter} 기준으로 보면 {len(games)}경기 잡혀 있습니다."

        lines = [intro]
        for game in games[:2]:
            away_team = self._format_team_display_name(game.get("away_team"))
            home_team = self._format_team_display_name(game.get("home_team"))
            stadium = self._format_deterministic_metric(game.get("stadium"))
            status_value = game.get("status") or game.get("game_status")
            status = self._format_game_status_to_korean(
                status_value
            ) or self._format_deterministic_metric(status_value)
            raw_status = str(status_value or "").strip().upper()
            completed_status = raw_status == "COMPLETED" or status in {
                "완료",
                "종료",
                "경기 종료",
            }
            scheduled_status = raw_status in {"SCHEDULED", "PRE_GAME"} or status in {
                "예정",
                "경기 전",
            }
            live_status = raw_status in {"IN_PROGRESS", "LIVE"} or status in {
                "진행 중",
                "경기 중",
            }
            home_score = game.get("home_score")
            away_score = game.get("away_score")
            if home_score is not None and away_score is not None:
                if status == "확인 불가" or completed_status:
                    lines.append(
                        f"{away_team} 대 {home_team} 경기는 {stadium}에서 열렸고, 스코어는 {away_score}-{home_score}입니다."
                    )
                elif live_status:
                    lines.append(
                        f"{away_team} 대 {home_team} 경기는 {stadium}에서 진행 중이고, 현재 스코어는 {away_score}-{home_score}입니다."
                    )
                else:
                    lines.append(
                        f"{away_team} 대 {home_team} 경기는 {stadium}에서 열렸고, 스코어는 {away_score}-{home_score}입니다. 현재 상태는 {status}입니다."
                    )
            else:
                if status == "확인 불가" or scheduled_status:
                    lines.append(
                        f"{away_team} 대 {home_team} 경기는 {stadium}에서 열릴 예정입니다."
                    )
                elif live_status:
                    lines.append(
                        f"{away_team} 대 {home_team} 경기는 {stadium}에서 진행 중입니다."
                    )
                else:
                    lines.append(
                        f"{away_team} 대 {home_team} 경기는 {stadium}에서 열리는 일정으로 잡혀 있습니다."
                    )

        return "\n\n".join(lines[:3])

    def _build_team_last_game_date_chat_answer(
        self, data: Dict[str, Any]
    ) -> Optional[str]:
        last_game_date = data.get("last_game_date") or data.get("final_date")
        team_games = data.get("team_games")
        if (
            not last_game_date
            or not isinstance(team_games, list)
            or not team_games
            or not isinstance(team_games[0], dict)
        ):
            return None

        team_name = self._format_team_display_name(data.get("team_name"))
        year = self._format_deterministic_metric(data.get("year"))
        first_game = team_games[0]
        league_type_code = data.get(
            "league_type_code", first_game.get("league_type_code")
        )
        competition_name = data.get("competition_name") or {
            0: "정규시즌",
            5: "한국시리즈",
        }.get(
            league_type_code,
            (
                f"대회 코드 {league_type_code}"
                if league_type_code is not None
                else "대회 범위 확인 불가"
            ),
        )

        home_team = self._format_team_display_name(first_game.get("home_team"))
        away_team = self._format_team_display_name(first_game.get("away_team"))
        stadium = self._format_deterministic_metric(first_game.get("stadium"))
        home_score = first_game.get("home_score")
        away_score = first_game.get("away_score")

        team_score = None
        opponent_score = None
        opponent_team = "상대팀"

        if team_name == home_team:
            team_score = home_score
            opponent_score = away_score
            opponent_team = away_team
        elif team_name == away_team:
            team_score = away_score
            opponent_score = home_score
            opponent_team = home_team
        elif away_team != "확인 불가":
            opponent_team = away_team if away_team != team_name else home_team

        lead = (
            f"{year} {team_name}의 {competition_name} 마지막 완료 경기는 "
            f"{last_game_date}이었습니다."
        )
        if stadium != "확인 불가":
            lead = (
                f"{year} {team_name}의 {competition_name} 마지막 완료 경기는 "
                f"{last_game_date} {stadium}에서 열렸습니다."
            )

        if isinstance(team_score, (int, float)) and isinstance(
            opponent_score, (int, float)
        ):
            if team_score > opponent_score:
                result_text = f"{opponent_team}를 상대로 {team_score}-{opponent_score}로 이겼습니다."
            elif team_score < opponent_score:
                result_text = f"{opponent_team}를 상대로 {team_score}-{opponent_score}로 졌습니다."
            else:
                result_text = (
                    f"{opponent_team}와 {team_score}-{opponent_score} 무승부였습니다."
                )

            return f"{lead} {result_text}"

        if opponent_team != "상대팀":
            return f"{lead} 상대는 {opponent_team}였습니다."

        return lead

    def _build_team_rank_chat_answer(self, data: Dict[str, Any]) -> Optional[str]:
        team_name = self._format_team_display_name(data.get("team_name"))
        year = self._format_deterministic_metric(data.get("year"))
        team_rank = data.get("team_rank") or data.get("season_rank")
        if team_name == "확인 불가" or year == "확인 불가" or not team_rank:
            return None

        wins = data.get("wins")
        losses = data.get("losses")
        draws = data.get("draws")
        record_bits = []
        if isinstance(wins, int):
            record_bits.append(f"{wins}승")
        if isinstance(losses, int):
            record_bits.append(f"{losses}패")
        if isinstance(draws, int) and draws > 0:
            record_bits.append(f"{draws}무")

        answer = f"{year}년 정규시즌 {team_rank}위는 {team_name}입니다."
        if record_bits:
            answer += f" 시즌 기록은 {' '.join(record_bits)}입니다."
        return answer

    def _build_korean_series_winner_chat_answer(
        self, data: Dict[str, Any]
    ) -> Optional[str]:
        winner_team_name = self._format_team_display_name(data.get("winner_team_name"))
        year = self._format_deterministic_metric(data.get("year"))
        if winner_team_name == "확인 불가" or year == "확인 불가":
            return None

        final_game = data.get("final_game") or {}
        if not isinstance(final_game, dict):
            final_game = {}

        stadium = self._format_deterministic_metric(final_game.get("stadium"))
        game_date = self._format_deterministic_metric(
            final_game.get("game_date") or data.get("final_date")
        )

        away_team = self._format_team_display_name(
            final_game.get("away_team_name") or final_game.get("away_team")
        )
        home_team = self._format_team_display_name(
            final_game.get("home_team_name") or final_game.get("home_team")
        )
        away_score = final_game.get("away_score")
        home_score = final_game.get("home_score")
        winner_rank = data.get("winner_rank")

        intro = f"{year}년 한국시리즈 우승팀은 {winner_team_name}입니다."
        if isinstance(winner_rank, int):
            intro = (
                f"{year}년 한국시리즈 우승팀은 {winner_team_name}이고, "
                f"정규시즌 {winner_rank}위 팀이었습니다."
            )

        if (
            away_team != "확인 불가"
            and home_team != "확인 불가"
            and isinstance(away_score, (int, float))
            and isinstance(home_score, (int, float))
        ):
            detail = (
                f"마지막 경기는 {game_date} {stadium}에서 열렸고, "
                f"{away_team}와 {home_team}가 맞붙어 {away_score}-{home_score}로 끝났습니다."
            )
            if winner_team_name in {away_team, home_team}:
                if winner_team_name == away_team and away_score > home_score:
                    detail = (
                        f"마지막 경기는 {game_date} {stadium}에서 열렸고, "
                        f"{winner_team_name}가 {home_team}를 {away_score}-{home_score}로 꺾고 우승을 확정했습니다."
                    )
                elif winner_team_name == home_team and home_score > away_score:
                    detail = (
                        f"마지막 경기는 {game_date} {stadium}에서 열렸고, "
                        f"{winner_team_name}가 {away_team}를 {home_score}-{away_score}로 꺾고 우승을 확정했습니다."
                    )
            return f"{intro} {detail}"

        if game_date != "확인 불가":
            if stadium != "확인 불가":
                return f"{intro} 우승을 확정한 마지막 경기는 {game_date} {stadium}에서 열렸습니다."
            return f"{intro} 우승을 확정한 마지막 경기는 {game_date}였습니다."

        return intro

    def _build_award_chat_answer(self, data: Dict[str, Any]) -> Optional[str]:
        awards = data.get("awards")
        if not isinstance(awards, list) or not awards:
            return None

        year = self._format_deterministic_metric(data.get("year"))
        requested_type = data.get("award_type")

        if requested_type and requested_type != "any" and len(awards) == 1:
            winner = awards[0]
            team_text = f" ({winner['team_name']})" if winner.get("team_name") else ""
            return (
                f"{year}년 {self._display_award_type(requested_type)} 수상자는 "
                f"{winner['player_name']}{team_text}입니다."
            )

        lead = awards[0]
        return (
            f"{year}년 수상 기록은 {len(awards)}건 확인됐고, "
            f"대표적으로 {self._display_award_type(lead.get('award_type'))}는 "
            f"{self._format_deterministic_metric(lead.get('player_name'))}입니다."
        )
