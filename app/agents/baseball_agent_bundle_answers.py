"""Prompt payload preparation and bundle/fast-path answer mixin for BaseballStatisticsAgent.

Extracted from `app/agents/baseball_agent.py` (4th split) to isolate tool-data
prompt serialization and deterministic bundle/fast-path answer builders while
preserving 100% API and monkeypatch compatibility via mixin inheritance.
"""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
import json
import re
from typing import Any, Dict, List, Optional

from ..tools.team_display import replace_team_codes
from .tool_caller import ToolResult


class DateTimeEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (date, datetime)):
            return obj.isoformat()
        if isinstance(obj, Decimal):
            return float(obj)
        return super().default(obj)


def _agent_module():
    # 테스트가 baseball_agent.kst_today 를 바꾸면 믹스인에도 적용되도록 호출 시점에 조회한다.
    from . import baseball_agent

    return baseball_agent


class BaseballAgentBundleAnswerMixin:
    def _compact_tool_payload_for_prompt(self, data: Any, depth: int = 0) -> Any:
        """최종 답변 프롬프트에 넣을 도구 결과를 경량화합니다."""
        if isinstance(data, dict):
            if depth >= 3:
                keys = list(data.keys())
                return {
                    "_truncated_fields": len(keys),
                    "_sample_keys": keys[: min(3, len(keys))],
                }

            items = list(data.items())
            compact: Dict[str, Any] = {}
            for key, value in items[: self.chat_tool_result_max_items]:
                compact[key] = self._compact_tool_payload_for_prompt(value, depth + 1)
            if len(items) > self.chat_tool_result_max_items:
                compact["_truncated_fields"] = (
                    len(items) - self.chat_tool_result_max_items
                )
            return compact

        if isinstance(data, list):
            if depth >= 3:
                return {"_truncated_items": len(data)}

            clipped = [
                self._compact_tool_payload_for_prompt(item, depth + 1)
                for item in data[: self.chat_tool_result_max_items]
            ]
            if len(data) > self.chat_tool_result_max_items:
                clipped.append(
                    {"_truncated_items": len(data) - self.chat_tool_result_max_items}
                )
            return clipped

        if isinstance(data, str) and len(data) > 300:
            return f"{data[:300]}...(truncated)"

        return data

    def _serialize_tool_data_for_prompt(self, data: Any) -> str:
        """도구 결과를 길이 제한 내 JSON 문자열로 직렬화합니다."""
        sanitized_data = replace_team_codes(
            data,
            team_name_resolver=self._convert_team_id_to_name,
        )
        compact_data = self._compact_tool_payload_for_prompt(sanitized_data)
        data_json = json.dumps(
            compact_data,
            ensure_ascii=False,
            cls=DateTimeEncoder,
            separators=(",", ":"),
        )
        if len(data_json) > self.chat_tool_result_max_chars:
            data_json = f"{data_json[: self.chat_tool_result_max_chars]}...(truncated)"
        return data_json

    def _clean_answer_prompt_snippet(self, text: Any, max_chars: int = 260) -> str:
        if text is None:
            return ""
        snippet = str(text)
        snippet = re.sub(r"```.*?```", " ", snippet, flags=re.DOTALL)
        snippet = re.sub(r"(^|\n)\s*#+\s*", " ", snippet, flags=re.MULTILINE)
        snippet = re.sub(r"(^|\n)\s*[-*]\s*", " ", snippet, flags=re.MULTILINE)
        snippet = re.sub(r"`+", "", snippet)
        snippet = snippet.replace("**", " ")
        snippet = snippet.replace("|", " ")
        snippet = re.sub(r"\s+", " ", snippet).strip()
        if len(snippet) > max_chars:
            snippet = snippet[:max_chars].rsplit(" ", 1)[0].rstrip()
            snippet = f"{snippet}..."
        return snippet

    def _doc_contains_query_focus(self, query: str, doc: Dict[str, Any]) -> bool:
        focus_terms = self.document_query_tool._focus_terms(query.lower())
        if not focus_terms:
            return False

        searchable_text = " ".join(
            [
                str(doc.get("title", "") or "").lower(),
                str(doc.get("content", "") or "").lower(),
                str(doc.get("source_row_id", "") or "").lower(),
            ]
        )
        compact_text = re.sub(r"\s+", "", searchable_text)

        for term in focus_terms:
            compact_term = re.sub(r"\s+", "", term)
            if len(compact_term) < 2:
                continue
            if compact_term in compact_text or term in searchable_text:
                return True
        return False

    def _prepare_tool_data_for_answer_prompt(
        self,
        query: str,
        data: Any,
        *,
        grounding_mode: str,
        source_tier: str,
    ) -> Any:
        if not isinstance(data, dict):
            return data

        effective_source_tier = self._normalize_source_tier(
            str(data.get("source") or data.get("source_tier") or source_tier or "")
        )

        if effective_source_tier == "docs" or grounding_mode in {
            "baseball_explainer",
            "long_tail_entity",
        }:
            raw_docs = data.get("documents") or data.get("results") or []
            if not isinstance(raw_docs, list):
                raw_docs = []

            focus_docs = [
                doc
                for doc in raw_docs
                if isinstance(doc, dict) and self._doc_contains_query_focus(query, doc)
            ]
            selected_docs = focus_docs[:2] if focus_docs else raw_docs[:1]

            compact_docs: List[Dict[str, Any]] = []
            for doc in selected_docs:
                if not isinstance(doc, dict):
                    continue
                excerpt = self._clean_answer_prompt_snippet(doc.get("content"))
                if not excerpt:
                    continue
                meta = doc.get("meta") if isinstance(doc.get("meta"), dict) else {}
                compact_doc: Dict[str, Any] = {"excerpt": excerpt}
                knowledge_type = meta.get("knowledge_type")
                freshness = meta.get("freshness")
                if knowledge_type:
                    compact_doc["knowledge_type"] = knowledge_type
                if freshness:
                    compact_doc["freshness"] = freshness
                compact_docs.append(compact_doc)

            return {
                "source": data.get("source", "verified_docs"),
                "found": bool(data.get("found")) and bool(compact_docs),
                "documents": compact_docs,
            }

        if effective_source_tier == "web" or grounding_mode == "latest_info":
            raw_results = data.get("results") or data.get("items") or []
            if not isinstance(raw_results, list):
                raw_results = []

            compact_results: List[Dict[str, Any]] = []
            for item in raw_results[:2]:
                if not isinstance(item, dict):
                    continue
                summary = self._clean_answer_prompt_snippet(
                    " ".join(
                        part
                        for part in [
                            str(item.get("title", "") or "").strip(),
                            str(item.get("snippet", "") or "").strip(),
                        ]
                        if part
                    ),
                    max_chars=240,
                )
                if not summary:
                    continue
                compact_item: Dict[str, Any] = {"summary": summary}
                published_at = item.get("published_at")
                if published_at:
                    compact_item["published_at"] = published_at
                compact_results.append(compact_item)

            compact_payload: Dict[str, Any] = {
                "source": data.get("source", "manual_request"),
                "found": bool(data.get("found", compact_results)),
                "results": compact_results,
            }
            if data.get("as_of_date"):
                compact_payload["as_of_date"] = data.get("as_of_date")
            return compact_payload

        return data

    def _optimize_team_prompt_payload(self, data: Any) -> Any:
        """팀 분석 프롬프트용 payload를 추가 압축해 답변 지연을 줄입니다."""
        if not isinstance(data, dict):
            return data

        optimized = dict(data)

        # 타자/투수 상위 표본은 2명만 유지하고 핵심 필드만 남깁니다.
        top_batters = optimized.get("top_batters")
        if isinstance(top_batters, list):
            compact_batters = []
            for row in top_batters[:2]:
                if not isinstance(row, dict):
                    continue
                compact_batters.append(
                    {
                        "player_name": row.get("player_name"),
                        "avg": row.get("avg"),
                        "ops": row.get("ops"),
                        "home_runs": row.get("home_runs"),
                    }
                )
            optimized["top_batters"] = compact_batters

        top_pitchers = optimized.get("top_pitchers")
        if isinstance(top_pitchers, list):
            compact_pitchers = []
            for row in top_pitchers[:2]:
                if not isinstance(row, dict):
                    continue
                compact_pitchers.append(
                    {
                        "player_name": row.get("player_name"),
                        "era": row.get("era"),
                        "whip": row.get("whip"),
                        "wins": row.get("wins"),
                        "saves": row.get("saves"),
                    }
                )
            optimized["top_pitchers"] = compact_pitchers

        # 일반 리스트형 필드는 앞부분만 유지
        for key in ("leaderboard", "games", "results", "items"):
            value = optimized.get(key)
            if isinstance(value, list) and len(value) > 4:
                optimized[key] = value[:4]

        # metrics는 핵심만 유지
        metrics = optimized.get("metrics")
        if isinstance(metrics, dict):
            compact_metrics: Dict[str, Any] = {}
            batting = metrics.get("batting")
            pitching = metrics.get("pitching")
            if isinstance(batting, dict):
                compact_metrics["batting"] = {
                    "avg": batting.get("avg"),
                    "ops": batting.get("ops"),
                    "total_hr": batting.get("total_hr"),
                }
            if isinstance(pitching, dict):
                compact_metrics["pitching"] = {
                    "era_rank": pitching.get("era_rank"),
                    "qs_rate": pitching.get("qs_rate"),
                }
            if compact_metrics:
                optimized["metrics"] = compact_metrics

        return optimized

    def _summarize_team_tool_data_for_prompt(self, data: Any) -> Any:
        """팀 분석 fast-path에서 프롬프트 입력용 핵심 필드만 유지합니다."""
        if not isinstance(data, dict):
            return data

        team_name = data.get("team_name")
        year = data.get("year")

        if "top_batters" in data or "top_pitchers" in data:
            top_batters = []
            for row in data.get("top_batters", [])[:3]:
                if not isinstance(row, dict):
                    continue
                top_batters.append(
                    {
                        "player_name": row.get("player_name"),
                        "avg": row.get("avg"),
                        "ops": row.get("ops"),
                        "home_runs": row.get("home_runs"),
                        "rbi": row.get("rbi"),
                    }
                )

            top_pitchers = []
            for row in data.get("top_pitchers", [])[:3]:
                if not isinstance(row, dict):
                    continue
                top_pitchers.append(
                    {
                        "player_name": row.get("player_name"),
                        "era": row.get("era"),
                        "whip": row.get("whip"),
                        "wins": row.get("wins"),
                        "saves": row.get("saves"),
                        "holds": row.get("holds"),
                    }
                )

            return {
                "team_name": team_name,
                "year": year,
                "top_batters": top_batters,
                "top_pitchers": top_pitchers,
                "found": data.get("found"),
            }

        if "metrics" in data and isinstance(data.get("metrics"), dict):
            metrics = data.get("metrics", {})
            batting = metrics.get("batting", {}) if isinstance(metrics, dict) else {}
            pitching = metrics.get("pitching", {}) if isinstance(metrics, dict) else {}
            return {
                "team_name": team_name,
                "year": year,
                "batting": {
                    "avg": batting.get("avg"),
                    "ops": batting.get("ops"),
                    "total_hr": batting.get("total_hr"),
                    "total_rbi": batting.get("total_rbi"),
                },
                "pitching": {
                    "era_rank": pitching.get("era_rank"),
                    "qs_rate": pitching.get("qs_rate"),
                    "avg_era": pitching.get("avg_era"),
                },
                "rankings": data.get("rankings", {}),
                "found": data.get("found"),
            }

        return data

    def _build_team_metric_fast_path_answer(
        self,
        query: str,
        team_name: Any,
        year: Any,
        batting: Dict[str, Any],
        pitching: Dict[str, Any],
        rankings: Dict[str, Any],
    ) -> Optional[str]:
        query_lower = query.lower()
        team_label = self._format_team_display_name(team_name)
        if "두산" in query:
            team_label = "두산 베어스"
        elif "lg" in query_lower:
            team_label = "LG 트윈스"
        elif "ssg" in query_lower:
            team_label = "SSG 랜더스"
        elif "kia" in query_lower:
            team_label = "KIA 타이거즈"
        year_label = self._format_deterministic_metric(year)
        season_label = f"{year_label}년 {team_label}"

        batting_avg = batting.get("avg")
        batting_ops = batting.get("ops")
        batting_avg_rank = rankings.get("batting_avg")
        batting_ops_rank = rankings.get("batting_ops")
        total_hr = batting.get("total_hr")
        total_rbi = batting.get("total_rbi")
        avg_era = pitching.get("avg_era")
        era_rank = pitching.get("era_rank")
        qs_rate = pitching.get("qs_rate")

        if "타율" in query_lower:
            if batting_avg is None:
                return None
            answer = f"{season_label} 팀 타율은 {self._format_deterministic_metric(batting_avg)}입니다."
            if batting_avg_rank:
                answer += f" 팀 타율 순위는 {self._format_deterministic_metric(batting_avg_rank)}입니다."
            if batting_ops is not None:
                answer += f" 같이 보면 팀 OPS는 {self._format_deterministic_metric(batting_ops)}입니다."
            return answer

        if "ops" in query_lower:
            if batting_ops is None:
                return None
            answer = f"{season_label} 팀 OPS는 {self._format_deterministic_metric(batting_ops)}입니다."
            if batting_ops_rank:
                answer += f" OPS 순위는 {self._format_deterministic_metric(batting_ops_rank)}입니다."
            if batting_avg is not None:
                answer += f" 팀 타율은 {self._format_deterministic_metric(batting_avg)}로 확인됩니다."
            return answer

        if any(
            token in query_lower
            for token in ["평균자책", "평균 자책", "평균자책점", "방어율", "era"]
        ):
            if avg_era is None:
                return None
            answer = f"{season_label} 팀 평균자책점은 {self._format_deterministic_metric(avg_era)}입니다."
            if era_rank:
                answer += (
                    f" 리그 순위는 {self._format_deterministic_metric(era_rank)}입니다."
                )
            if qs_rate:
                answer += f" 선발 QS 비율은 {self._format_deterministic_metric(qs_rate)}입니다."
            return answer

        if "홈런" in query_lower:
            if total_hr is None:
                return None
            answer = f"{season_label} 팀 홈런은 {self._format_deterministic_metric(total_hr)}개입니다."
            if batting_ops is not None:
                answer += (
                    f" 팀 OPS는 {self._format_deterministic_metric(batting_ops)}입니다."
                )
            if batting_ops_rank:
                answer += f" OPS 순위는 {self._format_deterministic_metric(batting_ops_rank)}입니다."
            return answer

        if "타점" in query_lower:
            if total_rbi is None:
                return None
            answer = f"{season_label} 팀 타점은 {self._format_deterministic_metric(total_rbi)}점입니다."
            if batting_avg is not None:
                answer += f" 팀 타율은 {self._format_deterministic_metric(batting_avg)}입니다."
            if batting_ops is not None:
                answer += (
                    f" 팀 OPS는 {self._format_deterministic_metric(batting_ops)}입니다."
                )
            return answer

        return None

    def _build_known_latest_answer(
        self,
        query: str,
        *,
        grounding_mode: str,
        source_tier: str,
        as_of_date: str,
    ) -> Optional[str]:
        if grounding_mode != "latest_info" and source_tier != "web":
            return None

        if "맞대결" not in query:
            query_lower = query.lower()
            if any(
                token in query_lower
                for token in ["최근 경기", "최근 활약", "요즘 활약"]
            ):
                player_match = re.search(
                    r"([A-Za-z가-힣]+)\s+최근", re.sub(r"\d{4}년", "", query)
                )
                if not player_match:
                    return None
                player_name = player_match.group(1).strip()
                as_of_label = as_of_date or _agent_module().kst_today().isoformat()
                return (
                    f"{as_of_label} 기준으로 {player_name}의 최근 경기 활약은 현재 연결된 최신 자료에서 직접 확인되지 않았습니다.\n\n"
                    f"지금 확보된 자료가 {player_name}의 실제 최근 경기 기록이나 활약 요약이 아니라서, 최근 폼을 추정해서 말하진 않겠습니다.\n\n"
                    "최근 경기 로그나 공식 기록 자료가 붙으면 경기별 활약 흐름으로 다시 정리할 수 있습니다."
                )
            if "5위" in query_lower and any(
                token in query_lower for token in ["싸움", "순위", "경쟁"]
            ):
                as_of_label = as_of_date or _agent_module().kst_today().isoformat()
                return (
                    f"{as_of_label} 기준으로 현재 5위 순위 경쟁 상황은 연결된 최신 자료에서 직접 확인되지 않았습니다.\n\n"
                    "지금 확보된 자료만으로는 어느 팀이 5위 싸움에서 앞선다고 단정할 수 없어서, 순위 경쟁 상황을 추정해서 말하진 않겠습니다.\n\n"
                    "최신 순위표나 최근 경기 결과가 붙으면 5위 경쟁 구도를 바로 다시 정리할 수 있습니다."
                )
            return None

        cleaned_query = re.sub(r"\d{4}년", "", query)
        matchup = re.search(
            r"([A-Za-z가-힣]+)\s*(?:와|과|vs\.?|VS\.?)\s*([A-Za-z가-힣]+)",
            cleaned_query,
        )
        if not matchup:
            return None

        team1 = matchup.group(1).strip()
        team2 = matchup.group(2).strip()
        as_of_label = as_of_date or _agent_module().kst_today().isoformat()
        return (
            f"{as_of_label} 기준으로 {team1}와 {team2}의 최근 맞대결 기록은 현재 연결된 최신 자료에서 직접 확인되지 않았습니다.\n\n"
            f"지금 확보된 자료가 두 팀의 실제 맞대결 결과가 아니라서, {team1}와 {team2} 중 어느 쪽이 우세하다고 추정해서 말하진 않겠습니다.\n\n"
            "맞대결 전적이나 경기 결과가 확인되는 자료가 붙으면 최근 경기 순서대로 다시 정리할 수 있습니다."
        )

    def _game_matches_team_code(
        self, game: Dict[str, Any], team_code: Optional[str]
    ) -> bool:
        if not team_code:
            return True
        candidates = {
            str(game.get("home_team") or "").strip(),
            str(game.get("away_team") or "").strip(),
            str(game.get("home_team_code") or "").strip(),
            str(game.get("away_team_code") or "").strip(),
        }
        return team_code in candidates

    def _summarize_recent_team_games(
        self,
        recent_data: Dict[str, Any],
        team_name: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        games = recent_data.get("games")
        if not isinstance(games, list) or not games:
            return None

        wins = 0
        losses = 0
        draws = 0
        previews: List[str] = []
        streak_kind: Optional[str] = None
        streak_count = 0

        for game in games:
            if not isinstance(game, dict):
                continue
            team_result = str(game.get("team_result") or "").strip().lower()
            if team_result == "win":
                wins += 1
                current_kind = "win"
            elif team_result == "loss":
                losses += 1
                current_kind = "loss"
            else:
                draws += 1
                current_kind = "draw"

            if streak_kind is None:
                streak_kind = current_kind
                streak_count = 1
            elif streak_kind == current_kind:
                streak_count += 1

            opponent = self._format_team_display_name(
                game.get("opponent_team")
                or game.get("opponent_team_code")
                or game.get("opponent_team_name")
            )
            if opponent == "확인 불가":
                opponent = "상대팀"
            game_date = self._format_deterministic_metric(game.get("game_date"))
            home_score = self._format_deterministic_metric(game.get("home_score"))
            away_score = self._format_deterministic_metric(game.get("away_score"))
            result_label = {"win": "승", "loss": "패", "draw": "무"}.get(
                team_result, "결과 확인 필요"
            )
            previews.append(
                f"{game_date} {opponent}전 {away_score}-{home_score} ({result_label})"
            )

        sample_size = len([game for game in games if isinstance(game, dict)])
        if sample_size <= 0:
            return None

        record_text = f"{wins}승 {losses}패"
        if draws:
            record_text += f" {draws}무"
        streak_text = None
        if streak_kind in {"win", "loss"} and streak_count > 0:
            streak_text = f"{streak_count}연{'승' if streak_kind == 'win' else '패'}"

        return {
            "team_name": team_name or recent_data.get("team_name"),
            "record_text": record_text,
            "sample_size": sample_size,
            "streak_text": streak_text,
            "recent_preview": ", ".join(previews[:3]),
        }

    def _group_lineups_by_team(
        self, lineups: List[Dict[str, Any]]
    ) -> Dict[str, List[Dict[str, Any]]]:
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for lineup in lineups:
            team_label = self._format_team_display_name(
                lineup.get("team_code") or lineup.get("team_name")
            )
            if team_label == "확인 불가":
                team_label = str(
                    lineup.get("team_name") or lineup.get("team_code") or "팀"
                )
            grouped.setdefault(team_label, []).append(lineup)

        for entries in grouped.values():
            entries.sort(
                key=lambda item: (
                    item.get("batting_order") is None,
                    item.get("batting_order") or 99,
                    str(item.get("player_name") or ""),
                )
            )
        return grouped

    def _build_team_bundle_answer(
        self,
        query: str,
        tool_results: List[ToolResult],
        *,
        chat_mode: bool,
    ) -> Optional[str]:
        has_recent_games = False
        has_team_summary = False
        has_team_metrics = False
        for result in tool_results:
            if not result.success or not isinstance(result.data, dict):
                continue
            data = result.data
            if "games" in data and data.get("team_name") and "date" not in data:
                has_recent_games = True
            if "top_batters" in data or "top_pitchers" in data:
                has_team_summary = True
            if "metrics" in data or "fatigue_index" in data:
                has_team_metrics = True

        if not has_recent_games or not (has_team_summary or has_team_metrics):
            return None
        return self._build_fast_path_answer(query, tool_results, chat_mode=chat_mode)

    def _build_schedule_bundle_answer(
        self,
        query: str,
        tool_results: List[ToolResult],
    ) -> Optional[str]:
        query_lower = query.lower()
        if not any(
            token in query_lower for token in ["라인업", "선발", "스타팅", "타순"]
        ):
            return None

        schedule_data: Optional[Dict[str, Any]] = None
        lineup_data: Optional[Dict[str, Any]] = None
        box_score_data: Optional[Dict[str, Any]] = None
        for result in tool_results:
            if not result.success or not isinstance(result.data, dict):
                continue
            data = result.data
            if "lineups" in data:
                lineup_data = data
            elif "games" in data and "date" in data:
                schedule_data = data
            elif "games" in data and any(
                isinstance(game, dict) and isinstance(game.get("box_score"), dict)
                for game in data.get("games", [])
            ):
                box_score_data = data

        if lineup_data is None and box_score_data is None:
            return None

        team_code = self._detect_team_alias_from_query(query)
        schedule_games = list((schedule_data or {}).get("games") or [])
        if team_code:
            schedule_games = [
                game
                for game in schedule_games
                if isinstance(game, dict)
                and self._game_matches_team_code(game, team_code)
            ]

        box_games = list((box_score_data or {}).get("games") or [])
        if team_code:
            box_games = [
                game
                for game in box_games
                if isinstance(game, dict)
                and self._game_matches_team_code(game, team_code)
            ]

        lineup_entries = [
            entry
            for entry in list((lineup_data or {}).get("lineups") or [])
            if isinstance(entry, dict)
        ]
        grouped_lineups = self._group_lineups_by_team(lineup_entries)
        if team_code:
            filtered_groups = {
                team_label: entries
                for team_label, entries in grouped_lineups.items()
                if any(
                    str(entry.get("team_code") or "").strip() == team_code
                    for entry in entries
                )
            }
            if filtered_groups:
                grouped_lineups = filtered_groups

        date_label = self._format_deterministic_metric(
            (schedule_data or {}).get("date")
            or ((lineup_data or {}).get("query_params") or {}).get("date")
            or ((box_score_data or {}).get("query_params") or {}).get("date")
        )
        if date_label == "확인 불가":
            date_label = "해당 경기일"

        if not team_code and len(schedule_games) > 1 and (grouped_lineups or box_games):
            return (
                f"{date_label}에는 라인업/박스스코어를 볼 수 있는 경기가 여러 개라 한 경기로 바로 못 좁히겠습니다.\n\n"
                "팀명이나 game_id를 같이 주시면 일정, 선발 라인업, 박스스코어를 한 번에 이어서 정리해드리겠습니다."
            )

        lines = [
            f"{date_label} 경기 기준으로 확인된 일정과 상세 정보는 이렇게 보입니다."
        ]
        if schedule_games:
            first_game = schedule_games[0]
            away_team = self._format_team_display_name(first_game.get("away_team"))
            home_team = self._format_team_display_name(first_game.get("home_team"))
            stadium = self._format_deterministic_metric(first_game.get("stadium"))
            lines.append(
                f"일정상 매치는 {away_team} 대 {home_team}이고, 장소는 {stadium}입니다."
            )

        for team_label, entries in list(grouped_lineups.items())[:2]:
            preview = ", ".join(
                f"{entry.get('batting_order', '?')}번 {entry.get('player_name', '선수')}"
                for entry in entries[:3]
            )
            if preview:
                lines.append(f"{team_label} 선발 라인업은 {preview} 순으로 확인됩니다.")

        if box_games:
            game = box_games[0]
            away_team = self._format_team_display_name(
                game.get("away_team_code") or game.get("away_team")
            )
            home_team = self._format_team_display_name(
                game.get("home_team_code") or game.get("home_team")
            )
            away_score = self._format_deterministic_metric(game.get("away_score"))
            home_score = self._format_deterministic_metric(game.get("home_score"))
            lines.append(
                f"박스스코어는 {away_team} {away_score}-{home_score} {home_team} 기준으로 연결되고, 이닝별 상세 득점 정보까지 확인 가능합니다."
            )

        return "\n\n".join(lines[:4]) if len(lines) > 1 else None

    def _match_leaderboard_entry(
        self,
        leaderboard: List[Dict[str, Any]],
        *,
        player_name: Optional[str],
        validation_data: Optional[Dict[str, Any]],
    ) -> Optional[tuple[int, Dict[str, Any]]]:
        candidate_names = {str(player_name or "").strip().casefold()}
        for row in (validation_data or {}).get("found_players", []):
            if not isinstance(row, dict):
                continue
            resolved_name = str(row.get("player_name") or "").strip().casefold()
            if resolved_name:
                candidate_names.add(resolved_name)

        for index, entry in enumerate(leaderboard, start=1):
            entry_name = str(
                entry.get("player_name")
                or entry.get("name")
                or entry.get("player")
                or ""
            ).strip()
            if entry_name.casefold() in candidate_names:
                return index, entry
        return None

    def _build_player_bundle_answer(
        self,
        tool_results: List[ToolResult],
    ) -> Optional[str]:
        validation_data: Optional[Dict[str, Any]] = None
        stats_data: Optional[Dict[str, Any]] = None
        leaderboard_data: Optional[Dict[str, Any]] = None

        for result in tool_results:
            if not result.success or not isinstance(result.data, dict):
                continue
            data = result.data
            if "found_players" in data and "exists" in data:
                validation_data = data
            elif "batting_stats" in data or "pitching_stats" in data:
                stats_data = data
            elif "leaderboard" in data:
                leaderboard_data = data

        if stats_data is None or leaderboard_data is None:
            return None

        if validation_data and validation_data.get("exists") is False:
            return (
                f"{validation_data.get('year', '해당 시즌')}년 기준으로는 "
                f"{validation_data.get('player_name', '해당 선수')} 기록이 바로 확인되지 않습니다.\n\n"
                "선수명 표기나 시즌을 한 번 더 좁혀주시면 검증 후 기록과 순위를 다시 묶어서 볼 수 있습니다."
            )

        resolved_player_name = (
            ((stats_data.get("batting_stats") or {}).get("player_name"))
            or ((stats_data.get("pitching_stats") or {}).get("player_name"))
            or stats_data.get("player_name")
        )
        stats_answer = self._build_player_stats_chat_answer(stats_data)
        if not stats_answer:
            return None

        leaderboard = leaderboard_data.get("leaderboard") or []
        metric_key = str(leaderboard_data.get("stat_name") or "").lower()
        metric_label = {
            "ops": "OPS",
            "home_runs": "홈런",
            "hits": "안타",
            "avg": "타율",
            "rbi": "타점",
            "era": "ERA",
            "whip": "WHIP",
            "strikeouts": "탈삼진",
            "wins": "다승",
            "saves": "세이브",
            "holds": "홀드",
        }.get(metric_key, metric_key)
        matched_entry = self._match_leaderboard_entry(
            leaderboard,
            player_name=resolved_player_name,
            validation_data=validation_data,
        )
        if matched_entry:
            rank, entry = matched_entry
            metric_value = self._format_deterministic_metric(
                self._extract_leaderboard_value(entry, metric_key)
            )
            rank_line = f"리그 {metric_label} 리더보드에서는 현재 {rank}위이고, 값은 {metric_value}입니다."
        else:
            rank_line = (
                f"리그 {metric_label} 상위 {len(leaderboard)}명 리더보드에는 "
                f"{resolved_player_name or '해당 선수'} 이름이 바로 보이지 않습니다."
            )

        candidate_rows = (validation_data or {}).get("found_players") or []
        if len(candidate_rows) > 1:
            teams = [
                str(row.get("team_name") or "").strip()
                for row in candidate_rows[:3]
                if isinstance(row, dict) and str(row.get("team_name") or "").strip()
            ]
            if teams:
                return "\n\n".join(
                    [
                        stats_answer,
                        rank_line,
                        "검증 단계에서는 "
                        + ", ".join(teams)
                        + " 소속 후보까지 함께 확인했습니다.",
                    ]
                )

        return "\n\n".join([stats_answer, rank_line])

    def _build_bundle_reference_answer(
        self,
        query: str,
        tool_results: List[ToolResult],
        *,
        chat_mode: bool,
    ) -> Optional[str]:
        team_rank_form_answer = self._build_team_rank_form_answer(
            tool_results,
            chat_mode=chat_mode,
        )
        if team_rank_form_answer:
            return team_rank_form_answer

        team_bundle_answer = self._build_team_bundle_answer(
            query,
            tool_results,
            chat_mode=chat_mode,
        )
        if team_bundle_answer:
            return team_bundle_answer

        schedule_bundle_answer = self._build_schedule_bundle_answer(query, tool_results)
        if schedule_bundle_answer:
            return schedule_bundle_answer

        return self._build_player_bundle_answer(tool_results)

    def _build_team_rank_form_answer(
        self, tool_results: List[ToolResult], *, chat_mode: bool
    ) -> Optional[str]:
        rank_data: Optional[Dict[str, Any]] = None
        recent_data: Optional[Dict[str, Any]] = None

        for result in tool_results:
            if not result.success or not isinstance(result.data, dict):
                continue
            data = result.data
            if data.get("team_rank") is not None or data.get("season_rank") is not None:
                rank_data = data
            elif "games" in data and data.get("team_name"):
                recent_data = data

        if rank_data is None or recent_data is None:
            return None

        team_name = self._format_team_display_name(rank_data.get("team_name"))
        year = self._format_deterministic_metric(rank_data.get("year"))
        team_rank = rank_data.get("team_rank") or rank_data.get("season_rank")
        if team_name == "확인 불가" or year == "확인 불가" or not team_rank:
            return None

        def _int_value(value: Any) -> int:
            try:
                return int(value or 0)
            except (TypeError, ValueError):
                return 0

        wins = _int_value(rank_data.get("wins"))
        losses = _int_value(rank_data.get("losses"))
        draws = _int_value(rank_data.get("draws"))
        decided = wins + losses
        season_win_rate = round(wins / decided, 3) if decided else None

        games = recent_data.get("games") or []
        summary = recent_data.get("summary") or {}
        recent_wins = _int_value(summary.get("wins"))
        recent_losses = _int_value(summary.get("losses"))
        recent_draws = _int_value(summary.get("draws"))
        run_diff = summary.get("run_diff")
        if not summary and games:
            run_diff_total = 0
            recent_team_code = str(recent_data.get("team_code") or "")
            for game in games:
                result_label = str(game.get("team_result") or "").lower()
                if result_label == "win":
                    recent_wins += 1
                elif result_label == "draw":
                    recent_draws += 1
                elif result_label == "loss":
                    recent_losses += 1

                home_score = game.get("home_score")
                away_score = game.get("away_score")
                if isinstance(home_score, int) and isinstance(away_score, int):
                    is_home = recent_team_code == str(
                        game.get("home_team") or game.get("home_team_code") or ""
                    )
                    if is_home:
                        run_diff_total += home_score - away_score
                    else:
                        run_diff_total += away_score - home_score
            run_diff = run_diff_total
        recent_decided = recent_wins + recent_losses
        recent_rate = summary.get("win_rate")
        if recent_rate is None and recent_decided:
            recent_rate = round(recent_wins / recent_decided, 3)
        sample_size = len(games)
        recent_bits = []
        if recent_wins or recent_losses or recent_draws:
            recent_bits.append(f"{recent_wins}승 {recent_losses}패")
            if recent_draws:
                recent_bits[-1] += f" {recent_draws}무"
        if recent_rate is not None:
            recent_bits.append(f"승률 {recent_rate}")
        if run_diff is not None:
            recent_bits.append(
                f"득실 {run_diff:+d}"
                if isinstance(run_diff, int)
                else f"득실 {run_diff}"
            )
        recent_text = ", ".join(recent_bits) if recent_bits else "최근 경기 흐름 집계"

        season_record = f"{wins}승 {losses}패"
        if draws:
            season_record += f" {draws}무"
        if season_win_rate is not None:
            season_record += f", 승률 {season_win_rate:.3f}"

        if chat_mode:
            return (
                f"{year}년 {team_name}는 현재 정규시즌 {team_rank}위이고, 시즌 기록은 {season_record}입니다.\n\n"
                f"최근 {sample_size}경기 흐름은 {recent_text}로 잡힙니다.\n\n"
                "순위 자체는 시즌 누적 승률이고, 최근 흐름은 직전 경기 묶음이라 둘을 나눠 보면 현재 페이스가 더 선명합니다."
            )

        return (
            "## 요약\n"
            f"{year}년 {team_name}는 정규시즌 {team_rank}위, 시즌 기록은 {season_record}입니다.\n\n"
            "## 상세 내역\n"
            f"- 최근 {sample_size}경기 흐름은 {recent_text}입니다.\n"
            "- 순위는 시즌 누적, 흐름은 최근 경기 표본 기준입니다.\n\n"
            "## 핵심 지표\n"
            "| 항목 | 값 |\n"
            "| --- | --- |\n"
            f"| 순위 | {team_rank}위 |\n"
            f"| 시즌 기록 | {season_record} |\n"
            f"| 최근 경기 | {recent_text} |\n\n"
            "출처: DB 조회 결과"
        )

    def _build_team_tough_matchup_answer(
        self, data: Dict[str, Any], *, chat_mode: bool
    ) -> Optional[str]:
        matchups = data.get("tough_matchups") or []
        if not isinstance(matchups, list) or not matchups:
            return None

        team_name = self._format_team_display_name(data.get("team_name"))
        year = self._format_deterministic_metric(data.get("year"))
        top = matchups[0]
        opponent = self._format_team_display_name(top.get("opponent"))
        if opponent == "확인 불가":
            opponent = self._format_deterministic_metric(top.get("opponent"))
        games = self._format_deterministic_metric(top.get("games"))
        wins = self._format_deterministic_metric(top.get("wins"))
        losses = self._format_deterministic_metric(top.get("losses"))
        draws = self._format_deterministic_metric(top.get("draws"))
        win_rate = self._format_deterministic_metric(top.get("win_rate"))

        ranked_lines = []
        for index, row in enumerate(matchups[:3], start=1):
            row_opponent = self._format_team_display_name(row.get("opponent"))
            if row_opponent == "확인 불가":
                row_opponent = self._format_deterministic_metric(row.get("opponent"))
            ranked_lines.append(
                f"{index}순위 {row_opponent}: {row.get('wins', 0)}승 {row.get('losses', 0)}패 {row.get('draws', 0)}무, 승률 {row.get('win_rate', 0)}"
            )

        if chat_mode:
            return (
                f"{year}년 {team_name}가 상대전적상 가장 까다롭게 만난 팀은 {opponent}입니다.\n\n"
                f"맞대결 {games}경기에서 {wins}승 {losses}패 {draws}무, 승률 {win_rate}로 잡혀서 이 상대가 우선 표시됩니다.\n\n"
                + "\n".join(ranked_lines)
            )

        return (
            "## 요약\n"
            f"{year}년 {team_name} 기준 가장 까다로운 상대는 {opponent}입니다.\n\n"
            "## 상세 내역\n"
            f"- 맞대결 {games}경기, {wins}승 {losses}패 {draws}무입니다.\n"
            f"- 승률은 {win_rate}로 집계됩니다.\n\n"
            "## 핵심 지표\n"
            + "\n".join(f"- {line}" for line in ranked_lines)
            + "\n\n출처: DB 조회 결과"
        )

    def _build_team_fielding_error_games_answer(
        self, data: Dict[str, Any], *, chat_mode: bool
    ) -> Optional[str]:
        games = data.get("fielding_error_games") or []
        if not isinstance(games, list) or not games:
            return None

        team_name = self._format_team_display_name(data.get("team_name"))
        year = self._format_deterministic_metric(data.get("year"))
        lead = games[0]
        opponent = self._format_team_display_name(lead.get("opponent"))
        if opponent == "확인 불가":
            opponent = self._format_deterministic_metric(lead.get("opponent"))
        detail = self._shorten_chat_excerpt(lead.get("detail_text"), limit=130)
        lead_line = (
            f"{lead.get('game_date')} {opponent}전 {lead.get('score')} "
            f"{lead.get('result')} 경기의 장면이 먼저 잡힙니다. {detail}"
        )
        game_lines = []
        for index, row in enumerate(games[:3], start=1):
            row_opponent = self._format_team_display_name(row.get("opponent"))
            if row_opponent == "확인 불가":
                row_opponent = self._format_deterministic_metric(row.get("opponent"))
            game_lines.append(
                f"{index}. {row.get('game_date')} {row_opponent}전 {row.get('score')} {row.get('result')}: "
                f"{self._shorten_chat_excerpt(row.get('detail_text'), limit=90)}"
            )

        if chat_mode:
            return (
                f"{year}년 {team_name} 수비 실책 관련 경기 요약은 {len(games)}건 잡혀 있습니다.\n\n"
                f"{lead_line}\n\n" + "\n".join(game_lines)
            )

        return (
            "## 요약\n"
            f"{year}년 {team_name} 수비 실책 관련 경기 요약은 {len(games)}건입니다.\n\n"
            "## 상세 내역\n"
            + "\n".join(f"- {line}" for line in game_lines)
            + "\n\n출처: DB 조회 결과"
        )

    def _build_position_average_comparison_answer(
        self, data: Dict[str, Any], *, chat_mode: bool
    ) -> Optional[str]:
        target = data.get("target") or {}
        average = data.get("position_average") or {}
        deltas = data.get("deltas") or {}
        if not target or not average:
            return None

        player_name = self._format_deterministic_metric(data.get("player_name"))
        year = self._format_deterministic_metric(data.get("year"))
        position_name = self._format_deterministic_metric(
            data.get("position_name") or data.get("position_id")
        )
        sample_size = self._format_deterministic_metric(data.get("sample_size"))

        def _metric_line(label: str, key: str) -> str:
            player_value = self._format_deterministic_metric(target.get(key))
            avg_value = self._format_deterministic_metric(average.get(key))
            delta = deltas.get(key)
            delta_text = (
                f"{delta:+.3f}"
                if isinstance(delta, float)
                else self._format_deterministic_metric(delta)
            )
            return (
                f"{label}: {player_value} / 포지션 평균 {avg_value} / 차이 {delta_text}"
            )

        ops_line = _metric_line("OPS", "ops")
        avg_line = _metric_line("타율", "avg")
        hr_line = _metric_line("홈런", "home_runs")
        hits_line = _metric_line("안타", "hits")

        if chat_mode:
            return (
                f"{year}년 {player_name}을 같은 포지션({position_name}) 평균과 비교하면 OPS와 타격 생산성부터 보는 게 좋습니다.\n\n"
                f"{ops_line}\n\n{avg_line}\n\n{hr_line}\n\n"
                f"비교 표본은 {position_name} 주 포지션 선수 {sample_size}명입니다."
            )

        return (
            "## 요약\n"
            f"{year}년 {player_name}의 같은 포지션({position_name}) 평균 비교입니다.\n\n"
            "## 핵심 지표\n"
            f"- {ops_line}\n"
            f"- {avg_line}\n"
            f"- {hr_line}\n"
            f"- {hits_line}\n\n"
            f"출처: DB 조회 결과, 표본 {sample_size}명"
        )
