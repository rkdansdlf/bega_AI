"""Multi-player narrative and player comparison answer mixin extracted from `baseball_agent_answers.py`."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..core.entity_extractor import extract_entities_from_query
from .planner_prompts import PLAYER_LLM_MULTI_NAME_CAP
from .tool_caller import ToolResult


class BaseballAgentPlayerAnswerMixin:
    def _build_multi_player_narrative_answer(
        self,
        query: str,
        tool_results: List[ToolResult],
        *,
        chat_mode: bool,
    ) -> Optional[str]:
        entries = self._collect_multi_player_stats_payloads(tool_results)
        if len(entries) < 2:
            return None

        usable_entries = [
            entry
            for entry in entries
            if entry.get("found")
            and (entry.get("batting_stats") or entry.get("pitching_stats"))
        ]
        if len(usable_entries) < 2:
            return None

        query_entities = extract_entities_from_query(query)
        query_player_names = self._extract_llm_planner_player_names(
            query, query_entities
        )
        missing_names = [
            name
            for name in query_player_names
            if not any(
                entry.get("requested_name") == name and entry.get("found")
                for entry in entries
            )
        ]

        batting_entries = [
            entry for entry in usable_entries if entry.get("batting_stats")
        ]
        pitching_entries = [
            entry for entry in usable_entries if entry.get("pitching_stats")
        ]
        query_lower = query.lower()
        pitcher_mode = bool(
            any(
                token in query_lower
                for token in ["투수", "구위", "로테이션", "선발", "불펜"]
            )
            or (
                len(pitching_entries) >= 2
                and len(pitching_entries) >= len(batting_entries)
            )
        )
        selected_entries = pitching_entries if pitcher_mode else batting_entries
        if len(selected_entries) < 2:
            return None

        narrative_kind = self._classify_multi_player_narrative_query(
            query, pitcher_mode=pitcher_mode
        )
        display_names = [
            entry.get("player_name") or entry.get("requested_name")
            for entry in selected_entries
        ]
        player_group = ", ".join(display_names)

        if pitcher_mode:
            intro_map = {
                "pitcher_archetype": (
                    f"{player_group}처럼 강한 구위를 공유하는 투수 묶음도 실제 역할은 다릅니다. "
                    "선발 이닝 소화, 높은 레버리지 불펜 압박, 실점 억제 안정감 중 어디가 먼저 보이는지로 나누는 편이 빠릅니다."
                ),
                "game_context_role": (
                    f"{player_group}은 같은 파워형 투수라도 경기 운영에서 가치가 커지는 장면이 다릅니다."
                ),
                "generic_grouping": (
                    f"{player_group}은 같은 파워 축으로 보여도 이닝 소화형, 압박형, 불펜형으로 결이 갈립니다."
                ),
            }
            intro = intro_map.get(narrative_kind, intro_map["generic_grouping"])
            detail_lines = [
                self._multi_player_pitcher_style_line(entry)
                for entry in selected_entries[:PLAYER_LLM_MULTI_NAME_CAP]
            ]
            insight_lines = [
                "- 투수 묶음은 ERA 하나보다 WHIP, 탈삼진, 이닝/보직을 같이 봐야 유형 분리가 안정적입니다.",
                "- 같은 구위형이라도 선발과 불펜은 가치가 커지는 타이밍이 달라서 역할 축을 함께 보는 편이 안전합니다.",
            ]
        else:
            intro_map = {
                "growth_signals": (
                    f"{player_group}처럼 젊은 타자를 볼 때는 결과값보다 먼저 "
                    "1) 타석 접근 안정감, 2) 장타 신호, 3) 최종 생산성 순서로 읽는 편이 안전합니다."
                ),
                "stability_vs_explosiveness": (
                    f"{player_group}을 한 묶음으로 보면 안정감은 출루/삼진 관리에서, 폭발력은 장타율과 홈런 생산에서 갈립니다."
                ),
                "power_profile": (
                    f"{player_group}의 장타 생산은 같은 홈런 수보다 장타율, 2루타, 출루 동반 여부까지 함께 봐야 결이 분명해집니다."
                ),
                "game_context_role": (
                    f"{player_group}은 같은 타자 묶음이어도 경기 흐름을 잇는 출루 축, 장면을 뒤집는 장타 축, 높은 레버리지 대응 축으로 역할이 갈립니다."
                ),
                "generic_grouping": (
                    f"{player_group}은 같은 묶음으로 보여도 출루 안정감, 장타 폭발력, 변동성 관리에서 차이가 납니다."
                ),
            }
            intro = intro_map.get(narrative_kind, intro_map["generic_grouping"])
            detail_lines = [
                self._multi_player_batter_style_line(entry)
                for entry in selected_entries[:PLAYER_LLM_MULTI_NAME_CAP]
            ]
            insight_lines = [
                "- 타자 묶음은 타율보다 OBP/SLG, 홈런/2루타, 삼진/볼넷 방향을 같이 봐야 과장 없이 해석할 수 있습니다.",
                "- 표본이 짧을수록 타점 같은 결과값보다 접근 안정감과 장타 신호를 먼저 읽는 편이 안전합니다.",
            ]

        if missing_names:
            detail_lines.append(
                f"현재 시즌 매칭이 안 된 선수는 {', '.join(missing_names)}이라 이번 정리에서는 제외했습니다."
            )

        table_rows: List[str] = []
        for entry in selected_entries[:PLAYER_LLM_MULTI_NAME_CAP]:
            player_name = (
                entry.get("player_name") or entry.get("requested_name") or "선수"
            )
            if pitcher_mode:
                era = self._format_deterministic_metric(
                    self._multi_player_entry_metric(entry, ["era"])
                )
                whip = self._format_deterministic_metric(
                    self._multi_player_entry_metric(entry, ["whip"])
                )
                strikeouts = self._format_deterministic_metric(
                    self._multi_player_entry_metric(entry, ["strikeouts", "so", "k"])
                )
                table_rows.append(f"| {player_name} | {era} | {whip} | {strikeouts} |")
            else:
                obp = self._format_deterministic_metric(
                    self._multi_player_entry_metric(entry, ["obp"])
                )
                slg = self._format_deterministic_metric(
                    self._multi_player_entry_metric(entry, ["slg"])
                )
                home_runs = self._format_deterministic_metric(
                    self._multi_player_entry_metric(entry, ["home_runs", "hr"])
                )
                table_rows.append(f"| {player_name} | {obp} | {slg} | {home_runs} |")

        if chat_mode:
            lines = [intro, *detail_lines[:3]]
            if missing_names:
                lines.append(
                    f"빠진 선수는 {', '.join(missing_names)}이고, 확인된 선수 기준으로만 정리했습니다."
                )
            return "\n\n".join(lines[:5])

        if pitcher_mode:
            table_header = (
                "| 선수 | ERA | WHIP | 탈삼진 |\n" "| --- | --- | --- | --- |\n"
            )
        else:
            table_header = "| 선수 | OBP | SLG | 홈런 |\n" "| --- | --- | --- | --- |\n"

        return (
            "## 요약\n"
            f"{intro}\n\n"
            "## 상세 내역\n"
            f"{chr(10).join('- ' + line for line in detail_lines[:4])}\n\n"
            "## 핵심 지표\n"
            f"{table_header}{chr(10).join(table_rows[:4])}\n\n"
            "## 인사이트\n"
            f"{chr(10).join(insight_lines[:2])}\n"
            "출처: DB 조회 결과"
        )

    def _build_player_comparison_answer(
        self,
        query: str,
        tool_results: List[ToolResult],
        *,
        chat_mode: bool,
    ) -> Optional[str]:
        comparison_data: Optional[Dict[str, Any]] = None
        for result in tool_results:
            if not result.success or not isinstance(result.data, dict):
                continue
            data = result.data
            if "player1" in data and "player2" in data and "analysis" in data:
                comparison_data = data
                break

        if comparison_data is None:
            return None

        player1 = comparison_data.get("player1") or {}
        player2 = comparison_data.get("player2") or {}
        player1_name = str(player1.get("name") or "선수1").strip() or "선수1"
        player2_name = str(player2.get("name") or "선수2").strip() or "선수2"
        player_pair = f"{player1_name}과 {player2_name}"
        comparison_label = str(comparison_data.get("comparison_type") or "기준 기록")
        analysis = (
            comparison_data.get("analysis")
            if isinstance(comparison_data.get("analysis"), dict)
            else {}
        )
        player1_data = (
            player1.get("data") if isinstance(player1.get("data"), dict) else {}
        )
        player2_data = (
            player2.get("data") if isinstance(player2.get("data"), dict) else {}
        )
        query_lower = query.lower()

        def _safe_float(value: Any) -> Optional[float]:
            if value in (None, ""):
                return None
            try:
                return float(value)
            except (TypeError, ValueError):
                return None

        def _pick(data: Dict[str, Any], keys: List[str]) -> Optional[Any]:
            return self._pick_metric_value(data, keys)

        def _rate(numerator: Any, denominator: Any) -> Optional[float]:
            numerator_value = _safe_float(numerator)
            denominator_value = _safe_float(denominator)
            if numerator_value is None or denominator_value in (None, 0):
                return None
            return numerator_value / denominator_value

        def _leader_name(
            value1: Optional[float],
            value2: Optional[float],
            *,
            lower_is_better: bool = False,
        ) -> Optional[str]:
            if value1 is None or value2 is None or value1 == value2:
                return None
            if lower_is_better:
                return player1_name if value1 < value2 else player2_name
            return player1_name if value1 > value2 else player2_name

        batting1 = (
            player1_data.get("batting_stats")
            if isinstance(player1_data.get("batting_stats"), dict)
            else None
        )
        batting2 = (
            player2_data.get("batting_stats")
            if isinstance(player2_data.get("batting_stats"), dict)
            else None
        )
        pitching1 = (
            player1_data.get("pitching_stats")
            if isinstance(player1_data.get("pitching_stats"), dict)
            else None
        )
        pitching2 = (
            player2_data.get("pitching_stats")
            if isinstance(player2_data.get("pitching_stats"), dict)
            else None
        )

        if batting1 and batting2:
            obp1 = _safe_float(_pick(batting1, ["obp", "career_obp"]))
            obp2 = _safe_float(_pick(batting2, ["obp", "career_obp"]))
            slg1 = _safe_float(_pick(batting1, ["slg", "career_slg"]))
            slg2 = _safe_float(_pick(batting2, ["slg", "career_slg"]))
            ops1 = _safe_float(_pick(batting1, ["ops", "career_ops"]))
            ops2 = _safe_float(_pick(batting2, ["ops", "career_ops"]))
            walks1 = _safe_float(_pick(batting1, ["walks", "total_walks"]))
            walks2 = _safe_float(_pick(batting2, ["walks", "total_walks"]))
            strikeouts1 = _safe_float(
                _pick(batting1, ["strikeouts", "total_strikeouts"])
            )
            strikeouts2 = _safe_float(
                _pick(batting2, ["strikeouts", "total_strikeouts"])
            )
            pa1 = _safe_float(_pick(batting1, ["plate_appearances", "total_pa"]))
            pa2 = _safe_float(_pick(batting2, ["plate_appearances", "total_pa"]))
            home_runs1 = _safe_float(_pick(batting1, ["home_runs", "total_home_runs"]))
            home_runs2 = _safe_float(_pick(batting2, ["home_runs", "total_home_runs"]))
            doubles1 = _safe_float(_pick(batting1, ["doubles", "total_doubles"]))
            doubles2 = _safe_float(_pick(batting2, ["doubles", "total_doubles"]))

            walk_rate1 = _rate(walks1, pa1)
            walk_rate2 = _rate(walks2, pa2)
            strikeout_rate1 = _rate(strikeouts1, pa1)
            strikeout_rate2 = _rate(strikeouts2, pa2)

            approach_lines: List[str] = []
            power_lines: List[str] = []
            table_rows: List[str] = []
            insight_lines: List[str] = []

            obp_leader = _leader_name(obp1, obp2)
            if obp_leader:
                approach_lines.append(
                    f"타석 접근은 출루율 기준으로 {obp_leader} 쪽이 더 안정적입니다 "
                    f"({player1_name} {self._format_deterministic_metric(obp1)}, "
                    f"{player2_name} {self._format_deterministic_metric(obp2)})."
                )
                table_rows.append(
                    f"| 출루율(OBP) | {self._format_deterministic_metric(obp1)} | "
                    f"{self._format_deterministic_metric(obp2)} | {obp_leader} 우세 |"
                )

            walk_rate_leader = _leader_name(walk_rate1, walk_rate2)
            if walk_rate_leader:
                approach_lines.append(
                    f"볼넷 비중은 {walk_rate_leader} 쪽이 높습니다 "
                    f"({player1_name} {self._format_deterministic_metric(walk_rate1)}, "
                    f"{player2_name} {self._format_deterministic_metric(walk_rate2)})."
                )
                table_rows.append(
                    f"| 볼넷 비율 | {self._format_deterministic_metric(walk_rate1)} | "
                    f"{self._format_deterministic_metric(walk_rate2)} | {walk_rate_leader} 우세 |"
                )

            contact_leader = _leader_name(
                strikeout_rate1, strikeout_rate2, lower_is_better=True
            )
            if contact_leader:
                approach_lines.append(
                    f"삼진 억제는 {contact_leader} 쪽이 낫습니다 "
                    f"({player1_name} {self._format_deterministic_metric(strikeout_rate1)}, "
                    f"{player2_name} {self._format_deterministic_metric(strikeout_rate2)})."
                )

            slg_leader = _leader_name(slg1, slg2)
            if slg_leader:
                power_lines.append(
                    f"장타 생산은 장타율 기준으로 {slg_leader} 쪽이 한 단계 위입니다 "
                    f"({player1_name} {self._format_deterministic_metric(slg1)}, "
                    f"{player2_name} {self._format_deterministic_metric(slg2)})."
                )
                table_rows.append(
                    f"| 장타율(SLG) | {self._format_deterministic_metric(slg1)} | "
                    f"{self._format_deterministic_metric(slg2)} | {slg_leader} 우세 |"
                )

            home_run_leader = _leader_name(home_runs1, home_runs2)
            doubles_leader = _leader_name(doubles1, doubles2)
            if home_run_leader:
                power_lines.append(
                    f"홈런 생산은 {home_run_leader} 쪽이 앞섭니다 "
                    f"({player1_name} {self._format_deterministic_metric(home_runs1)}, "
                    f"{player2_name} {self._format_deterministic_metric(home_runs2)})."
                )
            if doubles_leader and doubles_leader != home_run_leader:
                power_lines.append(
                    f"반대로 2루타는 {doubles_leader} 쪽이 더 많아 갭파워 색깔은 조금 다르게 보입니다."
                )

            ops_leader = _leader_name(ops1, ops2)
            if not approach_lines:
                approach_lines.append(
                    f"타석 접근은 {player1_name} 또는 {player2_name} 한쪽의 출루율/볼넷/삼진 세부 수치가 비어 있어 지금 payload만으로 단정하기 어렵습니다."
                )
            if not power_lines and home_run_leader:
                power_lines.append(
                    f"장타 생산은 홈런 기준으로 {home_run_leader} 쪽이 더 강하게 보입니다 "
                    f"({player1_name} {self._format_deterministic_metric(home_runs1)}, "
                    f"{player2_name} {self._format_deterministic_metric(home_runs2)})."
                )

            productivity_summary = (
                f"전체 생산성은 {ops_leader} 쪽이 조금 더 앞서고"
                if ops_leader
                else "전체 생산성은 한쪽 세부 출루/장타 수치가 비어 있어 단정하기 어렵고"
            )
            style_summary = (
                "타석 접근과 장타 생산 방식은 분명한 결 차이가 있습니다."
                if any("단정하기 어렵습니다" not in line for line in approach_lines)
                and power_lines
                else "확인 가능한 범위 안에서만 차이를 읽는 편이 안전합니다."
            )
            summary_line = (
                f"{comparison_label} 기준으로 {player_pair}의 기록을 비교하면 "
                f"{productivity_summary}, {style_summary}"
            )
            if analysis.get("summary"):
                insight_lines.append(
                    f"- 내부 비교 요약은 `{analysis['summary']}` 기준으로 잡힙니다."
                )
            if any(token in query_lower for token in ["타석", "접근", "선구안"]):
                insight_lines.append(
                    "- 타석 접근 차이는 OBP, 볼넷 비율, 삼진 비율을 같이 봐야 과장 없이 읽을 수 있습니다."
                )
            if any(token in query_lower for token in ["장타", "홈런", "파워"]):
                insight_lines.append(
                    "- 장타력은 홈런 수 하나보다 SLG와 2루타 분포까지 함께 볼 때 해석이 안정적입니다."
                )

            if chat_mode:
                lines = [summary_line]
                if approach_lines:
                    lines.append(approach_lines[0])
                if power_lines:
                    lines.append(power_lines[0])
                if len(power_lines) > 1:
                    lines.append(power_lines[1])
                return "\n\n".join(lines[:4])

            detail_lines = (approach_lines[:2] + power_lines[:2]) or [
                "두 선수 모두 시즌 타격 데이터는 확인되지만, 세부 차이를 요약할 포인트가 아직 충분히 잡히지 않았습니다."
            ]
            if not table_rows:
                table_rows.append(
                    f"| OPS | {self._format_deterministic_metric(ops1)} | "
                    f"{self._format_deterministic_metric(ops2)} | 전체 생산성 비교 |"
                )
            insight_lines = insight_lines[:2] or [
                "- 비교 질문은 시즌을 고정하면 스타일 차이와 결과 차이를 분리해서 읽기 쉽습니다.",
                "- 같은 선수라도 통산과 단일 시즌의 결론이 달라질 수 있으니 목적에 맞게 구간을 고르는 편이 안전합니다.",
            ]
            return (
                "## 요약\n"
                f"{summary_line}\n\n"
                "## 상세 내역\n"
                f"{chr(10).join('- ' + line for line in detail_lines[:4])}\n\n"
                "## 핵심 지표\n"
                "| 항목 | "
                f"{player1_name} | {player2_name} | 해석 |\n"
                "| --- | --- | --- | --- |\n"
                f"{chr(10).join(table_rows[:4])}\n\n"
                "## 인사이트\n"
                f"{chr(10).join(insight_lines)}\n"
                "출처: DB 조회 결과"
            )

        if pitching1 and pitching2:
            era1 = _safe_float(_pick(pitching1, ["era", "career_era"]))
            era2 = _safe_float(_pick(pitching2, ["era", "career_era"]))
            whip1 = _safe_float(_pick(pitching1, ["whip", "career_whip"]))
            whip2 = _safe_float(_pick(pitching2, ["whip", "career_whip"]))
            strikeouts1 = _safe_float(
                _pick(pitching1, ["strikeouts", "total_strikeouts"])
            )
            strikeouts2 = _safe_float(
                _pick(pitching2, ["strikeouts", "total_strikeouts"])
            )
            innings1 = _safe_float(
                _pick(pitching1, ["innings_pitched", "total_innings_pitched"])
            )
            innings2 = _safe_float(
                _pick(pitching2, ["innings_pitched", "total_innings_pitched"])
            )

            era_leader = _leader_name(era1, era2, lower_is_better=True)
            whip_leader = _leader_name(whip1, whip2, lower_is_better=True)
            strikeout_leader = _leader_name(strikeouts1, strikeouts2)
            summary_line = (
                f"{comparison_label} 기준으로 {player_pair}의 기록을 비교하면 "
                f"실점 억제는 {era_leader or '두 선수'} 쪽, 이닝 소화와 탈삼진은 "
                f"{strikeout_leader or '두 선수'} 쪽이 조금 더 강하게 보입니다."
            )

            if chat_mode:
                lines = [summary_line]
                if era_leader:
                    lines.append(
                        f"ERA는 {era_leader} 쪽이 더 낮습니다 "
                        f"({player1_name} {self._format_deterministic_metric(era1)}, "
                        f"{player2_name} {self._format_deterministic_metric(era2)})."
                    )
                if whip_leader:
                    lines.append(
                        f"주자 관리도 WHIP 기준으로 {whip_leader} 쪽이 더 안정적입니다."
                    )
                return "\n\n".join(lines[:3])

            return (
                "## 요약\n"
                f"{summary_line}\n\n"
                "## 상세 내역\n"
                f"- ERA 기준 우세는 {era_leader or '동률'}입니다.\n"
                f"- WHIP 기준 우세는 {whip_leader or '동률'}입니다.\n"
                f"- 이닝/탈삼진은 {strikeout_leader or '동률'} 쪽이 조금 더 강합니다.\n\n"
                "## 핵심 지표\n"
                f"| 항목 | {player1_name} | {player2_name} | 해석 |\n"
                "| --- | --- | --- | --- |\n"
                f"| ERA | {self._format_deterministic_metric(era1)} | {self._format_deterministic_metric(era2)} | 실점 억제 |\n"
                f"| WHIP | {self._format_deterministic_metric(whip1)} | {self._format_deterministic_metric(whip2)} | 주자 관리 |\n"
                f"| 탈삼진 | {self._format_deterministic_metric(strikeouts1)} | {self._format_deterministic_metric(strikeouts2)} | 헛스윙 유도 |\n"
                f"| 이닝 | {self._format_deterministic_metric(innings1)} | {self._format_deterministic_metric(innings2)} | 소화 이닝 |\n\n"
                "## 인사이트\n"
                "- 투수 비교는 ERA와 WHIP의 방향이 같은지 먼저 보는 편이 안전합니다.\n"
                "- 탈삼진과 이닝이 함께 높으면 경기 지배력이 강한 타입으로 읽을 수 있습니다.\n"
                "출처: DB 조회 결과"
            )

        summary_line = (
            f"{comparison_label} 기준으로 {player_pair} 비교 데이터는 확보됐지만, "
            "타격/투구 세부 지표가 충분히 잡히지 않아 스타일 차이는 더 좁힌 질문에서 확실해집니다."
        )
        if chat_mode:
            return summary_line
        return (
            "## 요약\n"
            f"{summary_line}\n\n"
            "## 상세 내역\n"
            "- compare_players 결과는 확보됐습니다.\n"
            "- 다만 현재 payload만으로는 타격/투구 세부 차이를 더 깊게 분해하기 어렵습니다.\n\n"
            "## 핵심 지표\n"
            "| 항목 | 상태 |\n"
            "| --- | --- |\n"
            "| 비교 기준 | 확보 |\n"
            "| 세부 지표 | 일부 부족 |\n\n"
            "## 인사이트\n"
            "- 시즌, 포지션, 원하는 비교 축을 같이 주면 deterministic 비교 답변이 더 선명해집니다.\n"
            "- 예: `김도영과 문보경 2025 타석 접근 비교`처럼 좁히면 됩니다.\n"
            "출처: DB 조회 결과"
        )
