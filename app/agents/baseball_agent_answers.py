"""Deterministic & structured answer builder mixin for BaseballStatisticsAgent.

Extracted from `app/agents/baseball_agent.py` (PR 1) to isolate multi-player,
explainer, comparison, fast-path, and regulation chat answer builders while
preserving 100% API and monkeypatch compatibility via mixin inheritance.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from ..core.entity_extractor import extract_entities_from_query
from .planner_prompts import PLAYER_LLM_MULTI_NAME_CAP
from .tool_caller import ToolResult


class BaseballAgentAnswerMixin:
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

    def _build_known_explainer_answer(
        self,
        query: str,
        *,
        grounding_mode: str,
        source_tier: str,
    ) -> Optional[str]:
        del grounding_mode
        del source_tier
        query_lower = query.lower()

        if "babip" in query_lower:
            return (
                "BABIP는 인플레이된 타구가 안타가 될 비율을 보는 지표입니다.\n\n"
                "보통 홈런과 삼진처럼 수비가 개입하지 않는 결과는 빼고, 필드 안으로 들어간 타구가 얼마나 안타로 이어졌는지를 봅니다.\n\n"
                "즉 타자의 타구 질, 수비, 운이 함께 섞이는 지표라서 타율이나 장타율 같은 다른 기록과 같이 해석하는 게 중요합니다."
            )

        if "whip" in query_lower:
            return (
                "WHIP는 투수가 1이닝당 몇 명의 주자를 내보냈는지 보는 지표입니다.\n\n"
                "피안타와 볼넷으로 허용한 주자를 합쳐 투구 이닝으로 나누기 때문에, 값이 낮을수록 주자 허용이 적다는 뜻입니다.\n\n"
                "즉 평균자책점과 함께 보면 실점뿐 아니라 이닝마다 얼마나 깔끔하게 주자를 막았는지도 같이 판단할 수 있습니다."
            )

        if "qs" in query_lower:
            return (
                "QS는 선발투수가 6이닝 이상을 던지면서 3자책점 이하로 막았다는 뜻입니다.\n\n"
                "핵심은 선발이 최소 6이닝을 책임지고, 경기 운영을 무너뜨리지 않을 정도로 실점을 억제했는지를 보는 기준이라는 점입니다.\n\n"
                "즉 선발투수의 안정적인 기본 역할 수행 여부를 빠르게 확인할 때 자주 쓰는 지표로 이해하면 됩니다."
            )

        if (
            "부상자 명단" in query_lower
            or query_lower.strip() == "il"
            or " il " in f" {query_lower} "
        ):
            return (
                "IL은 부상 때문에 바로 경기에 뛰기 어려운 선수를 관리하는 부상자 명단 개념으로 이해하면 됩니다.\n\n"
                "팬 입장에서는 선수가 일시적으로 엔트리 운영에서 빠지고, 복귀 여부는 공식 엔트리 변동과 등록·말소 기록으로 확인한다고 보면 가장 정확합니다.\n\n"
                "다만 최소 말소 일수나 세부 운영 방식은 시즌 규정이 바뀔 수 있으니, 최종 확인은 해당 시즌 공식 공시와 운영 규정을 기준으로 보는 게 맞습니다."
            )

        if "체인지업" in query_lower:
            return (
                "체인지업은 직구와 비슷한 폼으로 던지지만 실제 구속은 더 느리게 들어오는 변화구입니다.\n\n"
                "타자는 직구 타이밍으로 스윙을 시작했다가 공이 늦게 들어오면 중심이 무너지기 쉬워서 헛스윙이나 약한 타구가 나오기 쉽습니다.\n\n"
                "즉 빠른 공처럼 보이게 속인 뒤 속도 차로 타이밍을 빼앗는 공이라고 보면 됩니다."
            )

        if (
            "wpa" in query_lower
            or "승리확률기여도" in query_lower
            or "승리 확률 기여도" in query_lower
        ):
            return (
                "WPA는 한 플레이가 팀의 승리 확률을 얼마나 올리거나 내렸는지 보여주는 지표입니다.\n\n"
                "같은 안타라도 9회 동점 상황에서 나온 안타는 승리 확률을 크게 바꾸기 때문에 WPA가 크게 오르고, 점수 차가 큰 상황의 안타는 변화폭이 작습니다.\n\n"
                "즉 단순 누적 기록이 아니라 경기 상황의 중요도까지 반영해서, 누가 결정적인 순간에 승리에 더 크게 기여했는지를 보는 지표라고 이해하면 됩니다."
            )

        if "히트앤런" in query_lower or "히트 앤 런" in query_lower:
            return (
                "히트앤런은 주자가 미리 스타트를 끊는 동시에 타자가 반드시 배트를 내 공을 맞혀 주자를 보내는 작전입니다.\n\n"
                "도루와 달리 타자가 스윙을 해야 한다는 점이 핵심이라서, 주자 진루를 돕는 대신 타자가 헛스윙하면 주자가 잡히기 쉽습니다.\n\n"
                "즉 수비를 흔들면서 주자를 적극적으로 움직이기 위한 고위험 작전이라고 이해하면 됩니다."
            )

        if "필승조" in query_lower:
            return (
                "필승조는 팀이 앞서 있을 때 승리를 지키기 위해 7회 이후 중요한 상황에 주로 투입하는 핵심 불펜입니다.\n\n"
                "보통 가장 믿는 셋업맨과 마무리투수, 또는 그 직전 구간을 맡는 투수들이 이 역할을 담당합니다.\n\n"
                "즉 접전 리드를 끝까지 지켜야 할 때 먼저 떠올리는 불펜 묶음이라고 보면 됩니다."
            )

        if (
            "단디" in query_lower
            or "쎄리" in query_lower
            or ("nc" in query_lower and "마스코트" in query_lower)
        ):
            return (
                "NC 다이노스의 대표 마스코트는 단디와 쎄리입니다.\n\n"
                "단디는 푸른색 티라노사우루스를 모티브로 한 캐릭터이고, 이름은 경상도 사투리로 '야무지게'라는 느낌에서 왔다고 이해하면 됩니다.\n\n"
                "쎄리는 목이 긴 브라키오사우루스 계열 이미지의 캐릭터로, 공을 세게 때리자는 의미를 담은 이름입니다.\n\n"
                "즉 NC는 공룡 구단 정체성을 살려 두 마스코트를 함께 쓰는 팀이라고 보면 됩니다."
            )

        if "프레이밍" in query_lower:
            return (
                "포수 프레이밍은 포수가 공을 받는 동작으로 볼과 스트라이크의 경계 판정을 더 유리하게 보이게 만드는 기술입니다.\n\n"
                "핵심은 스트라이크존 근처로 들어온 공을 포수가 최대한 자연스럽게 잡아 심판의 스트라이크 판정 가능성을 높이는 데 있습니다.\n\n"
                "즉 포수의 수비 기술이 스트라이크 판정에 간접적으로 영향을 줄 수 있는 영역이라고 이해하면 됩니다."
            )

        if "수비 시프트" in query_lower or (
            "시프트" in query_lower and "수비" in query_lower
        ):
            return (
                "수비 시프트는 타자의 타구 방향 성향에 맞춰 야수들의 수비 위치를 평소와 다르게 옮겨 두는 전술입니다.\n\n"
                "예를 들어 당겨 치는 타자라면 내야수나 외야수를 그 방향으로 더 붙여서 자주 가는 타구를 먼저 막으려는 의도가 큽니다.\n\n"
                "즉 타자별 타구 패턴을 보고 수비 위치를 조정해 안타 확률을 낮추는 전략이라고 이해하면 됩니다."
            )

        if "번트" in query_lower:
            return (
                "번트는 강하게 치지 않고 공을 짧게 죽여 주자를 진루시키거나 타자가 살아나가려는 타격입니다.\n\n"
                "희생번트는 타자 아웃을 감수하고 주자 진루를 얻는 선택이라서, 한 점이 중요한 상황에서 자주 검토됩니다.\n\n"
                "즉 번트는 아웃 하나와 주자 이동을 맞바꾸며 득점 기회를 설계하는 작전이라고 보면 됩니다."
            )

        if "병살타" in query_lower:
            return (
                "병살타가 치명적인 이유는 한 번의 타구로 아웃 2개가 동시에 나오기 쉽기 때문입니다.\n\n"
                "주자가 있는 상황에서 병살이 나오면 주자도 사라지고 타자도 아웃돼서, 순식간에 득점 기회가 크게 줄어듭니다.\n\n"
                "즉 공격 흐름이 끊기고 남은 이닝 아웃카운트 부담이 커져서, 좋은 찬스를 한 번에 잃는 결과가 되기 쉽습니다."
            )

        if "불펜 과부하" in query_lower:
            return (
                "불펜 과부하는 특정 불펜 투수들이 너무 자주 등판하거나 짧은 휴식으로 반복 투입돼 부담이 커진 상태를 뜻합니다.\n\n"
                "보통 최근 연투 횟수, 등판 간 휴식일, 특정 필승조에게 이닝이 몰리는지, 접전에서 같은 투수들이 계속 나오는지를 함께 봅니다.\n\n"
                "이 상태가 심해지면 구위와 제구가 떨어지고, 시즌 후반으로 갈수록 접전 운영이 흔들릴 가능성이 커집니다.\n\n"
                "즉 불펜 과부하는 한두 경기 결과보다도 불펜 운용이 특정 투수에게 얼마나 쏠려 있는지를 보고 판단한다고 이해하면 됩니다."
            )

        if "득점권 생산성" in query_lower:
            return (
                "득점권 생산성은 주자가 2루나 3루에 있을 때 팀이나 타자가 실제로 점수를 만들어내는 효율을 보는 개념입니다.\n\n"
                "단순 득점권 타율만 보는 것보다 적시타, 희생플라이, 병살 회피, 볼넷으로 이어지는 타석 내용까지 함께 보는 게 더 정확합니다.\n\n"
                "표본이 짧으면 운의 영향도 커지기 때문에, 시즌 전체 득점력이나 출루율, 장타력과 같이 놓고 해석해야 과대평가를 줄일 수 있습니다.\n\n"
                "즉 득점권 생산성은 찬스에서 얼마나 점수를 실속 있게 가져오느냐를 보는 지표라고 이해하면 됩니다."
            )

        if ("좌타자" in query_lower and "우타자" in query_lower) or (
            "좌타" in query_lower and "우타" in query_lower
        ):
            return (
                "좌타자와 우타자의 차이는 단순히 서는 방향만이 아니라 수비 시프트, 투수 매치업, 타구 방향, 주루 이점까지 경기 운영에 영향을 준다는 점에 있습니다.\n\n"
                "예를 들어 좌타자는 1루까지 한 걸음이 짧아 내야안타나 병살 회피에서 조금 유리할 수 있고, 우타자는 좌완·우완 상대 체감이나 밀어치기 패턴이 다르게 나타나기도 합니다.\n\n"
                "감독 입장에서는 상대 선발 유형, 불펜 좌우 조합, 구장 특성까지 함께 보면서 좌타·우타 배치를 조정합니다.\n\n"
                "즉 좌타자와 우타자 차이는 개인 습관의 문제가 아니라 라인업 구성과 매치업 전략에 직접 연결되는 요소라고 보면 됩니다."
            )

        if "투수 교체" in query_lower or "교체 타이밍" in query_lower:
            return (
                "투수 교체 타이밍은 보통 투수 구위가 떨어지는 신호와 경기 상황을 함께 보고 판단합니다.\n\n"
                "투구 수가 많아졌는지, 구속이나 제구가 흔들리는지, 같은 타순을 세 번째로 상대하는지처럼 투수 쪽 신호를 먼저 봅니다.\n\n"
                "여기에 점수 차, 주자 상황, 다음 타자 유형, 불펜 가용 여부까지 겹쳐서 지금 버티게 할지 바로 바꿀지를 정합니다.\n\n"
                "즉 한 가지 숫자만 보는 게 아니라 투수 컨디션과 경기 맥락을 같이 묶어 보는 게 일반적인 교체 기준이라고 이해하면 됩니다."
            )

        if "인필드 플라이" in query_lower:
            return (
                "인필드 플라이는 특정 상황의 내야 뜬공에 대해 타자를 자동 아웃으로 선언하는 규칙입니다.\n\n"
                "보통 무사나 1사에 주자 1, 2루 또는 만루일 때 내야수가 평범하게 처리할 수 있는 뜬공이면, 수비가 고의로 공을 떨어뜨려 이중 플레이를 노리지 못하게 타자 아웃을 먼저 선언합니다.\n\n"
                "즉 내야 뜬공 상황에서 수비의 편법을 막기 위해 타자 아웃을 바로 인정하는 보호 규칙이라고 이해하면 됩니다."
            )

        if "태그업" in query_lower:
            return (
                "태그업은 플라이볼이 잡힌 뒤 주자가 원래 있던 베이스를 다시 밟고 다음 베이스로 진루하는 플레이입니다.\n\n"
                "주자는 수비가 공을 잡기 전에 먼저 출발할 수는 있지만, 실제로 진루하려면 플라이가 잡힌 뒤 원래 베이스를 다시 터치해야 합니다.\n\n"
                "즉 플라이 아웃 상황에서 주자가 베이스를 다시 밟고 움직여야 합법적으로 진루할 수 있는 규칙이라고 보면 됩니다."
            )

        if "비디오 판독" in query_lower:
            return (
                "비디오 판독은 현장 판정이 애매한 장면을 영상으로 다시 확인해 바로잡는 절차입니다.\n\n"
                "대표적으로 홈런 여부, 세이프와 아웃 판정, 페어와 파울처럼 경기 결과에 직접 영향을 주는 플레이가 주요 판독 대상입니다.\n\n"
                "즉 핵심 장면의 판정을 더 정확하게 하기 위해 홈런과 아웃 여부 같은 상황을 다시 확인하는 제도라고 보면 됩니다."
            )

        if "승리투수" in query_lower or "승리 투수" in query_lower:
            return (
                "승리투수는 자기 팀이 리드를 잡아 최종적으로 승리한 경기에서 가장 직접적으로 승리에 기여한 투수에게 주어집니다.\n\n"
                "선발투수는 보통 5이닝 이상을 던져야 기본 승리 요건을 충족하고, 그보다 짧게 던졌다면 공식 기록원이 가장 효과적이었다고 판단한 구원투수가 승리투수가 될 수 있습니다.\n\n"
                "즉 선발투수의 5이닝 기준과 실제 승리 기여도를 함께 봐서 승리투수를 결정한다고 이해하면 됩니다."
            )

        if "보크" in query_lower:
            return (
                "보크는 투수가 주자를 속이거나 투구 동작 규정을 어겨 주자에게 진루권이 주어지는 반칙입니다.\n\n"
                "핵심은 투구 동작을 하다가 멈추거나, 견제 동작을 속이듯 가져가거나, 세트 포지션 규칙을 어기는 식으로 주자를 혼란스럽게 만드는 상황입니다.\n\n"
                "즉 주자가 있을 때 투수 동작의 합법성을 엄격하게 보는 규정이라고 이해하면 됩니다."
            )

        if "풀카운트" in query_lower:
            return (
                "풀카운트는 볼 3개, 스트라이크 2개가 된 상태를 말합니다.\n\n"
                "이 상황에서는 다음 공 하나로 볼넷이나 삼진, 인플레이 결과가 바로 갈릴 수 있어서 투수와 타자 모두 선택이 더 극단적으로 중요해집니다.\n\n"
                "주자가 있으면 보통 스타트를 끊기 쉬워서 타자는 맞히는 능력, 투수는 승부구 완성도가 특히 크게 작용합니다.\n\n"
                "즉 풀카운트는 한 공의 가치가 가장 커지는 대표적인 승부 카운트라고 이해하면 됩니다."
            )

        if "라인드라이브" in query_lower and "뜬공" in query_lower:
            return (
                "라인드라이브 성향과 뜬공 성향의 차이는 타구 각도와 그에 따른 결과 기대값에서 갈립니다.\n\n"
                "라인드라이브는 낮고 강하게 뻗는 타구라 안타로 이어질 확률이 비교적 높고, 뜬공은 멀리 보내면 장타나 홈런이 될 수 있지만 평범하면 아웃으로 끝나기 쉽습니다.\n\n"
                "그래서 같은 타구 질이라도 선수 유형에 따라 라인드라이브는 안정적인 출루, 뜬공은 장타 잠재력 쪽으로 해석하는 경우가 많습니다.\n\n"
                "즉 라인드라이브는 안타 생산성, 뜬공은 장타 위험과 보상을 함께 가진 타구 성향이라고 보면 됩니다."
            )

        if "낫아웃" in query_lower:
            return (
                "낫아웃은 삼진이 나왔더라도 포수가 공을 완전히 포구하지 못하면 타자가 1루로 뛸 수 있는 규정입니다.\n\n"
                "보통 1루가 비어 있거나 2아웃일 때 성립하고, 포수가 공을 제대로 잡으면 그대로 삼진 아웃으로 끝납니다.\n\n"
                "즉 삼진이 곧바로 플레이 종료를 뜻하는 게 아니라, 포구 여부에 따라 타자가 살아날 수 있는 예외 규정입니다."
            )

        if "아웃카운트" in query_lower:
            return (
                "야구에서 한 이닝 공격은 3아웃이 되면 끝나고 공수 교대가 일어납니다.\n\n"
                "3아웃 구조 덕분에 공격 기회가 너무 짧지도 길지도 않게 유지되고, 이닝마다 흐름과 전략이 분명하게 나뉩니다.\n\n"
                "즉 3아웃은 한 팀의 공격 단위를 끊어 이닝과 공수 교대 리듬을 만드는 기본 규칙이라고 보면 됩니다."
            )

        if "대표 라이벌" in query_lower or (
            "라이벌" in query_lower and "매치업" in query_lower
        ):
            return (
                "KBO에서 대표 라이벌 매치업으로 가장 자주 거론되는 건 두산과 LG의 잠실 라이벌입니다.\n\n"
                "같은 잠실구장을 쓰고 수도권 팬층이 겹쳐서 경기 자체의 긴장감과 화제성이 꾸준히 큰 편입니다.\n\n"
                "그 밖에 롯데와 삼성 같은 영남권 맞대결, 롯데와 KIA처럼 인기 구단끼리 붙는 전통 대진도 자주 라이벌전으로 언급됩니다.\n\n"
                "다만 KBO가 공식적으로 몇 쌍만 딱 지정한 구조는 아니라서, 시대와 성적에 따라 팬들이 체감하는 대표 라이벌은 조금씩 달라질 수 있습니다."
            )

        return None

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

    def _build_fast_path_answer(
        self, query: str, tool_results: List[ToolResult], chat_mode: bool = False
    ) -> Optional[str]:
        """Fast-path 팀 질문은 LLM 없이 DB 결과만으로 즉시 답변을 생성합니다."""
        for result in tool_results:
            if not result.success or not isinstance(result.data, dict):
                continue
            data = result.data
            if "batting_stats" in data or "pitching_stats" in data:
                if chat_mode:
                    answer = self._build_player_stats_chat_answer(data)
                else:
                    answer = self._build_player_stats_answer(data)
                if answer:
                    return answer

        summary_data: Dict[str, Any] = {}
        advanced_data: Dict[str, Any] = {}
        recent_data: Dict[str, Any] = {}

        for result in tool_results:
            if not result.success or not isinstance(result.data, dict):
                continue
            data = result.data
            if "top_batters" in data or "top_pitchers" in data:
                summary_data = data
            if "metrics" in data or "fatigue_index" in data:
                advanced_data = data
            if "games" in data and data.get("team_name") and "date" not in data:
                recent_data = data

        team_name = summary_data.get("team_name") or advanced_data.get("team_name")
        year = summary_data.get("year") or advanced_data.get("year")
        if not team_name or not year:
            return None

        top_batters = summary_data.get("top_batters") or []
        top_pitchers = summary_data.get("top_pitchers") or []
        metrics = advanced_data.get("metrics") or {}
        batting = metrics.get("batting") or {}
        pitching = metrics.get("pitching") or {}
        rankings = advanced_data.get("rankings") or {}
        fatigue_index = advanced_data.get("fatigue_index") or {}
        league_averages = advanced_data.get("league_averages") or {}
        recent_form = self._summarize_recent_team_games(recent_data, team_name)

        query_lower = query.lower()
        direct_metric_answer = self._build_team_metric_fast_path_answer(
            query,
            team_name,
            year,
            batting,
            pitching,
            rankings,
        )
        if direct_metric_answer:
            return direct_metric_answer

        unavailable_topics = []
        if "상대 전적" in query_lower or "상대전적" in query_lower:
            unavailable_topics.append("상대 전적")
        if "실책" in query_lower or "수비" in query_lower:
            unavailable_topics.append("실책/수비")
        if "큰 경기" in query_lower:
            unavailable_topics.append("클러치/큰 경기")

        ops = batting.get("ops")
        avg = batting.get("avg")
        total_hr = batting.get("total_hr")
        avg_era = pitching.get("avg_era")
        qs_rate = pitching.get("qs_rate")
        era_rank = pitching.get("era_rank")
        ops_rank = rankings.get("batting_ops")
        bullpen_share = fatigue_index.get("bullpen_share")
        bullpen_load_rank = fatigue_index.get("bullpen_load_rank")
        league_bullpen_share = league_averages.get("bullpen_share")

        summary_line = (
            f"{year}년 {team_name}는 "
            f"팀 OPS {ops if ops is not None else '확인 불가'}, "
            f"평균자책 {avg_era if avg_era is not None else '확인 불가'} 기준으로 보면 "
            "지금 전력 흐름은 읽힙니다."
        )

        if (
            "가을야구" in query_lower
            or "플레이오프" in query_lower
            or "플옵" in query_lower
        ):
            summary_line = (
                f"{year}년 {team_name}는 타격 순위 {ops_rank or '확인 불가'}, "
                f"평균자책 관련 지표 {era_rank or '확인 불가'} 수준이라 "
                "가을야구 경쟁력은 충분하지만 마운드 안정성이 핵심 변수입니다."
            )
        elif "불펜" in query_lower or "필승조" in query_lower:
            summary_line = (
                f"{year}년 {team_name} 불펜 비중은 {bullpen_share or '확인 불가'}로 "
                f"리그 평균 {league_bullpen_share or '확인 불가'} 대비 비교가 가능하며, "
                "현재는 불펜 의존도와 선발 이닝 소화력이 같이 봐야 하는 상태입니다."
            )
        elif "선발" in query_lower:
            summary_line = (
                f"{year}년 {team_name} 선발진은 QS 비율 {qs_rate or '확인 불가'}, "
                f"평균자책 {avg_era if avg_era is not None else '확인 불가'} 기준으로 보면 "
                "완전히 불안정하다고 보긴 어렵지만 꾸준함은 더 확인이 필요합니다."
            )
        elif recent_form and any(
            token in query_lower
            for token in ["최근", "흐름", "폼", "페이스", "5경기", "10경기"]
        ):
            summary_line = (
                f"{year}년 {team_name}는 최근 {recent_form['sample_size']}경기 "
                f"{recent_form['record_text']} 흐름이고, "
                f"불펜 비중 {bullpen_share or '확인 불가'}까지 같이 보면 "
                "상승세인지 버티는 흐름인지 더 분명하게 읽힙니다."
            )
        elif (
            "타선" in query_lower
            or "득점" in query_lower
            or "침묵" in query_lower
            or "터질" in query_lower
        ):
            summary_line = (
                f"{year}년 {team_name} 타선은 팀 OPS {ops if ops is not None else '확인 불가'}, "
                f"팀 타율 {avg if avg is not None else '확인 불가'}, 홈런 {total_hr if total_hr is not None else '확인 불가'} 기준으로 "
                "전체 화력 방향은 확인되지만, 경기별 득점 변동성은 추가 경기 로그가 있어야 더 정확합니다."
            )

        starter_names = [
            pitcher.get("player_name")
            for pitcher in top_pitchers
            if pitcher.get("role") == "starter" and pitcher.get("player_name")
        ][:2]

        if chat_mode:
            chat_lines = [summary_line]

            if top_batters:
                batter = top_batters[0]
                batter_name = batter.get("player_name", "주축 타자")
                chat_lines.append(
                    f"타선 쪽에서는 {batter_name}{self._select_subject_particle(batter_name)} "
                    f"OPS {batter.get('ops', '확인 불가')} / 홈런 {batter.get('home_runs', '확인 불가')}로 중심을 잡고 있습니다."
                )
            if len(top_batters) > 1:
                batter2 = top_batters[1]
                batter2_name = batter2.get("player_name", "주축 타자")
                chat_lines.append(
                    f"옆에서는 {batter2_name}{self._select_subject_particle(batter2_name)} "
                    f"타율 {batter2.get('avg', '확인 불가')} / OPS {batter2.get('ops', '확인 불가')}로 받쳐주고 있습니다."
                )
            if starter_names:
                starter_label = ", ".join(starter_names)
                chat_lines.append(
                    f"선발 쪽은 {starter_label} 중심으로 보고 있고, QS 비율은 {qs_rate or '확인 불가'}입니다."
                )
            elif top_pitchers:
                pitcher = top_pitchers[0]
                pitcher_name = pitcher.get("player_name", "핵심 투수")
                chat_lines.append(
                    f"마운드는 {pitcher_name}{self._select_subject_particle(pitcher_name)} "
                    f"ERA {pitcher.get('era', '확인 불가')} / WHIP {pitcher.get('whip', '확인 불가')}로 중심을 잡고 있습니다."
                )
            if bullpen_share or bullpen_load_rank:
                chat_lines.append(
                    f"불펜 비중은 {bullpen_share or '확인 불가'}이고, 과부하 순위는 {bullpen_load_rank or '확인 불가'}라서 "
                    "불펜 부담도 같이 봐야 합니다."
                )
            if recent_form:
                recent_line = (
                    f"최근 {recent_form['sample_size']}경기 흐름은 {recent_form['record_text']}이고, "
                    f"가장 가까운 경기들은 {recent_form['recent_preview']} 쪽입니다."
                )
                if recent_form.get("streak_text"):
                    recent_line += (
                        f" 지금은 {recent_form['streak_text']} 흐름으로도 읽힙니다."
                    )
                chat_lines.append(recent_line)
            if unavailable_topics:
                chat_lines.append(
                    f"{', '.join(unavailable_topics)} 세부 항목은 이 요약 경로에서 별도 판정하지 않고, "
                    "최근 흐름·선발·불펜·타선 지표 중심으로 읽겠습니다."
                )

            if ops_rank and era_rank:
                chat_lines.append(
                    f"숫자만 놓고 보면 타격은 {ops_rank}, 마운드는 {era_rank}라서 한쪽이 완전히 무너진 팀으로 보긴 어렵습니다."
                )
            elif ops is not None or avg_era is not None:
                chat_lines.append(
                    "지금 단계에서는 완전한 붕괴보다는 기복 관리가 더 중요한 팀으로 보입니다."
                )

            if bullpen_share and league_bullpen_share:
                chat_lines.append(
                    f"불펜 비중 {bullpen_share}는 리그 평균 {league_bullpen_share}와 비교하면서 계속 보는 게 좋겠습니다."
                )

            return "\n\n".join(chat_lines[:6])

        detail_lines = []
        if top_batters:
            batter = top_batters[0]
            detail_lines.append(
                f"- 타선 핵심 타자는 **{batter.get('player_name', '주축 타자')}**이고, OPS {batter.get('ops', '확인 불가')} / 홈런 {batter.get('home_runs', '확인 불가')} 수준입니다."
            )
        if len(top_batters) > 1:
            batter2 = top_batters[1]
            detail_lines.append(
                f"- 보조 화력은 **{batter2.get('player_name', '주축 타자')}**이 받치고 있고, 타율 {batter2.get('avg', '확인 불가')} / OPS {batter2.get('ops', '확인 불가')} 수준입니다."
            )
        if starter_names:
            detail_lines.append(
                f"- 선발 축은 **{', '.join(starter_names)}** 중심으로 보이며, QS 비율은 {qs_rate or '확인 불가'}입니다."
            )
        elif top_pitchers:
            pitcher = top_pitchers[0]
            detail_lines.append(
                f"- 마운드 중심은 **{pitcher.get('player_name', '핵심 투수')}**이고, ERA {pitcher.get('era', '확인 불가')} / WHIP {pitcher.get('whip', '확인 불가')}입니다."
            )
        if bullpen_share or bullpen_load_rank:
            detail_lines.append(
                f"- 불펜 비중은 {bullpen_share or '확인 불가'}, 과부하 순위는 {bullpen_load_rank or '확인 불가'}로 집계됩니다."
            )
        if recent_form:
            recent_detail = (
                f"- 최근 {recent_form['sample_size']}경기는 {recent_form['record_text']} 흐름이고, "
                f"직전 경기 묶음은 {recent_form['recent_preview']} 기준으로 확인됩니다."
            )
            if recent_form.get("streak_text"):
                recent_detail += f" 현재는 {recent_form['streak_text']} 흐름입니다."
            detail_lines.append(recent_detail)
        if unavailable_topics:
            detail_lines.append(
                f"- 질문의 핵심인 **{', '.join(unavailable_topics)}** 직접 데이터는 현재 fast-path 도구셋에 없어 여기서는 추정하지 않았습니다."
            )
        detail_lines = detail_lines[:4]
        if not detail_lines:
            detail_lines.append(
                "- 현재 확보된 DB 결과 기준으로 팀 전력의 큰 흐름만 확인 가능하며, 세부 원인 분해는 제한적입니다."
            )

        table_rows = [
            ("팀 타율", avg if avg is not None else "확인 불가", "타선 정확도"),
            (
                "팀 OPS",
                ops if ops is not None else "확인 불가",
                f"리그 순위 {ops_rank or '확인 불가'}",
            ),
            (
                "선발 QS 비율",
                qs_rate or "확인 불가",
                f"평균자책 {avg_era if avg_era is not None else '확인 불가'}",
            ),
            (
                "불펜 비중",
                bullpen_share or "확인 불가",
                f"리그 평균 {league_bullpen_share or '확인 불가'}",
            ),
            (
                "최근 흐름",
                recent_form["record_text"] if recent_form else "확인 불가",
                (
                    recent_form.get("streak_text", "최근 경기 추세")
                    if recent_form
                    else "최근 경기 추세"
                ),
            ),
        ]

        insight_lines = []
        if ops_rank and era_rank:
            insight_lines.append(
                f"- 타격은 {ops_rank}, 마운드는 {era_rank} 기준이라 한쪽으로 완전히 무너진 전력은 아닙니다."
            )
        elif ops is not None or avg_era is not None:
            insight_lines.append(
                "- 현재 확인 가능한 범위에서는 타선과 마운드 둘 다 완전한 붕괴보다는 기복 관리가 더 중요해 보입니다."
            )
        if bullpen_share and league_bullpen_share:
            insight_lines.append(
                f"- 불펜 비중 {bullpen_share}는 리그 평균 {league_bullpen_share}와 비교해 운용 부담을 판단할 수 있는 지점입니다."
            )
        if unavailable_topics:
            insight_lines.append(
                "- 실책, 상대 전적, 큰 경기 대응력처럼 세부 맥락이 필요한 항목은 전용 도구를 붙이면 더 정확해집니다."
            )
        if not insight_lines:
            insight_lines.append(
                "- 현재 도구 결과만으로는 기본 전력 흐름까지는 확인 가능하지만 세부 원인 진단은 제한적입니다."
            )
        insight_lines = insight_lines[:2]

        table_text = "\n".join(
            f"| {label} | {value} | {meaning} |" for label, value, meaning in table_rows
        )

        return (
            "## 요약\n"
            f"{summary_line}\n\n"
            "## 상세 내역\n" + "\n".join(detail_lines) + "\n\n## 핵심 지표\n"
            "| 항목 | 수치 | 해석 |\n"
            "| --- | --- | --- |\n"
            f"{table_text}\n\n"
            "## 인사이트\n" + "\n".join(insight_lines) + "\n\n출처: DB 조회 결과"
        )

    def _build_regulation_chat_answer(
        self, query: str, data: Dict[str, Any]
    ) -> Optional[str]:
        """
        KBO 규정 관련 답변을 생성합니다.

        기존의 하드코딩된 일반 답변 대신 None을 반환하여 에이전트 외부의
        RAG 파이프라인이 검색 결과를 바탕으로 유연하게 답변할 수 있도록 합니다.
        """
        query_lower = query.lower()
        regulations = data.get("regulations", [])
        if not isinstance(regulations, list):
            regulations = []

        if any(
            keyword in query_lower
            for keyword in ["엔트리", "등록일수", "말소", "부상자", "il"]
        ):
            if any(keyword in query_lower for keyword in ["부상자", "il"]):
                return (
                    "부상자 명단은 선수 상태가 바뀌었을 때 엔트리에서 빠지고 다시 복귀하는 흐름으로 이해하면 됩니다.\n\n"
                    "지금 붙은 규정 기준으로도 핵심은 선수 기록 페이지의 등록·말소 일수와 공식 등록 현황을 함께 보는 쪽에 가깝습니다.\n\n"
                    "최소 일수나 세부 분류처럼 숫자로 잘라 말해야 하는 부분은 시즌 운영 규정이 바뀔 수 있어서, 최신 시즌 공지와 규정 원문을 같이 보는 게 안전합니다."
                )
            return (
                "엔트리 등록일수와 말소 일수는 선수 기록 페이지와 공식 등록 현황에서 확인하는 흐름으로 이해하면 됩니다.\n\n"
                "지금 잡힌 규정도 선수별 등록/말소 내역을 먼저 보고, 세부 운영 기준은 시즌 공지와 규정 원문으로 다시 대조하라는 방향에 가깝습니다.\n\n"
                "즉, 기록실에서 일수와 등·말소 내역을 확인하고, 최신 시즌 규정으로 숫자 기준을 한 번 더 맞춰보는 방식이 가장 안전합니다."
            )

        if "abs" in query_lower or "자동 투구 판정" in query_lower:
            return (
                "ABS는 공의 궤적이 스트라이크존을 통과했는지 추적 시스템으로 판정하는 자동 투구 판정 시스템입니다.\n\n"
                "핵심은 심판의 육안만으로 볼·스트라이크를 판단하는 대신, 시스템이 스트라이크존 통과 여부를 일관되게 계산해 준다는 점입니다.\n\n"
                "즉 타자별 기준 스트라이크존과 투구 궤적 데이터를 결합해 판정 정확도와 일관성을 높이는 방식으로 이해하면 됩니다."
            )

        if "타이브레이크" in query_lower:
            return (
                "타이브레이크는 연장전에서 승부를 빨리 가리기 위해 공격 시작을 무사 1,2루로 두는 제도입니다.\n\n"
                "핵심은 연장 이닝마다 주자를 미리 두고 시작해서 득점 가능성을 높이고, 경기 시간이 과도하게 길어지는 걸 줄이는 데 있습니다.\n\n"
                "즉 일반 이닝처럼 빈 베이스에서 시작하는 연장이 아니라, 무사 1,2루라는 특수 조건에서 시작하는 연장전 규정으로 보면 됩니다."
            )

        if "와일드카드" in query_lower:
            return (
                "KBO 포스트시즌 와일드카드는 정규시즌 4위와 5위가 맞붙어 준플레이오프 진출팀을 가리는 단계입니다.\n\n"
                "핵심은 정규시즌 4위 팀이 1승 어드밴티지를 안고 시작하고, 5위 팀은 시리즈를 뒤집으려면 연속으로 이겨야 한다는 점입니다.\n\n"
                "즉 정규시즌 순위 우위를 반영해 4위가 더 유리한 조건에서 출발하는 포스트시즌 관문이라고 이해하면 됩니다."
            )

        if "연장전" in query_lower:
            return (
                "연장전은 9회까지 승부가 나지 않았을 때 이어서 치르는 추가 이닝입니다.\n\n"
                "KBO 1군 정규시즌은 12회까지 진행하고도 승패가 안 갈리면 무승부로 끝내는 것이 기본입니다.\n\n"
                "즉 일반적으로는 9회 이후에도 승부를 이어가되, 정규시즌은 12회가 끝나면 더 하지 않고 종료한다고 보면 됩니다."
            )

        if "지명타자" in query_lower:
            return (
                "지명타자 제도는 투수 대신 타석에 서는 전담 타자를 두는 제도입니다.\n\n"
                "지명타자는 공격에서는 타격만 맡고 수비 포지션은 소화하지 않으므로, 투수 타석을 공격력 좋은 선수로 대체하는 효과가 있습니다.\n\n"
                "즉 투수의 타석 부담을 줄이고 타선 생산력을 높이기 위한 제도로 이해하면 됩니다."
            )

        if "사구" in query_lower and "고의4구" in query_lower:
            return (
                "사구는 투구가 타자의 몸에 맞아 1루에 나가는 경우이고, 고의4구는 투수가 의도적으로 타자를 볼넷으로 내보내는 경우입니다.\n\n"
                "사구는 몸에 맞는 공이라는 접촉이 핵심이고, 고의4구는 접촉 없이 볼넷을 허용한다는 점이 가장 큰 차이입니다.\n\n"
                "즉 결과는 둘 다 타자가 1루로 나간다는 점에서 비슷하지만, 사유와 판정 방식은 분명히 다릅니다."
            )

        if "낫아웃" in query_lower:
            return (
                "낫아웃은 삼진이 나왔더라도 포수가 공을 완전히 포구하지 못하면 타자가 1루로 뛸 수 있는 규정입니다.\n\n"
                "보통 1루가 비어 있거나 2아웃일 때 성립하고, 포수가 공을 제대로 잡으면 그대로 삼진 아웃으로 끝납니다.\n\n"
                "즉 삼진이 곧바로 플레이 종료를 뜻하는 게 아니라, 포구 여부에 따라 타자가 살아날 수 있는 예외 규정으로 이해하면 됩니다."
            )

        if "스트라이크존" in query_lower:
            return (
                "스트라이크존은 홈플레이트 위를 통과한 공이 타자의 무릎과 어깨 기준 높이 사이를 지났는지로 판단합니다.\n\n"
                "핵심은 공이 단순히 가운데로 왔는지가 아니라, 홈플레이트 폭 안과 타자 신체 기준 높이를 함께 충족했는지 보는 데 있습니다.\n\n"
                "즉 홈플레이트 위를 지나면서 무릎에서 어깨 부근 사이 높이를 통과한 공이 기본적인 스트라이크존이라고 이해하면 됩니다."
            )

        if "비디오 판독" in query_lower:
            return (
                "비디오 판독은 현장 판정이 애매한 플레이를 영상으로 다시 확인해 바로잡는 절차입니다.\n\n"
                "대표적으로 홈런 여부, 세이프와 아웃 판정, 페어와 파울, 포스나 태그 상황처럼 경기 결과에 직접 영향을 주는 장면이 주요 대상입니다.\n\n"
                "즉 육안으로 확신하기 어려운 핵심 플레이를 영상으로 다시 확인해 판정을 정정하는 제도라고 보면 됩니다."
            )

        if any(keyword in query_lower for keyword in ["외국인 선수", "외국인선수"]):
            return (
                "외국인 선수 규정은 등록과 출전 기준을 시즌별 운영 규정으로 확인하는 쪽이 가장 안전합니다.\n\n"
                "지금 붙은 문서도 세부 제한을 단정하기보다, 시즌별 규정 변경 공지와 리그 운영 규정을 우선 보라고 정리하고 있습니다.\n\n"
                "즉 숫자나 보유 한도를 바로 잘라 말하기보다, 해당 시즌 공식 공지와 규정・자료실 문서를 같이 보는 방식으로 이해하면 됩니다."
            )

        if any(
            keyword in query_lower
            for keyword in ["육성선수", "육성 선수", "군보류", "임의해지", "특수 신분"]
        ):
            return (
                "육성선수나 군보류, 임의해지처럼 특수 신분 선수는 공시 상태와 시즌별 선수 등록 규정을 같이 보는 게 핵심입니다.\n\n"
                "지금 잡힌 규정 기준으로도 정식 선수 전환 여부나 복귀 가능 여부는 구단 공시와 시즌별 등록 규정으로 확인하라는 방향에 가깝습니다.\n\n"
                "즉 선수 상태가 어떻게 공시됐는지 먼저 보고, 세부 복귀 조건이나 전환 기준은 최신 시즌 규정으로 다시 맞춰보는 방식이 가장 안전합니다."
            )

        lines: List[str] = []
        for regulation in regulations[:2]:
            content = (
                regulation.get("content")
                or regulation.get("summary")
                or regulation.get("description")
                or regulation.get("text")
                or ""
            )
            cleaned = re.sub(r"[#*_`>-]+", " ", str(content))
            cleaned = re.sub(r"\s+", " ", cleaned).strip()
            cleaned = re.sub(
                r"^(?:KBO\s+)?[^.]{0,80}?(?:개요|해설|스토리라인)\s+",
                "",
                cleaned,
            )
            cleaned = re.sub(
                r"^(?:이 문서는|챗봇은)\s+[^.]+?\.\s*",
                "",
                cleaned,
            )
            cleaned = re.sub(r"^세부 조항\s*", "", cleaned)
            if cleaned:
                lines.append(self._shorten_chat_excerpt(cleaned))

        if not lines:
            return None
        lines.append(
            "예외 조항까지 보려면 규정 이름을 조금 더 좁혀서 다시 물어보는 편이 정확합니다."
        )
        return "\n\n".join(lines[:4])
