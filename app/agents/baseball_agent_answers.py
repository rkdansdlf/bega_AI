"""Deterministic & structured answer builder mixin for BaseballStatisticsAgent.

Extracted from `app/agents/baseball_agent.py` (PR 1) to isolate multi-player,
explainer, comparison, fast-path, and regulation chat answer builders while
preserving 100% API and monkeypatch compatibility via mixin inheritance.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from .tool_caller import ToolResult


from .baseball_agent_answers_explainer import BaseballAgentExplainerAnswerMixin
from .baseball_agent_answers_player import BaseballAgentPlayerAnswerMixin


class BaseballAgentAnswerMixin(
    BaseballAgentExplainerAnswerMixin,
    BaseballAgentPlayerAnswerMixin,
):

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
