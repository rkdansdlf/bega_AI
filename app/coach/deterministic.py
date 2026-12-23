"""Deterministic short-circuit gate and response assembly for AI Coach.

Extracted from ``app/routers/coach.py``. Re-exported from there so existing
callers and tests keep working unchanged. Helpers that still live in the router
are looked up on it at call time, which avoids a circular import.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..core.coach_grounding import CoachFactSheet
from ..core.coach_validator import CoachResponse
from .evidence_assessment import (
    _has_balanced_tool_coverage,
    _has_confirmed_lineup_details,
    _is_completed_review,
    _normalize_game_status_bucket,
)
from .evidence_collector import _normalize_name_token
from .models import GameEvidence


def _finalize_deterministic_metrics(
    metrics: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    from ..routers import coach as _coach

    for metric in metrics:
        if isinstance(metric, dict):
            metric["value"] = _coach._compact_key_metric_value(metric.get("value"))
    return metrics[:5]


def _should_short_circuit_to_deterministic_response(
    *,
    request_mode: str,
    fact_sheet: CoachFactSheet,
    game_status_bucket: str = "UNKNOWN",
    grounding_reasons: Optional[List[str]] = None,
    resolved_focus: Optional[List[str]] = None,
    tool_results: Optional[Dict[str, Any]] = None,
    evidence: Optional[GameEvidence] = None,
) -> bool:
    from ..routers import coach as _coach

    if request_mode == _coach.COACH_REQUEST_MODE_AUTO:
        return True
    if _coach._is_manual_recent_form_fast_path_eligible(request_mode, resolved_focus):
        return True
    # 경기 예측(SCHEDULED manual_detail)에서도 LLM을 호출한다.
    # 과거에는 선발·라인업이 모두 미확정이면 무조건 deterministic 으로 단락했으나,
    # 미래 경기는 거의 항상 라인업 미발표라 예측이 결정론 boilerplate 로 고정됐다.
    # 라인업/선발 미확정 자체로는 단락하지 않고, 아래의 데이터 충분성 게이트
    # (균형 커버리지 + 최소 fact 수)가 LLM 호출 여부를 결정하도록 위임한다.
    # 미발표 라인업 환각은 _sanitize_scheduled_unconfirmed_lineup_entities,
    # validate_response_against_fact_sheet, _scheduled_output_guard_reasons 가 방어한다.
    if (
        not _coach._coach_llm_completed_manual_review_enabled()
        and _coach._is_completed_manual_review_request(
            request_mode,
            game_status_bucket=game_status_bucket,
        )
    ):
        return True
    # 팀 균형: away 가 있는데 한 팀만 tool 커버 → 비대칭 근거로 LLM 환각 위험 → deterministic.
    if (
        tool_results is not None
        and evidence is not None
        and not _has_balanced_tool_coverage(tool_results, evidence)
    ):
        return True
    # 최소 근거: 실데이터 fact 가 너무 적으면 LLM 호출이 무의미 → deterministic.
    if fact_sheet.supported_fact_count < _coach.COACH_MIN_LLM_FACT_COUNT:
        return True
    return fact_sheet.supported_fact_count <= 0


def _should_use_team_level_scheduled_fallback(evidence: GameEvidence) -> bool:
    return _normalize_game_status_bucket(
        evidence.game_status_bucket
    ) == "SCHEDULED" and not _has_confirmed_lineup_details(evidence)


def _completed_focus_fallback_summary(
    evidence: Optional[GameEvidence],
    focus: str,
    *,
    salt: Optional[str] = None,
) -> str:
    from ..routers import coach as _coach

    variants = _coach.COMPLETED_FOCUS_FALLBACK_VARIANTS.get(focus)
    if not variants:
        return _coach.FOCUS_SECTION_GENERIC_SUMMARIES.get(
            focus, "확인 가능한 실데이터 기준으로 추가 근거가 제한적입니다."
        )
    index = _coach._stable_completed_copy_index(evidence, salt or focus, len(variants))
    return variants[index]


def _build_deterministic_headline(
    evidence: GameEvidence,
    tool_results: Dict[str, Any],
) -> str:
    from ..routers import coach as _coach

    review_mode = _is_completed_review(evidence)
    clutch_moments = _coach._clutch_moments(tool_results)
    review_summary_item = (
        _coach._primary_review_summary_item(evidence) if review_mode else None
    )
    result_scoreline = _coach._completed_scoreline_text(evidence)
    result_winner = _coach._completed_winner_name(evidence)
    if evidence.stage_label != "REGULAR" and evidence.series_state:
        series_score_text = _coach._series_score_text(evidence)
        series_context_label = (
            _coach._series_context_label(evidence) or evidence.round_display
        )
        if review_mode and result_scoreline:
            if result_winner:
                return (
                    f"{series_context_label} {result_scoreline} 경기, "
                    f"{result_winner} 승리 리뷰"
                )
            if _coach._completed_game_is_draw(evidence):
                return f"{series_context_label} {result_scoreline} 무승부 리뷰"
        if series_score_text:
            return f"{series_score_text}, {series_context_label}"
        return f"{series_context_label}, {evidence.away_team_name}-{evidence.home_team_name}"
    if review_mode and result_winner and review_summary_item:
        return f"{result_winner} 승리, {review_summary_item}"
    if review_mode and result_winner and result_scoreline:
        return f"{result_scoreline} 경기, {result_winner} 승리 리뷰"
    if review_mode and _coach._completed_game_is_draw(evidence) and result_scoreline:
        return f"{result_scoreline} 무승부, 데이터 기반 경기 리뷰"
    if review_mode and clutch_moments:
        top_moment = clutch_moments[0]
        batter_name = _normalize_name_token(top_moment.get("batter_name")) or "승부처"
        return (
            f"{batter_name}의 {top_moment.get('inning_label', '핵심 장면')}, "
            f"{evidence.away_team_name}-{evidence.home_team_name} 경기 리뷰"
        )
    if review_mode and review_summary_item:
        return (
            f"{review_summary_item}, "
            f"{evidence.away_team_name}-{evidence.home_team_name} 경기 리뷰"
        )
    live_mode = _normalize_game_status_bucket(evidence.game_status_bucket) == "LIVE"
    if evidence.home_pitcher or evidence.away_pitcher:
        suffix = (
            "경기 리뷰"
            if review_mode
            else ("진행 중 경기 브리핑" if live_mode else "승부처 해석")
        )
        return (
            f"{evidence.away_pitcher or evidence.away_team_name} vs "
            f"{evidence.home_pitcher or evidence.home_team_name}, "
            f"{suffix}"
        )
    if review_mode:
        return f"{evidence.away_team_name} vs {evidence.home_team_name}, 데이터 기반 경기 리뷰"
    if live_mode:
        return f"{evidence.away_team_name} vs {evidence.home_team_name}, 진행 중 경기 브리핑"
    return f"{evidence.away_team_name} vs {evidence.home_team_name}, 데이터 기반 코치 브리핑"


def _build_deterministic_markdown(
    evidence: GameEvidence,
    tool_results: Dict[str, Any],
    resolved_focus: Optional[List[str]] = None,
    grounding_warnings: Optional[List[str]] = None,
) -> str:
    from ..routers import coach as _coach

    if _should_use_team_level_scheduled_fallback(evidence):
        analysis = _coach._build_scheduled_team_level_deterministic_analysis(
            evidence, tool_results
        )
        sections: List[str] = []

        snapshot_lines = _coach._build_scheduled_team_level_snapshot_lines(
            evidence, tool_results
        )
        if snapshot_lines:
            sections.append("## 경기 전 스냅샷")
            sections.extend(snapshot_lines)

        if resolved_focus:
            for focus in resolved_focus:
                header = _coach._focus_section_header(
                    focus, evidence.game_status_bucket
                )
                if not header:
                    continue
                sections.append(header)
                sections.append(
                    f"- {_coach._scheduled_team_level_focus_summary(focus, evidence, tool_results)}"
                )

        sections.append("## 코치 판단")
        sections.append(f"- {analysis.get('verdict') or analysis.get('summary')}")

        if analysis.get("why_it_matters"):
            sections.append("## 왜 중요한가")
            sections.extend(f"- {item}" for item in analysis["why_it_matters"])

        if analysis.get("swing_factors"):
            sections.append("## 승부 스윙 포인트")
            sections.extend(f"- {item}" for item in analysis["swing_factors"])

        if analysis.get("watch_points"):
            sections.append("## 체크 포인트")
            sections.extend(f"- {item}" for item in analysis["watch_points"])

        if analysis.get("uncertainty"):
            sections.append("## 불확실성")
            sections.extend(f"- {item}" for item in analysis["uncertainty"])

        return _coach._truncate_text_naturally(
            "\n".join(sections),
            max_length=1500,
            preserve_newlines=True,
        )

    review_mode = _is_completed_review(evidence)
    analysis = _coach._build_deterministic_analysis(evidence, tool_results)
    sections: List[str] = []

    if _normalize_game_status_bucket(evidence.game_status_bucket) == "SCHEDULED":
        snapshot_lines = _coach._build_scheduled_team_level_snapshot_lines(
            evidence, tool_results
        )
        if snapshot_lines:
            sections.append("## 경기 전 스냅샷")
            sections.extend(snapshot_lines)

    if resolved_focus:
        for focus in resolved_focus:
            header = _coach._focus_section_header(focus, evidence.game_status_bucket)
            if not header:
                continue
            sections.append(header)
            if review_mode:
                sections.append(
                    f"- {_coach._completed_review_focus_summary(focus, evidence, tool_results, grounding_warnings=grounding_warnings)}"
                )

    sections.append("## 결과 진단" if review_mode else "## 코치 판단")
    sections.append(f"- {analysis.get('verdict') or analysis.get('summary')}")

    if analysis.get("why_it_matters"):
        sections.append("## 결과를 가른 이유" if review_mode else "## 왜 중요한가")
        sections.extend(f"- {item}" for item in analysis["why_it_matters"])

    if analysis.get("swing_factors"):
        sections.append("## 실제 전환점" if review_mode else "## 승부 스윙 포인트")
        sections.extend(f"- {item}" for item in analysis["swing_factors"])

    if analysis.get("watch_points"):
        sections.append("## 다시 볼 장면" if review_mode else "## 체크 포인트")
        sections.extend(f"- {item}" for item in analysis["watch_points"])

    if analysis.get("uncertainty"):
        sections.append("## 해석 한계" if review_mode else "## 불확실성")
        sections.extend(f"- {item}" for item in analysis["uncertainty"])

    return _coach._truncate_text_naturally(
        "\n".join(sections),
        max_length=1500,
        preserve_newlines=True,
    )


def _build_deterministic_coach_response(
    evidence: GameEvidence,
    tool_results: Dict[str, Any],
    resolved_focus: Optional[List[str]] = None,
    grounding_warnings: Optional[List[str]] = None,
) -> Dict[str, Any]:
    from ..routers import coach as _coach

    analysis = _coach._build_deterministic_analysis(evidence, tool_results)
    coach_note_parts: List[str] = []
    if analysis.get("verdict"):
        _coach._append_distinct_note_part(coach_note_parts, str(analysis["verdict"]))
    if analysis.get("swing_factors"):
        _coach._append_distinct_note_part(
            coach_note_parts, str(analysis["swing_factors"][0])
        )
    if analysis.get("risks"):
        _coach._append_distinct_note_part(
            coach_note_parts, str(analysis["risks"][0]["description"])
        )
    if evidence.stage_label != "REGULAR" and evidence.series_state:
        _coach._append_distinct_note_part(
            coach_note_parts,
            evidence.series_state.summary_text(
                evidence.home_team_name, evidence.away_team_name
            ),
        )
    if not coach_note_parts:
        _coach._append_distinct_note_part(
            coach_note_parts,
            (
                "확인된 실데이터 기준으로는 결과를 가른 운영 장면과 득점 연결 구간을 함께 복기해야 합니다."
                if _is_completed_review(evidence)
                else "확인된 실데이터 기준으로는 최근 흐름과 정규시즌 베이스라인을 함께 봐야 합니다."
            ),
        )

    response = CoachResponse(
        headline=_build_deterministic_headline(evidence, tool_results),
        sentiment="neutral",
        key_metrics=_coach._build_deterministic_metrics(evidence, tool_results),
        analysis=analysis,
        detailed_markdown=_build_deterministic_markdown(
            evidence,
            tool_results,
            resolved_focus,
            grounding_warnings=grounding_warnings,
        ),
        coach_note=_coach._build_compact_coach_note(coach_note_parts),
    )
    return response.model_dump()
