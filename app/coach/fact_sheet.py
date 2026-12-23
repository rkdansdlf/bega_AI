"""Coach fact-sheet assembly, completed-game review summaries, and Korean text helpers.

Extracted from ``app/routers/coach.py``. Re-exported from ``app/routers/coach.py``
so existing callers and tests keep working unchanged with zero circular imports.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set

from ..core.coach_grounding import CoachFactSheet, extend_numeric_tokens
from ..core.coach_validator import MAX_KEY_METRIC_VALUE_LENGTH
from ..observability.metrics import AI_COACH_LLM_SKIP_TOTAL
from .cache import COACH_OCI_MAPPING_DEGRADED_ERROR_CODE
from .evidence_assessment import (
    COACH_ANALYSIS_TYPE_PREVIEW,
    COACH_ANALYSIS_TYPE_REVIEW,
    COACH_STARTER_ANNOUNCEMENT_PENDING_CODE,
    _coach_now_kst,
    _has_confirmed_lineup_details,
    _is_completed_review,
    _normalize_analysis_type,
    _normalize_game_status_bucket,
    _normalize_raw_game_status,
)
from .evidence_collector import _clean_summary_text, _normalize_name_token
from .models import GameEvidence, GameEvidenceAssessment

if TYPE_CHECKING:
    from ..contracts.stream_requests import CoachAnalyzeRequest as AnalyzeRequest

logger = logging.getLogger("app.routers.coach")

COACH_REQUEST_MODE_AUTO = "auto_brief"
COACH_GROUNDING_REASON_MESSAGES: Dict[str, str] = {
    "missing_game_context": "경기 기본 맥락이 충분하지 않아 보수적으로 해석합니다.",
    "missing_starters": "선발 정보가 완전하지 않아 선발 관련 표현을 제한합니다.",
    COACH_STARTER_ANNOUNCEMENT_PENDING_CODE: "공식 선발 발표 전이라 선발 맞대결은 발표 이후 보강합니다.",
    "missing_lineups": "라인업이 확정되지 않아 타순 관련 단정은 피합니다.",
    "missing_summary": "경기 요약 근거가 부족해 최근 활약 서술을 제한합니다.",
    "missing_metadata": "경기 메타데이터가 부족해 일부 맥락 표현이 제한됩니다.",
    "missing_series_context": "시리즈 전황 근거가 부족해 포스트시즌 맥락을 단정하지 않습니다.",
    "missing_clutch_moments": "WPA 기반 승부처 데이터가 부족합니다.",
    "focus_data_unavailable": "요청한 focus 근거가 부족해 확인 가능한 항목만 분석하거나 보수 요약으로 전환합니다.",
    "unsupported_entity_name": "확인된 엔티티 밖의 선수명이 감지되어 보수 요약으로 전환했습니다.",
    "unsupported_entity_name_sanitized": "근거에 없는 선수명은 일반 표현으로 정리해 확인 가능한 범위만 반영했습니다.",
    "unsupported_numeric_claim": "근거 fact sheet에 없는 수치가 감지되어 보수 요약으로 전환했습니다.",
    "unsupported_numeric_claim_sanitized": "근거에 없는 수치는 일반 표현으로 정리해 확인 가능한 범위만 반영했습니다.",
    "empty_response": "LLM 응답에 실질적인 분석 내용이 없어 재시도 또는 보수 요약으로 전환했습니다.",
    "unconfirmed_starter_claim": "선발 미확정 경기에서 확정 표현이 감지되어 보수 요약으로 전환했습니다.",
    "unconfirmed_lineup_claim": "라인업 미발표 경기에서 확정 표현이 감지되어 보수 요약으로 전환했습니다.",
    "unconfirmed_series_claim": "시리즈 맥락 부족 상태에서 확정 표현이 감지되어 보수 요약으로 전환했습니다.",
    "scheduled_output_guard_fallback": "예정 경기 응답에 리뷰 또는 확정 표현이 감지되어 근거 기반 보수 생성으로 전환했습니다.",
    "llm_parse_failed": "LLM 응답 형식이 불안정해 보수 요약으로 전환했습니다.",
    COACH_OCI_MAPPING_DEGRADED_ERROR_CODE: "팀 매핑 조회가 일시적으로 불안정해 재연결 또는 마지막 정상 스냅샷으로 이어갔습니다.",
}
COACH_CONTEXTUAL_FACT_LABELS = {
    "매치업",
    "경기 날짜",
    "경기 상태",
    "리그 구분",
    "구장",
    "시작 시각",
    "날씨",
}


def _matchup_is_partial(matchup: Dict[str, Any]) -> bool:
    return bool((matchup or {}).get("series_state_partial"))


def _recent_summary(team_data: Dict[str, Any]) -> Dict[str, Any]:
    return team_data.get("recent", {}).get("summary", {}) if team_data else {}


def _advanced_metrics(team_data: Dict[str, Any]) -> Dict[str, Any]:
    return team_data.get("advanced", {}) if team_data else {}


def _grounding_reason_message(code: str) -> str:
    return COACH_GROUNDING_REASON_MESSAGES.get(
        code,
        "근거 범위를 벗어난 표현이 감지되어 보수적으로 처리합니다.",
    )


def _normalize_grounding_reasons(codes: List[str]) -> List[str]:
    return [code for code in dict.fromkeys(code for code in codes if code)]


def _merge_grounding_warnings(
    warnings: List[str],
    reasons: List[str],
) -> List[str]:
    merged = list(warnings)
    for code in reasons:
        message = _grounding_reason_message(code)
        if message not in merged:
            merged.append(message)
    return merged


def _log_coach_stream_meta(
    payload: Dict[str, Any],
    *,
    game_id: Optional[str],
) -> None:
    llm_skip_reason = str(payload.get("llm_skip_reason") or "").strip()
    if llm_skip_reason:
        AI_COACH_LLM_SKIP_TOTAL.labels(
            reason=llm_skip_reason,
            request_mode=str(payload.get("request_mode") or "unknown"),
            analysis_type=str(payload.get("analysis_type") or "unknown"),
        ).inc()
    logger.info(
        "[Coach Meta] request_mode=%s game_id=%s cache_state=%s validation_status=%s "
        "generation_mode=%s llm_skip_reason=%s cached=%s in_progress=%s data_quality=%s supported_fact_count=%s "
        "grounding_reasons=%s grounding_warnings=%s used_evidence=%s resolved_focus=%s "
        "missing_focus_sections=%s",
        payload.get("request_mode"),
        game_id,
        payload.get("cache_state"),
        payload.get("validation_status"),
        payload.get("generation_mode"),
        payload.get("llm_skip_reason"),
        payload.get("cached"),
        payload.get("in_progress"),
        payload.get("data_quality"),
        payload.get("supported_fact_count"),
        payload.get("grounding_reasons"),
        payload.get("grounding_warnings"),
        payload.get("used_evidence"),
        payload.get("resolved_focus"),
        payload.get("missing_focus_sections"),
    )


def _build_fact_line(label: str, value: Optional[str]) -> Optional[str]:
    clean_value = _clean_summary_text(value)
    if not clean_value:
        return None
    return f"{label}: {clean_value}"


def _count_substantive_facts(fact_lines: List[str]) -> int:
    """보일러플레이트(구장/날씨/날짜 등)를 제외한 실 야구 근거 fact 수.

    supported_fact_count(=프론트 'N개 실데이터 근거' 신호)가 항상 존재하는 맥락 라벨로
    부풀지 않도록 substantive 라인만 센다.
    """
    return sum(
        1
        for line in fact_lines
        if line.split(":", 1)[0].strip() not in COACH_CONTEXTUAL_FACT_LABELS
    )


def _safe_int_value(value: Any, default: int = 0) -> int:
    try:
        if value is None:
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def _extract_tool_player_stats(item: Dict[str, Any]) -> str:
    if not isinstance(item, dict):
        return ""
    stats: List[str] = []
    for key in ("ops", "avg", "era", "whip"):
        value = item.get(key)
        if value is None:
            continue
        try:
            if key in {"ops", "avg"}:
                stats.append(f"{key.upper()} {float(value):.3f}")
            else:
                stats.append(f"{key.upper()} {float(value):.2f}")
        except (TypeError, ValueError):
            stats.append(f"{key.upper()} {value}")
    for key, suffix in (
        ("home_runs", "HR"),
        ("rbi", "RBI"),
        ("wins", "승"),
        ("losses", "패"),
    ):
        value = item.get(key)
        if value is None:
            continue
        stats.append(f"{value}{suffix}")
    return ", ".join(stats[:3])


def _player_form_signals(team_data: Dict[str, Any], key: str) -> List[Dict[str, Any]]:
    signals = team_data.get("player_form_signals", {}) if team_data else {}
    values = signals.get(key, []) if isinstance(signals, dict) else []
    return [item for item in values if isinstance(item, dict)]


def _best_form_signal(team_data: Dict[str, Any], key: str) -> Optional[Dict[str, Any]]:
    signals = sorted(
        _player_form_signals(team_data, key),
        key=lambda item: float(item.get("form_score") or -1.0),
        reverse=True,
    )
    return signals[0] if signals else None


def _team_form_score(team_data: Dict[str, Any]) -> Optional[float]:
    scores: List[float] = []
    for key in ("batters", "pitchers"):
        signal = _best_form_signal(team_data, key)
        score = signal.get("form_score") if signal else None
        if score is None:
            continue
        try:
            scores.append(float(score))
        except (TypeError, ValueError):
            continue
    if not scores:
        return None
    return sum(scores) / len(scores)


def _form_status_label(value: Optional[str]) -> str:
    mapping = {
        "hot": "상승",
        "steady": "보합",
        "cold": "하락",
        "insufficient": "표본 부족",
    }
    return mapping.get(str(value or ""), "보합")


def _form_status_trend_label(value: Optional[str]) -> str:
    mapping = {
        "hot": "상승세",
        "steady": "보합세",
        "cold": "하락세",
        "insufficient": "표본 부족",
    }
    return mapping.get(str(value or ""), "보합세")


def _format_form_signal_fact(signal: Dict[str, Any]) -> str:
    player_name = _normalize_name_token(signal.get("player_name")) or "선수 미상"
    form_score = signal.get("form_score")
    score_text = (
        f"{float(form_score):.1f}"
        if isinstance(form_score, (int, float))
        else str(form_score or "데이터 부족")
    )
    season_metrics = signal.get("season_metrics", {}) or {}
    recent_metrics = signal.get("recent_metrics", {}) or {}
    clutch_metrics = signal.get("clutch_metrics", {}) or {}
    if "wrc_plus" in season_metrics:
        return (
            f"폼 {_form_status_label(signal.get('form_status'))}, 점수 {score_text}, "
            f"시즌 wRC+ {season_metrics.get('wrc_plus', '데이터 부족')}, "
            f"OPS+ {season_metrics.get('ops_plus', '데이터 부족')}, "
            f"최근 OPS {recent_metrics.get('ops', '데이터 부족')}, "
            f"최근 WPA/PA {clutch_metrics.get('recent_wpa_per_pa', '데이터 부족')}"
        )
    return (
        f"폼 {_form_status_label(signal.get('form_status'))}, 점수 {score_text}, "
        f"시즌 ERA+ {season_metrics.get('era_plus', '데이터 부족')}, "
        f"FIP+ {season_metrics.get('fip_plus', '데이터 부족')}, "
        f"최근 ERA {recent_metrics.get('era', '데이터 부족')}, "
        f"WPA 허용/BF {clutch_metrics.get('recent_wpa_allowed_per_bf', '데이터 부족')}"
    )


def _clutch_moments(tool_results: Dict[str, Any]) -> List[Dict[str, Any]]:
    clutch = tool_results.get("clutch_moments", {}) or {}
    moments = clutch.get("moments", []) if isinstance(clutch, dict) else []
    return [item for item in moments if isinstance(item, dict)]


def _format_clutch_fact(moment: Dict[str, Any]) -> str:
    player_name = _normalize_name_token(moment.get("batter_name")) or "타자 미상"
    return (
        f"{moment.get('inning_label', '이닝 미상')}, "
        f"{moment.get('outs', 0)}사, "
        f"주자 {moment.get('bases_before', '-')}, "
        f"{player_name}, WPA {moment.get('wpa_delta_pct', '데이터 부족')}%p, "
        f"{moment.get('description', '설명 없음')}"
    )


SUMMARY_CLUTCH_KEYWORDS = (
    "결승",
    "끝내기",
    "역전",
    "동점",
    "쐐기",
    "세이브",
    "홀드",
)


def _summary_item_is_clutch_like(item: Optional[str]) -> bool:
    normalized = _clean_summary_text(item)
    if not normalized:
        return False
    return any(keyword in normalized for keyword in SUMMARY_CLUTCH_KEYWORDS)


def _primary_review_summary_item(evidence: GameEvidence) -> Optional[str]:
    prioritized: Optional[str] = None
    fallback: Optional[str] = None
    for raw_item in evidence.summary_items:
        item = _clean_summary_text(raw_item)
        if not item:
            continue
        if fallback is None:
            fallback = item
        if _summary_item_is_clutch_like(item):
            prioritized = item
            break
    return prioritized or fallback


def _completed_scoreline_text(evidence: GameEvidence) -> Optional[str]:
    if evidence.away_score is None or evidence.home_score is None:
        return None
    return (
        f"{evidence.away_team_name} {int(evidence.away_score)} / "
        f"{evidence.home_team_name} {int(evidence.home_score)}"
    )


def _completed_winner_code(evidence: GameEvidence) -> Optional[str]:
    explicit = str(evidence.winning_team_code or "").strip().upper()
    if explicit:
        return explicit
    if evidence.home_score is None or evidence.away_score is None:
        return None
    if int(evidence.home_score) == int(evidence.away_score):
        return None
    return (
        str(evidence.home_team_code or "").strip().upper()
        if int(evidence.home_score) > int(evidence.away_score)
        else str(evidence.away_team_code or "").strip().upper()
    )


def _completed_winner_name(evidence: GameEvidence) -> Optional[str]:
    explicit = _normalize_name_token(evidence.winning_team_name)
    if explicit:
        return explicit
    winner_code = _completed_winner_code(evidence)
    if not winner_code:
        return None
    if winner_code == str(evidence.home_team_code or "").strip().upper():
        return evidence.home_team_name
    if winner_code == str(evidence.away_team_code or "").strip().upper():
        return evidence.away_team_name
    return None


def _completed_loser_name(evidence: GameEvidence) -> Optional[str]:
    winner_code = _completed_winner_code(evidence)
    if not winner_code:
        return None
    if winner_code == str(evidence.home_team_code or "").strip().upper():
        return evidence.away_team_name
    if winner_code == str(evidence.away_team_code or "").strip().upper():
        return evidence.home_team_name
    return None


def _completed_game_is_draw(evidence: GameEvidence) -> bool:
    if evidence.home_score is None or evidence.away_score is None:
        return False
    return int(evidence.home_score) == int(evidence.away_score)


def _completed_result_margin(evidence: GameEvidence) -> Optional[int]:
    if evidence.home_score is None or evidence.away_score is None:
        return None
    return abs(int(evidence.home_score) - int(evidence.away_score))


def _completed_result_metric(evidence: GameEvidence) -> Optional[Dict[str, Any]]:
    scoreline = _completed_scoreline_text(evidence)
    if not scoreline:
        return None
    if _completed_game_is_draw(evidence):
        return {
            "label": "경기 결과",
            "value": f"{scoreline} 무승부",
            "status": "warning",
            "trend": "neutral",
            "is_critical": True,
        }
    winner_name = _completed_winner_name(evidence)
    if not winner_name:
        return {
            "label": "최종 스코어",
            "value": scoreline,
            "status": "warning",
            "trend": "neutral",
            "is_critical": True,
        }
    return {
        "label": "최종 스코어",
        "value": f"{scoreline} ({winner_name} 승)",
        "status": "good",
        "trend": "neutral",
        "is_critical": True,
    }


def _build_completed_review_why_it_matters(
    evidence: GameEvidence,
    *,
    winner_name: Optional[str],
    loser_name: Optional[str],
    result_margin: Optional[int],
    review_summary_item: Optional[str],
    review_summary_is_clutch: bool,
    clutch_moments: List[Dict[str, Any]],
    predicted_edge_team: Optional[str],
    home_name: str,
    away_name: str,
    home_recent_games: int,
    away_recent_games: int,
    home_run_diff: int,
    away_run_diff: int,
    home_bullpen: Optional[float],
    away_bullpen: Optional[float],
) -> List[str]:
    if _completed_game_is_draw(evidence):
        return [
            "승패는 갈리지 않았고, 득점 연결과 실점 억제가 비슷한 수준으로 맞섰습니다."
        ]

    reasons: List[str] = []
    if winner_name and loser_name:
        if clutch_moments:
            if result_margin == 1:
                reasons.append(
                    f"{winner_name}는 고레버리지 기회를 끝까지 지켜내며 결과를 만들었습니다."
                )
            else:
                reasons.append(
                    f"{winner_name}는 고레버리지 기회를 득점 흐름으로 연결하며 주도권을 잡았습니다."
                )
        elif review_summary_item:
            if review_summary_is_clutch:
                reasons.append(
                    f"{winner_name}는 '{review_summary_item}' 장면을 득점으로 연결했습니다."
                )
            else:
                reasons.append(
                    f"{winner_name}는 '{review_summary_item}' 장면에서 경기 흐름을 묶었습니다."
                )
        elif isinstance(result_margin, int):
            if result_margin == 1:
                reasons.append(
                    f"{winner_name}는 한 점 차 접전에서 마지막 득점 연결로 앞섰습니다."
                )
            elif result_margin <= 3:
                reasons.append(
                    f"{winner_name}는 중반 이후 추가 득점으로 {loser_name}의 추격을 끊었습니다."
                )
            else:
                reasons.append(
                    f"{winner_name}는 초중반부터 점수 차를 벌리며 {loser_name}의 운영 부담을 키웠습니다."
                )

    if winner_name and predicted_edge_team:
        if predicted_edge_team == winner_name:
            reasons.append(
                f"사전 지표의 {winner_name} 우세가 실제 결과로 이어졌습니다."
            )
        else:
            reasons.append(
                f"사전 지표는 {predicted_edge_team} 쪽이었지만, 실제 경기는 {winner_name}가 뒤집었습니다."
            )

    if (
        winner_name
        and home_recent_games >= 2
        and away_recent_games >= 2
        and home_run_diff != away_run_diff
    ):
        recent_edge_team = home_name if home_run_diff > away_run_diff else away_name
        if recent_edge_team == winner_name:
            reasons.append(
                f"최근 득실 흐름의 우세도 {winner_name} 쪽에서 유지됐습니다."
            )
        else:
            reasons.append(
                f"최근 득실 흐름은 {recent_edge_team} 쪽이었지만, 결과는 {winner_name}가 가져갔습니다."
            )
    elif (
        winner_name
        and home_bullpen
        and away_bullpen
        and abs(home_bullpen - away_bullpen) >= 3.0
    ):
        fresher_team = home_name if home_bullpen < away_bullpen else away_name
        if fresher_team == winner_name:
            reasons.append(
                f"불펜 부담이 더 낮았던 {winner_name}가 후반 운영 폭을 지켰습니다."
            )
        else:
            reasons.append(
                f"불펜 부담 지표는 {fresher_team} 쪽이 나았지만, 실제 경기는 {winner_name}가 상쇄했습니다."
            )

    if not reasons and winner_name and loser_name:
        reasons.append(
            f"{winner_name}가 중요한 득점 구간을 한 번 더 살리며 결과를 만들었습니다."
        )
    return reasons[:3]


def _summary_text_key(value: Optional[str]) -> str:
    text = _clean_summary_text(value)
    if not text:
        return ""
    return re.sub(r"[\s\.\,\!\?\"'`·:;()\[\]\-_/]+", "", text)


def _summary_texts_overlap(left: Optional[str], right: Optional[str]) -> bool:
    left_key = _summary_text_key(left)
    right_key = _summary_text_key(right)
    if not left_key or not right_key:
        return False
    return left_key == right_key or left_key in right_key or right_key in left_key


def _build_completed_review_turning_point_verdict(
    *,
    winner_name: Optional[str],
    top_moment: Optional[Dict[str, Any]],
    review_summary_item: Optional[str],
    review_summary_is_clutch: bool,
) -> str:
    subject = f"{winner_name} 승리의 분기점은 " if winner_name else "실제 분기점은 "
    if top_moment:
        inning_label = (
            _normalize_name_token(top_moment.get("inning_label")) or "핵심 이닝"
        )
        return f"{subject}{inning_label} 승부처 대응이었습니다."
    if review_summary_item:
        if review_summary_is_clutch:
            return (
                f"{subject}'{review_summary_item}' 장면을 리드로 연결한 구간이었습니다."
            )
        return f"{subject}'{review_summary_item}' 전후 운영이었습니다."
    return f"{subject}득점 연결 뒤 흐름을 지킨 운영이었습니다."


def _build_completed_review_watch_point(
    *,
    top_moment: Optional[Dict[str, Any]],
    review_summary_item: Optional[str],
) -> str:
    if top_moment:
        return "해당 승부처 직전 배터리 선택과 주자 운영을 다시 볼 필요가 있습니다."
    if review_summary_item:
        return f"'{review_summary_item}' 직전 주자 상황과 투수 교체 선택을 다시 볼 필요가 있습니다."
    return "리드를 만든 직후 투수 교체와 주자 운영이 어떻게 이어졌는지 다시 볼 필요가 있습니다."


def _append_distinct_note_part(parts: List[str], candidate: Optional[str]) -> None:
    text = _clean_summary_text(candidate)
    if not text:
        return

    normalized = re.sub(r"\s+", " ", text).strip().rstrip(".!?")
    if not normalized:
        return

    for existing in parts:
        existing_normalized = re.sub(r"\s+", " ", existing).strip().rstrip(".!?")
        if (
            normalized == existing_normalized
            or normalized in existing_normalized
            or existing_normalized in normalized
        ):
            return

    parts.append(text)


def _build_compact_coach_note(parts: List[str], *, max_length: int = 220) -> str:
    selected: List[str] = []
    selected_keys: List[str] = []
    for part in parts:
        sentence = _ensure_sentence(part)
        if not sentence:
            continue
        sentence_key = re.sub(r"\s+", " ", sentence).strip().rstrip(".!?")
        if any(
            sentence_key == existing_key
            or sentence_key in existing_key
            or existing_key in sentence_key
            for existing_key in selected_keys
        ):
            continue

        candidate = " ".join([*selected, sentence]).strip()
        if len(candidate) > max_length and selected:
            break

        selected.append(sentence)
        selected_keys.append(sentence_key)
        if len(selected) >= 2 and len(candidate) >= max_length * 0.7:
            break

    if not selected:
        return ""
    return _truncate_text_naturally(" ".join(selected), max_length=max_length)


def _append_team_comparison_fact_lines(
    fact_lines: List[str],
    numeric_tokens: Set[str],
    tool_results: Dict[str, Any],
    home_name: str,
    away_name: str,
) -> None:
    """홈 vs 원정 핵심 지표를 한 줄 대비 형식으로 추가합니다.

    LLM이 두 팀 수치를 따로 읽고 요약하는 대신 직접 비교하도록
    "홈 X vs 원정 Y (우위 ±Z)" 형태의 fact line을 생성합니다.
    """
    home_data = tool_results.get("home", {}) or {}
    away_data = tool_results.get("away", {}) or {}
    home_adv = _advanced_metrics(home_data)
    away_adv = _advanced_metrics(away_data)
    home_recent = _recent_summary(home_data)
    away_recent = _recent_summary(away_data)

    # OPS 대비
    home_ops_raw = home_adv.get("metrics", {}).get("batting", {}).get("ops")
    away_ops_raw = away_adv.get("metrics", {}).get("batting", {}).get("ops")
    if home_ops_raw is not None and away_ops_raw is not None:
        try:
            h = float(home_ops_raw)
            a = float(away_ops_raw)
            diff = h - a
            edge_label = (
                f"{home_name} +{diff:.3f}"
                if diff >= 0
                else f"{away_name} +{abs(diff):.3f}"
            )
            fact = _build_fact_line(
                "OPS 대비",
                f"{home_name} {h:.3f} vs {away_name} {a:.3f} ({edge_label})",
            )
            if fact:
                fact_lines.append(fact)
                extend_numeric_tokens([fact], numeric_tokens)
        except (TypeError, ValueError):
            pass

    # 최근 흐름 대비
    if home_recent and away_recent:
        hw = _safe_int_value(home_recent.get("wins"))
        hl = _safe_int_value(home_recent.get("losses"))
        hd = _safe_int_value(home_recent.get("run_diff"))
        aw = _safe_int_value(away_recent.get("wins"))
        al = _safe_int_value(away_recent.get("losses"))
        ad = _safe_int_value(away_recent.get("run_diff"))
        h_str = f"{hw}승{hl}패 득실{'+' if hd >= 0 else ''}{hd}"
        a_str = f"{aw}승{al}패 득실{'+' if ad >= 0 else ''}{ad}"
        fact = _build_fact_line(
            "최근 흐름 대비",
            f"{home_name} {h_str} vs {away_name} {a_str}",
        )
        if fact:
            fact_lines.append(fact)
            extend_numeric_tokens([fact], numeric_tokens)

    # 불펜 비중 대비
    home_bs = home_adv.get("fatigue_index", {}).get("bullpen_share")
    away_bs = away_adv.get("fatigue_index", {}).get("bullpen_share")
    if home_bs is not None and away_bs is not None:
        league_avg = home_adv.get("league_averages", {}).get("bullpen_share")
        avg_str = f" 리그평균 {league_avg}%" if league_avg is not None else ""
        fact = _build_fact_line(
            "불펜 비중 대비",
            f"{home_name} {home_bs}% vs {away_name} {away_bs}%{avg_str}",
        )
        if fact:
            fact_lines.append(fact)
            extend_numeric_tokens([fact], numeric_tokens)


def _append_team_fact_lines(
    fact_lines: List[str],
    numeric_tokens: Set[str],
    tool_results: Dict[str, Any],
    team_key: str,
    team_name: str,
) -> None:
    team_data = tool_results.get(team_key, {}) or {}
    recent = _recent_summary(team_data)
    advanced = _advanced_metrics(team_data)
    summary = team_data.get("summary", {}) or {}

    if recent:
        recent_games = (
            _safe_int_value(recent.get("wins"))
            + _safe_int_value(recent.get("losses"))
            + _safe_int_value(recent.get("draws"))
        )
        draws_text = (
            f" {_safe_int_value(recent.get('draws'))}무" if recent.get("draws") else ""
        )
        fact = _build_fact_line(
            f"{team_name} 최근 흐름",
            (
                f"{recent.get('wins', 0)}승 {recent.get('losses', 0)}패"
                f"{draws_text}, "
                f"득실 {'+' if _safe_int_value(recent.get('run_diff')) >= 0 else ''}{_safe_int_value(recent.get('run_diff'))}, "
                f"샘플 {recent_games}경기"
            ),
        )
        if fact:
            fact_lines.append(fact)
            extend_numeric_tokens([fact], numeric_tokens)

    batting_metrics = advanced.get("metrics", {}).get("batting", {}) or {}
    ops_value = batting_metrics.get("ops")
    if ops_value is not None:
        try:
            ops_text = f"{float(ops_value):.3f}"
        except (TypeError, ValueError):
            ops_text = str(ops_value)
        fact = _build_fact_line(f"{team_name} 정규시즌 OPS", ops_text)
        if fact:
            fact_lines.append(fact)
            extend_numeric_tokens([fact], numeric_tokens)

    bullpen_share = advanced.get("fatigue_index", {}).get("bullpen_share")
    if bullpen_share:
        fact = _build_fact_line(f"{team_name} 불펜 비중", str(bullpen_share))
        if fact:
            fact_lines.append(fact)
            extend_numeric_tokens([fact], numeric_tokens)

    top_batters = summary.get("top_batters", [])[:2]
    for player in top_batters:
        player_name = _normalize_name_token(player.get("player_name"))
        if not player_name:
            continue
        stats_text = _extract_tool_player_stats(player)
        fact = _build_fact_line(f"{team_name} 주요 타자 {player_name}", stats_text)
        if fact:
            fact_lines.append(fact)
            extend_numeric_tokens([fact], numeric_tokens)

    top_pitchers = summary.get("top_pitchers", [])[:2]
    for player in top_pitchers:
        player_name = _normalize_name_token(player.get("player_name"))
        if not player_name:
            continue
        stats_text = _extract_tool_player_stats(player)
        fact = _build_fact_line(f"{team_name} 주요 투수 {player_name}", stats_text)
        if fact:
            fact_lines.append(fact)
            extend_numeric_tokens([fact], numeric_tokens)

    for signal_key, label in (("batters", "폼 타자"), ("pitchers", "폼 투수")):
        signal = _best_form_signal(team_data, signal_key)
        if not signal:
            continue
        player_name = _normalize_name_token(signal.get("player_name"))
        if not player_name:
            continue
        fact = _build_fact_line(
            f"{team_name} {label} {player_name}",
            _format_form_signal_fact(signal),
        )
        if fact:
            fact_lines.append(fact)
            extend_numeric_tokens([fact], numeric_tokens)


def _format_starter_pitcher_stats_summary(
    team_name: str,
    pitcher_name: str,
    stats: Optional[Dict[str, Any]],
) -> Optional[str]:
    if not pitcher_name or not isinstance(stats, dict) or not stats:
        return None
    segments: List[str] = []
    games = _safe_int_value(stats.get("games"))
    games_started = _safe_int_value(stats.get("games_started"))
    if games is not None:
        if games_started is not None and games_started > 0:
            segments.append(f"{games}경기({games_started}선발)")
        else:
            segments.append(f"{games}경기")
    wins = _safe_int_value(stats.get("wins"))
    losses = _safe_int_value(stats.get("losses"))
    if wins is not None and losses is not None:
        segments.append(f"{wins}승 {losses}패")
    era = stats.get("era")
    if era is not None:
        try:
            segments.append(f"ERA {float(era):.2f}")
        except (TypeError, ValueError):
            pass
    whip = stats.get("whip")
    if whip is not None:
        try:
            segments.append(f"WHIP {float(whip):.2f}")
        except (TypeError, ValueError):
            pass
    innings = stats.get("innings_pitched")
    if innings is not None:
        try:
            segments.append(f"{float(innings):.1f}이닝")
        except (TypeError, ValueError):
            pass
    strikeouts = _safe_int_value(stats.get("strikeouts"))
    if strikeouts is not None:
        segments.append(f"{strikeouts}탈삼진")
    if not segments:
        return None
    season_year = _safe_int_value(stats.get("season_year") or stats.get("season"))
    season_prefix = f" ({season_year}시즌)" if season_year is not None else ""
    return f"{team_name} {pitcher_name}{season_prefix}: {', '.join(segments)}"


_HISTORICAL_SEASON_METRICS_CAVEAT = (
    "팀 시즌 요약·고급 지표(OPS·불펜 비중·주요 선수)와 선수 폼의 시즌 지표는 "
    "해당 경기 시점이 아닌 시즌 누적 기준입니다."
)


def _is_historical_completed_review(
    evidence: GameEvidence,
    now: Optional[datetime] = None,
) -> bool:
    if not _is_completed_review(evidence):
        return False
    game_date_raw = str(getattr(evidence, "game_date", "") or "").strip()
    if len(game_date_raw) < 10:
        return False
    try:
        parsed_date = datetime.strptime(game_date_raw[:10], "%Y-%m-%d").date()
    except ValueError:
        return False
    current_kst = now if now is not None else _coach_now_kst()
    return parsed_date < current_kst.date()


def _has_season_cumulative_team_metrics(tool_results: Dict[str, Any]) -> bool:
    for team_key in ("home", "away"):
        team_data = tool_results.get(team_key) or {}
        summary = team_data.get("summary") or {}
        if summary.get("top_batters") or summary.get("top_pitchers"):
            return True
        # 압축 페이로드는 데이터가 없어도 {"ops": None} 형태를 채우므로 값을 확인한다.
        advanced = team_data.get("advanced") or {}
        metric_groups = list((advanced.get("metrics") or {}).values())
        metric_groups.append(advanced.get("fatigue_index") or {})
        if any(
            value is not None
            for group in metric_groups
            if isinstance(group, dict)
            for value in group.values()
        ):
            return True
        form = team_data.get("player_form_signals") or {}
        if any(
            signal.get("season_metrics")
            for role in ("batters", "pitchers")
            for signal in form.get(role) or []
        ):
            return True
    return False


_LIVE_GAME_BASELINE_CAVEAT = (
    "현재 진행 중인 경기이며 실시간 이닝별 문자중계는 연동되지 않습니다. "
    "경기 전 전력·최근 흐름 데이터를 바탕으로 해석하며 실시간 스코어나 이닝 상황을 추정하지 않습니다."
)


def _build_coach_fact_sheet(
    evidence: GameEvidence,
    tool_results: Dict[str, Any],
    allowed_names: Set[str],
    assessment: GameEvidenceAssessment,
) -> CoachFactSheet:
    fact_lines: List[str] = []
    caveat_lines: List[str] = []
    numeric_tokens: Set[str] = set()
    reasons = list(assessment.root_causes)

    base_facts = [
        _build_fact_line(
            "매치업",
            f"{evidence.away_team_name} vs {evidence.home_team_name}",
        ),
        _build_fact_line("경기 날짜", evidence.game_date or "미상"),
        _build_fact_line(
            "경기 상태", _build_game_status_label(evidence.game_status_bucket)
        ),
        _build_fact_line("리그 구분", evidence.round_display),
    ]
    if evidence.stadium_name:
        base_facts.append(_build_fact_line("구장", evidence.stadium_name))
    if evidence.start_time:
        base_facts.append(_build_fact_line("시작 시각", evidence.start_time))
    if evidence.weather:
        base_facts.append(_build_fact_line("날씨", evidence.weather))

    for fact in base_facts:
        if fact:
            fact_lines.append(fact)
            extend_numeric_tokens([fact], numeric_tokens)

    if _is_completed_review(evidence):
        scoreline = _completed_scoreline_text(evidence)
        if scoreline:
            fact = _build_fact_line("최종 스코어", scoreline)
            if fact:
                fact_lines.append(fact)
                extend_numeric_tokens([fact], numeric_tokens)
        winner_name = _completed_winner_name(evidence)
        if winner_name:
            fact = _build_fact_line("승리 팀", winner_name)
            if fact:
                fact_lines.append(fact)
        elif _completed_game_is_draw(evidence):
            fact = _build_fact_line("경기 결과", "무승부")
            if fact:
                fact_lines.append(fact)

    if evidence.series_state and evidence.stage_label != "REGULAR":
        series_text = evidence.series_state.summary_text(
            evidence.home_team_name,
            evidence.away_team_name,
        )
        fact = _build_fact_line("시리즈 전황", series_text)
        if fact:
            fact_lines.append(fact)
            extend_numeric_tokens([fact], numeric_tokens)
    elif evidence.stage_label not in {"REGULAR", "PRE", "UNKNOWN"}:
        caveat_lines.append("시리즈 전황 데이터가 부족합니다.")

    if evidence.home_pitcher and evidence.away_pitcher:
        fact = _build_fact_line(
            "발표 선발",
            f"{evidence.away_team_name} {evidence.away_pitcher} / {evidence.home_team_name} {evidence.home_pitcher}",
        )
        if fact:
            fact_lines.append(fact)
            extend_numeric_tokens([fact], numeric_tokens)
    else:
        if COACH_STARTER_ANNOUNCEMENT_PENDING_CODE in reasons:
            caveat_lines.append(
                "공식 선발 발표 전입니다. 선발 맞대결은 발표 이후 보강해야 합니다."
            )
        else:
            caveat_lines.append("선발 정보가 완전히 확정되지 않았습니다.")

    starter_matchup = tool_results.get("starter_matchup")
    if isinstance(starter_matchup, dict):
        for side_key, side_team, side_pitcher in (
            ("away", evidence.away_team_name, evidence.away_pitcher),
            ("home", evidence.home_team_name, evidence.home_pitcher),
        ):
            side_entry = starter_matchup.get(side_key)
            if not isinstance(side_entry, dict):
                continue
            pitcher_label = side_pitcher or side_entry.get("player_name") or ""
            summary_text = _format_starter_pitcher_stats_summary(
                side_team,
                pitcher_label,
                side_entry.get("pitching_stats"),
            )
            if summary_text:
                starter_fact = _build_fact_line("예고 선발 기록", summary_text)
                if starter_fact:
                    fact_lines.append(starter_fact)
                    extend_numeric_tokens([starter_fact], numeric_tokens)

    if _has_confirmed_lineup_details(evidence):
        fact = _build_fact_line(
            "발표 라인업",
            (
                f"{evidence.away_team_name} [{_summarize_lineup_players(evidence.away_lineup, 4)}] / "
                f"{evidence.home_team_name} [{_summarize_lineup_players(evidence.home_lineup, 4)}]"
            ),
        )
        if fact:
            fact_lines.append(fact)
    elif evidence.lineup_announced:
        caveat_lines.append(
            "라인업 발표 신호는 있으나 선수 구성이 확인되지 않았습니다."
        )
    else:
        caveat_lines.append("라인업이 아직 발표되지 않았습니다.")

    for item in evidence.summary_items[:3]:
        fact = _build_fact_line("경기 요약", item)
        if fact:
            fact_lines.append(fact)
            extend_numeric_tokens([fact], numeric_tokens)
    if not evidence.summary_items:
        caveat_lines.append("경기 요약 근거가 부족합니다.")

    # 홈 vs 원정 핵심 지표 직접 대비 (LLM 비교 분석 유도)
    _append_team_comparison_fact_lines(
        fact_lines,
        numeric_tokens,
        tool_results,
        evidence.home_team_name,
        evidence.away_team_name,
    )
    # 팀별 상세 지표 (선수 폼, 주요 타자/투수)
    _append_team_fact_lines(
        fact_lines, numeric_tokens, tool_results, "away", evidence.away_team_name
    )
    _append_team_fact_lines(
        fact_lines, numeric_tokens, tool_results, "home", evidence.home_team_name
    )

    matchup = tool_results.get("matchup", {}) or {}
    matchup_summary = matchup.get("summary", {}) or {}
    if matchup_summary:
        if _matchup_is_partial(matchup):
            caveat_lines.append(
                "시리즈 맞대결 전적은 DB 이력 부족으로 축약 표시합니다."
            )
        else:
            fact = _build_fact_line(
                "맞대결 전적",
                (
                    f"{evidence.away_team_name} {matchup_summary.get('team2_wins', 0)}승 / "
                    f"{evidence.home_team_name} {matchup_summary.get('team1_wins', 0)}승 / "
                    f"{matchup_summary.get('draws', 0)}무"
                ),
            )
            if fact:
                fact_lines.append(fact)
                extend_numeric_tokens([fact], numeric_tokens)

    clutch_moments = _clutch_moments(tool_results)
    if clutch_moments:
        for moment in clutch_moments[:3]:
            fact = _build_fact_line("클러치 모먼트", _format_clutch_fact(moment))
            if fact:
                fact_lines.append(fact)
                extend_numeric_tokens([fact], numeric_tokens)
    elif _is_completed_review(evidence):
        reasons.append("missing_clutch_moments")
        caveat_lines.append("WPA 기반 승부처 데이터가 부족합니다.")

    fact_lines = list(dict.fromkeys(line for line in fact_lines if line))
    caveat_lines.extend(
        _grounding_reason_message(code)
        for code in reasons
        if code.startswith("missing_")
        or code == COACH_STARTER_ANNOUNCEMENT_PENDING_CODE
    )
    caveat_lines = list(dict.fromkeys(line for line in caveat_lines if line))
    extend_numeric_tokens(fact_lines, numeric_tokens)

    if _is_historical_completed_review(
        evidence
    ) and _has_season_cumulative_team_metrics(tool_results):
        if _HISTORICAL_SEASON_METRICS_CAVEAT not in caveat_lines:
            caveat_lines.append(_HISTORICAL_SEASON_METRICS_CAVEAT)

    if _normalize_game_status_bucket(evidence.game_status_bucket) == "LIVE":
        if _LIVE_GAME_BASELINE_CAVEAT not in caveat_lines:
            caveat_lines.append(_LIVE_GAME_BASELINE_CAVEAT)

    return CoachFactSheet(
        fact_lines=fact_lines,
        caveat_lines=caveat_lines,
        allowed_entity_names={name for name in allowed_names if name},
        allowed_numeric_tokens=numeric_tokens,
        supported_fact_count=_count_substantive_facts(fact_lines),
        starters_confirmed=assessment.home_pitcher_present
        and assessment.away_pitcher_present,
        lineup_confirmed=assessment.lineup_announced,
        series_context_confirmed=assessment.series_context_available,
        require_series_context=evidence.stage_label
        not in {"REGULAR", "PRE", "UNKNOWN"},
        reasons=_normalize_grounding_reasons(reasons),
        warnings=list(caveat_lines),
    )


def _has_batchim(text: str) -> bool:
    for char in reversed(text.strip()):
        if "가" <= char <= "힣":
            return (ord(char) - ord("가")) % 28 != 0
    return False


def _topic_particle(text: str) -> str:
    return "은" if _has_batchim(text) else "는"


def _join_with_korean_and(left: str, right: str) -> str:
    connector = "과" if _has_batchim(left) else "와"
    return f"{left}{connector} {right}"


def _ensure_sentence(value: Optional[str]) -> Optional[str]:
    text = _clean_summary_text(value)
    if not text:
        return None
    if text[-1] in ".!?。！？":
        return text
    return f"{text}."


def _truncate_text_naturally(
    value: Optional[str],
    *,
    max_length: int,
    preserve_newlines: bool = False,
) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    if not preserve_newlines:
        text = " ".join(text.split()).strip()
    if len(text) <= max_length:
        return text

    floor = max(max_length // 2, max_length - 160, 1)
    for idx in range(min(len(text), max_length), floor, -1):
        if text[idx - 1] in ".!?。！？\n":
            return text[:idx].rstrip()

    last_break = max(
        text.rfind(" ", 0, max_length - 2), text.rfind("\n", 0, max_length - 2)
    )
    if last_break >= floor:
        return text[:last_break].rstrip() + "..."
    return text[: max_length - 3].rstrip() + "..."


def _compact_key_metric_value(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return "데이터 확인"
    return _truncate_text_naturally(text, max_length=MAX_KEY_METRIC_VALUE_LENGTH)


def _summarize_lineup_players(players: List[str], limit: int = 4) -> str:
    normalized = [player for player in players if player][:limit]
    if not normalized:
        return "라인업 발표 전"
    return ", ".join(normalized)


def _build_game_status_label(game_status_bucket: str) -> str:
    labels = {
        "SCHEDULED": "경기 전",
        "LIVE": "진행 중",
        "COMPLETED": "경기 종료",
        "UNKNOWN": "상태 확인 중",
    }
    return labels.get(game_status_bucket, "상태 확인 중")


def _get_unavailable_game_status_message(game_status: Optional[str]) -> Optional[str]:
    normalized = _normalize_raw_game_status(game_status)
    if normalized in {"CANCELLED", "CANCELED", "RAIN_CANCELLED"}:
        return "취소된 경기는 AI 코치 분석을 제공하지 않습니다."
    if normalized == "POSTPONED":
        return "연기된 경기는 일정 확정 후 AI 코치 분석을 제공합니다."
    if normalized == "DELAYED":
        return "지연된 경기는 경기 재개 및 상태 확정 후 AI 코치 분석을 제공합니다."
    if normalized == "SUSPENDED":
        return "중단된 경기는 경기 상태가 확정된 뒤 AI 코치 분석을 제공합니다."
    if normalized == "UNRESOLVED_MISSING":
        return "경기 결과가 아직 확정되지 않아 AI 코치 분석을 제공하지 않습니다."
    return None


def _resolve_analysis_type(
    payload: "AnalyzeRequest",
    evidence: GameEvidence,
) -> str:
    status_based = (
        COACH_ANALYSIS_TYPE_REVIEW
        if _is_completed_review(evidence)
        else COACH_ANALYSIS_TYPE_PREVIEW
    )
    requested = _normalize_analysis_type(getattr(payload, "analysis_type", None))
    if requested and requested == status_based:
        return requested
    return status_based


def _generation_mode_for_analysis_type(
    *,
    analysis_type: str,
    request_mode: str,
    fallback: str = "evidence_fallback",
) -> str:
    if _normalize_analysis_type(analysis_type) == COACH_ANALYSIS_TYPE_REVIEW:
        return "deterministic_review"
    if _normalize_analysis_type(analysis_type) == COACH_ANALYSIS_TYPE_PREVIEW:
        return "deterministic_preview"
    if request_mode == COACH_REQUEST_MODE_AUTO:
        return "deterministic_auto"
    return fallback


def _should_include_auto_brief_clutch(evidence: GameEvidence) -> bool:
    """auto_brief cache generation should include WPA moments for completed games."""
    return _is_completed_review(evidence)
