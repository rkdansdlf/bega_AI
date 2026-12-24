"""Post-processing helpers for coach analysis responses, focus sections, and markdown layout."""

from __future__ import annotations

import logging
import re
from copy import deepcopy
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Tuple,
)

from .deterministic_analysis import (
    _build_scheduled_team_level_deterministic_analysis,
    _build_scheduled_team_level_snapshot_lines,
    _completed_clutch_moment_text,
    _completed_review_focus_summary,
)
from .evidence_assessment import (
    _has_confirmed_lineup_details,
    _is_completed_review,
    _is_scheduled_partial_context,
    _normalize_game_status_bucket,
    _parse_optional_int,
)
from .evidence_collector import _clean_summary_text
from .fact_sheet import (
    _advanced_metrics,
    _append_distinct_note_part,
    _build_completed_review_turning_point_verdict,
    _build_completed_review_watch_point,
    _build_game_status_label,
    _clutch_moments,
    _completed_result_margin,
    _completed_winner_name,
    _primary_review_summary_item,
    _recent_summary,
    _summarize_lineup_players,
    _summary_item_is_clutch_like,
    _summary_texts_overlap,
)
from .models import GameEvidence
from .response_sanitizer import (
    _cleanup_response_language_quality,
    _enforce_completed_result_anchor,
    _normalize_detailed_markdown_layout,
    _normalize_response_markdown_layout,
    _normalize_response_team_display,
    _polish_scheduled_partial_response,
    _rebuild_scheduled_coach_note,
    _sanitize_response_placeholders,
    _sanitize_scheduled_unconfirmed_lineup_entities,
    _soften_scheduled_partial_tone,
    _texts_are_redundant,
)

logger = logging.getLogger(__name__)

FOCUS_SECTION_HEADERS: Dict[str, str] = {
    "recent_form": "## 최근 전력",
    "bullpen": "## 불펜 상태",
    "starter": "## 선발 투수",
    "matchup": "## 상대 전적",
    "batting": "## 득점 연결력",
}
COMPLETED_REVIEW_FOCUS_SECTION_HEADERS: Dict[str, str] = {
    **FOCUS_SECTION_HEADERS,
    "batting": "## 타격 생산성",
}


def _focus_section_headers_for_status(
    game_status_bucket: Optional[str] = None,
) -> Dict[str, str]:
    if _normalize_game_status_bucket(game_status_bucket) == "COMPLETED":
        return COMPLETED_REVIEW_FOCUS_SECTION_HEADERS
    return FOCUS_SECTION_HEADERS


def _focus_section_header(
    focus: str,
    game_status_bucket: Optional[str] = None,
) -> Optional[str]:
    return _focus_section_headers_for_status(game_status_bucket).get(focus)


def _all_focus_section_headers() -> Tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            [
                *FOCUS_SECTION_HEADERS.values(),
                *COMPLETED_REVIEW_FOCUS_SECTION_HEADERS.values(),
            ]
        )
    )


FOCUS_SECTION_METRIC_LABELS: Dict[str, Tuple[str, ...]] = {
    "recent_form": ("최근 흐름", "폼 진단", "득실점 마진"),
    "bullpen": ("불펜 비중", "불펜 운용", "불펜 데이터"),
    "starter": ("발표 선발", "선발 투수"),
    "matchup": ("상대 전적", "시리즈 전적", "시리즈 맥락"),
    "batting": ("정규시즌 OPS", "팀 타격 생산성"),
}
FOCUS_SECTION_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "recent_form": ("최근", "흐름", "상승세", "하락세", "득실차"),
    "bullpen": ("불펜",),
    "starter": ("선발",),
    "matchup": ("상대", "전적", "시리즈"),
    "batting": ("타격", "OPS", "장타", "출루", "타순"),
}
FOCUS_SECTION_GENERIC_SUMMARIES: Dict[str, str] = {
    "recent_form": "최근 흐름은 확인 가능한 경기 표본 기준으로 제한적으로 해석해야 합니다.",
    "bullpen": "불펜 운용 근거가 제한적이어서 경기 중반 이후 대응력이 변수입니다.",
    "starter": "선발 정보가 확정되지 않아 선발 맞대결 평가는 제한됩니다.",
    "matchup": "상대 전적 근거가 충분하지 않아 직접 비교는 보수적으로 해석해야 합니다.",
    "batting": "득점 연결 근거가 제한적이어서 출루와 장타 흐름 비교는 보수적으로 봐야 합니다.",
}
COMPLETED_FOCUS_FALLBACK_VARIANTS: Dict[str, Tuple[str, ...]] = {
    "recent_form": (
        "최근 경기 표본이 제한적이라 흐름 평가는 결과 맥락과 함께 봐야 합니다.",
        "최근 경기 근거가 제한적이라 흐름 평가는 보수적으로 봐야 합니다.",
        "최근 표본 부족으로 단기 흐름은 보조 지표로만 봐야 합니다.",
    ),
    "bullpen": (
        "불펜 운용 근거가 제한적이라 후반 평가는 결과 흐름 중심으로 봐야 합니다.",
        "불펜 근거가 부족해 중후반 운영 평가는 확인된 결과 중심으로 제한해야 합니다.",
        "불펜 운용 표본이 적어 후반 대응력 비교는 보수적으로 봐야 합니다.",
    ),
    "starter": (
        "선발 기록이 확인되지 않아 선발 맞대결 평가는 제한됩니다.",
        "선발 데이터가 비어 있어 초반 투수 비교는 보수적으로 봐야 합니다.",
        "공식 선발 기록이 부족해 선발 맞대결은 확인된 결과 중심으로만 봐야 합니다.",
    ),
    "matchup": (
        "상대 전적 근거가 충분하지 않아 직접 비교는 보수적으로 해석해야 합니다.",
        "상대 전적 표본이 부족해 팀 간 직접 비교는 제한적으로 봐야 합니다.",
        "맞대결 근거가 부족해 전적 비교보다 실제 득점 흐름을 우선 봐야 합니다.",
    ),
    "batting": (
        "확인 가능한 득점 연결 근거가 제한적입니다.",
        "출루와 장타 흐름 표본이 부족해 직접 비교는 보수적으로 봐야 합니다.",
        "공격 지표 근거가 제한적이라 득점 연결 평가는 확인된 결과 중심으로 봐야 합니다.",
    ),
    "matchup_warning": (
        "맞대결 표본이 제한적입니다.",
        "맞대결 표본이 부족해 직접 비교는 제한적입니다.",
        "상대 전적 근거가 적어 결과 중심으로 해석해야 합니다.",
    ),
    "recent_form_warning": (
        "최근 경기 표본이 제한적이라 흐름 평가는 결과 맥락과 함께 봐야 합니다.",
        "최근 경기 근거가 제한적이라 흐름 평가는 보수적으로 봐야 합니다.",
        "최근 표본 부족으로 단기 흐름은 보조 지표로만 봐야 합니다.",
    ),
    "bullpen_warning": (
        "불펜 운용 데이터가 부족합니다.",
        "불펜 운용 표본이 제한적입니다.",
        "불펜 근거가 부족해 후반 평가는 보수적입니다.",
    ),
    "batting_warning": (
        "타격 지표 표본이 부족합니다.",
        "득점 연결 근거가 제한적입니다.",
        "공격 지표 표본이 부족해 직접 비교는 제한적입니다.",
    ),
}


def _matchup_total_games(matchup: Dict[str, Any]) -> int:
    summary = matchup.get("summary", {}) or {}
    explicit_total = _parse_optional_int(summary.get("total_games"))
    if explicit_total is not None:
        return explicit_total
    counted_total = sum(
        int(summary.get(key, 0) or 0) for key in ("team1_wins", "team2_wins", "draws")
    )
    if counted_total > 0:
        return counted_total
    games = matchup.get("games") or []
    return len(games)


def _sanitize_matchup_result_for_evidence(
    evidence: GameEvidence,
    matchup: Dict[str, Any],
) -> Dict[str, Any]:
    if (
        not isinstance(matchup, dict)
        or evidence.stage_label in {"REGULAR", "PRE", "UNKNOWN"}
        or evidence.series_state is None
    ):
        return matchup

    expected_previous_games = max(int(evidence.series_state.previous_games or 0), 0)
    confirmed_previous_games = max(
        int(
            evidence.series_state.confirmed_previous_games
            or evidence.series_state.previous_games
            or 0
        ),
        0,
    )
    expected_team1_wins = max(int(evidence.series_state.home_team_wins or 0), 0)
    expected_team2_wins = max(int(evidence.series_state.away_team_wins or 0), 0)
    expected_draws = max(
        expected_previous_games - expected_team1_wins - expected_team2_wins,
        0,
    )
    confirmed_draws = max(
        confirmed_previous_games - expected_team1_wins - expected_team2_wins,
        0,
    )
    actual_total = _matchup_total_games(matchup)
    games = matchup.get("games") or []
    summary = matchup.get("summary", {}) or {}
    sanitized = dict(matchup)
    if evidence.series_state.series_state_partial:
        sanitized["games"] = list(games[:confirmed_previous_games])
        sanitized["summary"] = {
            **summary,
            "total_games": confirmed_previous_games,
            "team1_wins": expected_team1_wins,
            "team2_wins": expected_team2_wins,
            "draws": confirmed_draws,
        }
        sanitized["found"] = confirmed_previous_games > 0
        sanitized["series_state_partial"] = True
        logger.warning(
            "[Coach] Partial postseason matchup scope game_id=%s stage=%s confirmed_total=%s expected_total=%s",
            evidence.game_id,
            evidence.stage_label,
            confirmed_previous_games,
            expected_previous_games,
        )
        return sanitized
    if (
        actual_total <= expected_previous_games
        and len(games) <= expected_previous_games
    ):
        return matchup

    sanitized["games"] = list(games[:expected_previous_games])
    sanitized["summary"] = {
        **summary,
        "total_games": expected_previous_games,
        "team1_wins": expected_team1_wins,
        "team2_wins": expected_team2_wins,
        "draws": expected_draws,
    }
    sanitized["found"] = expected_previous_games > 0
    sanitized["series_state_partial"] = False
    logger.warning(
        "[Coach] Sanitized postseason matchup scope game_id=%s stage=%s actual_total=%s expected_total=%s",
        evidence.game_id,
        evidence.stage_label,
        actual_total,
        expected_previous_games,
    )
    return sanitized


def _build_effective_league_context(
    league_context: Optional[Dict[str, Any]],
    evidence: GameEvidence,
) -> Dict[str, Any]:
    context = dict(league_context or {})
    context["season_year"] = evidence.season_year
    if evidence.season_id is not None:
        context["season"] = evidence.season_id
    if evidence.game_date:
        context["game_date"] = evidence.game_date
    context["league_type"] = (
        "POST"
        if evidence.stage_label in {"WC", "SEMI_PO", "PO", "KS"}
        else ("PRE" if evidence.stage_label == "PRE" else "REGULAR")
    )
    context["league_type_code"] = evidence.league_type_code
    context["stage_label"] = evidence.stage_label
    context["round"] = evidence.round_display
    context["game_no"] = (
        evidence.series_state.game_no
        if evidence.series_state and evidence.series_state.game_no is not None
        else evidence.stage_game_no_hint
    )
    if evidence.home_pitcher:
        context["home_pitcher"] = evidence.home_pitcher
    if evidence.away_pitcher:
        context["away_pitcher"] = evidence.away_pitcher
    context["lineup_announced"] = _has_confirmed_lineup_details(evidence)
    return context


def _format_evidence_context(evidence: GameEvidence) -> str:
    parts = [
        "## 경기 근거 데이터",
        f"- 경기 ID: {evidence.game_id or '미상'}",
        f"- 경기 날짜: {evidence.game_date or '미상'}",
        f"- 경기 상태: {_build_game_status_label(evidence.game_status_bucket)}",
        f"- 리그 구분: {evidence.round_display}",
    ]
    if evidence.stage_label != "REGULAR" and evidence.series_state:
        parts.append(
            f"- 시리즈 전황: {evidence.series_state.summary_text(evidence.home_team_name, evidence.away_team_name)}"
        )
    if evidence.home_pitcher or evidence.away_pitcher:
        parts.append(
            f"- 발표 선발: {evidence.away_team_name} {evidence.away_pitcher or '미정'} / "
            f"{evidence.home_team_name} {evidence.home_pitcher or '미정'}"
        )
    if _has_confirmed_lineup_details(evidence):
        parts.append(
            f"- 발표 라인업: {evidence.away_team_name} [{_summarize_lineup_players(evidence.away_lineup)}] / "
            f"{evidence.home_team_name} [{_summarize_lineup_players(evidence.home_lineup)}]"
        )
    elif evidence.lineup_announced:
        parts.append("- 발표 라인업: 발표 신호만 확인됐고 선수 구성은 비어 있습니다.")
    else:
        parts.append("- 발표 라인업: 미확정")
    if evidence.summary_items:
        parts.append("- 경기 요약 근거:")
        for item in evidence.summary_items[:3]:
            parts.append(f"  - {item}")
    return "\n".join(parts)


def _build_focus_section_requirements(
    resolved_focus: List[str],
    *,
    game_status_bucket: Optional[str] = None,
) -> str:
    """
    선택 focus에 해당하는 상세 섹션 제목 요구사항을 생성합니다.
    """
    if not resolved_focus:
        return (
            "- 선택 focus가 비어 있습니다. 종합 분석을 수행하세요.\n"
            "- 다만 detailed_markdown은 최소 2개 이상의 소제목(##)으로 구성하세요."
        )

    headers = _focus_section_headers_for_status(game_status_bucket)
    header_lines = [
        f"- 반드시 `{headers[focus]}` 제목을 포함하세요."
        for focus in resolved_focus
        if focus in headers
    ]
    non_selected = [
        header for key, header in headers.items() if key not in resolved_focus
    ]
    omit_lines = [
        f"- 미선택 focus는 가능하면 생략하세요: `{header}`" for header in non_selected
    ]
    return "\n".join(header_lines + omit_lines)


def _find_missing_focus_sections(
    response_data: Dict[str, Any],
    resolved_focus: List[str],
    game_status_bucket: Optional[str] = None,
) -> List[str]:
    """
    detailed_markdown에서 선택 focus 섹션 누락 여부를 확인합니다.
    """
    if not resolved_focus:
        return []

    effective_status_bucket = game_status_bucket or response_data.get(
        "game_status_bucket"
    )
    markdown = str(response_data.get("detailed_markdown") or "")
    missing: List[str] = []
    for focus in resolved_focus:
        header = _focus_section_header(focus, effective_status_bucket)
        if not header:
            continue
        if header not in markdown or not _markdown_section_has_body(markdown, header):
            missing.append(focus)
    return missing


def _with_focus_status_context(
    response_data: Dict[str, Any],
    game_status_bucket: Optional[str],
) -> Dict[str, Any]:
    if not game_status_bucket or response_data.get("game_status_bucket"):
        return response_data
    updated = dict(response_data)
    updated["game_status_bucket"] = game_status_bucket
    return updated


def _has_recent_form_support(team_data: Dict[str, Any]) -> bool:
    recent = team_data.get("recent", {}) if team_data else {}
    if not recent.get("found"):
        return False
    summary = recent.get("summary", {}) or {}
    total_games = sum(
        int(summary.get(key, 0) or 0) for key in ("wins", "losses", "draws")
    )
    return total_games >= 2


def _has_matchup_support(
    evidence: GameEvidence,
    tool_results: Dict[str, Any],
) -> bool:
    matchup = tool_results.get("matchup", {}) or {}
    games = matchup.get("games") or []
    if len(games) >= 2:
        return True
    summary = matchup.get("summary", {}) or {}
    total_games = sum(
        int(summary.get(key, 0) or 0) for key in ("team1_wins", "team2_wins", "draws")
    )
    if total_games >= 2:
        return True
    if (
        evidence.stage_label != "REGULAR"
        and evidence.series_state is not None
        and int(
            evidence.series_state.confirmed_previous_games
            or evidence.series_state.previous_games
            or 0
        )
        > 0
    ):
        return True
    return False


def _focus_has_support(
    focus: str,
    evidence: GameEvidence,
    tool_results: Dict[str, Any],
) -> bool:
    home_data = tool_results.get("home", {}) or {}
    away_data = tool_results.get("away", {}) or {}
    home_summary = home_data.get("summary", {}) or {}
    away_summary = away_data.get("summary", {}) or {}
    home_adv = _advanced_metrics(home_data)
    away_adv = _advanced_metrics(away_data)
    home_form = home_data.get("player_form_signals", {}) or {}
    away_form = away_data.get("player_form_signals", {}) or {}

    if focus == "recent_form":
        return _has_recent_form_support(home_data) or _has_recent_form_support(
            away_data
        )
    if focus == "matchup":
        return _has_matchup_support(evidence, tool_results)
    if focus == "starter":
        return bool(evidence.home_pitcher and evidence.away_pitcher)
    if focus == "bullpen":
        if any(
            value is not None
            for value in (
                home_adv.get("fatigue_index", {}).get("bullpen_share"),
                away_adv.get("fatigue_index", {}).get("bullpen_share"),
            )
        ):
            return True
        if any(
            value is not None
            for value in (
                home_adv.get("fatigue_index", {}).get("avg_era"),
                away_adv.get("fatigue_index", {}).get("avg_era"),
            )
        ):
            return True
        for data in (home_data, away_data):
            for pitcher in data.get("player_form_signals", {}).get("pitchers", []):
                if (
                    pitcher.get("role") == "reliever"
                    and pitcher.get("season_metrics", {}).get("era") is not None
                ):
                    return True
        return False
    if focus == "batting":
        return (
            any(
                value is not None
                for value in (
                    home_adv.get("metrics", {}).get("batting", {}).get("ops"),
                    away_adv.get("metrics", {}).get("batting", {}).get("ops"),
                )
            )
            or bool(home_summary.get("top_batters"))
            or bool(away_summary.get("top_batters"))
            or bool(home_form.get("batters"))
            or bool(away_form.get("batters"))
        )
    return False


def _resolve_supported_focuses(
    resolved_focus: List[str],
    evidence: GameEvidence,
    tool_results: Dict[str, Any],
) -> List[str]:
    return [
        focus
        for focus in resolved_focus
        if _focus_has_support(focus, evidence, tool_results)
    ]


def _focus_display_label(focus: str) -> str:
    header = _focus_section_header(focus)
    if isinstance(header, str) and header.startswith("## "):
        return header[3:]
    return focus


def _build_focus_data_warning(
    unsupported_focuses: List[str],
    supported_focuses: List[str],
) -> str:
    labels = ", ".join(_focus_display_label(focus) for focus in unsupported_focuses)
    if supported_focuses:
        return f"요청한 focus 중 {labels} 근거가 부족해 확인 가능한 항목만 분석합니다."
    return f"요청한 focus({labels}) 근거가 부족해 보수 요약으로 전환합니다."


def _metric_status_from_delta(delta: float, *, reverse: bool = False) -> str:
    effective_delta = -delta if reverse else delta
    if effective_delta >= 0.025:
        return "good"
    if effective_delta <= -0.025:
        return "danger"
    return "warning"


def _safe_percent_value(value: Any) -> float:
    if value is None:
        return 0.0
    text = str(value).strip().replace("%", "")
    try:
        return float(text)
    except (TypeError, ValueError):
        return 0.0


def _short_recent_form_text(team_name: str, team_data: Dict[str, Any]) -> str:
    summary = _recent_summary(team_data)
    wins = int(summary.get("wins", 0) or 0)
    losses = int(summary.get("losses", 0) or 0)
    draws = int(summary.get("draws", 0) or 0)
    run_diff = int(summary.get("run_diff", 0) or 0)
    draw_text = f" {draws}무" if draws else ""
    run_diff_text = f"{'+' if run_diff >= 0 else ''}{run_diff}"
    return f"{team_name} 최근 {wins}승 {losses}패{draw_text}, 득실 {run_diff_text}"


def _markdown_section_has_body(markdown: str, header: str) -> bool:
    if not markdown or not header:
        return False
    pattern = re.compile(rf"(?ms)^{re.escape(header)}\s*\n(?P<body>.*?)(?=^##\s+|\Z)")
    match = pattern.search(markdown)
    if not match:
        return False
    body = str(match.group("body") or "").strip()
    body = re.sub(r"^[\-\*\d\.\)\s]+", "", body, flags=re.MULTILINE).strip()
    return bool(body)


def _find_markdown_section_span(
    markdown: str, header: str
) -> Optional[Tuple[int, int]]:
    if not markdown or not header:
        return None
    pattern = re.compile(rf"(?ms)^{re.escape(header)}\s*\n.*?(?=^##\s+|\Z)")
    match = pattern.search(markdown)
    if not match:
        return None
    return match.span()


def _replace_markdown_section_body(markdown: str, header: str, body: str) -> str:
    if not markdown or not header or not body:
        return str(markdown or "")
    pattern = re.compile(rf"(?ms)^{re.escape(header)}\s*\n.*?(?=^##\s+|\Z)")
    replacement = f"{header}\n{body.strip()}\n\n"
    if pattern.search(markdown):
        return pattern.sub(replacement, markdown, count=1)
    return markdown


def _iter_response_text_candidates(response_payload: Dict[str, Any]) -> List[str]:
    analysis = response_payload.get("analysis") or {}
    candidates: List[str] = []
    for key in ("summary", "verdict"):
        value = str(analysis.get(key) or "").strip()
        if value:
            candidates.append(value)
    for key in ("why_it_matters", "swing_factors", "watch_points", "uncertainty"):
        items = analysis.get(key) or []
        if isinstance(items, list):
            candidates.extend(
                str(item).strip() for item in items if str(item or "").strip()
            )
    coach_note = str(response_payload.get("coach_note") or "").strip()
    if coach_note:
        candidates.append(coach_note)
    return candidates


def _build_missing_focus_section_summary(
    response_payload: Dict[str, Any],
    focus: str,
    grounding_warnings: Optional[List[str]] = None,
    evidence: Optional[GameEvidence] = None,
    tool_results: Optional[Dict[str, Any]] = None,
) -> str:
    if (
        evidence is not None
        and tool_results is not None
        and _is_completed_review(evidence)
    ):
        return _completed_review_focus_summary(
            focus,
            evidence,
            tool_results,
            response_payload=response_payload,
            grounding_warnings=grounding_warnings,
        )

    metric_labels = FOCUS_SECTION_METRIC_LABELS.get(focus, ())
    for metric in response_payload.get("key_metrics", []) or []:
        if not isinstance(metric, dict):
            continue
        label = str(metric.get("label") or "").strip()
        value = str(metric.get("value") or "").strip()
        if label in metric_labels and value:
            return value

    keywords = FOCUS_SECTION_KEYWORDS.get(focus, ())
    for candidate in _iter_response_text_candidates(response_payload):
        if any(keyword in candidate for keyword in keywords):
            return candidate

    for warning in grounding_warnings or []:
        warning_text = str(warning or "").strip()
        if warning_text and any(keyword in warning_text for keyword in keywords):
            return warning_text

    return FOCUS_SECTION_GENERIC_SUMMARIES.get(
        focus, "확인 가능한 실데이터 기준으로 추가 근거가 제한적입니다."
    )


def _build_missing_focus_section_blocks(
    response_payload: Dict[str, Any],
    resolved_focus: Optional[List[str]] = None,
    grounding_warnings: Optional[List[str]] = None,
    evidence: Optional[GameEvidence] = None,
    tool_results: Optional[Dict[str, Any]] = None,
) -> List[str]:
    existing_md = str(response_payload.get("detailed_markdown") or "")
    blocks: List[str] = []
    game_status_bucket = evidence.game_status_bucket if evidence is not None else None
    for focus in resolved_focus or []:
        header = _focus_section_header(focus, game_status_bucket)
        if not header or _markdown_section_has_body(existing_md, header):
            continue
        summary = _build_missing_focus_section_summary(
            response_payload,
            focus,
            grounding_warnings=grounding_warnings,
            evidence=evidence,
            tool_results=tool_results,
        )
        blocks.append(header)
        if summary:
            blocks.append(f"- {summary}")
    return blocks


def _populate_empty_focus_sections(
    markdown: str,
    response_payload: Dict[str, Any],
    resolved_focus: Optional[List[str]] = None,
    grounding_warnings: Optional[List[str]] = None,
    evidence: Optional[GameEvidence] = None,
    tool_results: Optional[Dict[str, Any]] = None,
) -> str:
    updated = str(markdown or "")
    if not updated:
        return updated

    game_status_bucket = evidence.game_status_bucket if evidence is not None else None
    for focus in resolved_focus or []:
        header = _focus_section_header(focus, game_status_bucket)
        if (
            not header
            or header not in updated
            or _markdown_section_has_body(updated, header)
        ):
            continue
        summary = _build_missing_focus_section_summary(
            response_payload,
            focus,
            grounding_warnings=grounding_warnings,
            evidence=evidence,
            tool_results=tool_results,
        )
        if not summary:
            continue
        pattern = re.compile(rf"(?ms)^{re.escape(header)}\s*\n(?:\s*\n)*(?=^##\s+|\Z)")
        updated = pattern.sub(f"{header}\n- {summary}\n\n", updated, count=1)

    return _normalize_detailed_markdown_layout(updated)


def _normalize_completed_review_focus_sections(
    markdown: str,
    response_payload: Dict[str, Any],
    resolved_focus: Optional[List[str]] = None,
    grounding_warnings: Optional[List[str]] = None,
    evidence: Optional[GameEvidence] = None,
    tool_results: Optional[Dict[str, Any]] = None,
) -> str:
    updated = str(markdown or "")
    if (
        not updated
        or evidence is None
        or tool_results is None
        or not _is_completed_review(evidence)
    ):
        return updated

    for focus in resolved_focus or []:
        header = _focus_section_header(focus, evidence.game_status_bucket)
        if not header or header not in updated:
            continue
        summary = _completed_review_focus_summary(
            focus,
            evidence,
            tool_results,
            response_payload=response_payload,
            grounding_warnings=grounding_warnings,
            prefer_payload=False,
        )
        cleaned_summary = _clean_summary_text(summary)
        if not cleaned_summary:
            continue
        updated = _replace_markdown_section_body(
            updated,
            header,
            f"- {cleaned_summary}",
        )

    return _normalize_detailed_markdown_layout(updated)


def _ensure_completed_review_markdown_sections(
    response_payload: Dict[str, Any],
    *,
    evidence: GameEvidence,
) -> None:
    if not _is_completed_review(evidence):
        return

    markdown = str(response_payload.get("detailed_markdown") or "")
    analysis = response_payload.get("analysis") or {}
    if not isinstance(analysis, dict):
        return

    section_candidates = (
        (
            "## 결과 진단",
            _clean_summary_text(analysis.get("verdict") or analysis.get("summary")),
        ),
        (
            "## 결과를 가른 이유",
            _clean_summary_text(
                next(
                    (
                        item
                        for item in (analysis.get("why_it_matters") or [])
                        if _clean_summary_text(item)
                    ),
                    analysis.get("summary"),
                )
            ),
        ),
        (
            "## 다시 볼 장면",
            _clean_summary_text(
                next(
                    (
                        item
                        for item in (analysis.get("watch_points") or [])
                        if _clean_summary_text(item)
                    ),
                    next(
                        (
                            item
                            for item in (analysis.get("swing_factors") or [])
                            if _clean_summary_text(item)
                        ),
                        analysis.get("verdict"),
                    ),
                )
            ),
        ),
    )

    updated = markdown
    for header, candidate in section_candidates:
        if not candidate:
            continue
        if header in updated:
            if _markdown_section_has_body(updated, header):
                continue
            pattern = re.compile(
                rf"(?ms)^{re.escape(header)}\s*(?:\n(?:\s*\n)*)?(?=^##\s+|\Z)"
            )
            updated = pattern.sub(f"{header}\n- {candidate}\n\n", updated, count=1)
            continue
        updated = (updated.rstrip() + "\n\n" + f"{header}\n- {candidate}").strip()

    response_payload["detailed_markdown"] = _normalize_detailed_markdown_layout(updated)


def _normalize_completed_review_analysis_sections(
    response_payload: Dict[str, Any],
    *,
    evidence: GameEvidence,
    tool_results: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if not _is_completed_review(evidence):
        return response_payload

    analysis = response_payload.get("analysis") or {}
    if not isinstance(analysis, dict):
        return response_payload

    updated = deepcopy(response_payload)
    analysis = updated.get("analysis") or {}
    if not isinstance(analysis, dict):
        return updated

    clutch_moments = _clutch_moments(tool_results or {})
    top_moment = clutch_moments[0] if clutch_moments else None
    top_moment_base = _completed_clutch_moment_text(top_moment) if top_moment else None
    review_summary_item = _primary_review_summary_item(evidence)
    review_summary_is_clutch = _summary_item_is_clutch_like(review_summary_item)
    winner_name = _completed_winner_name(evidence)
    result_margin = _completed_result_margin(evidence)

    swing_items = [
        _clean_summary_text(item)
        for item in (analysis.get("swing_factors") or [])
        if _clean_summary_text(item)
    ]
    watch_items = [
        _clean_summary_text(item)
        for item in (analysis.get("watch_points") or [])
        if _clean_summary_text(item)
    ]
    why_items = [
        _clean_summary_text(item)
        for item in (analysis.get("why_it_matters") or [])
        if _clean_summary_text(item)
    ]
    lead_swing_factor = swing_items[0] if swing_items else None

    verdict = _clean_summary_text(analysis.get("verdict"))
    if lead_swing_factor and _summary_texts_overlap(verdict, lead_swing_factor):
        analysis["verdict"] = _build_completed_review_turning_point_verdict(
            winner_name=winner_name,
            top_moment=top_moment,
            review_summary_item=review_summary_item,
            review_summary_is_clutch=review_summary_is_clutch,
        )

    normalized_why_items: List[str] = []
    for item in why_items:
        candidate = item
        if top_moment and (
            _summary_texts_overlap(candidate, lead_swing_factor)
            or (top_moment_base and top_moment_base in candidate)
            or ("WPA" in candidate and "승부처" in candidate)
        ):
            if result_margin == 1:
                candidate = (
                    f"{winner_name}는 고레버리지 기회를 끝까지 지켜내며 결과를 만들었습니다."
                    if winner_name
                    else "고레버리지 기회를 끝까지 지켜낸 대응이 결과를 만들었습니다."
                )
            else:
                candidate = (
                    f"{winner_name}는 고레버리지 기회를 득점 흐름으로 연결하며 주도권을 잡았습니다."
                    if winner_name
                    else "고레버리지 기회를 득점 흐름으로 연결한 대응이 주도권을 만들었습니다."
                )
        _append_distinct_note_part(normalized_why_items, candidate)
    if normalized_why_items:
        analysis["why_it_matters"] = normalized_why_items[:3]

    normalized_watch_items: List[str] = []
    if top_moment:
        _append_distinct_note_part(
            normalized_watch_items,
            _build_completed_review_watch_point(
                top_moment=top_moment,
                review_summary_item=review_summary_item,
            ),
        )
    for item in watch_items:
        candidate = item
        if top_moment and (
            _summary_texts_overlap(candidate, lead_swing_factor)
            or (top_moment_base and top_moment_base in candidate)
        ):
            candidate = _build_completed_review_watch_point(
                top_moment=top_moment,
                review_summary_item=review_summary_item,
            )
        _append_distinct_note_part(normalized_watch_items, candidate)
    if normalized_watch_items:
        analysis["watch_points"] = normalized_watch_items[:3]

    return updated


def _normalize_scheduled_partial_analysis_sections(
    response_payload: Dict[str, Any],
    *,
    evidence: GameEvidence,
    grounding_reasons: List[str],
    tool_results: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if not tool_results or not _is_scheduled_partial_context(
        evidence.game_status_bucket,
        grounding_reasons,
    ):
        return response_payload

    updated = deepcopy(response_payload)
    template = _build_scheduled_team_level_deterministic_analysis(
        evidence, tool_results
    )
    analysis = updated.get("analysis")
    if not isinstance(analysis, dict):
        analysis = {}
        updated["analysis"] = analysis

    summary = _clean_summary_text(analysis.get("summary"))
    if not summary or _texts_are_redundant(summary, analysis.get("verdict")):
        analysis["summary"] = template.get("summary") or summary or ""

    if template.get("verdict"):
        analysis["verdict"] = template["verdict"]
    if template.get("why_it_matters"):
        analysis["why_it_matters"] = list(template["why_it_matters"][:3])
    if template.get("swing_factors"):
        analysis["swing_factors"] = list(template["swing_factors"][:3])
    if template.get("watch_points"):
        analysis["watch_points"] = list(template["watch_points"][:3])
    if template.get("uncertainty"):
        analysis["uncertainty"] = list(template["uncertainty"][:2])

    # 빈 경우에만 결정론 template 로 백필(기존 값 보존). risks 가 비면 프론트의
    # 리스크 관리 섹션이 빈 상태 박스로만 노출되므로 최소 1건을 보장한다.
    for key, limit in (("risks", 2), ("strengths", 4), ("weaknesses", 3)):
        existing = analysis.get(key)
        if not isinstance(existing, list) or len(existing) == 0:
            template_items = template.get(key)
            if isinstance(template_items, list) and template_items:
                analysis[key] = list(template_items[:limit])

    rebuilt_note = _rebuild_scheduled_coach_note(analysis)
    if rebuilt_note:
        updated["coach_note"] = rebuilt_note

    return updated


def _align_completed_review_markdown_sections(
    markdown: str,
    response_payload: Dict[str, Any],
    *,
    evidence: GameEvidence,
) -> str:
    if not _is_completed_review(evidence):
        return str(markdown or "")

    analysis = response_payload.get("analysis") or {}
    if not isinstance(analysis, dict):
        return str(markdown or "")

    updated = str(markdown or "")
    section_candidates = (
        (
            "## 결과 진단",
            _clean_summary_text(analysis.get("verdict") or analysis.get("summary")),
        ),
        (
            "## 결과를 가른 이유",
            _clean_summary_text(
                next(
                    (
                        item
                        for item in (analysis.get("why_it_matters") or [])
                        if _clean_summary_text(item)
                    ),
                    analysis.get("summary"),
                )
            ),
        ),
        (
            "## 실제 전환점",
            _clean_summary_text(
                next(
                    (
                        item
                        for item in (analysis.get("swing_factors") or [])
                        if _clean_summary_text(item)
                    ),
                    None,
                )
            ),
        ),
        (
            "## 다시 볼 장면",
            _clean_summary_text(
                next(
                    (
                        item
                        for item in (analysis.get("watch_points") or [])
                        if _clean_summary_text(item)
                    ),
                    next(
                        (
                            item
                            for item in (analysis.get("swing_factors") or [])
                            if _clean_summary_text(item)
                        ),
                        analysis.get("verdict"),
                    ),
                )
            ),
        ),
    )

    for header, candidate in section_candidates:
        if not candidate:
            continue
        body = f"- {candidate}"
        if header in updated:
            updated = _replace_markdown_section_body(updated, header, body)
        else:
            updated = f"{updated.rstrip()}\n\n{header}\n{body}\n"

    return _normalize_detailed_markdown_layout(updated)


def _align_scheduled_partial_markdown_sections(
    markdown: str,
    response_payload: Dict[str, Any],
    *,
    evidence: GameEvidence,
    grounding_reasons: List[str],
    tool_results: Optional[Dict[str, Any]] = None,
) -> str:
    if not _is_scheduled_partial_context(
        evidence.game_status_bucket,
        grounding_reasons,
    ):
        return str(markdown or "")

    analysis = response_payload.get("analysis") or {}
    if not isinstance(analysis, dict):
        return str(markdown or "")

    updated = str(markdown or "")
    if tool_results and "## 경기 전 스냅샷" not in updated:
        snapshot_lines = _build_scheduled_team_level_snapshot_lines(
            evidence, tool_results
        )
        if snapshot_lines:
            snapshot = "## 경기 전 스냅샷\n" + "\n".join(snapshot_lines)
            updated = (
                f"{snapshot}\n\n{updated.strip()}" if updated.strip() else snapshot
            )
    section_candidates = (
        (
            "## 코치 판단",
            _clean_summary_text(analysis.get("verdict") or analysis.get("summary")),
        ),
        (
            "## 왜 중요한가",
            _clean_summary_text(
                next(
                    (
                        item
                        for item in (analysis.get("why_it_matters") or [])
                        if _clean_summary_text(item)
                    ),
                    analysis.get("summary"),
                )
            ),
        ),
        (
            "## 승부 스윙 포인트",
            _clean_summary_text(
                next(
                    (
                        item
                        for item in (analysis.get("swing_factors") or [])
                        if _clean_summary_text(item)
                    ),
                    None,
                )
            ),
        ),
        (
            "## 체크 포인트",
            _clean_summary_text(
                next(
                    (
                        item
                        for item in (analysis.get("watch_points") or [])
                        if _clean_summary_text(item)
                    ),
                    None,
                )
            ),
        ),
    )

    for header, candidate in section_candidates:
        if not candidate:
            continue
        body = f"- {candidate}"
        if header in updated:
            updated = _replace_markdown_section_body(updated, header, body)
        else:
            updated = f"{updated.rstrip()}\n\n{header}\n{body}\n"

    return _normalize_detailed_markdown_layout(updated)


def _ensure_scheduled_snapshot_section(
    markdown: str,
    *,
    evidence: Optional[GameEvidence],
    tool_results: Optional[Dict[str, Any]],
) -> str:
    if (
        not evidence
        or evidence.game_status_bucket != "SCHEDULED"
        or not tool_results
        or "## 경기 전 스냅샷" in str(markdown or "")
    ):
        return str(markdown or "")

    snapshot_lines = _build_scheduled_team_level_snapshot_lines(evidence, tool_results)
    if not snapshot_lines:
        return str(markdown or "")

    snapshot = "## 경기 전 스냅샷\n" + "\n".join(snapshot_lines)
    existing = str(markdown or "").strip()
    updated = f"{snapshot}\n\n{existing}" if existing else snapshot
    return _normalize_detailed_markdown_layout(updated)


def _ensure_detailed_markdown(
    response_payload: Dict[str, Any],
    resolved_focus: Optional[List[str]] = None,
    grounding_warnings: Optional[List[str]] = None,
    evidence: Optional[GameEvidence] = None,
    tool_results: Optional[Dict[str, Any]] = None,
) -> None:
    """Ensure detailed_markdown contains all focus section headers."""
    existing_md = _normalize_detailed_markdown_layout(
        str(response_payload.get("detailed_markdown") or "")
    )
    response_payload["detailed_markdown"] = existing_md
    existing_md = _normalize_completed_review_focus_sections(
        existing_md,
        response_payload,
        resolved_focus=resolved_focus,
        grounding_warnings=grounding_warnings,
        evidence=evidence,
        tool_results=tool_results,
    )
    existing_md = _populate_empty_focus_sections(
        existing_md,
        response_payload,
        resolved_focus=resolved_focus,
        grounding_warnings=grounding_warnings,
        evidence=evidence,
        tool_results=tool_results,
    )
    existing_md = _ensure_scheduled_snapshot_section(
        existing_md,
        evidence=evidence,
        tool_results=tool_results,
    )
    existing_md = _normalize_detailed_markdown_layout(existing_md)
    response_payload["detailed_markdown"] = existing_md
    missing_focus_sections = _build_missing_focus_section_blocks(
        response_payload,
        resolved_focus=resolved_focus,
        grounding_warnings=grounding_warnings,
        evidence=evidence,
        tool_results=tool_results,
    )
    if not missing_focus_sections and existing_md:
        return
    if not existing_md:
        analysis = response_payload.get("analysis", {})
        sections: List[str] = list(missing_focus_sections)
        verdict = analysis.get("verdict") or analysis.get("summary")
        if verdict:
            sections.append(f"- {verdict}")
        for key in ("why_it_matters", "swing_factors", "watch_points"):
            items = analysis.get(key) or []
            for item in items[:2]:
                sections.append(f"- {item}")
        if analysis.get("uncertainty"):
            for item in analysis["uncertainty"][:1]:
                sections.append(f"- {item}")
        if sections:
            response_payload["detailed_markdown"] = _normalize_detailed_markdown_layout(
                "\n".join(sections)
            )
    else:
        prefix = "\n".join(missing_focus_sections)
        insertion_end = 0
        game_status_bucket = (
            evidence.game_status_bucket if evidence is not None else None
        )
        for focus in resolved_focus or []:
            header = _focus_section_header(focus, game_status_bucket)
            if not header:
                continue
            span = _find_markdown_section_span(existing_md, header)
            if span:
                insertion_end = max(insertion_end, span[1])
        if insertion_end > 0:
            combined = (
                existing_md[:insertion_end].rstrip()
                + "\n\n"
                + prefix
                + "\n\n"
                + existing_md[insertion_end:].lstrip()
            )
        else:
            combined = prefix + "\n\n" + existing_md
        response_payload["detailed_markdown"] = _normalize_detailed_markdown_layout(
            combined
        )


def _postprocess_coach_response_payload(
    response_payload: Dict[str, Any],
    *,
    evidence: GameEvidence,
    used_evidence: List[str],
    grounding_reasons: List[str],
    grounding_warnings: Optional[List[str]] = None,
    tool_results: Optional[Dict[str, Any]] = None,
    resolved_focus: Optional[List[str]] = None,
) -> Dict[str, Any]:
    processed = _sanitize_response_placeholders(
        response_payload,
        used_evidence=used_evidence,
    )
    processed = _normalize_response_team_display(
        processed,
        evidence=evidence,
    )
    processed = _soften_scheduled_partial_tone(
        processed,
        game_status_bucket=evidence.game_status_bucket,
        grounding_reasons=grounding_reasons,
    )
    processed = _normalize_response_markdown_layout(processed)
    processed = _cleanup_response_language_quality(processed)
    processed = _polish_scheduled_partial_response(
        processed,
        game_status_bucket=evidence.game_status_bucket,
        grounding_reasons=grounding_reasons,
    )
    processed = _sanitize_scheduled_unconfirmed_lineup_entities(
        processed,
        evidence=evidence,
        grounding_reasons=grounding_reasons,
        tool_results=tool_results,
        resolved_focus=resolved_focus,
    )
    processed = _normalize_scheduled_partial_analysis_sections(
        processed,
        evidence=evidence,
        grounding_reasons=grounding_reasons,
        tool_results=tool_results,
    )
    processed["detailed_markdown"] = _align_scheduled_partial_markdown_sections(
        str(processed.get("detailed_markdown") or ""),
        processed,
        evidence=evidence,
        grounding_reasons=grounding_reasons,
        tool_results=tool_results,
    )
    processed = _enforce_completed_result_anchor(
        processed,
        evidence=evidence,
        tool_results=tool_results,
        resolved_focus=resolved_focus,
        grounding_warnings=grounding_warnings,
    )
    processed = _normalize_completed_review_analysis_sections(
        processed,
        evidence=evidence,
        tool_results=tool_results,
    )
    _ensure_completed_review_markdown_sections(
        processed,
        evidence=evidence,
    )
    processed["detailed_markdown"] = _align_completed_review_markdown_sections(
        str(processed.get("detailed_markdown") or ""),
        processed,
        evidence=evidence,
    )
    processed["detailed_markdown"] = _normalize_completed_review_focus_sections(
        str(processed.get("detailed_markdown") or ""),
        processed,
        resolved_focus=resolved_focus,
        grounding_warnings=grounding_warnings,
        evidence=evidence,
        tool_results=tool_results,
    )
    return processed
