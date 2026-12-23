"""Deterministic analysis, win-probability, metrics, and focus summaries for AI Coach.

Extracted from ``app/routers/coach.py``. Re-exported from there so existing
callers and tests keep working unchanged. Helpers that still live in the router
are looked up on it at call time, which avoids circular imports.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .deterministic import (
    _finalize_deterministic_metrics,
    _should_use_team_level_scheduled_fallback,
)
from .evidence_assessment import (
    _has_confirmed_lineup_details,
    _is_completed_review,
    _starter_announcement_due_at_kst,
)
from .evidence_collector import _clean_summary_text, _normalize_name_token
from .models import GameEvidence


def _router():
    from ..routers import coach as _coach

    return _coach


def _recent_sample_size(team_data: Dict[str, Any]) -> int:
    summary = _router()._recent_summary(team_data)
    return sum(int(summary.get(key, 0) or 0) for key in ("wins", "losses", "draws"))


def _recent_record_metric_fragment(team_name: str, team_data: Dict[str, Any]) -> str:
    summary = _router()._recent_summary(team_data)
    total_games = _recent_sample_size(team_data)
    if total_games >= 2:
        wins = int(summary.get("wins", 0) or 0)
        losses = int(summary.get("losses", 0) or 0)
        draws = int(summary.get("draws", 0) or 0)
        draw_text = f" {draws}무" if draws else ""
        return f"{team_name} {wins}승 {losses}패{draw_text}"

    team_score = _router()._team_form_score(team_data)
    if team_score is not None:
        signal = _router()._best_form_signal(
            team_data, "batters"
        ) or _router()._best_form_signal(team_data, "pitchers")
        return (
            f"{team_name} {_router()._form_status_trend_label((signal or {}).get('form_status'))} "
            f"(폼 점수 {team_score:.1f})"
        )

    return f"{team_name} 데이터 부족"


def _recent_focus_summary(team_name: str, team_data: Dict[str, Any]) -> str:
    total_games = _recent_sample_size(team_data)
    if total_games >= 2:
        return _router()._short_recent_form_text(team_name, team_data)

    team_score = _router()._team_form_score(team_data)
    if team_score is not None:
        signal = _router()._best_form_signal(
            team_data, "batters"
        ) or _router()._best_form_signal(team_data, "pitchers")
        return (
            f"{team_name}는 팀 폼 점수 {team_score:.1f}점을 기록하며 최근 흐름이 "
            f"{_router()._form_status_trend_label((signal or {}).get('form_status'))}입니다."
        )

    return f"{team_name} 최근 흐름은 확인 가능한 표본이 부족합니다."


def _scheduled_team_level_recent_focus_summary(
    evidence: GameEvidence,
    tool_results: Dict[str, Any],
) -> str:
    away_text = _recent_focus_summary(
        evidence.away_team_name, tool_results.get("away", {}) or {}
    )
    home_text = _recent_focus_summary(
        evidence.home_team_name, tool_results.get("home", {}) or {}
    )
    return f"{away_text} / {home_text}"


def _scheduled_team_level_starter_summary(evidence: GameEvidence) -> str:
    if evidence.home_pitcher and evidence.away_pitcher:
        return (
            f"발표 선발은 {evidence.away_team_name} {evidence.away_pitcher} / "
            f"{evidence.home_team_name} {evidence.home_pitcher}입니다."
        )
    if evidence.home_pitcher or evidence.away_pitcher:
        return (
            f"발표 선발은 {evidence.away_team_name} {evidence.away_pitcher or '미정'} / "
            f"{evidence.home_team_name} {evidence.home_pitcher or '미정'}입니다."
        )
    return "양 팀 모두 선발 발표 전이라 초반 매치업은 보수적으로 봐야 합니다."


def _scheduled_team_level_bullpen_summary(
    evidence: GameEvidence,
    tool_results: Dict[str, Any],
) -> str:
    home_adv = _router()._advanced_metrics(tool_results.get("home", {}) or {})
    away_adv = _router()._advanced_metrics(tool_results.get("away", {}) or {})
    home_bullpen = _router()._safe_percent_value(
        home_adv.get("fatigue_index", {}).get("bullpen_share")
    )
    away_bullpen = _router()._safe_percent_value(
        away_adv.get("fatigue_index", {}).get("bullpen_share")
    )

    if away_bullpen and home_bullpen:
        if abs(away_bullpen - home_bullpen) >= 3.0:
            lean_team = (
                evidence.away_team_name
                if away_bullpen < home_bullpen
                else evidence.home_team_name
            )
            return (
                f"불펜 비중은 {evidence.away_team_name} {away_bullpen:.1f}% / "
                f"{evidence.home_team_name} {home_bullpen:.1f}%로, "
                f"{lean_team} 쪽이 후반 운용 여유를 보입니다."
            )
        return (
            f"불펜 비중은 {evidence.away_team_name} {away_bullpen:.1f}% / "
            f"{evidence.home_team_name} {home_bullpen:.1f}%로 큰 격차는 아닙니다."
        )

    if away_bullpen or home_bullpen:
        known_team = (
            evidence.away_team_name if away_bullpen else evidence.home_team_name
        )
        known_value = away_bullpen if away_bullpen else home_bullpen
        return (
            f"{known_team} 불펜 비중은 {known_value:.1f}%로 확인되지만, "
            "상대 팀 운용 데이터는 부족합니다."
        )

    return (
        "양 팀 모두 불펜 운용과 최근 소모 흐름 데이터가 부족해 "
        "경기 후반 대응력은 실전에서 확인이 필요합니다."
    )


def _scheduled_team_level_bullpen_metric_value(
    evidence: GameEvidence,
    tool_results: Dict[str, Any],
) -> str:
    home_adv = _router()._advanced_metrics(tool_results.get("home", {}) or {})
    away_adv = _router()._advanced_metrics(tool_results.get("away", {}) or {})
    home_bullpen = _router()._safe_percent_value(
        home_adv.get("fatigue_index", {}).get("bullpen_share")
    )
    away_bullpen = _router()._safe_percent_value(
        away_adv.get("fatigue_index", {}).get("bullpen_share")
    )

    if away_bullpen and home_bullpen:
        return (
            f"{evidence.away_team_name} {away_bullpen:.1f}% / "
            f"{evidence.home_team_name} {home_bullpen:.1f}%"
        )

    if away_bullpen or home_bullpen:
        known_team = (
            evidence.away_team_name if away_bullpen else evidence.home_team_name
        )
        known_value = away_bullpen if away_bullpen else home_bullpen
        return f"{known_team} {known_value:.1f}% / 상대 데이터 부족"

    return "양 팀 모두 불펜 운용 데이터 부족"


def _scheduled_team_level_batting_summary(
    evidence: GameEvidence,
    tool_results: Dict[str, Any],
) -> str:
    home_adv = _router()._advanced_metrics(tool_results.get("home", {}) or {})
    away_adv = _router()._advanced_metrics(tool_results.get("away", {}) or {})
    away_ops = away_adv.get("metrics", {}).get("batting", {}).get("ops")
    home_ops = home_adv.get("metrics", {}).get("batting", {}).get("ops")

    if away_ops is not None or home_ops is not None:
        away_ops_value = float(away_ops or 0.0)
        home_ops_value = float(home_ops or 0.0)
        edge_team = (
            evidence.away_team_name
            if away_ops_value >= home_ops_value
            else evidence.home_team_name
        )
        return (
            f"{evidence.away_team_name} 출루·장타 지표 {away_ops_value:.3f} / "
            f"{evidence.home_team_name} 출루·장타 지표 {home_ops_value:.3f}로 "
            f"{edge_team}의 득점 연결력이 더 좋아 보입니다."
        )

    return "득점 연결력 비교에 필요한 출루·장타 지표가 충분하지 않습니다."


def _scheduled_team_level_swing_summary(evidence: GameEvidence) -> str:
    if evidence.home_pitcher and evidence.away_pitcher:
        return "발표 선발 뒤 첫 불펜 카드가 핵심 변수입니다."
    if evidence.home_pitcher or evidence.away_pitcher:
        return "선발 한 축만 공개돼 첫 투수 교체 시점이 핵심 변수입니다."
    return "선발 발표 전이라 첫 투수 교체 시점이 핵심 변수입니다."


def _scheduled_team_level_watch_points(evidence: GameEvidence) -> List[str]:
    primary = (
        "첫 득점 직후 어느 팀이 먼저 불펜 카드로 반응하는지 확인할 필요가 있습니다."
    )
    secondary = (
        "상위 타순 출루가 실제 득점으로 이어지는지 확인할 필요가 있습니다."
        if _has_confirmed_lineup_details(evidence)
        else "경기 직전 발표되는 라인업 변화 여부를 확인할 필요가 있습니다."
    )
    return [primary, secondary]


def _build_scheduled_team_level_snapshot_lines(
    evidence: GameEvidence,
    tool_results: Dict[str, Any],
) -> List[str]:
    """Render a bullet snapshot per team for scheduled deterministic markdown."""

    lines: List[str] = []
    for team_name, team_data in (
        (evidence.away_team_name, tool_results.get("away", {}) or {}),
        (evidence.home_team_name, tool_results.get("home", {}) or {}),
    ):
        recent = _recent_record_metric_fragment(team_name, team_data)
        adv = _router()._advanced_metrics(team_data)
        ops_value = adv.get("metrics", {}).get("batting", {}).get("ops")
        bullpen_share = _router()._safe_percent_value(
            adv.get("fatigue_index", {}).get("bullpen_share")
        )

        fragments: List[str] = []
        if recent and "데이터 부족" not in recent:
            fragments.append(f"최근 **{recent}**")
        if ops_value is not None:
            try:
                fragments.append(f"출루·장타 지표 **{float(ops_value):.3f}**")
            except (TypeError, ValueError):
                pass
        if bullpen_share:
            fragments.append(f"불펜 비중 **{bullpen_share:.1f}%**")

        if fragments:
            lines.append(f"- **{team_name}**: " + ", ".join(fragments))
        else:
            lines.append(f"- **{team_name}**: 최근 공개 지표가 부족해 집계 대기 중")

    if evidence.away_pitcher or evidence.home_pitcher:
        starter_line = (
            f"- 발표 선발: {evidence.away_team_name} {evidence.away_pitcher or '미정'} / "
            f"{evidence.home_team_name} {evidence.home_pitcher or '미정'}"
        )
        lines.append(starter_line)
    return lines


def _recent_win_rate(summary: Dict[str, Any]) -> Optional[float]:
    wins = int(summary.get("wins", 0) or 0)
    losses = int(summary.get("losses", 0) or 0)
    draws = int(summary.get("draws", 0) or 0)
    total_games = wins + losses + draws
    if total_games <= 0:
        return None
    return (wins + 0.5 * draws) / total_games


def _calculate_pre_game_win_probability(
    tool_results: Dict[str, Any],
    *,
    home_advantage: float = 0.04,
) -> Optional[float]:
    """Log5-based pre-game win probability for the home team.

    Uses recent-form win rate (last ~10 games) as the base statistic.
    Returns None if either team has < 3 recent games (insufficient data).
    Clamped to [0.30, 0.75] to prevent extreme outliers.
    """
    home_data = tool_results.get("home") or {}
    away_data = tool_results.get("away") or {}
    home_recent_summary = _router()._recent_summary(home_data)
    away_recent_summary = _router()._recent_summary(away_data)
    home_games = _recent_sample_size(home_data)
    away_games = _recent_sample_size(away_data)

    if home_games < 3 or away_games < 3:
        return None

    hw = _recent_win_rate(home_recent_summary)
    aw = _recent_win_rate(away_recent_summary)

    if hw is None or aw is None:
        return None

    # Log5 formula
    denom = hw * (1.0 - aw) + aw * (1.0 - hw) + 1e-9
    p = hw * (1.0 - aw) / denom
    p += home_advantage

    return max(0.30, min(0.75, round(p, 3)))


def _attach_scheduled_win_probability(
    meta_defaults: Dict[str, Any],
    *,
    game_status_bucket: str,
    tool_results: Dict[str, Any],
    response_payload: Optional[Dict[str, Any]] = None,
) -> None:
    """SCHEDULED 경기의 meta 에 홈팀 사전 승률을 채운다.

    프론트 다이얼로그 승률 hero 는 meta 의 ``win_probability_home`` 을 읽으므로,
    auto_brief 뿐 아니라 manual_detail(예측 다이얼로그)·LLM 경로에도 동일하게 설정한다.
    LLM 응답 payload 에 유효한 값(0~1)이 있으면 우선 사용하고, 없으면 최근 폼 기반
    Log5 계산값을 사용한다. 계산 불가(데이터 부족)면 키를 설정하지 않아
    프론트의 ``initialWinProbabilityHome`` fallback 이 동작하게 둔다.
    """
    if str(game_status_bucket or "").upper() != "SCHEDULED":
        return
    if isinstance(response_payload, dict):
        raw = response_payload.get("win_probability_home")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            value = float(raw)
            if 0.0 <= value <= 1.0:
                meta_defaults["win_probability_home"] = round(value, 3)
                return
    pre_game_prob = _calculate_pre_game_win_probability(tool_results)
    if pre_game_prob is not None:
        meta_defaults["win_probability_home"] = pre_game_prob


def _scheduled_recent_edge_delta(
    home_data: Dict[str, Any],
    away_data: Dict[str, Any],
) -> float:
    home_recent_summary = _router()._recent_summary(home_data)
    away_recent_summary = _router()._recent_summary(away_data)
    home_recent_games = _recent_sample_size(home_data)
    away_recent_games = _recent_sample_size(away_data)
    home_form_score = _router()._team_form_score(home_data)
    away_form_score = _router()._team_form_score(away_data)

    delta = 0.0
    supported = False
    if home_recent_games >= 2 and away_recent_games >= 2:
        supported = True
        home_win_rate = _recent_win_rate(home_recent_summary) or 0.0
        away_win_rate = _recent_win_rate(away_recent_summary) or 0.0
        delta += (home_win_rate - away_win_rate) * 1.2

        home_run_diff_per_game = int(home_recent_summary.get("run_diff", 0) or 0) / max(
            home_recent_games, 1
        )
        away_run_diff_per_game = int(away_recent_summary.get("run_diff", 0) or 0) / max(
            away_recent_games, 1
        )
        delta += (home_run_diff_per_game - away_run_diff_per_game) * 0.10

    if home_form_score is not None or away_form_score is not None:
        supported = True
        delta += ((home_form_score or 0.0) - (away_form_score or 0.0)) / 120.0

    if not supported:
        return 0.0
    return delta


def _scheduled_edge_team_from_delta(
    delta: float,
    *,
    home_name: str,
    away_name: str,
    threshold: float,
) -> Optional[str]:
    if abs(delta) < threshold:
        return None
    return home_name if delta > 0 else away_name


def _scheduled_primary_edge_assessment(
    *,
    home_name: str,
    away_name: str,
    recent_delta: float,
    ops_delta: float,
) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    recent_edge_team = _scheduled_edge_team_from_delta(
        recent_delta,
        home_name=home_name,
        away_name=away_name,
        threshold=0.08,
    )
    ops_edge_team = _scheduled_edge_team_from_delta(
        ops_delta,
        home_name=home_name,
        away_name=away_name,
        threshold=0.015,
    )
    composite_delta = recent_delta * 0.72 + ops_delta * 1.30
    edge_team = _scheduled_edge_team_from_delta(
        composite_delta,
        home_name=home_name,
        away_name=away_name,
        threshold=0.10,
    )
    if not edge_team:
        return None, None, None, None

    trailing_team = away_name if edge_team == home_name else home_name
    if recent_edge_team == edge_team and ops_edge_team == edge_team:
        return edge_team, trailing_team, "recent_ops", ops_edge_team
    if recent_edge_team == edge_team:
        if ops_edge_team and ops_edge_team != edge_team:
            return edge_team, trailing_team, "recent_slight", ops_edge_team
        return edge_team, trailing_team, "recent", ops_edge_team
    if ops_edge_team == edge_team:
        if recent_edge_team and recent_edge_team != edge_team:
            return edge_team, trailing_team, "ops_slight", recent_edge_team
        return edge_team, trailing_team, "ops", recent_edge_team
    return edge_team, trailing_team, "composite", None


def _scheduled_team_level_verdict(
    *,
    edge_team: Optional[str],
    edge_source: Optional[str],
) -> str:
    if not edge_team:
        return "절대 우위를 단정하기 어렵습니다."
    if edge_source == "recent_ops":
        return f"{edge_team}가 최근 흐름과 득점 연결력에서 앞섭니다."
    if edge_source == "ops":
        return f"{edge_team}가 득점 연결력에서 한 발 앞섭니다."
    if edge_source == "ops_slight":
        return f"{edge_team}가 득점 연결력 우세로 근소하게 앞섭니다."
    if edge_source == "recent":
        return f"{edge_team}가 최근 흐름에서 한 발 앞섭니다."
    if edge_source == "recent_slight":
        return f"{edge_team}가 최근 흐름 우세로 근소하게 앞섭니다."
    if edge_source == "composite":
        return f"{edge_team}가 팀 단위 지표를 종합하면 근소하게 앞섭니다."
    return f"{edge_team}가 팀 단위 지표에서 한 발 앞섭니다."


def _build_scheduled_team_level_why_it_matters(
    *,
    edge_team: Optional[str],
    trailing_team: Optional[str],
    edge_source: Optional[str],
    secondary_edge_team: Optional[str],
    recent_reason: Optional[str],
    ops_reason: Optional[str],
    bullpen_reason: Optional[str],
) -> List[str]:
    ordered: List[str] = []
    if edge_team and edge_source == "recent_ops":
        _router()._append_distinct_note_part(
            ordered,
            f"{edge_team}가 최근 흐름과 출루·장타 지표를 함께 앞세워 초중반 주도권을 먼저 잡을 가능성이 있습니다.",
        )
    elif edge_team and edge_source == "recent_slight":
        _router()._append_distinct_note_part(
            ordered,
            f"{edge_team}가 최근 흐름 우위로 경기 중반 운영 선택지를 먼저 확보할 가능성이 있습니다.",
        )
        _router()._append_distinct_note_part(
            ordered,
            f"{secondary_edge_team or trailing_team}도 출루·장타 지표 우위로 초반 선취점 반격 여지는 남아 있습니다.",
        )
    elif edge_team and edge_source == "ops_slight":
        _router()._append_distinct_note_part(
            ordered,
            f"{edge_team}가 출루·장타 지표 우위로 초반 선취점 압박을 먼저 걸 수 있습니다.",
        )
        _router()._append_distinct_note_part(
            ordered,
            f"{secondary_edge_team or trailing_team}도 최근 흐름 반등으로 경기 중반 대응 여지는 남아 있습니다.",
        )
    elif edge_team and edge_source == "composite":
        _router()._append_distinct_note_part(
            ordered,
            f"{edge_team}가 최근 흐름과 득점 연결력을 종합하면 운영 선택지를 조금 더 넓게 가져갈 가능성이 있습니다.",
        )

    if edge_source in {"recent_ops", "recent_slight", "recent", "composite"}:
        _router()._append_distinct_note_part(ordered, recent_reason)
        _router()._append_distinct_note_part(ordered, ops_reason)
    elif edge_source in {"ops_slight", "ops"}:
        _router()._append_distinct_note_part(ordered, ops_reason)
        _router()._append_distinct_note_part(ordered, recent_reason)
    else:
        _router()._append_distinct_note_part(ordered, recent_reason)
        _router()._append_distinct_note_part(ordered, ops_reason)

    _router()._append_distinct_note_part(ordered, bullpen_reason)
    return ordered[:3]


def _scheduled_team_level_focus_summary(
    focus: str,
    evidence: GameEvidence,
    tool_results: Dict[str, Any],
) -> str:
    if focus == "recent_form":
        return _scheduled_team_level_recent_focus_summary(evidence, tool_results)
    if focus == "bullpen":
        return _scheduled_team_level_bullpen_summary(evidence, tool_results)
    if focus == "starter":
        return _scheduled_team_level_starter_summary(evidence)
    if focus == "batting":
        return _scheduled_team_level_batting_summary(evidence, tool_results)
    return _router().FOCUS_SECTION_GENERIC_SUMMARIES.get(
        focus, "확인 가능한 실데이터 기준으로 추가 근거가 제한적입니다."
    )


def _focus_metric_value(
    response_payload: Optional[Dict[str, Any]],
    focus: str,
) -> Optional[str]:
    if not isinstance(response_payload, dict):
        return None
    metric_labels = _router().FOCUS_SECTION_METRIC_LABELS.get(focus, ())
    for metric in response_payload.get("key_metrics", []) or []:
        if not isinstance(metric, dict):
            continue
        label = str(metric.get("label") or "").strip()
        value = _clean_summary_text(str(metric.get("value") or ""))
        if label in metric_labels and value:
            return value
    return None


def _focus_warning_by_keywords(
    grounding_warnings: Optional[List[str]],
    keywords: Tuple[str, ...],
) -> Optional[str]:
    for warning in grounding_warnings or []:
        warning_text = _clean_summary_text(str(warning or ""))
        if warning_text and any(keyword in warning_text for keyword in keywords):
            return warning_text
    return None


def _analysis_focus_candidate_texts(
    response_payload: Optional[Dict[str, Any]],
    *,
    keywords: Tuple[str, ...],
) -> List[str]:
    if not isinstance(response_payload, dict):
        return []
    analysis = response_payload.get("analysis") or {}
    if not isinstance(analysis, dict):
        return []

    candidates: List[str] = []
    for item in analysis.get("strengths") or []:
        text = _clean_summary_text(item)
        if text and any(keyword in text for keyword in keywords):
            candidates.append(text)
    for item in analysis.get("weaknesses") or []:
        text = _clean_summary_text(item)
        if text and any(keyword in text for keyword in keywords):
            candidates.append(text)
    for risk in analysis.get("risks") or []:
        if not isinstance(risk, dict):
            continue
        description = _clean_summary_text(risk.get("description"))
        if description and any(keyword in description for keyword in keywords):
            candidates.append(description)
    for key in ("watch_points", "uncertainty"):
        for item in analysis.get(key) or []:
            text = _clean_summary_text(item)
            if text and any(keyword in text for keyword in keywords):
                candidates.append(text)
    return candidates


def _is_informative_clutch_description(description: Optional[str]) -> bool:
    return any(char.isalnum() for char in str(description or ""))


def _completed_clutch_moment_text(
    moment: Dict[str, Any],
    *,
    with_wpa: bool = False,
) -> str:
    inning_label = _normalize_name_token(moment.get("inning_label")) or "핵심 이닝"
    batter_name = _normalize_name_token(moment.get("batter_name"))
    description = _normalize_name_token(moment.get("description"))
    wpa_value = moment.get("wpa_delta_pct", "데이터 부족")

    if description and inning_label and description.startswith(inning_label):
        description = description[len(inning_label) :].strip(" -:()[]")
        description = description or None
    if description and not _is_informative_clutch_description(description):
        description = None

    if batter_name:
        base = f"{inning_label} {batter_name} 타석"
    elif description:
        base = f"{inning_label} {description} 장면"
    else:
        base = f"{inning_label} 핵심 장면"

    if with_wpa:
        return f"{base}의 WPA {wpa_value}%p 변동"
    return base


def _compact_completed_focus_warning(
    focus: str,
    warning_text: Optional[str],
    evidence: Optional[GameEvidence] = None,
) -> Optional[str]:
    warning = _clean_summary_text(warning_text)
    if not warning:
        return None
    if focus == "matchup" and "상대 전적" in warning:
        return _router()._completed_focus_fallback_summary(evidence, "matchup_warning")
    if focus == "recent_form" and "최근" in warning:
        return _router()._completed_focus_fallback_summary(
            evidence, "recent_form_warning"
        )
    if focus == "bullpen" and "불펜" in warning:
        return _router()._completed_focus_fallback_summary(evidence, "bullpen_warning")
    if focus == "batting" and "타격" in warning:
        return _router()._completed_focus_fallback_summary(evidence, "batting_warning")
    return warning


def _stable_completed_copy_index(
    evidence: Optional[GameEvidence],
    salt: str,
    count: int,
) -> int:
    if count <= 1:
        return 0
    seed_parts = [
        salt,
        getattr(evidence, "game_id", None),
        getattr(evidence, "game_date", None),
        getattr(evidence, "away_team_code", None),
        getattr(evidence, "home_team_code", None),
    ]
    seed = "|".join(str(part or "") for part in seed_parts)
    value = sum((index + 1) * ord(char) for index, char in enumerate(seed))
    return value % count


def _completed_limited_recent_text(
    evidence: GameEvidence,
    team_name: Optional[str] = None,
    *,
    salt: str = "recent_form",
) -> str:
    base = _router()._completed_focus_fallback_summary(
        evidence, "recent_form", salt=salt
    )
    if not team_name:
        return base
    if base.startswith("최근 "):
        return f"{team_name} {base}"
    return f"{team_name}의 {base}"


def _completed_ops_weakness_text(
    evidence: GameEvidence,
    team_name: str,
    ops: float,
) -> str:
    variants = (
        f"{team_name}는 출루·장타 지표 {ops:.3f} 기준 득점 연결력 보강이 필요합니다.",
        f"{team_name}는 출루·장타 지표 {ops:.3f} 기준 득점 기회를 먼저 살려야 합니다.",
        f"{team_name}는 출루·장타 지표 {ops:.3f}라 출루 이후 장타 연결이 관건입니다.",
    )
    index = _stable_completed_copy_index(
        evidence,
        f"ops_weakness:{team_name}",
        len(variants),
    )
    return variants[index]


def _completed_review_recent_focus_summary(
    evidence: GameEvidence,
    tool_results: Dict[str, Any],
    response_payload: Optional[Dict[str, Any]] = None,
    *,
    prefer_payload: bool = True,
) -> str:
    metric_value = _focus_metric_value(response_payload, "recent_form")
    if prefer_payload and metric_value:
        return metric_value

    away_data = tool_results.get("away", {}) or {}
    home_data = tool_results.get("home", {}) or {}
    away_games = _recent_sample_size(away_data)
    home_games = _recent_sample_size(home_data)
    if away_games > 0 or home_games > 0:
        away_text = (
            _router()._short_recent_form_text(evidence.away_team_name, away_data)
            if away_games > 0
            else _completed_limited_recent_text(
                evidence,
                evidence.away_team_name,
                salt="recent_form:away",
            )
        )
        home_text = (
            _router()._short_recent_form_text(evidence.home_team_name, home_data)
            if home_games > 0
            else _completed_limited_recent_text(
                evidence,
                evidence.home_team_name,
                salt="recent_form:home",
            )
        )
        return f"{away_text} / {home_text}"

    return _completed_limited_recent_text(evidence)


def _completed_review_bullpen_focus_summary(
    evidence: GameEvidence,
    tool_results: Dict[str, Any],
    response_payload: Optional[Dict[str, Any]] = None,
    *,
    prefer_payload: bool = True,
) -> str:
    metric_value = _focus_metric_value(response_payload, "bullpen")
    if prefer_payload and metric_value:
        if "%" in metric_value:
            return f"불펜 비중은 {metric_value}입니다."
        return metric_value

    keywords = _router().FOCUS_SECTION_KEYWORDS.get("bullpen", ())
    if prefer_payload:
        for candidate in _analysis_focus_candidate_texts(
            response_payload,
            keywords=keywords,
        ):
            return candidate

    home_adv = _router()._advanced_metrics(tool_results.get("home", {}) or {})
    away_adv = _router()._advanced_metrics(tool_results.get("away", {}) or {})
    home_bullpen = _router()._safe_percent_value(
        home_adv.get("fatigue_index", {}).get("bullpen_share")
    )
    away_bullpen = _router()._safe_percent_value(
        away_adv.get("fatigue_index", {}).get("bullpen_share")
    )

    if away_bullpen and home_bullpen:
        if abs(away_bullpen - home_bullpen) >= 3.0:
            return (
                f"불펜 비중은 {evidence.away_team_name} {away_bullpen:.1f}% / "
                f"{evidence.home_team_name} {home_bullpen:.1f}%로 차이가 확인됩니다."
            )
        return (
            f"불펜 비중은 {evidence.away_team_name} {away_bullpen:.1f}% / "
            f"{evidence.home_team_name} {home_bullpen:.1f}%로 큰 격차는 확인되지 않았습니다."
        )

    if away_bullpen or home_bullpen:
        known_team = (
            evidence.away_team_name if away_bullpen else evidence.home_team_name
        )
        known_value = away_bullpen if away_bullpen else home_bullpen
        return f"{known_team} 불펜 비중 {known_value:.1f}%만 확인되고 상대 팀 데이터는 부족합니다."

    return _router()._completed_focus_fallback_summary(evidence, "bullpen")


def _completed_review_starter_focus_summary(
    evidence: GameEvidence,
    response_payload: Optional[Dict[str, Any]] = None,
    *,
    prefer_payload: bool = True,
) -> str:
    metric_value = _focus_metric_value(response_payload, "starter")
    if evidence.home_pitcher or evidence.away_pitcher:
        return (
            f"{evidence.away_team_name} {evidence.away_pitcher or '미정'} / "
            f"{evidence.home_team_name} {evidence.home_pitcher or '미정'}"
        )
    if prefer_payload and metric_value:
        return metric_value
    return _router()._completed_focus_fallback_summary(evidence, "starter")


def _completed_review_matchup_focus_summary(
    evidence: GameEvidence,
    tool_results: Dict[str, Any],
    response_payload: Optional[Dict[str, Any]] = None,
    grounding_warnings: Optional[List[str]] = None,
    *,
    prefer_payload: bool = True,
) -> str:
    metric_value = _focus_metric_value(response_payload, "matchup")
    if prefer_payload and metric_value:
        return metric_value

    if evidence.stage_label != "REGULAR" and evidence.series_state:
        return _router()._series_score_text(
            evidence
        ) or evidence.series_state.summary_text(
            evidence.home_team_name,
            evidence.away_team_name,
        )

    matchup = tool_results.get("matchup", {}) or {}
    summary = matchup.get("summary", {}) or {}
    if _router()._matchup_total_games(matchup) > 0:
        base = (
            f"{evidence.away_team_name} {summary.get('team2_wins', 0)}승 / "
            f"{evidence.home_team_name} {summary.get('team1_wins', 0)}승 / "
            f"{summary.get('draws', 0)}무"
        )
        if _router()._matchup_is_partial(matchup):
            return f"부분 확인 기준 상대 전적은 {base}입니다."
        return base

    warning_text = _focus_warning_by_keywords(
        grounding_warnings,
        _router().FOCUS_SECTION_KEYWORDS.get("matchup", ()),
    )
    if warning_text:
        return (
            _compact_completed_focus_warning("matchup", warning_text, evidence=evidence)
            or warning_text
        )

    return _router()._completed_focus_fallback_summary(evidence, "matchup")


def _completed_review_batting_focus_summary(
    evidence: GameEvidence,
    tool_results: Dict[str, Any],
    response_payload: Optional[Dict[str, Any]] = None,
    *,
    prefer_payload: bool = True,
) -> str:
    metric_value = _focus_metric_value(response_payload, "batting")
    if prefer_payload and metric_value:
        return metric_value

    home_adv = _router()._advanced_metrics(tool_results.get("home", {}) or {})
    away_adv = _router()._advanced_metrics(tool_results.get("away", {}) or {})
    away_ops = away_adv.get("metrics", {}).get("batting", {}).get("ops")
    home_ops = home_adv.get("metrics", {}).get("batting", {}).get("ops")
    if away_ops is not None or home_ops is not None:
        away_text = f"{float(away_ops):.3f}" if away_ops is not None else "데이터 부족"
        home_text = f"{float(home_ops):.3f}" if home_ops is not None else "데이터 부족"
        return f"{evidence.away_team_name} {away_text} / {evidence.home_team_name} {home_text}"

    return _router()._completed_focus_fallback_summary(evidence, "batting")


def _completed_review_focus_summary(
    focus: str,
    evidence: GameEvidence,
    tool_results: Dict[str, Any],
    response_payload: Optional[Dict[str, Any]] = None,
    grounding_warnings: Optional[List[str]] = None,
    *,
    prefer_payload: bool = True,
) -> str:
    if focus == "recent_form":
        return _completed_review_recent_focus_summary(
            evidence,
            tool_results,
            response_payload=response_payload,
            prefer_payload=prefer_payload,
        )
    if focus == "bullpen":
        return _completed_review_bullpen_focus_summary(
            evidence,
            tool_results,
            response_payload=response_payload,
            prefer_payload=prefer_payload,
        )
    if focus == "starter":
        return _completed_review_starter_focus_summary(
            evidence,
            response_payload=response_payload,
            prefer_payload=prefer_payload,
        )
    if focus == "matchup":
        return _completed_review_matchup_focus_summary(
            evidence,
            tool_results,
            response_payload=response_payload,
            grounding_warnings=grounding_warnings,
            prefer_payload=prefer_payload,
        )
    if focus == "batting":
        return _completed_review_batting_focus_summary(
            evidence,
            tool_results,
            response_payload=response_payload,
            prefer_payload=prefer_payload,
        )
    return _router().FOCUS_SECTION_GENERIC_SUMMARIES.get(
        focus, "확인 가능한 실데이터 기준으로 추가 근거가 제한적입니다."
    )


def _build_scheduled_team_level_deterministic_metrics(
    evidence: GameEvidence,
    tool_results: Dict[str, Any],
) -> List[Dict[str, Any]]:
    metrics: List[Dict[str, Any]] = []
    home_data = tool_results.get("home", {}) or {}
    away_data = tool_results.get("away", {}) or {}
    home_adv = _router()._advanced_metrics(home_data)
    away_adv = _router()._advanced_metrics(away_data)
    home_recent_summary = _router()._recent_summary(home_data)
    away_recent_summary = _router()._recent_summary(away_data)
    home_recent_games = _recent_sample_size(home_data)
    away_recent_games = _recent_sample_size(away_data)
    home_run_diff = int(home_recent_summary.get("run_diff", 0) or 0)
    away_run_diff = int(away_recent_summary.get("run_diff", 0) or 0)
    home_form_score = _router()._team_form_score(home_data)
    away_form_score = _router()._team_form_score(away_data)
    home_recent_games = _recent_sample_size(home_data)
    away_recent_games = _recent_sample_size(away_data)

    if (
        home_recent_games >= 2
        or away_recent_games >= 2
        or home_form_score is not None
        or away_form_score is not None
    ):
        recent_delta = 0.0
        if home_form_score is not None or away_form_score is not None:
            recent_delta = ((home_form_score or 0.0) - (away_form_score or 0.0)) / 100.0
        metrics.append(
            {
                "label": "최근 흐름",
                "value": (
                    f"{_recent_record_metric_fragment(evidence.away_team_name, away_data)} / "
                    f"{_recent_record_metric_fragment(evidence.home_team_name, home_data)}"
                ),
                "status": _router()._metric_status_from_delta(recent_delta),
                "trend": "neutral",
                "is_critical": False,
            }
        )

    away_ops = away_adv.get("metrics", {}).get("batting", {}).get("ops")
    home_ops = home_adv.get("metrics", {}).get("batting", {}).get("ops")
    if away_ops is not None or home_ops is not None:
        away_ops_value = float(away_ops or 0.0)
        home_ops_value = float(home_ops or 0.0)
        metrics.append(
            {
                "label": "팀 타격 생산성",
                "value": (
                    f"{evidence.away_team_name} OPS {away_ops_value:.3f} / "
                    f"{evidence.home_team_name} OPS {home_ops_value:.3f}"
                ),
                "status": _router()._metric_status_from_delta(
                    home_ops_value - away_ops_value
                ),
                "trend": "neutral",
                "is_critical": True,
            }
        )

    metrics.append(
        {
            "label": "불펜 운용",
            "value": _scheduled_team_level_bullpen_metric_value(evidence, tool_results),
            "status": "warning",
            "trend": "neutral",
            "is_critical": True,
        }
    )

    if evidence.home_pitcher or evidence.away_pitcher:
        metrics.append(
            {
                "label": "발표 선발",
                "value": (
                    f"{evidence.away_team_name} {evidence.away_pitcher or '미정'} / "
                    f"{evidence.home_team_name} {evidence.home_pitcher or '미정'}"
                ),
                "status": "warning",
                "trend": "neutral",
                "is_critical": True,
            }
        )
    else:
        metrics.append(
            {
                "label": "발표 선발",
                "value": (
                    f"{evidence.away_team_name} 미정 / {evidence.home_team_name} 미정"
                    " (경기 직전 확인 필요)"
                ),
                "status": "warning",
                "trend": "neutral",
                "is_critical": True,
            }
        )

    existing_labels = {str(metric.get("label") or "") for metric in metrics}
    if "최근 흐름" not in existing_labels:
        metrics.insert(
            0,
            {
                "label": "최근 흐름",
                "value": (
                    f"{evidence.away_team_name} 최근 표본 부족 / "
                    f"{evidence.home_team_name} 최근 표본 부족"
                ),
                "status": "neutral",
                "trend": "neutral",
                "is_critical": False,
            },
        )
    if "팀 타격 생산성" not in existing_labels:
        metrics.append(
            {
                "label": "득점 연결력",
                "value": "출루·장타 지표 집계 부족 — 정규시즌 누적 기준 보강 대기",
                "status": "neutral",
                "trend": "neutral",
                "is_critical": False,
            }
        )

    return _finalize_deterministic_metrics(metrics)


def _ensure_minimum_risks(
    risks: List[Dict[str, Any]],
    *,
    candidates: Optional[List[Dict[str, Any]]] = None,
    fallback: Optional[Dict[str, Any]] = None,
    minimum: int = 1,
) -> List[Dict[str, Any]]:
    """리스크가 ``minimum`` 미만이면 ``candidates`` → ``fallback`` 순으로 보강합니다.

    이미 채워진 리스크는 보존하고, 부족할 때만 *이미 계산된 내부 신호*에서 유도한
    후보로 채웁니다. 외부 데이터 호출이 없으므로 Baseball Data Policy를 위반하지
    않습니다. level은 항상 0/1/2로 강제합니다.
    """
    result: List[Dict[str, Any]] = []
    seen = set()
    for item in risks or []:
        if not isinstance(item, dict):
            continue
        desc = str(item.get("description") or "").strip()
        if not desc or desc in seen:
            continue
        result.append(item)
        seen.add(desc)
    for cand in candidates or []:
        if len(result) >= minimum:
            break
        if not isinstance(cand, dict):
            continue
        desc = str(cand.get("description") or "").strip()
        if not desc or desc in seen:
            continue
        result.append(cand)
        seen.add(desc)
    if not result and fallback and str(fallback.get("description") or "").strip():
        result.append(fallback)
    for item in result:
        if item.get("level") not in (0, 1, 2):
            item["level"] = 1
    return result


def _build_scheduled_team_level_deterministic_analysis(
    evidence: GameEvidence,
    tool_results: Dict[str, Any],
) -> Dict[str, Any]:
    home_name = evidence.home_team_name
    away_name = evidence.away_team_name
    home_data = tool_results.get("home", {}) or {}
    away_data = tool_results.get("away", {}) or {}
    home_adv = _router()._advanced_metrics(home_data)
    away_adv = _router()._advanced_metrics(away_data)
    home_form_score = _router()._team_form_score(home_data)
    away_form_score = _router()._team_form_score(away_data)
    home_form_signal = _router()._best_form_signal(
        home_data, "batters"
    ) or _router()._best_form_signal(home_data, "pitchers")
    away_form_signal = _router()._best_form_signal(
        away_data, "batters"
    ) or _router()._best_form_signal(away_data, "pitchers")
    home_ops = float(home_adv.get("metrics", {}).get("batting", {}).get("ops") or 0.0)
    away_ops = float(away_adv.get("metrics", {}).get("batting", {}).get("ops") or 0.0)
    recent_delta = _scheduled_recent_edge_delta(home_data, away_data)
    ops_delta = home_ops - away_ops

    strengths: List[str] = []
    weaknesses: List[str] = []
    risks: List[Dict[str, Any]] = []
    why_it_matters: List[str] = []
    swing_factors: List[str] = []
    watch_points: List[str] = []
    uncertainty: List[str] = []
    recent_reason: Optional[str] = None
    ops_reason: Optional[str] = None
    bullpen_reason: Optional[str] = None

    edge_team: Optional[str] = None
    trailing_team: Optional[str] = None
    edge_source: Optional[str] = None
    secondary_edge_team: Optional[str] = None
    ops_edge_team = _scheduled_edge_team_from_delta(
        ops_delta,
        home_name=home_name,
        away_name=away_name,
        threshold=0.015,
    )
    recent_edge_team = _scheduled_edge_team_from_delta(
        recent_delta,
        home_name=home_name,
        away_name=away_name,
        threshold=0.08,
    )

    if ops_edge_team:
        ops_lead_value = max(home_ops, away_ops)
        ops_trailing_value = min(home_ops, away_ops)
        ops_trailing_team = home_name if ops_edge_team == away_name else away_name
        strengths.append(
            f"{ops_edge_team}는 출루·장타 지표 {ops_lead_value:.3f}로 득점 연결력이 더 좋습니다."
        )
        weaknesses.append(
            f"{ops_trailing_team}는 출루·장타 지표 {ops_trailing_value:.3f}로 초반 득점 기회를 만드는 힘을 보강해야 합니다."
        )
        ops_reason = f"{ops_edge_team}가 출루·장타 지표에서 앞서 초반 선취점 압박을 먼저 걸 가능성이 있습니다."

    if recent_edge_team:
        strengths.append(f"{recent_edge_team}는 최근 득실 흐름에서 앞섰습니다.")
        recent_reason = f"최근 표본에서는 {recent_edge_team}가 득실 흐름 우위를 보여 경기 중반 운영 선택지가 더 넓습니다."

    edge_team, trailing_team, edge_source, secondary_edge_team = (
        _scheduled_primary_edge_assessment(
            home_name=home_name,
            away_name=away_name,
            recent_delta=recent_delta,
            ops_delta=ops_delta,
        )
    )

    for team_name, score, signal in (
        (away_name, away_form_score, away_form_signal),
        (home_name, home_form_score, home_form_signal),
    ):
        if score is None:
            continue
        status_label = _router()._form_status_trend_label(
            (signal or {}).get("form_status")
        )
        if status_label == "하락세":
            weaknesses.append(
                f"{team_name}는 팀 폼 점수 {score:.1f}점을 기록해 최근 흐름이 {status_label}입니다."
            )
        else:
            strengths.append(
                f"{team_name}는 팀 폼 점수 {score:.1f}점을 기록하며 최근 흐름이 {status_label}입니다."
            )

    bullpen_summary = _scheduled_team_level_bullpen_summary(evidence, tool_results)
    if "데이터가 부족" in bullpen_summary or "데이터는 부족" in bullpen_summary:
        weaknesses.append("양 팀 모두 불펜 운용과 최근 소모 흐름 데이터가 부족합니다.")
        risks.append(
            {
                "area": "bullpen",
                "level": 1,
                "description": "양 팀 모두 불펜 운용과 최근 소모 흐름 데이터가 부족합니다.",
            }
        )
    else:
        bullpen_reason = bullpen_summary

    swing_factors.append(_scheduled_team_level_swing_summary(evidence))
    watch_points.extend(_scheduled_team_level_watch_points(evidence))

    uncertainty.append(
        "라인업 미발표라 타순 기반 세부 매치업은 경기 직전까지 달라질 수 있습니다."
    )
    if not evidence.home_pitcher or not evidence.away_pitcher:
        due_at = _starter_announcement_due_at_kst(evidence.game_date)
        if due_at is not None:
            due_label = due_at.strftime("%-m월 %-d일 %H시")
            uncertainty.append(
                f"선발은 {due_label}(KST) 발표 예정이며, 발표 전까지 초반 흐름 해석은 보수적으로 봐야 합니다."
            )
        else:
            uncertainty.append(
                "공식 선발 발표 전이라 초반 흐름 해석은 보수적으로 봐야 합니다."
            )
        swing_factors.append(
            "선발 발표 후 투구 스타일 매치업에 따라 초반 유리 팀이 바뀔 수 있습니다."
        )
        home_pitcher_form = _router()._best_form_signal(home_data, "pitchers")
        away_pitcher_form = _router()._best_form_signal(away_data, "pitchers")
        if home_pitcher_form or away_pitcher_form:
            watch_points.append(
                "선발 발표 전이라 양 팀 불펜 투수의 최근 등판 흐름이 초반 전략 단서가 됩니다."
            )
        else:
            watch_points.append(
                "선발 미확정이므로 경기 직전 발표되는 선발과 불펜 대기 구성을 확인할 필요가 있습니다."
            )

    summary: str
    verdict: str
    if edge_team and trailing_team:
        if edge_source == "recent_ops":
            summary = (
                f"{edge_team}가 최근 흐름과 득점 연결력에서 모두 앞서 있지만, "
                f"{trailing_team}도 운영 변수 하나로 흐름을 뒤집을 여지는 남아 있습니다."
            )
        elif edge_source == "recent_slight":
            summary = (
                f"{edge_team}가 최근 전력 우세로 근소하게 앞서지만, "
                f"{(secondary_edge_team or trailing_team)}의 팀 타격 생산성 반격 여지는 남아 있습니다."
            )
        elif edge_source == "ops_slight":
            summary = (
                f"{edge_team}가 득점 연결력 우세로 근소하게 앞서지만, "
                f"{(secondary_edge_team or trailing_team)}의 최근 전력 반등 가능성도 열려 있습니다."
            )
        else:
            summary = (
                f"{edge_team}가 확인된 팀 단위 지표에서 먼저 앞서지만, "
                f"{trailing_team}도 운영 변수 하나로 흐름을 뒤집을 여지는 남아 있습니다."
            )
        verdict = _scheduled_team_level_verdict(
            edge_team=edge_team,
            edge_source=edge_source,
        )
    else:
        summary = (
            "확인된 팀 단위 지표는 박빙이며, 초반 운영과 첫 번째 불펜 선택이 "
            "경기 흐름을 좌우할 가능성이 큽니다."
        )
        verdict = _scheduled_team_level_verdict(
            edge_team=None,
            edge_source=None,
        )

    why_it_matters = _build_scheduled_team_level_why_it_matters(
        edge_team=edge_team,
        trailing_team=trailing_team,
        edge_source=edge_source,
        secondary_edge_team=secondary_edge_team,
        recent_reason=recent_reason,
        ops_reason=ops_reason,
        bullpen_reason=bullpen_reason,
    )

    if not why_it_matters:
        why_it_matters.append(
            "확인된 수치가 제한적이라 절대 우위보다 경기 중 운용 변수 확인이 더 중요합니다."
        )

    # 강점 최소 1건 보장: 양 팀 모두 하락세면 폼 루프가 strengths를 비울 수 있음.
    if not strengths:
        if ops_edge_team:
            strengths.append(
                f"{ops_edge_team}는 득점 연결력 우위로 초반 득점 기회를 만드는 힘이 더 좋습니다."
            )
        elif edge_team:
            strengths.append(f"{edge_team}는 확인된 팀 지표에서 우위를 보입니다.")
        else:
            strengths.append(
                "양 팀 전력이 팽팽해 초반 주도권 다툼이 관전 포인트입니다."
            )

    # 약점 최소 1건 보장: strengths는 폼 기반으로 항상 채워지지만 weaknesses는 비대칭이라 빌 수 있음.
    if not weaknesses:
        if ops_edge_team:
            ops_trailing_name = home_name if ops_edge_team == away_name else away_name
            weaknesses.append(
                f"{ops_trailing_name}는 득점 연결력 열세로 초반 득점 기회를 만드는 힘을 보강해야 합니다."
            )
        elif trailing_team:
            weaknesses.append(
                f"{trailing_team}는 확인된 우위 지표가 적어 초반 흐름 관리가 과제입니다."
            )
        else:
            weaknesses.append(
                "양 팀 모두 확인된 우위가 제한적이라 초반 변동성 관리가 공통 과제입니다."
            )

    # 리스크 최소 1건 보장: 이미 계산된 폼/OPS/라인업 신호에서 유도 (외부 호출 없음).
    min_risk_candidates: List[Dict[str, Any]] = []
    for team_name, signal in (
        (away_name, away_form_signal),
        (home_name, home_form_signal),
    ):
        if (
            _router()._form_status_trend_label((signal or {}).get("form_status"))
            == "하락세"
        ):
            min_risk_candidates.append(
                {
                    "area": "form",
                    "level": 1,
                    "description": f"{team_name}는 팀 폼이 하락세라 초반 흐름이 흔들리면 반등 동력이 부족할 수 있습니다.",
                }
            )
    if ops_edge_team:
        ops_trailing_name = home_name if ops_edge_team == away_name else away_name
        min_risk_candidates.append(
            {
                "area": "offense",
                "level": 1,
                "description": f"{ops_trailing_name}는 득점 연결력 열세로 초반 득점 기회를 살리지 못하면 추격 부담이 커집니다.",
            }
        )
    if not evidence.home_pitcher or not evidence.away_pitcher:
        min_risk_candidates.append(
            {
                "area": "lineup",
                "level": 1,
                "description": "선발·라인업 미발표라 초반 매치업 해석에 불확실성이 큽니다.",
            }
        )
    risks = _ensure_minimum_risks(
        risks,
        candidates=min_risk_candidates,
        fallback={
            "area": "overall",
            "level": 1 if edge_team else 2,
            "description": "확인된 지표상 결정적 리스크는 낮지만, 초반 선취점과 첫 불펜 선택이 경기 흐름을 좌우할 변수입니다.",
        },
        minimum=2,
    )

    return {
        "summary": summary,
        "verdict": _router()._truncate_text_naturally(verdict, max_length=240),
        "strengths": strengths[:4],
        "weaknesses": weaknesses[:3],
        "risks": risks[:2],
        "why_it_matters": why_it_matters[:3],
        "swing_factors": swing_factors[:3],
        "watch_points": watch_points[:3],
        "uncertainty": uncertainty[:2],
    }


def _build_deterministic_metrics(
    evidence: GameEvidence,
    tool_results: Dict[str, Any],
) -> List[Dict[str, Any]]:
    if _should_use_team_level_scheduled_fallback(evidence):
        return _build_scheduled_team_level_deterministic_metrics(
            evidence,
            tool_results,
        )

    metrics: List[Dict[str, Any]] = []
    review_mode = _is_completed_review(evidence)
    review_summary_item = (
        _router()._primary_review_summary_item(evidence) if review_mode else None
    )
    home_data = tool_results.get("home", {})
    away_data = tool_results.get("away", {})
    home_recent = _router()._recent_summary(home_data)
    away_recent = _router()._recent_summary(away_data)
    home_adv = _router()._advanced_metrics(home_data)
    away_adv = _router()._advanced_metrics(away_data)

    if evidence.stage_label != "REGULAR" and evidence.series_state:
        series_score_text = _router()._series_score_text(evidence)
        series_context_label = (
            _router()._series_context_label(evidence) or evidence.round_display
        )
        metrics.append(
            {
                "label": "시리즈 전적" if series_score_text else "시리즈 맥락",
                "value": series_score_text or series_context_label,
                "status": "warning",
                "trend": "neutral",
                "is_critical": True,
            }
        )

    if review_mode:
        result_metric = _router()._completed_result_metric(evidence)
        if result_metric:
            metrics.append(result_metric)

    if evidence.home_pitcher or evidence.away_pitcher:
        metrics.append(
            {
                "label": "발표 선발",
                "value": (
                    f"{evidence.away_team_name} {evidence.away_pitcher or '미정'} / "
                    f"{evidence.home_team_name} {evidence.home_pitcher or '미정'}"
                ),
                "status": "warning",
                "trend": "neutral",
                "is_critical": True,
            }
        )

    if home_recent or away_recent:
        metrics.append(
            {
                "label": "최근 흐름",
                "value": (
                    f"{evidence.away_team_name} {away_recent.get('wins', 0)}승 {away_recent.get('losses', 0)}패 / "
                    f"{evidence.home_team_name} {home_recent.get('wins', 0)}승 {home_recent.get('losses', 0)}패"
                ),
                "status": "warning",
                "trend": "neutral",
                "is_critical": False,
            }
        )

    if review_mode:
        clutch_moments = _router()._clutch_moments(tool_results)
        if clutch_moments:
            top_moment = clutch_moments[0]
            metrics.append(
                {
                    "label": "최대 WPA 변동",
                    "value": (
                        f"{_completed_clutch_moment_text(top_moment)} "
                        f"{top_moment.get('wpa_delta_pct', '데이터 부족')}%p"
                    ),
                    "status": "warning",
                    "trend": "neutral",
                    "is_critical": True,
                }
            )
        elif review_summary_item:
            metrics.append(
                {
                    "label": (
                        "승부처 요약"
                        if _router()._summary_item_is_clutch_like(review_summary_item)
                        else "경기 요약"
                    ),
                    "value": review_summary_item,
                    "status": "warning",
                    "trend": "neutral",
                    "is_critical": _router()._summary_item_is_clutch_like(
                        review_summary_item
                    ),
                }
            )
    else:
        home_form_score = _router()._team_form_score(home_data)
        away_form_score = _router()._team_form_score(away_data)
        if home_form_score is not None or away_form_score is not None:
            home_signal = _router()._best_form_signal(
                home_data, "batters"
            ) or _router()._best_form_signal(home_data, "pitchers")
            away_signal = _router()._best_form_signal(
                away_data, "batters"
            ) or _router()._best_form_signal(away_data, "pitchers")
            away_score_text = (
                f"{away_form_score:.1f}"
                if away_form_score is not None
                else "데이터 부족"
            )
            home_score_text = (
                f"{home_form_score:.1f}"
                if home_form_score is not None
                else "데이터 부족"
            )
            metrics.append(
                {
                    "label": "폼 진단",
                    "value": (
                        f"{evidence.away_team_name} {_router()._form_status_label((away_signal or {}).get('form_status'))} "
                        f"{away_score_text} / "
                        f"{evidence.home_team_name} {_router()._form_status_label((home_signal or {}).get('form_status'))} "
                        f"{home_score_text}"
                    ),
                    "status": _router()._metric_status_from_delta(
                        ((home_form_score or 0.0) - (away_form_score or 0.0)) / 100.0
                    ),
                    "trend": "neutral",
                    "is_critical": False,
                }
            )

    away_ops = away_adv.get("metrics", {}).get("batting", {}).get("ops")
    home_ops = home_adv.get("metrics", {}).get("batting", {}).get("ops")
    if away_ops is not None or home_ops is not None:
        away_ops_value = float(away_ops or 0.0)
        home_ops_value = float(home_ops or 0.0)
        metrics.append(
            {
                "label": "정규시즌 OPS",
                "value": (
                    f"{evidence.away_team_name} {away_ops_value:.3f} / "
                    f"{evidence.home_team_name} {home_ops_value:.3f}"
                ),
                "status": _router()._metric_status_from_delta(
                    home_ops_value - away_ops_value
                ),
                "trend": "neutral",
                "is_critical": False,
            }
        )

    away_bullpen = _router()._safe_percent_value(
        away_adv.get("fatigue_index", {}).get("bullpen_share")
    )
    home_bullpen = _router()._safe_percent_value(
        home_adv.get("fatigue_index", {}).get("bullpen_share")
    )
    if away_bullpen or home_bullpen:
        metrics.append(
            {
                "label": "불펜 비중",
                "value": (
                    f"{evidence.away_team_name} {away_bullpen:.1f}% / "
                    f"{evidence.home_team_name} {home_bullpen:.1f}%"
                ),
                "status": _router()._metric_status_from_delta(
                    away_bullpen - home_bullpen, reverse=True
                ),
                "trend": "neutral",
                "is_critical": False,
            }
        )

    return _finalize_deterministic_metrics(metrics)


def _build_deterministic_analysis(
    evidence: GameEvidence,
    tool_results: Dict[str, Any],
) -> Dict[str, Any]:
    if _should_use_team_level_scheduled_fallback(evidence):
        return _build_scheduled_team_level_deterministic_analysis(
            evidence,
            tool_results,
        )

    review_mode = _is_completed_review(evidence)
    home_name = evidence.home_team_name
    away_name = evidence.away_team_name
    strengths: List[str] = []
    weaknesses: List[str] = []
    risks: List[Dict[str, Any]] = []
    why_it_matters: List[str] = []
    swing_factors: List[str] = []
    watch_points: List[str] = []
    uncertainty: List[str] = []
    home_data = tool_results.get("home", {})
    away_data = tool_results.get("away", {})
    home_adv = _router()._advanced_metrics(home_data)
    away_adv = _router()._advanced_metrics(away_data)
    home_recent_summary = _router()._recent_summary(home_data)
    away_recent_summary = _router()._recent_summary(away_data)
    home_recent_games = _recent_sample_size(home_data)
    away_recent_games = _recent_sample_size(away_data)
    home_run_diff = int(home_recent_summary.get("run_diff", 0) or 0)
    away_run_diff = int(away_recent_summary.get("run_diff", 0) or 0)
    edge_scores = {home_name: 0, away_name: 0}
    clutch_moments = _router()._clutch_moments(tool_results)
    review_summary_item = (
        _router()._primary_review_summary_item(evidence) if review_mode else None
    )
    review_summary_is_clutch = _router()._summary_item_is_clutch_like(
        review_summary_item
    )
    home_batter_form = _router()._best_form_signal(home_data, "batters")
    away_batter_form = _router()._best_form_signal(away_data, "batters")
    home_pitcher_form = _router()._best_form_signal(home_data, "pitchers")
    away_pitcher_form = _router()._best_form_signal(away_data, "pitchers")

    home_ops = float(home_adv.get("metrics", {}).get("batting", {}).get("ops") or 0.0)
    away_ops = float(away_adv.get("metrics", {}).get("batting", {}).get("ops") or 0.0)
    if home_ops and away_ops:
        if home_ops >= away_ops:
            edge_scores[home_name] += 2
            strengths.append(
                f"{home_name} 출루·장타 지표 {home_ops:.3f}로 {away_name}({away_ops:.3f})보다 득점 연결력이 좋습니다."
            )
            weaknesses.append(
                _completed_ops_weakness_text(evidence, away_name, away_ops)
                if review_mode
                else f"{away_name}는 출루·장타 지표 {away_ops:.3f} 기준 득점 연결력 보강이 필요합니다."
            )
            why_it_matters.append(
                f"{home_name}가 출루·장타 지표에서 앞서 선취점 압박을 먼저 걸 가능성이 있습니다."
            )
        else:
            edge_scores[away_name] += 2
            strengths.append(
                f"{away_name} 출루·장타 지표 {away_ops:.3f}가 {home_name}({home_ops:.3f})보다 좋아 득점 연결력이 앞섭니다."
            )
            weaknesses.append(
                _completed_ops_weakness_text(evidence, home_name, home_ops)
                if review_mode
                else f"{home_name}는 출루·장타 지표 {home_ops:.3f} 기준 초반 득점 루트 보강이 필요합니다."
            )
            why_it_matters.append(
                f"{away_name}가 장타 흐름에서 앞서 있어 초반 득점 루트를 더 쉽게 만들 수 있습니다."
            )

    for team_name, batter_form, opponent_name in (
        (home_name, home_batter_form, away_name),
        (away_name, away_batter_form, home_name),
    ):
        if not batter_form:
            continue
        status = str(batter_form.get("form_status") or "")
        player_name = batter_form.get("player_name") or "핵심 타자"
        score = batter_form.get("form_score")
        score_text = (
            f"{float(score):.1f}" if isinstance(score, (int, float)) else "데이터 부족"
        )
        if status == "hot":
            edge_scores[team_name] += 1
            strengths.append(
                f"{team_name}는 {player_name}의 폼 점수 {score_text}로 타선 중심축이 살아 있습니다."
            )
            why_it_matters.append(
                f"{player_name}의 최근 장타 흐름이 유지되면 {team_name}가 선취점과 큰 득점 이닝을 만들 가능성을 키울 수 있습니다."
            )
        elif status == "cold":
            weaknesses.append(
                f"{team_name}는 {player_name}의 폼 점수 {score_text}로 중심 타선 파괴력이 평소보다 낮습니다."
            )
            risks.append(
                {
                    "area": "batting",
                    "level": 1,
                    "description": f"{team_name} 핵심 타자 {player_name}의 최근 득점 연결력이 둔화됐습니다.",
                }
            )
            if not review_mode:
                watch_points.append(
                    f"{team_name}는 {player_name} 앞뒤 타순에서 출루를 얼마나 이어 주는지가 득점 변동성을 줄일 포인트입니다."
                )

    for team_name, pitcher_form in (
        (home_name, home_pitcher_form),
        (away_name, away_pitcher_form),
    ):
        if not pitcher_form:
            continue
        status = str(pitcher_form.get("form_status") or "")
        player_name = pitcher_form.get("player_name") or "핵심 투수"
        score = pitcher_form.get("form_score")
        score_text = (
            f"{float(score):.1f}" if isinstance(score, (int, float)) else "데이터 부족"
        )
        if status == "hot":
            edge_scores[team_name] += 1
            strengths.append(
                f"{team_name}는 {player_name}의 폼 점수 {score_text}로 선발·핵심 투수 컨디션이 안정적입니다."
            )
        elif status == "cold":
            weaknesses.append(
                f"{team_name}는 {player_name}의 폼 점수 {score_text}로 최근 투수 운영 부담이 커졌습니다."
            )
            risks.append(
                {
                    "area": (
                        "starter"
                        if pitcher_form.get("role") == "starter"
                        else "bullpen"
                    ),
                    "level": 0,
                    "description": f"{team_name} {player_name}의 최근 실점 흐름이 좋지 않아 경기 흐름을 흔들 수 있습니다.",
                }
            )

    home_recent = _router()._short_recent_form_text(home_name, home_data)
    away_recent = _router()._short_recent_form_text(away_name, away_data)
    if home_data.get("recent", {}).get("found"):
        strengths.append(home_recent)
    if away_data.get("recent", {}).get("found"):
        strengths.append(away_recent)
    if (
        home_recent_games >= 2
        and away_recent_games >= 2
        and home_run_diff != away_run_diff
    ):
        if home_run_diff > away_run_diff:
            edge_scores[home_name] += 1
            why_it_matters.append(
                f"최근 표본에서는 {home_name}가 득실 흐름에서 앞서 경기 중반 운영 선택지가 더 넓습니다."
            )
        else:
            edge_scores[away_name] += 1
            why_it_matters.append(
                f"최근 표본에서는 {away_name}가 득실 흐름 우위를 보여 초반 실점 관리만 되면 주도권을 잡기 쉽습니다."
            )

    home_bullpen = _router()._safe_percent_value(
        home_adv.get("fatigue_index", {}).get("bullpen_share")
    )
    away_bullpen = _router()._safe_percent_value(
        away_adv.get("fatigue_index", {}).get("bullpen_share")
    )
    league_avg_home = _router()._safe_percent_value(
        home_adv.get("league_averages", {}).get("bullpen_share")
    )
    league_avg_away = _router()._safe_percent_value(
        away_adv.get("league_averages", {}).get("bullpen_share")
    )
    if home_bullpen and league_avg_home and home_bullpen - league_avg_home >= 5.0:
        risks.append(
            {
                "area": "bullpen",
                "level": 0,
                "description": (
                    f"{home_name} 불펜 비중 {home_bullpen:.1f}%로 "
                    f"리그 평균 {league_avg_home:.1f}%보다 높습니다."
                ),
            }
        )
        watch_points.append(
            (
                f"{home_name}가 5회 이전에 선발을 내린 구간이 불펜 소모 확대로 이어졌는지 복기할 필요가 있습니다."
                if review_mode
                else f"{home_name}가 5회 이전에 선발을 내리면 불펜 소모가 다시 커질 수 있습니다."
            )
        )
    if away_bullpen and league_avg_away and away_bullpen - league_avg_away >= 5.0:
        risks.append(
            {
                "area": "bullpen",
                "level": 0,
                "description": (
                    f"{away_name} 불펜 비중 {away_bullpen:.1f}%로 "
                    f"리그 평균 {league_avg_away:.1f}%보다 높습니다."
                ),
            }
        )
        watch_points.append(
            (
                f"{away_name}가 후반 접전으로 끌려간 구간에서 불펜 매치업 부담이 커졌는지 확인해야 합니다."
                if review_mode
                else f"{away_name}가 후반 접전으로 끌려가면 불펜 매치업 부담이 커질 수 있습니다."
            )
        )
    if home_bullpen and away_bullpen and abs(home_bullpen - away_bullpen) >= 3.0:
        fresher_team = home_name if home_bullpen < away_bullpen else away_name
        edge_scores[fresher_team] += 1
        why_it_matters.append(
            f"불펜 비중 차이 {abs(home_bullpen - away_bullpen):.1f}%p는 접전 후반 운용 폭 차이로 이어질 수 있습니다."
        )
    if evidence.stage_label != "REGULAR" and evidence.series_state:
        strengths.append(evidence.series_state.summary_text(home_name, away_name))
        swing_factors.append(evidence.series_state.summary_text(home_name, away_name))
    if evidence.home_pitcher or evidence.away_pitcher:
        pitcher_matchup_text = _router()._join_with_korean_and(
            f"{away_name} {evidence.away_pitcher or '미정'}",
            f"{home_name} {evidence.home_pitcher or '미정'}",
        )
        strengths.append(
            f"발표 선발은 {away_name} {evidence.away_pitcher or '미정'} / {home_name} {evidence.home_pitcher or '미정'}입니다."
        )
        swing_factors.append(
            (
                f"초반 3이닝에서 {pitcher_matchup_text}의 이닝 소화력이 실제 흐름 차이로 이어졌는지 먼저 복기해야 합니다."
                if review_mode
                else f"초반 3이닝은 {pitcher_matchup_text}의 이닝 소화력이 좌우합니다."
            )
        )
    if _has_confirmed_lineup_details(evidence):
        strengths.append(
            f"발표 라인업 기준 상위 타순은 {away_name} [{_router()._summarize_lineup_players(evidence.away_lineup)}], {home_name} [{_router()._summarize_lineup_players(evidence.home_lineup)}]입니다."
        )
        watch_points.append(
            (
                "상위 타순 출루가 실제 득점으로 이어진 장면이 결과를 갈랐는지 복기할 필요가 있습니다."
                if review_mode
                else "상위 타순 출루가 먼저 연결되는 팀이 불펜 소모 전에 경기 설계를 유리하게 가져갈 가능성이 있습니다."
            )
        )
    elif evidence.lineup_announced:
        uncertainty.append(
            "라인업 발표 신호는 있으나 선수 구성이 비어 있어 타순 기반 비교는 보수적으로 봐야 합니다."
        )
    else:
        uncertainty.append(
            "라인업 미발표 경기라 타순 기반 승부처는 경기 직전까지 유동적입니다."
        )

    if not evidence.home_pitcher or not evidence.away_pitcher:
        uncertainty.append(
            "공식 선발 발표 전이라 초반 매치업 해석은 보수적으로 봐야 합니다."
        )

    if clutch_moments:
        top_moment = clutch_moments[0]
        top_moment_text = _completed_clutch_moment_text(top_moment, with_wpa=True)
        swing_factors.insert(
            0,
            (
                f"{top_moment_text}이 실제 승부처였습니다."
                if review_mode
                else f"{top_moment.get('inning_label', '이닝 미상')} 전후의 하이레버리지 타석이 흐름을 크게 흔들 변수입니다."
            ),
        )
        why_it_matters.append(
            f"가장 큰 WPA 변동 구간은 {top_moment.get('description', '핵심 장면')}로, 한 번의 선택이 기대 승률을 크게 흔들었다는 뜻입니다."
        )
        watch_points.insert(
            0,
            (
                _router()._build_completed_review_watch_point(
                    top_moment=top_moment,
                    review_summary_item=review_summary_item,
                )
                if review_mode
                else f"{top_moment.get('inning_label', '이닝 미상')} 전후에 어떤 타순이 올라오는지가 체감 승부처가 됩니다."
            ),
        )
    elif review_mode:
        if review_summary_item:
            swing_factors.insert(
                0,
                (
                    f"경기 요약 기준 '{review_summary_item}' 장면이 실제 승부처로 기록됐습니다."
                    if review_summary_is_clutch
                    else f"경기 요약 기준 '{review_summary_item}' 장면이 결과 흐름을 설명하는 대표 장면으로 남았습니다."
                ),
            )
            why_it_matters.append(
                (
                    f"경기 요약에 '{review_summary_item}'가 남았다는 점은 결과를 가른 흐름을 복기할 때 해당 장면을 먼저 봐야 한다는 뜻입니다."
                )
            )
            watch_points.append(
                f"'{review_summary_item}' 직전의 주자 상황과 투수 교체 선택이 어떻게 이어졌는지 다시 볼 필요가 있습니다."
            )
            uncertainty.append(
                "WPA 수치가 없어 변동 폭은 특정할 수 없지만, 경기 요약 기준 핵심 장면은 확인됩니다."
            )
        else:
            uncertainty.append(
                "완료 경기지만 WPA 기반 세부 승부처 데이터가 없어 장면 복기는 보수적으로 봐야 합니다."
            )

    if home_recent_games < 2 and away_recent_games < 2:
        uncertainty.append(
            "최근 경기 표본이 작아 흐름 평가는 정규시즌 베이스라인 비중이 더 큽니다."
        )

    if not why_it_matters:
        why_it_matters.append(
            (
                "확인된 수치가 제한적이라 결과를 가른 운영 선택과 득점 연결 구간을 함께 복기하는 편이 더 중요합니다."
                if review_mode
                else "확인된 수치가 제한적이라 절대 우위보다 경기 중 운용 변수 확인이 더 중요합니다."
            )
        )
    if not swing_factors:
        preview_swing_factor = (
            (
                f"{away_name}와 {home_name} 모두 선발 발표 전이라, 첫 번째 투수 교체와 상위 타순 두 번째 순환 구간이 가장 큰 변수입니다."
            )
            if not evidence.home_pitcher and not evidence.away_pitcher
            else (
                f"{away_name} {evidence.away_pitcher or '선발 미정'}와 {home_name} {evidence.home_pitcher or '선발 미정'}가 내려간 뒤 첫 불펜 카드 선택이 흐름을 좌우할 수 있습니다."
            )
        )
        swing_factors.append(
            (
                "선취점 이후 불펜 투입 시점과 대응 순서가 결과를 갈랐는지 복기할 필요가 있습니다."
                if review_mode
                else preview_swing_factor
            )
        )
    if not watch_points:
        watch_points.append(
            (
                "첫 번째 득점 직후 투수 교체와 작전 선택이 어떻게 이어졌는지 다시 볼 필요가 있습니다."
                if review_mode
                else "첫 번째 득점 이후 어느 팀이 불펜 카드로 먼저 반응하는지 확인할 필요가 있습니다."
            )
        )
    if not uncertainty:
        uncertainty.append(
            (
                "완료 경기라도 확인된 실데이터 범위를 벗어난 세부 장면 평가는 보수적으로 봐야 합니다."
                if review_mode
                else "확인된 실데이터 범위 안에서는 경기 전 발표 정보 변화가 가장 큰 불확실성입니다."
            )
        )

    lead_swing_factor = _router()._ensure_sentence(
        swing_factors[0] if swing_factors else None
    )
    lead_risk = _router()._ensure_sentence(risks[0]["description"] if risks else None)
    home_score = edge_scores[home_name]
    away_score = edge_scores[away_name]
    if review_mode:
        scoreline = _router()._completed_scoreline_text(evidence)
        winner_name = _router()._completed_winner_name(evidence)
        loser_name = _router()._completed_loser_name(evidence)
        result_margin = _router()._completed_result_margin(evidence)
        predicted_edge_team: Optional[str] = None
        if home_score != away_score:
            predicted_edge_team = home_name if home_score > away_score else away_name
        if _router()._completed_game_is_draw(evidence) and scoreline:
            summary = (
                f"{scoreline} 무승부로 끝났고, 확인된 실데이터 기준으로는 "
                "득점 연결과 승부처 대응이 서로 맞물린 경기였습니다."
            )
            verdict = lead_swing_factor or (
                f"무승부였지만 '{review_summary_item}' 장면 전후 대응이 "
                "가장 큰 분기점으로 남았습니다."
                if review_summary_item
                else "무승부였지만 후반 운영과 득점 연결 효율이 경기 흐름을 가장 크게 흔들었습니다."
            )
        elif winner_name and loser_name and scoreline:
            margin_text = (
                "한 점 차 접전에서"
                if result_margin == 1
                else (
                    "중반 이후 운영에서"
                    if isinstance(result_margin, int) and result_margin <= 3
                    else "득점 연결과 불펜 운용에서"
                )
            )
            summary = (
                f"{scoreline} 경기에서 {winner_name}가 이겼고, "
                f"{loser_name}{_router()._topic_particle(loser_name)} {margin_text} 차이를 남겼습니다."
            )
            if lead_swing_factor:
                verdict = _router()._build_completed_review_turning_point_verdict(
                    winner_name=winner_name,
                    top_moment=clutch_moments[0] if clutch_moments else None,
                    review_summary_item=review_summary_item,
                    review_summary_is_clutch=review_summary_is_clutch,
                )
            elif review_summary_item:
                verdict = _router()._build_completed_review_turning_point_verdict(
                    winner_name=winner_name,
                    top_moment=None,
                    review_summary_item=review_summary_item,
                    review_summary_is_clutch=review_summary_is_clutch,
                )
            elif lead_risk:
                verdict = f"{winner_name}가 결과를 만든 배경에는 {lead_risk}"
            else:
                verdict = (
                    f"{winner_name}가 실제 결과를 만들었고, "
                    "후반 운영과 득점 연결 효율이 승패를 갈랐습니다."
                )
        else:
            summary = "확인된 기초 지표는 박빙이었고, 실제 결과도 한두 번의 운영 선택과 득점 연결이 승부를 갈랐을 가능성이 큽니다."
            verdict = "사전 우열보다 경기 중 승부처 대응과 득점 연결 효율이 실제 결과를 가른 쪽에 더 가깝습니다."
        why_it_matters = _router()._build_completed_review_why_it_matters(
            evidence,
            winner_name=winner_name,
            loser_name=loser_name,
            result_margin=result_margin,
            review_summary_item=review_summary_item,
            review_summary_is_clutch=review_summary_is_clutch,
            clutch_moments=clutch_moments,
            predicted_edge_team=predicted_edge_team,
            home_name=home_name,
            away_name=away_name,
            home_recent_games=home_recent_games,
            away_recent_games=away_recent_games,
            home_run_diff=home_run_diff,
            away_run_diff=away_run_diff,
            home_bullpen=home_bullpen,
            away_bullpen=away_bullpen,
        )
    elif home_score == away_score:
        summary = "확인된 기초 지표는 박빙이며, 초반 선발 운영과 후반 불펜 선택이 승부를 가를 가능성이 큽니다."
        verdict = "숫자만으로는 절대 우위를 단정하기 어렵고, 접전으로 갈수록 불펜 운영과 한 번의 장타가 더 중요해집니다."
    else:
        edge_team = home_name if home_score > away_score else away_name
        trailing_team = away_name if edge_team == home_name else home_name
        margin = abs(home_score - away_score)
        summary = f"{edge_team}가 확인된 지표에서 먼저 앞서지만, {trailing_team}도 운용 변수 하나로 흐름을 뒤집을 여지는 남아 있습니다."
        if margin >= 2:
            verdict = f"{edge_team}가 기초 지표 우위를 갖고 출발합니다."
            if lead_risk:
                verdict = f"{verdict} {lead_risk}"
            elif lead_swing_factor:
                verdict = f"{verdict} {lead_swing_factor}"
            else:
                verdict = f"{verdict} 후반 불펜과 초반 선발 운영이 승부처로 남습니다."
        else:
            verdict = (
                f"{edge_team}가 확인된 지표에서 한 발 앞서 있지만, "
                f"{trailing_team}도 운영 선택 하나로 흐름을 뒤집을 여지가 있습니다."
            )
            if lead_swing_factor:
                verdict = f"{verdict} {lead_swing_factor}"
            else:
                verdict = f"{verdict} 초반 이닝 운영에 따라 체감 우위가 쉽게 바뀔 수 있습니다."

    # 리스크 최소 1건 보장: 이미 계산된 OPS/우열 신호에서 유도 (외부 호출 없음).
    det_edge_team = (
        home_name
        if home_score > away_score
        else away_name if away_score > home_score else None
    )
    # 강점 최소 1건 보장: 양 팀 모두 하락세면 strengths가 빌 수 있음.
    if not strengths:
        if home_ops and away_ops and home_ops != away_ops:
            ops_leader_name = home_name if home_ops > away_ops else away_name
            strengths.append(
                f"{ops_leader_name} 팀 OPS 우위로 "
                + (
                    "득점 연결 효율이 결과를 뒷받침했습니다."
                    if review_mode
                    else "초반 득점 설계에서 앞섭니다."
                )
            )
        elif det_edge_team:
            strengths.append(
                f"{det_edge_team}{_router()._topic_particle(det_edge_team)} 확인된 지표에서 우위를 "
                + ("보이며 결과로 이어졌습니다." if review_mode else "보입니다.")
            )
        else:
            strengths.append(
                "양 팀 전력이 팽팽해 "
                + (
                    "승부처 집중력이 결과를 갈랐습니다."
                    if review_mode
                    else "초반 주도권 다툼이 관전 포인트입니다."
                )
            )

    # 약점 최소 1건 보장: weaknesses는 strengths와 달리 비대칭이라 빌 수 있음.
    if not weaknesses:
        if home_ops and away_ops and home_ops != away_ops:
            ops_trailing_name = away_name if home_ops > away_ops else home_name
            weaknesses.append(
                f"{ops_trailing_name} 팀 OPS 열세로 "
                + (
                    "득점 연결 효율이 결과에 영향을 줬습니다."
                    if review_mode
                    else "초반 득점 설계가 과제입니다."
                )
            )
        elif det_edge_team:
            trailing = away_name if det_edge_team == home_name else home_name
            weaknesses.append(
                f"{trailing}{_router()._topic_particle(trailing)} 확인된 우위 지표가 적어 "
                + (
                    "결과를 뒤집을 동력이 부족했습니다."
                    if review_mode
                    else "초반 흐름 관리가 과제입니다."
                )
            )
        else:
            weaknesses.append(
                "양 팀 모두 확인된 우위가 제한적이라 "
                + (
                    "승부처 대응이 결과를 갈랐습니다."
                    if review_mode
                    else "초반 변동성 관리가 공통 과제입니다."
                )
            )

    min_risk_candidates: List[Dict[str, Any]] = []
    if home_ops and away_ops and home_ops != away_ops:
        ops_trailing_name = away_name if home_ops > away_ops else home_name
        min_risk_candidates.append(
            {
                "area": "offense",
                "level": 1,
                "description": (
                    f"{ops_trailing_name} 팀 OPS 열세로 "
                    + (
                        "득점 연결 효율이 결과에 영향을 줬습니다."
                        if review_mode
                        else "초반 득점 설계가 막히면 추격 부담이 커집니다."
                    )
                ),
            }
        )
    risks = _ensure_minimum_risks(
        risks,
        candidates=min_risk_candidates,
        fallback={
            "area": "overall",
            "level": 1 if det_edge_team else 2,
            "description": (
                "확인된 실데이터 기준 두드러진 리스크는 적지만, 승부처 대응과 득점 연결 효율이 결과를 갈랐습니다."
                if review_mode
                else "확인된 지표상 결정적 리스크는 낮지만, 초반 선취점과 첫 불펜 선택이 경기 흐름을 좌우할 변수입니다."
            ),
        },
        minimum=1,
    )

    return {
        "summary": summary,
        "verdict": _router()._truncate_text_naturally(verdict, max_length=240),
        "strengths": strengths[:4],
        "weaknesses": weaknesses[:3],
        "risks": risks[:2],
        "why_it_matters": why_it_matters[:3],
        "swing_factors": swing_factors[:3],
        "watch_points": watch_points[:3],
        "uncertainty": uncertainty[:2],
    }
