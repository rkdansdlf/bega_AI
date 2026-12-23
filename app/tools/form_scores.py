"""Recent-form scoring and inning-label helpers (pure functions)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

FORM_SEASON_WEIGHT = 0.60
FORM_RECENT_WEIGHT = 0.25
FORM_CLUTCH_WEIGHT = 0.15
FORM_MIN_RECENT_BATTER_PA = 15
FORM_BATTER_RECENT_GAMES = 7
FORM_STARTER_RECENT_GAMES = 3
FORM_RELIEVER_RECENT_GAMES = 5


def _clamp_score(
    value: Optional[float], lower: float = 0.0, upper: float = 100.0
) -> float:
    if value is None:
        return lower
    return max(lower, min(upper, float(value)))


def _average_scores(values: List[Optional[float]]) -> Optional[float]:
    valid = [float(value) for value in values if value is not None]
    if not valid:
        return None
    return sum(valid) / len(valid)


def _plus_metric_score(
    value: Optional[float], *, baseline: float = 100.0, scale: float = 0.7
) -> Optional[float]:
    if value is None:
        return None
    return _clamp_score(50.0 + (float(value) - baseline) * scale)


def _inverse_metric_score(
    value: Optional[float], *, baseline: float, scale: float
) -> Optional[float]:
    if value is None:
        return None
    return _clamp_score(50.0 + (baseline - float(value)) * scale)


def _delta_metric_score(delta: Optional[float], *, scale: float) -> Optional[float]:
    if delta is None:
        return None
    return _clamp_score(50.0 + float(delta) * scale)


def _round_metric(value: Optional[float], digits: int = 3) -> Optional[float]:
    if value is None:
        return None
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def _format_signed_metric(value: Optional[float], digits: int = 3) -> str:
    rounded = _round_metric(value, digits)
    if rounded is None:
        return "데이터 부족"
    sign = "+" if rounded > 0 else ""
    return f"{sign}{rounded:.{digits}f}"


def _classify_form_score(score: Optional[float]) -> str:
    if score is None:
        return "insufficient"
    if score >= 62.0:
        return "hot"
    if score <= 45.0:
        return "cold"
    return "steady"


def _combine_form_score(
    season_score: Optional[float],
    recent_score: Optional[float],
    clutch_score: Optional[float],
) -> Optional[float]:
    if season_score is None:
        return None

    total = season_score * FORM_SEASON_WEIGHT
    weight = FORM_SEASON_WEIGHT
    if recent_score is not None:
        total += recent_score * FORM_RECENT_WEIGHT
        weight += FORM_RECENT_WEIGHT
    if clutch_score is not None:
        total += clutch_score * FORM_CLUTCH_WEIGHT
        weight += FORM_CLUTCH_WEIGHT
    if weight <= 0:
        return None
    return total / weight


def _compute_batter_form_score(
    *,
    wrc_plus: Optional[float],
    ops_plus: Optional[float],
    season_ops: Optional[float],
    season_iso: Optional[float],
    recent_ops: Optional[float],
    recent_iso: Optional[float],
    recent_pa: int,
    season_wpa_per_pa: Optional[float],
    recent_wpa_per_pa: Optional[float],
) -> Dict[str, Optional[float]]:
    season_score = _average_scores(
        [
            _plus_metric_score(wrc_plus, scale=0.75),
            _plus_metric_score(ops_plus, scale=0.65),
        ]
    )

    recent_score = None
    if recent_pa >= FORM_MIN_RECENT_BATTER_PA:
        recent_score = _average_scores(
            [
                _delta_metric_score(
                    (
                        None
                        if recent_ops is None or season_ops is None
                        else recent_ops - season_ops
                    ),
                    scale=220.0,
                ),
                _delta_metric_score(
                    (
                        None
                        if recent_iso is None or season_iso is None
                        else recent_iso - season_iso
                    ),
                    scale=320.0,
                ),
            ]
        )

    clutch_score = _average_scores(
        [
            _delta_metric_score(season_wpa_per_pa, scale=2500.0),
            _delta_metric_score(
                (
                    None
                    if recent_wpa_per_pa is None or season_wpa_per_pa is None
                    else recent_wpa_per_pa - season_wpa_per_pa
                ),
                scale=3200.0,
            ),
        ]
    )

    form_score = _combine_form_score(season_score, recent_score, clutch_score)
    return {
        "season_score": _round_metric(season_score, 1),
        "recent_score": _round_metric(recent_score, 1),
        "clutch_score": _round_metric(clutch_score, 1),
        "form_score": _round_metric(form_score, 1),
    }


def _compute_pitcher_form_score(
    *,
    era_plus: Optional[float],
    fip_plus: Optional[float],
    whip: Optional[float],
    kbb: Optional[float],
    season_era: Optional[float],
    season_whip: Optional[float],
    recent_era: Optional[float],
    recent_whip: Optional[float],
    recent_kbb: Optional[float],
    season_wpa_allowed_per_bf: Optional[float],
    recent_wpa_allowed_per_bf: Optional[float],
) -> Dict[str, Optional[float]]:
    season_score = _average_scores(
        [
            _plus_metric_score(era_plus, scale=0.7),
            _plus_metric_score(fip_plus, scale=0.55),
            _inverse_metric_score(whip, baseline=1.30, scale=45.0),
            _delta_metric_score(
                None if kbb is None else kbb - 2.5,
                scale=12.0,
            ),
        ]
    )

    recent_score = _average_scores(
        [
            _delta_metric_score(
                (
                    None
                    if recent_era is None or season_era is None
                    else season_era - recent_era
                ),
                scale=12.0,
            ),
            _delta_metric_score(
                (
                    None
                    if recent_whip is None or season_whip is None
                    else season_whip - recent_whip
                ),
                scale=40.0,
            ),
            _delta_metric_score(
                None if recent_kbb is None or kbb is None else recent_kbb - kbb,
                scale=8.0,
            ),
        ]
    )

    clutch_score = _average_scores(
        [
            _delta_metric_score(
                (
                    None
                    if season_wpa_allowed_per_bf is None
                    else -season_wpa_allowed_per_bf
                ),
                scale=2800.0,
            ),
            _delta_metric_score(
                (
                    None
                    if recent_wpa_allowed_per_bf is None
                    or season_wpa_allowed_per_bf is None
                    else -(recent_wpa_allowed_per_bf - season_wpa_allowed_per_bf)
                ),
                scale=3200.0,
            ),
        ]
    )

    form_score = _combine_form_score(season_score, recent_score, clutch_score)
    return {
        "season_score": _round_metric(season_score, 1),
        "recent_score": _round_metric(recent_score, 1),
        "clutch_score": _round_metric(clutch_score, 1),
        "form_score": _round_metric(form_score, 1),
    }


def _normalize_inning_half(value: Any) -> str:
    normalized = str(value or "").strip().upper()
    if normalized in {"TOP", "T", "초"}:
        return "TOP"
    if normalized in {"BOTTOM", "BOT", "B", "말"}:
        return "BOTTOM"
    return normalized or "UNKNOWN"


def _inning_label(inning: Any, inning_half: Any) -> str:
    inning_value = int(inning or 0)
    half = _normalize_inning_half(inning_half)
    suffix = "초" if half == "TOP" else "말" if half == "BOTTOM" else ""
    return f"{inning_value}회{suffix}" if inning_value else "이닝 미상"
