"""Semantic cache serving canary gate tests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from scripts import semantic_cache_canary_eval as canary

NOW = datetime(2026, 7, 20, 0, 0, tzinfo=timezone.utc)


def _healthy_metrics(**overrides: float) -> canary.CanaryMetrics:
    values = {
        "baseline_p95_seconds": 4.0,
        "canary_p95_seconds": 3.2,
        "request_count": 200.0,
        "error_5xx_count": 2.0,
        "semantic_lookup_count": 80.0,
        "semantic_lookup_error_count": 0.0,
        "semantic_hit_count": 25.0,
        "availability_min": 1.0,
        "active_safety_alerts": 0.0,
    }
    values.update(overrides)
    return canary.CanaryMetrics(**values)


def test_canary_gate_promotes_5_to_25_after_healthy_24_hours() -> None:
    report = canary.build_report(
        metrics=_healthy_metrics(),
        current_rollout_percent=5,
        stage_started_at=NOW - timedelta(hours=24),
        now=NOW,
        shadow_gate_passed=True,
    )

    assert report["summary"]["gate_passed"] is True
    assert report["summary"]["latency_improvement_ratio"] == 0.2
    assert report["summary"]["error_5xx_ratio"] == 0.01
    assert report["summary"]["recommended_rollout_percent"] == 25


def test_canary_gate_promotes_25_to_100() -> None:
    report = canary.build_report(
        metrics=_healthy_metrics(),
        current_rollout_percent=25,
        stage_started_at=NOW - timedelta(hours=30),
        now=NOW,
        shadow_gate_passed=True,
    )

    assert report["summary"]["gate_passed"] is True
    assert report["summary"]["recommended_rollout_percent"] == 100


def test_canary_gate_holds_stage_until_time_and_traffic_are_sufficient() -> None:
    report = canary.build_report(
        metrics=_healthy_metrics(request_count=20.0),
        current_rollout_percent=5,
        stage_started_at=NOW - timedelta(hours=3),
        now=NOW,
        shadow_gate_passed=True,
    )

    assert report["summary"]["gate_passed"] is False
    assert report["summary"]["safety_stop"] is False
    assert report["summary"]["recommended_rollout_percent"] == 5
    assert report["summary"]["checks"]["minimum_stage_duration_met"] is False
    assert report["summary"]["checks"]["minimum_requests_met"] is False


def test_canary_gate_recommends_stop_when_5xx_budget_is_exceeded() -> None:
    report = canary.build_report(
        metrics=_healthy_metrics(error_5xx_count=8.0),
        current_rollout_percent=25,
        stage_started_at=NOW - timedelta(hours=24),
        now=NOW,
        shadow_gate_passed=True,
    )

    assert report["summary"]["gate_passed"] is False
    assert report["summary"]["safety_stop"] is True
    assert report["summary"]["recommended_rollout_percent"] == 0
    assert report["summary"]["checks"]["http_5xx_within_budget"] is False


def test_canary_gate_recommends_stop_for_active_alert_or_failed_shadow_gate() -> None:
    report = canary.build_report(
        metrics=_healthy_metrics(active_safety_alerts=1.0),
        current_rollout_percent=5,
        stage_started_at=NOW - timedelta(hours=24),
        now=NOW,
        shadow_gate_passed=False,
    )

    assert report["summary"]["safety_stop"] is True
    assert report["summary"]["recommended_rollout_percent"] == 0
    assert report["summary"]["checks"]["shadow_gate_passed"] is False
    assert report["summary"]["checks"]["no_active_safety_alerts"] is False


def test_promql_uses_ai_route_templates_and_previous_window_baseline() -> None:
    queries = canary.build_promql_queries(window_hours=24)

    assert 'route=~"/ai/chat/(completion|stream)"' in queries["canary_p95_seconds"]
    assert "offset 24h" in queries["baseline_p95_seconds"]
    assert 'status_group="5xx"' in queries["error_5xx_count"]
    assert "AIHTTP5xxErrorRatioHigh" in queries["active_safety_alerts"]
