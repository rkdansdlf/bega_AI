"""
Coach 기능 테스트 모듈.

Fast Path, 캐싱, 응답 검증기 등을 테스트합니다.
"""

import pytest
import json
import asyncio
import logging
import os
import re
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from pydantic import ValidationError

from tests.coach_test_support import (
    _build_game_evidence,
    _collect_sse_text,
    _extract_sse_meta_events,
    _install_coach_endpoint_cache_hit,
)


def _extract_sse_event_payloads(sse_text):
    events = []
    event_name = "message"
    data_lines = []
    for line in sse_text.splitlines():
        if not line:
            if data_lines:
                raw_data = "\n".join(data_lines)
                if raw_data != "[DONE]":
                    events.append((event_name, json.loads(raw_data)))
            event_name = "message"
            data_lines = []
        elif line.startswith("event:"):
            event_name = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].strip())
    if data_lines:
        raw_data = "\n".join(data_lines)
        if raw_data != "[DONE]":
            events.append((event_name, json.loads(raw_data)))
    return events


def test_assess_game_evidence_requires_summary_for_review_only():
    from app.routers import coach as coach_router

    evidence = _build_game_evidence(summary_items=[])

    review = coach_router.assess_game_evidence(
        evidence,
        analysis_type=coach_router.COACH_ANALYSIS_TYPE_REVIEW,
    )
    preview = coach_router.assess_game_evidence(
        evidence,
        analysis_type=coach_router.COACH_ANALYSIS_TYPE_PREVIEW,
    )

    assert "missing_summary" in review.root_causes
    assert "missing_summary" not in preview.root_causes
    assert preview.expected_data_quality == "grounded"


def test_preview_partial_data_does_not_require_manual_baseball_data():
    from app.routers import coach as coach_router

    evidence = _build_game_evidence(
        home_pitcher=None,
        away_pitcher=None,
        lineup_announced=False,
        home_lineup=[],
        away_lineup=[],
        summary_items=[],
    )
    preview_assessment = coach_router.assess_game_evidence(
        evidence,
        analysis_type=coach_router.COACH_ANALYSIS_TYPE_PREVIEW,
    )
    review_assessment = coach_router.assess_game_evidence(
        evidence,
        analysis_type=coach_router.COACH_ANALYSIS_TYPE_REVIEW,
    )
    payload = SimpleNamespace(
        game_id=evidence.game_id,
        league_context={"game_date": evidence.game_date},
    )

    preview_request = asyncio.run(
        coach_router._build_manual_data_request(
            object(),
            payload,
            evidence,
            preview_assessment,
            analysis_type=coach_router.COACH_ANALYSIS_TYPE_PREVIEW,
        )
    )
    review_request = asyncio.run(
        coach_router._build_manual_data_request(
            object(),
            payload,
            evidence,
            review_assessment,
            analysis_type=coach_router.COACH_ANALYSIS_TYPE_REVIEW,
        )
    )

    assert preview_request is None
    assert review_request is not None
    assert review_request["code"] == coach_router.MANUAL_BASEBALL_DATA_REQUIRED_CODE


def test_meta_defaults_include_analysis_type():
    from app.routers import coach as coach_router

    meta = coach_router._build_meta_payload_defaults(
        generation_mode="deterministic_preview",
        data_quality="partial",
        used_evidence=["game"],
        analysis_type=coach_router.COACH_ANALYSIS_TYPE_PREVIEW,
        game_status_bucket="SCHEDULED",
    )

    assert meta["analysis_type"] == "game_preview"
    assert meta["generation_mode"] == "deterministic_preview"


def test_llm_skip_reason_for_cache_hit():
    from app.routers import coach as coach_router

    assert (
        coach_router._resolve_llm_skip_reason(
            request_mode=coach_router.COACH_REQUEST_MODE_MANUAL,
            generation_mode="llm_manual",
            cache_state="HIT",
            cached=True,
            in_progress=False,
            manual_data_required=False,
        )
        == "cache_hit"
    )


def test_llm_skip_reason_for_auto_brief_pending():
    from app.routers import coach as coach_router

    assert (
        coach_router._resolve_llm_skip_reason(
            request_mode=coach_router.COACH_REQUEST_MODE_AUTO,
            generation_mode="evidence_fallback",
            cache_state="PENDING_WAIT",
            cached=False,
            in_progress=True,
            manual_data_required=False,
        )
        == "pending_wait"
    )


def test_llm_skip_reason_absent_for_successful_manual_llm():
    from app.routers import coach as coach_router

    assert (
        coach_router._resolve_llm_skip_reason(
            request_mode=coach_router.COACH_REQUEST_MODE_MANUAL,
            generation_mode="llm_manual",
            cache_state="COMPLETED",
            cached=False,
            in_progress=False,
            manual_data_required=False,
        )
        is None
    )


def test_llm_skip_metric_increments_from_stream_meta():
    from app.observability.metrics import AI_COACH_LLM_SKIP_TOTAL
    from app.routers import coach as coach_router

    labels = {
        "reason": "pending_wait",
        "request_mode": "auto_brief",
        "analysis_type": "game_preview",
    }
    metric = AI_COACH_LLM_SKIP_TOTAL.labels(**labels)
    before = metric._value.get()

    coach_router._log_coach_stream_meta(
        {
            "request_mode": "auto_brief",
            "analysis_type": "game_preview",
            "cache_state": "PENDING_WAIT",
            "validation_status": "success",
            "generation_mode": "evidence_fallback",
            "llm_skip_reason": "pending_wait",
            "cached": False,
            "in_progress": True,
            "data_quality": "sufficient",
            "supported_fact_count": 0,
        },
        game_id="coach-contract-test-game",
    )

    assert metric._value.get() == before + 1


@pytest.mark.asyncio
async def test_endpoint_stream_cached_failed_locked_records_metric_and_meta(
    monkeypatch,
):
    from app.observability.metrics import AI_COACH_REQUEST_TOTAL
    from app.routers import coach as coach_router

    evidence = _build_game_evidence(
        game_row_found=True,
        season_year=2026,
        season_id=266,
        game_id="20260405LGKT0",
        game_date="2026-04-05",
        game_status="SCHEDULED",
        game_status_bucket="SCHEDULED",
        league_type_code=0,
        home_score=None,
        away_score=None,
        summary_items=["synthetic test fixture summary"],
    )
    agent = _install_coach_endpoint_cache_hit(monkeypatch, evidence)

    async def claim_locked_cache(**kwargs):
        return (
            "FAILED_LOCKED",
            None,
            "synthetic cache failure",
            coach_router.COACH_INTERNAL_ERROR_CODE,
            3,
        )

    monkeypatch.setattr(coach_router, "_claim_cache_generation", claim_locked_cache)
    metric = AI_COACH_REQUEST_TOTAL.labels(
        cache_state="FAILED_LOCKED",
        mode=coach_router.COACH_REQUEST_MODE_MANUAL,
    )
    before = metric._value.get()

    response = await coach_router.analyze_team(
        coach_router.AnalyzeRequest(
            home_team_id="LG",
            away_team_id="KT",
            game_id="coach-contract-test-game",
            request_mode=coach_router.COACH_REQUEST_MODE_MANUAL,
            analysis_type=coach_router.COACH_ANALYSIS_TYPE_PREVIEW,
            league_context={
                "season": 266,
                "season_year": 2026,
                "game_date": "2026-04-05",
                "league_type": "REGULAR",
                "league_type_code": 0,
            },
        ),
        agent,
        None,
        None,
    )

    sse_text = await _collect_sse_text(response)
    meta_events = _extract_sse_meta_events(sse_text)

    assert meta_events[-1]["cache_state"] == "FAILED_LOCKED"
    assert metric._value.get() == before + 1


@pytest.mark.asyncio
@pytest.mark.parametrize("event_version", [1, 2])
@pytest.mark.parametrize(
    ("failure", "expected_cache_state"),
    [
        (RuntimeError("synthetic generation failure"), "FAILED_LOCKED"),
        (TimeoutError("synthetic generation timeout"), "FAILED_RETRY_WAIT"),
    ],
)
async def test_endpoint_stream_generation_failure_records_metric_and_meta(
    monkeypatch, event_version, failure, expected_cache_state
):
    from app.observability.metrics import AI_COACH_REQUEST_TOTAL
    from app.routers import coach as coach_router

    evidence = _build_game_evidence(
        game_row_found=True,
        season_year=2026,
        season_id=266,
        game_id="coach-contract-test-game",
        game_date="2026-04-05",
        game_status="SCHEDULED",
        game_status_bucket="SCHEDULED",
        league_type_code=0,
        home_score=None,
        away_score=None,
        summary_items=["synthetic test fixture summary"],
    )
    agent = _install_coach_endpoint_cache_hit(monkeypatch, evidence)

    async def claim_generation(**kwargs):
        return "MISS_GENERATE", None, None, None, 1

    async def fetch_tool_data(*args, **kwargs):
        return {}

    def fail_fact_sheet_names(*args, **kwargs):
        raise failure

    async def store_failure(**kwargs):
        return {"outcome": "updated"}

    monkeypatch.setattr(coach_router, "_claim_cache_generation", claim_generation)
    monkeypatch.setattr(coach_router, "_execute_coach_tools_parallel", fetch_tool_data)
    monkeypatch.setattr(
        coach_router, "_collect_allowed_entity_names", fail_fact_sheet_names
    )
    monkeypatch.setattr(coach_router, "_store_failed_cache", store_failure)
    metric = AI_COACH_REQUEST_TOTAL.labels(
        cache_state=expected_cache_state,
        mode=coach_router.COACH_REQUEST_MODE_MANUAL,
    )
    before = metric._value.get()

    response = await coach_router.analyze_team(
        coach_router.AnalyzeRequest(
            home_team_id="LG",
            away_team_id="KT",
            game_id="coach-contract-test-game",
            request_mode=coach_router.COACH_REQUEST_MODE_MANUAL,
            analysis_type=coach_router.COACH_ANALYSIS_TYPE_PREVIEW,
            league_context={
                "season": 266,
                "season_year": 2026,
                "game_date": "2026-04-05",
                "league_type": "REGULAR",
                "league_type_code": 0,
            },
        ),
        agent,
        None,
        None,
        event_version_header=str(event_version),
    )

    sse_text = await _collect_sse_text(response)
    if event_version == 1:
        meta_events = _extract_sse_meta_events(sse_text)
    else:
        v2_events = [
            json.loads(line.partition(":")[2].strip())
            for line in sse_text.splitlines()
            if line.startswith("data: {")
        ]
        meta_events = [
            event["data"] for event in v2_events if event.get("type") == "coach.meta"
        ]

    assert meta_events[-1]["cache_state"] == expected_cache_state
    assert "분석 자료를 조회하고 있습니다..." in sse_text
    assert "데이터 조회 완료" in sse_text
    status_event = "event: status" if event_version == 1 else "event: coach.status"
    meta_event = "event: meta" if event_version == 1 else "event: coach.meta"
    assert status_event in sse_text
    stream_events = _extract_sse_event_payloads(sse_text)
    if event_version == 1:
        status_values = [
            payload.get("status")
            for name, payload in stream_events
            if name == "status" and isinstance(payload.get("status"), str)
        ]
    else:
        status_values = [
            payload.get("data", {}).get("status")
            for name, payload in stream_events
            if name == "coach.status"
        ]
    assert status_values[-2:] == [
        "분석 자료를 조회하고 있습니다...",
        "데이터 조회 완료",
    ]
    assert (
        sse_text.index("분석 자료를 조회하고 있습니다...")
        < sse_text.index("데이터 조회 완료")
        < sse_text.index(meta_event)
    )
    assert "AI_STREAM_CONTRACT_VIOLATION" not in sse_text
    assert "event: error" in sse_text or "event: stream.error" in sse_text
    assert metric._value.get() == before + 1


def test_coach_failure_outcome_metric_counts_retry_and_locked_states_once():
    from time import perf_counter

    from app.observability.metrics import AI_COACH_REQUEST_TOTAL
    from app.routers import coach as coach_router

    for retryable_failure, expected_cache_state in (
        (True, "FAILED_RETRY_WAIT"),
        (False, "FAILED_LOCKED"),
    ):
        metric = AI_COACH_REQUEST_TOTAL.labels(
            cache_state=expected_cache_state,
            mode=coach_router.COACH_REQUEST_MODE_MANUAL,
        )
        before = metric._value.get()

        actual_cache_state = coach_router._emit_coach_failure_outcome(
            logging.getLogger(__name__),
            tracker=coach_router._CoachLatencyTracker(request_started=perf_counter()),
            cache_key="contract-test-cache-key",
            game_id="contract-test-game",
            request_mode=coach_router.COACH_REQUEST_MODE_MANUAL,
            game_status_bucket="SCHEDULED",
            retryable_failure=retryable_failure,
            preview_enabled=False,
            cache_enabled=True,
        )

        assert actual_cache_state == expected_cache_state
        assert metric._value.get() == before + 1


def test_coach_failure_outcome_preserves_slow_path_classification(caplog):
    from time import perf_counter

    from app.routers import coach as coach_router

    with caplog.at_level(logging.INFO):
        coach_router._emit_coach_failure_outcome(
            logging.getLogger(__name__),
            tracker=coach_router._CoachLatencyTracker(request_started=perf_counter()),
            cache_key="contract-test-cache-key",
            game_id="contract-test-game",
            request_mode=coach_router.COACH_REQUEST_MODE_MANUAL,
            game_status_bucket="SCHEDULED",
            retryable_failure=True,
            preview_enabled=False,
            cache_enabled=True,
            fast_path=False,
        )

    assert "[CoachLatency]" in caplog.text
    assert "fast_path=False" in caplog.text


def test_coach_llm_smoke_script_dry_run_does_not_print_secret():
    project_root = Path(__file__).resolve().parents[1]
    script = project_root / "scripts" / "coach_llm_smoke.py"

    assert script.exists()

    result = subprocess.run(
        [sys.executable, str(script), "--dry-run"],
        cwd=project_root,
        text=True,
        capture_output=True,
        timeout=20,
    )

    assert result.returncode == 0, result.stderr
    assert "mode=dry_run" in result.stdout
    assert "openrouter_api_key=" in result.stdout
    assert "sk-" not in result.stdout
    assert "Bearer" not in result.stdout


def test_coach_llm_smoke_script_prints_resolved_models_for_dry_run(monkeypatch):
    project_root = Path(__file__).resolve().parents[1]
    script = project_root / "scripts" / "coach_llm_smoke.py"
    env = os.environ.copy()
    env.update(
        {
            "COACH_OPENROUTER_MODEL": "openrouter/auto",
            "COACH_OPENROUTER_FALLBACK_MODELS": "",
            "OPENROUTER_API_KEY": "sk-test-secret",
        }
    )

    result = subprocess.run(
        [sys.executable, str(script), "--dry-run"],
        cwd=project_root,
        env=env,
        text=True,
        capture_output=True,
        timeout=20,
    )

    assert result.returncode == 0, result.stderr
    assert "coach_openrouter_models=openrouter/free" in result.stdout
    assert "openrouter/auto" not in result.stdout
    assert "sk-test-secret" not in result.stdout


def test_coach_llm_smoke_response_validator_requires_expected_json():
    from scripts import coach_llm_smoke

    ok, error = coach_llm_smoke._validate_smoke_response(
        '{"ok": true, "source": "coach_smoke"}'
    )
    assert ok is True
    assert error is None

    ok, error = coach_llm_smoke._validate_smoke_response("not json")
    assert ok is False
    assert error == "invalid_json"

    ok, error = coach_llm_smoke._validate_smoke_response(
        '{"ok": true, "source": "wrong"}'
    )
    assert ok is False
    assert error == "unexpected_response_contract"


@pytest.mark.asyncio
async def test_endpoint_stream_meta_preview_cache_hit_does_not_require_manual_data(
    monkeypatch,
):
    from app.routers import coach

    evidence = _build_game_evidence(
        game_row_found=True,
        season_year=2026,
        season_id=266,
        game_id="20260405LGKT0",
        game_date="2026-04-05",
        game_status="SCHEDULED",
        game_status_bucket="SCHEDULED",
        league_type_code=0,
        home_score=None,
        away_score=None,
        summary_items=[],
    )
    agent = _install_coach_endpoint_cache_hit(monkeypatch, evidence)

    response = await coach.analyze_team(
        coach.AnalyzeRequest(
            home_team_id="LG",
            away_team_id="KT",
            game_id="20260405LGKT0",
            request_mode=coach.COACH_REQUEST_MODE_MANUAL,
            analysis_type=coach.COACH_ANALYSIS_TYPE_PREVIEW,
            league_context={
                "season": 266,
                "season_year": 2026,
                "game_date": "2026-04-05",
                "league_type": "REGULAR",
                "league_type_code": 0,
            },
        ),
        agent,
        None,
        None,
    )

    sse_text = await _collect_sse_text(response)
    meta_events = _extract_sse_meta_events(sse_text)

    assert "MANUAL_BASEBALL_DATA_REQUIRED" not in sse_text
    assert meta_events
    assert meta_events[-1]["analysis_type"] == "game_preview"
    assert meta_events[-1]["llm_skip_reason"] == "cache_hit"
    assert meta_events[-1]["cached"] is True


@pytest.mark.asyncio
async def test_endpoint_stream_meta_completed_review_cache_hit(monkeypatch):
    from app.routers import coach

    evidence = _build_game_evidence(
        game_row_found=True,
        season_year=2026,
        season_id=266,
        game_id="20260405LGKT0",
        game_date="2026-04-05",
        game_status="COMPLETED",
        game_status_bucket="COMPLETED",
        league_type_code=0,
        home_score=3,
        away_score=2,
        winning_team_code="LG",
        winning_team_name="LG 트윈스",
        summary_items=["9회말 끝내기 안타"],
    )
    agent = _install_coach_endpoint_cache_hit(monkeypatch, evidence)

    response = await coach.analyze_team(
        coach.AnalyzeRequest(
            home_team_id="LG",
            away_team_id="KT",
            game_id="20260405LGKT0",
            request_mode=coach.COACH_REQUEST_MODE_MANUAL,
            analysis_type=coach.COACH_ANALYSIS_TYPE_REVIEW,
            league_context={
                "season": 266,
                "season_year": 2026,
                "game_date": "2026-04-05",
                "league_type": "REGULAR",
                "league_type_code": 0,
            },
        ),
        agent,
        None,
        None,
    )

    meta_events = _extract_sse_meta_events(await _collect_sse_text(response))

    assert meta_events
    assert meta_events[-1]["analysis_type"] == "game_review"
    assert meta_events[-1]["llm_skip_reason"] == "cache_hit"
    assert meta_events[-1]["structured_response"]["analysis_type"] == "game_review"


@pytest.mark.asyncio
async def test_endpoint_stream_v2_wraps_cached_coach_events(monkeypatch):
    from app.routers import coach

    evidence = _build_game_evidence(
        game_row_found=True,
        season_year=2026,
        season_id=266,
        game_id="20260405LGKT0",
        game_date="2026-04-05",
        game_status="COMPLETED",
        game_status_bucket="COMPLETED",
        league_type_code=0,
        home_score=3,
        away_score=2,
        winning_team_code="LG",
        winning_team_name="LG 트윈스",
        summary_items=["9회말 끝내기 안타"],
    )
    agent = _install_coach_endpoint_cache_hit(monkeypatch, evidence)

    response = await coach.analyze_team(
        coach.AnalyzeRequest(
            home_team_id="LG",
            away_team_id="KT",
            game_id="20260405LGKT0",
            request_mode=coach.COACH_REQUEST_MODE_MANUAL,
            analysis_type=coach.COACH_ANALYSIS_TYPE_REVIEW,
            league_context={
                "season": 266,
                "season_year": 2026,
                "game_date": "2026-04-05",
                "league_type": "REGULAR",
                "league_type_code": 0,
            },
        ),
        agent,
        None,
        None,
        event_version_header="2",
    )

    sse_text = await _collect_sse_text(response)
    assert response.headers["X-AI-Event-Version"] == "2"
    assert "event: coach.status" in sse_text
    assert "event: coach.message.delta" in sse_text
    assert "event: coach.meta" in sse_text
    assert "event: stream.done" in sse_text
    assert '"version":2' in sse_text
    assert "data: [DONE]" not in sse_text
    assert '"analysis_type":"game_review"' in sse_text
    v2_payloads = [
        json.loads(line.split(":", 1)[1].strip())
        for line in sse_text.splitlines()
        if line.startswith("data: {")
    ]
    coach_meta = next(
        event for event in v2_payloads if event.get("type") == "coach.meta"
    )
    assert "analysisType" not in coach_meta["data"]
    assert "analysisType" not in coach_meta["data"]["structured_response"]


@pytest.mark.asyncio
async def test_endpoint_stream_missing_version_header_preserves_v1(monkeypatch):
    from app.routers import coach

    evidence = _build_game_evidence(
        game_row_found=True,
        season_year=2026,
        season_id=266,
        game_id="20260405LGKT0",
        game_date="2026-04-05",
        game_status="SCHEDULED",
        game_status_bucket="SCHEDULED",
        league_type_code=0,
        home_score=None,
        away_score=None,
        summary_items=[],
    )
    agent = _install_coach_endpoint_cache_hit(monkeypatch, evidence)

    response = await coach.analyze_team(
        coach.AnalyzeRequest(
            home_team_id="LG",
            away_team_id="KT",
            game_id="20260405LGKT0",
            request_mode=coach.COACH_REQUEST_MODE_MANUAL,
            analysis_type=coach.COACH_ANALYSIS_TYPE_PREVIEW,
            league_context={"season_year": 2026, "game_date": "2026-04-05"},
        ),
        agent,
        None,
        None,
    )

    sse_text = await _collect_sse_text(response)
    assert response.headers["X-AI-Event-Version"] == "1"
    assert "event: meta" in sse_text
    assert "data: [DONE]" in sse_text
    assert '"version":2' not in sse_text


def test_endpoint_stream_rejects_unsupported_version_before_work() -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.routers import coach
    from app.streaming.http_errors import install_ai_stream_http_error_handler

    producer_work_started = False

    class ProducerMustNotStart:
        def __getattr__(self, _name: str) -> object:
            nonlocal producer_work_started
            producer_work_started = True
            raise AssertionError(
                "producer work must not start for an unsupported version"
            )

    app = FastAPI()
    install_ai_stream_http_error_handler(app)
    app.include_router(coach.router)
    app.dependency_overrides[coach.get_agent] = ProducerMustNotStart
    app.dependency_overrides[coach.rate_limit_coach_dependency] = lambda: None
    app.dependency_overrides[coach.require_ai_internal_token] = lambda: None

    response = TestClient(app).post(
        "/coach/analyze",
        json={"home_team_id": "LG"},
        headers={"X-AI-Event-Version": "3"},
    )

    assert response.status_code == 406
    assert response.json() == {
        "code": "AI_EVENT_VERSION_UNSUPPORTED",
        "message": "지원하지 않는 AI 이벤트 버전입니다.",
        "detail": None,
        "retryable": False,
        "retry_after_seconds": None,
        "supported_versions": ["1", "2"],
    }
    assert not isinstance(response.json().get("detail"), dict)
    assert producer_work_started is False


@pytest.mark.parametrize(
    "filters",
    [[], [{"x": 1}], "season_year=2026", 2026, True],
)
def test_chat_endpoints_reject_non_object_filters_with_422(filters) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.routers import chat_stream

    app = FastAPI()
    app.include_router(chat_stream.router)
    agent_dependency_called = False

    def fail_if_agent_dependency_runs() -> object:
        nonlocal agent_dependency_called
        agent_dependency_called = True
        raise AssertionError("invalid filters must be rejected before agent setup")

    app.dependency_overrides[chat_stream._get_chat_agent] = (
        fail_if_agent_dependency_runs
    )
    app.dependency_overrides[chat_stream.rate_limit_chat_dependency] = lambda: None
    app.dependency_overrides[chat_stream.require_ai_internal_token] = lambda: None
    client = TestClient(app, raise_server_exceptions=False)

    for endpoint in ("completion", "stream"):
        response = client.post(
            f"/ai/chat/{endpoint}",
            json={
                "question": "정규화 캐시 재현용 사용자 질의",
                "filters": filters,
            },
        )

        assert response.status_code == 422
        assert response.json()["detail"] == "filters는 객체 또는 null이어야 합니다."
        assert agent_dependency_called is False


@pytest.mark.parametrize("filters", [None, {}, {"season_year": 2026}])
def test_chat_stream_request_accepts_object_or_null_filters(filters) -> None:
    from app.contracts.stream_requests import ChatFiltersRequest

    request = ChatFiltersRequest.model_validate({"filters": filters})

    assert request.filters == filters


def test_chat_endpoints_document_filter_shape_and_422_error_variants() -> None:
    from fastapi import FastAPI

    from app.routers import chat_stream

    app = FastAPI()
    app.include_router(chat_stream.router)
    document = app.openapi()

    for path in ("/ai/chat/completion", "/ai/chat/stream"):
        operation = document["paths"][path]["post"]
        request_schema = operation["requestBody"]["content"]["application/json"][
            "schema"
        ]
        filters_schema = request_schema["properties"]["filters"]
        assert {branch.get("type") for branch in filters_schema["anyOf"]} == {
            "object",
            "null",
        }

        error_schema = operation["responses"]["422"]["content"]["application/json"][
            "schema"
        ]
        assert "$ref" not in error_schema
        assert any(
            branch.get("$ref", "").endswith("/HTTPValidationError")
            for branch in error_schema["anyOf"]
        )
        assert any(
            branch.get("properties", {}).get("detail", {}).get("type") == "string"
            for branch in error_schema["anyOf"]
        )


# ============================================================
# Coach Validator Tests
# ============================================================
