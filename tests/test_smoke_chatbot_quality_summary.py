from __future__ import annotations

import builtins
from contextlib import contextmanager
import json
import sys
from types import SimpleNamespace

import pytest

from scripts import smoke_chatbot_quality as smoke


@pytest.mark.parametrize("endpoint", ["completion", "stream"])
def test_request_latency_includes_retry_wait(monkeypatch, endpoint: str) -> None:
    clock = [0.0]

    def sleep(seconds: float) -> None:
        clock[0] += seconds

    monkeypatch.setattr(
        smoke, "time", SimpleNamespace(perf_counter=lambda: clock[0], sleep=sleep)
    )

    class Client:
        attempts = 0

        def response(self):
            self.attempts += 1
            clock[0] += 0.1
            return SimpleNamespace(
                status_code=503 if self.attempts == 1 else 200,
                headers={},
                json=lambda: {"answer": "확인된 답변입니다."},
                iter_lines=lambda: iter(
                    [
                        "event: status",
                        "data: {}",
                        "event: message",
                        'data: {"delta":"확인된 답변입니다."}',
                        "event: meta",
                        "data: {}",
                        "event: done",
                        "data: [DONE]",
                    ]
                ),
            )

        def post(self, *args, **kwargs):
            return self.response()

        @contextmanager
        def stream(self, *args, **kwargs):
            yield self.response()

    options = dict(
        history_payload=None,
        headers={},
        rate_limit_retries=1,
        rate_limit_base_delay=1.5,
    )
    if endpoint == "completion":
        result = smoke._check_completion(
            Client(), "http://local", "question", **options
        )
    else:
        result = smoke._check_stream(
            Client(), "http://local", "question", stream_style="markdown", **options
        )
    assert result["latency_ms"] == 100.0
    assert result["end_to_end_latency_ms"] == 1700.0
    metrics = smoke._endpoint_metrics([result])
    assert metrics["end_to_end_latency_ms"]["p95"] == 1700.0
    assert metrics["request_error_rate"] == 0.0
    assert metrics["retried_requests"] == 1
    assert metrics["retry_count"] == 1


def test_timeout_is_in_end_to_end_latency(monkeypatch) -> None:
    clock = [0.0]
    monkeypatch.setattr(smoke, "time", SimpleNamespace(perf_counter=lambda: clock[0]))

    class Client:
        def post(self, *args, **kwargs):
            clock[0] += 3.0
            raise smoke.httpx.ReadTimeout("")

    result = smoke._check_completion(
        Client(),
        "http://local",
        "question",
        history_payload=None,
        headers={},
        rate_limit_retries=0,
        rate_limit_base_delay=1.5,
    )
    metrics = smoke._endpoint_metrics([result])
    assert result["latency_ms"] is None
    assert metrics["end_to_end_latency_ms"]["p95"] == 3000.0
    assert metrics["timeout_rate"] == 1.0
    assert metrics["request_error_rate"] == 1.0


def test_summarize_results_includes_latency_and_error_metrics() -> None:
    results = [
        {
            "endpoint": "/ai/chat/completion",
            "ok": True,
            "latency_ms": 100.0,
            "error": None,
            "status_code": 200,
            "quality": {
                "table_present": True,
                "section_present": True,
                "source_present": True,
            },
        },
        {
            "endpoint": "/ai/chat/completion",
            "ok": False,
            "latency_ms": 300.0,
            "error": "timeout while waiting response",
            "status_code": None,
            "quality": {
                "table_present": False,
                "section_present": False,
                "source_present": False,
            },
        },
        {
            "endpoint": "/ai/chat/stream",
            "ok": True,
            "latency_ms": 150.0,
            "error": None,
            "status_code": 200,
            "quality": {
                "table_present": True,
                "section_present": True,
                "source_present": True,
            },
        },
    ]

    summary = smoke._summarize_results(results, stream_fallback_ratio_max=0.40)

    assert "completion_metrics" in summary
    assert "stream_metrics" in summary
    assert summary["completion_metrics"]["latency_ms"]["p95"] is not None
    assert summary["completion_metrics"]["timeout_rate"] > 0.0
    assert summary["overall_error_rate"] > 0.0


def test_summary_distinguishes_verified_answers_without_sources() -> None:
    results = [
        {
            "endpoint": "/ai/chat/completion",
            "status_code": 200,
            "sample_response": {
                "verified": True,
                "answer_sources": [],
                "data_sources": ["db"],
            },
        },
        {
            "endpoint": "/ai/chat/stream",
            "status_code": 200,
            "meta": {"verified": True, "answer_sources": [{"source_tier": "db"}]},
        },
        {"endpoint": "/ai/chat/stream", "status_code": 503},
    ]
    summary = smoke._summarize_results(results, stream_fallback_ratio_max=0.40)
    metrics = summary["provenance_metrics"]
    assert metrics["overall"] == {
        "observed": 2,
        "unknown": 1,
        "verified": 2,
        "verified_with_answer_sources": 1,
        "verified_without_answer_sources": 1,
    }
    assert metrics["completion"]["verified_without_answer_sources"] == 1
    assert metrics["stream"]["verified_with_answer_sources"] == 1


def test_provenance_metrics_keep_unknown_and_unverified_distinct() -> None:
    metrics = smoke._provenance_metrics(
        [
            {
                "endpoint": "/ai/chat/completion",
                "status_code": 200,
                "sample_response": {"verified": False, "answer_sources": []},
            },
            {
                "endpoint": "/ai/chat/completion",
                "status_code": 200,
                "sample_response": {"answer_sources": []},
            },
            {
                "endpoint": "/ai/chat/stream",
                "status_code": 200,
                "sample_response": 'event: meta\ndata: {"verified": true, "answer_sources": []}\n',
            },
        ]
    )
    assert metrics == {
        "observed": 2,
        "unknown": 1,
        "verified": 1,
        "verified_with_answer_sources": 0,
        "verified_without_answer_sources": 1,
    }


def test_model_usage_summary_distinguishes_records_cache_and_missing_data() -> None:
    results = [
        {
            "endpoint": "/ai/chat/completion",
            "status_code": 200,
            "sample_response": {
                "model_usage_complete": True,
                "model_usage": [
                    {"outcome": "success", "input_tokens": 10, "output_tokens": 4},
                    {"outcome": "failed", "input_tokens": 3, "output_tokens": 0},
                ],
            },
        },
        {
            "endpoint": "/ai/chat/stream",
            "status_code": 200,
            "cached": True,
            "meta": {"model_usage_complete": True, "model_usage": []},
        },
        {
            "endpoint": "/ai/chat/stream",
            "status_code": 200,
            "meta": {
                "model_usage_complete": False,
                "model_usage": [
                    {"outcome": "success", "input_tokens": 2, "output_tokens": 1},
                ],
            },
        },
        {"endpoint": "/ai/chat/completion", "status_code": 503},
    ]
    summary = smoke._summarize_results(results, stream_fallback_ratio_max=0.40)
    assert summary["model_usage_metrics"]["overall"] == {
        "complete": 2,
        "incomplete": 1,
        "unknown": 1,
        "cached": 1,
        "complete_without_records": 1,
        "success_records": 2,
        "failed_records": 1,
        "unknown_records": 0,
        "estimated_input_tokens": 15,
        "estimated_output_tokens": 5,
    }
    assert summary["model_usage_metrics"]["completion"]["success_records"] == 1
    assert summary["model_usage_metrics"]["stream"]["incomplete"] == 1


def test_summarize_results_includes_memory_metrics_when_provided() -> None:
    summary = smoke._summarize_results(
        [],
        stream_fallback_ratio_max=0.40,
        memory_metrics={
            "service": "ai-chatbot",
            "container_id": "abc123",
            "sample_count": 3,
            "peak_mb": 512.0,
            "avg_mb": 500.0,
            "p95_mb": 510.0,
            "started_at": "2026-03-27T00:00:00+00:00",
            "ended_at": "2026-03-27T00:01:00+00:00",
        },
    )

    assert summary["memory_metrics"]["service"] == "ai-chatbot"
    assert summary["memory_metrics"]["peak_mb"] == 512.0


def test_summarize_results_omits_memory_metrics_when_unset() -> None:
    summary = smoke._summarize_results([], stream_fallback_ratio_max=0.40)

    assert "memory_metrics" not in summary


def test_summarize_results_includes_planner_distribution_and_failed_cases() -> None:
    results = [
        {
            "endpoint": "/ai/chat/completion",
            "question": "질문 1",
            "ok": True,
            "latency_ms": 120.0,
            "error": None,
            "status_code": 200,
            "cached": False,
            "quality_pass": True,
            "answerability_pass": True,
            "answerability": {"answerability_pass": True, "failure_markers": []},
            "quality": {},
            "sample_response": {
                "planner_mode": "default_llm_planner",
                "planner_cache_hit": True,
                "tool_execution_mode": "parallel",
                "perf": {
                    "planner_cache_hit": True,
                    "tool_execution_mode": "parallel",
                },
            },
        },
        {
            "endpoint": "/ai/chat/stream",
            "question": "질문 2",
            "ok": False,
            "latency_ms": 210.0,
            "error": "status=500",
            "status_code": 500,
            "cached": False,
            "quality_pass": False,
            "answerability_pass": False,
            "answerability": {
                "answerability_pass": False,
                "failure_markers": ["현재 연결된 자료"],
            },
            "quality": {},
            "meta": {
                "planner_mode": "fast_path",
                "planner_cache_hit": False,
                "tool_execution_mode": "sequential",
                "fallback_reason": "temporary_generation_issue",
                "perf": {
                    "planner_cache_hit": False,
                    "tool_execution_mode": "sequential",
                },
            },
        },
    ]

    summary = smoke._summarize_results(results, stream_fallback_ratio_max=0.40)

    assert summary["planner_bucket_distribution"]["overall"]["llm"]["ratio"] == 0.5
    assert (
        summary["planner_bucket_distribution"]["overall"]["fast_path"]["ratio"] == 0.5
    )
    assert summary["planner_cache_metrics"]["overall"]["hit_count"] == 1
    assert (
        summary["tool_execution_mode_distribution"]["overall"]["parallel"]["count"] == 1
    )
    assert len(summary["failed_cases"]) == 1
    failed_case = summary["failed_cases"][0]
    assert failed_case["planner_mode"] == "fast_path"
    assert failed_case["planner_cache_hit"] is False
    assert failed_case["tool_execution_mode"] == "sequential"
    assert failed_case["answerability_pass"] is False
    assert failed_case["answerability_failure_markers"] == ["현재 연결된 자료"]
    assert summary["answerability_passed"] == 1
    assert summary["answerability_failed"] == 1


def test_summarize_results_includes_latency_diagnostics() -> None:
    results = [
        {
            "endpoint": "/ai/chat/completion",
            "question": "가장 느린 completion",
            "ok": True,
            "latency_ms": 410.0,
            "error": None,
            "status_code": 200,
            "cached": False,
            "quality_pass": True,
            "quality": {},
            "sample_response": {
                "planner_mode": "default_llm_planner",
                "tool_execution_mode": "parallel",
                "perf": {
                    "first_token_ms": 50.0,
                    "total_ms": 410.0,
                },
            },
        },
        {
            "endpoint": "/ai/chat/stream",
            "question": "가장 느린 스트림",
            "ok": True,
            "latency_ms": 620.0,
            "error": None,
            "status_code": 200,
            "cached": False,
            "quality_pass": True,
            "quality": {},
            "meta": {
                "planner_mode": "default_llm_planner",
                "tool_execution_mode": "sequential",
                "perf": {
                    "first_token_ms": 140.0,
                    "stream_first_message_ms": 180.0,
                    "total_ms": 620.0,
                },
            },
        },
        {
            "endpoint": "/ai/chat/stream",
            "question": "더 빠른 스트림",
            "ok": True,
            "latency_ms": 300.0,
            "error": None,
            "status_code": 200,
            "cached": True,
            "quality_pass": True,
            "quality": {},
            "meta": {
                "planner_mode": "cache",
                "tool_execution_mode": "none",
                "perf": {
                    "first_token_ms": 20.0,
                    "stream_first_message_ms": 22.0,
                    "total_ms": 300.0,
                },
            },
        },
    ]

    summary = smoke._summarize_results(results, stream_fallback_ratio_max=0.40)

    completion_case = summary["latency_diagnostics"]["completion"]["top_latency_cases"][
        0
    ]
    stream_ttfe_case = summary["latency_diagnostics"]["stream"][
        "top_first_token_cases"
    ][0]
    stream_first_message_case = summary["latency_diagnostics"]["stream"][
        "top_stream_first_message_cases"
    ][0]

    assert completion_case["question"] == "가장 느린 completion"
    assert completion_case["metric_ms"] == 410.0
    assert completion_case["planner_mode"] == "default_llm_planner"
    assert stream_ttfe_case["question"] == "가장 느린 스트림"
    assert stream_ttfe_case["metric_ms"] == 140.0
    assert stream_ttfe_case["tool_execution_mode"] == "sequential"
    assert stream_first_message_case["metric_ms"] == 180.0


def test_summarize_results_parses_stream_meta_from_sse_sample_response() -> None:
    stream_meta = {
        "planner_mode": "cache",
        "planner_cache_hit": False,
        "tool_execution_mode": "none",
        "fallback_reason": None,
        "perf": {
            "planner_mode": "cache",
            "planner_cache_hit": False,
            "tool_execution_mode": "none",
            "first_token_ms": 0.0,
            "stream_first_message_ms": 0.0,
            "total_ms": 0.0,
        },
    }
    results = [
        {
            "endpoint": "/ai/chat/stream",
            "question": "질문 3",
            "ok": True,
            "latency_ms": 180.0,
            "error": None,
            "status_code": 200,
            "cached": True,
            "quality_pass": True,
            "quality": {},
            "meta": {
                "cached": True,
                "perf": {
                    "first_token_ms": 0.0,
                    "stream_first_message_ms": 0.0,
                    "total_ms": 0.0,
                },
            },
            "sample_response": "\\n".join(
                [
                    "event: status",
                    'data: {"message":"⚡"}',
                    "event: meta",
                    f"data: {json.dumps(stream_meta, ensure_ascii=False)}",
                    "event: done",
                    "data: [DONE]",
                ]
            ),
        }
    ]

    summary = smoke._summarize_results(results, stream_fallback_ratio_max=0.40)

    assert summary["planner_mode_distribution"]["stream"]["cache"]["count"] == 1
    assert summary["planner_cache_metrics"]["stream"]["miss_count"] == 1
    assert summary["tool_execution_mode_distribution"]["stream"]["none"]["count"] == 1
    assert summary["perf_metrics"]["stream"]["first_token_ms"]["count"] == 1
    assert summary["perf_metrics"]["stream"]["stream_first_message_ms"]["count"] == 1
    assert summary["perf_metrics"]["stream"]["total_ms"]["max"] == 0.0


def test_check_stream_stops_reading_immediately_after_done_event() -> None:
    class _FakeResponse:
        status_code = 200

        def iter_lines(self):
            yield "event: status"
            yield 'data: {"message":"⏺️"}'
            yield "event: message"
            yield 'data: {"delta":"첫 청크"}'
            yield "event: meta"
            yield (
                'data: {"cached": false, "perf": {"first_token_ms": 1.0, "stream_first_message_ms": 1.5, "total_ms": 2.0}}'
            )
            yield "event: done"
            yield "data: [DONE]"
            raise AssertionError("iter_lines should stop after [DONE]")

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    class _FakeClient:
        def stream(self, *args, **kwargs):
            del args, kwargs
            return _FakeResponse()

    result = smoke._check_stream(
        _FakeClient(),
        "http://127.0.0.1:8001",
        "질문 4",
        history_payload=None,
        headers={"X-Internal-Api-Key": "token"},
        rate_limit_retries=0,
        rate_limit_base_delay=0.1,
        stream_style="markdown",
    )

    assert result["ok"] is True
    assert result["status_code"] == 200
    assert result["meta"]["perf"]["first_token_ms"] == 1.0
    assert result["meta"]["perf"]["stream_first_message_ms"] == 1.5
    assert result["answer"] == "첫 청크"


def test_official_question_lists_include_llm_canary_preset() -> None:
    assert smoke.OFFICIAL_QUESTION_LISTS["llm_canary_20"].name == (
        "smoke_chatbot_quality_llm_canary_20.txt"
    )


def test_categorize_planner_mode_treats_fast_path_bundle_as_fast_path() -> None:
    assert smoke._categorize_planner_mode("fast_path_bundle") == "fast_path"


def test_build_console_summary_omits_full_failed_case_list() -> None:
    summary = {
        "failed": 4,
        "failed_cases": [
            {"question": "질문 1"},
            {"question": "질문 2"},
            {"question": "질문 3"},
            {"question": "질문 4"},
        ],
    }

    console_summary = smoke._build_console_summary(summary)

    assert "failed_cases" not in console_summary["summary"]
    assert console_summary["summary"]["failed_case_count"] == 4
    assert console_summary["summary"]["failed_case_preview"] == [
        {"question": "질문 1"},
        {"question": "질문 2"},
        {"question": "질문 3"},
    ]


def test_main_writes_summary_output_before_console_summary_print(
    tmp_path, monkeypatch
) -> None:
    output_path = tmp_path / "report.json"
    summary_output = tmp_path / "summary.json"
    lock_path = tmp_path / "smoke.lock"

    def _fake_check(  # noqa: ANN001, ANN202
        client,
        base_url,
        question,
        **kwargs,
    ):
        return {
            "endpoint": kwargs.get("endpoint", "/ai/chat/completion"),
            "question": question,
            "ok": True,
            "latency_ms": 100.0,
            "error": None,
            "status_code": 200,
            "quality_pass": True,
            "quality": {
                "natural_chat": True,
                "no_table_markup": True,
                "no_briefing_headers": True,
                "no_source_line": True,
                "no_raw_chunk_marker": True,
                "no_low_data_fallback": True,
            },
            "sample_response": {
                "planner_mode": "cache",
                "planner_cache_hit": True,
                "tool_execution_mode": "none",
                "perf": {
                    "planner_mode": "cache",
                    "planner_cache_hit": True,
                    "tool_execution_mode": "none",
                    "first_token_ms": 5.0,
                    "total_ms": 10.0,
                },
            },
        }

    def _fake_completion(client, base_url, question, **kwargs):  # noqa: ANN001, ANN202
        return _fake_check(
            client,
            base_url,
            question,
            endpoint="/ai/chat/completion",
            **kwargs,
        )

    def _fake_stream(client, base_url, question, **kwargs):  # noqa: ANN001, ANN202
        return _fake_check(
            client,
            base_url,
            question,
            endpoint="/ai/chat/stream",
            **kwargs,
        )

    released: list[str] = []

    monkeypatch.setattr(smoke, "_acquire_execution_lock", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        smoke,
        "_release_execution_lock",
        lambda path: released.append(str(path)),
    )
    monkeypatch.setattr(smoke, "_load_questions", lambda *args, **kwargs: ["질문 1"])
    monkeypatch.setattr(smoke, "_check_completion", _fake_completion)
    monkeypatch.setattr(smoke, "_check_stream", _fake_stream)
    monkeypatch.setattr(smoke, "_print_progress", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "smoke_chatbot_quality.py",
            "--base-url",
            "http://127.0.0.1:8001",
            "--output",
            str(output_path),
            "--summary-output",
            str(summary_output),
            "--lock-file",
            str(lock_path),
        ],
    )

    real_print = builtins.print

    def _raising_print(*args, **kwargs):  # noqa: ANN002, ANN003
        if (
            args
            and isinstance(args[0], str)
            and args[0].lstrip().startswith('{\n  "summary"')
        ):
            raise RuntimeError("stop-after-console-summary")
        return real_print(*args, **kwargs)

    monkeypatch.setattr(builtins, "print", _raising_print)

    with pytest.raises(RuntimeError, match="stop-after-console-summary"):
        smoke.main()

    assert output_path.exists()
    assert summary_output.exists()
    summary_payload = json.loads(summary_output.read_text(encoding="utf-8"))
    assert summary_payload["summary"]["failed"] == 0
    assert released == [str(lock_path)]


def test_resolve_docker_compose_container_id_requires_single_running_container(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        smoke,
        "_run_command",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout="abc123\n",
            stderr="",
        ),
    )

    assert smoke._resolve_docker_compose_container_id("ai-chatbot") == "abc123"

    monkeypatch.setattr(
        smoke,
        "_run_command",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout="",
            stderr="",
        ),
    )
    with pytest.raises(RuntimeError, match="is not running"):
        smoke._resolve_docker_compose_container_id("ai-chatbot")

    monkeypatch.setattr(
        smoke,
        "_run_command",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout="a\nb\n",
            stderr="",
        ),
    )
    with pytest.raises(RuntimeError, match="multiple docker compose containers"):
        smoke._resolve_docker_compose_container_id("ai-chatbot")


def test_parse_memory_usage_mb_rejects_invalid_values() -> None:
    assert smoke._parse_memory_usage_mb("512MiB / 1GiB") == 512.0
    assert smoke._parse_memory_usage_mb("1.5GiB / 2GiB") == 1536.0

    with pytest.raises(RuntimeError, match="unable to parse docker memory usage"):
        smoke._parse_memory_usage_mb("not-a-memory-value")


def test_main_includes_memory_metrics_in_summary_output(tmp_path, monkeypatch) -> None:
    output_path = tmp_path / "report.json"
    summary_output = tmp_path / "summary.json"
    lock_path = tmp_path / "smoke.lock"

    def _fake_check(client, base_url, question, **kwargs):  # noqa: ANN001, ANN202
        return {
            "endpoint": kwargs.get("endpoint", "/ai/chat/completion"),
            "question": question,
            "ok": True,
            "latency_ms": 80.0,
            "error": None,
            "status_code": 200,
            "quality_pass": True,
            "quality": {
                "natural_chat": True,
                "no_table_markup": True,
                "no_briefing_headers": True,
                "no_source_line": True,
                "no_raw_chunk_marker": True,
                "no_low_data_fallback": True,
            },
            "sample_response": {
                "planner_mode": "cache",
                "planner_cache_hit": True,
                "tool_execution_mode": "none",
                "perf": {
                    "planner_mode": "cache",
                    "planner_cache_hit": True,
                    "tool_execution_mode": "none",
                    "first_token_ms": 3.0,
                    "total_ms": 8.0,
                },
            },
        }

    class _FakeMonitor:
        def __init__(self, service: str, sample_interval_ms: int):
            assert service == "ai-chatbot"
            assert sample_interval_ms == 250

        def start(self) -> None:
            return None

        def snapshot_summary(self) -> dict[str, object]:
            return {
                "service": "ai-chatbot",
                "container_id": "abc123",
                "sample_count": 1,
                "peak_mb": 256.0,
                "avg_mb": 256.0,
                "p95_mb": 256.0,
                "started_at": "2026-03-27T00:00:00+00:00",
                "ended_at": "2026-03-27T00:00:01+00:00",
            }

        def stop(self) -> dict[str, object]:
            return self.snapshot_summary()

    monkeypatch.setattr(smoke, "_acquire_execution_lock", lambda *args, **kwargs: None)
    monkeypatch.setattr(smoke, "_release_execution_lock", lambda *args, **kwargs: None)
    monkeypatch.setattr(smoke, "_load_questions", lambda *args, **kwargs: ["질문 1"])
    monkeypatch.setattr(smoke, "_check_completion", _fake_check)
    monkeypatch.setattr(
        smoke,
        "_check_stream",
        lambda client, base_url, question, **kwargs: _fake_check(
            client,
            base_url,
            question,
            endpoint="/ai/chat/stream",
            **kwargs,
        ),
    )
    monkeypatch.setattr(smoke, "_print_progress", lambda *args, **kwargs: None)
    monkeypatch.setattr(smoke, "ComposeMemoryMonitor", _FakeMonitor)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "smoke_chatbot_quality.py",
            "--base-url",
            "http://127.0.0.1:8001",
            "--output",
            str(output_path),
            "--summary-output",
            str(summary_output),
            "--lock-file",
            str(lock_path),
            "--docker-compose-service",
            "ai-chatbot",
            "--memory-sample-interval-ms",
            "250",
        ],
    )

    with pytest.raises(RuntimeError, match="stop-after-console-summary"):
        real_print = builtins.print

        def _raising_print(*args, **kwargs):  # noqa: ANN002, ANN003
            if (
                args
                and isinstance(args[0], str)
                and args[0].lstrip().startswith('{\n  "summary"')
            ):
                raise RuntimeError("stop-after-console-summary")
            return real_print(*args, **kwargs)

        monkeypatch.setattr(builtins, "print", _raising_print)
        smoke.main()

    summary_payload = json.loads(summary_output.read_text(encoding="utf-8"))
    assert summary_payload["summary"]["memory_metrics"]["service"] == "ai-chatbot"
    assert summary_payload["summary"]["memory_metrics"]["peak_mb"] == 256.0
    assert "latency_diagnostics" in summary_payload["summary"]


def test_manual_baseball_data_contract_counts_as_operator_data_required() -> None:
    answerability = smoke._evaluate_answerability(
        "MANUAL_BASEBALL_DATA_REQUIRED: 기준 날짜와 경기 ID가 필요합니다."
    )

    assert answerability["answerability_pass"] is True
    assert answerability["status"] == "operator_data_required"
    assert answerability["expected_non_answer"] is True
    assert "MANUAL_BASEBALL_DATA_REQUIRED" in answerability["failure_markers"]


def test_future_event_pending_answer_counts_as_answerable() -> None:
    answerability = smoke._evaluate_answerability(
        "2026년 올스타전은 기준일(2026-05-31) 현재 아직 진행 전인 이벤트로 분류합니다. "
        "따라서 올스타전 결과와 MVP는 아직 확정 전입니다.",
        "2026년 올스타전 MVP는 누구야?",
    )

    assert answerability["answerability_pass"] is True
    assert answerability["status"] == "future_event_pending"
    assert answerability["failure_markers"] == []


def test_clarification_answer_counts_as_expected_non_answer() -> None:
    answerability = smoke._evaluate_answerability(
        "어떤 팀 기준인지 팀명을 같이 알려주세요.",
        "이 팀 최근 10경기 성적 알려줘.",
    )

    assert answerability["answerability_pass"] is True
    assert answerability["status"] == "clarification_required"
    assert answerability["expected_non_answer"] is True
