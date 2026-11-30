from __future__ import annotations

import builtins
import json
import sys

import pytest

from scripts import smoke_chatbot as smoke


def test_build_console_summary_wraps_summary_payload() -> None:
    summary = {"total": 5, "passed": 5, "failed": 0}

    console_summary = smoke._build_console_summary(summary)

    assert console_summary == {"summary": summary}
    assert console_summary["summary"] is not summary


def test_main_writes_summary_output_before_console_print(tmp_path, monkeypatch) -> None:
    output_path = tmp_path / "report.json"
    summary_output = tmp_path / "summary.json"

    def _ok(endpoint: str) -> dict[str, object]:
        return {
            "endpoint": endpoint,
            "status_code": 200,
            "ok": True,
            "latency_ms": 1.0,
            "error": None,
            "sample_response": {"status": "ok"},
        }

    monkeypatch.setattr(smoke, "check_health", lambda *args, **kwargs: _ok("/health"))
    monkeypatch.setattr(
        smoke,
        "check_completion",
        lambda *args, **kwargs: _ok("/ai/chat/completion"),
    )
    monkeypatch.setattr(
        smoke,
        "check_chat_stream",
        lambda *args, **kwargs: _ok("/ai/chat/stream"),
    )
    monkeypatch.setattr(
        smoke,
        "check_coach_stream",
        lambda *args, **kwargs: _ok("/coach/stream"),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "smoke_chatbot.py",
            "--output",
            str(output_path),
            "--summary-output",
            str(summary_output),
            "--chat-batch-size",
            "0",
        ],
    )

    real_print = builtins.print

    def _raising_print(*args, **kwargs):  # noqa: ANN002, ANN003
        if args and isinstance(args[0], str) and args[0].startswith('{"summary"'):
            raise RuntimeError("stop-after-console-summary")
        return real_print(*args, **kwargs)

    monkeypatch.setattr(builtins, "print", _raising_print)

    with pytest.raises(RuntimeError, match="stop-after-console-summary"):
        smoke.main()

    assert output_path.exists()
    assert summary_output.exists()
    assert json.loads(summary_output.read_text(encoding="utf-8"))["failed"] == 0


class _RaisingStreamClient:
    def __init__(self) -> None:
        self.calls = 0

    def stream(self, *args, **kwargs):
        self.calls += 1
        raise ConnectionError("connection reset")


def test_stream_check_reports_exception_as_failure_not_success() -> None:
    client = _RaisingStreamClient()

    result = smoke._check_stream_endpoint(
        client,
        endpoint_url="http://127.0.0.1:8001/ai/chat/stream",
        endpoint_name="/ai/chat/stream",
        payload={"question": "q"},
        rate_limit_retries=2,
        rate_limit_base_delay=0.0,
    )

    assert client.calls == 3
    assert result["ok"] is False
    assert result["error"] == "connection reset"


def test_health_check_accepts_status_up(monkeypatch) -> None:
    class _Response:
        status_code = 200

        def json(self):
            return {"status": "UP"}

        @property
        def text(self):
            return '{"status": "UP"}'

    class _Client:
        def get(self, url):
            return _Response()

    result = smoke.check_health(_Client(), "http://127.0.0.1:8001")

    assert result["ok"] is True
