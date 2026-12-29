from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from scripts import batch_coach_cache


def test_parse_args_requires_quality_report_for_baseline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        batch_coach_cache.sys,
        "argv",
        ["batch_coach_cache.py", "--baseline"],
    )

    with pytest.raises(SystemExit) as exc_info:
        batch_coach_cache.parse_args()

    assert exc_info.value.code == 2


def test_parse_args_accepts_baseline_with_quality_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        batch_coach_cache.sys,
        "argv",
        [
            "batch_coach_cache.py",
            "--baseline",
            "--quality-report",
            "/tmp/coach-quality-report.json",
        ],
    )

    options = batch_coach_cache.parse_args()
    assert options.baseline is True
    assert options.quality_report == "/tmp/coach-quality-report.json"


def test_run_baseline_evaluation_uses_required_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class _Completed:
        returncode = 0

    def _fake_run(cmd, check=False):  # noqa: ANN001
        captured["cmd"] = cmd
        captured["check"] = check
        return _Completed()

    monkeypatch.setattr(batch_coach_cache.subprocess, "run", _fake_run)
    report_path = Path("/tmp/coach-quality-report.json")

    rc = batch_coach_cache.run_baseline_evaluation(report_path, [2024, 2025], "regular")

    assert rc == 0
    assert captured["check"] is False
    assert captured["cmd"] == [
        batch_coach_cache.sys.executable,
        "scripts/evaluate_coach_quality.py",
        "/tmp/coach-quality-report.json",
        "--require-years",
        "2024,2025",
        "--require-game-type",
        "REGULAR",
    ]


def test_async_main_returns_failure_when_baseline_gate_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    report_path = tmp_path / "quality.json"
    calls = {"baseline": 0}

    async def _fake_generate_and_cache_team(**kwargs):  # noqa: ANN003
        return {"status": "success", "headline": "ok"}

    async def _fake_summarize_results(*args, **kwargs):  # noqa: ANN002, ANN003
        return {"summary": {"failed": 0}, "details": []}

    async def _fake_cleanup_cache_rows(*args, **kwargs):  # noqa: ANN002, ANN003
        return {}

    class _FakeAsyncPool:
        def __init__(self) -> None:
            self.opened = False
            self.closed = False

        async def open(self, **kwargs) -> None:  # noqa: ANN003
            self.opened = True

        async def close(self) -> None:
            self.closed = True

    fake_pool = _FakeAsyncPool()

    def _fake_run_baseline(report: Path, years, game_type: str):  # noqa: ANN001
        calls["baseline"] += 1
        assert report == report_path
        assert years == [2025]
        assert game_type == "REGULAR"
        return 1

    async def _fake_close_connection_pool() -> None:
        await fake_pool.close()

    monkeypatch.setattr(batch_coach_cache, "get_connection_pool", lambda: fake_pool)
    monkeypatch.setattr(
        batch_coach_cache, "close_connection_pool", _fake_close_connection_pool
    )
    monkeypatch.setattr(batch_coach_cache, "TeamCodeResolver", lambda: object())
    monkeypatch.setattr(
        batch_coach_cache, "cleanup_cache_rows", _fake_cleanup_cache_rows
    )
    monkeypatch.setattr(
        batch_coach_cache,
        "generate_and_cache_team",
        _fake_generate_and_cache_team,
    )
    monkeypatch.setattr(batch_coach_cache, "summarize_results", _fake_summarize_results)
    monkeypatch.setattr(
        batch_coach_cache,
        "run_baseline_evaluation",
        _fake_run_baseline,
    )

    options = batch_coach_cache.RunOptions(
        years=[2025],
        teams=["LG"],
        focus=[],
        only_missing=False,
        force_rebuild=False,
        quality_report=str(report_path),
        baseline=True,
        game_type="REGULAR",
        delay_seconds=0.0,
    )

    rc = asyncio.run(batch_coach_cache.async_main(options))

    assert rc == 1
    assert report_path.exists()
    assert calls["baseline"] == 1
    assert fake_pool.opened is True
    assert fake_pool.closed is True


def test_parse_args_defaults_batch_llm_tuning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(batch_coach_cache.sys, "argv", ["batch_coach_cache.py"])

    options = batch_coach_cache.parse_args()
    assert options.llm_max_tokens == 4000
    assert options.llm_empty_chunk_retries == 5


def test_parse_args_validates_batch_llm_tuning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        batch_coach_cache.sys,
        "argv",
        ["batch_coach_cache.py", "--llm-max-tokens", "100"],
    )
    with pytest.raises(SystemExit) as exc_info:
        batch_coach_cache.parse_args()
    assert exc_info.value.code == 2

    monkeypatch.setattr(
        batch_coach_cache.sys,
        "argv",
        ["batch_coach_cache.py", "--llm-empty-chunk-retries", "-1"],
    )
    with pytest.raises(SystemExit) as exc_info:
        batch_coach_cache.parse_args()
    assert exc_info.value.code == 2


def test_invoke_coach_llm_respects_callable_signature() -> None:
    async def one_arg_llm(messages):
        yield f"len={len(messages)}"

    captured: dict[str, object] = {}

    async def full_llm(
        messages,
        max_tokens=None,
        empty_chunk_retry_limit=None,
    ):
        captured["messages"] = messages
        captured["max_tokens"] = max_tokens
        captured["empty_chunk_retry_limit"] = empty_chunk_retry_limit
        yield "ok"

    async def run() -> tuple[list[str], list[str]]:
        msgs = [{"role": "user", "content": "hi"}]
        first = [
            c
            async for c in batch_coach_cache._invoke_coach_llm(
                one_arg_llm, msgs, max_tokens=4000, empty_chunk_retry_limit=5
            )
        ]
        second = [
            c
            async for c in batch_coach_cache._invoke_coach_llm(
                full_llm, msgs, max_tokens=4000, empty_chunk_retry_limit=5
            )
        ]
        return first, second

    first, second = asyncio.run(run())
    assert first == ["len=1"]
    assert second == ["ok"]
    assert captured["max_tokens"] == 4000
    assert captured["empty_chunk_retry_limit"] == 5
