"""Regression checks for the offline ingestion benchmark."""

import concurrent.futures

from scripts.benchmark_ingest_preprocessing import run_benchmark, synthetic_tasks


def test_synthetic_tasks_have_unique_stable_keys():
    tasks = synthetic_tasks(3)
    assert tasks == synthetic_tasks(3)
    assert len({task[2] for task in tasks}) == 3
    assert all(task[1]["player_id"].startswith("TEST-") for task in tasks)


def test_benchmark_keeps_serial_and_thread_samples_when_interpreters_fail(monkeypatch):
    class UnavailablePool:
        def __init__(self, **kwargs):
            raise RuntimeError("interpreter unavailable")

    monkeypatch.setenv("BEGA_EXPLICIT_ENV_ONLY", "1")
    monkeypatch.setenv("BEGA_SKIP_APP_INIT", "1")
    monkeypatch.setattr(
        concurrent.futures, "InterpreterPoolExecutor", UnavailablePool, raising=False
    )
    report = run_benchmark([2, 4], workers=2, repetitions=3)

    for result in report["results"]:
        assert len(result["samples_ms"]["serial"]) == 3
        assert len(result["samples_ms"]["thread"]) == 3
        assert "subinterpreter" not in result["samples_ms"]
        assert "interpreter unavailable" in result["subinterpreter_error"]
