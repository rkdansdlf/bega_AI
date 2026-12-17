"""Tests for the isolated pgvector benchmark report helpers."""

import subprocess

import pytest

from scripts import benchmark_pgvector_indexes as benchmark
from scripts.benchmark_pgvector_indexes import summarize_plan


def test_plan_summary_detects_nested_index_and_buffers():
    plan = [
        {
            "Plan": {
                "Node Type": "Limit",
                "Shared Hit Blocks": 12,
                "Shared Read Blocks": 3,
                "Plans": [{"Node Type": "Index Scan", "Index Name": "bench_hnsw"}],
            },
            "Execution Time": 1.25,
        }
    ]
    result = summarize_plan(plan, "bench_hnsw")
    assert result == {
        "plan_nodes": ["Limit", "Index Scan"],
        "index_used": True,
        "plan_execution_ms": 1.25,
        "shared_hit_blocks": 12,
        "shared_read_blocks": 3,
    }


def test_plan_summary_does_not_misreport_sequential_scan_as_index():
    plan = [{"Plan": {"Node Type": "Seq Scan"}, "Execution Time": 10}]
    assert summarize_plan(plan, "bench_ivf")["index_used"] is False


@pytest.mark.parametrize("plan", [[], [{}], [{"Plan": {}}]])
def test_plan_summary_rejects_missing_plan_evidence(plan):
    with pytest.raises(ValueError):
        summarize_plan(plan, "bench_hnsw")


def test_failed_container_start_still_attempts_cleanup(monkeypatch):
    stopped = []

    def failed_start(*args, **kwargs):
        raise subprocess.TimeoutExpired("docker run", 600)

    def failed_cleanup(args, **kwargs):
        stopped.append(args)
        raise subprocess.TimeoutExpired("docker stop", 30)

    monkeypatch.setattr(benchmark, "_docker", failed_start)
    monkeypatch.setattr(benchmark.subprocess, "run", failed_cleanup)
    with pytest.raises(subprocess.TimeoutExpired) as exc_info:
        benchmark.run_benchmark()
    assert exc_info.value.cmd == "docker run"
    assert len(stopped) == 1
    assert stopped[0][:2] == ["docker", "stop"]
    assert stopped[0][2].startswith("codex-pgvector-bench-")
