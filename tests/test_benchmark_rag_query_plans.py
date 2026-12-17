"""Tests for the isolated RAG query-plan benchmark."""

import asyncio

import pytest

from scripts.benchmark_rag_query_plans import (
    _plan_summary,
    compare_ids,
    parse_rows,
    summarize_samples,
    worker,
)


def test_compare_ids_uses_exact_result_count_as_denominator():
    assert compare_ids([1, 2, 3], [3, 4]) == pytest.approx(1 / 3)
    assert compare_ids([], []) is None


def test_summary_includes_empty_approximate_results():
    result = summarize_samples(
        [
            {"duration_ms": 2.0, "recall": 1.0, "returned": 10},
            {"duration_ms": 4.0, "recall": 0.0, "returned": 0},
        ]
    )
    assert result["queries"] == 2
    assert result["p50_ms"] == 3.0
    assert result["p95_ms"] == pytest.approx(3.9)
    assert result["mean_recall"] == 0.5
    assert result["empty_results"] == 1


def test_summary_rejects_missing_samples():
    with pytest.raises(ValueError):
        summarize_samples([])


def test_plan_summary_reports_nested_ann_index():
    result = _plan_summary(
        [
            {
                "Plan": {
                    "Node Type": "Limit",
                    "Plans": [
                        {
                            "Node Type": "Index Scan",
                            "Index Name": "idx_rag_emb_bench_a",
                        },
                    ],
                },
                "Execution Time": 1.2,
            }
        ]
    )
    assert result["indexes"] == ["idx_rag_emb_bench_a"]
    assert result["execution_ms"] == 1.2


def test_worker_rejects_missing_isolation_credentials(monkeypatch):
    monkeypatch.delenv("BENCH_PASSWORD", raising=False)
    with pytest.raises(RuntimeError, match="isolated container"):
        asyncio.run(worker())


@pytest.mark.parametrize("value", [999, 100001, "invalid"])
def test_rows_are_bounded(value):
    with pytest.raises(ValueError):
        parse_rows(value)


def test_rows_accepts_boundaries():
    assert parse_rows("1000") == 1000
    assert parse_rows(100000) == 100000
