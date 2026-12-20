from __future__ import annotations

from pathlib import Path

import pytest

from scripts.smoke_stage_profile import parse_stage_timings, render_stage_timing_rows


def test_runner_profiles_all_stages_and_includes_them_in_the_qa_summary() -> None:
    runner_path = Path(__file__).parents[1] / "scripts" / "run_smoke_regression.sh"
    runner = runner_path.read_text(encoding="utf-8")

    for stage in ("regulations_20", "llm_canary_20", "regmix_100", "coach"):
        assert f"run_profiled_stage {stage} " in runner
    assert '"${STAGE_TIMINGS[@]}"' in runner
    assert '"## Stage Timings"' in runner
    assert "trap record_failed_stage_timing EXIT" in runner


def test_stage_timings_keep_execution_order_and_render_seconds() -> None:
    timings = parse_stage_timings(
        [
            "regulations_20=12",
            "llm_canary_20=34",
            "regmix_100=95",
            "coach=3",
        ]
    )

    assert timings == [
        ("regulations_20", 12),
        ("llm_canary_20", 34),
        ("regmix_100", 95),
        ("coach", 3),
    ]
    assert render_stage_timing_rows(timings) == [
        "| Stage | Duration (seconds) |",
        "| --- | ---: |",
        "| regulations_20 | 12 |",
        "| llm_canary_20 | 34 |",
        "| regmix_100 | 95 |",
        "| coach | 3 |",
    ]


@pytest.mark.parametrize(
    "entry",
    ["", "=10", "coach=", "coach=-1", "coach=1.5", "coach=1=2"],
)
def test_stage_timing_parser_rejects_malformed_entries(entry: str) -> None:
    with pytest.raises(ValueError, match="Invalid smoke stage timing"):
        parse_stage_timings([entry])
