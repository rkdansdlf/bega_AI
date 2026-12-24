"""Unit tests for COACH_LLM_COMPLETED_MANUAL_REVIEW_ENABLED feature flag."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.coach.deterministic import _should_short_circuit_to_deterministic_response
from app.routers import coach as coach_router


def _fact_sheet(supported_fact_count: int) -> SimpleNamespace:
    return SimpleNamespace(supported_fact_count=supported_fact_count)


class CoachCompletedLlmReviewFlagTests(unittest.TestCase):
    def test_default_short_circuits_completed_manual_review(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("COACH_LLM_COMPLETED_MANUAL_REVIEW_ENABLED", None)
            self.assertFalse(coach_router._coach_llm_completed_manual_review_enabled())
            self.assertTrue(
                _should_short_circuit_to_deterministic_response(
                    request_mode=coach_router.COACH_REQUEST_MODE_MANUAL,
                    fact_sheet=_fact_sheet(coach_router.COACH_MIN_LLM_FACT_COUNT + 3),
                    game_status_bucket="COMPLETED",
                )
            )

    def test_enabled_flag_allows_llm_for_completed_manual_review_when_facts_sufficient(
        self,
    ) -> None:
        with patch.dict(
            os.environ,
            {"COACH_LLM_COMPLETED_MANUAL_REVIEW_ENABLED": "1"},
            clear=False,
        ):
            self.assertTrue(coach_router._coach_llm_completed_manual_review_enabled())
            self.assertFalse(
                _should_short_circuit_to_deterministic_response(
                    request_mode=coach_router.COACH_REQUEST_MODE_MANUAL,
                    fact_sheet=_fact_sheet(coach_router.COACH_MIN_LLM_FACT_COUNT + 3),
                    game_status_bucket="COMPLETED",
                )
            )

    def test_enabled_flag_still_short_circuits_auto_brief_and_low_facts(self) -> None:
        with patch.dict(
            os.environ,
            {"COACH_LLM_COMPLETED_MANUAL_REVIEW_ENABLED": "1"},
            clear=False,
        ):
            self.assertTrue(
                _should_short_circuit_to_deterministic_response(
                    request_mode=coach_router.COACH_REQUEST_MODE_AUTO,
                    fact_sheet=_fact_sheet(coach_router.COACH_MIN_LLM_FACT_COUNT + 3),
                    game_status_bucket="COMPLETED",
                )
            )
            self.assertTrue(
                _should_short_circuit_to_deterministic_response(
                    request_mode=coach_router.COACH_REQUEST_MODE_MANUAL,
                    fact_sheet=_fact_sheet(0),
                    game_status_bucket="COMPLETED",
                )
            )


if __name__ == "__main__":
    unittest.main()
