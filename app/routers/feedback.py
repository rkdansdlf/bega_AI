"""Answer feedback intake (internal, BFF → AI).

Authenticated with the shared internal token like every other router. The BFF
forwards a thumbs up/down plus the ``request_id`` / cache-key prefix / fingerprint
it received in the answer meta, so bad answers can be traced to a prompt,
retrieval, or source version and mined into golden-dataset candidates.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from ..deps import get_connection_pool

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/ai/chat", tags=["chat"])


class FeedbackRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    rating: Literal["UP", "DOWN"]
    request_id: Optional[str] = Field(default=None, max_length=64)
    answer_key: Optional[str] = Field(default=None, max_length=64)
    reason: Optional[str] = Field(default=None, max_length=500)
    corrected_fact: Optional[str] = Field(default=None, max_length=1000)
    fingerprint: Optional[Dict[str, Any]] = None


class FeedbackResponse(BaseModel):
    feedback_id: int


async def store_feedback(pool: Any, payload: FeedbackRequest) -> int:
    async with pool.connection() as conn:
        cur = await conn.execute(
            """
            INSERT INTO rag_answer_feedback
                (request_id, answer_key, question, rating, reason,
                 corrected_fact, fingerprint)
            VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb)
            RETURNING feedback_id
            """,
            (
                payload.request_id,
                payload.answer_key,
                payload.question,
                payload.rating,
                payload.reason,
                payload.corrected_fact,
                (
                    json.dumps(payload.fingerprint, ensure_ascii=False)
                    if payload.fingerprint
                    else None
                ),
            ),
        )
        row = await cur.fetchone()
    return int(row[0])


@router.post("/feedback", response_model=FeedbackResponse, status_code=201)
async def submit_feedback(payload: FeedbackRequest) -> FeedbackResponse:
    try:
        feedback_id = await store_feedback(get_connection_pool(), payload)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[Feedback] store failed: %s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="feedback_unavailable") from exc
    return FeedbackResponse(feedback_id=feedback_id)


class FeedbackTopQuestion(BaseModel):
    question: str
    down_count: int
    latest_reason: Optional[str] = None


class FeedbackRecentItem(BaseModel):
    feedback_id: int
    question: str
    rating: Literal["UP", "DOWN"]
    reason: Optional[str] = None
    corrected_fact: Optional[str] = None
    source: Optional[str] = None
    created_at: str


class FeedbackSummaryResponse(BaseModel):
    window_days: int
    total_count: int
    up_count: int
    down_count: int
    satisfaction_rate: float
    top_negative_questions: List[FeedbackTopQuestion]
    recent_negative_items: List[FeedbackRecentItem]


async def query_feedback_summary(
    pool: Any,
    *,
    days: int = 7,
    limit: int = 10,
) -> FeedbackSummaryResponse:
    async with pool.connection() as conn:
        totals_cur = await conn.execute(
            """
            SELECT
                COUNT(*) AS total_count,
                COALESCE(SUM(CASE WHEN rating = 'UP' THEN 1 ELSE 0 END), 0) AS up_count,
                COALESCE(SUM(CASE WHEN rating = 'DOWN' THEN 1 ELSE 0 END), 0) AS down_count
            FROM rag_answer_feedback
            WHERE created_at >= NOW() - make_interval(days => %s)
            """,
            (days,),
        )
        totals_row = await totals_cur.fetchone()
        total_count = int(totals_row[0] or 0) if totals_row else 0
        up_count = int(totals_row[1] or 0) if totals_row else 0
        down_count = int(totals_row[2] or 0) if totals_row else 0

        top_cur = await conn.execute(
            """
            SELECT
                question,
                COUNT(*) AS down_count,
                (ARRAY_AGG(reason ORDER BY created_at DESC, feedback_id DESC)
                    FILTER (WHERE reason IS NOT NULL AND reason <> ''))[1] AS latest_reason
            FROM rag_answer_feedback
            WHERE rating = 'DOWN'
              AND created_at >= NOW() - make_interval(days => %s)
            GROUP BY question
            ORDER BY down_count DESC, MAX(created_at) DESC
            LIMIT %s
            """,
            (days, limit),
        )
        top_rows = await top_cur.fetchall()

        recent_cur = await conn.execute(
            """
            SELECT
                feedback_id,
                question,
                rating,
                reason,
                corrected_fact,
                fingerprint ->> 'source' AS source,
                created_at
            FROM rag_answer_feedback
            WHERE rating = 'DOWN'
              AND created_at >= NOW() - make_interval(days => %s)
            ORDER BY created_at DESC
            LIMIT %s
            """,
            (days, limit),
        )
        recent_rows = await recent_cur.fetchall()

    satisfaction_rate = (
        round((up_count / total_count) * 100.0, 1) if total_count > 0 else 0.0
    )
    top_negative = [
        FeedbackTopQuestion(
            question=str(row[0]),
            down_count=int(row[1]),
            latest_reason=str(row[2]) if row[2] is not None else None,
        )
        for row in (top_rows or [])
    ]
    recent_negative = [
        FeedbackRecentItem(
            feedback_id=int(row[0]),
            question=str(row[1]),
            rating="DOWN" if str(row[2]).upper() == "DOWN" else "UP",
            reason=str(row[3]) if row[3] is not None else None,
            corrected_fact=str(row[4]) if row[4] is not None else None,
            source=str(row[5]) if row[5] is not None else None,
            created_at=(
                row[6].isoformat() if hasattr(row[6], "isoformat") else str(row[6])
            ),
        )
        for row in (recent_rows or [])
    ]

    return FeedbackSummaryResponse(
        window_days=days,
        total_count=total_count,
        up_count=up_count,
        down_count=down_count,
        satisfaction_rate=satisfaction_rate,
        top_negative_questions=top_negative,
        recent_negative_items=recent_negative,
    )


@router.get("/feedback/summary", response_model=FeedbackSummaryResponse)
async def get_feedback_summary(
    days: int = Query(default=7, ge=1, le=90),
    limit: int = Query(default=10, ge=1, le=50),
) -> FeedbackSummaryResponse:
    try:
        return await query_feedback_summary(
            get_connection_pool(),
            days=days,
            limit=limit,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("[Feedback] summary failed: %s", type(exc).__name__)
        raise HTTPException(
            status_code=503, detail="feedback_summary_unavailable"
        ) from exc
