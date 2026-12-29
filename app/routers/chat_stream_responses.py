"""채팅 스트림의 정적·캐시 SSE/JSON 응답 빌더 및 성능·에러·출처 메타 헬퍼."""

from __future__ import annotations

import json
import logging
from typing import Any, Awaitable, Callable, Dict, Optional

from sse_starlette.sse import EventSourceResponse

from ..config import get_settings
from ..core.answer_provenance import fill_db_answer_sources
from ..core.cache_provenance import restore_cache_provenance
from ..core.fingerprint import build_response_fingerprint
from ..streaming.versioned_sse import versioned_event_source
from .chat_stream_text import (
    _ensure_quality_answer_text,
    _render_answer,
)

logger = logging.getLogger("app.routers.chat_stream")


async def build_static_sse_response(
    result: Dict[str, Any],
    style: str,
    *,
    event_version: int = 1,
    get_settings_fn: Callable[[], Any] = get_settings,
    render_answer_fn: Callable[[Dict[str, Any], str], Awaitable[str]] = _render_answer,
    fingerprint_fn: Callable[[Any, Dict[str, Any]], Any] = build_response_fingerprint,
) -> EventSourceResponse:
    result = fill_db_answer_sources(result)

    async def static_generator():
        answer = await render_answer_fn(result, style)
        answer = _ensure_quality_answer_text(answer)
        yield {
            "event": "status",
            "data": json.dumps({"message": "답변을 준비했습니다."}, ensure_ascii=False),
        }
        yield {
            "event": "message",
            "data": json.dumps({"delta": answer}, ensure_ascii=False),
        }
        yield {
            "event": "meta",
            "data": json.dumps(
                {
                    "tool_calls": result.get("tool_calls", []),
                    "tool_results": result.get("tool_results", []),
                    "data_sources": result.get("data_sources", []),
                    "verified": bool(result.get("verified", True)),
                    "visualizations": result.get("visualizations", []),
                    "style": style,
                    "cached": False,
                    "intent": result.get("intent"),
                    "planner_mode": result.get("planner_mode", "fast_path"),
                    "planner_cache_hit": bool(result.get("planner_cache_hit", False)),
                    "tool_execution_mode": result.get("tool_execution_mode", "none"),
                    "fallback_triggered": bool(result.get("fallback_triggered", False)),
                    "fallback_answer_used": bool(
                        result.get("fallback_answer_used", False)
                    ),
                    "fingerprint": fingerprint_fn(get_settings_fn(), result),
                    "grounding_mode": result.get("grounding_mode"),
                    "source_tier": result.get("source_tier"),
                    "answer_sources": result.get("answer_sources", []),
                    "as_of_date": result.get("as_of_date"),
                    "fallback_reason": result.get("fallback_reason"),
                    "model_usage": result.get("model_usage", []),
                    "model_usage_complete": bool(
                        result.get("model_usage_complete", True)
                    ),
                    "perf": result.get("perf", {}),
                },
                ensure_ascii=False,
            ),
        }
        yield {"event": "done", "data": "[DONE]"}

    return versioned_event_source(
        static_generator(),
        endpoint="chat",
        version=event_version,
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
        ping=max(1, int(get_settings_fn().chat_sse_ping_seconds)),
    )


def _build_cached_completion_payload(
    cached: Dict[str, Any],
    *,
    cache_key: str,
    semantic_cached: bool = False,
) -> Dict[str, Any]:
    cache_mode = "semantic_cache" if semantic_cached else "cache"
    cached_text = _ensure_quality_answer_text(cached.get("response_text", ""))
    prov = restore_cache_provenance(cached.get("provenance"))
    payload: Dict[str, Any] = {
        "answer": cached_text,
        "tool_calls": [],
        "tool_results": [],
        "data_sources": prov["data_sources"],
        "verified": prov["verified"],
        "visualizations": [],
        "intent": cached.get("intent"),
        "cached": True,
        "semantic_cached": semantic_cached,
        "planner_mode": cache_mode,
        "planner_cache_hit": False,
        "tool_execution_mode": "none",
        "grounding_mode": cache_mode,
        "source_tier": cache_mode,
        "answer_sources": prov["answer_sources"],
        "as_of_date": prov["as_of_date"],
        "fallback_reason": prov["fallback_reason"],
        "origin_grounding_mode": prov["origin_grounding_mode"],
        "origin_source_tier": prov["origin_source_tier"],
        "provenance_hash": prov["provenance_hash"],
        "fingerprint": prov["fingerprint"],
        "model_usage": [],
        "model_usage_complete": True,
        "cache_key_prefix": cache_key[:8],
        "perf": {
            "total_ms": 0.0,
            "analysis_ms": 0.0,
            "tool_ms": 0.0,
            "answer_ms": 0.0,
            "first_token_ms": 0.0,
            "tool_count": 0,
            "tool_execution_mode": "none",
            "planner_cache_hit": False,
            "planner_mode": cache_mode,
            "model": cache_mode,
        },
    }
    if semantic_cached:
        payload["cache_similarity"] = float(cached.get("similarity") or 0.0)
    return payload


def build_cached_sse_response(
    cached: dict,
    style: str,
    cache_key: str,
    *,
    event_version: int = 1,
    semantic_cached: bool = False,
    get_settings_fn: Callable[[], Any] = get_settings,
) -> EventSourceResponse:
    """캐시된 응답을 SSE 형식으로 재스트리밍합니다.

    프론트엔드가 실제 스트리밍과 동일한 이벤트 시퀀스를 받을 수 있도록
    status → message(청크) → meta → done 순서로 이벤트를 생성합니다.
    """

    async def cached_generator():
        response_text = _ensure_quality_answer_text(cached["response_text"])
        settings = get_settings_fn()
        cache_mode = "semantic_cache" if semantic_cached else "cache"
        prov = restore_cache_provenance(cached.get("provenance"))

        # status 이벤트: 캐시 히트 표시 (번개 이모지로 빠른 응답임을 암시)
        yield {
            "event": "status",
            "data": json.dumps({"message": "⚡"}, ensure_ascii=False),
        }

        # message 이벤트: 200자 청크로 나눠 전송 (프론트엔드 타이핑 효과 유지)
        chunk_size = max(1, int(settings.chat_cached_stream_chunk_size))
        for i in range(0, len(response_text), chunk_size):
            chunk = response_text[i : i + chunk_size]
            yield {
                "event": "message",
                "data": json.dumps({"delta": chunk}, ensure_ascii=False),
            }

        # meta 이벤트 (cached: True 포함)
        yield {
            "event": "meta",
            "data": json.dumps(
                {
                    "tool_calls": [],
                    "tool_results": [],
                    "data_sources": prov["data_sources"],
                    "verified": prov["verified"],
                    "visualizations": [],
                    "style": style,
                    "cached": True,
                    "semantic_cached": semantic_cached,
                    "intent": cached.get("intent"),
                    "planner_mode": cache_mode,
                    "planner_cache_hit": False,
                    "tool_execution_mode": "none",
                    "grounding_mode": cache_mode,
                    "source_tier": cache_mode,
                    "answer_sources": prov["answer_sources"],
                    "as_of_date": prov["as_of_date"],
                    "fallback_reason": prov["fallback_reason"],
                    "origin_grounding_mode": prov["origin_grounding_mode"],
                    "origin_source_tier": prov["origin_source_tier"],
                    "provenance_hash": prov["provenance_hash"],
                    "fingerprint": prov["fingerprint"],
                    "model_usage": [],
                    "model_usage_complete": True,
                    "finish_reason": "completed",
                    "cancelled": False,
                    "cache_key_prefix": cache_key[:8],
                    "cache_similarity": (
                        float(cached.get("similarity") or 0.0)
                        if semantic_cached
                        else None
                    ),
                    "perf": {
                        "total_ms": 0.0,
                        "analysis_ms": 0.0,
                        "tool_ms": 0.0,
                        "answer_ms": 0.0,
                        "first_token_ms": 0.0,
                        "stream_first_message_ms": 0.0,
                        "tool_count": 0,
                        "tool_execution_mode": "none",
                        "planner_cache_hit": False,
                        "planner_mode": cache_mode,
                        "model": cache_mode,
                    },
                },
                ensure_ascii=False,
            ),
        }
        yield {"event": "done", "data": "[DONE]"}

    return versioned_event_source(
        cached_generator(),
        endpoint="chat",
        version=event_version,
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Cache": "HIT",
        },
        ping=max(1, int(get_settings_fn().chat_sse_ping_seconds)),
    )


def _log_cancelled_stream(source: str) -> None:
    logger.info("chat_stream cancelled source=%s", source)


def _clone_perf_payload(raw_perf: Any) -> Dict[str, Any]:
    if isinstance(raw_perf, dict):
        return dict(raw_perf)
    return {}


def _finalize_stream_perf_payload(
    raw_perf: Any,
    *,
    first_message_ms: Optional[float],
) -> Dict[str, Any]:
    perf_payload = _clone_perf_payload(raw_perf)
    raw_first_token_ms = perf_payload.get("first_token_ms")
    if not isinstance(raw_first_token_ms, (int, float)):
        perf_payload["first_token_ms"] = first_message_ms
    perf_payload["stream_first_message_ms"] = first_message_ms
    return perf_payload


def _public_chat_error(error: Any) -> Optional[str]:
    if not error:
        return None
    if error == "MANUAL_BASEBALL_DATA_REQUIRED":
        return error
    return "temporary_generation_issue"


def _temporary_generation_error_event() -> Dict[str, str]:
    return {
        "event": "error",
        "data": json.dumps(
            {
                "message": "temporary_generation_issue",
                "detail": "답변 생성이 잠깐 끊겨 재시도가 필요합니다.",
                "retryable": True,
            },
            ensure_ascii=False,
        ),
    }


def _fill_stream_result_answer_sources(
    source: Dict[str, Any],
    *,
    stream_cancelled: bool,
    public_error: Optional[str],
    answer_stream_error: Optional[str],
) -> None:
    """Fill DB answer sources on the result itself before meta/cache use.

    Applies the same gates the stream meta payload uses (cancelled,
    public/stream errors) so the cached provenance matches the emitted
    meta without promoting cancelled or failed streams.
    """
    if not isinstance(source, dict) or source.get("answer_sources"):
        return
    probe = {
        **source,
        "verified": bool(source.get("verified", False))
        and not bool(answer_stream_error),
        "fallback_answer_used": bool(source.get("fallback_answer_used", False))
        or bool(answer_stream_error),
        "error": public_error or source.get("error"),
        "cancelled": stream_cancelled or bool(source.get("cancelled")),
    }
    filled = fill_db_answer_sources(probe)
    if filled.get("answer_sources"):
        source["answer_sources"] = filled["answer_sources"]
