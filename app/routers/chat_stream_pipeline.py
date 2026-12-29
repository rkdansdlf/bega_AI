"""채팅 SSE 이벤트 스트림 파이프라인(_chat_event_generator / _chat_live_event_generator_body)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import logging
import time
from typing import Any, AsyncGenerator, Awaitable, Callable, Dict, List, Optional

from fastapi import Request

from ..core.cache_provenance import build_cache_provenance
from .chat_stream_semantic_guard import (
    _is_non_cacheable_response,
    _result_model_name,
    _safe_serialize,
)
from .chat_stream_text import _ensure_quality_answer_text

logger = logging.getLogger("app.routers.chat_stream")

_STREAM_INTERRUPTED_FALLBACK_TEXT = (
    "지금 답변이 중간에 잠깐 끊겼습니다. "
    "같은 질문을 한 번 더 보내주시면 바로 다시 이어서 볼게요."
)


@dataclass(frozen=True)
class StreamPipelineDeps:
    """chat_stream 라우터에서 주입하는 런타임·테스트 훅 모음."""

    get_settings_fn: Callable[[], Any]
    request_is_disconnected_fn: Callable[[Optional[Request]], Awaitable[bool]]
    render_answer_fn: Callable[[Dict[str, Any], str], Awaitable[str]]
    build_fingerprint_fn: Callable[[Any, Dict[str, Any]], Any]
    save_response_caches_fn: Callable[..., Awaitable[None]]
    record_cache_by_intent_fn: Callable[[str, str], None]
    record_token_estimate_fn: Callable[..., Any]
    log_cancelled_stream_fn: Callable[[str], None]
    finalize_perf_payload_fn: Callable[..., Dict[str, Any]]
    public_chat_error_fn: Callable[[Any], Optional[str]]
    temporary_error_event_fn: Callable[[], Dict[str, str]]
    fill_answer_sources_fn: Callable[..., None]


def _resolve_stream_public_error(
    source: Dict[str, Any],
    *,
    answer_stream_error: Optional[str],
    public_chat_error_fn: Callable[[Any], Optional[str]],
) -> Optional[str]:
    public_error: Optional[str] = None
    internal_result_error = source.get("error")
    if internal_result_error:
        public_result_error = public_chat_error_fn(internal_result_error)
        logger.warning(
            "chat_stream user_error_hidden result_error=%s",
            public_result_error,
        )
        public_error = public_result_error
    if answer_stream_error:
        logger.warning(
            "chat_stream user_error_hidden stream_error_type=%s",
            answer_stream_error,
        )
        public_error = "temporary_generation_issue"
    return public_error


def _build_stream_meta_payload(
    source: Dict[str, Any],
    *,
    style: str,
    stream_cancelled: bool,
    public_error: Optional[str],
    answer_stream_error: Optional[str],
    first_message_ms: Optional[float],
    deps: StreamPipelineDeps,
) -> Dict[str, Any]:
    tool_results_serialized = _safe_serialize(source.get("tool_results", []))
    tool_calls_serialized = [
        tc.to_dict() if hasattr(tc, "to_dict") else tc
        for tc in source.get("tool_calls", [])
    ]
    finish_reason = (
        "cancelled" if stream_cancelled else ("error" if public_error else "completed")
    )
    deps.fill_answer_sources_fn(
        source,
        stream_cancelled=stream_cancelled,
        public_error=public_error,
        answer_stream_error=answer_stream_error,
    )
    return {
        "tool_calls": tool_calls_serialized,
        "tool_results": tool_results_serialized,
        "data_sources": source.get("data_sources", []),
        "verified": bool(source.get("verified", False))
        and not bool(answer_stream_error),
        "visualizations": source.get("visualizations", []),
        "style": style,
        "cached": False,
        "intent": source.get("intent"),
        "strategy": source.get("strategy"),
        "planner_mode": source.get("planner_mode"),
        "planner_cache_hit": bool(source.get("planner_cache_hit", False)),
        "tool_execution_mode": source.get("tool_execution_mode"),
        "grounding_mode": source.get("grounding_mode"),
        "source_tier": source.get("source_tier"),
        "answer_sources": source.get("answer_sources", []),
        "as_of_date": source.get("as_of_date"),
        "fallback_reason": source.get("fallback_reason"),
        "fingerprint": deps.build_fingerprint_fn(deps.get_settings_fn(), source),
        "claim_grounding": source.get("claim_grounding"),
        "llm_attribution": source.get("llm_attribution"),
        "fallback_answer_used": bool(source.get("fallback_answer_used", False))
        or bool(answer_stream_error),
        "model_usage": source.get("model_usage", []),
        "model_usage_complete": not stream_cancelled and answer_stream_error is None,
        "perf": deps.finalize_perf_payload_fn(
            source.get("perf"),
            first_message_ms=first_message_ms,
        ),
        "error": public_error,
        "finish_reason": finish_reason,
        "cancelled": stream_cancelled,
    }


async def _persist_stream_outcome(
    *,
    source: Dict[str, Any],
    question: str,
    filters: Optional[Dict[str, Any]],
    cache_key: Optional[str],
    full_response_text: str,
    public_error: Optional[str],
    answer_stream_error: Optional[str],
    settings_for_metrics: Any,
    deps: StreamPipelineDeps,
) -> None:
    result_error = source.get("error") if isinstance(source, dict) else None
    intent = source.get("intent")
    if (
        cache_key
        and full_response_text
        and not result_error
        and not public_error
        and not bool(answer_stream_error)
        and not _is_non_cacheable_response(full_response_text)
    ):
        model_settings = (
            settings_for_metrics
            if settings_for_metrics is not None
            else deps.get_settings_fn()
        )
        model_name = (
            getattr(model_settings, "coach_openrouter_model", None)
            or getattr(model_settings, "openrouter_model", None)
            or getattr(model_settings, "gemini_model", None)
            or "unknown"
        )
        try:
            await deps.save_response_caches_fn(
                cache_key=cache_key,
                question=question,
                filters=filters,
                intent=intent,
                source_tier=source.get("source_tier"),
                response_text=full_response_text,
                model_name=model_name,
                provenance=build_cache_provenance(
                    source,
                    deps.build_fingerprint_fn(deps.get_settings_fn(), source),
                ),
            )
            logger.info(
                "[ChatCache] SAVED key=%s... intent=%s",
                cache_key[:8],
                intent,
            )
            deps.record_cache_by_intent_fn(intent, "miss")
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[ChatCache] save failed (error_type=%s)", type(exc).__name__
            )

    if full_response_text and not result_error and not public_error:
        deps.record_token_estimate_fn(
            (
                settings_for_metrics
                if settings_for_metrics is not None
                else deps.get_settings_fn()
            ),
            route="stream",
            cache_state="generated",
            question=question,
            answer=full_response_text,
            planner_mode=str(source.get("planner_mode") or "unknown"),
            model_name=_result_model_name(source),
        )
    elif cache_key and full_response_text:
        if result_error:
            reason = "result_error"
        elif public_error or answer_stream_error:
            reason = "public_or_stream_error"
        else:
            reason = "non_cacheable_response"
        logger.info(
            "[ChatCache] SKIP save key=%s... reason=%s",
            cache_key[:8],
            reason,
        )


async def chat_event_generator(
    *,
    request: Optional[Request],
    question: str,
    filters: Optional[Dict[str, Any]],
    style: str,
    result: Optional[Dict[str, Any]],
    error_payload: Optional[Dict[str, Any]],
    cache_key: Optional[str],
    deps: StreamPipelineDeps,
) -> AsyncGenerator[Dict[str, str], None]:
    """Build the SSE event stream while respecting downstream disconnects."""
    stream_started_at = time.perf_counter()
    first_message_ms: Optional[float] = None

    def _mark_first_message() -> None:
        nonlocal first_message_ms
        if first_message_ms is None:
            first_message_ms = round(
                (time.perf_counter() - stream_started_at) * 1000,
                2,
            )

    if error_payload:
        if await deps.request_is_disconnected_fn(request):
            deps.log_cancelled_stream_fn("before-error-status")
            return
        yield {
            "event": "status",
            "data": json.dumps({"message": "⚠️"}, ensure_ascii=False),
        }
        if await deps.request_is_disconnected_fn(request):
            deps.log_cancelled_stream_fn("after-error-status")
            return
        yield {
            "event": "error",
            "data": json.dumps(error_payload, ensure_ascii=False),
        }
        if await deps.request_is_disconnected_fn(request):
            deps.log_cancelled_stream_fn("after-error")
            return
        yield {"event": "done", "data": "[DONE]"}
        return

    if not result:
        if not await deps.request_is_disconnected_fn(request):
            yield {"event": "done", "data": "[DONE]"}
        return

    if await deps.request_is_disconnected_fn(request):
        deps.log_cancelled_stream_fn("before-status")
        return

    yield {
        "event": "status",
        "data": json.dumps({"message": "⏺️"}, ensure_ascii=False),
    }

    answer = result.get("answer")
    full_response_chunks: List[str] = []
    answer_stream_error: Optional[str] = None
    stream_cancelled = False

    if hasattr(answer, "__aiter__"):
        try:
            async for delta in answer:
                if await deps.request_is_disconnected_fn(request):
                    stream_cancelled = True
                    deps.log_cancelled_stream_fn("downstream-disconnect")
                    break
                if not delta:
                    continue
                full_response_chunks.append(delta)
                _mark_first_message()
                yield {
                    "event": "message",
                    "data": json.dumps({"delta": delta}, ensure_ascii=False),
                }
        except asyncio.CancelledError:
            stream_cancelled = True
            deps.log_cancelled_stream_fn("answer-iterator-cancelled")
        except Exception as exc:  # noqa: BLE001
            answer_stream_error = type(exc).__name__
            logger.error(
                "chat_stream answer iteration failed (error_type=%s)",
                answer_stream_error,
            )
            full_response_chunks.append(_STREAM_INTERRUPTED_FALLBACK_TEXT)
            _mark_first_message()
            yield {
                "event": "message",
                "data": json.dumps(
                    {"delta": _STREAM_INTERRUPTED_FALLBACK_TEXT}, ensure_ascii=False
                ),
            }
            yield deps.temporary_error_event_fn()
    else:
        if await deps.request_is_disconnected_fn(request):
            stream_cancelled = True
            deps.log_cancelled_stream_fn("before-single-message")
        else:
            rendered = await deps.render_answer_fn(result, style)
            full_response_chunks.append(_ensure_quality_answer_text(rendered))
            full_response_text = "".join(full_response_chunks)
            _mark_first_message()
            yield {
                "event": "message",
                "data": json.dumps({"delta": full_response_text}, ensure_ascii=False),
            }

    full_response_text = "".join(full_response_chunks)
    if not stream_cancelled and await deps.request_is_disconnected_fn(request):
        stream_cancelled = True
        deps.log_cancelled_stream_fn("before-meta")

    public_error = _resolve_stream_public_error(
        result,
        answer_stream_error=answer_stream_error,
        public_chat_error_fn=deps.public_chat_error_fn,
    )
    meta_payload_raw = _build_stream_meta_payload(
        result,
        style=style,
        stream_cancelled=stream_cancelled,
        public_error=public_error,
        answer_stream_error=answer_stream_error,
        first_message_ms=first_message_ms,
        deps=deps,
    )

    if stream_cancelled:
        if cache_key and full_response_text:
            logger.info(
                "[ChatCache] SKIP save key=%s... reason=cancelled",
                cache_key[:8],
            )
        if not await deps.request_is_disconnected_fn(request):
            meta_payload = _safe_serialize(meta_payload_raw)
            yield {
                "event": "meta",
                "data": json.dumps(meta_payload, ensure_ascii=False),
            }
            yield {"event": "done", "data": "[DONE]"}
        return

    meta_payload = _safe_serialize(meta_payload_raw)
    yield {
        "event": "meta",
        "data": json.dumps(meta_payload, ensure_ascii=False),
    }

    await _persist_stream_outcome(
        source=result,
        question=question,
        filters=filters,
        cache_key=cache_key,
        full_response_text=full_response_text,
        public_error=public_error,
        answer_stream_error=answer_stream_error,
        settings_for_metrics=None,
        deps=deps,
    )
    yield {"event": "done", "data": "[DONE]"}


async def _close_live_stream_iterator(iterator: Any, *, source: str) -> None:
    close_iterator = getattr(iterator, "aclose", None)
    if not callable(close_iterator):
        return
    try:
        await close_iterator()
    except asyncio.CancelledError:
        current_task = asyncio.current_task()
        if current_task is None or current_task.cancelling():
            raise
        logger.warning("chat_stream %s cleanup was cancelled", source)
    except Exception as exc:  # cleanup must not mask the stream outcome
        logger.warning(
            "chat_stream %s cleanup failed: %s",
            source,
            type(exc).__name__,
        )


async def chat_live_event_generator_body(
    *,
    request: Optional[Request],
    question: str,
    filters: Optional[Dict[str, Any]],
    style: str,
    cache_key: Optional[str],
    stream: Any,
    deps: StreamPipelineDeps,
) -> AsyncGenerator[Dict[str, str], None]:
    settings = deps.get_settings_fn()
    stream_started_at = time.perf_counter()
    first_message_ms: Optional[float] = None
    full_response_chunks: List[str] = []
    buffered_meta: Dict[str, Any] = {}
    answer_stream_error: Optional[str] = None
    stream_cancelled = False

    if await deps.request_is_disconnected_fn(request):
        deps.log_cancelled_stream_fn("before-live-status")
        return

    yield {
        "event": "status",
        "data": json.dumps({"message": "⏺️"}, ensure_ascii=False),
    }

    def _mark_first_message() -> None:
        nonlocal first_message_ms
        if first_message_ms is None:
            first_message_ms = round(
                (time.perf_counter() - stream_started_at) * 1000,
                2,
            )

    try:
        async for event in stream:
            if await deps.request_is_disconnected_fn(request):
                stream_cancelled = True
                deps.log_cancelled_stream_fn("downstream-disconnect-live")
                break

            event_type = event.get("type")
            if event_type == "status":
                status_message = str(event.get("message", "")).strip()
                if status_message:
                    yield {
                        "event": "status",
                        "data": json.dumps(
                            {"message": status_message}, ensure_ascii=False
                        ),
                    }
            elif event_type == "tool_start":
                tool_name = str(event.get("tool", "")).strip()
                if tool_name:
                    yield {
                        "event": "status",
                        "data": json.dumps(
                            {"message": f"{tool_name} 조회 중"}, ensure_ascii=False
                        ),
                    }
            elif event_type == "tool_result":
                tool_message = str(event.get("message", "")).strip()
                if tool_message:
                    yield {
                        "event": "status",
                        "data": json.dumps(
                            {"message": tool_message}, ensure_ascii=False
                        ),
                    }
            elif event_type == "answer_chunk":
                delta = event.get("content")
                if not delta:
                    continue
                full_response_chunks.append(delta)
                _mark_first_message()
                yield {
                    "event": "message",
                    "data": json.dumps({"delta": delta}, ensure_ascii=False),
                }
            elif event_type == "metadata":
                raw_meta = event.get("data")
                if isinstance(raw_meta, dict):
                    buffered_meta = raw_meta
    except asyncio.CancelledError:
        stream_cancelled = True
        deps.log_cancelled_stream_fn("live-stream-cancelled")
    except Exception as exc:  # noqa: BLE001
        answer_stream_error = type(exc).__name__
        logger.error(
            "chat_stream process_query_stream iteration failed (error_type=%s)",
            answer_stream_error,
        )
        full_response_chunks.append(_STREAM_INTERRUPTED_FALLBACK_TEXT)
        _mark_first_message()
        yield {
            "event": "message",
            "data": json.dumps(
                {"delta": _STREAM_INTERRUPTED_FALLBACK_TEXT}, ensure_ascii=False
            ),
        }
        yield deps.temporary_error_event_fn()

    full_response_text = "".join(full_response_chunks)
    if not stream_cancelled and await deps.request_is_disconnected_fn(request):
        stream_cancelled = True
        deps.log_cancelled_stream_fn("before-live-meta")

    public_error = _resolve_stream_public_error(
        buffered_meta,
        answer_stream_error=answer_stream_error,
        public_chat_error_fn=deps.public_chat_error_fn,
    )
    meta_payload_raw = _build_stream_meta_payload(
        buffered_meta,
        style=style,
        stream_cancelled=stream_cancelled,
        public_error=public_error,
        answer_stream_error=answer_stream_error,
        first_message_ms=first_message_ms,
        deps=deps,
    )

    if stream_cancelled:
        if cache_key and full_response_text:
            logger.info(
                "[ChatCache] SKIP save key=%s... reason=cancelled",
                cache_key[:8],
            )
        if not await deps.request_is_disconnected_fn(request):
            meta_payload = _safe_serialize(meta_payload_raw)
            yield {
                "event": "meta",
                "data": json.dumps(meta_payload, ensure_ascii=False),
            }
            yield {"event": "done", "data": "[DONE]"}
        return

    meta_payload = _safe_serialize(meta_payload_raw)
    yield {
        "event": "meta",
        "data": json.dumps(meta_payload, ensure_ascii=False),
    }

    await _persist_stream_outcome(
        source=buffered_meta,
        question=question,
        filters=filters,
        cache_key=cache_key,
        full_response_text=full_response_text,
        public_error=public_error,
        answer_stream_error=answer_stream_error,
        settings_for_metrics=settings,
        deps=deps,
    )
    yield {"event": "done", "data": "[DONE]"}


async def chat_live_event_generator(
    *,
    request: Optional[Request],
    question: str,
    filters: Optional[Dict[str, Any]],
    style: str,
    cache_key: Optional[str],
    stream: Any,
    deps: StreamPipelineDeps,
) -> AsyncGenerator[Dict[str, str], None]:
    event_stream = chat_live_event_generator_body(
        request=request,
        question=question,
        filters=filters,
        style=style,
        cache_key=cache_key,
        stream=stream,
        deps=deps,
    )
    try:
        async for event in event_stream:
            yield event
    finally:
        try:
            await _close_live_stream_iterator(event_stream, source="event stream")
        finally:
            await _close_live_stream_iterator(stream, source="upstream stream")
