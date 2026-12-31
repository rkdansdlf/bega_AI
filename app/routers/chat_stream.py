"""SSE(Server-Sent Events)를 지원하는 채팅 스트리밍 엔드포인트를 정의합니다.

이 라우터는 사용자의 질문을 받아 RAG 파이프라인을 실행하고,
그 결과를 실시간으로 클라이언트에게 스트리밍하는 API를 제공합니다.
"""

from __future__ import annotations

import asyncio
import json
import logging
import openai
import os
import secrets
from contextlib import aclosing, asynccontextmanager
from typing import Any, AsyncGenerator, Coroutine, Dict, List, Optional
from dotenv import load_dotenv


from fastapi import (
    APIRouter,
    Body,
    Depends,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
    File,
)
from fastapi.responses import JSONResponse
from sse_starlette.sse import EventSourceResponse
from starlette.background import BackgroundTask

from .. import deps as ai_deps
from ..config import explicit_env_only_enabled, get_settings
from ..contracts.stream_requests import ChatStreamRequest
from ..deps import (
    get_agent,
    get_baseball_connection_pool,
    get_connection_pool,
    require_ai_internal_token,
)
from ..agents.baseball_agent import BaseballStatisticsAgent
from ..core.ratelimit import (
    rate_limit_chat_dependency,
    rate_limit_chat_voice_dependency,
)
from ..core.fingerprint import build_response_fingerprint
from ..core.answer_provenance import fill_db_answer_sources
from ..core.cache_provenance import (
    build_cache_provenance,
)
from ..core.chat_queue import ChatQueueFull, ChatQueueReservation, get_chat_queue
from ..core.chat_cache_key import (
    CHAT_CACHE_SCHEMA_VERSION,
    build_chat_cache_key,
    has_temporal_keyword,
)
from ..core.chat_cache import (
    get_cached_response,
    save_to_cache,
    get_stats,
    delete_by_intent,
    delete_by_key,
)
from ..core.chat_cost_metrics import (
    record_chat_token_estimate,
)
from ..core.rag import (
    _build_manual_baseball_data_required_result,
    _build_static_kbo_faq_result,
)
from ..tools.operator_data_query import (
    get_operator_data_query_domain,
    is_operator_data_query,
    try_build_operator_fast_path_result,
)
from ..observability.metrics import AI_RESPONSE_CACHE_BY_INTENT
from ..streaming.versioned_sse import (
    negotiate_event_version,
    versioned_event_source,
)


def _record_cache_by_intent(intent: str, result: str) -> None:
    try:
        AI_RESPONSE_CACHE_BY_INTENT.labels(
            intent=intent or "unknown", result=result
        ).inc()
    except Exception:  # noqa: BLE001
        pass


logger = logging.getLogger(__name__)
_background_tasks: set[asyncio.Task[Any]] = set()


def _on_background_task_done(task: asyncio.Task[Any], label: str) -> None:
    _background_tasks.discard(task)
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.warning(
            "[ChatStream] background task failed label=%s error_type=%s",
            label,
            type(exc).__name__,
        )


def _schedule_background_task(
    coro: Coroutine[Any, Any, Any],
    *,
    label: str,
) -> asyncio.Task[Any]:
    task = asyncio.create_task(coro)
    _background_tasks.add(task)
    task.add_done_callback(lambda done: _on_background_task_done(done, label))
    return task


# BEGA_EXPLICIT_ENV_ONLY 이면 .env 를 프로세스 환경에 주입하지 않는다(OCI_DB_URL 등이 새어 들어온다).
if not explicit_env_only_enabled():
    load_dotenv()
router = APIRouter(prefix="/ai/chat", tags=["chat"])


from .chat_stream_media import (  # noqa: F401 - re-exported
    MAX_VOICE_FILE_BYTES,
    ALLOWED_VOICE_CONTENT_TYPES,
    ChatPayload,
    _validate_chat_question,
    _normalize_content_type,
    _read_upload_with_limit,
)
from .chat_stream_cache import (  # noqa: F401 - re-exported
    _is_semantic_cache_shadow_enabled,
    _semantic_cache_rollout_percent,
    _semantic_cache_rollout_selected,
    _is_semantic_cache_lookup_enabled,
    _is_semantic_cache_serving_enabled,
    async_delete_cache_key as _delegate_delete_cache_key,
    async_delete_semantic_cache_key as _delegate_delete_semantic_cache_key,
    async_update_hit_count as _delegate_update_hit_count,
    async_update_semantic_hit_count as _delegate_update_semantic_hit_count,
    get_semantic_cache_hit as _delegate_get_semantic_cache_hit,
    prepare_semantic_cache_hit_for_response as _delegate_prepare_semantic_cache_hit_for_response,
    save_chat_response_caches as _delegate_save_chat_response_caches,
)
from .chat_stream_responses import (  # noqa: F401 - re-exported
    _build_cached_completion_payload,
    _clone_perf_payload,
    _fill_stream_result_answer_sources,
    _finalize_stream_perf_payload,
    _log_cancelled_stream,
    _public_chat_error,
    _temporary_generation_error_event,
    build_cached_sse_response as _delegate_build_cached_sse_response,
    build_static_sse_response as _delegate_build_static_sse_response,
)

from .chat_stream_text import (  # noqa: F401 - re-exported
    MAX_HISTORY_MESSAGES,
    MAX_CHAT_QUESTION_LENGTH,
    MAX_CHAT_HISTORY_ENTRY_LENGTH,
    MAX_CHAT_REQUEST_BYTES,
    _normalize_cache_guard_text,
    _decode_history_payload,
    _validate_chat_payload,
    _validate_chat_filters,
    _chat_filter_openapi_extra,
    _chat_filter_openapi_responses,
    _validate_chat_filters_before_agent,
    _render_answer,
    _build_completion_fallback_answer,
    _remaining_timeout_seconds,
    _format_chatbot_table_row,
    _extract_particle_target,
    _get_last_char,
    _has_batchim,
    _select_topic_particle,
    _select_subject_particle,
    _select_direction_particle,
    _postprocess_chatbot_answer_text,
    _normalize_chatbot_answer_text,
    _ensure_quality_answer_text,
)

from .chat_stream_semantic_guard import (  # noqa: F401 - re-exported
    _NON_CACHEABLE_RESPONSE_MARKERS,
    _is_non_cacheable_response,
    _get_team_resolver,
    _coerce_filters_dict,
    _extract_semantic_guard_years,
    _extract_semantic_guard_game_types,
    _extract_semantic_guard_teams,
    _extract_semantic_guard_players,
    _extract_semantic_guard_source_tier,
    _build_semantic_guard_signature,
    _semantic_guard_dimension_matches,
    _semantic_cache_quality_gate,
    _safe_serialize,
    _result_model_name,
)

from .chat_stream_pipeline import (  # noqa: F401 - re-exported
    StreamPipelineDeps,
    _close_live_stream_iterator,
    chat_event_generator as _delegate_chat_event_generator,
    chat_live_event_generator as _delegate_chat_live_event_generator,
    chat_live_event_generator_body as _delegate_chat_live_event_generator_body,
)


async def _build_static_chat_result(question: str) -> Optional[Dict[str, Any]]:
    settings = get_settings()
    if settings.operator_data_fast_path_enabled and is_operator_data_query(question):
        domain = get_operator_data_query_domain(question)
        if domain is None:
            return _build_manual_baseball_data_required_result(question)
        try:
            pool = (
                get_baseball_connection_pool()
                if domain == "baseball"
                else get_connection_pool()
            )
            async with pool.connection() as conn:
                result = await try_build_operator_fast_path_result(
                    conn, question, domain=domain
                )
            if result is not None:
                payload = dict(result)
                payload["answer"] = _ensure_quality_answer_text(
                    str(payload.get("answer") or "")
                )
                payload["cached"] = False
                payload["model_usage"] = []
                payload["model_usage_complete"] = True
                payload["fallback_triggered"] = bool(
                    payload.get("fallback_triggered", False)
                )
                payload["fallback_answer_used"] = bool(
                    payload.get("fallback_answer_used", False)
                )
                return payload
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[ChatStatic] operator data fast-path skipped (error_type=%s)",
                type(exc).__name__,
            )

        return _build_manual_baseball_data_required_result(question)

    result = _build_static_kbo_faq_result(question)
    if result is None:
        return None
    payload = dict(result)
    payload["answer"] = _ensure_quality_answer_text(str(payload.get("answer") or ""))
    payload["cached"] = False
    payload["model_usage"] = []
    payload["model_usage_complete"] = True
    payload["fallback_triggered"] = bool(payload.get("fallback_triggered", False))
    payload["fallback_answer_used"] = bool(payload.get("fallback_answer_used", False))
    return payload


async def _make_static_sse_response(
    result: Dict[str, Any], style: str, event_version: int = 1
) -> EventSourceResponse:
    return await _delegate_build_static_sse_response(
        result,
        style,
        event_version=event_version,
        get_settings_fn=get_settings,
        render_answer_fn=_render_answer,
        fingerprint_fn=build_response_fingerprint,
    )


async def _async_update_hit_count(cache_key: str) -> None:
    """백그라운드에서 hit_count를 업데이트합니다 (응답 지연 없음)."""
    await _delegate_update_hit_count(cache_key, get_pool=get_connection_pool)


async def _async_delete_cache_key(cache_key: str) -> None:
    """백그라운드에서 stale 캐시를 삭제합니다."""
    await _delegate_delete_cache_key(
        cache_key, get_pool=get_connection_pool, delete_fn=delete_by_key
    )


async def _async_delete_semantic_cache_key(cache_key: str) -> None:
    """백그라운드에서 stale semantic cache를 삭제합니다."""
    await _delegate_delete_semantic_cache_key(cache_key, get_pool=get_connection_pool)


async def _async_update_semantic_hit_count(cache_key: str) -> None:
    """백그라운드에서 semantic cache hit_count를 업데이트합니다."""
    await _delegate_update_semantic_hit_count(cache_key, get_pool=get_connection_pool)


async def _get_semantic_cache_hit(
    question: str,
    filters: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    return await _delegate_get_semantic_cache_hit(
        question,
        filters,
        get_settings_fn=get_settings,
        get_pool=get_connection_pool,
    )


async def _prepare_semantic_cache_hit_for_response(
    *,
    route: str,
    question: str,
    filters: Optional[Dict[str, Any]],
    cache_key: str,
    history: Optional[List[Dict[str, str]]],
) -> Optional[tuple[Dict[str, Any], str]]:
    return await _delegate_prepare_semantic_cache_hit_for_response(
        route=route,
        question=question,
        filters=filters,
        cache_key=cache_key,
        history=history,
        get_settings_fn=get_settings,
        get_pool=get_connection_pool,
        get_semantic_hit_fn=_get_semantic_cache_hit,
        record_cache_by_intent_fn=_record_cache_by_intent,
        record_token_estimate_fn=record_chat_token_estimate,
        on_delete_semantic_key=_async_delete_semantic_cache_key,
        on_update_semantic_hit=_async_update_semantic_hit_count,
    )


async def _save_chat_response_caches(
    *,
    cache_key: str,
    question: str,
    filters: Optional[Dict[str, Any]],
    intent: Optional[str],
    source_tier: Optional[str],
    response_text: str,
    model_name: Optional[str],
    provenance: Optional[Dict[str, Any]] = None,
) -> None:
    await _delegate_save_chat_response_caches(
        cache_key=cache_key,
        question=question,
        filters=filters,
        intent=intent,
        source_tier=source_tier,
        response_text=response_text,
        model_name=model_name,
        provenance=provenance,
        get_settings_fn=get_settings,
        get_pool=get_connection_pool,
        save_to_cache_fn=save_to_cache,
    )


def _make_cached_sse_response(
    cached: dict,
    style: str,
    cache_key: str,
    *,
    event_version: int = 1,
    semantic_cached: bool = False,
) -> EventSourceResponse:
    return _delegate_build_cached_sse_response(
        cached,
        style,
        cache_key,
        event_version=event_version,
        semantic_cached=semantic_cached,
        get_settings_fn=get_settings,
    )


async def _request_is_disconnected(request: Optional[Request]) -> bool:
    if request is None:
        return False

    try:
        return await request.is_disconnected()
    except RuntimeError:
        return False


def _build_stream_pipeline_deps() -> StreamPipelineDeps:
    return StreamPipelineDeps(
        get_settings_fn=get_settings,
        request_is_disconnected_fn=_request_is_disconnected,
        render_answer_fn=_render_answer,
        build_fingerprint_fn=build_response_fingerprint,
        save_response_caches_fn=_save_chat_response_caches,
        record_cache_by_intent_fn=_record_cache_by_intent,
        record_token_estimate_fn=record_chat_token_estimate,
        log_cancelled_stream_fn=_log_cancelled_stream,
        finalize_perf_payload_fn=_finalize_stream_perf_payload,
        public_chat_error_fn=_public_chat_error,
        temporary_error_event_fn=_temporary_generation_error_event,
        fill_answer_sources_fn=_fill_stream_result_answer_sources,
    )


async def _chat_event_generator(
    *,
    request: Optional[Request],
    question: str,
    filters: Optional[Dict[str, Any]],
    style: str,
    result: Optional[Dict[str, Any]],
    error_payload: Optional[Dict[str, Any]],
    cache_key: Optional[str],
) -> AsyncGenerator[Dict[str, str], None]:
    """Build the SSE event stream while respecting downstream disconnects."""
    async with aclosing(
        _delegate_chat_event_generator(
            request=request,
            question=question,
            filters=filters,
            style=style,
            result=result,
            error_payload=error_payload,
            cache_key=cache_key,
            deps=_build_stream_pipeline_deps(),
        )
    ) as events:
        async for event in events:
            yield event


async def _chat_live_event_generator(
    *,
    request: Optional[Request],
    question: str,
    filters: Optional[Dict[str, Any]],
    style: str,
    cache_key: Optional[str],
    stream,
) -> AsyncGenerator[Dict[str, str], None]:
    async with aclosing(
        _delegate_chat_live_event_generator(
            request=request,
            question=question,
            filters=filters,
            style=style,
            cache_key=cache_key,
            stream=stream,
            deps=_build_stream_pipeline_deps(),
        )
    ) as events:
        async for event in events:
            yield event


async def _chat_live_event_generator_body(
    *,
    request: Optional[Request],
    question: str,
    filters: Optional[Dict[str, Any]],
    style: str,
    cache_key: Optional[str],
    stream,
) -> AsyncGenerator[Dict[str, str], None]:
    async with aclosing(
        _delegate_chat_live_event_generator_body(
            request=request,
            question=question,
            filters=filters,
            style=style,
            cache_key=cache_key,
            stream=stream,
            deps=_build_stream_pipeline_deps(),
        )
    ) as events:
        async for event in events:
            yield event


async def _stream_response(
    request: Request,
    question: str,
    *,
    filters: Optional[Dict[str, Any]],
    style: str,
    history: Optional[List[Dict[str, str]]],
    agent: BaseballStatisticsAgent,
    pipeline: Any = None,
    cache_key: Optional[str] = None,
    event_version: int = 1,
):
    """질문에 대한 답변을 생성하고 SSE 스트림으로 반환하는 핵심 로직입니다.

    cache_key가 전달된 경우, 스트리밍 완료 후 응답 텍스트를 DB 캐시에 저장합니다.
    캐싱 조건(history-free & 실시간 키워드 없음)은 호출자(chat_stream_post)에서 판단합니다.
    """
    del pipeline

    if not question.strip():
        raise HTTPException(status_code=400, detail="질문을 입력해주세요.")

    settings = get_settings()
    return versioned_event_source(
        _chat_stream_event_generator(
            request=request,
            question=question,
            filters=filters,
            style=style,
            history=history,
            agent=agent,
            cache_key=cache_key,
        ),
        endpoint="chat",
        version=event_version,
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # Nginx 등 프록시에서 버퍼링 방지
        },
        ping=max(1, int(settings.chat_sse_ping_seconds)),
    )


async def _chat_stream_event_generator(
    *,
    request: Request,
    question: str,
    filters: Optional[Dict[str, Any]],
    style: str,
    history: Optional[List[Dict[str, str]]],
    agent: BaseballStatisticsAgent,
    cache_key: Optional[str],
) -> AsyncGenerator[Dict[str, str], None]:
    context_messages = history if history else [{"role": "user", "content": question}]
    agent_context = {
        "filters": filters,
        "history": history,
        "messages": context_messages,
        "request_mode": "stream",
        "persona": "chat",
    }

    if hasattr(agent, "process_query_stream"):
        try:
            live_stream = agent.process_query_stream(question, context=agent_context)
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "chat_stream live stream initialization failed (error_type=%s)",
                type(exc).__name__,
            )
            live_stream = None
        else:
            async for event in _chat_live_event_generator(
                request=request,
                question=question,
                filters=filters,
                style=style,
                cache_key=cache_key,
                stream=live_stream,
            ):
                yield event
            return

    result: Optional[Dict[str, Any]] = None
    error_payload: Optional[Dict[str, Any]] = None
    try:
        result = await agent.process_query(
            question,
            context=agent_context,
        )
    except asyncio.CancelledError:
        _log_cancelled_stream("before-response-start")
        raise
    except Exception as exc:  # noqa: BLE001
        logger.error(
            "chat_stream request processing failed (error_type=%s)",
            type(exc).__name__,
        )
        error_payload = {
            "message": "temporary_issue",
            "detail": "지금은 응답 템포가 잠깐 흔들리고 있어요. 같은 질문을 다시 보내주세요.",
        }

    async for event in _chat_event_generator(
        request=request,
        question=question,
        filters=filters,
        style=style,
        result=result,
        error_payload=error_payload,
        cache_key=cache_key,
    ):
        yield event


async def _finish_chat_reservation(reservation: ChatQueueReservation) -> None:
    if reservation.admitted:
        await reservation.release()
    else:
        await reservation.cancel()


async def _reserve_fast_path_chat_capacity(settings) -> ChatQueueReservation | None:
    """Apply the shared stream RPM budget to static and cached responses.

    Fast paths fail with 429 instead of occupying a queue position while
    holding a response that is already ready to send.
    """
    if not bool(getattr(settings, "chat_queue_enabled", True)):
        return None

    try:
        reservation = await get_chat_queue(settings).reserve()
    except ChatQueueFull as exc:
        raise HTTPException(
            status_code=429,
            detail="요청이 많아 잠시 후 다시 시도해주세요.",
            headers={"Retry-After": str(exc.retry_after_seconds)},
        ) from exc

    if not reservation.admitted:
        status = reservation.status()
        if not reservation.admitted:
            await reservation.cancel()
            raise HTTPException(
                status_code=429,
                detail="요청이 많아 잠시 후 다시 시도해주세요.",
                headers={"Retry-After": str(max(1, status.estimated_wait_time))},
            )

    return reservation


def _attach_fast_path_reservation(
    response: Any,
    reservation: ChatQueueReservation | None,
) -> Any:
    if reservation is not None:
        body_iterator = getattr(response, "body_iterator", None)
        if body_iterator is not None:

            async def cleanup_body_iterator() -> AsyncGenerator[Any, None]:
                try:
                    async for chunk in body_iterator:
                        yield chunk
                finally:
                    await _finish_chat_reservation(reservation)

            response.body_iterator = cleanup_body_iterator()
        response.background = BackgroundTask(_finish_chat_reservation, reservation)
    return response


async def _queued_chat_stream_event_generator(
    *,
    request: Request,
    question: str,
    filters: Optional[Dict[str, Any]],
    style: str,
    history: Optional[List[Dict[str, str]]],
    agent: BaseballStatisticsAgent,
    cache_key: Optional[str],
    reservation: ChatQueueReservation,
) -> AsyncGenerator[Dict[str, str], None]:
    async def is_disconnected() -> bool:
        return await _request_is_disconnected(request)

    try:
        if not reservation.admitted:
            statuses = reservation.iter_statuses(disconnect_checker=is_disconnected)
            try:
                async for status in statuses:
                    yield {
                        "event": "queue",
                        "data": json.dumps(status.to_payload(), ensure_ascii=False),
                    }
                    if status.state == "processing":
                        break
            finally:
                await statuses.aclose()

        if not reservation.admitted:
            return

        async for event in _chat_stream_event_generator(
            request=request,
            question=question,
            filters=filters,
            style=style,
            history=history,
            agent=agent,
            cache_key=cache_key,
        ):
            yield event
    finally:
        await _finish_chat_reservation(reservation)


def _make_queued_stream_response(
    *,
    request: Request,
    question: str,
    filters: Optional[Dict[str, Any]],
    style: str,
    history: Optional[List[Dict[str, str]]],
    agent: BaseballStatisticsAgent,
    cache_key: Optional[str],
    reservation: ChatQueueReservation,
    event_version: int = 1,
) -> EventSourceResponse:
    settings = get_settings()
    response = versioned_event_source(
        _queued_chat_stream_event_generator(
            request=request,
            question=question,
            filters=filters,
            style=style,
            history=history,
            agent=agent,
            cache_key=cache_key,
            reservation=reservation,
        ),
        endpoint="chat",
        version=event_version,
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
        ping=max(1, int(settings.chat_sse_ping_seconds)),
    )
    response.background = BackgroundTask(_finish_chat_reservation, reservation)
    return response


async def _get_chat_agent(
    request: Request,
) -> AsyncGenerator[Optional[BaseballStatisticsAgent], None]:
    """Skip agent/database setup only for validated, local static FAQ answers."""
    if request.method == "GET":
        question = _validate_chat_question(request.query_params.get("q", ""))
    else:
        try:
            payload = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            payload = None
        question = (
            _validate_chat_question(payload.get("question", ""))
            if isinstance(payload, dict)
            else None
        )

    if question is not None:
        static_result = _build_static_kbo_faq_result(question)
        if (
            not is_operator_data_query(question)
            and static_result is not None
            and static_result.get("intent") != "manual_data_request"
            and static_result.get("strategy") != "manual_baseball_data_required"
        ):
            yield None
            return

    async with asynccontextmanager(ai_deps.get_db_connection)() as conn:
        async with asynccontextmanager(
            ai_deps.get_baseball_db_connection
        )() as baseball_conn:
            async with asynccontextmanager(get_agent)(conn, baseball_conn) as agent:
                yield agent


@router.post(
    "/completion",
    responses=_chat_filter_openapi_responses(),
    openapi_extra=_chat_filter_openapi_extra(),
)
async def chat_completion(
    payload: Dict[str, Any] = Body(...),
    __: None = Depends(rate_limit_chat_dependency),  # 요청 빈도 제한 적용
    _: None = Depends(require_ai_internal_token),
    __filters: None = Depends(_validate_chat_filters_before_agent),
    agent: Optional[BaseballStatisticsAgent] = Depends(_get_chat_agent),
):
    """단일 JSON 응답으로 전체 채팅 답변을 반환하는 엔드포인트입니다."""
    _validate_chat_payload(payload)
    filters = _validate_chat_filters(payload)
    question = _validate_chat_question(payload.get("question", ""))

    history = _decode_history_payload(payload.get("history"))
    cache_bypass = bool(payload.get("cache_bypass"))

    static_result = await _build_static_chat_result(question)
    if static_result is not None:
        logger.info("[ChatStatic] completion fast-path")
        return JSONResponse(_safe_serialize(fill_db_answer_sources(static_result)))
    assert agent is not None, "non-static chat requests require an agent"

    cacheable = (
        not cache_bypass and (history is None) and (not has_temporal_keyword(question))
    )
    cache_key: Optional[str] = None

    if cacheable:
        cache_key, _ = build_chat_cache_key(
            question=question,
            filters=filters,
            schema_version=CHAT_CACHE_SCHEMA_VERSION,
        )
        pool = get_connection_pool()
        async with pool.connection() as conn:
            cached = await get_cached_response(conn, cache_key)

        if cached:
            cached_text = cached.get("response_text", "")
            if _is_non_cacheable_response(cached_text):
                logger.info(
                    "[ChatCache] BYPASS stale key=%s... reason=non_cacheable_response",
                    cache_key[:8],
                )
                _schedule_background_task(
                    _async_delete_cache_key(cache_key), label="cache_delete"
                )
            else:
                logger.info(
                    "[ChatCache] HIT key=%s... hit_count=%d",
                    cache_key[:8],
                    cached["hit_count"],
                )
                _record_cache_by_intent(cached.get("intent", "unknown"), "hit")
                _schedule_background_task(
                    _async_update_hit_count(cache_key), label="cache_hit_count"
                )
                record_chat_token_estimate(
                    get_settings(),
                    route="completion",
                    cache_state="exact_cache_hit_saved",
                    question=question,
                    answer=cached_text,
                    history=history,
                    planner_mode=str(cached.get("planner_mode") or "unknown"),
                )
                return JSONResponse(
                    _build_cached_completion_payload(
                        cached,
                        cache_key=cache_key,
                        semantic_cached=False,
                    )
                )
        semantic_hit = await _prepare_semantic_cache_hit_for_response(
            route="completion",
            question=question,
            filters=filters,
            cache_key=cache_key,
            history=history,
        )
        if semantic_hit:
            semantic_cached, semantic_key = semantic_hit
            return JSONResponse(
                _build_cached_completion_payload(
                    semantic_cached,
                    cache_key=semantic_key,
                    semantic_cached=True,
                )
            )

    settings = get_settings()
    completion_timeout_seconds = max(
        0.0, float(settings.chat_completion_timeout_seconds)
    )
    timeout_deadline: Optional[float] = None
    if completion_timeout_seconds > 0:
        timeout_deadline = (
            asyncio.get_running_loop().time() + completion_timeout_seconds
        )

    try:
        context_messages = (
            history if history else [{"role": "user", "content": question}]
        )
        context = {
            "filters": filters,
            "history": history,
            "messages": context_messages,
            "request_mode": "completion",
            "persona": "chat",
        }
        if completion_timeout_seconds > 0:
            result = await asyncio.wait_for(
                agent.process_query(question, context=context),
                timeout=completion_timeout_seconds,
            )
        else:
            result = await agent.process_query(question, context=context)
    except asyncio.TimeoutError as exc:
        logger.warning(
            "chat_completion timeout before answer stream: timeout=%.1fs",
            completion_timeout_seconds,
        )
        raise HTTPException(
            status_code=504,
            detail="답변 생성 시간이 초과되었습니다. 잠시 후 다시 시도해주세요.",
        ) from exc

    # If the answer is an async generator, consume it for non-streaming response.
    import inspect

    answer_obj = result.get("answer")
    model_usage_complete = True
    if inspect.isasyncgen(answer_obj) or hasattr(answer_obj, "__aiter__"):
        model_usage_complete = False
        full_answer_chunks: List[str] = []
        public_error: Optional[str] = None
        try:
            if completion_timeout_seconds > 0:
                remaining_timeout = _remaining_timeout_seconds(timeout_deadline)
                if remaining_timeout is not None and remaining_timeout <= 0:
                    raise TimeoutError
                async with asyncio.timeout(remaining_timeout):
                    async for chunk in answer_obj:
                        if chunk:
                            full_answer_chunks.append(chunk)
            else:
                async for chunk in answer_obj:
                    if chunk:
                        full_answer_chunks.append(chunk)
            result["answer"] = "".join(full_answer_chunks)
            model_usage_complete = True
        except TimeoutError as exc:
            logger.warning(
                "chat_completion timeout while consuming stream: timeout=%.1fs",
                completion_timeout_seconds,
            )
            raise HTTPException(
                status_code=504,
                detail="답변 생성 시간이 초과되었습니다. 잠시 후 다시 시도해주세요.",
            ) from exc
        except Exception as exc:
            logger.error(
                "Error consuming generator (error_type=%s)",
                type(exc).__name__,
            )
            public_error = "temporary_generation_issue"
            if full_answer_chunks:
                result["answer"] = "".join(full_answer_chunks)
            else:
                result["answer"] = _build_completion_fallback_answer(
                    "temporary_generation_issue"
                )
        if public_error:
            result["error"] = public_error
            result["verified"] = False

    if isinstance(result.get("answer"), str):
        result["answer"] = _ensure_quality_answer_text(result["answer"])

    if isinstance(result, dict):
        result = fill_db_answer_sources(result)

    # 정상 응답은 completion 경로에서도 캐시에 저장합니다.
    if isinstance(result, dict):
        full_response_text = str(result.get("answer", "") or "")
        result_error = result.get("error")
        intent = result.get("intent")
        if (
            cache_key
            and full_response_text
            and not result_error
            and not _is_non_cacheable_response(full_response_text)
        ):
            settings = get_settings()
            model_name = (
                getattr(settings, "coach_openrouter_model", None)
                or getattr(settings, "openrouter_model", None)
                or getattr(settings, "gemini_model", None)
                or "unknown"
            )
            try:
                await _save_chat_response_caches(
                    cache_key=cache_key,
                    question=question,
                    filters=filters,
                    intent=intent,
                    source_tier=result.get("source_tier"),
                    response_text=full_response_text,
                    model_name=model_name,
                    provenance=build_cache_provenance(
                        result, build_response_fingerprint(get_settings(), result)
                    ),
                )
                logger.info(
                    "[ChatCache] SAVED key=%s... intent=%s (completion)",
                    cache_key[:8],
                    intent,
                )
                _record_cache_by_intent(intent, "miss")
            except Exception as exc:
                logger.warning(
                    "[ChatCache] completion save failed (error_type=%s)",
                    type(exc).__name__,
                )
        if full_response_text and not result_error:
            record_chat_token_estimate(
                settings,
                route="completion",
                cache_state="generated",
                question=question,
                answer=full_response_text,
                history=history,
                planner_mode=str(result.get("planner_mode") or "unknown"),
                model_name=_result_model_name(result),
            )

    if isinstance(result, dict):
        result.setdefault("model_usage", [])
        result["model_usage_complete"] = model_usage_complete
        payload_serialized = _safe_serialize(result)
        if isinstance(payload_serialized, dict):
            answer_text = payload_serialized.get("answer")
            if isinstance(answer_text, str):
                payload_serialized["answer"] = _ensure_quality_answer_text(answer_text)
            payload_serialized.setdefault("cached", False)
            if payload_serialized.get("error"):
                public_error = _public_chat_error(payload_serialized.get("error"))
                logger.warning(
                    "chat_completion user_error_hidden error=%s",
                    public_error,
                )
                payload_serialized["error"] = public_error
        return JSONResponse(payload_serialized)
    else:
        # result가 객체라면 dict로 변환
        answer_text = getattr(result, "answer", str(result))
        if not isinstance(answer_text, str):
            answer_text = str(answer_text)
        answer_text = _ensure_quality_answer_text(answer_text)
        return JSONResponse(
            _safe_serialize(
                {
                    "answer": answer_text,
                    "citations": getattr(result, "citations", []),
                    "intent": getattr(result, "intent", "unknown"),
                    "cached": False,
                    "perf": {
                        "total_ms": 0.0,
                        "analysis_ms": 0.0,
                        "tool_ms": 0.0,
                        "answer_ms": 0.0,
                        "first_token_ms": None,
                        "tool_count": 0,
                        "model": "unknown",
                    },
                }
            )
        )


@router.post(
    "/stream",
    responses=_chat_filter_openapi_responses(),
    openapi_extra=_chat_filter_openapi_extra(),
)
async def chat_stream_post(
    payload: Dict[str, Any] = Body(...),
    style: str = Query("markdown", pattern="^(markdown|json|compact)$"),
    event_version_header: str | None = Header(
        default=None,
        alias="X-AI-Event-Version",
    ),
    __: None = Depends(rate_limit_chat_dependency),
    _: None = Depends(require_ai_internal_token),
    __filters: None = Depends(_validate_chat_filters_before_agent),
    agent: Optional[BaseballStatisticsAgent] = Depends(_get_chat_agent),
    request: Request = None,
):
    """POST 요청을 통해 질문을 받고, 답변을 SSE 스트림으로 반환합니다."""
    _validate_chat_payload(payload)
    filters = _validate_chat_filters(payload)
    event_version = negotiate_event_version(
        event_version_header,
        endpoint="chat",
    )
    question = _validate_chat_question(payload.get("question", ""))
    history = _decode_history_payload(payload.get("history"))
    cache_bypass = bool(payload.get("cache_bypass"))

    # payload에 style이 지정된 경우, 쿼리 파라미터보다 우선 적용합니다.
    style_override = payload.get("style")
    if isinstance(style_override, str) and style_override in {
        "markdown",
        "json",
        "compact",
    }:
        style = style_override

    typed_payload = ChatStreamRequest.model_validate(
        {
            "question": question,
            "filters": filters,
            "history": history,
            "cache_bypass": bool(payload.get("cache_bypass")),
            "style": style,
        }
    )
    filters = typed_payload.filters

    static_result = await _build_static_chat_result(question)
    if static_result is not None:
        logger.info("[ChatStatic] stream fast-path")
        reservation = await _reserve_fast_path_chat_capacity(get_settings())
        try:
            response = await _make_static_sse_response(
                static_result,
                style,
                event_version,
            )
        except BaseException:
            if reservation is not None:
                await _finish_chat_reservation(reservation)
            raise
        return _attach_fast_path_reservation(response, reservation)
    assert agent is not None, "non-static chat requests require an agent"

    # 캐시 적용 조건: history-free 쿼리이고 실시간 키워드 없음
    # history가 있으면 대화 맥락이 있으므로 캐싱 불가
    # 실시간 키워드("오늘", "지금" 등)가 있으면 최신성이 중요하므로 캐싱 불가
    cacheable = (
        not cache_bypass and (history is None) and (not has_temporal_keyword(question))
    )
    cache_key: Optional[str] = None

    if cacheable:
        cache_key, _ = build_chat_cache_key(
            question=question,
            filters=filters,
            schema_version=CHAT_CACHE_SCHEMA_VERSION,
        )
        pool = get_connection_pool()
        async with pool.connection() as conn:
            cached = await get_cached_response(conn, cache_key)

        if cached:
            cached_text = cached.get("response_text", "")
            if _is_non_cacheable_response(cached_text):
                logger.info(
                    "[ChatCache] BYPASS stale key=%s... reason=non_cacheable_response",
                    cache_key[:8],
                )
                _schedule_background_task(
                    _async_delete_cache_key(cache_key), label="cache_delete"
                )
            else:
                logger.info(
                    "[ChatCache] HIT key=%s... hit_count=%d",
                    cache_key[:8],
                    cached["hit_count"],
                )
                _record_cache_by_intent(cached.get("intent", "unknown"), "hit")
                # hit_count는 background에서 업데이트 (응답 지연 없음)
                _schedule_background_task(
                    _async_update_hit_count(cache_key), label="cache_hit_count"
                )
                record_chat_token_estimate(
                    get_settings(),
                    route="stream",
                    cache_state="exact_cache_hit_saved",
                    question=question,
                    answer=cached_text,
                    history=history,
                    planner_mode=str(cached.get("planner_mode") or "unknown"),
                )
                reservation = await _reserve_fast_path_chat_capacity(get_settings())
                try:
                    response = _make_cached_sse_response(
                        cached,
                        style,
                        cache_key,
                        event_version=event_version,
                    )
                except BaseException:
                    if reservation is not None:
                        await _finish_chat_reservation(reservation)
                    raise
                return _attach_fast_path_reservation(response, reservation)
        semantic_hit = await _prepare_semantic_cache_hit_for_response(
            route="stream",
            question=question,
            filters=filters,
            cache_key=cache_key,
            history=history,
        )
        if semantic_hit:
            semantic_cached, semantic_key = semantic_hit
            reservation = await _reserve_fast_path_chat_capacity(get_settings())
            try:
                response = _make_cached_sse_response(
                    semantic_cached,
                    style,
                    semantic_key,
                    event_version=event_version,
                    semantic_cached=True,
                )
            except BaseException:
                if reservation is not None:
                    await _finish_chat_reservation(reservation)
                raise
            return _attach_fast_path_reservation(response, reservation)

    settings = get_settings()
    if bool(getattr(settings, "chat_queue_enabled", True)):
        queue = get_chat_queue(settings)
        try:
            reservation = await queue.reserve()
        except ChatQueueFull as exc:
            raise HTTPException(
                status_code=429,
                detail="요청이 많아 잠시 후 다시 시도해주세요.",
                headers={"Retry-After": str(exc.retry_after_seconds)},
            ) from exc

        return _make_queued_stream_response(
            request=request,
            question=question,
            filters=filters,
            style=style,
            history=history,
            agent=agent,
            cache_key=cache_key,
            reservation=reservation,
            event_version=event_version,
        )

    return await _stream_response(
        request,
        question,
        filters=filters,
        style=style,
        history=history,
        agent=agent,
        cache_key=cache_key,  # None이면 _stream_response 내에서 캐시 저장 건너뜀
        event_version=event_version,
    )


@router.get("/stream", deprecated=True)
async def chat_stream_get(
    q: str = Query("", description="질문 텍스트"),
    style: str = Query("markdown", pattern="^(markdown|json|compact)$"),
    __: None = Depends(rate_limit_chat_dependency),
    _: None = Depends(require_ai_internal_token),
    agent: Optional[BaseballStatisticsAgent] = Depends(_get_chat_agent),
    request: Request = None,
):
    """GET 요청을 통해 질문을 받고, 답변을 SSE 스트림으로 반환합니다."""
    question = _validate_chat_question(q)
    history_param = None
    if request is not None:
        history_param = request.query_params.get("history")

    history = _decode_history_payload(history_param)

    # GET 엔드포인트: filters 없음, cache_key 없음 (캐싱 미적용)
    # GET은 브라우저 테스트/디버깅 용도이므로 캐싱 복잡도를 추가하지 않음
    static_result = await _build_static_chat_result(question)
    if static_result is not None:
        logger.info("[ChatStatic] legacy GET stream fast-path")
        return await _make_static_sse_response(static_result, style, event_version=1)

    assert agent is not None, "non-static chat requests require an agent"
    return await _stream_response(
        request,
        question,
        filters=None,
        style=style,
        history=history,
        agent=agent,
        cache_key=None,
        event_version=1,
    )


_whisper_client: openai.AsyncOpenAI | None = None


def _get_whisper_client() -> openai.AsyncOpenAI:
    api_key = os.getenv("OPENAI_API_KEY2") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=503, detail="OPENAI_API_KEY가 설정되지 않았습니다."
        )
    global _whisper_client
    if _whisper_client is None:
        _whisper_client = openai.AsyncOpenAI(api_key=api_key)
    return _whisper_client


@router.post("/voice")
async def transcribe_audio(
    file: UploadFile = File(...),
    __: None = Depends(rate_limit_chat_voice_dependency),
    _: None = Depends(require_ai_internal_token),
):
    logger.info(f"===== 음성 변환 시작 =====")
    logger.info(f"파일명: {file.filename}, 타입: {file.content_type}")

    try:
        contents, content_type = await _read_upload_with_limit(
            file,
            MAX_VOICE_FILE_BYTES,
            allowed_content_types=ALLOWED_VOICE_CONTENT_TYPES,
        )
        logger.info(f"정규화된 파일 타입: {content_type}")
        logger.info(f"파일 크기: {len(contents)} bytes")

        import io

        audio_file = io.BytesIO(contents)
        audio_file.name = "audio.webm"

        logger.info("OpenAI Whisper API 호출 중...")

        whisper_client = _get_whisper_client()
        # 비동기 호출로 변경
        response = await whisper_client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
            language="ko",
            prompt="야구, KBO, 직관, 경기, 선수, 팀에 대한 질문입니다.",
        )

        logger.info(f" 변환 성공! 텍스트 길이: {len(response.text)}")

        return {"text": response.text}

    except HTTPException as exc:
        status_code = exc.status_code
        logger.warning(
            "Voice transcription request rejected: status=%s",
            status_code,
        )
        raise
    except Exception as exc:
        logger.error("Voice transcription failed (error_type=%s)", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="서버 오류가 발생했습니다. 잠시 후 다시 시도해주세요.",
        )


# ─── 캐시 관리 API ────────────────────────────────────────────────────────────
# 내부 관리용 엔드포인트입니다.
# 기본값은 비활성화(404)이며, 활성화 시 X-Cache-Admin-Token 헤더 검증이 필요합니다.


async def _require_chat_cache_admin(
    x_cache_admin_token: str = Header(default="", alias="X-Cache-Admin-Token"),
) -> None:
    """캐시 관리 API 접근 제어 dependency."""
    settings = get_settings()

    if not settings.chat_cache_admin_enabled:
        raise HTTPException(status_code=404, detail="Not Found")

    expected_token = (settings.chat_cache_admin_token or "").strip()
    if not expected_token:
        logger.error("[ChatCache] Admin API is enabled but token is not configured")
        raise HTTPException(status_code=503, detail="Chat cache admin misconfigured")

    if not secrets.compare_digest(x_cache_admin_token, expected_token):
        raise HTTPException(status_code=401, detail="Unauthorized")


@router.get("/cache/stats")
async def chat_cache_stats(
    _: None = Depends(require_ai_internal_token),
    cache_admin: None = Depends(_require_chat_cache_admin),
):
    """캐시 현황 통계를 반환합니다."""
    pool = get_connection_pool()
    async with pool.connection() as conn:
        stats = await get_stats(conn)
    return {"stats": stats}


@router.delete("/cache")
async def flush_cache_by_intent(
    intent: str = Query(..., description="삭제할 intent"),
    _: None = Depends(require_ai_internal_token),
    cache_admin: None = Depends(_require_chat_cache_admin),
):
    """특정 intent의 캐시 항목을 모두 삭제합니다."""
    pool = get_connection_pool()
    async with pool.connection() as conn:
        deleted = await delete_by_intent(conn, intent)
    return {"deleted": deleted, "intent": intent}


@router.delete("/cache/{cache_key}")
async def invalidate_cache_entry(
    cache_key: str,
    _: None = Depends(require_ai_internal_token),
    cache_admin: None = Depends(_require_chat_cache_admin),
):
    """특정 캐시 키를 무효화합니다."""
    pool = get_connection_pool()
    async with pool.connection() as conn:
        deleted = await delete_by_key(conn, cache_key)
    return {"deleted": deleted, "cache_key": cache_key}
