"""채팅 스트림의 시맨틱 캐시 롤아웃 정책 및 캐시 저장·조회 오케스트레이션 헬퍼."""

from __future__ import annotations

from ..core.background_tasks import spawn_background_task
import hashlib
import logging
from typing import Any, Awaitable, Callable, Dict, List, Optional

from ..core.cache_provenance import is_cacheable_provenance
from ..core.chat_cache import (
    delete_by_key,
    save_to_cache,
    update_hit_count,
)
from ..core.chat_semantic_cache import (
    complete_semantic_shadow_observation,
    delete_semantic_by_key,
    get_semantic_cached_response,
    record_semantic_shadow_decision,
    record_semantic_shadow_observation,
    save_semantic_cache,
    update_semantic_hit_count,
)
from ..core.embeddings import async_embed_query
from .chat_stream_semantic_guard import (
    _is_non_cacheable_response,
    _semantic_cache_quality_gate,
)

logger = logging.getLogger("app.routers.chat_stream")


def _is_semantic_cache_shadow_enabled(settings: Any) -> bool:
    return bool(getattr(settings, "chat_semantic_cache_shadow_enabled", False))


def _semantic_cache_rollout_percent(settings: Any) -> int:
    try:
        return max(
            0,
            min(
                100, int(getattr(settings, "chat_semantic_cache_rollout_percent", 100))
            ),
        )
    except (TypeError, ValueError):
        return 0


def _semantic_cache_rollout_selected(cache_key: str, rollout_percent: int) -> bool:
    percent = max(0, min(100, int(rollout_percent)))
    if percent <= 0:
        return False
    if percent >= 100:
        return True
    digest = hashlib.sha256(str(cache_key).encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], byteorder="big") % 100
    return bucket < percent


def _is_semantic_cache_lookup_enabled(settings: Any) -> bool:
    if bool(getattr(settings, "chat_semantic_cache_kill_switch", False)):
        return False
    if _is_semantic_cache_shadow_enabled(settings):
        return True
    return bool(getattr(settings, "chat_semantic_cache_enabled", False)) and (
        _semantic_cache_rollout_percent(settings) > 0
    )


def _is_semantic_cache_serving_enabled(settings: Any) -> bool:
    return (
        bool(getattr(settings, "chat_semantic_cache_enabled", False))
        and not _is_semantic_cache_shadow_enabled(settings)
        and not bool(getattr(settings, "chat_semantic_cache_kill_switch", False))
        and _semantic_cache_rollout_percent(settings) > 0
    )


async def async_update_hit_count(
    cache_key: str,
    *,
    get_pool: Callable[[], Any],
) -> None:
    """백그라운드에서 hit_count를 업데이트합니다 (응답 지연 없음)."""
    try:
        pool = get_pool()
        async with pool.connection() as conn:
            await update_hit_count(conn, cache_key)
    except Exception as exc:
        logger.warning(
            "[ChatCache] hit_count background update failed (error_type=%s)",
            type(exc).__name__,
        )


async def async_delete_cache_key(
    cache_key: str,
    *,
    get_pool: Callable[[], Any],
    delete_fn: Callable[[Any, str], Awaitable[Any]] = delete_by_key,
) -> None:
    """백그라운드에서 stale 캐시를 삭제합니다."""
    try:
        pool = get_pool()
        async with pool.connection() as conn:
            deleted = await delete_fn(conn, cache_key)
        if deleted:
            logger.info("[ChatCache] Deleted stale key=%s...", cache_key[:8])
    except Exception as exc:
        logger.warning(
            "[ChatCache] stale cache delete failed (error_type=%s)",
            type(exc).__name__,
        )


async def async_delete_semantic_cache_key(
    cache_key: str,
    *,
    get_pool: Callable[[], Any],
) -> None:
    """백그라운드에서 stale semantic cache를 삭제합니다."""
    try:
        pool = get_pool()
        async with pool.connection() as conn:
            deleted = await delete_semantic_by_key(conn, cache_key)
        if deleted:
            logger.info("[ChatSemanticCache] Deleted stale key=%s...", cache_key[:8])
    except Exception as exc:
        logger.warning(
            "[ChatSemanticCache] stale cache delete failed (error_type=%s)",
            type(exc).__name__,
        )


async def async_update_semantic_hit_count(
    cache_key: str,
    *,
    get_pool: Callable[[], Any],
) -> None:
    """백그라운드에서 semantic cache hit_count를 업데이트합니다."""
    try:
        pool = get_pool()
        async with pool.connection() as conn:
            await update_semantic_hit_count(conn, cache_key)
    except Exception as exc:
        logger.warning(
            "[ChatSemanticCache] hit_count background update failed (error_type=%s)",
            type(exc).__name__,
        )


async def get_semantic_cache_hit(
    question: str,
    filters: Optional[Dict[str, Any]],
    *,
    get_settings_fn: Callable[[], Any],
    get_pool: Callable[[], Any],
) -> Optional[Dict[str, Any]]:
    settings = get_settings_fn()
    if not _is_semantic_cache_lookup_enabled(settings):
        return None

    try:
        question_embedding = await async_embed_query(question, settings)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "[ChatSemanticCache] embedding lookup failed (error_type=%s)",
            type(exc).__name__,
        )
        return None

    if not question_embedding:
        return None

    pool = get_pool()
    async with pool.connection() as conn:
        return await get_semantic_cached_response(
            conn,
            question_embedding=question_embedding,
            filters_json=filters,
            settings=settings,
            threshold=float(
                getattr(settings, "chat_semantic_cache_min_similarity", 0.93)
            ),
            limit=int(getattr(settings, "chat_semantic_cache_candidate_limit", 3)),
        )


async def prepare_semantic_cache_hit_for_response(
    *,
    route: str,
    question: str,
    filters: Optional[Dict[str, Any]],
    cache_key: str,
    history: Optional[List[Dict[str, str]]],
    get_settings_fn: Callable[[], Any],
    get_pool: Callable[[], Any],
    get_semantic_hit_fn: Callable[
        [str, Optional[Dict[str, Any]]], Awaitable[Optional[Dict[str, Any]]]
    ],
    record_cache_by_intent_fn: Callable[[str, str], None],
    record_token_estimate_fn: Callable[..., Any],
    on_delete_semantic_key: Callable[[str], Awaitable[None]],
    on_update_semantic_hit: Callable[[str], Awaitable[None]],
) -> Optional[tuple[Dict[str, Any], str]]:
    settings = get_settings_fn()
    shadow_enabled = _is_semantic_cache_shadow_enabled(settings)
    serving_enabled = _is_semantic_cache_serving_enabled(settings)
    if serving_enabled and not _semantic_cache_rollout_selected(
        cache_key,
        _semantic_cache_rollout_percent(settings),
    ):
        logger.info(
            "[ChatSemanticCache] ROLLOUT_SKIP key=%s... percent=%d route=%s",
            cache_key[:8],
            _semantic_cache_rollout_percent(settings),
            route,
        )
        return None
    semantic_cached = await get_semantic_hit_fn(question, filters)

    if not semantic_cached:
        if shadow_enabled:
            record_semantic_shadow_decision(route=route, result="miss")
        return None

    semantic_text = semantic_cached.get("response_text", "")
    semantic_key = str(semantic_cached.get("cache_key") or cache_key)
    similarity = float(semantic_cached.get("similarity") or 0.0)

    if _is_non_cacheable_response(semantic_text):
        logger.info(
            "[ChatSemanticCache] BYPASS stale key=%s... reason=non_cacheable_response",
            semantic_key[:8],
        )
        if shadow_enabled:
            record_semantic_shadow_decision(route=route, result="stale")
        spawn_background_task(
            on_delete_semantic_key(semantic_key),
            label="delete_stale_semantic_cache",
            log=logger,
            prefix="[ChatSemanticCache]",
        )
        return None

    quality_ok, quality_reason = _semantic_cache_quality_gate(
        question=question,
        filters=filters,
        cached=semantic_cached,
    )
    if not quality_ok:
        logger.info(
            "[ChatSemanticCache] REJECT key=%s... reason=%s similarity=%.3f",
            semantic_key[:8],
            quality_reason,
            similarity,
        )
        if shadow_enabled:
            record_semantic_shadow_decision(route=route, result="quality_reject")
        return None

    if shadow_enabled:
        logger.info(
            "[ChatSemanticCache] SHADOW_HIT key=%s... similarity=%.3f route=%s",
            semantic_key[:8],
            similarity,
            route,
        )
        record_semantic_shadow_decision(route=route, result="hit")
        observation_recorded = False
        try:
            pool = get_pool()
            async with pool.connection() as conn:
                observation_recorded = await record_semantic_shadow_observation(
                    conn,
                    request_cache_key=cache_key,
                    candidate_cache_key=semantic_key,
                    route=route,
                    question_text=question,
                    filters_json=filters,
                    cached_answer=str(semantic_text),
                    similarity=similarity,
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[ChatSemanticCache] shadow observation connection failed (error_type=%s)",
                type(exc).__name__,
            )
        record_semantic_shadow_decision(
            route=route,
            result="sample_recorded" if observation_recorded else "sample_error",
        )
        record_token_estimate_fn(
            settings,
            route=route,
            cache_state="semantic_cache_shadow_hit_potential_saved",
            question=question,
            answer=str(semantic_text),
            history=history,
            planner_mode=str(semantic_cached.get("planner_mode") or "unknown"),
        )
        return None

    if not serving_enabled:
        return None

    logger.info(
        "[ChatSemanticCache] HIT key=%s... similarity=%.3f",
        semantic_key[:8],
        similarity,
    )
    record_cache_by_intent_fn(semantic_cached.get("intent", "unknown"), "hit")
    spawn_background_task(
        on_update_semantic_hit(semantic_key),
        label="update_semantic_cache_hit",
        log=logger,
        prefix="[ChatSemanticCache]",
    )
    record_token_estimate_fn(
        settings,
        route=route,
        cache_state="semantic_cache_hit_saved",
        question=question,
        answer=str(semantic_text),
        history=history,
        planner_mode=str(semantic_cached.get("planner_mode") or "unknown"),
    )
    return semantic_cached, semantic_key


async def save_chat_response_caches(
    *,
    cache_key: str,
    question: str,
    filters: Optional[Dict[str, Any]],
    intent: Optional[str],
    source_tier: Optional[str],
    response_text: str,
    model_name: Optional[str],
    provenance: Optional[Dict[str, Any]] = None,
    get_settings_fn: Callable[[], Any],
    get_pool: Callable[[], Any],
    save_to_cache_fn: Callable[..., Awaitable[Any]] = save_to_cache,
) -> None:
    if not is_cacheable_provenance(provenance):
        logger.info("[ChatCache] skip save: no cacheable provenance")
        return
    settings = get_settings_fn()
    pool = get_pool()
    async with pool.connection() as conn:
        await save_to_cache_fn(
            conn,
            cache_key=cache_key,
            question_text=question,
            filters_json=filters,
            intent=intent,
            response_text=response_text,
            model_name=model_name,
            provenance=provenance,
        )
        if _is_semantic_cache_shadow_enabled(settings):
            await complete_semantic_shadow_observation(
                conn,
                request_cache_key=cache_key,
                fresh_answer=response_text,
            )

    if not _is_semantic_cache_lookup_enabled(settings):
        return

    try:
        question_embedding = await async_embed_query(question, settings)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "[ChatSemanticCache] embedding save failed (error_type=%s)",
            type(exc).__name__,
        )
        return
    if not question_embedding:
        return

    async with pool.connection() as conn:
        await save_semantic_cache(
            conn,
            cache_key=cache_key,
            question_text=question,
            question_embedding=question_embedding,
            filters_json=filters,
            intent=intent,
            source_tier=source_tier,
            response_text=response_text,
            model_name=model_name,
            settings=settings,
            provenance=provenance,
        )
