"""RAG 파이프라인의 임베딩·검색·리랭킹 및 검색 이벤트 기록 단계를 분리한 모듈."""

from __future__ import annotations

import logging
from time import perf_counter
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence

from .exceptions import DBRetrievalError
from .prompts import HYDE_PROMPT

logger = logging.getLogger(__name__)

RetrievalState = Dict[str, Any]


def _new_retrieval_state() -> RetrievalState:
    return {
        "db_error": None,
        "embedding_error": None,
        "partial_errors": [],
        "error_type": None,
    }


def _record_retrieval_state_error(
    retrieval_state: Optional[RetrievalState],
    *,
    error_type: str,
    message: str,
) -> None:
    if retrieval_state is None:
        return
    retrieval_state["error_type"] = error_type
    if error_type == "db_unavailable":
        retrieval_state["db_error"] = message
    elif error_type == "embedding_failed":
        retrieval_state["embedding_error"] = message
    partial_errors = retrieval_state.setdefault("partial_errors", [])
    if isinstance(partial_errors, list):
        partial_errors.append({"error_type": error_type, "message": message})


def _observe_stage_duration(
    stage_duration_metric: Any,
    stage: str,
    started_at: float,
    perf_counter_fn: Callable[[], float] = perf_counter,
) -> None:
    if stage_duration_metric is None:
        return
    try:
        stage_duration_metric.labels(stage=stage).observe(
            perf_counter_fn() - started_at
        )
    except Exception:  # noqa: BLE001
        pass


# ── Embedding Stage ───────────────────────────────────────────────────────────


async def embed_query_for_retrieval(
    query: str,
    *,
    settings: Any,
    embed_query_fn: Callable[[str, Any], Awaitable[Any]],
    use_hyde: bool = False,
    generate_fn: Optional[Callable[[List[Dict[str, str]]], Awaitable[str]]] = None,
    retrieval_state: Optional[RetrievalState] = None,
    perf_counter_fn: Callable[[], float] = perf_counter,
    stage_duration_metric: Any = None,
    stage_logger: Optional[logging.Logger] = None,
) -> Optional[Any]:
    """쿼리(선택적 HyDE 변환 포함)를 임베딩 벡터로 변환하고 단계 메트릭·오류 상태를 기록합니다."""
    active_logger = stage_logger or logger
    search_query = query
    if use_hyde and generate_fn is not None:
        hyde_prompt = HYDE_PROMPT.format(question=query)
        hyde_messages = [{"role": "user", "content": hyde_prompt}]
        try:
            hypothetical_document = await generate_fn(hyde_messages)
            search_query = hypothetical_document
        except Exception:  # noqa: BLE001
            search_query = query

    embed_start = perf_counter_fn()
    try:
        embedding = await embed_query_fn(search_query, settings)
    except Exception as exc:  # noqa: BLE001
        active_logger.error(
            "[RAG] Query embedding failed; returning zero retrieval results error_type=%s",
            type(exc).__name__,
        )
        _record_retrieval_state_error(
            retrieval_state,
            error_type="embedding_failed",
            message=str(exc),
        )
        return None
    finally:
        _observe_stage_duration(
            stage_duration_metric, "embed", embed_start, perf_counter_fn
        )

    if not embedding:
        _record_retrieval_state_error(
            retrieval_state,
            error_type="embedding_failed",
            message="empty embedding",
        )
        return None
    return embedding


# ── Retrieval Stage ───────────────────────────────────────────────────────────


async def search_documents_for_embedding(
    query: str,
    embedding: Any,
    *,
    settings: Any,
    limit: int,
    filters: Optional[Dict[str, Any]],
    entity_filter: Optional[Any],
    intent: str,
    oracle_rag: bool,
    checkout_rag_conn: Callable[[], Any],
    similarity_search_fn: Callable[..., Awaitable[List[Dict[str, Any]]]],
    oracle_similarity_search_fn: Callable[..., Awaitable[List[Dict[str, Any]]]],
    build_rrf_keyword_fn: Callable[[str, Any], str],
    resolve_embedding_model_fn: Callable[[Any], Any],
    retrieval_state: Optional[RetrievalState] = None,
    perf_counter_fn: Callable[[], float] = perf_counter,
    stage_duration_metric: Any = None,
    stage_logger: Optional[logging.Logger] = None,
) -> List[Dict[str, Any]]:
    """임베딩 벡터와 RRF 키워드로 Oracle 또는 Postgres 백엔드에서 유사 문서를 검색합니다."""
    active_logger = stage_logger or logger
    keyword = build_rrf_keyword_fn(query, entity_filter)
    active_logger.debug(
        "[RAG] RRF terms prepared keyword_chars=%d query_chars=%d",
        len(keyword),
        len(query),
    )

    search_start = perf_counter_fn()
    try:
        # 풀 모드: 매 호출마다 풀에서 짧게 커넥션을 빌림 (멀티 variation 병렬 가능)
        # 단일 커넥션 모드: 기존 방식 유지 (테스트/스크립트용)
        async with checkout_rag_conn() as conn:
            if oracle_rag:
                docs = await oracle_similarity_search_fn(
                    conn,
                    embedding,
                    limit=limit,
                    filters=filters,
                    keyword=keyword,
                    intent=intent,
                )
            else:
                docs = await similarity_search_fn(
                    conn,
                    embedding,
                    limit=limit,
                    filters=filters,
                    keyword=keyword,
                    settings=settings,
                    embedding_model=(
                        resolve_embedding_model_fn(settings)
                        if getattr(settings, "embed_provider", None)
                        else None
                    ),
                )
    except DBRetrievalError as exc:
        active_logger.error(
            "[RAG] DB retrieval error in retrieve() error_type=%s",
            type(exc).__name__,
        )
        _record_retrieval_state_error(
            retrieval_state,
            error_type="db_unavailable",
            message=str(exc.cause),
        )
        return []
    finally:
        _observe_stage_duration(
            stage_duration_metric, "search", search_start, perf_counter_fn
        )
    return docs


async def run_single_query_retrieval(
    query: str,
    *,
    settings: Any,
    limit: Optional[int] = None,
    filters: Optional[Dict[str, Any]] = None,
    entity_filter: Optional[Any] = None,
    use_hyde: bool = False,
    intent: str = "",
    oracle_rag: bool = False,
    retrieval_state: Optional[RetrievalState] = None,
    checkout_rag_conn: Callable[[], Any],
    embed_query_fn: Callable[[str, Any], Awaitable[Any]],
    similarity_search_fn: Callable[..., Awaitable[List[Dict[str, Any]]]],
    oracle_similarity_search_fn: Callable[..., Awaitable[List[Dict[str, Any]]]],
    build_rrf_keyword_fn: Callable[[str, Any], str],
    resolve_embedding_model_fn: Callable[[Any], Any],
    generate_fn: Optional[Callable[[List[Dict[str, str]]], Awaitable[str]]] = None,
    perf_counter_fn: Callable[[], float] = perf_counter,
    stage_duration_metric: Any = None,
    stage_logger: Optional[logging.Logger] = None,
) -> List[Dict[str, Any]]:
    """단일 쿼리에 대해 임베딩 단계와 벡터/하이브리드 검색 단계를 순차 실행합니다."""
    effective_limit = limit or settings.default_search_limit
    embedding = await embed_query_for_retrieval(
        query,
        settings=settings,
        embed_query_fn=embed_query_fn,
        use_hyde=use_hyde,
        generate_fn=generate_fn,
        retrieval_state=retrieval_state,
        perf_counter_fn=perf_counter_fn,
        stage_duration_metric=stage_duration_metric,
        stage_logger=stage_logger,
    )
    if not embedding:
        return []

    return await search_documents_for_embedding(
        query,
        embedding,
        settings=settings,
        limit=effective_limit,
        filters=filters,
        entity_filter=entity_filter,
        intent=intent,
        oracle_rag=oracle_rag,
        checkout_rag_conn=checkout_rag_conn,
        similarity_search_fn=similarity_search_fn,
        oracle_similarity_search_fn=oracle_similarity_search_fn,
        build_rrf_keyword_fn=build_rrf_keyword_fn,
        resolve_embedding_model_fn=resolve_embedding_model_fn,
        retrieval_state=retrieval_state,
        perf_counter_fn=perf_counter_fn,
        stage_duration_metric=stage_duration_metric,
        stage_logger=stage_logger,
    )


async def run_multi_query_retrieval(
    query: str,
    entity_filter: Any,
    *,
    settings: Any,
    query_transformer: Any,
    retrieve_fn: Callable[..., Awaitable[List[Dict[str, Any]]]],
    multi_query_fn: Callable[..., Awaitable[List[Dict[str, Any]]]],
    filters: Optional[Dict[str, Any]] = None,
    use_llm_expansion: bool = False,
    limit: Optional[int] = None,
    intent: str = "",
    retrieval_state: Optional[RetrievalState] = None,
    stage_logger: Optional[logging.Logger] = None,
) -> List[Dict[str, Any]]:
    """규칙/LLM 기반 쿼리 확장 후 멀티쿼리 검색 결과를 결합합니다."""
    active_logger = stage_logger or logger
    active_logger.info("[RAG] Multi-query retrieval query_chars=%d", len(query))

    rule_variation_cap = max(
        1,
        int(
            getattr(
                settings,
                "retrieval_multi_query_rule_variation_max",
                5,
            )
        ),
    )
    query_variations = query_transformer.expand_query_with_rules(
        query,
        entity_filter,
        max_variations=rule_variation_cap,
    )

    if use_llm_expansion and len(query_variations) < 3:
        try:
            llm_variations = await query_transformer.llm_expand_query(query)
            query_variations.extend(llm_variations)
        except Exception as exc:  # noqa: BLE001
            active_logger.warning(
                "[RAG] LLM query expansion failed error_type=%s",
                type(exc).__name__,
            )

    effective_limit = max(1, int(limit or settings.default_search_limit))
    effective_limit_per_query = max(
        int(settings.retrieval_multi_query_limit_per_query),
        effective_limit,
    )

    docs = await multi_query_fn(
        query_variations,
        retrieve_fn,
        filters or {},
        entity_filter=entity_filter,
        limit_per_query=effective_limit_per_query,
        limit=effective_limit,
        intent=intent,
        retrieval_state=retrieval_state,
        settings=settings,
    )

    active_logger.info(f"[RAG] Multi-query retrieval returned {len(docs)} documents")
    return docs


def should_use_single_query_retrieval(
    *,
    settings: Any,
    query: str = "",
    search_strategy: Dict[str, Any],
    entity_filter: Any,
    final_filters: Dict[str, Any],
    force_player_fast_path_keywords: Sequence[str],
) -> bool:
    """엄격한 엔티티/테이블 필터가 있는 질의에서 단일 쿼리 빠른 경로 사용 여부를 결정합니다."""
    if not bool(getattr(settings, "retrieval_single_query_for_strict_entity", True)):
        return False
    if bool(search_strategy.get("is_ranking_query")):
        return False
    if getattr(entity_filter, "player_name", None):
        query_lower = query.lower()
        return any(
            keyword in query_lower for keyword in force_player_fast_path_keywords
        )
    if final_filters.get("source_table"):
        return True
    if getattr(entity_filter, "team_id", None):
        return True
    return False


# ── Reranking & Relevance Guard Stage ─────────────────────────────────────────


async def guard_and_rerank_docs(
    query: str,
    docs: List[Dict[str, Any]],
    *,
    settings: Any,
    final_filters: Dict[str, Any],
    intent: str,
    is_regulation: bool,
    protected_filter_keys_fn: Callable[..., Sequence[str]],
    apply_relevance_guard_fn: Callable[[List[Dict[str, Any]], Dict[str, Any]], Any],
    build_reranker_fn: Callable[[Any], Any],
    retrieval_state: Optional[Dict[str, Any]] = None,
    stage_logger: Optional[logging.Logger] = None,
) -> List[Dict[str, Any]]:
    """질의 엔티티·시즌과 모순되는 청크를 제거한 뒤 설정된 리랭커로 재정렬합니다."""
    active_logger = stage_logger or logger
    info: Dict[str, Any] = {
        "relevance_guard_dropped": 0,
        "reranker": "none",
        "reranker_version": None,
        "reranker_degraded": False,
    }
    if docs and bool(getattr(settings, "rag_relevance_guard_enabled", True)):
        protected = protected_filter_keys_fn(
            final_filters, intent=intent, is_regulation=is_regulation
        )
        constraints = {k: final_filters.get(k) for k in protected}
        guard = apply_relevance_guard_fn(docs, constraints)
        if guard.dropped:
            active_logger.info(
                "[RAG] relevance guard dropped %d/%d docs: %s",
                len(guard.dropped),
                len(docs),
                guard.reasons[:3],
            )
            info["relevance_guard_dropped"] = len(guard.dropped)
            docs = guard.kept
    reranker = build_reranker_fn(settings) if docs else None
    if reranker is not None:
        candidate_limit = max(
            1, int(getattr(settings, "rag_rerank_candidate_limit", 20) or 20)
        )
        context_limit = max(1, int(getattr(settings, "rag_context_limit", 10) or 10))
        outcome = await reranker.rerank(query, docs[:candidate_limit], context_limit)
        docs = outcome.docs
        info.update(
            reranker=outcome.reranker,
            reranker_version=outcome.version,
            reranker_degraded=outcome.degraded,
        )
    if retrieval_state is not None:
        retrieval_state["retrieval_quality"] = info
    return docs


def rerank_docs_by_score(
    settings: Any, docs: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """v1 점수 기반 리랭킹 인터페이스로, 기본 비활성 상태이며 기존 점수 필드만 사용합니다."""
    if not bool(getattr(settings, "rag_rerank_enabled", False)):
        return docs
    candidate_limit = max(
        1, int(getattr(settings, "rag_rerank_candidate_limit", 20) or 20)
    )
    context_limit = max(1, int(getattr(settings, "rag_context_limit", 10) or 10))
    candidates = docs[:candidate_limit]
    candidates.sort(
        key=lambda doc: (
            float(doc.get("combined_score") or 0.0),
            float(doc.get("similarity") or 0.0),
            float(doc.get("quality_score") or 0.0),
        ),
        reverse=True,
    )
    return candidates[:context_limit]


# ── Retrieval Event Recording ─────────────────────────────────────────────────


async def record_pipeline_retrieval_event(
    *,
    settings: Any,
    checkout_conn: Callable[[], Any],
    record_event_fn: Callable[..., Awaitable[Any]],
    build_event_filter_fn: Callable[..., Dict[str, Any]],
    query: str,
    intent: Optional[str],
    final_filters: Dict[str, Any],
    docs: List[Dict[str, Any]],
    selected_docs: Optional[List[Dict[str, Any]]] = None,
    retrieval_started_at: float,
    success: bool,
    error_type: Optional[str],
    original_filters: Optional[Dict[str, Any]] = None,
    actual_filters: Optional[Dict[str, Any]] = None,
    fallback_used: bool = False,
    fallback_stage: Optional[str] = "none",
    quality_info: Optional[Dict[str, Any]] = None,
    perf_counter_fn: Callable[[], float] = perf_counter,
    stage_logger: Optional[logging.Logger] = None,
) -> None:
    """검색 결과 메타데이터·점수·지연 시간을 retrieval event 저장소에 기록합니다."""
    active_logger = stage_logger or logger
    selected = selected_docs if selected_docs is not None else docs
    rewritten_queries = [
        str(doc.get("_source_query")) for doc in docs if doc.get("_source_query")
    ]
    seen_queries: set[str] = set()
    unique_rewritten_queries: List[str] = []
    for rewritten_query in rewritten_queries:
        if rewritten_query in seen_queries:
            continue
        seen_queries.add(rewritten_query)
        unique_rewritten_queries.append(rewritten_query)

    def _doc_id(doc: Dict[str, Any]) -> Any:
        return doc.get("id")

    scores = [
        {
            "id": _doc_id(doc),
            "similarity": doc.get("similarity"),
            "combined_score": doc.get("combined_score"),
            "keyword_rank_val": doc.get("keyword_rank_val"),
            "quality_score": doc.get("quality_score"),
        }
        for doc in docs
    ]
    if original_filters is None and actual_filters is None and not fallback_used:
        metadata_filter = final_filters
    else:
        metadata_filter = build_event_filter_fn(
            original_filters or final_filters,
            actual_filters=(
                actual_filters if actual_filters is not None else final_filters
            ),
            fallback_used=fallback_used,
            fallback_stage=fallback_stage,
        )
    if quality_info:
        metadata_filter = {**metadata_filter, **quality_info}
    latency_ms = int((perf_counter_fn() - retrieval_started_at) * 1000)
    try:
        async with checkout_conn() as conn:
            await record_event_fn(
                conn,
                user_query=query,
                intent=intent,
                rewritten_queries=unique_rewritten_queries,
                metadata_filter=metadata_filter,
                retrieved_chunk_ids=[_doc_id(doc) for doc in docs],
                selected_chunk_ids=[_doc_id(doc) for doc in selected],
                scores=scores,
                latency_ms=latency_ms,
                success=success,
                error_type=error_type,
                settings=settings,
            )
    except Exception as exc:  # noqa: BLE001
        active_logger.warning(
            "[RAG] Failed to record retrieval event error_type=%s",
            type(exc).__name__,
        )
