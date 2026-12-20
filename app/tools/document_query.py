"""Vector DB에서 설명형 야구 문서를 검색하는 전용 도구입니다."""

from __future__ import annotations

import logging
import re
from collections import OrderedDict
from contextlib import asynccontextmanager
from threading import RLock
from typing import Any, Dict, List

import psycopg
from psycopg.rows import dict_row

from ..config import Settings
from ..core.embeddings import async_embed_query
from ..core.exceptions import DBRetrievalError
from ..core.embedding_generations import STORE_GENERATIONS, generation_filter_sql
from ..core.oracle_rag import is_oracle_rag_connection, oracle_exact_document_search
from ..core.rag_storage import resolve_embedding_model
from ..core.retrieval import (
    execute_with_index_status_fallback,
    rag_chunks_has_index_status,
    resolve_retrieval_generation,
    similarity_search_with_fallback,
)
from ..core.retrieval_contract import RetrievalContractViolation
from ..core.retrieval_policy import (
    active_chunk_visibility_clauses,
    filter_retrievable_chunks,
)
from .query_logging import (
    ACTION_SEARCH_DOCUMENTS,
    DOCUMENT_QUERY_COMPONENT,
    build_retry_warning_message,
    log_query_empty,
    log_query_error,
    log_query_start,
    log_query_success,
)
from .pooled_connection import connection_scope, run_with_fresh_connection_retry
from .query_result import apply_error, apply_list_results, build_search_result

logger = logging.getLogger(__name__)

DOCUMENT_SOURCE_TABLES = ("markdown_docs", "kbo_definitions", "kbo_regulations")
_DOCUMENT_SOURCE_TABLE_SET = set(DOCUMENT_SOURCE_TABLES)
TEMPORAL_KEYWORDS = ("오늘", "지금", "현재", "최신", "최근", "요즘")
RULE_TERMS_KEYWORDS = ("규정", "규칙", "fa", "abs", "룰", "용어", "뜻", "의미")
STRATEGY_METRIC_KEYWORDS = (
    "war",
    "wrc+",
    "ops",
    "whip",
    "fip",
    "babip",
    "세이버",
    "전술",
    "전략",
    "포지션",
    "플래툰",
    "번트",
    "히트앤런",
    "지표",
)
CULTURE_HISTORY_KEYWORDS = (
    "마스코트",
    "응원가",
    "별명",
    "엠블럼",
    "유니폼",
    "팬 문화",
    "응원 문화",
    "구단 역사",
    "전통",
    "라이벌",
    "홈구장",
    "구장",
)
_QUERY_EMBED_CACHE_MAX = 256
_QUERY_EMBED_CACHE: "OrderedDict[str, List[float]]" = OrderedDict()
_QUERY_EMBED_CACHE_LOCK = RLock()
_QUERY_WHITESPACE_RE = re.compile(r"\s+")


class DocumentQueryTool:
    """비정형 문서(Markdown 등) 검색 전용 도구."""

    COMPONENT = DOCUMENT_QUERY_COMPONENT

    def __init__(
        self,
        connection: psycopg.AsyncConnection,
        settings: Settings | None = None,
    ):
        self.connection = connection
        self.settings = settings or Settings()

    @asynccontextmanager
    async def _connection_scope(self, force_fresh: bool = False):
        async with connection_scope(
            self.connection, force_fresh=force_fresh, domain="rag"
        ) as conn:
            yield conn

    def _retry_warning_message(self, action: str) -> str:
        return build_retry_warning_message(self.COMPONENT, action)

    def _log_query_start(self, action: str, value: str) -> None:
        log_query_start(
            logger,
            component=self.COMPONENT,
            action=action,
            value=value,
        )

    def _log_query_success(self, action: str, count: int) -> None:
        log_query_success(
            logger,
            component=self.COMPONENT,
            action=action,
            count=count,
        )

    def _log_query_empty(self, action: str, value: str) -> None:
        log_query_empty(
            logger,
            component=self.COMPONENT,
            action=action,
            value=value,
        )

    def _log_query_error(self, action: str, error: str) -> None:
        log_query_error(
            logger,
            component=self.COMPONENT,
            action=action,
            error=error,
        )

    @staticmethod
    def _matches_any(query_lower: str, keywords: tuple[str, ...]) -> bool:
        return any(keyword in query_lower for keyword in keywords)

    @staticmethod
    def _focus_terms(query_lower: str) -> list[str]:
        compact = re.sub(r"\s+", "", query_lower)
        for suffix in (
            "설명해줘",
            "알려줘",
            "어떤공이야",
            "어떤공이냐",
            "어떤뜻이야",
            "뜻이야",
            "의미야",
            "뭐야",
            "뭔데",
            "왜치명적이야",
            "왜중요해",
            "어떻게봐",
            "어떻게보나",
        ):
            if compact.endswith(suffix):
                compact = compact[: -len(suffix)]
                break
        compact = re.sub(r"(이|가|은|는|을|를|와|과|의|도|만|중)+$", "", compact)

        stopwords = {
            "뭐야",
            "뭔데",
            "설명해줘",
            "알려줘",
            "뜻",
            "의미",
            "어떤",
            "왜",
            "어떻게",
            "보통",
            "관련",
            "중",
            "공이야",
        }
        terms: list[str] = []
        if len(compact) >= 2:
            terms.append(compact)
        for token in re.split(r"\s+", query_lower):
            cleaned = re.sub(r"[?!.,\"'`]", "", token).strip()
            cleaned = re.sub(r"(이|가|은|는|을|를|와|과|의|도|만|야|요)$", "", cleaned)
            if len(cleaned) < 2 or cleaned in stopwords:
                continue
            terms.append(cleaned)

        deduped: list[str] = []
        for term in terms:
            if term not in deduped:
                deduped.append(term)
        return deduped

    def _lexical_match_boost(self, query_lower: str, doc: Dict[str, Any]) -> float:
        focus_terms = self._focus_terms(query_lower)
        if not focus_terms:
            return 0.0

        searchable_text = " ".join(
            [
                str(doc.get("title", "") or "").lower(),
                str(doc.get("content", "") or "").lower(),
                str(doc.get("source_row_id", "") or "").lower(),
            ]
        )
        compact_text = re.sub(r"\s+", "", searchable_text)

        best_boost = 0.0
        for term in focus_terms:
            compact_term = re.sub(r"\s+", "", term)
            if len(compact_term) < 2:
                continue
            if compact_term in compact_text:
                best_boost = max(best_boost, 0.28 + min(len(compact_term) * 0.01, 0.12))
            elif term in searchable_text:
                best_boost = max(best_boost, 0.16)
        return best_boost

    def _has_direct_focus_term(self, query_lower: str, doc: Dict[str, Any]) -> bool:
        focus_terms = self._focus_terms(query_lower)
        if not focus_terms:
            return False

        searchable_text = " ".join(
            [
                str(doc.get("title", "") or "").lower(),
                str(doc.get("content", "") or "").lower(),
                str(doc.get("source_row_id", "") or "").lower(),
            ]
        )
        compact_text = re.sub(r"\s+", "", searchable_text)

        for term in focus_terms:
            compact_term = re.sub(r"\s+", "", term)
            if len(compact_term) < 2:
                continue
            if compact_term in compact_text or term in searchable_text:
                return True
        return False

    async def _search_exact_term_documents(
        self, conn: psycopg.AsyncConnection, query_lower: str, limit: int
    ) -> list[Dict[str, Any]]:
        focus_terms = self._focus_terms(query_lower)
        if not focus_terms:
            return []

        if is_oracle_rag_connection(conn):
            return await oracle_exact_document_search(
                conn,
                focus_terms,
                limit=limit,
                source_tables=DOCUMENT_SOURCE_TABLES,
            )

        physical_store = (
            str(getattr(self.settings, "rag_embedding_store", "inline"))
            == STORE_GENERATIONS
        )
        generation = await resolve_retrieval_generation(conn, self.settings)
        table_prefix = "r." if physical_store else ""
        clauses: list[str] = []
        params: list[Any] = []
        generation_filter = ""
        if physical_store:
            if generation is None:
                raise RetrievalContractViolation(
                    "Active generation is required for physical RAG document search"
                )
            params.append(generation.generation_id)
            params.append(list(DOCUMENT_SOURCE_TABLES))
            from_clause = """
            rag_chunks r
            JOIN rag_chunk_embeddings e
              ON e.chunk_id = r.id
             AND e.generation_id = %s
             AND e.content_hash IS NOT DISTINCT FROM r.content_hash
            """
        else:
            params.append(list(DOCUMENT_SOURCE_TABLES))
            from_clause = "rag_chunks"
            if generation is not None:
                generation_filter, generation_params = generation_filter_sql(generation)
                if not generation_filter:
                    raise RetrievalContractViolation(
                        "Active generation has no inline signature filter"
                    )
                generation_filter = f"AND {generation_filter}"
                params.extend(generation_params)

        for term in focus_terms[:4]:
            like_value = f"%{term}%"
            clauses.append(
                f"(lower({table_prefix}title) LIKE %s OR "
                f"lower({table_prefix}content) LIKE %s OR "
                f"lower({table_prefix}source_row_id) LIKE %s)"
            )
            params.extend([like_value, like_value, like_value])
        params.append(limit)

        index_status_filtered = await rag_chunks_has_index_status(conn)
        table_alias = table_prefix.rstrip(".") or None
        visibility_sql = " AND ".join(
            active_chunk_visibility_clauses(
                include_index_status=index_status_filtered,
                table_alias=table_alias,
            )
        )

        selected_columns = [
            f"{table_prefix}id",
            f"{table_prefix}title",
            f"{table_prefix}content",
            f"{table_prefix}source_table",
            f"{table_prefix}source_row_id",
            f"{table_prefix}meta",
        ]
        if physical_store:
            selected_columns.append("e.generation_id AS index_generation")

        sql = f"""
        SELECT
            {', '.join(selected_columns)},
            1.0 AS similarity,
            1.0 AS combined_score
        FROM {from_clause}
        WHERE {table_prefix}source_table = ANY(%s)
          {generation_filter}
          AND ({' OR '.join(clauses)})
          AND {visibility_sql}
        LIMIT %s
        """

        async with conn.cursor(row_factory=dict_row) as cur:
            await execute_with_index_status_fallback(
                conn, cur, sql, params, filtered=index_status_filtered
            )
            return filter_retrievable_chunks(
                [dict(row) for row in await cur.fetchall()]
            )

    def _score_document(self, query_lower: str, doc: Dict[str, Any]) -> float:
        score = float(doc.get("combined_score") or doc.get("similarity") or 0.0)
        meta = doc.get("meta") if isinstance(doc.get("meta"), dict) else {}
        knowledge_type = str(meta.get("knowledge_type", ""))
        freshness = str(meta.get("freshness", ""))

        if self._matches_any(query_lower, TEMPORAL_KEYWORDS) and freshness in {
            "seasonal",
            "recent",
            "live",
        }:
            score += 0.08
        if self._matches_any(query_lower, RULE_TERMS_KEYWORDS) and knowledge_type in {
            "rules_terms",
            "regulation",
        }:
            score += 0.06
        if self._matches_any(
            query_lower, STRATEGY_METRIC_KEYWORDS
        ) and knowledge_type in {
            "strategy_metrics",
            "metric_explainer",
        }:
            score += 0.06
        if self._matches_any(
            query_lower, CULTURE_HISTORY_KEYWORDS
        ) and knowledge_type in {
            "culture_history",
            "long_tail_entity",
        }:
            score += 0.06
        if doc.get("source_table") == "markdown_docs":
            score += 0.01
        score += self._lexical_match_boost(query_lower, doc)
        return score

    def _normalize_document(
        self, query_lower: str, doc: Dict[str, Any]
    ) -> Dict[str, Any]:
        normalized = dict(doc)
        meta = (
            normalized.get("meta") if isinstance(normalized.get("meta"), dict) else {}
        )
        content = str(normalized.get("content", "") or "").strip()
        if len(content) > 720:
            content = content[:720].rsplit(" ", 1)[0] + "..."
        normalized["content"] = content
        normalized["source_name"] = (
            meta.get("source_file")
            or meta.get("source_name")
            or normalized.get("source_table")
            or "verified_docs"
        )
        normalized["_score"] = self._score_document(query_lower, normalized)
        return normalized

    async def _embed_query(self, query: str) -> list[float]:
        normalized_query = _QUERY_WHITESPACE_RE.sub(" ", query).strip().casefold()
        cache_key = f"{self.settings.embed_provider}:{normalized_query}"

        with _QUERY_EMBED_CACHE_LOCK:
            cached = _QUERY_EMBED_CACHE.get(cache_key)
            if cached is not None:
                _QUERY_EMBED_CACHE.move_to_end(cache_key)
                return list(cached)

        embedding = await async_embed_query(query, self.settings)
        if not embedding:
            raise RuntimeError("질문을 임베딩하는 데 실패했습니다.")

        embedding = list(embedding)
        with _QUERY_EMBED_CACHE_LOCK:
            _QUERY_EMBED_CACHE[cache_key] = embedding
            _QUERY_EMBED_CACHE.move_to_end(cache_key)
            while len(_QUERY_EMBED_CACHE) > _QUERY_EMBED_CACHE_MAX:
                _QUERY_EMBED_CACHE.popitem(last=False)
        return embedding

    @staticmethod
    def _filter_document_sources(docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [
            doc
            for doc in docs
            if str(doc.get("source_table", "")) in _DOCUMENT_SOURCE_TABLE_SET
        ]

    @staticmethod
    def _is_similarity_timeout(exc: DBRetrievalError) -> bool:
        cause = getattr(exc, "cause", exc)
        return cause.__class__.__name__ == "QueryCanceled"

    async def _search_similarity_documents(
        self,
        conn: psycopg.AsyncConnection,
        embedding: list[float],
        *,
        query: str,
        limit: int,
        keyword: str | None,
    ) -> list[Dict[str, Any]]:
        try:
            results, _level = await similarity_search_with_fallback(
                conn,
                embedding,
                limit=limit,
                keyword=keyword,
                settings=self.settings,
                intent="",
                embedding_model=(
                    resolve_embedding_model(self.settings)
                    if getattr(self.settings, "embed_provider", None)
                    else None
                ),
            )
            return self._filter_document_sources(results)
        except DBRetrievalError as exc:
            if not self._is_similarity_timeout(exc):
                raise
            logger.warning(
                "[DocumentQuery] similarity search timed out; query_chars=%d hybrid=%s",
                len(query),
                bool(keyword),
            )
            return []

    async def _search_documents_once(
        self, conn: psycopg.AsyncConnection, query: str, limit: int
    ) -> list[Dict[str, Any]]:
        embedding = await self._embed_query(query)
        query_lower = query.lower()
        candidate_limit = max(limit * 4, 12)
        collected: List[Dict[str, Any]] = await self._search_similarity_documents(
            conn,
            embedding,
            query=query,
            limit=candidate_limit,
            keyword=query,
        )
        if len(collected) < limit:
            collected.extend(
                await self._search_similarity_documents(
                    conn,
                    embedding,
                    query=query,
                    limit=candidate_limit,
                    keyword=None,
                )
            )
        collected.extend(
            await self._search_exact_term_documents(
                conn, query_lower, limit=candidate_limit
            )
        )

        deduped: List[Dict[str, Any]] = []
        seen_keys: set[tuple[str, str]] = set()
        for doc in sorted(
            collected,
            key=lambda item: (
                1 if self._has_direct_focus_term(query_lower, item) else 0,
                self._score_document(query_lower, item),
            ),
            reverse=True,
        ):
            key = (
                str(doc.get("source_table", "")),
                str(doc.get("source_row_id", "")),
            )
            if key in seen_keys:
                continue
            seen_keys.add(key)
            deduped.append(self._normalize_document(query_lower, doc))
            if len(deduped) >= limit:
                break

        return deduped

    async def search_documents(self, query: str, limit: int = 10) -> Dict[str, Any]:
        """사용자 질문과 가장 관련성 높은 문서 조각(chunk)을 검색합니다."""
        self._log_query_start(ACTION_SEARCH_DOCUMENTS, query)

        result = build_search_result(
            query=query,
            documents=[],
            source="verified_docs",
            source_tables=list(DOCUMENT_SOURCE_TABLES),
        )

        try:
            deduped = await run_with_fresh_connection_retry(
                connection=self.connection,
                operation=lambda conn: self._search_documents_once(conn, query, limit),
                logger=logger,
                retry_warning_message=self._retry_warning_message(
                    ACTION_SEARCH_DOCUMENTS
                ),
                domain="rag",
            )

            if deduped:
                apply_list_results(
                    result,
                    field="documents",
                    rows=deduped,
                )
                self._log_query_success(ACTION_SEARCH_DOCUMENTS, len(deduped))
            else:
                self._log_query_empty(ACTION_SEARCH_DOCUMENTS, query)

        except Exception as e:
            self._log_query_error(ACTION_SEARCH_DOCUMENTS, str(e))
            apply_error(result, f"문서 검색 중 오류 발생: {e}")

        return result
