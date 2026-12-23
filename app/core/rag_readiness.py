"""Readiness aggregation for the one explicitly selected RAG backend."""

from __future__ import annotations

import inspect
from typing import Any

from .embedding_generations import get_active_generation
from .oracle_rag import (
    acquire_cursor,
    oracle_rag_readiness,
    resolve_oracle_generation,
)
from .retrieval_contract import (
    RetrievalContractViolation,
    missing_required_capabilities,
)
from .rag_runtime import (
    RagBackend,
    RagConfigurationError,
    RagSelection,
    classify_rag_dependency_error,
    resolve_rag_selection,
)


def _up(code: str, **details: object) -> dict[str, object]:
    return {"status": "UP", "code": code, **details}


def _down(code: str, **details: object) -> dict[str, object]:
    return {"status": "DOWN", "code": code, **details}


def _unavailable_storage_components() -> dict[str, dict[str, object]]:
    return {
        "rag_storage": _down("RAG_STORAGE_UNAVAILABLE"),
        "rag_schema": _down("RAG_STORAGE_UNAVAILABLE"),
        "rag_vector": _down("RAG_STORAGE_UNAVAILABLE"),
        "rag_index": _down("RAG_STORAGE_UNAVAILABLE"),
    }


def _classified_probe_failure(exception: Exception) -> dict[str, dict[str, object]]:
    code = classify_rag_dependency_error(exception)
    if code == "RAG_SCHEMA_NOT_READY":
        return {
            "rag_storage": _up("RAG_STORAGE_READY"),
            "rag_schema": _down(code),
            "rag_vector": _down(code),
            "rag_index": _down(code),
        }
    if code in {
        "RAG_VECTOR_CAPABILITY_NOT_READY",
        "RAG_EMBEDDING_DIMENSION_MISMATCH",
    }:
        return {
            "rag_storage": _up("RAG_STORAGE_READY"),
            "rag_schema": _up("RAG_SCHEMA_READY"),
            "rag_vector": _down(code),
            "rag_index": _down(code),
        }
    return _unavailable_storage_components()


def _embedding_component(settings: Any) -> dict[str, object]:
    provider = str(getattr(settings, "embed_provider", "") or "").strip().lower()
    dimension = max(1, int(getattr(settings, "embed_dim", 0) or 0))
    configured = False
    if provider == "local":
        configured = True
    elif provider == "hf":
        configured = bool(
            getattr(settings, "embed_model", None)
            or getattr(settings, "hf_embed_model", None)
        )
    elif provider == "openai":
        configured = bool(
            getattr(settings, "openai_api_key", None)
            and (
                getattr(settings, "openai_embed_model", None)
                or getattr(settings, "embed_model", None)
            )
        )
    elif provider == "openrouter":
        configured = bool(
            getattr(settings, "openrouter_api_key", None)
            and (
                getattr(settings, "openrouter_embed_model", None)
                or getattr(settings, "embed_model", None)
            )
        )
    elif provider == "gemini":
        configured = bool(
            getattr(settings, "gemini_api_key", None)
            and (
                getattr(settings, "gemini_embed_model", None)
                or getattr(settings, "embed_model", None)
            )
        )
    details = {"provider": provider or "unknown", "dimension": dimension}
    return (
        _up("RAG_EMBEDDING_READY", **details)
        if configured
        else _down("RAG_EMBEDDING_NOT_READY", **details)
    )


async def _close_cursor(cursor: Any) -> None:
    close = getattr(cursor, "close", None)
    if callable(close):
        result = close()
        if inspect.isawaitable(result):
            await result


async def _probe_physical_generation(
    conn: Any, settings: Any = None
) -> dict[str, object]:
    """Live state of the ACTIVE generation for the physical embedding store.

    Reads the index from pg_index (not the registry's ``index_ready`` flag) so a
    dropped or invalidated index is caught even if the registry is stale.
    """
    active_filter = ""
    if bool(getattr(settings, "rag_retrieval_active_filter_enabled", True)):
        active_filter = """
          AND COALESCE(r.is_active, true) = true
          AND (r.expires_at IS NULL OR r.expires_at > now())
          AND (r.valid_from IS NULL OR r.valid_from <= now())
          AND (r.valid_to IS NULL OR r.valid_to > now())
        """
    try:
        cursor = await conn.execute(
            """
            SELECT g.generation_id, g.embedding_dim,
                   EXISTS (
                       SELECT 1 FROM pg_index i
                       JOIN pg_class c ON c.oid = i.indexrelid
                       WHERE c.relname = 'idx_rag_emb_'
                             || replace(g.generation_id, '-', '_')
                         AND i.indisvalid AND i.indisready
                   ) AS index_live,
                   EXISTS (
                       SELECT 1
                       FROM rag_chunk_embeddings e
                       JOIN rag_chunks r ON r.id = e.chunk_id
                       WHERE e.generation_id = g.generation_id
                         AND e.content_hash IS NOT DISTINCT FROM r.content_hash
                       """
            + active_filter
            + """
                       LIMIT 1
                   ) AS has_searchable_rows
            FROM rag_embedding_generations g
            WHERE g.status = 'ACTIVE'
            """
        )
    except Exception:  # noqa: BLE001 - migrations 007/009 not applied
        return {"error": "registry_unavailable"}
    row = await cursor.fetchone()
    if row is None:
        return {"error": "no_active_generation"}
    return {
        "generation_id": str(row[0]),
        "dimension": int(row[1]),
        "index_live": bool(row[2]),
        "has_searchable_rows": bool(row[3]),
    }


def _physical_components(
    table_ready: bool,
    extension_ready: bool,
    physical: dict[str, object],
    expected_dimension: int | None = None,
) -> dict[str, dict[str, object]]:
    """Readiness for ``RAG_EMBEDDING_STORE=generations`` (fail closed)."""
    base_ok = table_ready and extension_ready
    error = physical.get("error")
    if error:
        code = (
            "RAG_GENERATION_NOT_ACTIVE"
            if error == "no_active_generation"
            else "RAG_GENERATION_REGISTRY_UNAVAILABLE"
        )
        return {
            "rag_storage": _up("RAG_STORAGE_READY"),
            "rag_schema": (
                _up("RAG_SCHEMA_READY")
                if table_ready
                else _down("RAG_SCHEMA_NOT_READY")
            ),
            "rag_vector": _down(code),
            "rag_index": _down(code),
        }
    dim = int(physical["dimension"])
    searchable_rows = bool(physical["has_searchable_rows"])
    dimension_matches = expected_dimension is None or dim == max(
        1, int(expected_dimension)
    )
    return {
        "rag_storage": _up("RAG_STORAGE_READY"),
        "rag_schema": (
            _up("RAG_SCHEMA_READY") if table_ready else _down("RAG_SCHEMA_NOT_READY")
        ),
        "rag_vector": (
            _up(
                "RAG_VECTOR_READY",
                dimension=dim,
                generation=physical["generation_id"],
            )
            if base_ok and searchable_rows and dimension_matches
            else _down(
                (
                    "RAG_EMBEDDING_DIMENSION_MISMATCH"
                    if base_ok and not dimension_matches
                    else (
                        "RAG_CORPUS_EMPTY"
                        if base_ok and not searchable_rows
                        else "RAG_VECTOR_CAPABILITY_NOT_READY"
                    )
                ),
                dimension=dim,
            )
        ),
        "rag_index": (
            _up("RAG_VECTOR_INDEX_READY", generation=physical["generation_id"])
            if physical["index_live"]
            else _down("RAG_VECTOR_INDEX_NOT_READY")
        ),
    }


async def _postgres_inline_searchable_rows(
    conn: Any, settings: Any
) -> tuple[bool, str | None]:
    filters = ["r.embedding IS NOT NULL"]
    params: list[object] = []
    if bool(getattr(settings, "rag_retrieval_active_filter_enabled", True)):
        filters.extend(
            [
                "COALESCE(r.is_active, true) = true",
                "(r.expires_at IS NULL OR r.expires_at > now())",
                "(r.valid_from IS NULL OR r.valid_from <= now())",
                "(r.valid_to IS NULL OR r.valid_to > now())",
            ]
        )
    if bool(getattr(settings, "rag_generation_gate_enabled", False)):
        try:
            generation = await get_active_generation(
                conn,
                ttl=getattr(settings, "rag_generation_cache_ttl_s", None),
            )
        except Exception:  # noqa: BLE001 - readiness must not claim an unknown corpus.
            return False, "RAG_GENERATION_REGISTRY_UNAVAILABLE"
        if generation is None:
            return False, "RAG_GENERATION_NOT_ACTIVE"
        filters.extend(
            [
                "r.embedding_model = %s",
                "r.embedding_dim = %s",
                "r.embedding_version = %s",
            ]
        )
        params.extend(generation.signature)

    cursor = await conn.execute(
        "SELECT EXISTS (SELECT 1 FROM rag_chunks r WHERE "
        + " AND ".join(filters)
        + ")",
        tuple(params),
    )
    row = await cursor.fetchone()
    return bool(row and row[0]), None


async def _probe_postgres(pool: Any, settings: Any) -> dict[str, dict[str, object]]:
    quantization = (
        str(getattr(settings, "ai_vector_quantization", "none")).lower().strip()
    )
    # Only an explicit AI_VECTOR_INDEX=ivfflat accepts IVFFlat. "auto" and the
    # default stay on the HNSW contract so a missing HNSW index is not hidden.
    vector_index = str(getattr(settings, "ai_vector_index", "hnsw") or "hnsw")
    use_ivfflat = vector_index.lower().strip() == "ivfflat"
    access_method = "ivfflat" if use_ivfflat else "hnsw"
    index_params: tuple[object, ...]
    if quantization == "halfvec":
        expected_index = "idx_rag_chunks_embedding_halfvec_hnsw"
        expected_index_key = (
            rf"^embedding::([a-z_][a-z0-9_$]*\.)?halfvec"
            rf"{max(1, int(settings.embed_dim))}$"
        )
        index_key_condition = """
                      i.indkey[0] = 0
                      AND i.indexprs IS NOT NULL
                      AND regexp_replace(
                          pg_get_expr(i.indexprs, i.indrelid),
                          '[[:space:]()]', '', 'g'
                      ) ~ %s
        """
        expected_opclass = "halfvec_cosine_ops"
        index_params = (expected_index_key, expected_opclass)
    else:
        expected_index = "idx_rag_chunks_embedding_hnsw"
        index_key_condition = """
                      i.indexprs IS NULL
                      AND i.indkey[0] = embedding_attribute.attnum
        """
        expected_opclass = "vector_cosine_ops"
        index_params = (expected_opclass,)
    if use_ivfflat:
        # IVFFlat index names differ between deployments, so match what the
        # search query can use: key, operator class, and a compatible predicate.
        index_identity_condition = """
                      (
                          i.indpred IS NULL
                          OR regexp_replace(
                              pg_get_expr(i.indpred, i.indrelid),
                              '[[:space:]()]', '', 'g'
                          ) = 'embeddingISNOTNULL'
                      )
        """
    else:
        index_identity_condition = "index_class.relname = %s"
        index_params = (expected_index, *index_params)
    async with pool.connection(timeout=1.5) as conn:
        await conn.execute("SELECT 1")
        cursor = await conn.execute(
            f"""
            SELECT
                EXISTS (
                    SELECT 1
                    FROM pg_class c
                    JOIN pg_namespace n ON n.oid = c.relnamespace
                    WHERE c.oid = to_regclass('rag_chunks')
                      AND c.relkind IN ('r', 'p')
                      AND n.nspname = ANY(current_schemas(false))
                ) AS table_ready,
                EXISTS (
                    SELECT 1 FROM pg_extension WHERE extname = 'vector'
                ) AS vector_ready,
                COALESCE((
                    SELECT format_type(a.atttypid, a.atttypmod)
                    FROM pg_attribute a
                    JOIN pg_class c ON c.oid = a.attrelid
                    JOIN pg_namespace n ON n.oid = c.relnamespace
                    WHERE c.oid = to_regclass('rag_chunks')
                      AND n.nspname = ANY(current_schemas(false))
                      AND a.attname = 'embedding'
                      AND NOT a.attisdropped
                ), '') AS embedding_type,
                EXISTS (
                    SELECT 1
                    FROM pg_index i
                    JOIN pg_class index_class ON index_class.oid = i.indexrelid
                    JOIN pg_am am ON am.oid = index_class.relam
                    JOIN pg_class table_class ON table_class.oid = i.indrelid
                    JOIN pg_namespace table_namespace
                      ON table_namespace.oid = table_class.relnamespace
                    JOIN pg_attribute embedding_attribute
                      ON embedding_attribute.attrelid = table_class.oid
                     AND embedding_attribute.attname = 'embedding'
                     AND NOT embedding_attribute.attisdropped
                    JOIN pg_opclass opclass ON opclass.oid = i.indclass[0]
                    WHERE {index_identity_condition}
                      AND table_class.oid = to_regclass('rag_chunks')
                      AND table_class.relkind IN ('r', 'p')
                      AND table_namespace.nspname = ANY(current_schemas(false))
                      AND i.indnkeyatts = 1
                      AND {index_key_condition}
                      AND opclass.opcname = %s
                      AND i.indisvalid
                      AND i.indisready
                      AND am.amname = '{access_method}'
                ) AS index_ready
            """,
            index_params,
        )
        row = await cursor.fetchone()
        physical = None
        searchable_inline = False
        searchable_error = None
        if str(getattr(settings, "rag_embedding_store", "inline")) == "generations":
            physical = await _probe_physical_generation(conn, settings)
        elif bool(row and row[0] and row[1]):
            searchable_inline, searchable_error = (
                await _postgres_inline_searchable_rows(conn, settings)
            )

    table_ready = bool(row and row[0])
    extension_ready = bool(row and row[1])
    embedding_type = str(row[2] if row and len(row) > 2 else "").lower()
    index_ready = bool(row and len(row) > 3 and row[3])
    expected_type = f"vector({max(1, int(settings.embed_dim))})"
    dimension_ready = embedding_type == expected_type
    if physical is not None:
        return _physical_components(
            table_ready,
            extension_ready,
            physical,
            expected_dimension=int(settings.embed_dim),
        )
    vector_ready = (
        table_ready
        and extension_ready
        and dimension_ready
        and searchable_inline
        and searchable_error is None
    )
    vector_code = (
        searchable_error
        if searchable_error is not None
        else (
            "RAG_CORPUS_EMPTY"
            if table_ready
            and extension_ready
            and dimension_ready
            and not searchable_inline
            else (
                "RAG_EMBEDDING_DIMENSION_MISMATCH"
                if table_ready and extension_ready and embedding_type
                else "RAG_VECTOR_CAPABILITY_NOT_READY"
            )
        )
    )
    return {
        "rag_storage": _up("RAG_STORAGE_READY"),
        "rag_schema": (
            _up("RAG_SCHEMA_READY") if table_ready else _down("RAG_SCHEMA_NOT_READY")
        ),
        "rag_vector": (
            _up("RAG_VECTOR_READY", dimension=int(settings.embed_dim))
            if vector_ready
            else _down(
                vector_code,
                dimension=int(settings.embed_dim),
            )
        ),
        "rag_index": (
            _up("RAG_VECTOR_INDEX_READY")
            if index_ready
            else _down("RAG_VECTOR_INDEX_NOT_READY")
        ),
    }


async def _probe_oracle(pool: Any, settings: Any) -> dict[str, dict[str, object]]:
    try:
        active_index_version = resolve_oracle_generation(settings)
    except RetrievalContractViolation:
        # Gate enabled but no active generation configured: serving would mix
        # generations, so the backend is not ready (fail closed).
        return {
            "rag_storage": _up("RAG_STORAGE_READY"),
            "rag_schema": _down(
                "RETRIEVAL_CONTRACT_NOT_MET", reason="no_active_generation"
            ),
            "rag_vector": _down("RETRIEVAL_CONTRACT_NOT_MET"),
            "rag_index": _down("RETRIEVAL_CONTRACT_NOT_MET"),
        }
    async with pool.connection(timeout=1.5) as conn:
        cursor = await acquire_cursor(conn)
        try:
            await cursor.execute("SELECT 1 FROM dual")
            await cursor.fetchone()
        finally:
            await _close_cursor(cursor)
        oracle = await oracle_rag_readiness(
            conn,
            expected_dim=max(1, int(settings.embed_dim)),
            active_index_version=active_index_version,
        )
    contract_missing = missing_required_capabilities(oracle.get("contract") or {})
    if contract_missing or not oracle.get("generation_ok", True):
        return {
            "rag_storage": _up("RAG_STORAGE_READY"),
            "rag_schema": _down(
                "RETRIEVAL_CONTRACT_NOT_MET",
                missing_capabilities=contract_missing,
                generation_ok=bool(oracle.get("generation_ok", True)),
            ),
            "rag_vector": _down("RETRIEVAL_CONTRACT_NOT_MET"),
            "rag_index": _down("RETRIEVAL_CONTRACT_NOT_MET"),
        }
    vectors = int(oracle.get("vector_rows") or 0)
    matching = int(oracle.get("matching_dim_rows") or 0)
    missing = int(oracle.get("missing_rows") or 0)
    retrievable = int(oracle.get("retrievable_rows") or 0)
    vector_ready = retrievable > 0 and matching == vectors and missing == 0
    return {
        "rag_storage": _up("RAG_STORAGE_READY"),
        "rag_schema": _up("RAG_SCHEMA_READY"),
        "rag_vector": (
            _up("RAG_VECTOR_READY", dimension=int(settings.embed_dim))
            if vector_ready
            else _down(
                (
                    "RAG_EMBEDDING_DIMENSION_MISMATCH"
                    if retrievable > 0
                    else "RAG_CORPUS_EMPTY"
                ),
                dimension=int(settings.embed_dim),
            )
        ),
        "rag_index": (
            _up("RAG_VECTOR_INDEX_READY")
            if bool(oracle.get("index_valid"))
            else _down("RAG_VECTOR_INDEX_NOT_READY")
        ),
    }


async def _probe_selected_backend(
    pool: Any,
    settings: Any,
    selection: RagSelection,
) -> dict[str, dict[str, object]]:
    if selection.backend is RagBackend.FAKE:
        return {
            "rag_storage": _up("RAG_STORAGE_READY"),
            "rag_schema": _up("RAG_SCHEMA_READY"),
            "rag_vector": _up("RAG_VECTOR_READY", dimension=int(settings.embed_dim)),
            "rag_index": _up("RAG_VECTOR_INDEX_READY"),
        }
    if selection.backend is RagBackend.ORACLE:
        return await _probe_oracle(pool, settings)
    return await _probe_postgres(pool, settings)


async def build_rag_readiness_report(
    settings: Any,
    pool: Any,
) -> dict[str, Any]:
    """Return a secret-safe report for only the selected RAG backend."""

    selection = resolve_rag_selection(settings)
    actual_backend = str(getattr(pool, "backend", "") or "").lower()
    components: dict[str, dict[str, object]] = {
        "rag_backend": {
            "status": "UP",
            "backend": selection.backend.value,
            "profile": selection.profile.value,
        },
        "embedding": _embedding_component(settings),
    }
    if actual_backend != selection.backend.value:
        components["rag_backend"] = _down(
            "RAG_BACKEND_IDENTITY_MISMATCH",
            backend=selection.backend.value,
            profile=selection.profile.value,
        )
        components.update(_unavailable_storage_components())
    else:
        try:
            components.update(await _probe_selected_backend(pool, settings, selection))
        except Exception as exc:  # noqa: BLE001 - return a safe 503 report.
            components.update(_classified_probe_failure(exc))

    ready = all(component.get("status") == "UP" for component in components.values())
    return {"status": "UP" if ready else "NOT_READY", "components": components}


def build_rag_configuration_error_report(
    settings: Any,
    error: RagConfigurationError,
) -> dict[str, Any]:
    """Return the same wire shape when selection fails before pool creation."""

    components = {
        "rag_backend": _down(error.code),
        "embedding": _embedding_component(settings),
        **_unavailable_storage_components(),
    }
    return {"status": "NOT_READY", "components": components}
