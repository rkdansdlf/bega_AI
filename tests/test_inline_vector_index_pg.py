"""Verify the inline index readiness transition against disposable pgvector."""

from contextlib import asynccontextmanager
import os
from uuid import uuid4

import pytest

psycopg = pytest.importorskip("psycopg")

from app.config import get_settings
from app.core.rag_readiness import _probe_postgres

URL = os.getenv("TEST_PGVECTOR_URL")
pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(not URL, reason="TEST_PGVECTOR_URL not set"),
]


class ConnectionPool:
    def __init__(self, conn):
        self.conn = conn

    @asynccontextmanager
    async def connection(self, timeout=None):
        yield self.conn


async def test_inline_readiness_requires_a_current_active_vector():
    settings = get_settings().model_copy(
        update={
            "rag_embedding_store": "inline",
            "ai_vector_quantization": "halfvec",
            "embed_dim": 1536,
            "rag_generation_gate_enabled": False,
            "rag_retrieval_active_filter_enabled": True,
        }
    )
    schema = psycopg.sql.Identifier("test_readiness_" + uuid4().hex)
    async with await psycopg.AsyncConnection.connect(URL) as conn:
        try:
            await conn.execute(psycopg.sql.SQL("CREATE SCHEMA {}").format(schema))
            await conn.execute(
                psycopg.sql.SQL("SET LOCAL search_path TO {}, public").format(schema)
            )
            await conn.execute(
                "CREATE TABLE rag_chunks (embedding vector(1536), is_active boolean, "
                "expires_at timestamptz, valid_from timestamptz, valid_to timestamptz)"
            )
            await conn.execute(
                "CREATE INDEX idx_rag_chunks_embedding_halfvec_hnsw ON rag_chunks "
                "USING hnsw ((embedding::halfvec(1536)) halfvec_cosine_ops) "
                "WHERE embedding IS NOT NULL"
            )
            await conn.execute(
                "INSERT INTO rag_chunks VALUES "
                "(NULL, true, NULL, NULL, NULL), "
                "(array_fill(0.01::real, ARRAY[1536])::vector, false, NULL, NULL, NULL), "
                "(array_fill(0.01::real, ARRAY[1536])::vector, true, now() - interval '1 day', NULL, NULL), "
                "(array_fill(0.01::real, ARRAY[1536])::vector, true, NULL, now() + interval '1 day', NULL)"
            )
            before = await _probe_postgres(ConnectionPool(conn), settings)
            assert before["rag_index"]["code"] == "RAG_VECTOR_INDEX_READY"
            assert before["rag_vector"]["code"] == "RAG_CORPUS_EMPTY"

            await conn.execute(
                "INSERT INTO rag_chunks VALUES "
                "(array_fill(0.01::real, ARRAY[1536])::vector, true, NULL, NULL, NULL)"
            )
            after = await _probe_postgres(ConnectionPool(conn), settings)
            assert after["rag_vector"]["code"] == "RAG_VECTOR_READY"
        finally:
            await conn.rollback()


async def test_inline_readiness_requires_matching_halfvec_hnsw_index():
    settings = get_settings().model_copy(
        update={
            "rag_embedding_store": "inline",
            "ai_vector_quantization": "halfvec",
            "embed_dim": 1536,
            "rag_generation_gate_enabled": False,
            "rag_retrieval_active_filter_enabled": False,
        }
    )
    schema = psycopg.sql.Identifier("test_index_" + uuid4().hex)
    async with await psycopg.AsyncConnection.connect(URL) as conn:
        try:
            await conn.execute(psycopg.sql.SQL("CREATE SCHEMA {}").format(schema))
            await conn.execute(
                psycopg.sql.SQL("SET LOCAL search_path TO {}, public").format(schema)
            )
            await conn.execute(
                "CREATE TABLE rag_chunks (id integer, embedding vector(1536))"
            )
            await conn.execute(
                "INSERT INTO rag_chunks VALUES (1, array_fill(0.01::real, ARRAY[1536])::vector)"
            )
            await conn.execute(
                "CREATE INDEX idx_rag_chunks_embedding_ivfflat ON rag_chunks "
                "USING ivfflat (embedding vector_cosine_ops) WITH (lists = 1)"
            )
            before = await _probe_postgres(ConnectionPool(conn), settings)
            assert before["rag_vector"]["status"] == "UP"
            assert before["rag_index"]["code"] == "RAG_VECTOR_INDEX_NOT_READY"

            await conn.execute(
                "CREATE INDEX idx_rag_chunks_embedding_halfvec_hnsw ON rag_chunks "
                "USING hnsw ((embedding::halfvec(1536)) halfvec_cosine_ops) "
                "WITH (m = 16, ef_construction = 64) WHERE embedding IS NOT NULL"
            )
            after = await _probe_postgres(ConnectionPool(conn), settings)
            assert after["rag_index"]["code"] == "RAG_VECTOR_INDEX_READY"
            cursor = await conn.execute(
                "SELECT to_regclass('idx_rag_chunks_embedding_ivfflat') IS NOT NULL"
            )
            assert (await cursor.fetchone())[0]
        finally:
            # The schema and all indexes exist only in this rolled-back transaction.
            await conn.rollback()
