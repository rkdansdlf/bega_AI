"""Verify AI_VECTOR_INDEX=ivfflat readiness against disposable pgvector."""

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

IVFFLAT = (
    "CREATE INDEX idx_rag_chunks_embedding_ivfflat ON rag_chunks "
    "USING ivfflat (embedding vector_cosine_ops) WITH (lists = 1)"
)
READY = "RAG_VECTOR_INDEX_READY"
NOT_READY = "RAG_VECTOR_INDEX_NOT_READY"


class ConnectionPool:
    def __init__(self, conn):
        self.conn = conn

    @asynccontextmanager
    async def connection(self, timeout=None):
        yield self.conn


@pytest.mark.parametrize(
    ("statements", "vector_index", "quantization", "expected_code"),
    [
        pytest.param([IVFFLAT], "ivfflat", "none", READY, id="valid"),
        pytest.param(
            [IVFFLAT + " WHERE embedding IS NOT NULL"],
            "ivfflat",
            "none",
            READY,
            id="non-null-predicate",
        ),
        pytest.param([], "ivfflat", "none", NOT_READY, id="missing"),
        pytest.param([IVFFLAT], "hnsw", "none", NOT_READY, id="hnsw-selected"),
        pytest.param([IVFFLAT], "auto", "none", NOT_READY, id="auto-selected"),
        # The halfvec search expression cannot use a plain vector index.
        pytest.param([IVFFLAT], "ivfflat", "halfvec", NOT_READY, id="halfvec-mismatch"),
        pytest.param(
            [
                "CREATE INDEX ivf_half ON rag_chunks USING ivfflat "
                "((embedding::halfvec(1536)) halfvec_cosine_ops) WITH (lists = 1)"
            ],
            "ivfflat",
            "halfvec",
            READY,
            id="halfvec-match",
        ),
        pytest.param(
            [IVFFLAT.replace("vector_cosine_ops", "vector_l2_ops")],
            "ivfflat",
            "none",
            NOT_READY,
            id="wrong-operator-class",
        ),
        pytest.param(
            [IVFFLAT.replace("(embedding ", "(other ")],
            "ivfflat",
            "none",
            NOT_READY,
            id="wrong-column",
        ),
        pytest.param(
            [IVFFLAT + " WHERE id > 100"],
            "ivfflat",
            "none",
            NOT_READY,
            id="narrow-predicate",
        ),
        pytest.param(
            [
                IVFFLAT,
                "UPDATE pg_index SET indisvalid = false "
                "WHERE indexrelid = 'idx_rag_chunks_embedding_ivfflat'::regclass",
            ],
            "ivfflat",
            "none",
            NOT_READY,
            id="invalid-index",
        ),
        # Production state: a broken HNSW index next to a valid IVFFlat index.
        pytest.param(
            [
                IVFFLAT,
                "CREATE INDEX idx_rag_chunks_embedding_halfvec_hnsw ON rag_chunks "
                "USING hnsw ((embedding::halfvec(1536)) halfvec_cosine_ops)",
                "UPDATE pg_index SET indisvalid = false, indisready = false "
                "WHERE indexrelid = 'idx_rag_chunks_embedding_halfvec_hnsw'::regclass",
            ],
            "ivfflat",
            "none",
            READY,
            id="broken-hnsw-beside-valid-ivfflat",
        ),
    ],
)
async def test_ivfflat_readiness(statements, vector_index, quantization, expected_code):
    settings = get_settings().model_copy(
        update={
            "rag_embedding_store": "inline",
            "ai_vector_index": vector_index,
            "ai_vector_quantization": quantization,
            "embed_dim": 1536,
            "rag_generation_gate_enabled": False,
            "rag_retrieval_active_filter_enabled": False,
        }
    )
    schema = psycopg.sql.Identifier("test_ivfflat_" + uuid4().hex)
    async with await psycopg.AsyncConnection.connect(URL) as conn:
        try:
            await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            await conn.execute(psycopg.sql.SQL("CREATE SCHEMA {}").format(schema))
            await conn.execute(
                psycopg.sql.SQL("SET LOCAL search_path TO {}, public").format(schema)
            )
            await conn.execute(
                "CREATE TABLE rag_chunks "
                "(id integer, embedding vector(1536), other vector(1536))"
            )
            await conn.execute(
                "INSERT INTO rag_chunks "
                "SELECT 1, v, v FROM (SELECT array_fill(0.01::real, ARRAY[1536])::vector) t(v)"
            )
            for statement in statements:
                await conn.execute(statement)

            components = await _probe_postgres(ConnectionPool(conn), settings)

            assert components["rag_vector"]["status"] == "UP"
            assert components["rag_index"]["code"] == expected_code
        finally:
            # The schema and all indexes exist only in this rolled-back transaction.
            await conn.rollback()
