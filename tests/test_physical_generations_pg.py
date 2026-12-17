"""Physical blue/green against a real PostgreSQL + pgvector.

Skipped unless TEST_PGVECTOR_URL points at a *disposable* database that already
has ``app/db/schema.sql`` and migrations 007 + 009 applied, e.g.::

    docker run -d --name pgvec-test -e POSTGRES_PASSWORD=test -e POSTGRES_DB=ragtest \
        -p 55432:5432 pgvector/pgvector:pg17
    TEST_PGVECTOR_URL=postgresql://postgres:test@localhost:55432/ragtest \
        pytest tests/test_physical_generations_pg.py

The tables are TRUNCATEd on every run — never point this at real data.
"""

from __future__ import annotations

import os

import pytest
import pytest_asyncio

psycopg = pytest.importorskip("psycopg")

from app.config import get_settings  # noqa: E402
from app.core import embedding_generations as eg  # noqa: E402
from app.core import retrieval  # noqa: E402
from app.core.retrieval_contract import RetrievalContractViolation  # noqa: E402
from app.core.rag_storage import content_hash as ai_content_hash  # noqa: E402

URL = os.getenv("TEST_PGVECTOR_URL")
pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(not URL, reason="TEST_PGVECTOR_URL not set"),
]

N = 12
DIM_A, DIM_B = 1536, 256  # inline column is vector(1536); B is a different model


def vec(dim: int, hot: int) -> list[float]:
    v = [0.0] * dim
    v[hot % dim] = 1.0
    return v


def lit(values: list[float]) -> str:
    return "[" + ",".join(f"{x:.8f}" for x in values) + "]"


class RecordingCursor(psycopg.AsyncCursor):
    executed: list = []

    async def execute(self, query, params=None, **kw):
        RecordingCursor.executed.append((query, params))
        return await super().execute(query, params, **kw)


@pytest_asyncio.fixture
async def conn():
    async with await psycopg.AsyncConnection.connect(
        URL, autocommit=True, cursor_factory=RecordingCursor
    ) as c:
        await c.execute(
            "TRUNCATE rag_chunk_embeddings, rag_embedding_generation_events, "
            "rag_embedding_generations, rag_chunks RESTART IDENTITY CASCADE"
        )
        for name in ("idx_rag_emb_g1", "idx_rag_emb_g2"):
            await c.execute(f"DROP INDEX IF EXISTS {name}")
        eg.reset_active_cache()
        RecordingCursor.executed = []
        yield c
        eg.reset_active_cache()


async def insert_chunk(conn, i, *, inline=True, model="m1", version=1, dim=DIM_A):
    """Chunk i; inline embedding is one-hot at position i (model m1, 1536-d)."""
    emb = lit(vec(dim, i)) if inline else None
    title = f"title {i}"
    content = f"chunk number {i} about baseball"
    cur = await conn.execute(
        """
        INSERT INTO rag_chunks
            (source_table, source_row_id, title, content, content_hash, team_id,
             season_year, embedding, embedding_model, embedding_dim,
             embedding_version)
        VALUES ('team_summary', %s, %s, %s, %s, 'LG', 2025, %s::vector, %s, %s, %s)
        RETURNING id
        """,
        (
            f"row-{i}",
            title,
            content,
            ai_content_hash(content),
            emb,
            model if inline else None,
            dim if inline else None,
            version if inline else None,
        ),
    )
    return (await cur.fetchone())[0]


def settings(**over):
    return get_settings().model_copy(
        update={"rag_embedding_store": "generations", **over}
    )


async def search(conn, hot, dim, **kw):
    return await retrieval.similarity_search(
        conn,
        vec(dim, hot),
        limit=3,
        filters=kw.pop("filters", {"team_id": "LG"}),
        settings=kw.pop("settings", settings()),
        **kw,
    )


async def seed_g1(conn):
    """Chunks 0-5 pre-exist (backfilled); 6-11 arrive after registration
    (mirrored by the trigger) — both routes must end up in g1."""
    for i in range(6):
        await insert_chunk(conn, i)
    await eg.register_generation(
        conn,
        generation_id="g1",
        embedding_model="m1",
        embedding_dim=DIM_A,
        embedding_version=1,
        mirror_inline=True,
    )
    backfill = await eg.backfill_from_inline(conn, "g1", batch_size=4)
    for i in range(6, N):
        await insert_chunk(conn, i)
    return backfill


async def test_backfill_and_trigger_populate_the_generation_then_it_serves(conn):
    backfill = await seed_g1(conn)
    assert backfill["copied"] == 6 and backfill["batches"] == 2  # keyset batches
    cur = await conn.execute(
        "SELECT count(*) FROM rag_chunk_embeddings WHERE generation_id='g1'"
    )
    assert (await cur.fetchone())[0] == N  # 6 backfilled + 6 mirrored by trigger

    audit = await eg.audit_generation_coverage(
        conn, await eg.get_generation(conn, "g1", extended=True), store="generations"
    )
    assert audit["coverage"] == 1.0 and audit["stale"] == 0

    # Activation needs a built ANN index in the physical store.
    with pytest.raises(eg.GenerationError, match="ANN index"):
        await eg.activate_generation(conn, "g1", store="generations")
    built = await eg.build_generation_index(conn, "g1")
    assert built["ready"] and built["index"] == "idx_rag_emb_g1"
    await eg.activate_generation(conn, "g1", store="generations")

    rows = await search(conn, 3, DIM_A)
    assert rows[0]["source_row_id"] == "row-3"
    assert rows[0]["retrieval_backend"] == "postgres"
    assert rows[0]["index_generation"] == "g1"
    assert rows[0]["similarity"] == pytest.approx(1.0, abs=1e-3)


async def test_new_generation_coexists_and_rollback_restores_the_old_one(conn):
    await seed_g1(conn)
    await eg.build_generation_index(conn, "g1")
    await eg.activate_generation(conn, "g1", store="generations")

    # g2: a different model AND dimension, embeddings reversed so its nearest
    # neighbours differ from g1's — proof that results come from g2's rows.
    await eg.register_generation(
        conn,
        generation_id="g2",
        embedding_model="m2",
        embedding_dim=DIM_B,
        embedding_version=1,
    )
    cur = await conn.execute("SELECT id, content_hash FROM rag_chunks ORDER BY id")
    chunks = await cur.fetchall()
    partial = [(cid, vec(DIM_B, N - 1 - i), h) for i, (cid, h) in enumerate(chunks)][:6]
    assert await eg.write_embeddings(conn, "g2", partial) == 6

    # Half-built generation cannot be activated (coverage), nor without an index.
    with pytest.raises(eg.GenerationError, match="ANN index"):
        await eg.activate_generation(conn, "g2", store="generations")
    await eg.build_generation_index(conn, "g2")
    with pytest.raises(eg.GenerationError, match="coverage"):
        await eg.activate_generation(conn, "g2", store="generations")

    rest = [(cid, vec(DIM_B, N - 1 - i), h) for i, (cid, h) in enumerate(chunks)][6:]
    await eg.write_embeddings(conn, "g2", rest)
    # Wrong-dimension vectors can never enter a generation.
    with pytest.raises(eg.GenerationError, match="dims"):
        await eg.write_embeddings(conn, "g2", [(chunks[0][0], vec(DIM_A, 0), None)])

    result = await eg.activate_generation(conn, "g2", store="generations")
    assert result["previous_id"] == "g1"
    top_g2 = await search(conn, 3, DIM_B)
    assert top_g2[0]["source_row_id"] == f"row-{N - 1 - 3}"
    assert top_g2[0]["index_generation"] == "g2"

    # g1 was never touched while g2 was built and served.
    cur = await conn.execute(
        "SELECT count(*) FROM rag_chunk_embeddings WHERE generation_id='g1'"
    )
    assert (await cur.fetchone())[0] == N

    rolled = await eg.rollback_generation(conn, store="generations")
    assert rolled["generation_id"] == "g1"
    top_g1 = await search(conn, 3, DIM_A)
    assert top_g1[0]["source_row_id"] == "row-3"
    assert top_g1[0]["index_generation"] == "g1"
    with pytest.raises(eg.GenerationError, match="already"):
        await eg.rollback_generation(conn, store="generations")

    # Housekeeping: the failed generation can be dropped; the ACTIVE one cannot.
    with pytest.raises(eg.GenerationError, match="ACTIVE"):
        await eg.drop_generation_data(conn, "g1")
    # g2 stopped being active moments ago: other instances may still read it.
    with pytest.raises(eg.GenerationError, match="stopped being active"):
        await eg.drop_generation_data(conn, "g2")
    dropped = await eg.drop_generation_data(conn, "g2", grace_seconds=0)
    assert dropped["deleted_rows"] == N
    cur = await conn.execute("SELECT to_regclass('idx_rag_emb_g2')")
    assert (await cur.fetchone())[0] is None


async def test_rollback_target_cannot_be_dropped(conn):
    await seed_g1(conn)
    await eg.build_generation_index(conn, "g1")
    await eg.activate_generation(conn, "g1", store="generations")
    await eg.register_generation(
        conn,
        generation_id="g2",
        embedding_model="m2",
        embedding_dim=DIM_B,
        embedding_version=1,
    )
    cur = await conn.execute("SELECT id, content_hash FROM rag_chunks ORDER BY id")
    rows = [(cid, vec(DIM_B, i), h) for i, (cid, h) in enumerate(await cur.fetchall())]
    await eg.write_embeddings(conn, "g2", rows)
    await eg.build_generation_index(conn, "g2")
    await eg.activate_generation(conn, "g2", store="generations")
    with pytest.raises(eg.GenerationError, match="rollback target"):
        await eg.drop_generation_data(conn, "g1")


async def test_stale_embeddings_are_never_served_and_trigger_heals_them(conn):
    await seed_g1(conn)
    await eg.build_generation_index(conn, "g1")
    await eg.activate_generation(conn, "g1", store="generations")

    # Content changed but not re-embedded: the old vector describes old text.
    await conn.execute(
        "UPDATE rag_chunks SET content_hash = %s, "
        "content = 'rewritten' WHERE source_row_id = 'row-3'",
        (ai_content_hash("rewritten"),),
    )
    rows = await search(conn, 3, DIM_A)
    assert "row-3" not in [r["source_row_id"] for r in rows]
    audit = await eg.audit_generation_coverage(
        conn, await eg.get_generation(conn, "g1", extended=True), store="generations"
    )
    assert audit["stale"] == 1 and audit["coverage"] < 1.0

    # Re-embedding through the ordinary inline writer is mirrored automatically.
    await conn.execute(
        "UPDATE rag_chunks SET embedding = %s::vector WHERE source_row_id = 'row-3'",
        (lit(vec(DIM_A, 3)),),
    )
    rows = await search(conn, 3, DIM_A)
    assert rows[0]["source_row_id"] == "row-3"


async def test_hybrid_keyword_path_runs_and_respects_the_generation(conn):
    await seed_g1(conn)
    await eg.build_generation_index(conn, "g1")
    await eg.activate_generation(conn, "g1", store="generations")
    rows = await retrieval.similarity_search(
        conn,
        vec(DIM_A, 5),
        limit=3,
        filters={"team_id": "LG"},
        keyword="5",  # tsquery on the chunk number: matches only row-5
        settings=settings(),
    )
    assert rows and all(r["index_generation"] == "g1" for r in rows)
    assert rows[0]["source_row_id"] == "row-5"
    # A chunk with no fresh embedding in the active generation is invisible to
    # the keyword arm too (it could not be scored).
    await conn.execute(
        "DELETE FROM rag_chunk_embeddings WHERE generation_id='g1' AND chunk_id = "
        "(SELECT id FROM rag_chunks WHERE source_row_id='row-7')"
    )
    rows = await retrieval.similarity_search(
        conn,
        vec(DIM_A, 7),
        limit=20,
        filters={},
        keyword="7",
        settings=settings(),
    )
    assert "row-7" not in [r["source_row_id"] for r in rows]


async def test_query_uses_the_generations_partial_hnsw_index(conn):
    await seed_g1(conn)
    await eg.build_generation_index(conn, "g1")
    await eg.activate_generation(conn, "g1", store="generations")
    RecordingCursor.executed = []
    await search(conn, 3, DIM_A)
    sql, params = next(
        (q, p) for q, p in RecordingCursor.executed if "rag_chunk_embeddings" in str(q)
    )
    # Tiny tables make the planner's own choice meaningless (and stats-dependent).
    # Disabling explicit Sort leaves only an *ordered* ANN scan able to satisfy
    # ORDER BY .. LIMIT, so this asserts the join query CAN use the generation's
    # partial HNSW index (expression + predicate match), deterministically.
    await conn.execute("SET enable_seqscan = off")
    await conn.execute("SET enable_sort = off")
    cur = await conn.execute("EXPLAIN " + sql, params)
    plan = "\n".join(row[0] for row in await cur.fetchall())
    assert "idx_rag_emb_g1" in plan, plan


async def test_generations_mode_fails_closed(conn):
    await seed_g1(conn)  # registered but NOT active
    with pytest.raises(RetrievalContractViolation, match="no generation is ACTIVE"):
        await search(conn, 1, DIM_A)


async def test_inline_mode_is_unchanged(conn):
    for i in range(N):
        await insert_chunk(conn, i)
    rows = await retrieval.similarity_search(
        conn,
        vec(DIM_A, 4),
        limit=3,
        filters={"team_id": "LG"},
        settings=get_settings().model_copy(update={"rag_embedding_store": "inline"}),
    )
    assert rows[0]["source_row_id"] == "row-4"
    assert rows[0]["retrieval_backend"] == "postgres"
    assert rows[0]["index_generation"] is None


async def test_generation_ids_are_validated_tokens(conn):
    for bad in ("G1", "g 1", "g;drop", "-x", "a" * 41, ""):
        with pytest.raises(eg.GenerationError):
            await eg.register_generation(
                conn,
                generation_id=bad,
                embedding_model="m",
                embedding_dim=8,
                embedding_version=1,
            )
    with pytest.raises(eg.GenerationError, match="embedding_dim"):
        await eg.register_generation(
            conn,
            generation_id="big",
            embedding_model="m",
            embedding_dim=4001,
            embedding_version=1,
        )


async def test_real_ingest_upsert_keeps_the_active_generation_correct(conn):
    """Drive the project's own writer SQL (RAG_CHUNKS_UPSERT_SQL), not raw UPDATEs."""
    from app.core.rag_storage import RAG_CHUNKS_UPSERT_SQL, build_upsert_tuple

    await seed_g1(conn)
    await eg.build_generation_index(conn, "g1")
    await eg.activate_generation(conn, "g1", store="generations")

    def upsert(row_id, content, content_hash, embedding):
        fields = {
            "metadata": {},
            "source_type": "static",
            "source_uri": None,
            "topic_key": None,
            "content_hash": content_hash,
            "chunk_hash": content_hash,
            "embedding_model": "m1",
            "embedding_dim": DIM_A,
            "embedding_version": 1,
            "chunking_version": 1,
            "quality_score": 0.9,
        }
        return build_upsert_tuple(
            meta={},
            storage_fields=fields,
            season_year=2025,
            season_id=None,
            league_type_code=None,
            team_id="LG",
            player_id=None,
            source_table="team_summary",
            source_row_id=row_id,
            title="t",
            content=content,
            embedding_text=embedding,
        )

    # 1) Content changes and is re-embedded in the same write: mirrored, fresh.
    await conn.execute(
        RAG_CHUNKS_UPSERT_SQL,
        upsert(
            "row-3",
            "new text about baseball",
            ai_content_hash("new text about baseball"),
            lit(vec(DIM_A, 3)),
        ),
    )
    assert (await search(conn, 3, DIM_A))[0]["source_row_id"] == "row-3"

    # 2) Content changes but the write carries no embedding: the inline vector is
    #    cleared by the writer and the generation row is stale -> not served.
    await conn.execute(
        RAG_CHUNKS_UPSERT_SQL,
        upsert("row-3", "different again", ai_content_hash("different again"), None),
    )
    rows = await search(conn, 3, DIM_A)
    assert "row-3" not in [r["source_row_id"] for r in rows]
    audit = await eg.audit_generation_coverage(
        conn, await eg.get_generation(conn, "g1", extended=True), store="generations"
    )
    assert audit["coverage"] < 1.0

    # 3) A later embed pass (same content hash) restores it.
    await conn.execute(
        RAG_CHUNKS_UPSERT_SQL,
        upsert(
            "row-3",
            "different again",
            ai_content_hash("different again"),
            lit(vec(DIM_A, 3)),
        ),
    )
    assert (await search(conn, 3, DIM_A))[0]["source_row_id"] == "row-3"


class _Pool:
    """Minimal pool over the test connection (readiness only needs .connection)."""

    def __init__(self, conn):
        self._conn = conn

    def connection(self, timeout=None):
        conn = self._conn

        class _Ctx:
            async def __aenter__(self):
                return conn

            async def __aexit__(self, *exc):
                return False

        return _Ctx()


async def test_readiness_reflects_the_live_state_of_the_active_generation(conn):
    from app.core import rag_readiness

    cfg = settings()
    down = await rag_readiness._probe_postgres(_Pool(conn), cfg)
    assert down["rag_index"]["code"] == "RAG_GENERATION_NOT_ACTIVE"

    await seed_g1(conn)
    await eg.build_generation_index(conn, "g1")
    await eg.activate_generation(conn, "g1", store="generations")
    up = await rag_readiness._probe_postgres(_Pool(conn), cfg)
    assert up["rag_index"]["status"] == "UP" and up["rag_vector"]["status"] == "UP"
    assert up["rag_vector"]["generation"] == "g1"

    # Registry still says index_ready, but the index is gone: readiness must see it.
    await conn.execute("DROP INDEX idx_rag_emb_g1")
    broken = await rag_readiness._probe_postgres(_Pool(conn), cfg)
    assert broken["rag_index"]["code"] == "RAG_VECTOR_INDEX_NOT_READY"


# ─── concurrency: backfill vs live ingest ─────────────────────────────────────
import asyncio  # noqa: E402


async def _second_conn():
    return await psycopg.AsyncConnection.connect(URL, autocommit=False)


async def _gen_row(conn, source_row_id):
    cur = await conn.execute(
        """
        SELECT e.content_hash, e.embedding::text
        FROM rag_chunk_embeddings e JOIN rag_chunks r ON r.id = e.chunk_id
        WHERE e.generation_id = 'g1' AND r.source_row_id = %s
        """,
        (source_row_id,),
    )
    return await cur.fetchone()


async def test_backfill_does_not_overwrite_a_concurrent_newer_write(conn):
    """T1 backfill reads chunk A, T2 rewrites A and mirrors it (uncommitted),
    T1 reaches the write, T2 commits. The generation must end with T2's row."""
    for i in range(3):
        await insert_chunk(conn, i)
    await eg.register_generation(
        conn,
        generation_id="g1",
        embedding_model="m1",
        embedding_dim=DIM_A,
        embedding_version=1,
        mirror_inline=True,
    )
    await eg.backfill_from_inline(conn, "g1")  # gen rows now exist for all chunks

    writer = await _second_conn()
    try:
        # T2: crawler rewrites row-1 (new hash + new vector); trigger mirrors it,
        # but the transaction has not committed yet.
        await writer.execute(
            "UPDATE rag_chunks SET content_hash = 'hash-1-v2', "
            "embedding = %s::vector WHERE source_row_id = 'row-1'",
            (lit(vec(DIM_A, 900)),),
        )
        # T1: a backfill pass starts while T2 is in flight.
        # One pass only: extra passes would heal a stale overwrite after the fact and
        # hide that it happened. The guarantee is that it never happens.
        backfill = asyncio.create_task(
            eg.backfill_from_inline(conn, "g1", max_passes=1)
        )
        await asyncio.sleep(0.6)  # let it reach the contended row
        await writer.commit()
        await asyncio.wait_for(backfill, timeout=10)
    finally:
        await writer.close()

    # Checked immediately: a later healing pass would mask the race.
    h, emb = await _gen_row(conn, "row-1")
    assert h == "hash-1-v2", "backfill overwrote a newer generation row with stale data"
    cur = await conn.execute(
        "SELECT embedding::text FROM rag_chunks WHERE source_row_id = 'row-1'"
    )
    assert emb == (await cur.fetchone())[0], "hash and vector are mispaired"


async def test_locked_rows_are_skipped_reported_and_picked_up_next_run(conn):
    for i in range(4):
        await insert_chunk(conn, i)
    await eg.register_generation(
        conn,
        generation_id="g1",
        embedding_model="m1",
        embedding_dim=DIM_A,
        embedding_version=1,
        mirror_inline=True,
    )
    holder = await _second_conn()
    try:
        # A writer is mid-transaction on row-2 (row lock held, nothing committed).
        await holder.execute(
            "SELECT 1 FROM rag_chunks WHERE source_row_id = 'row-2' FOR UPDATE"
        )
        first = await eg.backfill_from_inline(conn, "g1", max_passes=2)
        assert first["copied"] == 3  # rows 0, 1, 3
        assert first["remaining"] == 1 and first["complete"] is False
        assert first["passes"] == 2  # retried, then gave up honestly
    finally:
        await holder.rollback()
        await holder.close()
    second = await eg.backfill_from_inline(conn, "g1")
    assert second["copied"] == 1 and second["complete"] is True


async def test_write_embeddings_is_compare_and_set_on_the_chunk_hash(conn):
    cid = await insert_chunk(conn, 0)
    await eg.register_generation(
        conn,
        generation_id="g2",
        embedding_model="m2",
        embedding_dim=DIM_B,
        embedding_version=1,
    )
    report: dict = {}
    current_hash = ai_content_hash("chunk number 0 about baseball")
    rewritten_hash = ai_content_hash("rewritten row 0")
    # Embedded from the current hash -> written.
    assert (
        await eg.write_embeddings(
            conn, "g2", [(cid, vec(DIM_B, 1), current_hash)], report=report
        )
        == 1
    )
    assert report == {"written": 1, "stale_skipped": 0}

    # The chunk is rewritten while a slow writer still holds the prior hash.
    await conn.execute(
        "UPDATE rag_chunks SET content_hash = %s, content = 'rewritten row 0' "
        "WHERE id = %s",
        (rewritten_hash, cid),
    )
    await eg.write_embeddings(conn, "g2", [(cid, vec(DIM_B, 2), rewritten_hash)])
    fresh = await conn.execute(
        "SELECT content_hash, embedding::text FROM rag_chunk_embeddings "
        "WHERE generation_id='g2' AND chunk_id=%s",
        (cid,),
    )
    fresh_row = await fresh.fetchone()
    assert fresh_row[0] == rewritten_hash

    report = {}
    assert (
        await eg.write_embeddings(
            conn, "g2", [(cid, vec(DIM_B, 3), current_hash)], report=report  # outdated
        )
        == 0
    )
    assert report == {"written": 0, "stale_skipped": 1}
    again = await conn.execute(
        "SELECT content_hash, embedding::text FROM rag_chunk_embeddings "
        "WHERE generation_id='g2' AND chunk_id=%s",
        (cid,),
    )
    assert await again.fetchone() == fresh_row  # the fresher row was not overwritten

    # Removed chunks are skipped instead of raising an FK error.
    report = {}
    await eg.write_embeddings(conn, "g2", [(10**9, vec(DIM_B, 4), "x")], report=report)
    assert report["stale_skipped"] == 1


async def test_backfill_under_concurrent_rewrites_never_mispairs_hash_and_vector(conn):
    import random

    n = 30
    for i in range(n):
        await insert_chunk(conn, i)
    await eg.register_generation(
        conn,
        generation_id="g1",
        embedding_model="m1",
        embedding_dim=DIM_A,
        embedding_version=1,
        mirror_inline=True,
    )
    writer = await psycopg.AsyncConnection.connect(URL, autocommit=True)
    rng = random.Random(7)
    done = asyncio.Event()

    async def rewrite():
        try:
            for k in range(250):
                i = rng.randrange(n)
                await writer.execute(
                    "UPDATE rag_chunks SET content_hash = %s, embedding = %s::vector "
                    "WHERE source_row_id = %s",
                    (f"h{i}-{k}", lit(vec(DIM_A, 1000 + k)), f"row-{i}"),
                )
        finally:
            done.set()

    async def backfill_loop():
        while not done.is_set():
            await eg.backfill_from_inline(conn, "g1", batch_size=4, max_passes=1)

    try:
        await asyncio.wait_for(asyncio.gather(rewrite(), backfill_loop()), timeout=60)
    finally:
        await writer.close()

    final = await eg.backfill_from_inline(conn, "g1", max_passes=5)
    assert final["complete"] is True and final["remaining"] == 0
    cur = await conn.execute("""
        SELECT count(*),
               count(*) FILTER (WHERE e.content_hash IS DISTINCT FROM r.content_hash),
               count(*) FILTER (WHERE e.embedding::text IS DISTINCT FROM r.embedding::text)
        FROM rag_chunks r
        LEFT JOIN rag_chunk_embeddings e
               ON e.chunk_id = r.id AND e.generation_id = 'g1'
        """)
    total, wrong_hash, wrong_vec = await cur.fetchone()
    assert total == n
    assert wrong_hash == 0 and wrong_vec == 0


async def test_a_request_keeps_one_generation_even_if_activation_lands_mid_request(
    conn,
):
    from app.core import request_scope

    await seed_g1(conn)
    await eg.build_generation_index(conn, "g1")
    await eg.activate_generation(conn, "g1", store="generations")
    await eg.register_generation(
        conn,
        generation_id="g2",
        embedding_model="m2",
        embedding_dim=DIM_B,
        embedding_version=1,
    )
    cur = await conn.execute("SELECT id, content_hash FROM rag_chunks ORDER BY id")
    rows = [
        (cid, vec(DIM_B, N - 1 - i), h)
        for i, (cid, h) in enumerate(await cur.fetchall())
    ]
    await eg.write_embeddings(conn, "g2", rows)
    await eg.build_generation_index(conn, "g2")

    cfg = settings(
        rag_generation_cache_ttl_s=0
    )  # no process cache: only the pin matters
    token = request_scope.begin_request_scope()
    try:
        first = await search(conn, 3, DIM_A, settings=cfg)
        # An operator activates g2 while this request is still retrieving.
        await eg.activate_generation(conn, "g2", store="generations")
        second = await search(
            conn, 3, DIM_A, settings=cfg
        )  # same request, e.g. multi-query
    finally:
        request_scope.end_request_scope(token)

    assert {r["index_generation"] for r in first + second} == {"g1"}  # never mixed
    assert second[0]["source_row_id"] == "row-3"

    # The next request (new scope) sees the new generation.
    token = request_scope.begin_request_scope()
    try:
        nxt = await search(conn, 3, DIM_B, settings=cfg)
    finally:
        request_scope.end_request_scope(token)
    assert nxt[0]["index_generation"] == "g2"
    assert nxt[0]["source_row_id"] == f"row-{N - 1 - 3}"


async def test_ttl_zero_sees_an_activation_made_elsewhere_immediately(conn):
    """A second process cannot be invalidated by us; with ttl=0 it needs no invalidation."""
    await seed_g1(conn)
    await eg.build_generation_index(conn, "g1")
    await eg.activate_generation(conn, "g1", store="generations")
    await eg.register_generation(
        conn,
        generation_id="g2",
        embedding_model="m2",
        embedding_dim=DIM_B,
        embedding_version=1,
    )
    cur = await conn.execute("SELECT id, content_hash FROM rag_chunks ORDER BY id")
    rows = [(cid, vec(DIM_B, i), h) for i, (cid, h) in enumerate(await cur.fetchall())]
    await eg.write_embeddings(conn, "g2", rows)
    await eg.build_generation_index(conn, "g2")

    cached = settings(rag_generation_cache_ttl_s=300)
    assert (await search(conn, 3, DIM_A, settings=cached))[0][
        "index_generation"
    ] == "g1"

    other = await psycopg.AsyncConnection.connect(URL, autocommit=True)
    try:
        # "Another instance" flips the pointer; this process's cache is not reset.
        await other.execute(
            "UPDATE rag_embedding_generations SET status='READY' WHERE generation_id='g1'"
        )
        await other.execute(
            "UPDATE rag_embedding_generations SET status='ACTIVE' WHERE generation_id='g2'"
        )
    finally:
        await other.close()

    stale = await search(conn, 3, DIM_A, settings=cached)
    assert stale[0]["index_generation"] == "g1"  # the documented lag window
    fresh = await search(
        conn, 3, DIM_B, settings=settings(rag_generation_cache_ttl_s=0)
    )
    assert fresh[0]["index_generation"] == "g2"  # ttl=0 closes it


async def test_activate_and_rollback_report_the_propagation_window(conn):
    await seed_g1(conn)
    await eg.build_generation_index(conn, "g1")
    out = await eg.activate_generation(conn, "g1", store="generations", cache_ttl_s=2)
    assert out["max_propagation_seconds"] == 2.0
    await eg.register_generation(
        conn,
        generation_id="g2",
        embedding_model="m2",
        embedding_dim=DIM_B,
        embedding_version=1,
    )
    cur = await conn.execute("SELECT id, content_hash FROM rag_chunks ORDER BY id")
    await eg.write_embeddings(
        conn,
        "g2",
        [(c, vec(DIM_B, i), h) for i, (c, h) in enumerate(await cur.fetchall())],
    )
    await eg.build_generation_index(conn, "g2")
    await eg.activate_generation(conn, "g2", store="generations")
    back = await eg.rollback_generation(conn, store="generations", cache_ttl_s=7)
    assert back["max_propagation_seconds"] == 7.0
