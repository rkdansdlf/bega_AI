"""D-10 regression suite: embedding fingerprint stamp reconciliation, query model
verification, request-scope pinning, CAS stale-skip, and TTL=0 propagation.

Covers the 6 regression cases specified in the 2026-12-07 cross-repository RAG
audit (§5) without requiring a live PostgreSQL instance.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

from app.core import embedding_generations as eg
from app.core import request_scope, retrieval
from app.core.rag_storage import content_hash as ai_content_hash
from app.core.retrieval_contract import RetrievalContractViolation
from scripts import manage_embedding_generation as cli

MODEL_BARE = "perplexity/pplx-embed-v1-4b"
MODEL_QUALIFIED = f"openrouter:{MODEL_BARE}"
OTHER_MODEL_SAME_DIM = "openai:text-embedding-3-small"
DIM = 1536
TARGET_VERSION = 2
META_FP = f"{MODEL_BARE}:{DIM}:rag-v1"


def _make_chunk(
    chunk_id: int,
    *,
    meta_fp: Optional[str] = None,
    embedding_model: Optional[str] = None,
    embedding_dim: Optional[int] = None,
    embedding_version: Optional[int] = None,
    vector_dim: int = DIM,
    content: Optional[str] = None,
    is_active: bool = True,
) -> Dict[str, Any]:
    body = content or f"chunk content {chunk_id}"
    meta: Dict[str, Any] = {}
    if meta_fp is not None:
        meta["embedding_fingerprint"] = meta_fp
    return {
        "id": chunk_id,
        "title": f"title {chunk_id}",
        "content": body,
        "content_hash": ai_content_hash(body),
        "source_table": "markdown_docs",
        "source_row_id": f"doc-{chunk_id}",
        "season_year": 2026,
        "team_id": "LG",
        "player_id": None,
        "meta": meta,
        "metadata": {},
        "similarity": 0.9 - chunk_id * 0.01,
        "is_active": is_active,
        "embedding": [0.01] * vector_dim,
        "embedding_model": embedding_model,
        "embedding_dim": embedding_dim,
        "embedding_version": embedding_version,
    }


def _four_quadrant_corpus() -> List[Dict[str, Any]]:
    return [
        # meta_only (matching vector_dim) -> eligible for backfill
        _make_chunk(1, meta_fp=META_FP),
        # meta_only (wrong vector_dim) -> MUST NOT be backfilled
        _make_chunk(2, meta_fp=META_FP, vector_dim=768),
        # column_only -> already stamped, kept as-is
        _make_chunk(
            3,
            embedding_model=MODEL_BARE,
            embedding_dim=DIM,
            embedding_version=TARGET_VERSION,
        ),
        # both -> already stamped, kept as-is
        _make_chunk(
            4,
            meta_fp=META_FP,
            embedding_model=MODEL_BARE,
            embedding_dim=DIM,
            embedding_version=TARGET_VERSION,
        ),
        # neither -> unstamped, MUST NOT be guessed or backfilled
        _make_chunk(5),
    ]


class _FakeStampCursor:
    def __init__(self, rows: Optional[List[Any]] = None, rowcount: int = 0) -> None:
        self._rows = rows or []
        self.rowcount = rowcount

    async def fetchone(self) -> Any:
        return self._rows[0] if self._rows else None

    async def fetchall(self) -> List[Any]:
        return list(self._rows)

    async def __aenter__(self) -> _FakeStampCursor:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False


class _FakeStampDB:
    """In-memory fake DB implementing D-10 stamp audit, backfill, search, and CAS."""

    def __init__(self, chunks: List[Dict[str, Any]]) -> None:
        self.chunks = chunks
        self.generations: Dict[str, Dict[str, Any]] = {}
        self.chunk_embeddings: Dict[tuple[str, int], Dict[str, Any]] = {}
        self.executed: List[tuple[str, Any]] = []
        self.cursor_calls = 0

    @staticmethod
    def _effective_meta(row: Dict[str, Any]) -> Dict[str, Any]:
        return row["metadata"] if row.get("metadata") else row.get("meta") or {}

    @staticmethod
    def _has_meta(row: Dict[str, Any]) -> bool:
        fp = _FakeStampDB._effective_meta(row).get("embedding_fingerprint")
        return isinstance(fp, str) and bool(fp.strip())

    @staticmethod
    def _has_col(row: Dict[str, Any]) -> bool:
        return (
            row.get("embedding_model") is not None
            and row.get("embedding_dim") is not None
            and row.get("embedding_version") is not None
        )

    def _active_embedded(self) -> List[Dict[str, Any]]:
        return [
            row
            for row in self.chunks
            if row.get("is_active", True) and row.get("embedding") is not None
        ]

    def _backfill_matches(
        self, row: Dict[str, Any], expected_dim: int, fingerprints: List[str]
    ) -> bool:
        if not row.get("is_active", True) or row.get("embedding") is None:
            return False
        if len(row["embedding"]) != expected_dim:
            return False
        if self._has_col(row):
            return False
        fp = self._effective_meta(row).get("embedding_fingerprint")
        return isinstance(fp, str) and fp in fingerprints

    def _exec_sync(self, sql: str, params: Any = None) -> _FakeStampCursor:
        norm = " ".join(sql.split())
        self.executed.append((norm, params))

        if "FROM rag_embedding_generations" in norm and "status = 'ACTIVE'" in norm:
            rows = [
                (
                    (
                        g["generation_id"],
                        g["embedding_model"],
                        g["embedding_dim"],
                        g["embedding_version"],
                        g["status"],
                        g.get("mirror_inline", False),
                        g.get("index_ready", False),
                    )
                    if "mirror_inline" in norm
                    else (
                        g["generation_id"],
                        g["embedding_model"],
                        g["embedding_dim"],
                        g["embedding_version"],
                        g["status"],
                    )
                )
                for g in self.generations.values()
                if g["status"] == "ACTIVE"
            ]
            return _FakeStampCursor(rows)

        if "FROM rag_embedding_generations" in norm and "generation_id = %s" in norm:
            g = self.generations.get(params[0])
            if g is None:
                return _FakeStampCursor([])
            row = (
                (
                    g["generation_id"],
                    g["embedding_model"],
                    g["embedding_dim"],
                    g["embedding_version"],
                    g["status"],
                    g.get("mirror_inline", False),
                    g.get("index_ready", False),
                )
                if "mirror_inline" in norm
                else (
                    g["generation_id"],
                    g["embedding_model"],
                    g["embedding_dim"],
                    g["embedding_version"],
                    g["status"],
                )
            )
            return _FakeStampCursor([row])

        if "INSERT INTO rag_chunk_embeddings" in norm:
            generation_id, _vec_lit, chunk_id, expected_hash, _expected_hash2 = params
            chunk = next((r for r in self.chunks if r["id"] == int(chunk_id)), None)
            if chunk is None:
                return _FakeStampCursor([], rowcount=0)
            if expected_hash is not None and chunk.get("content_hash") != expected_hash:
                return _FakeStampCursor([], rowcount=0)
            self.chunk_embeddings[(generation_id, int(chunk_id))] = {
                "embedding": _vec_lit,
                "content_hash": chunk.get("content_hash"),
            }
            return _FakeStampCursor([], rowcount=1)

        if "AS meta_only" in norm and "AS column_only" in norm:
            rows = self._active_embedded()
            meta_only = sum(
                1 for r in rows if self._has_meta(r) and not self._has_col(r)
            )
            column_only = sum(
                1 for r in rows if not self._has_meta(r) and self._has_col(r)
            )
            both = sum(1 for r in rows if self._has_meta(r) and self._has_col(r))
            neither = sum(
                1 for r in rows if not self._has_meta(r) and not self._has_col(r)
            )
            return _FakeStampCursor(
                [(len(rows), meta_only, column_only, both, neither)]
            )

        if (
            norm.startswith("SELECT count(*) FROM rag_chunks WHERE")
            and "ANY(%s)" in norm
        ):
            expected_dim, fingerprints = params
            count = sum(
                1
                for r in self.chunks
                if self._backfill_matches(r, int(expected_dim), list(fingerprints))
            )
            return _FakeStampCursor([(count,)])

        if norm.startswith("WITH batch AS") and "UPDATE rag_chunks r" in norm:
            (
                expected_dim,
                fingerprints,
                last_id,
                limit,
                model,
                set_dim,
                version,
            ) = params
            batch = sorted(
                (
                    r
                    for r in self.chunks
                    if r["id"] > int(last_id)
                    and self._backfill_matches(r, int(expected_dim), list(fingerprints))
                ),
                key=lambda r: r["id"],
            )[: int(limit)]
            if not batch:
                return _FakeStampCursor([(None, 0)])
            for r in batch:
                r["embedding_model"] = model
                r["embedding_dim"] = int(set_dim)
                r["embedding_version"] = int(version)
            return _FakeStampCursor([(batch[-1]["id"], len(batch))])

        if "FROM rag_chunks" in norm and "similarity" in norm:
            rows = [r for r in self._active_embedded()]
            if (
                "embedding_model = %s AND embedding_dim = %s AND embedding_version = %s"
                in norm
            ):
                # params: [vec, suppressed_table, model, dim, version, vec, limit]
                gate_model, gate_dim, gate_version = params[-5], params[-4], params[-3]
                rows = [
                    r
                    for r in rows
                    if r.get("embedding_model") == gate_model
                    and r.get("embedding_dim") == gate_dim
                    and r.get("embedding_version") == gate_version
                ]
            return _FakeStampCursor([dict(r) for r in rows])

        return _FakeStampCursor([])

    async def execute(self, sql: str, params: Any = None) -> _FakeStampCursor:
        return self._exec_sync(sql, params)

    def cursor(self, row_factory: Any = None) -> Any:
        db = self
        db.cursor_calls += 1

        class _Cursor:
            def __init__(self) -> None:
                self._last = _FakeStampCursor([])

            async def execute(self, sql: str, params: Any = None) -> None:
                self._last = db._exec_sync(sql, params)

            async def fetchall(self) -> List[Any]:
                return await self._last.fetchall()

            async def fetchone(self) -> Any:
                return await self._last.fetchone()

            async def __aenter__(self) -> _Cursor:
                return self

            async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
                return False

        return _Cursor()


@pytest.fixture(autouse=True)
def _reset_generation_cache_and_mocks(monkeypatch: pytest.MonkeyPatch) -> Any:
    eg.reset_active_cache()

    async def _exists(*_args: Any, **_kwargs: Any) -> bool:
        return True

    async def _no_session(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def _has_index_status(*_args: Any, **_kwargs: Any) -> bool:
        return False

    monkeypatch.setattr(retrieval, "_rag_chunks_exists", _exists)
    monkeypatch.setattr(retrieval, "_ensure_pgvector_session", _no_session)
    monkeypatch.setattr(retrieval, "rag_chunks_has_index_status", _has_index_status)
    yield
    eg.reset_active_cache()


def _settings(**overrides: Any) -> SimpleNamespace:
    base: Dict[str, Any] = {
        "rag_embedding_store": "inline",
        "rag_generation_gate_enabled": False,
        "rag_generation_cache_ttl_s": 0.0,
        "rag_retrieval_active_filter_enabled": True,
        "retrieval_statement_timeout_ms": 1000,
        "ai_vector_quantization": "none",
        "embed_dim": DIM,
        "embed_provider": "openrouter",
        "openrouter_embed_model": MODEL_BARE,
        "embed_model": None,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def _seed_active(
    db: _FakeStampDB,
    generation_id: str = "g1",
    model: str = MODEL_BARE,
    dim: int = DIM,
    version: int = TARGET_VERSION,
) -> None:
    db.generations = {
        generation_id: {
            "generation_id": generation_id,
            "embedding_model": model,
            "embedding_dim": dim,
            "embedding_version": version,
            "status": "ACTIVE",
            "mirror_inline": True,
            "index_ready": True,
        }
    }


# --- ① Gate ON drops meta-only and unstamped rows (audit §5 hazard) ----------
@pytest.mark.asyncio
async def test_gate_on_drops_meta_only_and_unstamped_rows() -> None:
    db = _FakeStampDB(_four_quadrant_corpus())
    _seed_active(db)

    gate_off = await retrieval.similarity_search(
        db,
        [0.01] * DIM,
        limit=10,
        settings=_settings(rag_generation_gate_enabled=False),
        embedding_model=MODEL_QUALIFIED,
    )
    gate_on = await retrieval.similarity_search(
        db,
        [0.01] * DIM,
        limit=10,
        settings=_settings(rag_generation_gate_enabled=True),
        embedding_model=MODEL_QUALIFIED,
    )

    assert [row["id"] for row in gate_off] == [1, 2, 3, 4, 5]
    # Before backfill, meta-only (1, 2) and unstamped (5) rows are silently dropped.
    assert [row["id"] for row in gate_on] == [3, 4]


# --- ② Stamp unification restores gate ON/OFF recall parity ------------------
@pytest.mark.asyncio
async def test_stamp_unification_restores_gate_on_off_recall_parity() -> None:
    db = _FakeStampDB(_four_quadrant_corpus())
    _seed_active(db)

    before = await eg.audit_inline_stamp_coverage(db)
    assert before == {
        "total": 5,
        "meta_only": 2,
        "column_only": 1,
        "both": 1,
        "neither": 1,
    }

    dry = await eg.backfill_column_stamps_from_meta(
        db,
        expected_model=MODEL_BARE,
        expected_dim=DIM,
        target_version=TARGET_VERSION,
        dry_run=True,
    )
    assert dry["dry_run"] is True
    assert dry["candidates"] == 1  # id=1 only; id=2 has mismatched vector_dim=768
    assert dry["updated"] == 0
    assert db.chunks[0]["embedding_model"] is None  # no mutation during dry-run

    applied = await eg.backfill_column_stamps_from_meta(
        db,
        expected_model=MODEL_BARE,
        expected_dim=DIM,
        target_version=TARGET_VERSION,
        batch_size=1,
        dry_run=False,
    )
    assert applied["dry_run"] is False
    assert applied["updated"] == 1
    assert applied["batches"] == 1

    # id=1 promoted; id=2 (wrong dim) and id=5 (neither) remain unstamped.
    after = await eg.audit_inline_stamp_coverage(db)
    assert after == {
        "total": 5,
        "meta_only": 1,
        "column_only": 1,
        "both": 2,
        "neither": 1,
    }
    assert db.chunks[1]["embedding_model"] is None
    assert db.chunks[4]["embedding_model"] is None

    # Across the valid, stamped corpus (ids 1, 3, 4), gate ON and OFF return the exact same set.
    valid_db = _FakeStampDB([db.chunks[0], db.chunks[2], db.chunks[3]])
    _seed_active(valid_db)
    gate_off = await retrieval.similarity_search(
        valid_db,
        [0.01] * DIM,
        limit=10,
        settings=_settings(rag_generation_gate_enabled=False),
        embedding_model=MODEL_QUALIFIED,
    )
    gate_on = await retrieval.similarity_search(
        valid_db,
        [0.01] * DIM,
        limit=10,
        settings=_settings(rag_generation_gate_enabled=True),
        embedding_model=MODEL_QUALIFIED,
    )
    assert (
        [row["id"] for row in gate_on] == [row["id"] for row in gate_off] == [1, 3, 4]
    )


# --- ③ Same-dimension different-model query vector rejected ------------------
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "store,gate_enabled",
    [
        ("inline", False),
        ("inline", True),
        ("generations", False),
    ],
)
async def test_same_dim_different_model_query_vector_rejected(
    store: str, gate_enabled: bool
) -> None:
    db = _FakeStampDB(_four_quadrant_corpus())
    _seed_active(db)
    settings = _settings(
        rag_embedding_store=store,
        rag_generation_gate_enabled=gate_enabled,
    )

    with pytest.raises(RetrievalContractViolation, match="does not match"):
        await retrieval.similarity_search(
            db,
            [0.01] * DIM,
            limit=3,
            settings=settings,
            embedding_model=OTHER_MODEL_SAME_DIM,
        )
    # Fail-closed BEFORE opening any search cursor.
    assert db.cursor_calls == 0

    with pytest.raises(RetrievalContractViolation, match="does not match"):
        await retrieval.similarity_search_with_fallback(
            db,
            [0.01] * DIM,
            limit=3,
            settings=settings,
            embedding_model=OTHER_MODEL_SAME_DIM,
        )
    assert db.cursor_calls == 0


@pytest.mark.asyncio
async def test_provider_prefix_equivalence_and_wrong_dim_under_active_generation() -> (
    None
):
    db = _FakeStampDB(
        [
            _make_chunk(
                1,
                embedding_model=MODEL_BARE,
                embedding_dim=DIM,
                embedding_version=TARGET_VERSION,
            )
        ]
    )
    _seed_active(db)

    # Provider-qualified query model matches bare generation model.
    eg.verify_query_embedding_compatibility(
        [0.01] * DIM,
        query_embedding_model=MODEL_QUALIFIED,
        generation=eg.Generation("g1", MODEL_BARE, DIM, TARGET_VERSION, "ACTIVE"),
    )

    # Wrong vector dimension is rejected when an active generation is pinned.
    with pytest.raises(RetrievalContractViolation, match="dimension"):
        await retrieval.similarity_search(
            db,
            [0.01] * 768,
            limit=3,
            settings=_settings(rag_generation_gate_enabled=True),
            embedding_model=MODEL_QUALIFIED,
        )
    assert db.cursor_calls == 0


# --- ④ Request scope pins generation across mid-request switch ---------------
@pytest.mark.asyncio
@pytest.mark.parametrize("store", ["inline", "generations"])
async def test_request_scope_pins_generation_across_mid_request_switch(
    store: str,
) -> None:
    db = _FakeStampDB(
        [
            _make_chunk(
                1,
                embedding_model=MODEL_BARE,
                embedding_dim=DIM,
                embedding_version=TARGET_VERSION,
            )
        ]
    )
    _seed_active(db, "g1", MODEL_BARE, DIM, TARGET_VERSION)
    settings = _settings(
        rag_embedding_store=store,
        rag_generation_gate_enabled=True,
        rag_generation_cache_ttl_s=0.0,
    )

    token = request_scope.begin_request_scope()
    try:
        first_batch = await asyncio.gather(
            retrieval.resolve_retrieval_generation(db, settings),
            retrieval.resolve_retrieval_generation(db, settings),
        )
        # Flip ACTIVE generation mid-request from g1 -> g2.
        _seed_active(db, "g2", MODEL_BARE, DIM, TARGET_VERSION)
        eg.reset_active_cache()
        later = await retrieval.resolve_retrieval_generation(db, settings)
    finally:
        request_scope.end_request_scope(token)

    assert [g.generation_id for g in first_batch] == ["g1", "g1"]
    assert later.generation_id == "g1"

    # Next request observes g2.
    next_token = request_scope.begin_request_scope()
    try:
        after_switch = await retrieval.resolve_retrieval_generation(db, settings)
    finally:
        request_scope.end_request_scope(next_token)
    assert after_switch.generation_id == "g2"


# --- ⑤ generations write_embeddings CAS skips stale content_hash -------------
@pytest.mark.asyncio
async def test_generations_write_embeddings_cas_skips_stale_content_hash() -> None:
    fresh_chunk = _make_chunk(10, content="fresh chunk body")
    stale_chunk = _make_chunk(11, content="rewritten after embedding started")
    db = _FakeStampDB([fresh_chunk, stale_chunk])
    db.generations = {
        "g2": {
            "generation_id": "g2",
            "embedding_model": MODEL_BARE,
            "embedding_dim": DIM,
            "embedding_version": 3,
            "status": "BUILDING",
            "mirror_inline": False,
            "index_ready": False,
        }
    }
    report: Dict[str, int] = {}
    written = await eg.write_embeddings(
        db,
        "g2",
        [
            (10, [0.1] * DIM, fresh_chunk["content_hash"]),
            (11, [0.2] * DIM, ai_content_hash("old content before rewrite")),
        ],
        report=report,
    )

    assert written == 1
    assert report == {"written": 1, "stale_skipped": 1}
    assert ("g2", 10) in db.chunk_embeddings
    assert ("g2", 11) not in db.chunk_embeddings


# --- ⑥ TTL=0 reflects latest active generation on every lookup ---------------
@pytest.mark.asyncio
async def test_ttl_zero_reflects_latest_active_generation_every_lookup() -> None:
    db = _FakeStampDB([])
    _seed_active(db, "g1")

    ttl_zero = _settings(
        rag_generation_gate_enabled=True,
        rag_generation_cache_ttl_s=0.0,
    )
    assert (
        await retrieval.resolve_retrieval_generation(db, ttl_zero)
    ).generation_id == "g1"

    _seed_active(db, "g2")
    assert (
        await retrieval.resolve_retrieval_generation(db, ttl_zero)
    ).generation_id == "g2"

    # Contrast: positive TTL keeps serving cached g2 until cache reset.
    ttl_cached = _settings(
        rag_generation_gate_enabled=True,
        rag_generation_cache_ttl_s=60.0,
    )
    eg.reset_active_cache()
    assert (
        await retrieval.resolve_retrieval_generation(db, ttl_cached)
    ).generation_id == "g2"
    _seed_active(db, "g3")
    assert (
        await retrieval.resolve_retrieval_generation(db, ttl_cached)
    ).generation_id == "g2"
    eg.reset_active_cache()
    assert (
        await retrieval.resolve_retrieval_generation(db, ttl_cached)
    ).generation_id == "g3"


# --- Pure helper & CLI coverage ----------------------------------------------
def test_stamp_helpers_and_cli_parsing() -> None:
    assert eg.normalize_embedding_model_name(MODEL_QUALIFIED) == MODEL_BARE
    assert eg.normalize_embedding_model_name(MODEL_BARE) == MODEL_BARE
    assert eg.embedding_models_match(MODEL_QUALIFIED, MODEL_BARE) is True
    assert eg.embedding_models_match(OTHER_MODEL_SAME_DIM, MODEL_BARE) is False

    assert eg.parse_meta_embedding_fingerprint(META_FP) == (MODEL_BARE, DIM, "rag-v1")
    assert eg.parse_meta_embedding_fingerprint(f"{MODEL_QUALIFIED}:{DIM}:rag-v1") == (
        MODEL_QUALIFIED,
        DIM,
        "rag-v1",
    )
    assert eg.parse_meta_embedding_fingerprint("invalid") is None
    assert eg.parse_meta_embedding_fingerprint(f"{MODEL_BARE}:0:rag-v1") is None
    assert eg.parse_meta_embedding_fingerprint(f"{MODEL_BARE}:abc:rag-v1") is None

    parser = cli.build_parser()
    assert parser.parse_args(["audit-stamps"]).cmd == "audit-stamps"
    dry_args = parser.parse_args(
        ["backfill-stamps", "--model", MODEL_BARE, "--dim", str(DIM)]
    )
    assert dry_args.cmd == "backfill-stamps"
    assert dry_args.apply is False
    assert dry_args.version == 2
    apply_args = parser.parse_args(
        ["backfill-stamps", "--model", MODEL_BARE, "--dim", str(DIM), "--apply"]
    )
    assert apply_args.apply is True
