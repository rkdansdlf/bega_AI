from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import pytest

from app.core import retrieval
from app.core.retrieval import (
    _RRF_K_BY_INTENT,
    _resolve_rrf_k,
    record_retrieval_event,
    similarity_search,
)
from app.core.retrieval_contract import RetrievalContractViolation


class _DummyCursor:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.executed: list[tuple[str, list[Any] | None]] = []

    async def execute(
        self, query: str, params: list[Any] | tuple[Any, ...] | None = None
    ):
        if params is None:
            self.executed.append((str(query), None))
        else:
            self.executed.append((str(query), list(params)))

    async def fetchall(self):
        return self.rows

    async def fetchone(self):
        if not self.executed:
            return None
        query, _ = self.executed[-1]
        if "information_schema.tables" in query and "rag_chunks" in query:
            return (True,)
        return None

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


def _assert_rows_preserved(result, rows) -> None:
    """Source columns are untouched; the shared retrieval contract keys are added."""
    assert len(result) == len(rows)
    for got, want in zip(result, rows):
        assert {key: got[key] for key in want} == want
        assert got["retrieval_backend"] == "postgres"
        for key in ("season_year", "team_id", "player_id", "index_generation"):
            assert key in got


class _DummyConnection:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.last_cursor: _DummyCursor | None = None

    def cursor(self, row_factory=None):  # noqa: ANN001
        self.last_cursor = _DummyCursor(self.rows)
        return self.last_cursor


class _RaisingEventCursor(_DummyCursor):
    async def execute(
        self, query: str, params: list[Any] | tuple[Any, ...] | None = None
    ):
        await super().execute(query, params)
        if "INSERT INTO rag_retrieval_events" in query:
            raise RuntimeError("synthetic private search query sentinel")


class _RaisingEventConnection(_DummyConnection):
    def cursor(self, row_factory=None):  # noqa: ANN001
        self.last_cursor = _RaisingEventCursor(self.rows)
        return self.last_cursor


@pytest.mark.asyncio
async def test_similarity_search_hybrid_rrf_uses_union_and_stable_param_order() -> None:
    rows = [
        {
            "id": 1,
            "title": "sample",
            "content": "sample content",
            "source_table": "markdown_docs",
            "source_row_id": "m:1",
            "meta": {},
            "similarity": 0.8,
            "keyword_rank_val": 0.2,
            "combined_score": 0.03,
        }
    ]
    conn = _DummyConnection(rows)
    embedding = [0.1, 0.2, 0.3]
    keyword = "KIA MVP"
    filters = {"season_year": 2025, "meta.league": "정규시즌"}

    result = await similarity_search(
        conn,
        embedding,
        limit=5,
        filters=filters,
        keyword=keyword,
    )

    _assert_rows_preserved(result, rows)
    assert conn.last_cursor is not None
    # _ensure_pgvector_session uses its own cursor (SET search_path + SET ivfflat.probes).
    # The main-query cursor only sees: SET LOCAL statement_timeout + the SELECT.
    assert len(conn.last_cursor.executed) == 2

    timeout_sql, _ = conn.last_cursor.executed[0]
    assert "SET LOCAL statement_timeout = 8000;" in timeout_sql

    sql, params = conn.last_cursor.executed[1]
    expected_vector = "[0.10000000,0.20000000,0.30000000]"
    assert "keyword_query AS" in sql
    assert "candidates AS" in sql
    assert "UNION" in sql
    assert "source_table <> %s" in sql
    assert "COALESCE(is_active, true) = true" in sql
    assert "(expires_at IS NULL OR expires_at > now())" in sql
    assert "(valid_from IS NULL OR valid_from <= now())" in sql
    assert "(valid_to IS NULL OR valid_to > now())" in sql
    assert "metadata->>%s = %s" in sql
    assert "ORDER BY combined_score DESC, similarity DESC" in sql
    assert params == [
        keyword,
        expected_vector,
        "game_inning_scores",
        2025,
        "league",
        "정규시즌",
        5,
        "game_inning_scores",
        2025,
        "league",
        "정규시즌",
        5,
        expected_vector,
        5,
    ]


@pytest.mark.asyncio
async def test_similarity_search_without_keyword_keeps_vector_path() -> None:
    rows = [
        {
            "id": 7,
            "title": "vector-only",
            "content": "vector content",
            "source_table": "player_season_batting",
            "source_row_id": "b:7",
            "meta": {},
            "similarity": 0.9,
        }
    ]
    conn = _DummyConnection(rows)
    embedding = [0.4, 0.5, 0.6]

    result = await similarity_search(
        conn,
        embedding,
        limit=3,
        filters={"season_year": 2025},
        keyword=None,
    )

    _assert_rows_preserved(result, rows)
    assert conn.last_cursor is not None
    assert len(conn.last_cursor.executed) == 2

    timeout_sql, _ = conn.last_cursor.executed[0]
    assert "SET LOCAL statement_timeout = 8000;" in timeout_sql

    sql, params = conn.last_cursor.executed[1]
    expected_vector = "[0.40000000,0.50000000,0.60000000]"
    assert "keyword_query AS" not in sql
    assert "candidates AS" not in sql
    assert "source_table <> %s" in sql
    assert "COALESCE(is_active, true) = true" in sql
    assert "(expires_at IS NULL OR expires_at > now())" in sql
    assert "(valid_from IS NULL OR valid_from <= now())" in sql
    assert "(valid_to IS NULL OR valid_to > now())" in sql
    assert "ORDER BY embedding::halfvec(1536) <=> %s::halfvec(1536) ASC" in sql
    assert params == [expected_vector, "game_inning_scores", 2025, expected_vector, 3]


@pytest.mark.asyncio
async def test_similarity_search_internal_opt_in_allows_game_inning_scores() -> None:
    rows = [
        {
            "id": 9,
            "title": "inning-box",
            "content": "inning box content",
            "source_table": "game_inning_scores",
            "source_row_id": "id=9",
            "meta": {},
            "similarity": 0.7,
        }
    ]
    conn = _DummyConnection(rows)
    embedding = [0.7, 0.8, 0.9]

    result = await similarity_search(
        conn,
        embedding,
        limit=2,
        filters={"season_year": 2025, "_include_game_inning_scores": True},
        keyword=None,
    )

    _assert_rows_preserved(result, rows)
    assert conn.last_cursor is not None

    timeout_sql, _ = conn.last_cursor.executed[0]
    assert "SET LOCAL statement_timeout = 8000;" in timeout_sql

    sql, params = conn.last_cursor.executed[1]
    expected_vector = "[0.70000000,0.80000000,0.90000000]"
    assert "source_table <> %s" not in sql
    assert params == [expected_vector, 2025, expected_vector, 2]


@pytest.mark.asyncio
async def test_similarity_search_internal_exclude_source_tables_appends_filters() -> (
    None
):
    rows = [
        {
            "id": 11,
            "title": "flow-only",
            "content": "flow content",
            "source_table": "game",
            "source_row_id": "game_id=20250501LGHH0",
            "meta": {},
            "similarity": 0.6,
        }
    ]
    conn = _DummyConnection(rows)
    embedding = [0.9, 0.1, 0.2]

    result = await similarity_search(
        conn,
        embedding,
        limit=2,
        filters={
            "season_year": 2025,
            "_exclude_source_tables": ["game_flow_summary"],
        },
        keyword=None,
    )

    _assert_rows_preserved(result, rows)
    assert conn.last_cursor is not None

    timeout_sql, _ = conn.last_cursor.executed[0]
    assert "SET LOCAL statement_timeout = 8000;" in timeout_sql

    sql, params = conn.last_cursor.executed[1]
    expected_vector = "[0.90000000,0.10000000,0.20000000]"
    assert sql.count("source_table <> %s") == 2
    assert params == [
        expected_vector,
        "game_inning_scores",
        "game_flow_summary",
        2025,
        expected_vector,
        2,
    ]


@pytest.mark.asyncio
async def test_similarity_search_internal_source_table_filter_is_parameterized() -> (
    None
):
    rows = [
        {
            "id": 12,
            "source_table": "kbo_regulations",
            "source_row_id": "r:12",
            "similarity": 0.8,
        }
    ]
    conn = _DummyConnection(rows)

    result = await similarity_search(
        conn,
        [0.2, 0.3, 0.4],
        limit=2,
        filters={"source_table_in": ["kbo_regulations", "markdown_docs"]},
    )

    _assert_rows_preserved(result, rows)
    assert conn.last_cursor is not None
    sql, params = conn.last_cursor.executed[1]
    assert "source_table_in = %s" not in sql
    assert "source_table = ANY(%s)" in sql
    assert params == [
        "[0.20000000,0.30000000,0.40000000]",
        "game_inning_scores",
        ["kbo_regulations", "markdown_docs"],
        "[0.20000000,0.30000000,0.40000000]",
        2,
    ]


@pytest.mark.asyncio
async def test_record_retrieval_event_inserts_best_effort_payload() -> None:
    conn = _DummyConnection([])

    await record_retrieval_event(
        conn,
        user_query="김도영 홈런",
        intent="stat",
        rewritten_queries=["김도영 home_runs"],
        metadata_filter={"season_year": 2025},
        retrieved_chunk_ids=[1, 2],
        selected_chunk_ids=[1],
        scores=[{"id": 1, "similarity": 0.9}],
        latency_ms=123,
        success=True,
        error_type=None,
    )

    assert conn.last_cursor is not None
    insert_sql, params = conn.last_cursor.executed[-1]
    assert "INSERT INTO rag_retrieval_events" in insert_sql
    assert params[0] == "김도영 홈런"
    assert params[1] == "stat"
    assert '"season_year": 2025' in params[3]


@pytest.mark.asyncio
async def test_record_retrieval_event_swallows_failure_without_logging_query(
    caplog,
) -> None:
    conn = _RaisingEventConnection([])

    with caplog.at_level(logging.WARNING, logger="app.core.retrieval"):
        await record_retrieval_event(
            conn,
            user_query="synthetic query",
            intent="stat",
            rewritten_queries=[],
            metadata_filter={},
            retrieved_chunk_ids=[],
            selected_chunk_ids=[],
            scores=[],
            latency_ms=1,
            success=False,
            error_type="db_unavailable",
        )

    assert conn.last_cursor is not None
    assert any(
        "INSERT INTO rag_retrieval_events" in query
        for query, _params in conn.last_cursor.executed
    )
    assert "RuntimeError" in caplog.text
    assert "synthetic private search query sentinel" not in caplog.text


@pytest.mark.asyncio
async def test_vector_index_detection_logs_exception_type_without_message(
    monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    sentinel = "synthetic private database connection detail"

    class _UnavailableConnection:
        def cursor(self):
            raise RuntimeError(sentinel)

    monkeypatch.setattr(retrieval, "_detected_vector_index", None)

    with caplog.at_level(logging.DEBUG, logger="app.core.retrieval"):
        index = await retrieval._detect_active_index(_UnavailableConnection())

    assert index == "ivfflat"
    assert "RuntimeError" in caplog.text
    assert sentinel not in caplog.text


# ── RRF k intent-aware 테스트 ─────────────────────────────────────────────────


def test_resolve_rrf_k_player_profile_returns_30() -> None:
    assert _resolve_rrf_k("player_profile") == 30


def test_resolve_rrf_k_stats_lookup_returns_40() -> None:
    assert _resolve_rrf_k("stats_lookup") == 40


def test_resolve_rrf_k_comparison_returns_50() -> None:
    assert _resolve_rrf_k("comparison") == 50


def test_resolve_rrf_k_unknown_intent_returns_60() -> None:
    assert _resolve_rrf_k("unknown") == 60


def test_resolve_rrf_k_empty_string_returns_60() -> None:
    assert _resolve_rrf_k("") == 60


def test_rrf_k_by_intent_dict_covers_expected_intents() -> None:
    """_RRF_K_BY_INTENT에 player_profile, stats_lookup, comparison 세 키가 있어야 한다."""
    assert set(_RRF_K_BY_INTENT.keys()) == {
        "player_profile",
        "stats_lookup",
        "comparison",
    }


@pytest.mark.parametrize("lookup_failure", ["raises", "missing"])
@pytest.mark.asyncio
async def test_similarity_search_fails_closed_when_active_generation_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    lookup_failure: str,
) -> None:
    async def chunks_exist(*_args: Any, **_kwargs: Any) -> bool:
        return True

    async def no_session_setup(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def active_generation(*_args: Any, **_kwargs: Any) -> Any:
        if lookup_failure == "raises":
            raise RuntimeError("synthetic registry unavailable")
        return None

    monkeypatch.setattr("app.core.retrieval._rag_chunks_exists", chunks_exist)
    monkeypatch.setattr("app.core.retrieval._ensure_pgvector_session", no_session_setup)
    monkeypatch.setattr("app.core.retrieval.get_active_generation", active_generation)
    connection = _DummyConnection(
        [
            {
                "id": 999,
                "title": "stale synthetic generation",
                "content": "stale synthetic generation",
                "source_table": "markdown_docs",
                "source_row_id": "synthetic-stale",
                "meta": {},
                "similarity": 0.99,
            }
        ]
    )
    settings = SimpleNamespace(
        rag_embedding_store="inline",
        rag_generation_gate_enabled=True,
        rag_generation_cache_ttl_s=0,
        rag_retrieval_active_filter_enabled=True,
        retrieval_statement_timeout_ms=1000,
    )

    with pytest.raises(RetrievalContractViolation, match="active generation"):
        await similarity_search(
            connection,
            [0.1, 0.2, 0.3],
            limit=1,
            settings=settings,
        )

    assert connection.last_cursor is None


@pytest.mark.asyncio
async def test_similarity_search_filters_by_resolved_active_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def chunks_exist(*_args: Any, **_kwargs: Any) -> bool:
        return True

    async def no_session_setup(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def active_generation(*_args: Any, **_kwargs: Any) -> Any:
        return SimpleNamespace(
            generation_id="active-synthetic-v2",
            signature=("synthetic-model-v2", 3, 2),
        )

    monkeypatch.setattr("app.core.retrieval._rag_chunks_exists", chunks_exist)
    monkeypatch.setattr("app.core.retrieval._ensure_pgvector_session", no_session_setup)
    monkeypatch.setattr("app.core.retrieval.get_active_generation", active_generation)
    rows = [
        {
            "id": 1,
            "title": "active synthetic generation",
            "content": "active synthetic generation",
            "source_table": "markdown_docs",
            "source_row_id": "synthetic-active",
            "meta": {},
            "similarity": 0.8,
        }
    ]
    connection = _DummyConnection(rows)
    settings = SimpleNamespace(
        rag_embedding_store="inline",
        rag_generation_gate_enabled=True,
        rag_generation_cache_ttl_s=0,
        rag_retrieval_active_filter_enabled=False,
        retrieval_statement_timeout_ms=1000,
    )

    result = await similarity_search(
        connection,
        [0.1, 0.2, 0.3],
        limit=1,
        settings=settings,
    )

    _assert_rows_preserved(result, rows)
    assert result[0]["index_generation"] == "active-synthetic-v2"
    assert connection.last_cursor is not None
    sql, params = connection.last_cursor.executed[-1]
    assert "embedding_model = %s" in sql
    assert "embedding_dim = %s" in sql
    assert "embedding_version = %s" in sql
    assert params == [
        "[0.10000000,0.20000000,0.30000000]",
        "game_inning_scores",
        "synthetic-model-v2",
        3,
        2,
        "[0.10000000,0.20000000,0.30000000]",
        1,
    ]


@pytest.mark.parametrize("physical_store", [False, True])
@pytest.mark.asyncio
async def test_exact_term_fallback_cannot_reexpose_inactive_or_expired_chunks(
    monkeypatch: pytest.MonkeyPatch,
    physical_store: bool,
) -> None:
    from app.tools.document_query import DOCUMENT_SOURCE_TABLES, DocumentQueryTool

    generation = (
        SimpleNamespace(generation_id="active-synthetic-v2") if physical_store else None
    )

    async def resolve_generation(*_args: Any, **_kwargs: Any) -> Any:
        return generation

    monkeypatch.setattr(
        "app.tools.document_query.resolve_retrieval_generation", resolve_generation
    )

    class Cursor:
        def __init__(self) -> None:
            self.query: str | None = None
            self.params: list[Any] | None = None

        async def execute(self, query: str, params: list[Any]) -> None:
            self.query = str(query)
            self.params = list(params)

        async def fetchall(self) -> list[dict[str, Any]]:
            return [
                {
                    "id": 7,
                    "title": "Synthetic term",
                    "content": "Synthetic term definition",
                    "source_table": "markdown_docs",
                    "source_row_id": "synthetic-term-7",
                    "meta": {},
                }
            ]

        async def __aenter__(self) -> Cursor:
            return self

        async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
            return False

    class Connection:
        def __init__(self) -> None:
            self.last_cursor: Cursor | None = None

        def cursor(self, row_factory: Any = None) -> Cursor:
            self.last_cursor = Cursor()
            return self.last_cursor

    connection = Connection()
    settings = SimpleNamespace(
        rag_embedding_store="generations" if physical_store else "inline",
        # The exact-term path must enforce lifecycle checks even if the optional
        # filter on the ordinary vector path has been disabled.
        rag_retrieval_active_filter_enabled=False,
    )
    tool = DocumentQueryTool(connection, settings=settings)

    result = await tool._search_exact_term_documents(
        connection, "syntheticterm", limit=4
    )

    assert [row["source_row_id"] for row in result] == ["synthetic-term-7"]
    assert connection.last_cursor is not None
    sql = connection.last_cursor.query
    assert sql is not None
    prefix = "r." if physical_store else ""
    assert f"COALESCE({prefix}is_active, true) = true" in sql
    assert f"({prefix}expires_at IS NULL OR {prefix}expires_at > now())" in sql
    assert f"({prefix}valid_from IS NULL OR {prefix}valid_from <= now())" in sql
    assert f"({prefix}valid_to IS NULL OR {prefix}valid_to > now())" in sql
    assert f"{prefix}source_table = ANY(%s)" in sql

    if physical_store:
        assert "JOIN rag_chunk_embeddings e" in sql
        assert generation is not None
    expected_params: list[Any] = [list(DOCUMENT_SOURCE_TABLES)]
    if physical_store:
        expected_params.insert(0, "active-synthetic-v2")
    expected_params.extend(["%syntheticterm%"] * 3)
    expected_params.append(4)
    assert connection.last_cursor.params == expected_params
