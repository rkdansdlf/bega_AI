"""Real PostgreSQL + pgvector integration tests for the RAG retrieval lifecycle contract.

Skipped unless ``TEST_PGVECTOR_URL`` points at a disposable PostgreSQL+pgvector
database with ``app/db/schema.sql`` and migrations 005/007/009/010 applied.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
import pytest_asyncio

psycopg = pytest.importorskip("psycopg")

from app.config import get_settings  # noqa: E402
from app.core import retrieval  # noqa: E402
from app.core.rag_storage import content_hash  # noqa: E402
from app.tools.document_query import DocumentQueryTool  # noqa: E402
from app.tools.regulation_query import RegulationQueryTool  # noqa: E402

URL = os.getenv("TEST_PGVECTOR_URL")
pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(not URL, reason="TEST_PGVECTOR_URL not set"),
]

MIGRATION_010 = (
    Path(__file__).resolve().parents[1]
    / "app"
    / "db"
    / "migrations"
    / "010_rag_chunks_index_status.sql"
)


def _unit_vec(dim: int = 1536, hot: int = 0) -> list[float]:
    vec = [0.0] * dim
    vec[hot % dim] = 1.0
    return vec


def _vec_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.8f}" for x in vec) + "]"


@pytest_asyncio.fixture
async def pg_conn():
    async with await psycopg.AsyncConnection.connect(URL, autocommit=True) as conn:
        await conn.execute(MIGRATION_010.read_text(encoding="utf-8"))
        await conn.execute(
            "TRUNCATE rag_chunk_embeddings, rag_embedding_generation_events, "
            "rag_embedding_generations, rag_chunks RESTART IDENTITY CASCADE"
        )
        retrieval._rag_chunks_table_exists = None
        retrieval._rag_chunks_index_status_exists = None
        retrieval._rag_chunks_index_status_checked_at = 0.0
        retrieval._rag_chunks_index_status_check_failed_until = 0.0
        yield conn
        retrieval._rag_chunks_index_status_exists = None


async def _insert_chunk(
    conn: Any,
    *,
    source_row_id: str,
    title: str = "FA 보상선수 규정",
    content: str = "FA 보상선수 지명과 보호선수 20명 규정 안내",
    source_table: str = "kbo_regulations",
    index_status: str | None = "ACTIVE",
    is_active: bool | None = True,
    valid_from: datetime | None = None,
    valid_to: datetime | None = None,
    expires_at: datetime | None = None,
    meta: dict[str, Any] | None = None,
) -> int:
    payload_meta = dict(meta or {"regulation_code": "01-1", "category": "player"})
    cur = await conn.execute(
        """
        INSERT INTO rag_chunks (
            source_table, source_row_id, title, content, content_hash,
            embedding, meta, metadata, index_status, is_active,
            valid_from, valid_to, expires_at
        ) VALUES (
            %s, %s, %s, %s, %s,
            %s::vector, %s::jsonb, %s::jsonb, %s, %s,
            %s, %s, %s
        )
        RETURNING id
        """,
        (
            source_table,
            source_row_id,
            title,
            content,
            content_hash(content),
            _vec_literal(_unit_vec(1536, 0)),
            json.dumps(payload_meta, ensure_ascii=False),
            json.dumps(payload_meta, ensure_ascii=False),
            index_status,
            is_active,
            valid_from,
            valid_to,
            expires_at,
        ),
    )
    row = await cur.fetchone()
    assert row is not None
    return int(row[0])


async def test_pgvector_lifecycle_contract_across_all_search_paths(pg_conn) -> None:
    now = datetime.now(timezone.utc)

    id_active = await _insert_chunk(
        pg_conn, source_row_id="row-active", index_status="ACTIVE"
    )
    id_indexed = await _insert_chunk(
        pg_conn, source_row_id="row-indexed", index_status="INDEXED"
    )
    id_legacy_null = await _insert_chunk(
        pg_conn,
        source_row_id="row-legacy-null",
        index_status=None,
        is_active=None,
    )
    id_boundary_valid = await _insert_chunk(
        pg_conn,
        source_row_id="row-boundary-valid",
        valid_from=now - timedelta(seconds=1),
        valid_to=now + timedelta(minutes=10),
        expires_at=now + timedelta(minutes=10),
    )

    # Non-retrievable lifecycle states & boundary violations
    await _insert_chunk(pg_conn, source_row_id="row-pending", index_status="PENDING")
    await _insert_chunk(pg_conn, source_row_id="row-deleted", index_status="DELETED")
    await _insert_chunk(pg_conn, source_row_id="row-purged", index_status="PURGED")
    await _insert_chunk(
        pg_conn, source_row_id="row-tombstoned", index_status="TOMBSTONED"
    )
    await _insert_chunk(
        pg_conn, source_row_id="row-delete-pending", index_status="DELETE_PENDING"
    )
    await _insert_chunk(pg_conn, source_row_id="row-stale", index_status="STALE")
    await _insert_chunk(
        pg_conn, source_row_id="row-reindex", index_status="REINDEX_REQUIRED"
    )
    await _insert_chunk(pg_conn, source_row_id="row-inactive", is_active=False)
    await _insert_chunk(
        pg_conn,
        source_row_id="row-valid-to-expired",
        valid_to=now - timedelta(seconds=5),
    )
    await _insert_chunk(
        pg_conn,
        source_row_id="row-expires-expired",
        expires_at=now - timedelta(seconds=5),
    )
    await _insert_chunk(
        pg_conn,
        source_row_id="row-valid-from-future",
        valid_from=now + timedelta(minutes=10),
    )
    await _insert_chunk(
        pg_conn,
        source_row_id="row-partial-tombstone-meta",
        index_status="ACTIVE",
        is_active=True,
        meta={"regulation_code": "01-1", "kbo_cleanup_tombstoned": True},
    )

    expected = {id_active, id_indexed, id_legacy_null, id_boundary_valid}
    settings = get_settings().model_copy(update={"rag_embedding_store": "inline"})

    # 1) Vector-only similarity search
    vec_rows = await retrieval.similarity_search(
        pg_conn,
        _unit_vec(1536, 0),
        limit=20,
        keyword=None,
        settings=settings,
    )
    assert {row["id"] for row in vec_rows} == expected

    # 2) Hybrid RRF vector + keyword search
    hybrid_rows = await retrieval.similarity_search(
        pg_conn,
        _unit_vec(1536, 0),
        limit=20,
        keyword="보상선수",
        settings=settings,
    )
    assert {row["id"] for row in hybrid_rows} == expected

    # 3) Document exact-term fallback
    doc_tool = DocumentQueryTool(
        pg_conn, settings=SimpleNamespace(embed_provider="local")  # type: ignore[arg-type]
    )
    doc_rows = await doc_tool._search_exact_term_documents(
        pg_conn, "보상선수 규정", limit=20
    )
    assert {row["id"] for row in doc_rows} == expected

    # 4) Regulation text search & category search
    reg_tool = RegulationQueryTool(pg_conn)
    reg_rows, _ = await reg_tool._search_regulation_once(pg_conn, "보상선수", limit=20)
    assert reg_rows is not None
    assert {row["id"] for row in reg_rows} == expected

    cat_rows = await reg_tool._get_regulation_by_category_once(
        pg_conn, "player", limit=20
    )
    assert cat_rows is not None
    assert {row["id"] for row in cat_rows} == expected


async def test_pgvector_partial_commit_tombstone_and_reactivation_lifecycle(
    pg_conn,
) -> None:
    settings = get_settings().model_copy(update={"rag_embedding_store": "inline"})
    reg_tool = RegulationQueryTool(pg_conn)
    doc_tool = DocumentQueryTool(
        pg_conn, settings=SimpleNamespace(embed_provider="local")  # type: ignore[arg-type]
    )

    # Step 1: Partial commit inserts PENDING chunk -> must NOT be exposed anywhere.
    chunk_id = await _insert_chunk(
        pg_conn,
        source_row_id="row-lifecycle",
        title="ABS 판정 규정",
        content="자동 투구 판정 시스템 ABS 스트라이크존 규정",
        index_status="PENDING",
        is_active=True,
        meta={"regulation_code": "ABS-1", "category": "game"},
    )
    assert (
        await retrieval.similarity_search(
            pg_conn, _unit_vec(1536, 0), limit=5, settings=settings
        )
        == []
    )
    assert (
        await doc_tool._search_exact_term_documents(pg_conn, "abs 규정", limit=5) == []
    )
    assert await reg_tool._validate_regulation_reference_once(pg_conn, "ABS-1") is None

    # Step 2: Publish completes -> ACTIVE -> retrievable across every path.
    await pg_conn.execute(
        "UPDATE rag_chunks SET index_status = 'ACTIVE' WHERE id = %s",
        (chunk_id,),
    )
    assert [
        r["id"]
        for r in await retrieval.similarity_search(
            pg_conn, _unit_vec(1536, 0), limit=5, settings=settings
        )
    ] == [chunk_id]
    assert [
        r["id"]
        for r in await doc_tool._search_exact_term_documents(
            pg_conn, "abs 규정", limit=5
        )
    ] == [chunk_id]
    validated = await reg_tool._validate_regulation_reference_once(pg_conn, "ABS-1")
    assert validated is not None and validated["id"] == chunk_id

    # Step 3: Tombstone (DELETED + is_active=false + valid_to + meta flag) -> blocked everywhere.
    await pg_conn.execute(
        """
        UPDATE rag_chunks
        SET index_status = 'DELETED',
            is_active = false,
            valid_to = now() - interval '1 second',
            meta = meta || '{"kbo_cleanup_tombstoned": true}'::jsonb
        WHERE id = %s
        """,
        (chunk_id,),
    )
    assert (
        await retrieval.similarity_search(
            pg_conn, _unit_vec(1536, 0), limit=5, settings=settings
        )
        == []
    )
    assert (
        await doc_tool._search_exact_term_documents(pg_conn, "abs 규정", limit=5) == []
    )
    assert await reg_tool._validate_regulation_reference_once(pg_conn, "ABS-1") is None

    # Step 4: Legitimate reactivation clears tombstone & restores ACTIVE -> retrievable again.
    await pg_conn.execute(
        """
        UPDATE rag_chunks
        SET index_status = 'ACTIVE',
            is_active = true,
            valid_to = NULL,
            meta = meta - 'kbo_cleanup_tombstoned'
        WHERE id = %s
        """,
        (chunk_id,),
    )
    assert [
        r["id"]
        for r in await retrieval.similarity_search(
            pg_conn, _unit_vec(1536, 0), limit=5, settings=settings
        )
    ] == [chunk_id]
    assert [
        r["id"]
        for r in await doc_tool._search_exact_term_documents(
            pg_conn, "abs 규정", limit=5
        )
    ] == [chunk_id]
    reactivated_val = await reg_tool._validate_regulation_reference_once(
        pg_conn, "ABS-1"
    )
    assert reactivated_val is not None and reactivated_val["id"] == chunk_id


async def test_migration_010_is_idempotent_on_real_postgres(pg_conn) -> None:
    sql = MIGRATION_010.read_text(encoding="utf-8")
    await pg_conn.execute(sql)
    await pg_conn.execute(sql)
    cur = await pg_conn.execute("""
        SELECT data_type, column_default
        FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'rag_chunks'
          AND column_name = 'index_status'
        """)
    row = await cur.fetchone()
    assert row is not None
    assert "character varying" in str(row[0]).lower()
    assert "ACTIVE" in str(row[1])


async def test_game_status_queries_on_real_postgres(pg_conn) -> None:
    """Verify completed/draw aggregation and scheduled/unresolved exclusion on live PG16."""
    from app.tools.database_query import DatabaseQueryTool
    from app.tools.team_code_resolver import TeamCodeResolver

    # game/player_basic column names and types follow contracts/baseball-schema/:
    # player_id is INTEGER while the game starter columns store player names.
    await pg_conn.execute("""
        DROP TABLE IF EXISTS game, player_basic;
        CREATE TABLE IF NOT EXISTS kbo_seasons (
            season_id integer PRIMARY KEY,
            season_year integer NOT NULL,
            league_type_code integer NOT NULL
        );
        CREATE TABLE IF NOT EXISTS teams (
            team_id text PRIMARY KEY,
            team_name text NOT NULL,
            franchise_id integer
        );
        CREATE TABLE player_basic (
            player_id integer PRIMARY KEY,
            name varchar(100) NOT NULL,
            team varchar(50)
        );
        CREATE TABLE IF NOT EXISTS team_standings_daily (
            standings_date date NOT NULL,
            team_code text NOT NULL,
            games_played integer,
            wins integer,
            losses integer,
            draws integer,
            win_pct numeric,
            games_behind numeric,
            run_differential integer
        );
        CREATE TABLE game (
            game_id varchar(20) PRIMARY KEY,
            game_date date NOT NULL,
            season_id integer REFERENCES kbo_seasons(season_id),
            home_team varchar(20) NOT NULL,
            away_team varchar(20) NOT NULL,
            home_score integer,
            away_score integer,
            winning_team varchar(20),
            home_pitcher varchar(30),
            away_pitcher varchar(30),
            game_status varchar(32),
            is_dummy boolean DEFAULT false
        );
        TRUNCATE team_standings_daily, game, player_basic, teams, kbo_seasons CASCADE;
        INSERT INTO kbo_seasons (season_id, season_year, league_type_code)
        VALUES (250, 2025, 0), (260, 2026, 0);
        INSERT INTO teams (team_id, team_name, franchise_id)
        VALUES ('HH', '한화 이글스', 1), ('LG', 'LG 트윈스', 2);
        INSERT INTO player_basic (player_id, name, team)
        VALUES (76715, '류현진', '한화');
        INSERT INTO game (
            game_id, game_date, season_id, home_team, away_team,
            home_score, away_score, winning_team, home_pitcher, away_pitcher, game_status
        ) VALUES
            ('20250401LGHH0', '2025-04-01', 250, 'LG', 'HH', 1, 4, 'HH', NULL, '류현진', 'COMPLETED'),
            ('20260401HHLG0', '2026-04-01', 260, 'HH', 'LG', 5, 2, 'HH', '류현진', NULL, 'COMPLETED'),
            ('20260407HHLG0', '2026-04-07', 260, 'HH', 'LG', 3, 3, NULL, '류현진', NULL, 'DRAW'),
            ('20260413HHLG0', '2026-04-13', 260, 'HH', 'LG', NULL, NULL, NULL, '류현진', NULL, 'SCHEDULED'),
            ('20260414HHLG0', '2026-04-14', 260, 'HH', 'LG', NULL, NULL, NULL, '류현진', NULL, 'UNRESOLVED_MISSING'),
            ('20260415HHLG0', '2026-04-15', 260, 'HH', 'LG', 1, 0, NULL, '류현진', NULL, 'LIVE'),
            ('20260416HHLG0', '2026-04-16', 260, 'HH', 'LG', NULL, NULL, NULL, '류현진', NULL, 'CANCELLED');
        """)

    async def _noop() -> None:
        return None

    tool = DatabaseQueryTool.__new__(DatabaseQueryTool)
    tool.connection = pg_conn
    tool.team_resolver = TeamCodeResolver()
    tool._ensure_team_mappings_loaded = _noop  # type: ignore[assignment]
    tool.get_team_name = lambda code, _year=None: str(code)  # type: ignore[assignment]
    tool.get_team_variants = lambda team, _year=None: [team]  # type: ignore[assignment]
    tool.get_game_team_code = lambda team, _year=None: team  # type: ignore[assignment]
    tool._canonical_team_expr = lambda col: col  # type: ignore[assignment]
    tool._is_regular_analysis_team = lambda _team: True  # type: ignore[assignment]
    tool._record_team_query_result = lambda *_a, **_k: None  # type: ignore[assignment]

    pitcher = await tool.get_pitcher_starting_win_rate("류현진", 2026)
    assert pitcher["found"] is True
    assert pitcher["error"] is None
    assert pitcher["stats"]["total_starts"] == 2
    assert pitcher["stats"]["team_wins"] == 1
    assert pitcher["stats"]["team_losses"] == 0
    assert pitcher["stats"]["no_decision"] == 1
    assert pitcher["team"] == "한화"

    away_start = await tool.get_pitcher_starting_win_rate("류현진", 2025)
    assert away_start["error"] is None
    assert away_start["stats"]["total_starts"] == 1
    assert away_start["stats"]["team_wins"] == 1

    home_wr = await tool.get_team_leaderboard("home_win_rate", 2026, "batting", limit=5)
    assert home_wr["found"] is True
    assert home_wr["error"] is None
    assert home_wr["leaderboard"][0]["team_name"] == "한화 이글스"
    assert home_wr["leaderboard"][0]["details"]["games"] == 2
    assert home_wr["leaderboard"][0]["details"]["wins"] == 1

    rank = await tool.get_team_season_rank("HH", 2026)
    assert rank["found"] is True
    assert rank["wins"] == 1
    assert rank["losses"] == 0
    assert rank["draws"] == 1


async def test_pgvector_physical_generations_coexist_activate_and_rollback(
    pg_conn,
) -> None:
    """Exercise blue/green generation switching on real pgvector tables/indexes."""
    from app.core import embedding_generations as generations

    suffix = uuid4().hex[:10]
    blue_id = f"test-{suffix}-blue"
    green_id = f"test-{suffix}-green"
    generation_ids = [blue_id, green_id]
    chunk_ids: list[int] = []
    generations.reset_active_cache()

    try:
        registry_count = await pg_conn.execute(
            "SELECT count(*) FROM rag_embedding_generations"
        )
        assert (
            int((await registry_count.fetchone())[0]) == 0
        ), "TEST_PGVECTOR_URL must point to a fresh disposable database"

        await generations.register_generation(
            pg_conn,
            generation_id=blue_id,
            embedding_model="physical-blue-test",
            embedding_dim=1536,
            embedding_version=1,
            mirror_inline=True,
        )

        contents = [
            "physical generation fixture alpha",
            "physical generation fixture bravo",
        ]
        for index, content in enumerate(contents):
            chunk_id = await _insert_chunk(
                pg_conn,
                source_row_id=f"{suffix}-{index}",
                title="Physical generation fixture",
                content=content,
                source_table="test_generation_documents",
                meta={"test_case": "physical_generation_cutover"},
            )
            chunk_ids.append(chunk_id)
            await pg_conn.execute(
                """
                UPDATE rag_chunks
                SET embedding_model = %s,
                    embedding_dim = 1536,
                    embedding_version = 1,
                    embedding = embedding
                WHERE id = %s
                """,
                ("physical-blue-test", chunk_id),
            )

        await generations.build_generation_index(pg_conn, blue_id)
        blue_activation = await generations.activate_generation(
            pg_conn,
            blue_id,
            min_coverage=1.0,
            store=generations.STORE_GENERATIONS,
        )
        assert blue_activation["audit"]["matching"] == len(chunk_ids)

        await generations.register_generation(
            pg_conn,
            generation_id=green_id,
            embedding_model="physical-green-test",
            embedding_dim=1536,
            embedding_version=2,
        )
        written = await generations.write_embeddings(
            pg_conn,
            green_id,
            [
                (chunk_id, _unit_vec(1536, index + 1), content_hash(content))
                for index, (chunk_id, content) in enumerate(
                    zip(chunk_ids, contents, strict=True)
                )
            ],
        )
        assert written == len(chunk_ids)
        await generations.build_generation_index(pg_conn, green_id)

        green_activation = await generations.activate_generation(
            pg_conn,
            green_id,
            min_coverage=1.0,
            store=generations.STORE_GENERATIONS,
        )
        assert green_activation["previous_id"] == blue_id
        assert green_activation["audit"]["matching"] == len(chunk_ids)

        coexistence = await pg_conn.execute(
            """
            SELECT generation_id, count(*)
            FROM rag_chunk_embeddings
            WHERE generation_id = ANY(%s)
            GROUP BY generation_id
            """,
            (generation_ids,),
        )
        assert dict(await coexistence.fetchall()) == {
            blue_id: len(chunk_ids),
            green_id: len(chunk_ids),
        }

        rollback = await generations.rollback_generation(
            pg_conn, store=generations.STORE_GENERATIONS
        )
        assert rollback["generation_id"] == blue_id
        assert rollback["audit"]["coverage"] == 1.0
        active = await generations.get_active_generation(
            pg_conn, use_cache=False, extended=True
        )
        assert active is not None and active.generation_id == blue_id

        statuses = await pg_conn.execute(
            """
            SELECT generation_id, status, index_ready
            FROM rag_embedding_generations
            WHERE generation_id = ANY(%s)
            """,
            (generation_ids,),
        )
        assert dict(
            (row[0], (row[1], row[2])) for row in await statuses.fetchall()
        ) == {
            blue_id: ("ACTIVE", True),
            green_id: ("RETIRED", True),
        }
    finally:
        await pg_conn.execute(
            "DELETE FROM rag_embedding_generation_events "
            "WHERE generation_id = ANY(%s) OR previous_id = ANY(%s)",
            (generation_ids, generation_ids),
        )
        if chunk_ids:
            await pg_conn.execute(
                "DELETE FROM rag_chunks WHERE id = ANY(%s)", (chunk_ids,)
            )
        for generation_id in generation_ids:
            index_name = generations.index_name_for(generation_id)
            await pg_conn.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {index_name}")
        await pg_conn.execute(
            "DELETE FROM rag_embedding_generations WHERE generation_id = ANY(%s)",
            (generation_ids,),
        )
        generations.reset_active_cache()
