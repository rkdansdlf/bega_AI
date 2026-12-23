-- Build rag_chunks_next beside rag_chunks, with content_tsv, so the live table
-- and its HNSW index stay untouched. See docs/runbooks/pgvector_rag_cutover.md.
--
-- psql -X -v ON_ERROR_STOP=1 -v build_mem=1600MB -f 01_build.sql
-- Fails if rag_chunks_next already exists; inspect and drop it by hand first.
\if :{?build_mem}
\else
  \set build_mem 256MB
\endif
\timing on
SET search_path = public, extensions;
SET statement_timeout = 0;
SET lock_timeout = '5s';
SET max_parallel_maintenance_workers = 0;
SET maintenance_work_mem = :'build_mem';

BEGIN;
CREATE TABLE rag_chunks_next (
    LIKE rag_chunks INCLUDING DEFAULTS INCLUDING CONSTRAINTS INCLUDING STORAGE INCLUDING COMMENTS
);
ALTER TABLE rag_chunks_next
    ADD COLUMN content_tsv tsvector
        GENERATED ALWAYS AS (to_tsvector('simple', coalesce(content, ''))) STORED;

-- Fill metadata and embedding_dim here so migration 005 has no rows to rewrite.
-- embedding_model stays as it is: its provenance is not recorded.
INSERT INTO rag_chunks_next (
    id, season_year, season_id, league_type_code, team_id, player_id,
    source_table, source_row_id, title, content, embedding, meta, created_at,
    updated_at, document_type, game_date, published_at, source_url, language,
    content_hash, index_version, index_status, indexed_at, metadata, source_type,
    source_uri, topic_key, chunk_hash, embedding_model, embedding_dim,
    embedding_version, chunking_version, quality_score, is_active, valid_from,
    valid_to, expires_at
)
SELECT
    id, season_year, season_id, league_type_code, team_id, player_id,
    source_table, source_row_id, title, content, embedding, meta, created_at,
    updated_at, document_type, game_date, published_at, source_url, language,
    content_hash, index_version, index_status, indexed_at,
    CASE WHEN metadata IS NULL OR metadata = '{}'::jsonb THEN meta ELSE metadata END,
    source_type, coalesce(source_uri, source_url), topic_key, chunk_hash,
    embedding_model,
    CASE WHEN embedding IS NULL THEN embedding_dim ELSE 1536 END,
    embedding_version, chunking_version, quality_score, is_active, valid_from,
    valid_to, expires_at
FROM rag_chunks
ORDER BY id;
COMMIT;

ALTER TABLE rag_chunks_next ADD CONSTRAINT rag_chunks_next_pkey PRIMARY KEY (id);
CREATE UNIQUE INDEX next_uq_rag_chunks_source ON rag_chunks_next (source_table, source_row_id);
CREATE INDEX next_idx_rag_chunks_content_hash ON rag_chunks_next (content_hash);
CREATE INDEX next_idx_rag_chunks_document_type ON rag_chunks_next (document_type);
CREATE INDEX next_idx_rag_chunks_game_date ON rag_chunks_next (game_date);
CREATE INDEX next_idx_rag_chunks_index_status ON rag_chunks_next (index_status);
CREATE INDEX next_idx_rag_chunks_index_version ON rag_chunks_next (index_version);
CREATE INDEX next_idx_rag_chunks_league_type_code ON rag_chunks_next (league_type_code);
CREATE INDEX next_idx_rag_chunks_player_id ON rag_chunks_next (player_id);
CREATE INDEX next_idx_rag_chunks_season_year ON rag_chunks_next (season_year);
CREATE INDEX next_idx_rag_chunks_source_table ON rag_chunks_next (source_table);
CREATE INDEX next_idx_rag_chunks_team_id ON rag_chunks_next (team_id);
CREATE INDEX next_idx_rag_chunks_content_tsv ON rag_chunks_next USING gin (content_tsv);
CREATE INDEX next_idx_rag_chunks_metadata ON rag_chunks_next USING gin (metadata);
CREATE INDEX next_idx_rag_chunks_embedding_hnsw ON rag_chunks_next
    USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)
    WHERE embedding IS NOT NULL;
ALTER TABLE rag_chunks_next ENABLE ROW LEVEL SECURITY;
ANALYZE rag_chunks_next;

SELECT count(*) AS rows, count(embedding) AS embedded, count(content_tsv) AS with_tsv
FROM rag_chunks_next;
