-- rag_chunks.index_status: chunk lifecycle shared with KBO_playwright indexer.
--
-- Authoritative retrieval contract:
--   Only ACTIVE and INDEXED (plus legacy NULL before backfill) are retrievable.
--   PENDING, STALE, REINDEX_REQUIRED, DELETE_PENDING, TOMBSTONED, DELETED, and
--   PURGED are excluded across vector, keyword, document, and regulation search.
--
-- Additive, idempotent, and lock-free on re-runs: pg_attribute + to_regclass
-- checks existence before issuing ALTER TABLE so subsequent deploys take no
-- ACCESS EXCLUSIVE lock on rag_chunks.

SET lock_timeout = '5s';

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_attribute
        WHERE attrelid = to_regclass('rag_chunks')
          AND attname = 'index_status'
          AND attnum > 0
          AND NOT attisdropped
    ) THEN
        ALTER TABLE rag_chunks
            ADD COLUMN IF NOT EXISTS index_status varchar(24) DEFAULT 'ACTIVE';
    END IF;
END
$$;

RESET lock_timeout;
