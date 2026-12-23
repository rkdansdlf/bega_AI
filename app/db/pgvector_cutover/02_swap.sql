-- Swap rag_chunks_next in. One short transaction; any failed check changes nothing.
-- The previous table stays as rag_chunks_before_cutover for 03_rollback.sql.
SET search_path = public, extensions;
SET lock_timeout = '5s';

BEGIN;
LOCK TABLE rag_chunks, rag_chunks_next IN ACCESS EXCLUSIVE MODE;

DO $$
DECLARE
    changed bigint;
    bad_indexes bigint;
BEGIN
    -- Rows written to the live table after the build would be lost by the swap.
    SELECT count(*) INTO changed
    FROM rag_chunks o
    FULL JOIN rag_chunks_next n USING (id)
    WHERE o.id IS NULL OR n.id IS NULL
       OR o.updated_at IS DISTINCT FROM n.updated_at
       OR o.content_hash IS DISTINCT FROM n.content_hash
       OR o.is_active IS DISTINCT FROM n.is_active
       OR o.index_status IS DISTINCT FROM n.index_status;
    IF changed > 0 THEN
        RAISE EXCEPTION 'CUTOVER_ABORTED: % rows changed since the build', changed;
    END IF;

    SELECT count(*) INTO bad_indexes
    FROM pg_index WHERE indrelid = 'rag_chunks_next'::regclass
      AND NOT (indisvalid AND indisready);
    IF bad_indexes > 0 OR to_regclass('next_idx_rag_chunks_embedding_hnsw') IS NULL THEN
        RAISE EXCEPTION 'CUTOVER_ABORTED: rag_chunks_next indexes are not ready';
    END IF;
END
$$;

ALTER TABLE rag_chunks RENAME TO rag_chunks_before_cutover;
ALTER TABLE rag_chunks_next RENAME TO rag_chunks;

DO $$
DECLARE r record;
BEGIN
    FOR r IN SELECT c.relname FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid
             WHERE i.indrelid = 'rag_chunks_before_cutover'::regclass
    LOOP
        EXECUTE format('ALTER INDEX %I RENAME TO %I', r.relname, 'old_' || r.relname);
    END LOOP;
    ALTER INDEX rag_chunks_next_pkey RENAME TO rag_chunks_pkey;
    FOR r IN SELECT c.relname FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid
             WHERE i.indrelid = 'rag_chunks'::regclass AND c.relname LIKE 'next\_%'
    LOOP
        EXECUTE format('ALTER INDEX %I RENAME TO %I', r.relname, substr(r.relname, 6));
    END LOOP;
    -- Both tables draw ids from one sequence; ownership follows the live table.
    EXECUTE format(
        'ALTER SEQUENCE %s OWNED BY public.rag_chunks.id',
        pg_get_serial_sequence('public.rag_chunks_before_cutover', 'id')
    );
END
$$;
COMMIT;
