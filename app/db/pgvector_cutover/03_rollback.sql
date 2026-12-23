-- Put the pre-cutover table back. The replaced table is kept as
-- rag_chunks_after_cutover: rows written after the swap exist only there.
SET search_path = public, extensions;
SET lock_timeout = '5s';

BEGIN;
LOCK TABLE rag_chunks, rag_chunks_before_cutover IN ACCESS EXCLUSIVE MODE;

-- Migration 009 adds a foreign key and a trigger on the live table. Renaming
-- tables would leave them on the wrong one; roll back by configuration instead.
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_constraint
               WHERE contype = 'f' AND confrelid = 'rag_chunks'::regclass)
       OR EXISTS (SELECT 1 FROM pg_trigger
                  WHERE tgrelid = 'rag_chunks'::regclass AND NOT tgisinternal) THEN
        RAISE EXCEPTION 'ROLLBACK_REFUSED: AI migrations already depend on rag_chunks';
    END IF;
END
$$;

ALTER TABLE rag_chunks RENAME TO rag_chunks_after_cutover;
ALTER TABLE rag_chunks_before_cutover RENAME TO rag_chunks;

DO $$
DECLARE r record;
BEGIN
    FOR r IN SELECT c.relname FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid
             WHERE i.indrelid = 'rag_chunks_after_cutover'::regclass
    LOOP
        EXECUTE format('ALTER INDEX %I RENAME TO %I', r.relname, 'after_' || r.relname);
    END LOOP;
    FOR r IN SELECT c.relname FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid
             WHERE i.indrelid = 'rag_chunks'::regclass AND c.relname LIKE 'old\_%'
    LOOP
        EXECUTE format('ALTER INDEX %I RENAME TO %I', r.relname, substr(r.relname, 5));
    END LOOP;
    EXECUTE format(
        'ALTER SEQUENCE %s OWNED BY public.rag_chunks.id',
        pg_get_serial_sequence('public.rag_chunks_after_cutover', 'id')
    );
END
$$;
COMMIT;
