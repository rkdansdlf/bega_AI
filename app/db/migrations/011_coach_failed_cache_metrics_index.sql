-- Keep the one-minute Coach FAILED_LOCKED metrics scan limited to failed cache rows.
-- This file is invoked directly by psql; keep CONCURRENTLY outside a transaction.
SET search_path TO public, extensions;

DO $$
BEGIN
    IF to_regclass('public.idx_coach_cache_failed_metrics') IS NOT NULL
       AND NOT EXISTS (
           SELECT 1
           FROM pg_index AS i
           JOIN pg_class AS c ON c.oid = i.indexrelid
           JOIN pg_am AS a ON a.oid = c.relam
           WHERE i.indexrelid = to_regclass('public.idx_coach_cache_failed_metrics')
             AND i.indrelid = to_regclass('public.coach_analysis_cache')
             AND i.indisvalid AND i.indisready AND NOT i.indisunique
             AND a.amname = 'btree' AND i.indnkeyatts = 2 AND i.indnatts = 2
             AND pg_get_indexdef(i.indexrelid, 1, true) =
                 $expr$lower(regexp_replace(COALESCE(error_code, ''::character varying)::text, '^[[:space:]]+|[[:space:]]+$'::text, ''::text, 'g'::text))$expr$
             AND pg_get_indexdef(i.indexrelid, 2, true) = 'attempt_count'
             AND pg_get_expr(i.indpred, i.indrelid) = $pred$((status)::text = 'FAILED'::text)$pred$
       ) THEN
        RAISE EXCEPTION 'Coach metrics index is invalid or has an unexpected definition; operator review required';
    END IF;
END;
$$;

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_coach_cache_failed_metrics
    ON coach_analysis_cache ((lower(regexp_replace(coalesce(error_code, ''), '^[[:space:]]+|[[:space:]]+$', '', 'g'))), attempt_count)
    WHERE status = 'FAILED';
