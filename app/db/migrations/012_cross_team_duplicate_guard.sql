-- Guards against franchise-alias duplicates in player_season_{batting,pitching}
-- and against ACTIVE rag_chunks that point at a retired season row.
--
-- OPT-IN: migrate_ai_runtime_schema.sh applies this only when
-- CROSS_TEAM_DUPLICATE_GUARD_ENABLED=true. The season tables are owned and
-- written by the crawler, which will receive 23505 when it writes an alias row
-- (e.g. OB when DB exists). Apply after retirement and crawler alignment.
--
-- Bypass for controlled backfill: SET LOCAL bega.skip_duplicate_guard = 'on';

SET search_path TO public, extensions;
SET lock_timeout = '5s';

-- Keep in sync with LEGACY_TO_MODERN_TEAM in scripts/cross_team_duplicates_common.py.
-- team_code wins: canonical_team_code names the wrong club on some traded players.
CREATE OR REPLACE FUNCTION public.kbo_normalize_franchise_code(
    p_canonical_team_code text,
    p_team_code text
) RETURNS text
LANGUAGE sql
IMMUTABLE
AS $$
    SELECT CASE code
        WHEN 'OB'  THEN 'DB'
        WHEN 'DO'  THEN 'DB'
        WHEN 'HT'  THEN 'KIA'
        WHEN 'SK'  THEN 'SSG'
        WHEN 'WO'  THEN 'KH'
        WHEN 'NX'  THEN 'KH'
        WHEN 'KI'  THEN 'KH'
        WHEN 'KW'  THEN 'KH'
        WHEN 'MBC' THEN 'LG'
        WHEN 'BE'  THEN 'HH'
        WHEN 'LOT' THEN 'LT'
        ELSE code
    END
    FROM (
        SELECT UPPER(COALESCE(
            NULLIF(BTRIM(p_team_code), ''), BTRIM(p_canonical_team_code), ''
        )) AS code
    ) AS effective;
$$;

CREATE OR REPLACE FUNCTION public.guard_player_season_same_franchise_dup()
RETURNS trigger
LANGUAGE plpgsql
AS $$
DECLARE
    -- jsonb access: canonical_team_code does not exist in every deployment.
    v_new jsonb := to_jsonb(NEW);
    v_old jsonb;
    v_franchise text;
    v_conflict_id text;
BEGIN
    IF current_setting('bega.skip_duplicate_guard', true) IN ('on', 'true', '1') THEN
        RETURN NEW;
    END IF;

    v_franchise := public.kbo_normalize_franchise_code(
        v_new->>'canonical_team_code', v_new->>'team_code'
    );
    IF v_franchise = '' THEN
        RETURN NEW;
    END IF;

    -- Stat-only updates of pre-existing duplicates must keep working.
    IF TG_OP = 'UPDATE' THEN
        v_old := to_jsonb(OLD);
        IF NOT EXISTS (
            SELECT 1
              FROM unnest(ARRAY['player_id', 'season', 'league', 'level',
                                'team_code', 'canonical_team_code']) AS k
             WHERE v_old->>k IS DISTINCT FROM v_new->>k
        ) THEN
            RETURN NEW;
        END IF;
    END IF;

    -- BEFORE INSERT also fires for INSERT ... ON CONFLICT DO UPDATE, where the
    -- existing row is the upsert target. A row with the same team_code is the
    -- table's own unique key to arbitrate, so only a different code is an alias.
    EXECUTE format(
        'SELECT t.id::text
           FROM %I.%I t
          WHERE t.player_id = $1
            AND t.season = $2
            AND COALESCE(NULLIF(BTRIM(t.league), ''''), ''REGULAR'') = $3
            AND COALESCE(NULLIF(BTRIM(t.level), ''''), ''KBO1'') = $4
            AND UPPER(BTRIM(t.team_code)) IS DISTINCT FROM $5
            AND t.id IS DISTINCT FROM $6
            AND public.kbo_normalize_franchise_code(
                    to_jsonb(t)->>''canonical_team_code'', t.team_code) = $7
          LIMIT 1',
        TG_TABLE_SCHEMA, TG_TABLE_NAME
    )
       INTO v_conflict_id
      USING NEW.player_id,
            NEW.season,
            COALESCE(NULLIF(BTRIM(v_new->>'league'), ''), 'REGULAR'),
            COALESCE(NULLIF(BTRIM(v_new->>'level'), ''), 'KBO1'),
            UPPER(BTRIM(v_new->>'team_code')),
            NEW.id,
            v_franchise;

    IF v_conflict_id IS NOT NULL THEN
        RAISE EXCEPTION USING
            ERRCODE = '23505',
            MESSAGE = format(
                'Franchise alias duplicate blocked in %I: player_id=%s, season=%s, '
                'team_code=%s, franchise=%s (existing row id=%s)',
                TG_TABLE_NAME, NEW.player_id, NEW.season,
                v_new->>'team_code', v_franchise, v_conflict_id
            );
    END IF;
    RETURN NEW;
END;
$$;

CREATE OR REPLACE FUNCTION public.guard_rag_chunks_retired_season_source()
RETURNS trigger
LANGUAGE plpgsql
AS $$
DECLARE
    v_base text;
    v_key text[];
    v_exists boolean;
BEGIN
    IF current_setting('bega.skip_duplicate_guard', true) IN ('on', 'true', '1')
       OR NEW.source_table NOT IN ('player_season_batting', 'player_season_pitching')
       OR NOT COALESCE(NEW.is_active, true)
       OR COALESCE(NEW.index_status, 'ACTIVE') NOT IN ('ACTIVE', 'INDEXED')
       -- Split DB: the season tables live elsewhere, so there is nothing to probe.
       OR to_regclass(format('public.%I', NEW.source_table)) IS NULL THEN
        RETURN NEW;
    END IF;

    -- Maintenance updates (re-embedding, stamps) of an already active chunk pass.
    IF TG_OP = 'UPDATE' THEN
        IF COALESCE(OLD.is_active, true)
           AND COALESCE(OLD.index_status, 'ACTIVE') IN ('ACTIVE', 'INDEXED')
           AND OLD.source_table = NEW.source_table
           AND OLD.source_row_id = NEW.source_row_id THEN
            RETURN NEW;
        END IF;
    END IF;

    -- 'id=123' (this repo) or 'player_season_team_league' (crawler), each with an
    -- optional '#partN'. Unknown formats are left alone.
    v_base := regexp_replace(NEW.source_row_id, '#part[0-9]+$', '');
    IF v_base ~ '^(id=)?[0-9]+$' THEN
        EXECUTE format(
            'SELECT EXISTS (SELECT 1 FROM public.%I WHERE id = $1::bigint)',
            NEW.source_table
        ) INTO v_exists USING replace(v_base, 'id=', '');
    ELSE
        v_key := regexp_match(v_base, '^([0-9]+)_([0-9]+)_([A-Za-z]+)_([A-Z_]+)$');
        IF v_key IS NULL THEN
            RETURN NEW;
        END IF;
        EXECUTE format(
            'SELECT EXISTS (SELECT 1 FROM public.%I
              WHERE player_id = $1::bigint AND season = $2::int
                AND COALESCE(NULLIF(UPPER(BTRIM(team_code)), ''''), ''NA'') = UPPER($3)
                AND UPPER(BTRIM(league)) = $4)',
            NEW.source_table
        ) INTO v_exists USING v_key[1], v_key[2], v_key[3], v_key[4];
    END IF;
    IF NOT v_exists THEN
        RAISE EXCEPTION USING
            ERRCODE = '23503',
            MESSAGE = format(
                'RAG guard blocked ACTIVE chunk for missing %s %s',
                NEW.source_table, NEW.source_row_id
            );
    END IF;
    RETURN NEW;
END;
$$;

DO $$
BEGIN
    IF to_regclass('public.player_season_batting') IS NOT NULL THEN
        CREATE OR REPLACE TRIGGER trg_guard_psb_same_franchise_dup
            BEFORE INSERT OR UPDATE ON public.player_season_batting
            FOR EACH ROW
            EXECUTE FUNCTION public.guard_player_season_same_franchise_dup();
    END IF;
    IF to_regclass('public.player_season_pitching') IS NOT NULL THEN
        CREATE OR REPLACE TRIGGER trg_guard_psp_same_franchise_dup
            BEFORE INSERT OR UPDATE ON public.player_season_pitching
            FOR EACH ROW
            EXECUTE FUNCTION public.guard_player_season_same_franchise_dup();
    END IF;
    IF to_regclass('public.rag_chunks') IS NOT NULL THEN
        CREATE OR REPLACE TRIGGER trg_guard_rag_chunks_retired_season_source
            BEFORE INSERT OR UPDATE ON public.rag_chunks
            FOR EACH ROW
            EXECUTE FUNCTION public.guard_rag_chunks_retired_season_source();
    END IF;
END;
$$;

RESET lock_timeout;
