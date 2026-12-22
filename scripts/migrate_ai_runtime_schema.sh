#!/usr/bin/env bash
set -euo pipefail

DB_URL="${AI_SCHEMA_DB_URL:-${OCI_DB_URL:-${POSTGRES_DB_URL:-${SUPABASE_DB_URL:-}}}}"
: "${DB_URL:?AI_SCHEMA_DB_URL, OCI_DB_URL, or POSTGRES_DB_URL is required}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
AI_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

psql --set ON_ERROR_STOP=1 \
  --file "${AI_ROOT}/app/db/migrations/001_ai_runtime_cache.sql" \
  "${DB_URL}"

psql --set ON_ERROR_STOP=1 \
  --file "${AI_ROOT}/app/db/migrations/003_ai_ingest_orchestration.sql" \
  "${DB_URL}"

psql --set ON_ERROR_STOP=1 \
  --file "${AI_ROOT}/app/db/migrations/004_ai_ingest_checkpoints.sql" \
  "${DB_URL}"

psql --set ON_ERROR_STOP=1 \
  --file "${AI_ROOT}/app/db/migrations/005_rag_runtime_compatibility.sql" \
  "${DB_URL}"

psql --set ON_ERROR_STOP=1 \
  --file "${AI_ROOT}/app/db/migrations/006_chat_cache_provenance.sql" \
  "${DB_URL}"

psql --set ON_ERROR_STOP=1 \
  --file "${AI_ROOT}/app/db/migrations/007_rag_embedding_generations.sql" \
  "${DB_URL}"

psql --set ON_ERROR_STOP=1 \
  --file "${AI_ROOT}/app/db/migrations/008_rag_answer_feedback.sql" \
  "${DB_URL}"

# Physical embedding generations. Inert until RAG_EMBEDDING_STORE=generations;
# requires 005 (rag_chunks columns) and 007 (generation registry).
psql --set ON_ERROR_STOP=1 \
  --file "${AI_ROOT}/app/db/migrations/009_rag_chunk_embeddings.sql" \
  "${DB_URL}"

psql --set ON_ERROR_STOP=1 \
  --file "${AI_ROOT}/app/db/migrations/010_rag_chunks_index_status.sql" \
  "${DB_URL}"

psql --set ON_ERROR_STOP=1 \
  --file "${AI_ROOT}/app/db/migrations/011_coach_failed_cache_metrics_index.sql" \
  "${DB_URL}"

case "${CHAT_SEMANTIC_CACHE_VECTOR_INDEX_ENABLED:-false}" in
  1|true|TRUE|yes|YES)
    psql --set ON_ERROR_STOP=1 \
      --file "${AI_ROOT}/app/db/migrations/002_chat_semantic_cache_vector_index.sql" \
      "${DB_URL}"
    ;;
esac

# Rejects crawler writes of franchise-alias season rows, so an operator enables it
# only after the duplicates are retired and the crawler writes modern codes.
case "${CROSS_TEAM_DUPLICATE_GUARD_ENABLED:-false}" in
  1|true|TRUE|yes|YES)
    psql --set ON_ERROR_STOP=1 \
      --file "${AI_ROOT}/app/db/migrations/012_cross_team_duplicate_guard.sql" \
      "${DB_URL}"
    ;;
esac

printf '%s\n' "AI runtime schema migration completed."
