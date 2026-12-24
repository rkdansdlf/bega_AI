from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from app.config import Settings
from app.core import rag_readiness
from app.core.oracle_rag import oracle_capabilities, oracle_rag_readiness
from app.core.rag_runtime import FakeRagPool, resolve_rag_selection


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "RAG_BACKEND",
        "RAG_PROFILE",
        "AI_RAG_DB_URL",
        "POSTGRES_DB_URL",
        "OCI_DB_URL",
        "SUPABASE_DB_URL",
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "EMBED_PROVIDER",
        "EMBED_MODEL",
        "EMBED_DIM",
        "AI_INGEST_WORKER_ENABLED",
    ):
        monkeypatch.delenv(name, raising=False)


def _settings(**updates: object) -> Settings:
    values: dict[str, object] = {
        "_env_file": None,
        "app_env": "test",
        "rag_profile": "test",
        "rag_backend": "fake",
        "embed_provider": "local",
        "embed_dim": 1536,
        "ingest_worker_enabled": False,
        "postgres_db_url": "postgresql://local:local@postgres:5432/test",
    }
    values.update(updates)
    return Settings(**values)


def _ready_storage_components() -> dict[str, dict[str, object]]:
    return {
        "rag_storage": {"status": "UP", "code": "RAG_STORAGE_READY"},
        "rag_schema": {"status": "UP", "code": "RAG_SCHEMA_READY"},
        "rag_vector": {"status": "UP", "code": "RAG_VECTOR_READY"},
        "rag_index": {"status": "UP", "code": "RAG_VECTOR_INDEX_READY"},
    }


class _ReadinessCursor:
    def __init__(
        self,
        row: object = None,
        statements: list[tuple[str, object]] | None = None,
    ) -> None:
        self.row = row
        self.statements = statements

    async def execute(self, *args: object, **kwargs: object) -> None:
        if self.statements is not None and args:
            params = args[1] if len(args) > 1 else kwargs
            self.statements.append((str(args[0]), params))
        return None

    async def fetchone(self) -> object:
        return self.row

    async def close(self) -> None:
        return None


class _ReadinessConnection:
    def __init__(self, *rows: object) -> None:
        self.rows = list(rows)
        self.last_row: object = None
        self.statements: list[tuple[str, object]] = []

    def _next_row(self) -> object:
        if self.rows:
            self.last_row = self.rows.pop(0)
        return self.last_row

    def cursor(self) -> _ReadinessCursor:
        return _ReadinessCursor(self._next_row(), self.statements)

    async def execute(self, statement: str, params: object = None) -> _ReadinessCursor:
        self.statements.append((statement, params))
        return _ReadinessCursor(self._next_row())


class _ReadinessConnectionContext:
    def __init__(self, connection: _ReadinessConnection) -> None:
        self.connection_value = connection

    async def __aenter__(self) -> _ReadinessConnection:
        return self.connection_value

    async def __aexit__(self, *_args: object) -> None:
        return None


class _ReadinessPool:
    def __init__(self, backend: str, *rows: object) -> None:
        self.backend = backend
        self.connection_value = _ReadinessConnection(*rows)

    def connection(self, **_kwargs: object) -> _ReadinessConnectionContext:
        return _ReadinessConnectionContext(self.connection_value)


@pytest.mark.parametrize(
    ("searchable_rows", "expected_status", "expected_code"),
    [
        (0, "DOWN", "RAG_CORPUS_EMPTY"),
        (1, "UP", "RAG_VECTOR_READY"),
    ],
)
@pytest.mark.asyncio
async def test_postgres_readiness_requires_a_searchable_inline_document(
    searchable_rows: int,
    expected_status: str,
    expected_code: str,
) -> None:
    settings = _settings(
        app_env="local",
        rag_profile="local-postgres",
        rag_backend="postgres",
        ai_rag_db_url="postgresql://local:local@postgres:5432/rag",
        rag_embedding_store="inline",
        rag_generation_gate_enabled=False,
    )
    pool = _ReadinessPool(
        "postgres",
        None,
        (True, True, "vector(1536)", True),
        (searchable_rows > 0,),
    )

    components = await rag_readiness._probe_postgres(pool, settings)

    assert components["rag_vector"]["status"] == expected_status
    assert components["rag_vector"]["code"] == expected_code
    assert components["rag_index"]["status"] == "UP"
    search_sql = pool.connection_value.statements[-1][0].lower()
    assert "embedding is not null" in search_sql
    assert "coalesce(r.is_active, true) = true" in search_sql
    assert "expires_at" in search_sql
    assert "valid_from" in search_sql
    assert "valid_to" in search_sql
    catalog_sql, catalog_params = pool.connection_value.statements[1]
    assert "table_class.oid = to_regclass('rag_chunks')" in catalog_sql
    assert catalog_sql.count("to_regclass('rag_chunks')") == 3
    assert "i.indkey[0] = 0" in catalog_sql
    assert "pg_get_expr(i.indexprs, i.indrelid)" in catalog_sql
    assert "opclass.opcname = %s" in catalog_sql
    assert catalog_params == (
        "idx_rag_chunks_embedding_halfvec_hnsw",
        r"^embedding::([a-z_][a-z0-9_$]*\.)?halfvec1536$",
        "halfvec_cosine_ops",
    )
    assert re.fullmatch(catalog_params[1], "embedding::halfvec1536")
    assert re.fullmatch(catalog_params[1], "embedding::extensions.halfvec1536")


@pytest.mark.asyncio
async def test_postgres_vector_index_must_target_the_embedding_column() -> None:
    settings = _settings(
        app_env="local",
        rag_profile="local-postgres",
        rag_backend="postgres",
        ai_rag_db_url="postgresql://local:local@postgres:5432/rag",
        rag_embedding_store="inline",
        ai_vector_quantization="none",
    )
    pool = _ReadinessPool(
        "postgres",
        None,
        (True, True, "vector(1536)", True),
        (True,),
    )

    await rag_readiness._probe_postgres(pool, settings)

    catalog_sql, catalog_params = pool.connection_value.statements[1]
    assert "table_class.oid = to_regclass('rag_chunks')" in catalog_sql
    assert "i.indkey[0] = embedding_attribute.attnum" in catalog_sql
    assert "i.indrelid" in catalog_sql
    assert catalog_params == (
        "idx_rag_chunks_embedding_hnsw",
        "vector_cosine_ops",
    )


@pytest.mark.parametrize(
    ("vector_index", "quantization", "access_method", "expected_params"),
    [
        ("ivfflat", "none", "ivfflat", ("vector_cosine_ops",)),
        (" IVFFlat ", "none", "ivfflat", ("vector_cosine_ops",)),
        (
            "hnsw",
            "none",
            "hnsw",
            ("idx_rag_chunks_embedding_hnsw", "vector_cosine_ops"),
        ),
        (
            "auto",
            "none",
            "hnsw",
            ("idx_rag_chunks_embedding_hnsw", "vector_cosine_ops"),
        ),
    ],
)
@pytest.mark.asyncio
async def test_postgres_readiness_accepts_ivfflat_only_when_explicitly_selected(
    vector_index: str,
    quantization: str,
    access_method: str,
    expected_params: tuple[str, ...],
) -> None:
    settings = _settings(
        app_env="local",
        rag_profile="local-postgres",
        rag_backend="postgres",
        ai_rag_db_url="postgresql://local:local@postgres:5432/rag",
        rag_embedding_store="inline",
        ai_vector_index=vector_index,
        ai_vector_quantization=quantization,
    )
    pool = _ReadinessPool("postgres", None, (True, True, "vector(1536)", True), (True,))

    await rag_readiness._probe_postgres(pool, settings)

    catalog_sql, catalog_params = pool.connection_value.statements[1]
    assert f"am.amname = '{access_method}'" in catalog_sql
    assert "i.indisvalid" in catalog_sql
    assert "i.indisready" in catalog_sql
    assert catalog_sql.count("%s") == len(expected_params)
    assert catalog_params == expected_params


@pytest.mark.asyncio
async def test_postgres_readiness_rejects_a_misowned_named_index() -> None:
    settings = _settings(
        app_env="local",
        rag_profile="local-postgres",
        rag_backend="postgres",
        ai_rag_db_url="postgresql://local:local@postgres:5432/rag",
        rag_embedding_store="inline",
    )
    pool = _ReadinessPool(
        "postgres",
        None,
        (True, True, "vector(1536)", False),
        (True,),
    )

    components = await rag_readiness._probe_postgres(pool, settings)

    assert components["rag_vector"]["status"] == "UP"
    assert components["rag_index"] == {
        "status": "DOWN",
        "code": "RAG_VECTOR_INDEX_NOT_READY",
    }


@pytest.mark.asyncio
async def test_postgres_inline_readiness_uses_the_active_generation_signature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(
        app_env="local",
        rag_profile="local-postgres",
        rag_backend="postgres",
        ai_rag_db_url="postgresql://local:local@postgres:5432/rag",
        rag_embedding_store="inline",
        rag_generation_gate_enabled=True,
    )
    pool = _ReadinessPool(
        "postgres",
        None,
        (True, True, "vector(1536)", True),
        (True,),
    )

    async def active_generation(*_args: object, **_kwargs: object) -> object:
        return SimpleNamespace(signature=("embed-model", 1536, 2))

    monkeypatch.setattr(rag_readiness, "get_active_generation", active_generation)

    components = await rag_readiness._probe_postgres(pool, settings)

    assert components["rag_vector"]["status"] == "UP"
    search_sql, params = pool.connection_value.statements[-1]
    assert "r.embedding_model = %s" in search_sql
    assert "r.embedding_dim = %s" in search_sql
    assert "r.embedding_version = %s" in search_sql
    assert params == ("embed-model", 1536, 2)


@pytest.mark.asyncio
async def test_postgres_inline_readiness_fails_closed_without_active_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(
        app_env="local",
        rag_profile="local-postgres",
        rag_backend="postgres",
        ai_rag_db_url="postgresql://local:local@postgres:5432/rag",
        rag_embedding_store="inline",
        rag_generation_gate_enabled=True,
    )
    pool = _ReadinessPool("postgres", None, (True, True, "vector(1536)", True))

    async def no_active_generation(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr(rag_readiness, "get_active_generation", no_active_generation)

    components = await rag_readiness._probe_postgres(pool, settings)

    assert components["rag_vector"] == {
        "status": "DOWN",
        "code": "RAG_GENERATION_NOT_ACTIVE",
        "dimension": 1536,
    }


@pytest.mark.parametrize(
    ("retrievable_rows", "expected_status", "expected_code"),
    [
        (0, "DOWN", "RAG_CORPUS_EMPTY"),
        (1, "UP", "RAG_VECTOR_READY"),
    ],
)
@pytest.mark.asyncio
async def test_oracle_readiness_requires_a_retrievable_document(
    monkeypatch: pytest.MonkeyPatch,
    retrievable_rows: int,
    expected_status: str,
    expected_code: str,
) -> None:
    settings = _settings(
        app_env="local",
        rag_profile="local-oracle",
        rag_backend="oracle",
        ai_rag_db_url="oracle+oracledb://local:local@oracle-db/FREEPDB1",
    )
    pool = _ReadinessPool("oracle", None)

    async def readiness(*_args: object, **_kwargs: object) -> dict[str, object]:
        return {
            "ready": retrievable_rows > 0,
            "generation_ok": True,
            "contract": oracle_capabilities(None),
            "vector_rows": retrievable_rows,
            "matching_dim_rows": retrievable_rows,
            "missing_rows": 0,
            "retrievable_rows": retrievable_rows,
            "index_valid": True,
        }

    monkeypatch.setattr(rag_readiness, "oracle_rag_readiness", readiness)

    components = await rag_readiness._probe_oracle(pool, settings)

    assert components["rag_vector"]["status"] == expected_status
    assert components["rag_vector"]["code"] == expected_code


def test_physical_generation_readiness_reports_an_empty_corpus() -> None:
    components = rag_readiness._physical_components(
        True,
        True,
        {
            "generation_id": "active-v1",
            "dimension": 1536,
            "index_live": True,
            "has_searchable_rows": False,
        },
    )

    assert components["rag_vector"] == {
        "status": "DOWN",
        "code": "RAG_CORPUS_EMPTY",
        "dimension": 1536,
    }


def test_physical_generation_readiness_rejects_dimension_mismatch() -> None:
    components = rag_readiness._physical_components(
        True,
        True,
        {
            "generation_id": "active-v1",
            "dimension": 256,
            "index_live": True,
            "has_searchable_rows": True,
        },
        expected_dimension=1536,
    )

    assert components["rag_vector"] == {
        "status": "DOWN",
        "code": "RAG_EMBEDDING_DIMENSION_MISMATCH",
        "dimension": 256,
    }


@pytest.mark.asyncio
async def test_physical_postgres_readiness_passes_expected_dimension() -> None:
    settings = _settings(
        app_env="local",
        rag_profile="local-postgres",
        rag_backend="postgres",
        ai_rag_db_url="postgresql://local:local@postgres:5432/rag",
        rag_embedding_store="generations",
    )
    pool = _ReadinessPool(
        "postgres",
        None,
        (True, True, "vector(1536)", True),
        ("active-v1", 256, True, True),
    )

    components = await rag_readiness._probe_postgres(pool, settings)

    assert components["rag_vector"] == {
        "status": "DOWN",
        "code": "RAG_EMBEDDING_DIMENSION_MISMATCH",
        "dimension": 256,
    }


@pytest.mark.asyncio
async def test_physical_generation_probe_uses_fresh_searchable_rows() -> None:
    settings = _settings(rag_retrieval_active_filter_enabled=True)
    connection = _ReadinessConnection(("active-v1", 1536, True, False))

    result = await rag_readiness._probe_physical_generation(connection, settings)

    assert result["has_searchable_rows"] is False
    sql = connection.statements[0][0].lower()
    assert "e.content_hash is not distinct from r.content_hash" in sql
    assert "coalesce(r.is_active, true) = true" in sql
    assert "r.expires_at" in sql
    assert "r.valid_from" in sql
    assert "r.valid_to" in sql


@pytest.mark.parametrize(
    (
        "retrievable_rows",
        "active_generation_rows",
        "expected_ready",
        "expected_generation_ok",
    ),
    [
        (0, 0, False, True),
        (1, 1, True, True),
        (1, 0, False, False),
    ],
)
@pytest.mark.asyncio
async def test_oracle_detail_readiness_requires_a_retrievable_active_row(
    retrievable_rows: int,
    active_generation_rows: int,
    expected_ready: bool,
    expected_generation_ok: bool,
) -> None:
    connection = _ReadinessConnection(
        {
            "total_rows": retrievable_rows,
            "vector_rows": retrievable_rows,
            "missing_rows": 0,
            "matching_dim_rows": retrievable_rows,
            "valid_index_rows": 1,
            "retrievable_rows": retrievable_rows,
            "active_generation_rows": active_generation_rows,
        }
    )

    result = await oracle_rag_readiness(connection, active_index_version="active-v1")

    assert result["ready"] is expected_ready
    assert result["generation_ok"] is expected_generation_ok


@pytest.mark.asyncio
async def test_oracle_detail_readiness_ignores_nonretrievable_unembedded_rows() -> None:
    connection = _ReadinessConnection(
        {
            "total_rows": 2,
            "vector_rows": 1,
            "missing_rows": 0,
            "matching_dim_rows": 1,
            "valid_index_rows": 1,
            "retrievable_rows": 1,
            "active_generation_rows": 1,
        }
    )

    result = await oracle_rag_readiness(connection, active_index_version="active-v1")

    assert result["ready"] is True


@pytest.mark.asyncio
async def test_oracle_readiness_rejects_index_not_owned_by_rag_embedding_column() -> (
    None
):
    connection = _ReadinessConnection(
        {
            "total_rows": 1,
            "vector_rows": 1,
            "missing_rows": 0,
            "matching_dim_rows": 1,
            "valid_index_rows": 0,
            "retrievable_rows": 1,
            "active_generation_rows": 1,
        }
    )

    result = await oracle_rag_readiness(connection)

    assert result["index_valid"] is False
    assert result["ready"] is False
    index_sql = connection.statements[0][0].upper()
    assert "I.TABLE_NAME = 'RAG_CHUNKS'" in index_sql
    assert "I.INDEX_TYPE = 'VECTOR'" in index_sql
    assert "I.INDEX_SUBTYPE = 'INMEMORY_NEIGHBOR_GRAPH_HNSW'" in index_sql
    assert "FROM USER_IND_COLUMNS C" in index_sql
    assert "C.COLUMN_NAME = 'EMBEDDING_VECTOR'" in index_sql


@pytest.mark.asyncio
async def test_fake_backend_can_report_up_without_a_network_connection() -> None:
    settings = _settings()
    pool = FakeRagPool(resolve_rag_selection(settings))

    report = await rag_readiness.build_rag_readiness_report(settings, pool)

    assert report["status"] == "UP"
    assert report["components"]["rag_backend"] == {
        "status": "UP",
        "backend": "fake",
        "profile": "test",
    }
    assert report["components"]["embedding"]["status"] == "UP"
    assert pool.network_connection_attempts == 0


@pytest.mark.asyncio
async def test_readiness_rejects_pool_identity_different_from_selection() -> None:
    settings = _settings()
    wrong_pool = SimpleNamespace(backend="postgres")

    report = await rag_readiness.build_rag_readiness_report(settings, wrong_pool)

    assert report["status"] == "NOT_READY"
    assert report["components"]["rag_backend"]["code"] == (
        "RAG_BACKEND_IDENTITY_MISMATCH"
    )


@pytest.mark.parametrize(
    ("component", "code"),
    [
        ("rag_storage", "RAG_STORAGE_UNAVAILABLE"),
        ("rag_schema", "RAG_SCHEMA_NOT_READY"),
        ("rag_vector", "RAG_VECTOR_CAPABILITY_NOT_READY"),
        ("rag_index", "RAG_VECTOR_INDEX_NOT_READY"),
    ],
)
@pytest.mark.asyncio
async def test_each_storage_dependency_makes_readiness_not_ready(
    monkeypatch: pytest.MonkeyPatch,
    component: str,
    code: str,
) -> None:
    settings = _settings(
        app_env="local",
        rag_profile="local-postgres",
        rag_backend="postgres",
        ai_rag_db_url="postgresql://local:local@postgres:5432/rag",
    )
    pool = SimpleNamespace(backend="postgres")
    components = _ready_storage_components()
    components[component] = {"status": "DOWN", "code": code}

    async def probe(_pool, _settings, _selection):
        return components

    monkeypatch.setattr(rag_readiness, "_probe_selected_backend", probe)

    report = await rag_readiness.build_rag_readiness_report(settings, pool)

    assert report["status"] == "NOT_READY"
    assert report["components"][component] == {"status": "DOWN", "code": code}


@pytest.mark.asyncio
async def test_missing_embedding_configuration_is_a_component_503_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(embed_provider="openrouter", openrouter_api_key=None)
    pool = FakeRagPool(resolve_rag_selection(settings))

    report = await rag_readiness.build_rag_readiness_report(settings, pool)

    assert report["status"] == "NOT_READY"
    assert report["components"]["embedding"] == {
        "status": "DOWN",
        "code": "RAG_EMBEDDING_NOT_READY",
        "provider": "openrouter",
        "dimension": 1536,
    }


@pytest.mark.asyncio
async def test_probe_failure_does_not_leak_a_credential_bearing_dsn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(
        app_env="local",
        rag_profile="local-postgres",
        rag_backend="postgres",
        ai_rag_db_url="postgresql://local:super-secret@postgres:5432/rag",
    )
    pool = SimpleNamespace(backend="postgres")

    async def probe(_pool, _settings, _selection):
        raise RuntimeError(
            "could not connect to postgresql://local:super-secret@postgres:5432/rag"
        )

    monkeypatch.setattr(rag_readiness, "_probe_selected_backend", probe)

    report = await rag_readiness.build_rag_readiness_report(settings, pool)
    serialized = str(report)

    assert report["status"] == "NOT_READY"
    assert report["components"]["rag_storage"]["code"] == ("RAG_STORAGE_UNAVAILABLE")
    assert "super-secret" not in serialized
    assert "postgresql://" not in serialized


@pytest.mark.asyncio
async def test_oracle_missing_table_probe_reports_schema_not_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(
        app_env="local",
        rag_profile="local-oracle",
        rag_backend="oracle",
        ai_rag_db_url="oracle+oracledb://local:local@oracle-db/FREEPDB1",
    )
    pool = SimpleNamespace(backend="oracle")

    class _OracleError(Exception):
        pass

    async def probe(_pool, _settings, _selection):
        raise _OracleError(SimpleNamespace(code=942))

    monkeypatch.setattr(rag_readiness, "_probe_selected_backend", probe)

    report = await rag_readiness.build_rag_readiness_report(settings, pool)

    assert report["status"] == "NOT_READY"
    assert report["components"]["rag_storage"]["status"] == "UP"
    assert report["components"]["rag_schema"] == {
        "status": "DOWN",
        "code": "RAG_SCHEMA_NOT_READY",
    }
