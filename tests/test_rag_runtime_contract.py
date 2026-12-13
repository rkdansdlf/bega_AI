from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.config import Settings, get_settings
from app.core.rag_runtime import (
    FakeRagPool,
    RagBackend,
    RagConfigurationError,
    RagDependencyUnavailable,
    RagProfile,
    resolve_rag_selection,
)


@pytest.fixture(autouse=True)
def _isolate_rag_contract_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "RAG_BACKEND",
        "RAG_PROFILE",
        "OCI_DB_URL",
        "POSTGRES_DB_URL",
        "SUPABASE_DB_URL",
        "AI_RAG_DB_URL",
    ):
        monkeypatch.delenv(name, raising=False)


def _settings(**updates: object) -> Settings:
    values: dict[str, object] = {
        "_env_file": None,
        "app_env": "test",
        "rag_profile": "test",
        "rag_backend": "fake",
        "embed_provider": "local",
        "ingest_worker_enabled": False,
        "postgres_db_url": "postgresql://local:local@postgres:5432/test",
    }
    values.update(updates)
    return Settings(**values)


def test_explicit_env_only_mode_does_not_read_cwd_dotenv(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    (tmp_path / ".env").write_text(
        "AI_INTERNAL_TOKEN=dotenv-secret-that-must-not-load\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BEGA_EXPLICIT_ENV_ONLY", "true")
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.delenv("AI_INTERNAL_TOKEN", raising=False)
    get_settings.cache_clear()

    try:
        settings = get_settings()
        assert settings.app_env == "test"
        assert settings.ai_internal_token is None
    finally:
        get_settings.cache_clear()


@pytest.mark.parametrize("backend", ["oracle", "postgres", "fake"])
def test_settings_accepts_only_declared_rag_backends(backend: str) -> None:
    settings = _settings(rag_backend=backend)

    assert settings.rag_backend == backend


def test_settings_rejects_unknown_rag_backend_before_pool_creation() -> None:
    with pytest.raises(ValidationError, match="RAG_BACKEND"):
        _settings(rag_backend="auto")


@pytest.mark.parametrize(
    ("profile", "backend", "url", "expected_backend"),
    [
        ("test", "fake", None, RagBackend.FAKE),
        (
            "local-postgres",
            "postgres",
            "postgresql://local:local@postgres:5432/rag",
            RagBackend.POSTGRES,
        ),
        (
            "local-oracle",
            "oracle",
            "oracle+oracledb://local:local@oracle-db:1521/FREEPDB1",
            RagBackend.ORACLE,
        ),
    ],
)
def test_selection_uses_the_explicit_profile_and_backend_only(
    profile: str,
    backend: str,
    url: str | None,
    expected_backend: RagBackend,
) -> None:
    updates: dict[str, object] = {
        "app_env": "test" if profile == "test" else "local",
        "rag_profile": profile,
        "rag_backend": backend,
    }
    if url:
        updates["ai_rag_db_url"] = url

    selection = resolve_rag_selection(_settings(**updates))

    assert selection.profile is RagProfile(profile)
    assert selection.backend is expected_backend
    assert selection.url == url


def test_missing_backend_does_not_fall_back_to_a_database_url() -> None:
    settings = _settings(rag_backend=None, rag_profile="local-postgres")

    with pytest.raises(RagConfigurationError) as raised:
        resolve_rag_selection(settings)

    assert raised.value.code == "RAG_BACKEND_NOT_SELECTED"


def test_postgres_selection_does_not_fall_back_to_oci_or_legacy_urls() -> None:
    settings = _settings(
        rag_profile="local-postgres",
        rag_backend="postgres",
        postgres_db_url=None,
        ai_rag_db_url=None,
        oci_db_url="postgresql://remote:secret@prod-db.example:5432/prod",
        legacy_source_db_url="postgresql://legacy:secret@legacy.example:5432/prod",
    )

    with pytest.raises(RagConfigurationError) as raised:
        resolve_rag_selection(settings)

    assert raised.value.code == "RAG_STORAGE_URL_MISSING"
    assert "secret" not in str(raised.value)


def test_local_profile_rejects_remote_endpoint_without_leaking_credentials() -> None:
    settings = _settings(
        app_env="local",
        rag_profile="local-postgres",
        rag_backend="postgres",
        ai_rag_db_url=(
            "postgresql://production_user:super-secret@prod-db.example:5432/prod"
        ),
    )

    with pytest.raises(RagConfigurationError) as raised:
        resolve_rag_selection(settings)

    assert raised.value.code == "RAG_REMOTE_ENDPOINT_FORBIDDEN"
    assert "production_user" not in str(raised.value)
    assert "super-secret" not in str(raised.value)


def test_production_profile_accepts_postgres_backend() -> None:
    settings = _settings(
        app_env="production",
        rag_profile="production",
        rag_backend="postgres",
        ai_rag_db_url="postgresql://user:secret@prod-db.example:5432/rag",
    )

    selection = resolve_rag_selection(settings)

    assert selection.backend is RagBackend.POSTGRES


def test_production_profile_still_rejects_fake_backend() -> None:
    settings = _settings(
        app_env="production",
        rag_profile="production",
        rag_backend="fake",
        ai_rag_db_url="postgresql://user:secret@prod-db.example:5432/rag",
    )

    with pytest.raises(RagConfigurationError) as raised:
        resolve_rag_selection(settings)

    assert raised.value.code == "RAG_PROFILE_BACKEND_MISMATCH"


def test_postgres_batch_worker_rejects_a_split_rag_destination() -> None:
    with pytest.raises(RuntimeError, match="same selected PostgreSQL RAG URL"):
        _settings(
            app_env="local",
            rag_profile="local-postgres",
            rag_backend="postgres",
            postgres_db_url="postgresql://local:local@postgres:5432/general",
            ai_rag_db_url="postgresql://local:local@postgres:5432/rag",
            ingest_worker_enabled=True,
        )


def test_postgres_batch_worker_is_allowed_only_on_the_unsplit_selected_url() -> None:
    settings = _settings(
        app_env="local",
        rag_profile="local-postgres",
        rag_backend="postgres",
        postgres_db_url="postgresql://local:local@postgres:5432/rag",
        ai_rag_db_url=None,
        ingest_worker_enabled=True,
    )

    selection = resolve_rag_selection(settings)

    assert selection.url == settings.database_url


def test_fake_selection_ignores_configured_urls_and_opens_no_network_pool() -> None:
    settings = _settings(
        rag_profile="test",
        rag_backend="fake",
        ai_rag_db_url="oracle+oracledb://user:secret@prod-db.example/prod",
    )

    selection = resolve_rag_selection(settings)
    pool = FakeRagPool(selection)

    assert selection.url is None
    assert pool.backend == "fake"
    assert pool.network_connection_attempts == 0


@pytest.mark.parametrize(
    ("backend", "profile", "url", "expected_factory"),
    [
        (
            "oracle",
            "local-oracle",
            "oracle+oracledb://u:p@oracle-db/FREEPDB1",
            "oracle",
        ),
        ("postgres", "local-postgres", "postgresql://u:p@postgres/rag", "postgres"),
        ("fake", "test", None, "fake"),
    ],
)
def test_rag_pool_factory_never_constructs_an_unselected_backend(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    profile: str,
    url: str | None,
    expected_factory: str,
) -> None:
    from app import deps

    calls: list[str] = []

    class _Pool:
        def __init__(self, label: str) -> None:
            self.backend = label

        def get_stats(self) -> dict[str, object]:
            return {}

    settings = _settings(
        app_env="test" if profile == "test" else "local",
        rag_backend=backend,
        rag_profile=profile,
        ai_rag_db_url=url,
    )
    monkeypatch.setattr(deps, "get_settings", lambda: settings)
    monkeypatch.setattr(deps, "_rag_connection_pool", None)
    monkeypatch.setattr(
        deps,
        "OracleRagPool",
        lambda *_args, **_kwargs: calls.append("oracle") or _Pool("oracle"),
    )
    monkeypatch.setattr(
        deps,
        "_create_async_connection_pool",
        lambda **_kwargs: calls.append("postgres") or _Pool("postgres"),
    )

    pool = deps.get_rag_connection_pool()

    assert pool.backend == backend
    assert calls == ([] if expected_factory == "fake" else [expected_factory])


def test_writer_reader_and_readiness_resolve_the_same_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app import deps

    selected_pool = SimpleNamespace(backend="oracle")
    general_pool = SimpleNamespace(backend="general")
    baseball_pool = SimpleNamespace(backend="baseball")
    captured: dict[str, object] = {}

    class _Pipeline:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(deps, "get_settings", lambda: _settings())
    monkeypatch.setattr(deps, "get_rag_connection_pool", lambda: selected_pool)
    monkeypatch.setattr(deps, "get_connection_pool", lambda: general_pool)
    monkeypatch.setattr(deps, "get_baseball_connection_pool", lambda: baseball_pool)
    monkeypatch.setattr(deps, "get_shared_baseball_agent_runtime", lambda: object())
    monkeypatch.setattr(deps, "_get_shared_context_formatter", lambda: object())
    monkeypatch.setattr(deps, "_get_shared_wpa_calculator", lambda: object())
    monkeypatch.setattr(deps, "RAGPipeline", _Pipeline)

    deps.get_rag_pipeline()

    assert captured["rag_pool"] is selected_pool
    assert captured["pool"] is general_pool
    assert captured["baseball_pool"] is baseball_pool


@pytest.mark.parametrize(
    ("rag_backend", "baseball_backend"),
    [
        ("postgres", "postgres"),
        ("postgres", "oracle"),
        ("oracle", "postgres"),
        ("oracle", "oracle"),
    ],
)
@pytest.mark.asyncio
async def test_pipeline_operations_use_their_configured_pools(
    monkeypatch: pytest.MonkeyPatch,
    rag_backend: str,
    baseball_backend: str,
) -> None:
    from contextlib import nullcontext

    from app import deps
    from app.core import rag as rag_module
    from app.core.rag import RAGPipeline

    class _ConnectionContext:
        def __init__(self, connection: object) -> None:
            self.connection = connection

        async def __aenter__(self) -> object:
            return self.connection

        async def __aexit__(self, *_args: object) -> None:
            return None

    class _Pool:
        def __init__(self, name: str, backend: str) -> None:
            self.backend = backend
            self.connection_value = object()
            self.name = name

        def connection(self) -> _ConnectionContext:
            return _ConnectionContext(self.connection_value)

    general_pool = _Pool("general", "postgres")
    rag_pool = _Pool("rag", rag_backend)
    baseball_pool = _Pool("baseball", baseball_backend)
    retrieval_connections: list[object] = []
    agent_connections: list[tuple[object, object]] = []

    async def _embed(*_args: object, **_kwargs: object) -> list[float]:
        return [0.25]

    async def _search(connection: object, *_args: object, **_kwargs: object) -> list:
        retrieval_connections.append(connection)
        return []

    class _Agent:
        async def process_query(self, *_args: object, **_kwargs: object) -> dict:
            return {"verified": True, "answer": "synthetic", "error": None}

    class _Runtime:
        shared_agent = _Agent()

        def request_context(self, connection: object, *, baseball_connection: object):
            agent_connections.append((connection, baseball_connection))
            return nullcontext()

    monkeypatch.setattr(deps, "get_settings", lambda: _settings())
    monkeypatch.setattr(deps, "get_connection_pool", lambda: general_pool)
    monkeypatch.setattr(deps, "get_rag_connection_pool", lambda: rag_pool)
    monkeypatch.setattr(deps, "get_baseball_connection_pool", lambda: baseball_pool)
    monkeypatch.setattr(
        deps,
        "get_shared_baseball_agent_runtime",
        _Runtime,
    )
    monkeypatch.setattr(deps, "_get_shared_context_formatter", object)
    monkeypatch.setattr(deps, "_get_shared_wpa_calculator", object)
    monkeypatch.setattr(rag_module, "async_embed_query", _embed)
    monkeypatch.setattr(rag_module, "similarity_search", _search)
    monkeypatch.setattr(rag_module, "oracle_similarity_search", _search)

    pipeline = deps.get_rag_pipeline()
    assert isinstance(pipeline, RAGPipeline)

    async with pipeline._checkout_conn() as connection:
        assert connection is general_pool.connection_value
    async with pipeline._checkout_rag_conn() as connection:
        assert connection is rag_pool.connection_value
    async with pipeline._checkout_baseball_conn() as connection:
        assert connection is baseball_pool.connection_value

    await pipeline.retrieve("synthetic retrieval query")
    assert retrieval_connections == [rag_pool.connection_value]

    result = await pipeline._try_agent_first("synthetic player query")
    assert result is not None and result["verified"] is True
    assert agent_connections == [
        (general_pool.connection_value, baseball_pool.connection_value)
    ]


def test_pipeline_preserves_pool_identity_aliases_from_providers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app import deps

    shared_pool = SimpleNamespace(backend="postgres")
    captured: dict[str, object] = {}

    class _Pipeline:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(deps, "get_settings", lambda: _settings())
    monkeypatch.setattr(deps, "get_connection_pool", lambda: shared_pool)
    monkeypatch.setattr(deps, "get_rag_connection_pool", lambda: shared_pool)
    monkeypatch.setattr(deps, "get_baseball_connection_pool", lambda: shared_pool)
    monkeypatch.setattr(deps, "get_shared_baseball_agent_runtime", object)
    monkeypatch.setattr(deps, "_get_shared_context_formatter", object)
    monkeypatch.setattr(deps, "_get_shared_wpa_calculator", object)
    monkeypatch.setattr(deps, "RAGPipeline", _Pipeline)

    deps.get_rag_pipeline()

    assert captured["pool"] is shared_pool
    assert captured["rag_pool"] is shared_pool
    assert captured["baseball_pool"] is shared_pool


@pytest.mark.asyncio
async def test_pipeline_keeps_fake_rag_pool_identity_without_network_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app import deps
    from app.core.rag import RAGPipeline
    from app.core.rag_runtime import FakeRagConnection

    settings = _settings(rag_profile="test", rag_backend="fake")
    rag_pool = FakeRagPool(resolve_rag_selection(settings))
    general_pool = SimpleNamespace(backend="postgres")
    baseball_pool = SimpleNamespace(backend="oracle")

    monkeypatch.setattr(deps, "get_settings", lambda: settings)
    monkeypatch.setattr(deps, "get_connection_pool", lambda: general_pool)
    monkeypatch.setattr(deps, "get_rag_connection_pool", lambda: rag_pool)
    monkeypatch.setattr(deps, "get_baseball_connection_pool", lambda: baseball_pool)
    monkeypatch.setattr(
        deps,
        "get_shared_baseball_agent_runtime",
        lambda: SimpleNamespace(shared_agent=object()),
    )
    monkeypatch.setattr(deps, "_get_shared_context_formatter", object)
    monkeypatch.setattr(deps, "_get_shared_wpa_calculator", object)

    pipeline = deps.get_rag_pipeline()

    assert isinstance(pipeline, RAGPipeline)
    assert pipeline._pool is general_pool
    assert pipeline._rag_pool is rag_pool
    assert pipeline._baseball_pool is baseball_pool
    assert pipeline._oracle_rag is False
    async with pipeline._checkout_rag_conn() as connection:
        assert isinstance(connection, FakeRagConnection)
    assert rag_pool.network_connection_attempts == 0


@pytest.mark.asyncio
async def test_pipeline_preserves_legacy_single_connection_checkouts() -> None:
    from app.core.rag import RAGPipeline

    connection = object()
    pipeline = RAGPipeline(
        settings=_settings(),
        connection=connection,
        agent_runtime=SimpleNamespace(shared_agent=object()),
    )

    async with pipeline._checkout_conn() as general_connection:
        assert general_connection is connection
    async with pipeline._checkout_rag_conn() as rag_connection:
        assert rag_connection is connection
    async with pipeline._checkout_baseball_conn() as baseball_connection:
        assert baseball_connection is connection


def test_search_pipeline_maps_selection_failure_to_dependency_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app import deps

    def missing_selection():
        raise RagConfigurationError(
            "RAG_BACKEND_NOT_SELECTED",
            "RAG_BACKEND must be configured explicitly",
        )

    monkeypatch.setattr(deps, "get_rag_connection_pool", missing_selection)

    with pytest.raises(RagDependencyUnavailable) as raised:
        deps.get_rag_pipeline()

    assert raised.value.code == "RAG_BACKEND_NOT_SELECTED"


@pytest.mark.asyncio
async def test_rag_run_does_not_log_query_or_formatted_context(
    monkeypatch, caplog
) -> None:
    from app.core.rag import RAGPipeline

    query_marker = "SYNTHETIC-PRIVATE-RAG-QUESTION-8d2e"
    context_marker = "SYNTHETIC-PRIVATE-RAG-CONTEXT-8d2e"
    pipeline = RAGPipeline(
        settings=_settings(),
        connection=object(),
        agent_runtime=SimpleNamespace(shared_agent=object()),
    )
    entity_filter = SimpleNamespace(
        game_date=None,
        invalid_season_year=None,
        player_name=None,
        position_type=None,
        season_year=None,
        team_id=None,
        stat_type=None,
    )
    docs = [
        {
            "id": "synthetic-doc",
            "content": "safe fixture",
            "source_table": "markdown_docs",
        }
    ]

    async def return_none(*_args, **_kwargs):
        return None

    async def return_docs(*_args, **_kwargs):
        return docs

    async def return_answer(*_args, **_kwargs):
        return "synthetic answer"

    monkeypatch.setattr("app.core.rag.full_normalize", lambda value: value)
    monkeypatch.setattr(
        "app.core.rag.extract_entities_from_query", lambda _query: entity_filter
    )
    monkeypatch.setattr(
        "app.core.rag.enhance_search_strategy",
        lambda _query: {
            "entity_filter": entity_filter,
            "db_filters": {},
            "is_ranking_query": False,
            "search_limit": 5,
        },
    )
    monkeypatch.setattr(pipeline, "_build_operator_or_static_kbo_result", return_none)
    monkeypatch.setattr(pipeline, "_is_statistical_query", lambda *_args: False)
    monkeypatch.setattr(pipeline, "_is_general_conversation", lambda *_args: False)
    monkeypatch.setattr(pipeline, "_is_regulation_query", lambda *_args: False)
    monkeypatch.setattr(pipeline, "_is_game_query", lambda *_args: False)
    monkeypatch.setattr(pipeline, "_is_game_flow_narrative_query", lambda *_args: False)
    monkeypatch.setattr(pipeline, "_should_force_agent_fast_path", lambda *_args: False)
    monkeypatch.setattr(pipeline, "retrieve_with_multi_query", return_docs)
    monkeypatch.setattr(pipeline, "_guard_and_rerank", return_docs)
    monkeypatch.setattr(pipeline, "_process_and_enrich_docs", return_docs)
    monkeypatch.setattr(pipeline, "_record_retrieval_event", return_none)
    monkeypatch.setattr(pipeline, "_generate", return_answer)
    pipeline.context_formatter.format_context = lambda *_args: context_marker

    with caplog.at_level(logging.DEBUG, logger="app.core.rag"):
        await pipeline.run(query_marker, intent="stats_lookup")

    assert query_marker not in caplog.text
    assert context_marker not in caplog.text
    assert "context_chars=" in caplog.text


@pytest.mark.asyncio
async def test_rag_stream_does_not_log_query_on_static_fast_path(
    monkeypatch, caplog
) -> None:
    from app.core.rag import RAGPipeline

    marker = "SYNTHETIC-PRIVATE-RAG-STREAM-6e55"
    pipeline = RAGPipeline(
        settings=_settings(),
        connection=object(),
        agent_runtime=SimpleNamespace(shared_agent=object()),
    )
    entity_filter = SimpleNamespace(invalid_season_year=None)

    async def static_result(_query):
        return {"answer": "safe synthetic answer", "intent": "faq", "verified": True}

    monkeypatch.setattr("app.core.rag.full_normalize", lambda value: value)
    monkeypatch.setattr(
        "app.core.rag.extract_entities_from_query", lambda _query: entity_filter
    )
    monkeypatch.setattr(pipeline, "_build_operator_or_static_kbo_result", static_result)

    with caplog.at_level(logging.INFO, logger="app.core.rag"):
        events = [event async for event in pipeline.run_stream(marker)]

    assert events
    assert marker not in caplog.text
    assert "query_chars=" in caplog.text


@pytest.mark.asyncio
async def test_multi_query_failure_does_not_log_query_or_exception(caplog) -> None:
    from app.core.query_transformer import QueryVariation, multi_query_retrieval

    marker = "SYNTHETIC-PRIVATE-MULTI-QUERY-b3c7"

    async def fail_retrieve(query, *, filters, limit, entity_filter, use_hyde):
        raise RuntimeError(f"failed query={query} detail={marker}")

    with caplog.at_level(logging.WARNING, logger="app.core.query_transformer"):
        await multi_query_retrieval(
            [QueryVariation(marker, "original")],
            fail_retrieve,
            filters={},
            limit_per_query=1,
        )

    assert marker not in caplog.text
    assert "query_chars=" in caplog.text
    assert "error_type=RuntimeError" in caplog.text
