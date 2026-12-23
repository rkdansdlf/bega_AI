from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import psycopg
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from fastapi.responses import JSONResponse
from psycopg_pool import PoolTimeout

from app.config import get_settings
from app.core.embeddings import EmbeddingError, InvalidEmbeddingResponseError
from app.core.rag_runtime import RagDependencyUnavailable


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        ("MANUAL_BASEBALL_DATA_REQUIRED", "MANUAL_BASEBALL_DATA_REQUIRED"),
        ("database-password-or-internal-stack", "temporary_generation_issue"),
        (None, None),
    ],
)
def test_public_chat_error_preserves_only_manual_data_contract(
    error: str | None, expected: str | None
) -> None:
    from app.routers.chat_stream import _public_chat_error

    assert _public_chat_error(error) == expected


@pytest.fixture
def app_and_client(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("RAG_PROFILE", "test")
    monkeypatch.setenv("RAG_BACKEND", "fake")
    monkeypatch.setenv("AI_INGEST_WORKER_ENABLED", "false")
    monkeypatch.setenv("EMBED_PROVIDER", "local")
    monkeypatch.setenv("AI_INTERNAL_TOKEN", "local-rag-test-token")
    monkeypatch.setenv("POSTGRES_DB_URL", "postgresql://local:local@postgres/test")
    get_settings.cache_clear()

    from app import main as main_module

    app = main_module.create_app()
    client = TestClient(app, raise_server_exceptions=False)
    return app, client, main_module


def _payload() -> dict[str, object]:
    return {
        "title": "Local contract fixture",
        "content": "로컬 계약 검증을 위한 충분히 긴 내부 테스트 문서입니다.",
        "source_table": "markdown_docs",
        "source_row_id": "fixture-1",
    }


def test_rag_ingest_maps_native_oracle_operational_failures_to_safe_503(
    app_and_client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, client, _main = app_and_client
    from app import deps
    from app.core import oracle_baseball
    from app.routers import ingest

    if oracle_baseball.oracledb is None:
        pytest.skip("python-oracledb is not installed")

    secret_detail = "oracle+oracledb://user:secret@oracle.example/private"
    error = oracle_baseball.oracledb.OperationalError(secret_detail)

    class FailingContext:
        async def __aenter__(self):
            raise error

        async def __aexit__(self, *_args):
            return False

    class FailingPool:
        def connection(self):
            return FailingContext()

    async def allow_request():
        return None

    monkeypatch.setattr(deps, "get_rag_connection_pool", lambda: FailingPool())
    app.dependency_overrides[ingest.require_ai_internal_token] = allow_request
    app.dependency_overrides[ingest.rate_limit_debug_dependency] = allow_request
    app.dependency_overrides[ingest.require_rag_write_ready] = allow_request

    response = client.post("/ai/ingest/", json=_payload())

    assert response.status_code == 503
    assert response.json() == {
        "code": "RAG_STORAGE_UNAVAILABLE",
        "message": "RAG dependency is unavailable",
        "retryable": True,
    }
    assert secret_detail not in response.text


@pytest.mark.parametrize(
    "dependency_name",
    ["get_db_connection", "get_baseball_db_connection"],
)
@pytest.mark.parametrize(
    "error_type",
    [
        PoolTimeout,
        psycopg.OperationalError,
        psycopg.InterfaceError,
        TimeoutError,
        OSError,
    ],
    ids=["pool-timeout", "operational", "interface", "oracle-timeout", "os-error"],
)
def test_database_dependencies_map_connection_failures_to_safe_503(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    dependency_name: str,
    error_type: type[Exception],
) -> None:
    from app import deps

    secret_detail = "postgresql://user:secret@db.example/private"
    error = error_type(secret_detail)

    class FailingContext:
        async def __aenter__(self):
            raise error

        async def __aexit__(self, *_args):
            return False

    class FailingPool:
        def connection(self):
            return FailingContext()

        def get_stats(self):
            raise OSError(secret_detail)

    if dependency_name == "get_db_connection":
        monkeypatch.setattr(deps, "get_connection_pool", FailingPool)
        dependency = deps.get_db_connection
    else:
        monkeypatch.setattr(deps, "get_baseball_connection_pool", FailingPool)
        dependency = deps.get_baseball_db_connection

    async def consume_dependency() -> None:
        async for _connection in dependency():
            pass

    with pytest.raises(HTTPException) as raised:
        asyncio.run(consume_dependency())

    assert raised.value.status_code == 503
    assert secret_detail not in str(raised.value.detail)
    assert secret_detail not in caplog.text


@pytest.mark.parametrize(
    "dependency_name",
    ["get_db_connection", "get_baseball_db_connection"],
)
@pytest.mark.parametrize(
    "error_type",
    [
        PoolTimeout,
        psycopg.OperationalError,
        psycopg.InterfaceError,
        TimeoutError,
        OSError,
    ],
    ids=["pool-timeout", "operational", "interface", "timeout", "os-error"],
)
def test_database_dependencies_map_connection_return_failures_to_safe_503(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    dependency_name: str,
    error_type: type[Exception],
) -> None:
    from app import deps

    secret_detail = "oracle+oracledb://user:secret@oracle.example/private"
    error = error_type(secret_detail)

    class FailingReturnContext:
        async def __aenter__(self):
            return object()

        async def __aexit__(self, *_args):
            raise error

    class FailingPool:
        def connection(self):
            return FailingReturnContext()

        def get_stats(self):
            raise OSError(secret_detail)

    if dependency_name == "get_db_connection":
        monkeypatch.setattr(deps, "get_connection_pool", FailingPool)
        dependency = deps.get_db_connection
    else:
        monkeypatch.setattr(deps, "get_baseball_connection_pool", FailingPool)
        dependency = deps.get_baseball_db_connection

    async def consume_dependency() -> None:
        async for _connection in dependency():
            pass

    with pytest.raises(HTTPException) as raised:
        asyncio.run(consume_dependency())

    assert raised.value.status_code == 503
    assert secret_detail not in str(raised.value.detail)
    assert secret_detail not in caplog.text


@pytest.mark.parametrize(
    "dependency_name",
    ["get_db_connection", "get_baseball_db_connection"],
)
def test_database_dependencies_do_not_remap_route_timeout_as_database_failure(
    monkeypatch: pytest.MonkeyPatch,
    dependency_name: str,
) -> None:
    from app import deps

    class SuccessfulContext:
        async def __aenter__(self):
            return object()

        async def __aexit__(self, *_args):
            return False

    class SuccessfulPool:
        def connection(self):
            return SuccessfulContext()

    if dependency_name == "get_db_connection":
        monkeypatch.setattr(deps, "get_connection_pool", SuccessfulPool)
        dependency = deps.get_db_connection
    else:
        monkeypatch.setattr(deps, "get_baseball_connection_pool", SuccessfulPool)
        dependency = deps.get_baseball_db_connection

    async def inject_route_failure() -> None:
        connection_dependency = dependency()
        await connection_dependency.__anext__()
        await connection_dependency.athrow(TimeoutError("synthetic route timeout"))

    with pytest.raises(TimeoutError, match="synthetic route timeout"):
        asyncio.run(inject_route_failure())


def test_baseball_dependency_maps_native_oracle_operational_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app import deps
    from app.core import oracle_baseball

    if oracle_baseball.oracledb is None:
        pytest.skip("python-oracledb is not installed")
    error_type = oracle_baseball.oracledb.OperationalError
    error = error_type("synthetic Oracle connection failure")

    class FailingContext:
        async def __aenter__(self):
            raise error

        async def __aexit__(self, *_args):
            return False

    class FailingPool:
        def connection(self):
            return FailingContext()

    monkeypatch.setattr(deps, "get_baseball_connection_pool", FailingPool)

    async def consume_dependency() -> None:
        async for _connection in deps.get_baseball_db_connection():
            pass

    with pytest.raises(HTTPException) as raised:
        asyncio.run(consume_dependency())

    assert raised.value.status_code == 503
    assert "synthetic Oracle connection failure" not in str(raised.value.detail)


def test_baseball_dependency_maps_native_oracle_return_error_to_safe_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app import deps
    from app.core import oracle_baseball

    if oracle_baseball.oracledb is None:
        pytest.skip("python-oracledb is not installed")
    secret_detail = "oracle+oracledb://user:secret@oracle.example/private"
    error = oracle_baseball.oracledb.OperationalError(secret_detail)

    class FailingReturnContext:
        async def __aenter__(self):
            return object()

        async def __aexit__(self, *_args):
            raise error

    class FailingPool:
        def connection(self):
            return FailingReturnContext()

    monkeypatch.setattr(deps, "get_baseball_connection_pool", FailingPool)

    async def consume_dependency() -> None:
        async for _connection in deps.get_baseball_db_connection():
            pass

    with pytest.raises(HTTPException) as raised:
        asyncio.run(consume_dependency())

    assert raised.value.status_code == 503
    assert secret_detail not in str(raised.value.detail)


@pytest.mark.parametrize("path", ["/ai/chat/completion", "/ai/chat/stream"])
@pytest.mark.parametrize(
    "error_type",
    [
        PoolTimeout,
        psycopg.OperationalError,
        psycopg.InterfaceError,
        TimeoutError,
        OSError,
    ],
    ids=["pool-timeout", "operational", "interface", "oracle-timeout", "os-error"],
)
def test_chat_routes_return_safe_503_for_baseball_connection_failures(
    app_and_client,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    error_type: type[Exception],
) -> None:
    app, client, _main = app_and_client
    from app import deps

    secret_detail = "oracle+oracledb://user:secret@oracle.example/private"
    error = error_type(secret_detail)

    class FailingContext:
        async def __aenter__(self):
            raise error

        async def __aexit__(self, *_args):
            return False

    class FailingPool:
        def connection(self):
            return FailingContext()

    async def general_connection():
        yield object()

    monkeypatch.setattr(deps, "get_baseball_connection_pool", FailingPool)
    app.dependency_overrides[deps.get_db_connection] = general_connection

    response = client.post(
        path,
        json={"question": "2026년 타자 홈런 기록을 알려줘."},
        headers={"X-Internal-Api-Key": "local-rag-test-token"},
    )

    assert response.status_code == 503
    assert secret_detail not in response.text
    assert response.json()["detail"]


@pytest.mark.parametrize("path", ["/ai/chat/completion", "/ai/chat/stream"])
def test_chat_routes_map_native_oracle_operational_error_to_503(
    app_and_client,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
) -> None:
    app, client, _main = app_and_client
    from app import deps
    from app.core import oracle_baseball

    if oracle_baseball.oracledb is None:
        pytest.skip("python-oracledb is not installed")
    error = oracle_baseball.oracledb.OperationalError(
        "oracle+oracledb://user:secret@oracle.example/private"
    )

    class FailingContext:
        async def __aenter__(self):
            raise error

        async def __aexit__(self, *_args):
            return False

    class FailingPool:
        def connection(self):
            return FailingContext()

    async def general_connection():
        yield object()

    monkeypatch.setattr(deps, "get_baseball_connection_pool", FailingPool)
    app.dependency_overrides[deps.get_db_connection] = general_connection

    response = client.post(
        path,
        json={"question": "2026년 타자 홈런 기록을 알려줘."},
        headers={"X-Internal-Api-Key": "local-rag-test-token"},
    )

    assert response.status_code == 503
    assert "secret" not in response.text
    assert "oracle.example" not in response.text


def test_health_is_process_liveness_only(
    app_and_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app, client, _main = app_and_client
    monkeypatch.setenv("BEGA_GIT_SHA", "def456")

    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "UP"
    assert body["git_sha"] == "def456"
    assert body["build_source"] == "env"


def test_ready_returns_component_level_not_ready_contract(
    app_and_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app, client, main_module = app_and_client

    async def not_ready():
        return {
            "status": "NOT_READY",
            "components": {
                "rag_backend": {
                    "status": "UP",
                    "backend": "postgres",
                    "profile": "local-postgres",
                },
                "rag_schema": {
                    "status": "DOWN",
                    "code": "RAG_SCHEMA_NOT_READY",
                },
                "embedding": {
                    "status": "DOWN",
                    "code": "RAG_EMBEDDING_NOT_READY",
                },
            },
        }

    monkeypatch.setattr(main_module, "get_readiness_report", not_ready)

    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json() == {
        "code": "AI_DEPENDENCY_UNAVAILABLE",
        "message": "mandatory AI dependencies are unavailable",
        "retryable": True,
        "status": "NOT_READY",
        "components": {
            "rag_backend": {
                "status": "UP",
                "backend": "postgres",
                "profile": "local-postgres",
            },
            "rag_schema": {
                "status": "DOWN",
                "code": "RAG_SCHEMA_NOT_READY",
            },
            "embedding": {
                "status": "DOWN",
                "code": "RAG_EMBEDDING_NOT_READY",
            },
        },
    }


@pytest.mark.parametrize(
    ("payload", "expected_status"),
    [
        ({"title": "missing fields"}, 422),
        ({**_payload(), "season_year": "not-an-integer"}, 422),
        ({**_payload(), "league_type_code": 123}, 422),
    ],
)
def test_ingest_validation_errors_remain_422(
    app_and_client,
    payload: dict[str, object],
    expected_status: int,
) -> None:
    app, client, _main = app_and_client
    from app.routers import ingest

    async def no_connection_needed():
        yield object()

    app.dependency_overrides[ingest.get_rag_connection] = no_connection_needed
    app.dependency_overrides[ingest.require_rag_write_ready] = lambda: None

    response = client.post(
        "/ai/ingest/",
        json=payload,
        headers={"X-Internal-Api-Key": "local-rag-test-token"},
    )

    assert response.status_code == expected_status


@pytest.mark.parametrize(
    "headers",
    [{}, {"X-Internal-Api-Key": "wrong-token"}],
)
def test_ingest_missing_or_wrong_token_is_401(app_and_client, headers) -> None:
    app, client, _main = app_and_client
    from app.routers import ingest

    async def no_connection_needed():
        yield object()

    app.dependency_overrides[ingest.get_rag_connection] = no_connection_needed
    app.dependency_overrides[ingest.require_rag_write_ready] = lambda: None

    response = client.post("/ai/ingest/", json=_payload(), headers=headers)

    assert response.status_code == 401


@pytest.mark.parametrize(
    ("path", "headers"),
    [
        ("/ai/chat/completion", {}),
        ("/ai/chat/completion", {"X-Internal-Api-Key": "wrong-token"}),
        ("/ai/chat/stream", {}),
        ("/ai/chat/stream", {"X-Internal-Api-Key": "wrong-token"}),
    ],
)
def test_chat_authentication_rejects_before_agent_dependency(
    app_and_client,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    headers: dict[str, str],
) -> None:
    app, client, main_module = app_and_client
    from app.routers import chat_stream

    calls: list[str] = []
    agent_dependency_called = False

    async def record_rate_limit(_request) -> None:
        calls.append("rate_limit")

    def reject_auth(_request, *, x_internal_api_key: str, authorization: str) -> None:
        calls.append("auth")
        raise HTTPException(status_code=401, detail="Invalid internal API token")

    async def unexpected_agent():
        nonlocal agent_dependency_called
        agent_dependency_called = True
        return object()

    monkeypatch.setattr(chat_stream, "rate_limit_chat_dependency", record_rate_limit)
    monkeypatch.setattr(main_module, "require_ai_internal_token", reject_auth)
    app.dependency_overrides[chat_stream._get_chat_agent] = unexpected_agent

    response = client.post(
        path,
        json={"question": "synthetic auth boundary check"},
        headers=headers,
    )

    assert response.status_code == 401
    assert calls == ["rate_limit", "auth"]
    assert agent_dependency_called is False


def test_assembled_chat_routes_preserve_admission_order_and_cache_auth(
    app_and_client,
) -> None:
    app, _client, _main = app_and_client
    from fastapi.routing import APIRoute
    from app.routers import chat_stream

    try:
        from fastapi.routing import iter_route_contexts
    except ImportError:
        iter_route_contexts = None

    if iter_route_contexts is not None:
        api_routes = []
        for ctx in iter_route_contexts(app.routes):
            if not isinstance(ctx.route, APIRoute):
                continue
            dep_calls = []
            for dep in getattr(ctx, "dependencies", ()) or ():
                dep_call = getattr(dep, "dependency", None)
                if dep_call is not None:
                    dep_calls.append(dep_call)
            dep_calls.extend(dep.call for dep in ctx.route.dependant.dependencies)
            api_routes.append((ctx.path or ctx.route.path, ctx.route, dep_calls))
    else:
        api_routes = [
            (route.path, route, [dep.call for dep in route.dependant.dependencies])
            for route in app.routes
            if isinstance(route, APIRoute)
        ]

    routes = {
        (method, path): dep_calls
        for path, route, dep_calls in api_routes
        for method in route.methods or ()
    }
    chat_routes = {
        path: dep_calls
        for path, _route, dep_calls in api_routes
        if path.startswith("/ai/chat/")
    }
    assert chat_routes
    assert all(
        chat_stream.require_ai_internal_token in dep_calls
        for dep_calls in chat_routes.values()
    )

    expected = [
        chat_stream.rate_limit_chat_dependency,
        chat_stream.require_ai_internal_token,
        chat_stream._validate_chat_filters_before_agent,
        chat_stream._get_chat_agent,
    ]

    for path in ("/ai/chat/completion", "/ai/chat/stream"):
        assert routes[("POST", path)] == expected

    assert routes[("GET", "/ai/chat/stream")] == [
        chat_stream.rate_limit_chat_dependency,
        chat_stream.require_ai_internal_token,
        chat_stream._get_chat_agent,
    ]

    for path, method in (
        ("/ai/chat/cache/stats", "GET"),
        ("/ai/chat/cache", "DELETE"),
        ("/ai/chat/cache/{cache_key}", "DELETE"),
    ):
        dependencies = routes[(method, path)]
        assert chat_stream.require_ai_internal_token in dependencies
        assert chat_stream._require_chat_cache_admin in dependencies


def test_assembled_chat_invalid_filters_follow_rate_limit_and_auth(
    app_and_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, client, main_module = app_and_client
    from app.routers import chat_stream

    calls: list[str] = []
    agent_dependency_called = False

    async def record_rate_limit(_request) -> None:
        calls.append("rate_limit")

    def record_auth(_request, *, x_internal_api_key: str, authorization: str) -> None:
        calls.append("auth")

    async def unexpected_agent():
        nonlocal agent_dependency_called
        agent_dependency_called = True
        raise AssertionError("agent must not be initialized for invalid filters")

    monkeypatch.setattr(chat_stream, "rate_limit_chat_dependency", record_rate_limit)
    monkeypatch.setattr(main_module, "require_ai_internal_token", record_auth)
    app.dependency_overrides[chat_stream._get_chat_agent] = unexpected_agent

    response = client.post(
        "/ai/chat/completion",
        json={"question": "assembled app admission order", "filters": []},
        headers={"X-Internal-Api-Key": "local-rag-test-token"},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "filters는 객체 또는 null이어야 합니다."
    assert calls == ["rate_limit", "auth"]
    assert agent_dependency_called is False


@pytest.mark.parametrize("path", ["/ai/chat/completion", "/ai/chat/stream"])
@pytest.mark.parametrize("body_kind", ["oversized-json", "whitespace-padding"])
def test_oversized_chat_request_is_rejected_before_agent(
    app_and_client,
    path: str,
    body_kind: str,
) -> None:
    app, client, _main = app_and_client
    from app.routers import chat_stream

    limit = chat_stream.MAX_CHAT_REQUEST_BYTES
    if body_kind == "oversized-json":
        body = json.dumps({"question": "x" * limit}, ensure_ascii=False).encode("utf-8")
    else:
        prefix = b'{"question":"ok"}'
        body = prefix + b" " * (limit + 1 - len(prefix))
    assert len(body) > limit

    agent_dependency_called = False

    async def unexpected_agent():
        nonlocal agent_dependency_called
        agent_dependency_called = True
        raise AssertionError("agent must not be initialized for an oversized body")

    app.dependency_overrides[chat_stream._get_chat_agent] = unexpected_agent
    response = client.post(
        path,
        content=body,
        headers={
            "Content-Type": "application/json",
            "X-Internal-Api-Key": "local-rag-test-token",
        },
    )

    assert response.status_code == 413
    assert agent_dependency_called is False


@pytest.mark.parametrize(
    ("rejected_by", "expected_status", "expected_calls"),
    [
        ("rate_limit", 429, ["rate_limit"]),
        ("internal_auth", 401, ["rate_limit", "internal_auth"]),
    ],
)
def test_oversized_chat_request_keeps_rate_limit_then_auth_order(
    app_and_client,
    monkeypatch: pytest.MonkeyPatch,
    rejected_by: str,
    expected_status: int,
    expected_calls: list[str],
) -> None:
    _app, client, main_module = app_and_client
    from app.routers import chat_stream

    calls: list[str] = []

    async def rate_limit(request) -> None:
        calls.append("rate_limit")
        if rejected_by == "rate_limit":
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded.",
                headers={"Retry-After": "60"},
            )

    def internal_auth(request, *, x_internal_api_key: str, authorization: str) -> None:
        calls.append("internal_auth")
        if rejected_by == "internal_auth":
            raise HTTPException(status_code=401, detail="Invalid internal API token")

    monkeypatch.setattr(chat_stream, "rate_limit_chat_dependency", rate_limit)
    monkeypatch.setattr(main_module, "require_ai_internal_token", internal_auth)

    response = client.post(
        "/ai/chat/completion",
        content=b'{"question":"ok"}' + b" " * chat_stream.MAX_CHAT_REQUEST_BYTES,
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == expected_status
    assert calls == expected_calls
    if expected_status == 429:
        assert response.headers["Retry-After"] == "60"


@pytest.mark.parametrize("path", ["/ai/chat/completion", "/ai/chat/stream"])
@pytest.mark.parametrize(
    ("headers", "expected_status"),
    [
        ({}, 401),
        ({"X-Internal-Api-Key": "local-rag-test-token"}, 422),
    ],
    ids=["unauthenticated", "authenticated"],
)
def test_malformed_chat_json_is_rate_limited_and_authenticated_before_parse(
    app_and_client,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    headers: dict[str, str],
    expected_status: int,
) -> None:
    _app, client, main_module = app_and_client
    from app.routers import chat_stream

    calls: list[str] = []

    async def rate_limit(_request) -> None:
        calls.append("rate_limit")

    def internal_auth(_request, *, x_internal_api_key: str, authorization: str) -> None:
        calls.append("internal_auth")
        if not x_internal_api_key and not authorization:
            raise HTTPException(status_code=401, detail="Invalid internal API token")

    monkeypatch.setattr(chat_stream, "rate_limit_chat_dependency", rate_limit)
    monkeypatch.setattr(main_module, "require_ai_internal_token", internal_auth)

    response = client.post(
        path,
        content="{",
        headers={"Content-Type": "application/json", **headers},
    )

    assert response.status_code == expected_status
    assert calls == ["rate_limit", "internal_auth"]


@pytest.mark.parametrize("path", ["/ai/chat/completion", "/ai/chat/stream"])
def test_chat_body_preflight_does_not_double_charge_valid_request(
    app_and_client,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
) -> None:
    app, client, main_module = app_and_client
    from app import internal_auth as internal_auth_module
    from app.core.ratelimit import CHAT_RATE_LIMITER
    from app.routers import chat_stream

    calls: list[str] = []
    limiter_checks: list[str] = []
    auth_comparisons: list[tuple[str, str]] = []
    original_rate_limit = chat_stream.rate_limit_chat_dependency
    original_auth = main_module.require_ai_internal_token
    original_limiter_check = CHAT_RATE_LIMITER.check
    original_compare_digest = internal_auth_module.secrets.compare_digest

    async def count_limiter_check(key: str) -> None:
        limiter_checks.append(key)
        await original_limiter_check(key)

    def count_auth_comparison(provided: str, expected: str) -> bool:
        auth_comparisons.append((provided, expected))
        return original_compare_digest(provided, expected)

    async def rate_limit(request) -> None:
        calls.append("rate_limit")
        await original_rate_limit(request)

    def record_internal_auth(
        request, *, x_internal_api_key: str, authorization: str
    ) -> None:
        calls.append("internal_auth")
        original_auth(
            request,
            x_internal_api_key=x_internal_api_key,
            authorization=authorization,
        )

    monkeypatch.setattr(chat_stream, "rate_limit_chat_dependency", rate_limit)
    monkeypatch.setattr(main_module, "require_ai_internal_token", record_internal_auth)
    monkeypatch.setattr(CHAT_RATE_LIMITER, "check", count_limiter_check)
    monkeypatch.setattr(
        internal_auth_module.secrets, "compare_digest", count_auth_comparison
    )
    app.dependency_overrides[chat_stream._get_chat_agent] = lambda: object()
    monkeypatch.setattr(
        chat_stream,
        "_build_static_chat_result",
        AsyncMock(return_value={"answer": "synthetic response"}),
    )
    monkeypatch.setattr(
        chat_stream,
        "_make_static_sse_response",
        AsyncMock(return_value=JSONResponse({"answer": "synthetic response"})),
    )

    response = client.post(
        path,
        json={"question": "synthetic chat preflight"},
        headers={"X-Internal-Api-Key": "local-rag-test-token"},
    )

    assert response.status_code == 200
    assert calls == ["rate_limit", "internal_auth"]
    assert len(limiter_checks) == 1
    assert len(auth_comparisons) == 1


@pytest.mark.parametrize("path", ["/ai/chat/completion", "/ai/chat/stream"])
def test_static_chat_faq_skips_agent_and_operator_database_acquisition(
    app_and_client,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
) -> None:
    app, client, _main = app_and_client
    from app import deps
    from app.routers import chat_stream

    original_get_db_connection = deps.get_db_connection
    original_get_baseball_db_connection = deps.get_baseball_db_connection

    settings = chat_stream.get_settings()
    monkeypatch.setattr(
        chat_stream,
        "get_settings",
        lambda: settings.model_copy(
            update={
                "operator_data_fast_path_enabled": True,
                "chat_queue_enabled": False,
            }
        ),
    )
    database_calls: list[str] = []

    async def forbidden_connection():
        database_calls.append("connection")
        raise AssertionError("static FAQ must not acquire a database connection")
        yield

    def forbidden_pool():
        database_calls.append("operator_pool")
        raise AssertionError("static FAQ must not open the operator-data pool")

    monkeypatch.setattr(deps, "get_db_connection", forbidden_connection)
    monkeypatch.setattr(deps, "get_baseball_db_connection", forbidden_connection)
    monkeypatch.setattr(chat_stream, "get_connection_pool", forbidden_pool)
    app.dependency_overrides[original_get_db_connection] = forbidden_connection
    app.dependency_overrides[original_get_baseball_db_connection] = forbidden_connection

    response = client.post(
        path,
        json={"question": "KBO 리그는 어떤 리그야?"},
        headers={"X-Internal-Api-Key": "local-rag-test-token"},
    )

    assert response.status_code == 200
    assert b"KBO" in response.content
    assert database_calls == []


def test_get_stream_static_faq_skips_agent_and_rag_dependencies(
    app_and_client,
) -> None:
    app, client, _main = app_and_client
    from app import deps
    from app.routers import chat_stream

    dependency_calls: list[str] = []

    async def unexpected_agent():
        dependency_calls.append("agent")
        raise RuntimeError("agent dependency should be skipped for static FAQ")

    async def unexpected_pipeline():
        dependency_calls.append("pipeline")
        raise RuntimeError("RAG dependency should be skipped for static FAQ")

    app.dependency_overrides[chat_stream.get_agent] = unexpected_agent
    app.dependency_overrides[deps.get_rag_pipeline] = unexpected_pipeline

    response = client.get(
        "/ai/chat/stream",
        params={"q": "KBO 리그는 어떤 리그야?"},
        headers={"X-Internal-Api-Key": "local-rag-test-token"},
    )

    assert response.status_code == 200
    assert b"KBO" in response.content
    assert dependency_calls == []


def test_get_stream_dynamic_question_still_reaches_sse_handler(
    app_and_client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, client, _main = app_and_client
    from app.routers import chat_stream

    agent = object()
    stream_response = AsyncMock(return_value=JSONResponse({"path": "dynamic"}))
    app.dependency_overrides[chat_stream._get_chat_agent] = lambda: agent
    monkeypatch.setattr(chat_stream, "_stream_response", stream_response)

    response = client.get(
        "/ai/chat/stream",
        params={"q": "합성 테스트 질문"},
        headers={"X-Internal-Api-Key": "local-rag-test-token"},
    )

    assert response.status_code == 200
    assert response.json() == {"path": "dynamic"}
    stream_response.assert_awaited_once()
    assert stream_response.await_args.args[1] == "합성 테스트 질문"
    assert stream_response.await_args.kwargs["agent"] is agent
    assert stream_response.await_args.kwargs["filters"] is None


@pytest.mark.parametrize(
    ("question", "expected_pool"),
    [
        ("LG 오늘 선발 라인업 알려줘.", "baseball"),
        ("2026년 LG 부상자 명단 알려줘.", "general"),
    ],
)
def test_chat_operator_fast_path_uses_domain_pool(
    monkeypatch: pytest.MonkeyPatch,
    question: str,
    expected_pool: str,
) -> None:
    from app.routers import chat_stream

    class _ConnectionContext:
        def __init__(self, connection: object) -> None:
            self.connection = connection

        async def __aenter__(self) -> object:
            return self.connection

        async def __aexit__(self, exc_type, exc, tb) -> bool:
            return False

    class _Pool:
        def __init__(self, connection: object) -> None:
            self.connection_value = connection
            self.checkout_count = 0

        def connection(self) -> _ConnectionContext:
            self.checkout_count += 1
            return _ConnectionContext(self.connection_value)

    general_connection = object()
    baseball_connection = object()
    general_pool = _Pool(general_connection)
    baseball_pool = _Pool(baseball_connection)
    fast_path = AsyncMock(return_value=None)
    monkeypatch.setattr(
        chat_stream,
        "get_settings",
        lambda: SimpleNamespace(operator_data_fast_path_enabled=True),
    )
    monkeypatch.setattr(chat_stream, "get_connection_pool", lambda: general_pool)
    monkeypatch.setattr(
        chat_stream, "get_baseball_connection_pool", lambda: baseball_pool
    )
    monkeypatch.setattr(chat_stream, "try_build_operator_fast_path_result", fast_path)

    result = asyncio.run(chat_stream._build_static_chat_result(question))

    assert result is not None
    assert result["strategy"] == "manual_baseball_data_required"
    if expected_pool == "baseball":
        assert baseball_pool.checkout_count == 1
        assert general_pool.checkout_count == 0
        fast_path.assert_awaited_once_with(
            baseball_connection, question, domain="baseball"
        )
    else:
        assert general_pool.checkout_count == 1
        assert baseball_pool.checkout_count == 0
        fast_path.assert_awaited_once_with(
            general_connection, question, domain="operator"
        )


def test_chat_mixed_operator_query_does_not_checkout_a_domain_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.routers import chat_stream

    pool_factory = Mock(side_effect=AssertionError("ambiguous query must not checkout"))
    fast_path = AsyncMock()
    monkeypatch.setattr(
        chat_stream,
        "get_settings",
        lambda: SimpleNamespace(operator_data_fast_path_enabled=True),
    )
    monkeypatch.setattr(chat_stream, "get_connection_pool", pool_factory)
    monkeypatch.setattr(chat_stream, "get_baseball_connection_pool", pool_factory)
    monkeypatch.setattr(chat_stream, "try_build_operator_fast_path_result", fast_path)

    result = asyncio.run(
        chat_stream._build_static_chat_result(
            "2026-06-05 LG 라인업과 부상자 명단 알려줘."
        )
    )

    assert result is not None
    assert result["strategy"] == "manual_baseball_data_required"
    pool_factory.assert_not_called()
    fast_path.assert_not_awaited()


@pytest.mark.parametrize("path", ["/ai/chat/completion", "/ai/chat/stream"])
@pytest.mark.parametrize(
    "question",
    ["2026년 타자 홈런 기록을 알려줘.", "오늘 KBO 경기 결과 알려줘"],
    ids=["dynamic-query", "manual-data-required"],
)
def test_database_dependent_chat_keeps_database_unavailable_response(
    app_and_client,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    question: str,
) -> None:
    _app, client, _main = app_and_client
    from app import deps
    from app.routers import chat_stream

    original_get_db_connection = deps.get_db_connection
    original_get_baseball_db_connection = deps.get_baseball_db_connection

    async def unavailable_connection():
        raise HTTPException(
            status_code=503,
            detail="데이터베이스 연결이 일시적으로 불안정합니다.",
        )
        yield

    monkeypatch.setattr(deps, "get_db_connection", unavailable_connection)
    monkeypatch.setattr(deps, "get_baseball_db_connection", unavailable_connection)
    _app.dependency_overrides[original_get_db_connection] = unavailable_connection
    _app.dependency_overrides[original_get_baseball_db_connection] = (
        unavailable_connection
    )

    response = client.post(
        path,
        json={"question": question},
        headers={"X-Internal-Api-Key": "local-rag-test-token"},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "데이터베이스 연결이 일시적으로 불안정합니다."


def test_chat_body_limit_rejects_oversized_chunked_request(
    app_and_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app import main as main_module
    from app.main import ChatRequestBodySizeLimitMiddleware
    from app.routers import chat_stream

    async def allow_rate_limit(_request) -> None:
        return None

    def allow_auth(_request, *, x_internal_api_key: str, authorization: str) -> None:
        return None

    monkeypatch.setattr(chat_stream, "rate_limit_chat_dependency", allow_rate_limit)
    monkeypatch.setattr(main_module, "require_ai_internal_token", allow_auth)

    limit = 12 * 1024
    chunks = [b"x" * limit, b"y"]
    sent: list[dict[str, object]] = []

    async def receive() -> dict[str, object]:
        body = chunks.pop(0)
        return {
            "type": "http.request",
            "body": body,
            "more_body": bool(chunks),
        }

    async def downstream(scope, wrapped_receive, send) -> None:
        while True:
            message = await wrapped_receive()
            if not message.get("more_body"):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    async def send(message: dict[str, object]) -> None:
        sent.append(message)

    async def run() -> None:
        middleware = ChatRequestBodySizeLimitMiddleware(downstream, max_bytes=limit)
        await middleware(
            {
                "type": "http",
                "method": "POST",
                "path": "/ai/chat/stream",
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"x-internal-api-key", b"local-rag-test-token"),
                ],
            },
            receive,
            send,
        )

    asyncio.run(run())

    response_start = next(
        message for message in sent if message["type"] == "http.response.start"
    )
    assert response_start["status"] == 413
    response_body = next(
        message for message in sent if message["type"] == "http.response.body"
    )
    assert json.loads(response_body["body"]) == {
        "detail": "요청 본문이 너무 큽니다. 최대 12KB까지 허용됩니다."
    }


def test_chat_body_limit_rejects_chunked_request_in_full_app(
    app_and_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _client, main_module = app_and_client
    from app.routers import chat_stream

    async def allow_rate_limit(_request) -> None:
        return None

    def allow_auth(_request, *, x_internal_api_key: str, authorization: str) -> None:
        return None

    monkeypatch.setattr(chat_stream, "rate_limit_chat_dependency", allow_rate_limit)
    monkeypatch.setattr(main_module, "require_ai_internal_token", allow_auth)

    limit = chat_stream.MAX_CHAT_REQUEST_BYTES
    prefix = b'{"question":"chunked body"}'
    body = prefix + b" " * (limit + 1 - len(prefix))
    chunks = [body[:limit], body[limit:]]
    sent: list[dict[str, object]] = []

    async def receive() -> dict[str, object]:
        if not chunks:
            return {"type": "http.disconnect"}
        chunk = chunks.pop(0)
        return {
            "type": "http.request",
            "body": chunk,
            "more_body": bool(chunks),
        }

    async def send(message: dict[str, object]) -> None:
        sent.append(message)

    async def run() -> None:
        await app(
            {
                "type": "http",
                "asgi": {"version": "3.0", "spec_version": "2.3"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/ai/chat/stream",
                "raw_path": b"/ai/chat/stream",
                "query_string": b"",
                "root_path": "",
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"transfer-encoding", b"chunked"),
                    (b"x-internal-api-key", b"local-rag-test-token"),
                ],
                "client": ("testclient", 12345),
                "server": ("testserver", 80),
                "state": {},
            },
            receive,
            send,
        )

    asyncio.run(run())

    response_start = next(
        message for message in sent if message["type"] == "http.response.start"
    )
    assert response_start["status"] == 413


def test_assembled_chat_cache_admin_still_requires_both_tokens(
    app_and_client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _app, client, _main = app_and_client
    from app.routers import chat_stream

    monkeypatch.setattr(
        chat_stream,
        "get_settings",
        lambda: SimpleNamespace(
            chat_cache_admin_enabled=True,
            chat_cache_admin_token="admin-token",
        ),
    )

    routes = [
        ("GET", "/ai/chat/cache/stats"),
        ("DELETE", "/ai/chat/cache?intent=local-test"),
        ("DELETE", "/ai/chat/cache/local-test-key"),
    ]
    for method, path in routes:
        missing_internal = client.request(
            method,
            path,
            headers={"X-Cache-Admin-Token": "admin-token"},
        )
        missing_admin = client.request(
            method,
            path,
            headers={"X-Internal-Api-Key": "local-rag-test-token"},
        )

        assert missing_internal.status_code == 401
        assert missing_admin.status_code == 401


@pytest.mark.parametrize(
    "code",
    [
        "RAG_STORAGE_UNAVAILABLE",
        "RAG_SCHEMA_NOT_READY",
        "RAG_VECTOR_INDEX_NOT_READY",
    ],
)
def test_ingest_readiness_dependency_failures_are_structured_503(
    app_and_client,
    code: str,
) -> None:
    app, client, _main = app_and_client
    from app.routers import ingest

    async def no_connection_needed():
        yield object()

    async def dependency_down():
        raise RagDependencyUnavailable(code)

    app.dependency_overrides[ingest.get_rag_connection] = no_connection_needed
    app.dependency_overrides[ingest.require_rag_write_ready] = dependency_down

    response = client.post(
        "/ai/ingest/",
        json=_payload(),
        headers={"X-Internal-Api-Key": "local-rag-test-token"},
    )

    assert response.status_code == 503
    assert response.json() == {
        "code": code,
        "message": "RAG dependency is unavailable",
        "retryable": True,
    }


@pytest.mark.parametrize(
    "error_type",
    [EmbeddingError, InvalidEmbeddingResponseError],
)
def test_ingest_embedding_failure_is_structured_503(
    app_and_client,
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[EmbeddingError],
) -> None:
    app, client, _main = app_and_client
    from app.routers import ingest

    class _Cursor:
        async def execute(self, *_args, **_kwargs):
            return None

        async def fetchall(self):
            return []

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

    class _Connection:
        def cursor(self):
            return _Cursor()

    async def connection():
        yield _Connection()

    async def embedding_down(*_args, **_kwargs):
        raise error_type("provider response containing a-secret-value")

    app.dependency_overrides[ingest.get_rag_connection] = connection
    app.dependency_overrides[ingest.require_rag_write_ready] = lambda: None
    monkeypatch.setattr(
        ingest,
        "smart_chunks",
        lambda _text, settings=None: [
            "로컬 RAG 계약 검증을 위한 문서이며 외부 데이터 없이 임베딩 의존성 "
            "실패가 구조화된 응답으로 변환되는지 확인할 만큼 충분히 긴 내용입니다."
        ],
    )
    monkeypatch.setattr(ingest, "async_embed_texts", embedding_down)

    response = client.post(
        "/ai/ingest/",
        json=_payload(),
        headers={"X-Internal-Api-Key": "local-rag-test-token"},
    )

    assert response.status_code == 503
    assert response.json()["code"] == "RAG_EMBEDDING_NOT_READY"
    assert "a-secret-value" not in response.text


def test_ingest_unexpected_code_defect_remains_500(
    app_and_client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, client, _main = app_and_client
    from app.routers import ingest

    async def connection():
        yield object()

    app.dependency_overrides[ingest.get_rag_connection] = connection
    app.dependency_overrides[ingest.require_rag_write_ready] = lambda: None
    monkeypatch.setattr(
        ingest,
        "smart_chunks",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError("unexpected implementation defect")
        ),
    )

    response = client.post(
        "/ai/ingest/",
        json=_payload(),
        headers={"X-Internal-Api-Key": "local-rag-test-token"},
    )

    assert response.status_code == 500
    assert "unexpected implementation defect" not in response.text


def test_connection_acquisition_failure_is_structured_503(
    app_and_client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _app, client, _main = app_and_client
    from app import deps

    class _Context:
        async def __aenter__(self):
            raise psycopg.OperationalError("postgresql://user:secret@postgres/rag")

        async def __aexit__(self, *_args):
            return False

    pool = SimpleNamespace(backend="fake", connection=lambda: _Context())
    monkeypatch.setattr(deps, "get_rag_connection_pool", lambda: pool)

    response = client.post(
        "/ai/ingest/",
        json=_payload(),
        headers={"X-Internal-Api-Key": "local-rag-test-token"},
    )

    assert response.status_code == 503
    assert response.json()["code"] == "RAG_STORAGE_UNAVAILABLE"
    assert "secret" not in response.text


@pytest.mark.parametrize(
    ("state_key", "code"),
    [
        ("db_error", "RAG_STORAGE_UNAVAILABLE"),
        ("embedding_error", "RAG_EMBEDDING_NOT_READY"),
    ],
)
def test_search_dependency_failure_is_not_disguised_as_empty_results(
    app_and_client,
    state_key: str,
    code: str,
) -> None:
    app, client, _main = app_and_client
    from app.routers import search

    class _Pipeline:
        async def retrieve(self, *_args, retrieval_state=None, **_kwargs):
            retrieval_state[state_key] = "credential-bearing dependency detail"
            return []

    app.dependency_overrides[search.get_rag_pipeline] = lambda: _Pipeline()
    app.dependency_overrides[search.require_rag_read_ready] = lambda: None

    response = client.get(
        "/ai/search/",
        params={"q": "로컬 계약", "use_multi_query": "false"},
        headers={"X-Internal-Api-Key": "local-rag-test-token"},
    )

    assert response.status_code == 503
    assert response.json()["code"] == code
    assert "credential-bearing" not in response.text


def test_debug_search_includes_zero_similarity_in_metrics(app_and_client) -> None:
    app, client, _main = app_and_client
    from app.routers import search

    class _Pipeline:
        async def retrieve(self, *_args, **_kwargs):
            return [
                {"title": "zero similarity", "similarity": 0.0},
                {"title": "positive similarity", "similarity": 0.8},
            ]

    app.dependency_overrides[search.get_rag_pipeline] = lambda: _Pipeline()
    app.dependency_overrides[search.require_rag_read_ready] = lambda: None
    app.dependency_overrides[search.rate_limit_debug_dependency] = lambda: None

    response = client.get(
        "/ai/search/",
        params={"q": "합성 similarity metrics", "limit": 2, "use_multi_query": "false"},
        headers={"X-Internal-Api-Key": "local-rag-test-token"},
    )

    assert response.status_code == 200
    metrics = response.json()["performance_metrics"]
    assert metrics["avg_similarity"] == 0.4
    assert metrics["similarity_range"] == {"min": 0.0, "max": 0.8}


def test_compare_methods_averages_only_requested_top_results(
    app_and_client,
) -> None:
    app, client, _main = app_and_client
    from app.routers import search

    class _Pipeline:
        def __init__(self) -> None:
            self.requested_limits: list[int] = []

        async def retrieve(self, *_args, limit, **_kwargs):
            self.requested_limits.append(limit)
            return [
                {
                    "title": f"single-{index}",
                    "similarity": 0.01 if index == 0 else 0.51,
                }
                for index in range(limit)
            ]

        async def retrieve_with_multi_query(self, *_args, limit, **_kwargs):
            self.requested_limits.append(limit)
            return [
                {
                    "title": f"multi-{index}",
                    "similarity": 0.51 if index == 0 else 0.01,
                }
                for index in range(limit)
            ]

    pipeline = _Pipeline()
    app.dependency_overrides[search.get_rag_pipeline] = lambda: pipeline
    app.dependency_overrides[search.require_rag_read_ready] = lambda: None

    response = client.get(
        "/ai/search/compare-methods",
        params={"q": "상위 100명 홈런 순위", "limit": 1},
        headers={"X-Internal-Api-Key": "local-rag-test-token"},
    )

    assert response.status_code == 200
    comparison = response.json()["comparison"]
    assert pipeline.requested_limits == [60, 60]
    assert comparison["single_query"]["results_count"] == 60
    assert comparison["single_query"]["compared_count"] == 1
    assert comparison["single_query"]["avg_similarity"] == 0.01
    assert comparison["multi_query"]["results_count"] == 60
    assert comparison["multi_query"]["compared_count"] == 1
    assert comparison["multi_query"]["avg_similarity"] == 0.51


@pytest.mark.parametrize(
    (
        "single_similarities",
        "multi_similarities",
        "expected_single_count",
        "expected_single_avg",
        "expected_multi_count",
        "expected_multi_avg",
    ),
    [
        ([0.2], [0.4, 0.6, 0.8], 1, 0.2, 2, 0.5),
        ([], [0.25], 0, 0, 1, 0.25),
    ],
)
def test_compare_methods_reports_short_and_empty_result_counts(
    app_and_client,
    single_similarities: list[float],
    multi_similarities: list[float],
    expected_single_count: int,
    expected_single_avg: float,
    expected_multi_count: int,
    expected_multi_avg: float,
) -> None:
    app, client, _main = app_and_client
    from app.routers import search

    class _Pipeline:
        async def retrieve(self, *_args, **_kwargs):
            return [{"similarity": value} for value in single_similarities]

        async def retrieve_with_multi_query(self, *_args, **_kwargs):
            return [{"similarity": value} for value in multi_similarities]

    app.dependency_overrides[search.get_rag_pipeline] = lambda: _Pipeline()
    app.dependency_overrides[search.require_rag_read_ready] = lambda: None

    response = client.get(
        "/ai/search/compare-methods",
        params={"q": "로컬 비교", "limit": 2},
        headers={"X-Internal-Api-Key": "local-rag-test-token"},
    )

    assert response.status_code == 200
    comparison = response.json()["comparison"]
    assert comparison["single_query"]["results_count"] == len(single_similarities)
    assert comparison["single_query"]["compared_count"] == expected_single_count
    assert comparison["single_query"]["avg_similarity"] == expected_single_avg
    assert comparison["multi_query"]["results_count"] == len(multi_similarities)
    assert comparison["multi_query"]["compared_count"] == expected_multi_count
    assert comparison["multi_query"]["avg_similarity"] == expected_multi_avg
