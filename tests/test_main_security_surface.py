import asyncio
import json

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from app.config import get_settings
from app.internal_auth import require_ai_internal_token


def _iter_api_routes(app) -> list[tuple[str, APIRoute, list]]:
    try:
        from fastapi.routing import iter_route_contexts
    except ImportError:
        iter_route_contexts = None

    if iter_route_contexts is not None:
        items = []
        for ctx in iter_route_contexts(app.routes):
            if not isinstance(ctx.route, APIRoute):
                continue
            dep_calls = []
            for dep in getattr(ctx, "dependencies", ()) or ():
                dep_call = getattr(dep, "dependency", None)
                if dep_call is not None:
                    dep_calls.append(dep_call)
            dep_calls.extend(dep.call for dep in ctx.route.dependant.dependencies)
            items.append((ctx.path or ctx.route.path, ctx.route, dep_calls))
        return items

    return [
        (route.path, route, [dep.call for dep in route.dependant.dependencies])
        for route in app.routes
        if isinstance(route, APIRoute)
    ]


def _route_paths(app) -> set[str]:
    paths = {getattr(route, "path", "") for route in app.routes}
    paths.update(path for path, _route, _deps in _iter_api_routes(app))
    return paths


def _has_cors_middleware(app) -> bool:
    return any(middleware.cls is CORSMiddleware for middleware in app.user_middleware)


def test_create_app_disables_docs_and_metrics_by_default_in_production(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("AI_INTERNAL_TOKEN", "a-strong-prod-token")
    monkeypatch.setenv("CORS_ORIGINS", "https://www.begabaseball.xyz")
    monkeypatch.delenv("AI_DOCS_ENABLED", raising=False)
    monkeypatch.delenv("AI_METRICS_ENABLED", raising=False)
    get_settings.cache_clear()

    from app.main import create_app

    app = create_app()
    paths = _route_paths(app)

    assert "/docs" not in paths
    assert "/redoc" not in paths
    assert "/openapi.json" not in paths
    assert "/metrics" not in paths
    assert "/ai/metrics" not in paths
    assert "/health" in paths
    assert "/ready" in paths
    assert _has_cors_middleware(app) is False


def test_create_app_keeps_metrics_when_explicitly_enabled(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("AI_INTERNAL_TOKEN", "a-strong-prod-token")
    monkeypatch.setenv("CORS_ORIGINS", "https://www.begabaseball.xyz")
    monkeypatch.setenv("AI_DOCS_ENABLED", "false")
    monkeypatch.setenv("AI_METRICS_ENABLED", "true")
    get_settings.cache_clear()

    from app.main import create_app

    app = create_app()
    paths = _route_paths(app)

    assert "/docs" not in paths
    assert "/metrics" in paths
    assert "/ai/metrics" in paths


def test_create_app_keeps_cors_for_local_direct_development(monkeypatch):
    monkeypatch.setenv("APP_ENV", "local")
    monkeypatch.setenv("AI_INTERNAL_TOKEN", "local-test-token")
    monkeypatch.setenv("CORS_ORIGINS", "http://localhost:5176")
    monkeypatch.delenv("AI_DIRECT_BROWSER_ACCESS_ENABLED", raising=False)
    get_settings.cache_clear()

    from app.main import create_app

    app = create_app()

    assert _has_cors_middleware(app) is True


def test_internal_router_registration_protects_routes_without_endpoint_dependency(
    monkeypatch,
):
    monkeypatch.setenv("APP_ENV", "local")
    monkeypatch.setenv("AI_INTERNAL_TOKEN", "local-test-token")
    get_settings.cache_clear()

    from app.main import _include_internal_router

    app = FastAPI()
    router = APIRouter(prefix="/probe")

    @router.get("/unprotected-at-endpoint")
    async def unprotected_at_endpoint():
        return {"ok": True}

    _include_internal_router(app, router)

    client = TestClient(app)
    assert client.get("/probe/unprotected-at-endpoint").status_code == 401
    assert (
        client.get(
            "/probe/unprotected-at-endpoint",
            headers={"X-Internal-Api-Key": "local-test-token"},
        ).status_code
        == 200
    )


def test_create_app_registers_every_business_router_with_internal_auth(monkeypatch):
    monkeypatch.setenv("APP_ENV", "local")
    monkeypatch.setenv("AI_INTERNAL_TOKEN", "local-test-token")
    get_settings.cache_clear()

    import app.main as main_module

    original_include_router = FastAPI.include_router
    registrations = []
    direct_registrations = []
    include_router_depth = 0
    direct_registration_depth = 0

    def record_router_registration(app, router, *args, **kwargs):
        nonlocal include_router_depth
        registrations.append((router, args, kwargs))
        include_router_depth += 1
        try:
            return original_include_router(app, router, *args, **kwargs)
        finally:
            include_router_depth -= 1

    monkeypatch.setattr(
        FastAPI,
        "include_router",
        record_router_registration,
    )

    direct_route_methods = (
        "api_route",
        "get",
        "post",
        "put",
        "patch",
        "delete",
        "options",
        "head",
        "trace",
        "websocket",
        "websocket_route",
        "add_api_route",
        "add_api_websocket_route",
    )
    for method_name in direct_route_methods:
        original_method = getattr(FastAPI, method_name)

        def record_direct_registration(
            app,
            path,
            *args,
            _method_name=method_name,
            _original_method=original_method,
            **kwargs,
        ):
            nonlocal direct_registration_depth
            is_outer_direct_registration = (
                include_router_depth == 0 and direct_registration_depth == 0
            )
            if is_outer_direct_registration:
                direct_registrations.append((_method_name, path))
            direct_registration_depth += 1
            try:
                return _original_method(app, path, *args, **kwargs)
            finally:
                direct_registration_depth -= 1

        monkeypatch.setattr(
            FastAPI,
            method_name,
            record_direct_registration,
        )

    app = main_module.create_app()

    assert [router for router, _args, _kwargs in registrations] == [
        main_module.chat_stream.router,
        main_module.feedback.router,
        main_module.search.router,
        main_module.ingest.router,
        main_module.vision.router,
        main_module.vision.router,
        main_module.coach.router,
        main_module.coach.router,
        main_module.coach_auto_brief_ops.router,
        main_module.moderation.router,
        main_module.release_decision.router,
    ]
    assert all(
        any(
            getattr(dependency, "dependency", None) is require_ai_internal_token
            for dependency in kwargs.get("dependencies", [])
        )
        for router, _args, kwargs in registrations
        if router is not main_module.chat_stream.router
    )
    assembled_chat_routes = [
        (path, route, dep_calls)
        for path, route, dep_calls in _iter_api_routes(app)
        if path.startswith("/ai/chat/")
    ]
    assert assembled_chat_routes
    assert all(
        require_ai_internal_token in dep_calls
        for _path, _route, dep_calls in assembled_chat_routes
    )
    for target_path in ("/ai/chat/completion", "/ai/chat/stream"):
        dependencies = next(
            dep_calls
            for path, route, dep_calls in assembled_chat_routes
            if path == target_path and "POST" in route.methods
        )
        assert dependencies[:4] == [
            main_module.chat_stream.rate_limit_chat_dependency,
            require_ai_internal_token,
            main_module.chat_stream._validate_chat_filters_before_agent,
            main_module.chat_stream._get_chat_agent,
        ]
    assert direct_registrations == [("get", "/health"), ("get", "/ready")]

    assert TestClient(app).get("/health").status_code == 200


def test_openapi_marks_business_operations_as_internal(monkeypatch):
    monkeypatch.setenv("APP_ENV", "local")
    monkeypatch.setenv("AI_INTERNAL_TOKEN", "local-test-token")
    monkeypatch.setenv("AI_DOCS_ENABLED", "true")
    get_settings.cache_clear()

    from app.main import create_app

    schema = create_app().openapi()

    assert schema["paths"]["/ai/chat/completion"]["post"]["security"] == [
        {"InternalApiKey": []}
    ]
    assert "security" not in schema["paths"]["/health"]["get"]
    assert "security" not in schema["paths"]["/ready"]["get"]
    assert schema["components"]["securitySchemes"]["InternalApiKey"] == {
        "type": "apiKey",
        "in": "header",
        "name": "X-Internal-Api-Key",
        "description": (
            "AI 내부 호출용 키. Authorization Bearer 토큰을 사용할 수 있습니다."
        ),
    }


def test_ready_returns_standard_degraded_contract(monkeypatch):
    monkeypatch.setenv("APP_ENV", "local")
    monkeypatch.setenv("AI_INTERNAL_TOKEN", "local-test-token")
    get_settings.cache_clear()

    from app import main as main_module

    async def degraded():
        return {
            "status": "NOT_READY",
            "components": {
                "rag_schema": {
                    "status": "DOWN",
                    "code": "RAG_SCHEMA_NOT_READY",
                }
            },
        }

    monkeypatch.setattr(main_module, "get_readiness_report", degraded)
    app = main_module.create_app()
    route = next(
        route for route in app.routes if getattr(route, "path", "") == "/ready"
    )

    response = asyncio.run(route.endpoint())

    assert response.status_code == 503
    payload = json.loads(response.body)
    assert payload == {
        "code": "AI_DEPENDENCY_UNAVAILABLE",
        "message": "mandatory AI dependencies are unavailable",
        "retryable": True,
        "status": "NOT_READY",
        "components": {
            "rag_schema": {
                "status": "DOWN",
                "code": "RAG_SCHEMA_NOT_READY",
            }
        },
    }
    openapi = app.openapi()
    response_schema = openapi["paths"]["/ready"]["get"]["responses"]["503"]["content"][
        "application/json"
    ]["schema"]
    assert response_schema["$ref"].endswith("/AIReadinessUnavailableResponse")


def test_deps_reexports_canonical_internal_auth_dependency():
    from app.deps import require_ai_internal_token as deps_auth

    assert deps_auth is require_ai_internal_token


def test_request_id_middleware_is_outermost_over_cors(monkeypatch):
    monkeypatch.setenv("APP_ENV", "local")
    monkeypatch.setenv("AI_INTERNAL_TOKEN", "local-test-token")
    monkeypatch.setenv("CORS_ORIGINS", "http://localhost:5176")
    monkeypatch.delenv("AI_DIRECT_BROWSER_ACCESS_ENABLED", raising=False)
    get_settings.cache_clear()

    from app.main import create_app
    from app.observability.tracing import RequestIdMiddleware

    app = create_app()
    middleware_classes = [middleware.cls for middleware in app.user_middleware]
    assert RequestIdMiddleware in middleware_classes
    assert CORSMiddleware in middleware_classes
    # Starlette stores user_middleware outermost-first (index 0 is outermost).
    assert middleware_classes.index(RequestIdMiddleware) < middleware_classes.index(
        CORSMiddleware
    )

    client = TestClient(app)
    preflight = client.options(
        "/health",
        headers={
            "Origin": "http://localhost:5176",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert preflight.headers.get("X-Request-ID")


def test_metrics_mounts_require_internal_api_token(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("AI_INTERNAL_TOKEN", "a-strong-prod-token")
    monkeypatch.setenv("CORS_ORIGINS", "https://www.begabaseball.xyz")
    monkeypatch.setenv("AI_DOCS_ENABLED", "false")
    monkeypatch.setenv("AI_METRICS_ENABLED", "true")
    get_settings.cache_clear()

    from app.main import create_app

    app = create_app()
    client = TestClient(app)

    for path in ("/metrics", "/ai/metrics"):
        assert client.get(path).status_code == 401
        assert (
            client.get(
                path,
                headers={"X-Internal-Api-Key": "a-strong-prod-token"},
            ).status_code
            == 200
        )
        assert (
            client.get(
                path,
                headers={"Authorization": "Bearer a-strong-prod-token"},
            ).status_code
            == 200
        )
