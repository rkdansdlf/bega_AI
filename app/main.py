"""FastAPI 애플리케이션의 생성 및 구성을 담당하는 메인 모듈입니다.

이 파일은 FastAPI 앱 인스턴스를 생성하고, 미들웨어, 라우터, 생명주기(lifespan) 이벤트 등
애플리케이션의 핵심 구성 요소를 설정하는 팩토리 함수를 포함합니다.
"""

import secrets
from typing import Any, Literal

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .config import get_settings
from .core.errors import (
    AIDependencyUnavailable,
    ai_dependency_unavailable_handler,
)
from .core.rag_runtime import (
    RagDependencyUnavailable,
    rag_dependency_unavailable_handler,
)
from .deprecation import LegacyApiDeprecationMiddleware
from .deps import get_readiness_report, lifespan
from .core.security_metrics import record_security_event
from .internal_auth import (
    _extract_internal_token_from_authorization,
    require_ai_internal_token,
)
from .routers import (
    chat_stream,
    feedback,
    search,
    ingest,
    vision,
    coach,
    coach_auto_brief_ops,
    moderation,
    release_decision,
)
from .streaming.http_errors import install_ai_stream_http_error_handler


class AIReadinessResponse(BaseModel):
    status: Literal["UP"]
    components: dict[str, dict[str, Any]]


class AIReadinessUnavailableResponse(BaseModel):
    code: Literal["AI_DEPENDENCY_UNAVAILABLE"]
    message: str
    retryable: bool
    status: Literal["NOT_READY"]
    components: dict[str, dict[str, Any]]


class _ChatRequestBodyTooLarge(Exception):
    pass


class ChatRequestBodySizeLimitMiddleware:
    """Bound raw JSON bodies for chat POST routes before request parsing."""

    _PATHS = {"/ai/chat/completion", "/ai/chat/stream"}

    def __init__(self, app: ASGIApp, *, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope.get("type") != "http"
            or scope.get("method") != "POST"
            or scope.get("path") not in self._PATHS
        ):
            await self.app(scope, receive, send)
            return

        request = Request(scope, receive=receive)
        try:
            await chat_stream.rate_limit_chat_dependency(request)
            require_ai_internal_token(
                request,
                x_internal_api_key=request.headers.get("X-Internal-Api-Key", ""),
                authorization=request.headers.get("Authorization", ""),
            )
        except HTTPException as exc:
            response = JSONResponse(
                status_code=exc.status_code,
                content={"detail": exc.detail},
                headers=exc.headers,
            )
            await response(scope, receive, send)
            return

        scope.setdefault("state", {})["_ai_chat_admission_checked"] = True

        headers = dict(scope.get("headers", []))
        content_length = headers.get(b"content-length")
        if content_length is not None:
            try:
                if int(content_length) > self.max_bytes:
                    await self._respond_too_large(scope, receive, send)
                    return
            except ValueError:
                pass

        received_bytes = 0
        body_too_large = False
        response_started = False

        async def receive_with_limit() -> Message:
            nonlocal received_bytes, body_too_large
            message = await receive()
            if message.get("type") == "http.request":
                received_bytes += len(message.get("body", b""))
                if received_bytes > self.max_bytes:
                    body_too_large = True
                    raise _ChatRequestBodyTooLarge
            return message

        async def track_response_start(message: Message) -> None:
            nonlocal response_started
            if body_too_large:
                return
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, receive_with_limit, track_response_start)
        except _ChatRequestBodyTooLarge:
            pass

        if body_too_large and not response_started:
            await self._respond_too_large(scope, receive, send)

    async def _respond_too_large(
        self, scope: Scope, receive: Receive, send: Send
    ) -> None:
        response = JSONResponse(
            status_code=413,
            content={
                "detail": (
                    "요청 본문이 너무 큽니다. 최대 "
                    f"{self.max_bytes // 1024}KB까지 허용됩니다."
                )
            },
        )
        await response(scope, receive, send)


class _InternalTokenProtectedASGI:
    """Protect mounted ASGI apps (e.g. Prometheus /metrics) with the internal API token."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = {
            key.decode("latin-1").lower(): value.decode("latin-1")
            for key, value in scope.get("headers", ())
        }
        endpoint = str(scope.get("root_path", "") or scope.get("path", "/metrics"))
        expected_token = (
            getattr(get_settings(), "resolved_ai_internal_token", "") or ""
        ).strip()
        if not expected_token:
            record_security_event(
                "AI_INTERNAL_AUTH_MISCONFIGURED",
                endpoint=endpoint,
                detail="missing_ai_internal_token",
            )
            response = JSONResponse(
                status_code=503,
                content={"detail": "AI internal authentication is not configured"},
            )
            await response(scope, receive, send)
            return

        provided_token = headers.get(
            "x-internal-api-key", ""
        ).strip() or _extract_internal_token_from_authorization(
            headers.get("authorization", "")
        )
        if not provided_token or not secrets.compare_digest(
            provided_token, expected_token
        ):
            record_security_event(
                "AI_INTERNAL_AUTH_REJECT",
                endpoint=endpoint,
                detail="missing_or_invalid_token",
            )
            response = JSONResponse(
                status_code=401,
                content={"detail": "Invalid internal API token"},
            )
            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)


def _include_internal_router(
    app: FastAPI,
    router: APIRouter,
    *,
    prefix: str = "",
    deprecated: bool | None = None,
) -> None:
    """내부 업무 라우터를 공통 토큰 인증과 함께 등록합니다."""
    app.include_router(
        router,
        prefix=prefix,
        dependencies=[Depends(require_ai_internal_token)],
        deprecated=deprecated,
    )


def create_app() -> FastAPI:
    """FastAPI 애플리케이션을 생성하고 구성합니다.

    Returns:
        구성된 FastAPI 애플리케이션 인스턴스.
    """
    settings = get_settings()  # 애플리케이션 설정 로드

    # [Security] 운영 환경에서 내부 토큰 오설정(미설정/공개 기본값) 시 기동 거부.
    settings.validate_internal_token_security()
    settings.validate_database_pool_budget()

    # Sentry Init
    import sentry_sdk

    if settings.sentry_dsn:
        sentry_sdk.init(
            dsn=settings.sentry_dsn,
            traces_sample_rate=settings.sentry_traces_sample_rate,
            profiles_sample_rate=settings.sentry_profiles_sample_rate,
        )

    # FastAPI 앱 인스턴스 생성 및 기본 설정
    api_docs_enabled = settings.api_docs_enabled
    app = FastAPI(
        title=settings.app_name,
        debug=settings.debug,
        lifespan=lifespan,  # 애플리케이션 시작/종료 시 이벤트 처리
        docs_url="/docs" if api_docs_enabled else None,
        redoc_url="/redoc" if api_docs_enabled else None,
        openapi_url="/openapi.json" if api_docs_enabled else None,
    )
    app.add_exception_handler(
        AIDependencyUnavailable,
        ai_dependency_unavailable_handler,
    )
    app.add_exception_handler(
        RagDependencyUnavailable,
        rag_dependency_unavailable_handler,
    )
    install_ai_stream_http_error_handler(app)
    app.add_middleware(LegacyApiDeprecationMiddleware)
    app.add_middleware(
        ChatRequestBodySizeLimitMiddleware,
        max_bytes=chat_stream.MAX_CHAT_REQUEST_BYTES,
    )
    # 브라우저의 FastAPI 직접 호출은 로컬 개발 또는 명시적 opt-in에서만 허용합니다.
    # Starlette는 add_middleware를 LIFO 순으로 감싸므로 CORSMiddleware를 먼저 등록해
    # RequestIdMiddleware가 실제 최외곽에서 CORS preflight/거절 응답에도 X-Request-ID를 부여하도록 합니다.
    if settings.browser_direct_access_enabled and settings.cors_allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_allowed_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    # Outermost: every response carries X-Request-ID, logs/Sentry share the id.
    app.add_middleware(RequestIdMiddleware)

    # API 라우터 등록
    # 각 라우터는 특정 기능 그룹(채팅, 검색, 데이터 수집)에 대한 엔드포인트를 정의합니다.
    # Chat routes carry endpoint-specific admission order and enforce the
    # internal token on each internal route. Router-level auth here would run
    # before route-level rate limits and initialize dependencies out of order.
    app.include_router(chat_stream.router)
    _include_internal_router(app, feedback.router)
    _include_internal_router(app, search.router)
    _include_internal_router(app, ingest.router)
    _include_internal_router(app, vision.router, deprecated=True)
    _include_internal_router(app, vision.router, prefix="/ai")
    _include_internal_router(app, coach.router, deprecated=True)
    _include_internal_router(app, coach.router, prefix="/ai")
    _include_internal_router(app, coach_auto_brief_ops.router)
    _include_internal_router(app, moderation.router)
    _include_internal_router(app, release_decision.router)

    if settings.metrics_enabled:
        # Prometheus /metrics 엔드포인트 마운트
        # /ai/metrics와 /metrics 양쪽 모두 노출하여 운영자/스크레이퍼 호환성 확보
        try:
            from app.observability.http_metrics import install_http_metrics
            from app.observability.metrics import metrics_asgi_app

            install_http_metrics(app)
            protected_metrics_app = _InternalTokenProtectedASGI(metrics_asgi_app())
            app.mount("/metrics", protected_metrics_app)
            app.mount("/ai/metrics", protected_metrics_app)
        except Exception as exc:  # noqa: BLE001
            import logging

            logging.getLogger(__name__).warning(
                "[Observability] failed to mount /metrics endpoint (error_type=%s)",
                type(exc).__name__,
            )

    def _custom_openapi():
        if app.openapi_schema:
            return app.openapi_schema

        openapi_schema = get_openapi(
            title=app.title,
            version=app.version,
            description=app.description,
            routes=app.routes,
        )
        security_schemes = openapi_schema.setdefault("components", {}).setdefault(
            "securitySchemes", {}
        )
        security_schemes.setdefault(
            "InternalApiKey",
            {
                "type": "apiKey",
                "in": "header",
                "name": "X-Internal-Api-Key",
                "description": (
                    "AI 내부 호출용 키. Authorization Bearer 토큰을 사용할 수 있습니다."
                ),
            },
        )

        public_paths = {"/health", "/ready"}
        for path, operations in openapi_schema.get("paths", {}).items():
            if path not in public_paths:
                for operation in operations.values():
                    if not isinstance(operation, dict):
                        continue
                    security = operation.setdefault("security", [])
                    if {"InternalApiKey": []} not in security:
                        security.append({"InternalApiKey": []})

        app.openapi_schema = openapi_schema
        return app.openapi_schema

    app.openapi = _custom_openapi

    @app.get("/health", tags=["system"])
    async def health():
        """애플리케이션의 상태를 확인하는 헬스 체크 엔드포인트.

        배포 리비전(git_sha)을 함께 보고해 인증 없는 프로브로 현재 어떤
        빌드가 서비스 중인지 확인할 수 있게 한다 (KBO API와 동일 계약).
        """
        from .core.build_info import get_build_info

        build = get_build_info()
        return {
            "status": "UP",
            "git_sha": build["git_sha"],
            "build_source": build["source"],
        }

    @app.get(
        "/ready",
        tags=["system"],
        response_model=AIReadinessResponse,
        responses={503: {"model": AIReadinessUnavailableResponse}},
    )
    async def ready():
        """Report whether mandatory AI dependencies can serve requests."""

        report = await get_readiness_report()
        if report["status"] != "UP":
            from fastapi.responses import JSONResponse

            return JSONResponse(
                status_code=503,
                content={
                    "code": "AI_DEPENDENCY_UNAVAILABLE",
                    "message": "mandatory AI dependencies are unavailable",
                    "retryable": True,
                    **report,
                },
            )
        return report

    return app


from .core.logging_config import configure_logging
from .observability.tracing import RequestIdMiddleware

# 로깅 설정 초기화
configure_logging()

app = create_app()
