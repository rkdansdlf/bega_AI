from __future__ import annotations

import ast
import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.tools.database_query import DatabaseQueryTool
from app import deps
from app.core import chat_cache, chat_semantic_cache


def _contains_unsafe_exception_reference(node: ast.AST, exception_name: str) -> bool:
    if (
        isinstance(node, ast.Attribute)
        and node.attr == "__name__"
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "type"
        and len(node.value.args) == 1
        and isinstance(node.value.args[0], ast.Name)
        and node.value.args[0].id == exception_name
        and not node.value.keywords
    ):
        return False
    if isinstance(node, ast.Name) and node.id == exception_name:
        return True
    return any(
        _contains_unsafe_exception_reference(child, exception_name)
        for child in ast.iter_child_nodes(node)
    )


class _FailingMetadataCursor:
    async def execute(self, _query: str, _params: Any = None) -> None:
        raise RuntimeError("synthetic sensitive database detail")

    async def close(self) -> None:
        return None


class _FailingMetadataConnection:
    def cursor(self, **_kwargs: Any) -> _FailingMetadataCursor:
        return _FailingMetadataCursor()


class _FakeOpenRouterResponse:
    def __init__(self, *, status_code=200, body=b"", lines=(), failure=None) -> None:
        self.status_code = status_code
        self.body = body
        self.lines = lines
        self.failure = failure

    async def aread(self) -> bytes:
        return self.body

    def raise_for_status(self) -> None:
        if self.failure is not None:
            raise self.failure

    async def aiter_lines(self):
        for line in self.lines:
            yield line


class _FakeOpenRouterStreamContext:
    def __init__(self, response) -> None:
        self.response = response

    async def __aenter__(self):
        return self.response

    async def __aexit__(self, *_args) -> bool:
        return False


class _FakeOpenRouterClient:
    def __init__(self, response) -> None:
        self.response = response

    def stream(self, *_args, **_kwargs):
        return _FakeOpenRouterStreamContext(self.response)


def _mock_coach_openrouter(monkeypatch, response):
    settings = SimpleNamespace(
        openrouter_api_key="synthetic-key",
        openrouter_base_url="https://provider.invalid/api/v1",
        openrouter_referer="",
        openrouter_app_title="",
        openrouter_model="synthetic-model",
        coach_openrouter_model="synthetic-model",
        coach_openrouter_fallback_models=[],
    )
    monkeypatch.setattr(deps, "get_settings", lambda: settings)
    monkeypatch.setattr(
        deps,
        "resolve_coach_openrouter_models",
        lambda _primary, _fallback: ["synthetic-model"],
    )
    monkeypatch.setattr(
        deps,
        "get_shared_httpx_client",
        lambda *_args, **_kwargs: _FakeOpenRouterClient(response),
    )
    monkeypatch.setattr(deps, "clamp_coach_openrouter_max_tokens", lambda value: value)
    monkeypatch.setattr(deps, "is_retryable_coach_openrouter_error", lambda _exc: False)
    return deps.get_coach_llm_generator()


def test_coach_openrouter_http_error_body_is_not_logged(monkeypatch, caplog) -> None:
    sentinel = "SYNTHETIC-OPENROUTER-BODY-SECRET-61a"
    response = _FakeOpenRouterResponse(
        status_code=401,
        body=f"provider error detail: {sentinel}".encode(),
        failure=RuntimeError(f"request rejected: {sentinel}"),
    )
    llm = _mock_coach_openrouter(monkeypatch, response)

    async def consume() -> None:
        async for _chunk in llm(
            [{"role": "user", "content": "synthetic question"}],
            max_tokens=32,
            empty_chunk_retry_limit=0,
            request_timeout_seconds=5,
        ):
            pass

    with caplog.at_level(logging.INFO, logger="CoachLLM"):
        with pytest.raises(RuntimeError, match="request rejected"):
            asyncio.run(consume())

    assert sentinel not in caplog.text
    assert "error_type=RuntimeError" in caplog.text


def test_coach_openrouter_non_data_stream_line_is_not_logged(
    monkeypatch, caplog
) -> None:
    sentinel = "SYNTHETIC-OPENROUTER-STREAM-DETAIL-4c2"
    response = _FakeOpenRouterResponse(lines=(f"error: provider detail {sentinel}",))
    llm = _mock_coach_openrouter(monkeypatch, response)

    async def consume() -> None:
        async for _chunk in llm(
            [{"role": "user", "content": "synthetic question"}],
            max_tokens=32,
            empty_chunk_retry_limit=0,
            request_timeout_seconds=5,
        ):
            pass

    with caplog.at_level(logging.INFO, logger="CoachLLM"):
        with pytest.raises(RuntimeError, match="Empty response"):
            asyncio.run(consume())

    assert sentinel not in caplog.text


@pytest.mark.asyncio
async def test_metadata_failure_logs_exception_type_without_message(caplog) -> None:
    tool = DatabaseQueryTool(_FailingMetadataConnection())
    tool._mapping_load_pending = False

    with caplog.at_level(logging.WARNING):
        with pytest.raises(RuntimeError, match="synthetic sensitive database detail"):
            await tool._get_table_columns("player_basic")

    assert "RuntimeError" in caplog.text
    assert "synthetic sensitive database detail" not in caplog.text


@pytest.mark.asyncio
async def test_chat_cache_lookup_failure_does_not_log_exception_message(
    monkeypatch, caplog
) -> None:
    sentinel = "SYNTHETIC-CHAT-CACHE-ERROR-SECRET-d41"

    async def fail_lookup(*_args, **_kwargs):
        raise RuntimeError(sentinel)

    monkeypatch.setattr(chat_cache, "_get_sync", fail_lookup)

    with caplog.at_level(logging.WARNING, logger=chat_cache.__name__):
        result = await chat_cache.get_cached_response(object(), "cache-key")

    assert result is None
    assert sentinel not in caplog.text
    assert "RuntimeError" in caplog.text


@pytest.mark.asyncio
async def test_semantic_cache_lookup_failure_does_not_log_exception_message(
    monkeypatch, caplog
) -> None:
    sentinel = "SYNTHETIC-SEMANTIC-CACHE-ERROR-SECRET-90b"

    async def fail_lookup(*_args, **_kwargs):
        raise RuntimeError(sentinel)

    monkeypatch.setattr(chat_semantic_cache, "_get_semantic_sync", fail_lookup)

    with caplog.at_level(logging.WARNING, logger=chat_semantic_cache.__name__):
        result = await chat_semantic_cache.get_semantic_cached_response(
            object(),
            question_embedding=[0.1],
            filters_json=None,
            settings=object(),
            threshold=0.8,
            limit=5,
        )

    assert result is None
    assert sentinel not in caplog.text
    assert "RuntimeError" in caplog.text


def test_ai_logs_do_not_format_exception_objects() -> None:
    violations: list[str] = []
    app_root = Path(__file__).parents[1] / "app"
    source_paths = [
        app_root / "tools/database_query.py",
        app_root / "tools/database_query_common.py",
        app_root / "tools/database_query_player.py",
        app_root / "tools/database_query_team.py",
        app_root / "tools/database_query_wpa.py",
        app_root / "tools/form_scores.py",
        app_root / "tools/ttl_cache.py",
        app_root / "tools/game_query.py",
        app_root / "tools/operator_data_query.py",
        app_root / "tools/team_mapping_loader.py",
        app_root / "core/chat_cache.py",
        app_root / "core/chat_semantic_cache.py",
        app_root / "core/coach_validator.py",
        app_root / "core/embedding_cache.py",
        app_root / "coach/fact_sheet.py",
        app_root / "core/game_strategist.py",
        app_root / "core/oracle_rag.py",
        app_root / "core/reranker.py",
        app_root / "core/retrieval.py",
        app_root / "core/wpa_calculator.py",
        app_root / "deps.py",
        app_root / "main.py",
        app_root / "agents/runtime_factory.py",
        app_root / "routers/chat_stream.py",
        app_root / "routers/chat_stream_semantic_guard.py",
        app_root / "routers/chat_stream_text.py",
        app_root / "routers/ingest.py",
        app_root / "routers/coach.py",
        app_root / "tools/team_display.py",
    ]

    for source_path in source_paths:
        source = source_path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        for handler in ast.walk(tree):
            if not isinstance(handler, ast.ExceptHandler):
                continue
            for node in ast.walk(handler):
                if not isinstance(node, ast.Call):
                    continue
                function = node.func
                if not isinstance(function, ast.Attribute):
                    continue
                receiver = function.value
                named_logger = isinstance(receiver, ast.Name) and (
                    receiver.id == "logger" or receiver.id.endswith("_logger")
                )
                logging_factory = (
                    isinstance(receiver, ast.Call)
                    and isinstance(receiver.func, ast.Attribute)
                    and receiver.func.attr == "getLogger"
                    and isinstance(receiver.func.value, ast.Name)
                    and receiver.func.value.id == "logging"
                )
                if not (named_logger or logging_factory):
                    continue
                if function.attr == "exception":
                    violations.append(f"{source_path}:{node.lineno}: logger.exception")
                    continue
                if not handler.name:
                    continue
                if any(
                    _contains_unsafe_exception_reference(argument, handler.name)
                    for argument in [
                        *node.args,
                        *(keyword.value for keyword in node.keywords),
                    ]
                ):
                    violations.append(
                        f"{source_path}:{node.lineno}: raw {handler.name} in logger call"
                    )

    assert violations == []


def test_coach_parse_failure_does_not_log_raw_error_message() -> None:
    source_path = Path(__file__).parents[1] / "app" / "routers" / "coach.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    raw_parse_error_logs = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        function = node.func
        if not (
            function.attr
            in {"debug", "info", "warning", "warn", "error", "critical", "log"}
            and isinstance(function.value, ast.Name)
            and (function.value.id == "logger" or function.value.id.endswith("_logger"))
        ):
            continue
        if any(
            isinstance(child, ast.Name) and child.id == "parse_error"
            for argument in [*node.args, *(keyword.value for keyword in node.keywords)]
            for child in ast.walk(argument)
        ):
            raw_parse_error_logs.append(node.lineno)

    assert raw_parse_error_logs == []


@pytest.mark.asyncio
async def test_reranker_provider_failure_does_not_log_exception_text(caplog) -> None:
    from app.core.reranker import HTTPCrossEncoderReranker

    sentinel = "SYNTHETIC_PRIVATE_RERANKER_DETAIL"
    reranker = HTTPCrossEncoderReranker(
        url="https://provider.invalid/rerank",
        model="synthetic-model",
    )

    async def fail(_payload: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError(sentinel)

    reranker._post = fail

    with caplog.at_level(logging.WARNING, logger="app.core.reranker"):
        outcome = await reranker.rerank(
            "synthetic query",
            [{"content": "synthetic document", "combined_score": 0.8}],
            top_n=1,
        )

    assert outcome.degraded is True
    assert outcome.reason == "RuntimeError"
    assert sentinel not in caplog.text


def test_team_display_failure_does_not_log_exception_text(caplog) -> None:
    from app.tools.team_display import resolve_team_display_name

    team_value = "SS"
    sentinel = "SYNTHETIC_PRIVATE_TEAM_RESOLVER_DETAIL"
    expected = resolve_team_display_name(team_value)

    def fail(_team_value: str) -> str:
        raise RuntimeError(sentinel)

    with caplog.at_level(logging.DEBUG, logger="app.tools.team_display"):
        result = resolve_team_display_name(team_value, fail)

    assert result == expected
    assert "RuntimeError" in caplog.text
    assert sentinel not in caplog.text
