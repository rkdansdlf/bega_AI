"""chat_stream 책임 분리 모듈(cache, responses, media) 단위 테스트."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace

import pytest
from fastapi import HTTPException, UploadFile
from starlette.datastructures import Headers

from app.routers import (
    chat_stream,
    chat_stream_cache,
    chat_stream_media,
    chat_stream_responses,
)


def test_semantic_cache_rollout_and_flags():
    settings_kill = SimpleNamespace(
        chat_semantic_cache_kill_switch=True,
        chat_semantic_cache_shadow_enabled=True,
        chat_semantic_cache_enabled=True,
        chat_semantic_cache_rollout_percent=100,
    )
    assert chat_stream_cache._is_semantic_cache_lookup_enabled(settings_kill) is False
    assert chat_stream_cache._is_semantic_cache_serving_enabled(settings_kill) is False

    settings_shadow = SimpleNamespace(
        chat_semantic_cache_kill_switch=False,
        chat_semantic_cache_shadow_enabled=True,
        chat_semantic_cache_enabled=True,
        chat_semantic_cache_rollout_percent=0,
    )
    assert chat_stream_cache._is_semantic_cache_lookup_enabled(settings_shadow) is True
    assert (
        chat_stream_cache._is_semantic_cache_serving_enabled(settings_shadow) is False
    )

    settings_serving = SimpleNamespace(
        chat_semantic_cache_kill_switch=False,
        chat_semantic_cache_shadow_enabled=False,
        chat_semantic_cache_enabled=True,
        chat_semantic_cache_rollout_percent=50,
    )
    assert chat_stream_cache._is_semantic_cache_lookup_enabled(settings_serving) is True
    assert (
        chat_stream_cache._is_semantic_cache_serving_enabled(settings_serving) is True
    )
    assert chat_stream_cache._semantic_cache_rollout_selected("abc", 0) is False
    assert chat_stream_cache._semantic_cache_rollout_selected("abc", 100) is True
    assert chat_stream_cache._semantic_cache_rollout_selected(
        "deterministic-key", 50
    ) == chat_stream_cache._semantic_cache_rollout_selected("deterministic-key", 50)


def test_response_helpers_and_cached_payload():
    payload = chat_stream_responses._build_cached_completion_payload(
        {
            "response_text": "LG 트윈스 팀 타율은 0.281입니다.",
            "intent": "stats_lookup",
            "similarity": 0.96,
            "provenance": {},
        },
        cache_key="1234567890abcdef",
        semantic_cached=True,
    )
    assert payload["cached"] is True
    assert payload["semantic_cached"] is True
    assert payload["planner_mode"] == "semantic_cache"
    assert payload["cache_key_prefix"] == "12345678"
    assert payload["cache_similarity"] == pytest.approx(0.96)

    perf = chat_stream_responses._finalize_stream_perf_payload(
        {"total_ms": 120.0},
        first_message_ms=42.5,
    )
    assert perf["first_token_ms"] == 42.5
    assert perf["stream_first_message_ms"] == 42.5

    assert (
        chat_stream_responses._public_chat_error("MANUAL_BASEBALL_DATA_REQUIRED")
        == "MANUAL_BASEBALL_DATA_REQUIRED"
    )
    assert (
        chat_stream_responses._public_chat_error("internal_trace")
        == "temporary_generation_issue"
    )
    err_event = chat_stream_responses._temporary_generation_error_event()
    assert err_event["event"] == "error"
    assert json.loads(err_event["data"])["retryable"] is True


@pytest.mark.asyncio
async def test_media_validation_and_upload_limits():
    assert (
        chat_stream_media._validate_chat_question("  KBO 순위 알려줘  ")
        == "KBO 순위 알려줘"
    )
    with pytest.raises(HTTPException) as exc_empty:
        chat_stream_media._validate_chat_question("   ")
    assert exc_empty.value.status_code == 400

    assert (
        chat_stream_media._normalize_content_type("Audio/WebM; codecs=opus")
        == "audio/webm"
    )

    bad_upload = UploadFile(
        file=io.BytesIO(b"hello"),
        filename="bad.txt",
        headers=Headers({"content-type": "text/plain"}),
    )
    with pytest.raises(HTTPException) as exc_type:
        await chat_stream_media._read_upload_with_limit(
            bad_upload,
            1024,
            allowed_content_types=chat_stream_media.ALLOWED_VOICE_CONTENT_TYPES,
        )
    assert exc_type.value.status_code == 415

    ok_upload = UploadFile(
        file=io.BytesIO(b"webm-bytes"),
        filename="voice.webm",
        headers=Headers({"content-type": "audio/webm; codecs=opus"}),
    )
    data, content_type = await chat_stream_media._read_upload_with_limit(
        ok_upload,
        1024,
        allowed_content_types=chat_stream_media.ALLOWED_VOICE_CONTENT_TYPES,
    )
    assert data == b"webm-bytes"
    assert content_type == "audio/webm"


def test_chat_stream_reexports_backward_compatibility():
    for attr in (
        "MAX_VOICE_FILE_BYTES",
        "ALLOWED_VOICE_CONTENT_TYPES",
        "ChatPayload",
        "_validate_chat_question",
        "_normalize_content_type",
        "_read_upload_with_limit",
        "_is_semantic_cache_shadow_enabled",
        "_semantic_cache_rollout_percent",
        "_semantic_cache_rollout_selected",
        "_is_semantic_cache_lookup_enabled",
        "_is_semantic_cache_serving_enabled",
        "_build_cached_completion_payload",
        "_clone_perf_payload",
        "_finalize_stream_perf_payload",
        "_public_chat_error",
        "_temporary_generation_error_event",
        "_fill_stream_result_answer_sources",
        "_log_cancelled_stream",
    ):
        assert hasattr(chat_stream, attr), f"Missing re-export: {attr}"
