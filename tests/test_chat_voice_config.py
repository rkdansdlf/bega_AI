from __future__ import annotations

import pytest
from fastapi import HTTPException


def _chat_stream_with_fake_client(monkeypatch: pytest.MonkeyPatch, api_keys: list[str]):
    monkeypatch.setenv("BEGA_EXPLICIT_ENV_ONLY", "true")
    from app.routers import chat_stream

    monkeypatch.setattr(chat_stream, "_whisper_client", None)

    def fake_async_openai(*, api_key: str):
        api_keys.append(api_key)
        return object()

    monkeypatch.setattr(chat_stream.openai, "AsyncOpenAI", fake_async_openai)
    return chat_stream


@pytest.mark.parametrize(
    ("voice_key", "shared_key", "expected_key"),
    [
        ("voice-test-key", "shared-test-key", "voice-test-key"),
        (None, "shared-test-key", "shared-test-key"),
    ],
)
def test_whisper_client_prefers_voice_key_then_falls_back_to_shared_key(
    monkeypatch: pytest.MonkeyPatch,
    voice_key: str | None,
    shared_key: str,
    expected_key: str,
) -> None:
    api_keys: list[str] = []
    chat_stream = _chat_stream_with_fake_client(monkeypatch, api_keys)
    monkeypatch.setenv("OPENAI_API_KEY", shared_key)
    if voice_key is None:
        monkeypatch.delenv("OPENAI_API_KEY2", raising=False)
    else:
        monkeypatch.setenv("OPENAI_API_KEY2", voice_key)

    client = chat_stream._get_whisper_client()

    assert client is not None
    assert api_keys == [expected_key]


def test_whisper_client_requires_a_configured_openai_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api_keys: list[str] = []
    chat_stream = _chat_stream_with_fake_client(monkeypatch, api_keys)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY2", raising=False)

    with pytest.raises(HTTPException) as exc_info:
        chat_stream._get_whisper_client()

    assert exc_info.value.status_code == 503
    assert api_keys == []
