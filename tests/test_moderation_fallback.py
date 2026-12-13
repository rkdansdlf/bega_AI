from types import SimpleNamespace

import httpx
import pytest

from app.routers import moderation


def _settings(*, provider_key: str | None) -> SimpleNamespace:
    return SimpleNamespace(
        llm_provider="openrouter",
        openrouter_api_key=provider_key,
        gemini_api_key=None,
        moderation_high_risk_keywords=["blocked"],
        moderation_spam_keywords=["promo"],
        moderation_spam_url_threshold=3,
        moderation_repeated_char_threshold=8,
        moderation_spam_block_score=3,
        moderation_spam_medium_score=1,
    )


@pytest.mark.asyncio
async def test_missing_provider_key_uses_rule_fallback(monkeypatch):
    monkeypatch.setattr(
        moderation, "get_settings", lambda: _settings(provider_key=None)
    )

    result = await moderation.safety_check({"content": "blocked"}, _=None)

    assert result["action"] == "BLOCK"
    assert result["category"] == "INAPPROPRIATE"
    assert result["decisionSource"] == "FALLBACK"


@pytest.mark.asyncio
async def test_provider_connection_failure_uses_existing_rule_fallback(monkeypatch):
    monkeypatch.setattr(
        moderation, "get_settings", lambda: _settings(provider_key="configured")
    )

    async def fail_provider(_content, _settings):
        raise httpx.ConnectError("provider unavailable")

    monkeypatch.setattr(moderation, "_evaluate_openrouter_model", fail_provider)

    result = await moderation.safety_check({"content": "ordinary"}, _=None)

    assert result["action"] == "ALLOW"
    assert result["category"] == "SAFE"
    assert result["decisionSource"] == "FALLBACK"
