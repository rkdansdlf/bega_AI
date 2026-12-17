"""Verify rate-limit defaults and explicit environment overrides."""

import json
import os
from pathlib import Path
import subprocess
import sys

LIMIT_NAMES = ("CHAT", "CHAT_VOICE", "COACH", "VISION", "DEBUG")


def _read_limits(overrides: dict[str, str]) -> subprocess.CompletedProcess[str]:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": ".",
        "BEGA_EXPLICIT_ENV_ONLY": "true",
        **overrides,
    }
    script = """
import json
from app.core.ratelimit import CHAT_RATE_LIMITER, CHAT_VOICE_RATE_LIMITER, COACH_RATE_LIMITER, VISION_RATE_LIMITER, DEBUG_RATE_LIMITER
print(json.dumps([limiter.max_requests for limiter in (CHAT_RATE_LIMITER, CHAT_VOICE_RATE_LIMITER, COACH_RATE_LIMITER, VISION_RATE_LIMITER, DEBUG_RATE_LIMITER)]))
"""
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def test_rate_limit_defaults_and_overrides() -> None:
    defaults = _read_limits({})
    assert defaults.returncode == 0, defaults.stderr
    assert json.loads(defaults.stdout) == [1000, 20, 25, 15, 30]
    overrides = {
        f"AI_{name}_RATE_LIMIT_PER_MINUTE": str(i + 1)
        for i, name in enumerate(LIMIT_NAMES)
    }
    configured = _read_limits(overrides)
    assert configured.returncode == 0, configured.stderr
    assert json.loads(configured.stdout) == [1, 2, 3, 4, 5]


def test_nonpositive_rate_limit_fails_at_startup() -> None:
    result = _read_limits({"AI_COACH_RATE_LIMIT_PER_MINUTE": "0"})
    assert result.returncode != 0
    assert "AI_COACH_RATE_LIMIT_PER_MINUTE" in result.stderr


def test_redis_backend_requires_url_and_shared_key_secret() -> None:
    missing = _read_limits({"AI_RATE_LIMIT_BACKEND": "redis"})
    assert missing.returncode != 0
    assert "Redis rate limits require" in missing.stderr
    configured = _read_limits(
        {
            "AI_RATE_LIMIT_BACKEND": "redis",
            "AI_RATE_LIMIT_REDIS_URL": "redis://127.0.0.1:1",
            "AI_RATE_LIMIT_KEY_SECRET": "x" * 32,
        }
    )
    assert configured.returncode == 0, configured.stderr
    assert json.loads(configured.stdout) == [1000, 20, 25, 15, 30]


def test_redis_backend_rejects_short_secret_without_disclosing_it() -> None:
    result = _read_limits(
        {
            "AI_RATE_LIMIT_BACKEND": "redis",
            "AI_RATE_LIMIT_REDIS_URL": "redis://127.0.0.1:1",
            "AI_RATE_LIMIT_KEY_SECRET": "short-test-secret",
        }
    )
    assert result.returncode != 0
    assert "short-test-secret" not in result.stderr
