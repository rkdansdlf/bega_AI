"""app.internal_auth 순수 헬퍼 함수 단위 테스트.

_extract_internal_token_from_authorization() 의 파싱 로직과
require_ai_internal_token() 의 503/401/통과 분기를 직접 검증한다.
기존 test_internal_auth.py 는 app.deps 기반 integration 테스트이므로 별도 파일로 분리.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

from app.core.security_metrics import _events
from app.internal_auth import (
    _extract_internal_token_from_authorization,
    require_ai_internal_token,
)


@pytest.fixture(autouse=True)
def _clear_events():
    _events.clear()
    yield
    _events.clear()


def _mock_settings(token):
    s = MagicMock()
    s.resolved_ai_internal_token = token
    return MagicMock(return_value=s)


def _req(path="/test"):
    r = MagicMock()
    r.url.path = path
    return r


# ── TestExtractInternalToken ──────────────────────────────────────────────────


class TestExtractInternalToken:
    def test_bearer_prefix_stripped(self):
        assert _extract_internal_token_from_authorization("Bearer abc123") == "abc123"

    def test_bearer_trailing_space_stripped(self):
        assert (
            _extract_internal_token_from_authorization("Bearer  secret  ") == "secret"
        )

    def test_bearer_only_no_token_returns_bearer_string(self):
        # "Bearer " strips to "Bearer" → no "bearer " prefix match → raw value returned
        assert _extract_internal_token_from_authorization("Bearer ") == "Bearer"

    def test_empty_string_returns_empty(self):
        assert _extract_internal_token_from_authorization("") == ""

    def test_whitespace_only_returns_empty(self):
        assert _extract_internal_token_from_authorization("   ") == ""

    def test_non_bearer_returns_raw_value(self):
        # Bearer 아닌 경우 그대로 반환 (raw 토큰 직접 전달 허용)
        assert _extract_internal_token_from_authorization("rawtoken") == "rawtoken"

    def test_bearer_case_insensitive(self):
        assert _extract_internal_token_from_authorization("BEARER mytoken") == "mytoken"


# ── TestRequireAiInternalToken ────────────────────────────────────────────────


class TestRequireAiInternalToken:
    def test_missing_config_raises_503(self):
        with patch("app.internal_auth.get_settings", _mock_settings(None)):
            with pytest.raises(HTTPException) as exc:
                require_ai_internal_token(
                    _req(), x_internal_api_key="", authorization=""
                )
        assert exc.value.status_code == 503

    def test_empty_config_raises_503(self):
        with patch("app.internal_auth.get_settings", _mock_settings("")):
            with pytest.raises(HTTPException) as exc:
                require_ai_internal_token(
                    _req(), x_internal_api_key="", authorization=""
                )
        assert exc.value.status_code == 503

    def test_correct_api_key_passes(self):
        with patch("app.internal_auth.get_settings", _mock_settings("secret")):
            require_ai_internal_token(
                _req(), x_internal_api_key="secret", authorization=""
            )

    def test_correct_bearer_passes(self):
        with patch("app.internal_auth.get_settings", _mock_settings("secret")):
            require_ai_internal_token(
                _req(), x_internal_api_key="", authorization="Bearer secret"
            )

    def test_wrong_token_raises_401(self):
        with patch("app.internal_auth.get_settings", _mock_settings("secret")):
            with pytest.raises(HTTPException) as exc:
                require_ai_internal_token(
                    _req(), x_internal_api_key="wrong", authorization=""
                )
        assert exc.value.status_code == 401

    def test_empty_token_raises_401(self):
        with patch("app.internal_auth.get_settings", _mock_settings("secret")):
            with pytest.raises(HTTPException) as exc:
                require_ai_internal_token(
                    _req(), x_internal_api_key="", authorization=""
                )
        assert exc.value.status_code == 401

    def test_api_key_takes_priority_over_authorization(self):
        with patch("app.internal_auth.get_settings", _mock_settings("secret")):
            require_ai_internal_token(
                _req(), x_internal_api_key="secret", authorization="Bearer wrong"
            )

    def test_503_records_misconfigured_event(self):
        with patch("app.internal_auth.get_settings", _mock_settings(None)):
            with pytest.raises(HTTPException):
                require_ai_internal_token(
                    _req(), x_internal_api_key="", authorization=""
                )
        assert any("MISCONFIGURED" in k[0] for k in _events)

    def test_401_records_reject_event(self):
        with patch("app.internal_auth.get_settings", _mock_settings("secret")):
            with pytest.raises(HTTPException):
                require_ai_internal_token(
                    _req(), x_internal_api_key="bad", authorization=""
                )
        assert any("REJECT" in k[0] for k in _events)
