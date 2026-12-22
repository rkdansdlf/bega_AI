"""app.core.retrieval 순수 헬퍼 함수 단위 테스트.

_vector_literal, _json_payload, _resolve_settings 를
DB/네트워크 없이 검증한다.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from app.core.retrieval import _json_payload, _resolve_settings, _vector_literal

# ── TestVectorLiteral ─────────────────────────────────────────────────────────


class TestVectorLiteral:
    def test_three_element_vector(self):
        result = _vector_literal([0.1, 0.2, 0.3])
        assert result == "[0.10000000,0.20000000,0.30000000]"

    def test_empty_vector(self):
        assert _vector_literal([]) == "[]"

    def test_single_element(self):
        assert _vector_literal([1.0]) == "[1.00000000]"

    def test_negative_value(self):
        assert _vector_literal([-0.5]) == "[-0.50000000]"

    def test_eight_decimal_precision(self):
        result = _vector_literal([0.123456789])
        assert result == "[0.12345679]"

    def test_starts_with_bracket_ends_with_bracket(self):
        result = _vector_literal([0.1, 0.2])
        assert result.startswith("[") and result.endswith("]")

    def test_no_spaces_between_values(self):
        result = _vector_literal([0.1, 0.2])
        assert " " not in result


# ── TestJsonPayload ───────────────────────────────────────────────────────────


class TestJsonPayload:
    def test_dict_serialized(self):
        result = _json_payload({"key": "value"})
        assert json.loads(result) == {"key": "value"}

    def test_korean_not_escaped(self):
        result = _json_payload({"팀": "KIA"})
        assert "팀" in result
        assert "\\u" not in result

    def test_non_serializable_uses_str(self):
        class _Custom:
            def __str__(self):
                return "custom_repr"

        result = _json_payload({"obj": _Custom()})
        assert "custom_repr" in result

    def test_list_serialized(self):
        result = _json_payload([1, 2, 3])
        assert json.loads(result) == [1, 2, 3]

    def test_none_serialized(self):
        result = _json_payload(None)
        assert result == "null"


# ── TestResolveSettings ───────────────────────────────────────────────────────


class TestResolveSettings:
    def test_none_calls_get_settings(self):
        mock_settings = MagicMock()
        with patch(
            "app.core.retrieval.get_settings", return_value=mock_settings
        ) as mock_fn:
            result = _resolve_settings(None)
        mock_fn.assert_called_once()
        assert result is mock_settings

    def test_non_none_returns_same_object(self):
        settings = MagicMock()
        result = _resolve_settings(settings)
        assert result is settings

    def test_mock_settings_returned_as_is(self):
        s = MagicMock()
        assert _resolve_settings(s) is s
