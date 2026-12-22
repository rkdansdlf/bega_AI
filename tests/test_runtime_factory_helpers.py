"""app.agents.runtime_factory 순수 헬퍼 함수 단위 테스트.

_extract_text_from_openrouter_content, _parse_openrouter_stream_delta 를
LLM/네트워크 연결 없이 검증한다.
"""

from __future__ import annotations

import pytest

from app.agents.runtime_factory import (
    _extract_text_from_openrouter_content,
    _parse_openrouter_stream_delta,
)

# ── TestExtractTextFromOpenrouterContent ──────────────────────────────────────


class TestExtractTextFromOpenrouterContent:
    def test_string_returned_as_is(self):
        assert _extract_text_from_openrouter_content("hello") == "hello"

    def test_empty_string_returned_as_is(self):
        assert _extract_text_from_openrouter_content("") == ""

    def test_list_of_text_dicts_joined(self):
        content = [{"text": "foo"}, {"text": "bar"}]
        assert _extract_text_from_openrouter_content(content) == "foobar"

    def test_list_with_nested_content_extracted(self):
        content = [{"content": "nested"}]
        assert _extract_text_from_openrouter_content(content) == "nested"

    def test_list_text_and_content_both_appended(self):
        # "text" 먼저 추가, "content" 도 추가됨
        content = [{"text": "primary", "content": "secondary"}]
        assert _extract_text_from_openrouter_content(content) == "primarysecondary"

    def test_list_non_dict_items_skipped(self):
        content = ["not_a_dict", {"text": "ok"}, 42]
        assert _extract_text_from_openrouter_content(content) == "ok"

    def test_empty_list_returns_empty(self):
        assert _extract_text_from_openrouter_content([]) == ""

    def test_dict_with_text_field_extracted(self):
        assert (
            _extract_text_from_openrouter_content({"text": "dict_text"}) == "dict_text"
        )

    def test_dict_without_text_returns_empty(self):
        assert _extract_text_from_openrouter_content({"key": "value"}) == ""

    def test_none_returns_empty(self):
        assert _extract_text_from_openrouter_content(None) == ""

    def test_integer_returns_empty(self):
        assert _extract_text_from_openrouter_content(42) == ""

    def test_list_content_non_string_skipped(self):
        # content 키가 있어도 str 이 아니면 무시
        content = [{"content": 123}]
        assert _extract_text_from_openrouter_content(content) == ""

    def test_list_empty_content_string_skipped(self):
        # content 가 빈 문자열이면 falsy → 추가 안 됨
        content = [{"content": ""}]
        assert _extract_text_from_openrouter_content(content) == ""

    def test_list_non_string_text_skipped(self):
        # text 키가 있어도 str 이 아니면 무시
        content = [{"text": None}]
        assert _extract_text_from_openrouter_content(content) == ""


# ── TestParseOpenrouterStreamDelta ────────────────────────────────────────────


class TestParseOpenrouterStreamDelta:
    def test_non_dict_string_returns_non_object_payload(self):
        assert _parse_openrouter_stream_delta("string") == ("", "non_object_payload")

    def test_none_returns_non_object_payload(self):
        assert _parse_openrouter_stream_delta(None) == ("", "non_object_payload")

    def test_list_returns_non_object_payload(self):
        assert _parse_openrouter_stream_delta([]) == ("", "non_object_payload")

    def test_missing_choices_key_returns_missing_choices(self):
        assert _parse_openrouter_stream_delta({}) == ("", "missing_choices")

    def test_choices_not_list_returns_missing_choices(self):
        assert _parse_openrouter_stream_delta({"choices": "not_list"}) == (
            "",
            "missing_choices",
        )

    def test_empty_choices_list_returns_empty_choices(self):
        assert _parse_openrouter_stream_delta({"choices": []}) == ("", "empty_choices")

    def test_first_choice_not_dict_returns_malformed_choice(self):
        assert _parse_openrouter_stream_delta({"choices": ["string"]}) == (
            "",
            "malformed_choice",
        )

    def test_delta_with_string_content_returns_ok(self):
        payload = {"choices": [{"delta": {"content": "hello"}}]}
        assert _parse_openrouter_stream_delta(payload) == ("hello", "ok")

    def test_delta_with_list_content_returns_ok(self):
        payload = {"choices": [{"delta": {"content": [{"text": "world"}]}}]}
        assert _parse_openrouter_stream_delta(payload) == ("world", "ok")

    def test_message_with_string_content_returns_ok(self):
        payload = {"choices": [{"message": {"content": "msg_text"}}]}
        assert _parse_openrouter_stream_delta(payload) == ("msg_text", "ok")

    def test_text_field_on_choice_returns_ok(self):
        payload = {"choices": [{"text": "raw_text"}]}
        assert _parse_openrouter_stream_delta(payload) == ("raw_text", "ok")

    def test_finish_reason_set_returns_finished(self):
        payload = {"choices": [{"finish_reason": "stop"}]}
        assert _parse_openrouter_stream_delta(payload) == ("", "finished")

    def test_empty_choice_dict_returns_empty_content(self):
        payload = {"choices": [{}]}
        assert _parse_openrouter_stream_delta(payload) == ("", "empty_content")

    def test_delta_empty_content_falls_through_to_message(self):
        # delta.content 가 빈 문자열 → falsy → message 로 이어짐
        payload = {
            "choices": [{"delta": {"content": ""}, "message": {"content": "fallback"}}]
        }
        assert _parse_openrouter_stream_delta(payload) == ("fallback", "ok")

    def test_delta_none_content_falls_through_to_finish_reason(self):
        # delta.content 가 None → extract 결과 "" → falsy → finish_reason 로 이어짐
        payload = {"choices": [{"delta": {"content": None}, "finish_reason": "stop"}]}
        assert _parse_openrouter_stream_delta(payload) == ("", "finished")

    def test_empty_text_field_falls_through_to_finish_reason(self):
        # text 가 빈 문자열 → falsy → finish_reason 로 이어짐
        payload = {"choices": [{"text": "", "finish_reason": "length"}]}
        assert _parse_openrouter_stream_delta(payload) == ("", "finished")
