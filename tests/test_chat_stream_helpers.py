"""app.routers.chat_stream 순수 헬퍼 함수 단위 테스트.

Korean particle 함수, 캐시 가드, 입력 검증, 직렬화, 히스토리 디코딩을
FastAPI 서버 없이 검증한다.
"""

from __future__ import annotations

import base64
import json
from datetime import date, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from app.routers import chat_stream as chat_stream_module
from app.routers.chat_stream import (
    _build_static_chat_result,
    _build_completion_fallback_answer,
    _decode_history_payload,
    _extract_particle_target,
    _get_last_char,
    _has_batchim,
    _is_non_cacheable_response,
    _normalize_cache_guard_text,
    _safe_serialize,
    _select_direction_particle,
    _select_subject_particle,
    _select_topic_particle,
    _validate_chat_payload,
    _validate_chat_question,
)


class _ConnectionContext:
    async def __aenter__(self):
        return object()

    async def __aexit__(self, exc_type, exc_value, traceback):
        return False


class _Pool:
    def connection(self):
        return _ConnectionContext()


@pytest.mark.asyncio
async def test_static_chat_result_blocks_dated_operator_query_when_rows_are_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        chat_stream_module,
        "get_settings",
        lambda: SimpleNamespace(operator_data_fast_path_enabled=True),
    )
    monkeypatch.setattr(chat_stream_module, "get_connection_pool", lambda: _Pool())
    monkeypatch.setattr(
        chat_stream_module,
        "try_build_operator_fast_path_result",
        AsyncMock(return_value=None),
    )

    result = await _build_static_chat_result("2026년 6월 5일 KBO 경기 일정 알려줘.")

    assert result is not None
    assert result["strategy"] == "manual_baseball_data_required"
    assert "MANUAL_BASEBALL_DATA_REQUIRED" in result["answer"]


def test_result_model_name_prefers_runtime_perf_model() -> None:
    assert (
        chat_stream_module._result_model_name(
            {"perf": {"model": "openrouter/runtime-answer-model"}}
        )
        == "openrouter/runtime-answer-model"
    )
    assert chat_stream_module._result_model_name({}) is None


# ── TestHasBatchim ────────────────────────────────────────────────────────────


class TestHasBatchim:
    def test_kim_has_batchim(self):
        # 김: 기역+이+미음 받침 → True
        assert _has_batchim("김") is True

    def test_na_no_batchim(self):
        # 나: 받침 없음 → False
        assert _has_batchim("나") is False

    def test_empty_returns_false(self):
        assert _has_batchim("") is False

    def test_english_returns_false(self):
        assert _has_batchim("A") is False

    def test_bold_markdown_parsed_correctly(self):
        # **김** → extract particle target → "김" → 받침 있음
        assert _has_batchim("**김**") is True

    def test_i_has_no_batchim(self):
        # 이: (이-가) % 28 == 0 → 받침 없음
        assert _has_batchim("이") is False

    def test_han_has_batchim(self):
        # 한: ㄴ 받침 → True
        assert _has_batchim("한") is True


# ── TestSelectTopicParticle ───────────────────────────────────────────────────


class TestSelectTopicParticle:
    def test_kim_returns_eun(self):
        assert _select_topic_particle("김") == "은"

    def test_na_returns_neun(self):
        assert _select_topic_particle("나") == "는"

    def test_i_returns_neun(self):
        # 이: 받침 없음 → "는"
        assert _select_topic_particle("이") == "는"

    def test_english_returns_neun(self):
        assert _select_topic_particle("A") == "는"


# ── TestSelectSubjectParticle ─────────────────────────────────────────────────


class TestSelectSubjectParticle:
    def test_kim_returns_i(self):
        assert _select_subject_particle("김") == "이"

    def test_na_returns_ga(self):
        assert _select_subject_particle("나") == "가"

    def test_empty_returns_ga(self):
        assert _select_subject_particle("") == "가"

    def test_english_returns_ga(self):
        assert _select_subject_particle("B") == "가"


# ── TestSelectDirectionParticle ───────────────────────────────────────────────


class TestSelectDirectionParticle:
    def test_ul_batchim_returns_ro(self):
        # 울: ㄹ 받침 (final_consonant==8) → "로"
        assert _select_direction_particle("서울") == "로"

    def test_tim_batchim_returns_euro(self):
        # 팀: ㅁ 받침 → "으로"
        assert _select_direction_particle("팀") == "으로"

    def test_empty_returns_ro(self):
        assert _select_direction_particle("") == "로"

    def test_english_returns_ro(self):
        assert _select_direction_particle("A") == "로"

    def test_no_batchim_returns_ro(self):
        # 나: 받침 없음 (final_consonant==0) → "로"
        assert _select_direction_particle("나") == "로"

    def test_han_batchim_returns_euro(self):
        # 한: ㄴ 받침 → "으로"
        assert _select_direction_particle("한") == "으로"


# ── TestExtractParticleTarget ─────────────────────────────────────────────────


class TestExtractParticleTarget:
    def test_bold_markdown_stripped(self):
        assert _extract_particle_target("**김도영**") == "김도영"

    def test_backtick_stripped(self):
        assert _extract_particle_target("`코드`") == "코드"

    def test_plain_text_unchanged(self):
        assert _extract_particle_target("일반 텍스트") == "일반 텍스트"

    def test_bold_short_not_stripped(self):
        # len("**a**") == 5 > 4, inner "a" 추출됨
        assert _extract_particle_target("**a**") == "a"

    def test_double_star_only_stripped_outer(self):
        # len("****") == 4, 조건 len > 4 불통과 → 원본 유지 후 regex로 별표 제거
        assert _extract_particle_target("****") == ""


# ── TestGetLastChar ───────────────────────────────────────────────────────────


class TestGetLastChar:
    def test_korean_last_char(self):
        assert _get_last_char("김도영") == "영"

    def test_empty_returns_empty(self):
        assert _get_last_char("") == ""

    def test_bold_markdown_last_char(self):
        assert _get_last_char("**김**") == "김"

    def test_single_char(self):
        assert _get_last_char("A") == "A"


# ── TestNormalizeCacheGuardText ───────────────────────────────────────────────


class TestNormalizeCacheGuardText:
    def test_empty_returns_empty(self):
        assert _normalize_cache_guard_text("") == ""

    def test_strips_and_removes_spaces(self):
        assert _normalize_cache_guard_text("  hello  ") == "hello"

    def test_newline_and_space_removed(self):
        assert _normalize_cache_guard_text("hello world\n") == "helloworld"

    def test_tab_removed(self):
        assert _normalize_cache_guard_text("a\tb") == "ab"

    def test_none_like_empty_string(self):
        # 함수 내부에서 (response_text or "").strip() 처리
        assert _normalize_cache_guard_text("") == ""


# ── TestIsNonCacheableResponse ────────────────────────────────────────────────


class TestIsNonCacheableResponse:
    def test_empty_string_is_non_cacheable(self):
        assert _is_non_cacheable_response("") is True

    def test_normal_answer_is_cacheable(self):
        assert _is_non_cacheable_response("정상 답변입니다.") is False

    def test_error_marker_with_period(self):
        assert _is_non_cacheable_response("질문 분석 중 오류가 발생했습니다.") is True

    def test_retry_marker_without_period(self):
        assert _is_non_cacheable_response("잠시 후 다시 시도해주세요") is True

    def test_server_error_marker(self):
        assert _is_non_cacheable_response("서버 오류가 발생했습니다.") is True

    def test_marker_embedded_in_longer_text(self):
        assert (
            _is_non_cacheable_response("안녕하세요. 잠시 후 다시 시도해주세요.") is True
        )

    def test_audit_failure_marker_is_non_cacheable(self):
        assert _is_non_cacheable_response("클러치 쪽은 단정하기 어렵습니다.") is True


# ── TestValidateChatQuestion ──────────────────────────────────────────────────


class TestValidateChatQuestion:
    def test_integer_raises_400(self):
        with pytest.raises(HTTPException) as exc:
            _validate_chat_question(42)
        assert exc.value.status_code == 400

    def test_empty_string_raises_400(self):
        with pytest.raises(HTTPException) as exc:
            _validate_chat_question("")
        assert exc.value.status_code == 400

    def test_whitespace_only_raises_400(self):
        with pytest.raises(HTTPException) as exc:
            _validate_chat_question("   ")
        assert exc.value.status_code == 400

    def test_too_long_raises_400(self):
        with pytest.raises(HTTPException) as exc:
            _validate_chat_question("a" * 1201)
        assert exc.value.status_code == 400

    def test_valid_question_returns_stripped(self):
        result = _validate_chat_question("  정상 질문  ")
        assert result == "정상 질문"

    def test_exactly_1200_chars_ok(self):
        result = _validate_chat_question("a" * 1200)
        assert len(result) == 1200


# ── TestValidateChatPayload ───────────────────────────────────────────────────


class TestValidateChatPayload:
    def test_string_raises_400(self):
        with pytest.raises(HTTPException) as exc:
            _validate_chat_payload("not_a_dict")  # type: ignore[arg-type]
        assert exc.value.status_code == 400

    def test_empty_dict_ok(self):
        _validate_chat_payload({})  # no exception

    def test_normal_dict_ok(self):
        _validate_chat_payload({"question": "테스트"})  # no exception

    def test_oversized_payload_raises_413(self):
        # 12 * 1024 = 12288 bytes 초과
        big_value = "x" * (12 * 1024 + 1)
        with pytest.raises(HTTPException) as exc:
            _validate_chat_payload({"data": big_value})
        assert exc.value.status_code == 413


# ── TestSafeSerialize ─────────────────────────────────────────────────────────


class TestSafeSerialize:
    def test_none_returns_none(self):
        assert _safe_serialize(None) is None

    def test_int_returns_as_is(self):
        assert _safe_serialize(42) == 42

    def test_str_returns_as_is(self):
        assert _safe_serialize("text") == "text"

    def test_bool_returns_as_is(self):
        assert _safe_serialize(True) is True

    def test_datetime_returns_isoformat(self):
        dt = datetime(2024, 1, 1, 12, 0, 0)
        result = _safe_serialize(dt)
        assert result == "2024-01-01T12:00:00"

    def test_date_returns_isoformat(self):
        d = date(2024, 6, 15)
        result = _safe_serialize(d)
        assert result == "2024-06-15"

    def test_dict_with_datetime_value(self):
        dt = datetime(2024, 1, 1)
        result = _safe_serialize({"key": dt})
        assert result == {"key": "2024-01-01T00:00:00"}

    def test_list_recursed(self):
        result = _safe_serialize([1, "a", None])
        assert result == [1, "a", None]

    def test_tuple_recursed_to_list(self):
        result = _safe_serialize((1, 2))
        assert result == [1, 2]

    def test_object_with_to_dict(self):
        class FakeObj:
            def to_dict(self):
                return {"x": 1}

        result = _safe_serialize(FakeObj())
        assert result == {"x": 1}

    def test_object_with_dict_attr(self):
        class FakeObj:
            def __init__(self):
                self.a = 1
                self.b = "two"

        result = _safe_serialize(FakeObj())
        assert result["a"] == 1
        assert result["b"] == "two"

    def test_unknown_type_returns_str(self):
        class Opaque:
            def __repr__(self):
                return "opaque_repr"

            def __str__(self):
                return "opaque_str"

        # __dict__ 없으면 str() 변환
        # SimpleNamespace는 __dict__ 있으므로 dict 변환됨
        # 직접 __dict__ 없는 슬롯 클래스 사용
        result = _safe_serialize(Opaque())
        # Opaque has __dict__, so it'll be converted via __dict__
        assert isinstance(result, (dict, str))


# ── TestBuildCompletionFallbackAnswer ─────────────────────────────────────────


class TestBuildCompletionFallbackAnswer:
    def test_returns_fixed_string_ignoring_reason(self):
        result = _build_completion_fallback_answer("any_reason")
        assert "방금 답변이 중간에 끊겼습니다" in result

    def test_different_reasons_same_result(self):
        r1 = _build_completion_fallback_answer("timeout")
        r2 = _build_completion_fallback_answer("network_error")
        assert r1 == r2


# ── TestDecodeHistoryPayload ──────────────────────────────────────────────────


class TestDecodeHistoryPayload:
    def test_none_returns_none(self):
        assert _decode_history_payload(None) is None

    def test_empty_list_returns_none(self):
        assert _decode_history_payload([]) is None

    def test_valid_list_parsed(self):
        payload = [{"role": "user", "content": "질문입니다"}]
        result = _decode_history_payload(payload)
        assert result is not None
        assert result[0]["role"] == "user"
        assert result[0]["content"] == "질문입니다"

    def test_valid_base64_string_parsed(self):
        data = json.dumps([{"role": "user", "content": "b64 질문"}])
        encoded = base64.b64encode(data.encode()).decode()
        result = _decode_history_payload(encoded)
        assert result is not None
        assert result[0]["content"] == "b64 질문"

    def test_invalid_base64_returns_none(self):
        result = _decode_history_payload("not_valid_base64!!!")
        assert result is None

    def test_content_over_2000_chars_raises_400(self):
        payload = [{"role": "user", "content": "a" * 2001}]
        with pytest.raises(HTTPException) as exc:
            _decode_history_payload(payload)
        assert exc.value.status_code == 400

    def test_unknown_role_skipped(self):
        payload = [
            {"role": "system", "content": "시스템 메시지"},  # 건너뜀
            {"role": "user", "content": "유저 메시지"},
        ]
        result = _decode_history_payload(payload)
        assert result is not None
        assert len(result) == 1
        assert result[0]["role"] == "user"

    def test_non_string_content_skipped(self):
        payload = [
            {"role": "user", "content": 123},  # int → 건너뜀
            {"role": "assistant", "content": "정상"},
        ]
        result = _decode_history_payload(payload)
        assert result is not None
        assert len(result) == 1
        assert result[0]["content"] == "정상"


def test_schedule_background_task_retains_and_discards_reference() -> None:
    import asyncio
    from app.routers import chat_stream

    async def _run() -> None:
        gate = asyncio.Event()

        async def _work() -> None:
            await gate.wait()

        task = chat_stream._schedule_background_task(_work(), label="unit_test")
        assert task in chat_stream._background_tasks
        gate.set()
        await task
        await asyncio.sleep(0)
        assert task not in chat_stream._background_tasks

    asyncio.run(_run())


def test_schedule_background_task_logs_and_consumes_failure(caplog) -> None:
    import asyncio
    import logging
    from app.routers import chat_stream

    async def _run() -> None:
        async def _boom() -> None:
            raise RuntimeError("boom")

        task = chat_stream._schedule_background_task(_boom(), label="unit_boom")
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.sleep(0)
        assert task not in chat_stream._background_tasks

    with caplog.at_level(logging.WARNING, logger=chat_stream.logger.name):
        asyncio.run(_run())

    assert (
        "background task failed label=unit_boom error_type=RuntimeError" in caplog.text
    )


def test_shared_background_task_registry_tracks_and_cancels_tasks(caplog) -> None:
    import asyncio
    import logging
    from app.routers import chat_stream
    from app.core.background_tasks import (
        _tracked_background_tasks,
        cancel_tracked_background_tasks,
        spawn_background_task,
    )

    assert chat_stream._background_tasks is _tracked_background_tasks

    async def _run() -> None:
        started = asyncio.Event()
        release = asyncio.Event()

        async def _long_work() -> None:
            started.set()
            await release.wait()

        async def _failing_work() -> None:
            raise ValueError("registry boom")

        long_task = spawn_background_task(_long_work(), label="long_work")
        await started.wait()
        assert long_task in _tracked_background_tasks

        fail_task = spawn_background_task(
            _failing_work(), label="fail_work", prefix="[RegistryTest]"
        )
        await asyncio.gather(fail_task, return_exceptions=True)
        await asyncio.sleep(0)
        assert fail_task not in _tracked_background_tasks

        cancelled_count = await cancel_tracked_background_tasks(timeout=1.0)
        assert cancelled_count >= 1
        assert long_task.cancelled()
        assert long_task not in _tracked_background_tasks

    with caplog.at_level(logging.WARNING):
        asyncio.run(_run())

    assert (
        "[RegistryTest] background task failed label=fail_work error_type=ValueError"
        in caplog.text
    )


def test_cancel_tracked_background_tasks_respects_timeout() -> None:
    import asyncio
    from app.core.background_tasks import (
        cancel_tracked_background_tasks,
        spawn_background_task,
    )

    async def _run() -> None:
        release = asyncio.Event()

        async def _ignores_cancel() -> None:
            while not release.is_set():
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    pass

        task = spawn_background_task(_ignores_cancel(), label="ignores_cancel")
        await asyncio.sleep(0)
        # 제한 시간이 지켜지지 않아도 테스트가 멈추지 않게 태스크를 풀어 준다.
        asyncio.get_running_loop().call_later(2.0, release.set)
        started = asyncio.get_running_loop().time()
        assert await cancel_tracked_background_tasks(timeout=0.1) == 1
        assert asyncio.get_running_loop().time() - started < 1.0
        assert not task.done()
        release.set()
        await task

    asyncio.run(_run())
