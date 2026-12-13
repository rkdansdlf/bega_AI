"""
Coach 기능 테스트 모듈.

Fast Path, 캐싱, 응답 검증기 등을 테스트합니다.
"""

import pytest
import json
import asyncio
import logging
import os
import re
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from pydantic import ValidationError

from tests.coach_test_support import (
    _build_game_evidence,
    _collect_sse_text,
    _extract_sse_meta_events,
    _install_coach_endpoint_cache_hit,
)


class TestTTLCache:
    """TTL 캐시 테스트"""

    def test_cache_set_and_get(self):
        """캐시 설정 및 조회 테스트"""
        from app.tools.database_query import TTLCache

        cache = TTLCache(ttl_seconds=60)
        cache.set("test_key", {"data": "value"})

        result = cache.get("test_key")
        assert result is not None
        assert result["data"] == "value"

    def test_cache_miss(self):
        """캐시 미스 테스트"""
        from app.tools.database_query import TTLCache

        cache = TTLCache(ttl_seconds=60)
        result = cache.get("nonexistent_key")
        assert result is None

    def test_cache_expiry(self):
        """캐시 만료 테스트"""
        import time
        from app.tools.database_query import TTLCache

        cache = TTLCache(ttl_seconds=1)  # 1초 TTL
        cache.set("expire_key", "value")

        # 즉시 조회 - 존재해야 함
        assert cache.get("expire_key") == "value"

        # 1.5초 대기 후 조회 - 만료됨
        time.sleep(1.5)
        assert cache.get("expire_key") is None

    def test_cache_max_size(self):
        """캐시 최대 크기 테스트"""
        from app.tools.database_query import TTLCache

        cache = TTLCache(ttl_seconds=60, max_size=3)

        # 4개 항목 추가 (최대 크기 초과)
        for i in range(4):
            cache.set(f"key_{i}", f"value_{i}")

        # 최대 3개만 유지
        stats = cache.stats()
        assert stats["total_entries"] <= 3

    def test_cache_update_at_capacity_preserves_other_entries(self):
        """가득 찬 캐시에서 같은 키 갱신은 다른 유효 항목을 퇴출하지 않는다."""
        from app.tools.database_query import TTLCache

        cache = TTLCache(ttl_seconds=60, max_size=2)
        cache.set("first", "first-value")
        cache.set("second", "second-value")

        cache.set("second", "updated-value")

        assert cache.get("first") == "first-value"
        assert cache.get("second") == "updated-value"

    def test_cache_stats(self):
        """캐시 통계 테스트"""
        from app.tools.database_query import TTLCache

        cache = TTLCache(ttl_seconds=60, max_size=10)
        cache.set("key1", "value1")
        cache.set("key2", "value2")

        stats = cache.stats()
        assert stats["total_entries"] == 2
        assert stats["ttl_seconds"] == 60
        assert stats["max_size"] == 10


# ============================================================
# Tool Caller Parallel Execution Tests
# ============================================================


class TestToolCallerParallel:
    """병렬 도구 실행 테스트"""

    def test_execute_multiple_tools_parallel(self):
        """
        병렬 도구 실행 테스트

        [P3 Fix] 시간 기반 검증 대신 Mock 기반 동시성 검증으로 수정.
        두 도구가 거의 동시에 시작되었는지 확인하여 CI 환경에서도 안정적으로 통과.
        """

        async def _async_test():
            import asyncio
            from app.agents.tool_caller import ToolCaller, ToolCall

            caller = ToolCaller()
            started_tools = set()
            both_tools_started = asyncio.Event()

            # 양쪽 도구가 모두 시작되어야 해제되는 barrier로 병렬 실행을 검증한다.
            async def tracking_tool_1(param1: str) -> dict:
                started_tools.add("tool_1")
                if len(started_tools) == 2:
                    both_tools_started.set()
                await both_tools_started.wait()
                return {"result": f"tool1: {param1}"}

            async def tracking_tool_2(param2: str) -> dict:
                started_tools.add("tool_2")
                if len(started_tools) == 2:
                    both_tools_started.set()
                await both_tools_started.wait()
                return {"result": f"tool2: {param2}"}

            caller.register_tool(
                "tracking_tool_1",
                "Tracking tool 1",
                {"param1": "Parameter 1"},
                tracking_tool_1,
            )
            caller.register_tool(
                "tracking_tool_2",
                "Tracking tool 2",
                {"param2": "Parameter 2"},
                tracking_tool_2,
            )

            # 병렬 실행
            tool_calls = [
                ToolCall("tracking_tool_1", {"param1": "test1"}),
                ToolCall("tracking_tool_2", {"param2": "test2"}),
            ]

            results = await asyncio.wait_for(
                caller.execute_multiple_tools_parallel(tool_calls), timeout=1
            )

            # 검증: 두 도구 모두 호출됨
            assert started_tools == {"tool_1", "tool_2"}
            assert len(results) == 2
            assert all(r.success for r in results)

        asyncio.run(_async_test())

    def test_parallel_execution_with_failure(self):
        """병렬 실행 중 일부 실패 처리 테스트"""

        async def _async_test():
            from app.agents.tool_caller import ToolCaller, ToolCall

            caller = ToolCaller()

            def success_tool() -> dict:
                return {"status": "ok"}

            def fail_tool() -> dict:
                raise ValueError("Intentional failure")

            caller.register_tool("success_tool", "Success", {}, success_tool)
            caller.register_tool("fail_tool", "Fail", {}, fail_tool)

            tool_calls = [
                ToolCall("success_tool", {}),
                ToolCall("fail_tool", {}),
            ]

            results = await caller.execute_multiple_tools_parallel(tool_calls)

            assert results[0].success is True
            assert results[1].success is False

        asyncio.run(_async_test())

    def test_parallel_execution_propagates_child_cancellation(self):
        """자식 도구의 취소는 결과로 오인하지 않고 호출자에게 전파해야 한다."""

        async def _async_test():
            from app.agents.tool_caller import ToolCaller, ToolCall

            caller = ToolCaller()

            async def cancel_tool() -> None:
                raise asyncio.CancelledError("tool operation cancelled")

            caller.register_tool("cancel_tool", "Cancel", {}, cancel_tool)

            with pytest.raises(asyncio.CancelledError):
                await caller.execute_multiple_tools_parallel(
                    [ToolCall("cancel_tool", {})]
                )

        asyncio.run(_async_test())

    def test_child_cancellation_cancels_and_joins_siblings(self):
        """자식 취소 시 형제 도구도 정리한 뒤 병렬 호출을 끝내야 한다."""

        async def _async_test():
            from app.agents.tool_caller import ToolCaller, ToolCall

            caller = ToolCaller()
            sibling_started = asyncio.Event()
            sibling_cleaned_up = asyncio.Event()

            async def blocked_tool() -> None:
                sibling_started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    sibling_cleaned_up.set()

            async def cancel_tool() -> None:
                await sibling_started.wait()
                raise asyncio.CancelledError

            caller.register_tool("blocked_tool", "Blocked", {}, blocked_tool)
            caller.register_tool("cancel_tool", "Cancel", {}, cancel_tool)

            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(
                    caller.execute_multiple_tools_parallel(
                        [ToolCall("blocked_tool", {}), ToolCall("cancel_tool", {})]
                    ),
                    timeout=0.5,
                )

            assert sibling_cleaned_up.is_set()

        asyncio.run(_async_test())

    def test_parent_cancellation_cleans_running_and_queued_tools(self):
        """호출자 취소 시 실행 중 도구를 정리하고 semaphore 대기도 취소해야 한다."""

        async def _async_test():
            from app.agents.tool_caller import ToolCaller, ToolCall

            caller = ToolCaller()
            running_started = asyncio.Event()
            running_cleaned_up = asyncio.Event()
            queued_started = asyncio.Event()

            async def running_tool() -> None:
                running_started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    running_cleaned_up.set()

            async def queued_tool() -> None:
                queued_started.set()

            caller.register_tool("running_tool", "Running", {}, running_tool)
            caller.register_tool("queued_tool", "Queued", {}, queued_tool)

            batch_task = asyncio.create_task(
                caller.execute_multiple_tools_parallel(
                    [ToolCall("running_tool", {}), ToolCall("queued_tool", {})],
                    max_concurrency=1,
                )
            )
            await asyncio.wait_for(running_started.wait(), timeout=1)
            batch_task.cancel()

            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(batch_task, timeout=1)

            assert running_cleaned_up.is_set()
            assert not queued_started.is_set()

        asyncio.run(_async_test())


# ============================================================
# Coach Fast Path Integration Tests
# ============================================================
