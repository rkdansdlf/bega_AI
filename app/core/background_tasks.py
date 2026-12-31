"""Fire-and-forget asyncio 백그라운드 태스크의 참조 유지·예외 로깅·종료 정리를 담당하는 공용 레지스트리."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

_tracked_background_tasks: set[asyncio.Task[Any]] = set()


def _on_background_task_done(
    task: asyncio.Task[Any],
    *,
    label: str,
    task_logger: logging.Logger,
    prefix: str,
) -> None:
    _tracked_background_tasks.discard(task)
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        task_logger.warning(
            "%s background task failed label=%s error_type=%s",
            prefix,
            label,
            type(exc).__name__,
        )


def spawn_background_task(
    coro: Coroutine[Any, Any, Any],
    *,
    label: str,
    log: Optional[logging.Logger] = None,
    prefix: str = "[BackgroundTask]",
) -> asyncio.Task[Any]:
    """코루틴을 백그라운드 태스크로 실행하고 완료 시까지 강한 참조를 유지합니다."""
    task_logger = log or logger
    task = asyncio.create_task(coro)
    _tracked_background_tasks.add(task)
    task.add_done_callback(
        lambda done: _on_background_task_done(
            done,
            label=label,
            task_logger=task_logger,
            prefix=prefix,
        )
    )
    return task


def get_tracked_background_tasks() -> set[asyncio.Task[Any]]:
    """현재 추적 중인 백그라운드 태스크 집합을 반환합니다."""
    return _tracked_background_tasks


async def cancel_tracked_background_tasks(*, timeout: float = 2.0) -> int:
    """실행 중인 추적 태스크를 모두 취소하고 최대 timeout초 동안 종료를 대기합니다."""
    pending = [task for task in list(_tracked_background_tasks) if not task.done()]
    if not pending:
        return 0
    for task in pending:
        task.cancel()
    # wait_for(gather)는 취소를 무시하는 태스크가 있으면 timeout을 넘겨 대기한다.
    _, unfinished = await asyncio.wait(pending, timeout=max(0.1, float(timeout)))
    if unfinished:
        logger.warning(
            "[BackgroundTask] Timed out waiting for %d cancelled background tasks",
            len(unfinished),
        )
    return len(pending)
