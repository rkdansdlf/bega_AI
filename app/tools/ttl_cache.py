"""Thread-safe TTL cache and the shared Coach cache instance."""

from __future__ import annotations

import logging
import time
import threading
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger("app.tools.database_query")


class TTLCache:
    """
    Thread-safe TTL (Time-To-Live) 캐시.

    팀 통계와 같이 자주 변경되지 않는 데이터를 캐싱하여
    반복적인 DB 쿼리를 줄입니다.

    사용 예:
        cache = TTLCache(ttl_seconds=3600)  # 1시간
        cache.set("team_summary:KIA:2024", data)
        cached = cache.get("team_summary:KIA:2024")
    """

    def __init__(self, ttl_seconds: int = 3600, max_size: int = 100):
        self.ttl = ttl_seconds
        self.max_size = max_size
        self._cache: Dict[str, Tuple[Any, float]] = {}
        self._lock = threading.RLock()

    def get(self, key: str) -> Optional[Any]:
        """캐시에서 값을 조회합니다. 만료된 경우 None 반환."""
        with self._lock:
            if key in self._cache:
                value, timestamp = self._cache[key]
                if time.time() - timestamp < self.ttl:
                    logger.debug(f"[TTLCache] Hit: {key}")
                    return value
                else:
                    # 만료된 항목 제거
                    del self._cache[key]
                    logger.debug(f"[TTLCache] Expired: {key}")
            return None

    def set(self, key: str, value: Any) -> None:
        """캐시에 값을 저장합니다."""
        with self._lock:
            if key in self._cache:
                self._cache[key] = (value, time.time())
                logger.debug(f"[TTLCache] Set: {key}")
                return

            # 캐시 크기 제한
            if len(self._cache) >= self.max_size:
                self._evict_oldest()
            self._cache[key] = (value, time.time())
            logger.debug(f"[TTLCache] Set: {key}")

    def _evict_oldest(self) -> None:
        """가장 오래된 항목을 제거합니다."""
        if not self._cache:
            return
        oldest_key = min(self._cache.keys(), key=lambda k: self._cache[k][1])
        del self._cache[oldest_key]
        logger.debug(f"[TTLCache] Evicted: {oldest_key}")

    def clear(self) -> None:
        """캐시를 비웁니다."""
        with self._lock:
            self._cache.clear()
            logger.info("[TTLCache] Cache cleared")

    def stats(self) -> Dict[str, Any]:
        """캐시 통계를 반환합니다."""
        with self._lock:
            now = time.time()
            valid_count = sum(
                1 for _, (_, ts) in self._cache.items() if now - ts < self.ttl
            )
            return {
                "total_entries": len(self._cache),
                "valid_entries": valid_count,
                "expired_entries": len(self._cache) - valid_count,
                "ttl_seconds": self.ttl,
                "max_size": self.max_size,
            }


_coach_cache = TTLCache(ttl_seconds=3600, max_size=100)  # 1시간 TTL


def get_coach_cache() -> TTLCache:
    """전역 Coach 캐시 인스턴스를 반환합니다."""
    return _coach_cache


def clear_coach_cache() -> None:
    """Coach 캐시를 비웁니다."""
    _coach_cache.clear()
