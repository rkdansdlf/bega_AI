from __future__ import annotations

from typing import Any

import pytest

from app.tools.database_query import DatabaseQueryTool


class _FlakyMetadataCursor:
    def __init__(self, connection: _FlakyMetadataConnection) -> None:
        self.connection = connection
        self.query = ""
        self.closed = False

    async def execute(self, query: str, _params: Any = None) -> None:
        self.query = query
        if "information_schema.columns" in query:
            self.connection.metadata_probe_count += 1
            if self.connection.metadata_probe_count == 1:
                raise RuntimeError("synthetic transient metadata failure")
        elif "FROM awards a" in query:
            self.connection.award_query_count += 1

    async def fetchall(self) -> list[dict[str, str]]:
        if "information_schema.columns" in self.query:
            return [
                {"column_name": "award_year"},
                {"column_name": "award_type"},
            ]
        return []

    async def close(self) -> None:
        self.closed = True


class _FlakyMetadataConnection:
    def __init__(self) -> None:
        self.metadata_probe_count = 0
        self.award_query_count = 0
        self.cursors: list[_FlakyMetadataCursor] = []

    def cursor(self, **_kwargs: Any) -> _FlakyMetadataCursor:
        cursor = _FlakyMetadataCursor(self)
        self.cursors.append(cursor)
        return cursor


@pytest.mark.asyncio
async def test_award_lookup_retries_metadata_probe_after_transient_failure() -> None:
    connection = _FlakyMetadataConnection()
    tool = DatabaseQueryTool(connection)
    tool._mapping_load_pending = False

    failed_lookup = await tool.get_award_winners(2025)
    recovered_lookup = await tool.get_award_winners(2025)
    cached_lookup = await tool.get_award_winners(2025)

    assert "synthetic transient metadata failure" in failed_lookup["error"]
    assert failed_lookup["awards"] == []
    assert recovered_lookup["error"] is None
    assert recovered_lookup["awards"] == []
    assert cached_lookup["error"] is None
    assert cached_lookup["awards"] == []
    assert connection.metadata_probe_count == 2
    assert connection.award_query_count == 2
    assert all(cursor.closed for cursor in connection.cursors)
