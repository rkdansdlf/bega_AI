"""Fabricated 타자대표_/투수대표_ players must not reach answers."""

import ast
import re
from pathlib import Path

import pytest

from app.core.oracle_rag import _finalize_oracle_rows
from app.core.placeholder_players import (
    PLACEHOLDER_PLAYER_IDS,
    mentions_placeholder_player,
    real_player_sql,
)
from app.core.retrieval_policy import filter_retrievable_chunks

TOOLS = Path(__file__).resolve().parents[1] / "app/tools"
SOURCES = sorted(TOOLS.glob("database_query*.py"))


def _row(content, title=""):
    return {
        "id": 1,
        "title": title,
        "content": content,
        "source_table": "stat_rankings",
        "source_row_id": "id=1",
        "meta": {},
    }


def test_block_covers_exactly_the_reported_ids():
    assert len(PLACEHOLDER_PLAYER_IDS) == 36
    assert {198301, 198311, 200001, 200011} <= set(PLACEHOLDER_PLAYER_IDS)
    # 1982 ids belong to real players.
    assert not {198201, 198202, 198211} & set(PLACEHOLDER_PLAYER_IDS)
    assert "%" not in real_player_sql() and ":" not in real_player_sql()


@pytest.mark.parametrize("name", ["타자대표_1983", "투수대표_2000"])
def test_chunks_naming_placeholder_are_dropped(name):
    assert mentions_placeholder_player(_row(f"다승 1위 {name}"))
    assert mentions_placeholder_player(_row("", title=name))
    real = _row("다승 1위 선동열")
    assert filter_retrievable_chunks([_row(f"다승 1위 {name}"), real]) == [real]


def test_national_team_text_is_not_dropped():
    assert not mentions_placeholder_player(_row("국가대표 투수대표팀 2000년 선발"))


def test_oracle_results_drop_placeholder_chunks():
    rows = _finalize_oracle_rows(
        [_row("투수대표_1990 18승"), _row("선동열 22승")],
        filters=None,
        active_index_version=None,
    )
    assert [row["content"] for row in rows] == ["선동열 22승"]


def test_season_table_queries_carry_the_block():
    """A new season-scoped player query must not silently skip the block."""
    assert len(SOURCES) >= 4
    missing = []
    for path, source, node in (
        (path, source, node)
        for path in SOURCES
        for source in [path.read_text(encoding="utf-8")]
        for node in ast.walk(ast.parse(source))
    ):
        if not isinstance(node, (ast.JoinedStr, ast.Constant)):
            continue
        text = ast.get_source_segment(source, node) or ""
        if not text.startswith(('"""', 'f"""')):
            continue
        reads = re.search(r"FROM player_season_(batting|pitching)\b", text)
        # Lookups by an already resolved player id cannot start from a placeholder.
        by_id = re.search(r"(player_id|player_expr\}) = %s", text)
        if reads and not by_id and "real_player_sql(" not in text:
            missing.append(f"{path.name}:{node.lineno}")
    assert missing == []
