"""Inline-store stale-hash defense (audit D-6): rows whose stored
content_hash matches neither writer's algorithm must be dropped, rows
hashed by either writer (crawler canonical or AI ingest) must be kept.
"""

from app.core.rag_storage import content_hash as ai_service_content_hash
from app.core.retrieval import _canonical_chunk_content_hash, _drop_stale_hash_rows

TITLE = "제목"
CONTENT = "본문 CONTENT 입니다"


def _row(stored):
    return {"id": 1, "title": TITLE, "content": CONTENT, "content_hash": stored}


def test_canonical_hashed_row_is_kept():
    row = _row(_canonical_chunk_content_hash(TITLE, CONTENT))
    assert _drop_stale_hash_rows([row]) == [row]


def test_ai_service_hashed_row_is_kept():
    row = _row(ai_service_content_hash(CONTENT))
    # Precondition: the two algorithms genuinely disagree on this text.
    assert ai_service_content_hash(CONTENT) != _canonical_chunk_content_hash(
        TITLE, CONTENT
    )
    assert _drop_stale_hash_rows([row]) == [row]


def test_drifted_row_is_dropped():
    stale = _canonical_chunk_content_hash(TITLE, "rewritten content never re-embedded")
    assert _drop_stale_hash_rows([_row(stale)]) == []


def test_missing_or_empty_hash_is_kept_as_unverifiable():
    assert _drop_stale_hash_rows([_row(None)]) == [_row(None)]
    assert _drop_stale_hash_rows([_row("")]) == [_row("")]
