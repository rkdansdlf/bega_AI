"""app.core.rag 순수 헬퍼 함수 단위 테스트.

_to_int, _ensure_answer_prefix, _ensure_zero_hit_answer_prefix,
_build_citations, _get_safe_stat, _get_team_name, batter_rank_score,
_meta_cache_key, _preview_text 의 로직을 DB/LLM 없이 검증한다.
_build_rrf_keyword 는 test_rag_keyword_builder.py 에서 이미 커버.
"""

from __future__ import annotations

import pytest

from app.core import rag as rag_module
from app.core.rag import (
    TEAM_MAP,
    ZERO_HIT_PREFIX,
    _append_unique_term,
    _build_citations,
    _ensure_answer_prefix,
    _ensure_zero_hit_answer_prefix,
    _get_safe_stat,
    _get_team_name,
    _meta_cache_key,
    _preview_text,
    _to_int,
    batter_rank_score,
)


def test_sort_docs_for_context_prioritizes_official_regulations() -> None:
    docs = [
        {"id": "markdown", "source_table": "markdown_docs"},
        {"id": "definition", "source_table": "kbo_definitions"},
        {"id": "regulation", "source_table": "kbo_regulations"},
    ]

    sorted_docs = rag_module._sort_docs_for_context(docs, is_regulation=True)

    assert [doc["id"] for doc in sorted_docs] == [
        "regulation",
        "definition",
        "markdown",
    ]


def test_sort_docs_for_context_keeps_markdown_first_for_general_knowledge() -> None:
    docs = [
        {"id": "regulation", "source_table": "kbo_regulations"},
        {"id": "markdown", "source_table": "markdown_docs"},
    ]

    sorted_docs = rag_module._sort_docs_for_context(docs, is_regulation=False)

    assert [doc["id"] for doc in sorted_docs] == ["markdown", "regulation"]


def test_sort_docs_for_context_prioritizes_definitions_for_schema_query() -> None:
    docs = [
        {"id": "markdown", "source_table": "markdown_docs"},
        {"id": "definition", "source_table": "kbo_definitions"},
    ]

    sorted_docs = rag_module._sort_docs_for_context(
        docs,
        is_regulation=False,
        query="extra_stats 컬럼은 무슨 의미야?",
    )

    assert [doc["id"] for doc in sorted_docs] == ["definition", "markdown"]


# ── TestToInt ─────────────────────────────────────────────────────────────────


class TestToInt:
    def test_none_returns_zero(self):
        assert _to_int(None) == 0

    def test_empty_string_returns_zero(self):
        assert _to_int("") == 0

    def test_integer_returns_same(self):
        assert _to_int(5) == 5

    def test_float_string_truncated(self):
        assert _to_int("3.7") == 3

    def test_invalid_string_returns_zero(self):
        assert _to_int("abc") == 0

    def test_zero_returns_zero(self):
        assert _to_int(0) == 0

    def test_float_truncated_not_rounded(self):
        assert _to_int(9.9) == 9

    def test_negative_integer(self):
        assert _to_int(-3) == -3


# ── TestEnsureAnswerPrefix ────────────────────────────────────────────────────


class TestEnsureAnswerPrefix:
    def test_empty_prefix_returns_answer(self):
        assert _ensure_answer_prefix("hello", "") == "hello"

    def test_already_starts_with_prefix_unchanged(self):
        assert _ensure_answer_prefix("prefix: text", "prefix:") == "prefix: text"

    def test_empty_answer_returns_prefix(self):
        assert _ensure_answer_prefix("", "PREFIX") == "PREFIX"

    def test_none_answer_returns_prefix(self):
        assert _ensure_answer_prefix(None, "PREFIX") == "PREFIX"

    def test_normal_case_joined_with_newlines(self):
        result = _ensure_answer_prefix("body", "header")
        assert result == "header\n\nbody"

    def test_whitespace_answer_stripped(self):
        result = _ensure_answer_prefix("  body  ", "header")
        assert result == "header\n\nbody"

    def test_prefix_and_empty_whitespace_answer(self):
        assert _ensure_answer_prefix("   ", "PREFIX") == "PREFIX"


# ── TestEnsureZeroHitAnswerPrefix ─────────────────────────────────────────────


class TestEnsureZeroHitAnswerPrefix:
    def test_already_starts_with_저장된_unchanged(self):
        text = "저장된 KBO 데이터에서는 관련 근거를 찾지 못했습니다. 추가 설명."
        assert _ensure_zero_hit_answer_prefix(text) == text

    def test_empty_string_returns_prefix_constant(self):
        assert _ensure_zero_hit_answer_prefix("") == ZERO_HIT_PREFIX

    def test_none_returns_prefix_constant(self):
        assert _ensure_zero_hit_answer_prefix(None) == ZERO_HIT_PREFIX

    def test_normal_text_prepended_with_prefix(self):
        result = _ensure_zero_hit_answer_prefix("추가 정보입니다.")
        assert result == f"{ZERO_HIT_PREFIX} 추가 정보입니다."

    def test_whitespace_only_returns_prefix_constant(self):
        assert _ensure_zero_hit_answer_prefix("   ") == ZERO_HIT_PREFIX


# ── TestBuildCitations ────────────────────────────────────────────────────────


class TestBuildCitations:
    def test_empty_list_returns_empty(self):
        assert _build_citations([]) == []

    def test_none_fields_excluded(self):
        doc = {"id": None, "title": "제목", "source_table": None}
        result = _build_citations([doc])
        assert len(result) == 1
        assert "id" not in result[0]
        assert "source_table" not in result[0]
        assert result[0]["title"] == "제목"

    def test_title_key_mapped(self):
        doc = {"title": "KIA 타이거즈"}
        result = _build_citations([doc])
        assert result[0]["title"] == "KIA 타이거즈"

    def test_multiple_docs_each_cited(self):
        docs = [{"title": "A"}, {"title": "B"}]
        result = _build_citations(docs)
        assert len(result) == 2

    def test_all_fields_present_all_included(self):
        doc = {
            "id": 1,
            "title": "제목",
            "source_table": "rag_chunks",
            "source_row_id": "42",
            "source_type": "stats",
            "source_uri": "http://example.com",
            "similarity": 0.95,
            "combined_score": 0.9,
            "quality_score": 0.8,
            "valid_from": "2024-01-01",
            "valid_to": "2024-12-31",
            "expires_at": "2025-01-01",
        }
        result = _build_citations([doc])
        assert result[0]["id"] == 1
        assert result[0]["similarity"] == 0.95

    def test_topic_key_from_meta_fallback(self):
        doc = {"meta": {"topic_key": "kia_2024"}}
        result = _build_citations([doc])
        assert result[0]["topic_key"] == "kia_2024"

    def test_topic_key_direct_field_takes_priority(self):
        doc = {"topic_key": "direct_key", "meta": {"topic_key": "meta_key"}}
        result = _build_citations([doc])
        assert result[0]["topic_key"] == "direct_key"


# ── TestGetSafeStat ───────────────────────────────────────────────────────────


class TestGetSafeStat:
    def test_none_returns_default(self):
        assert _get_safe_stat({}, "key") is None

    def test_none_returns_custom_default(self):
        assert _get_safe_stat({"k": None}, "k", default=0.0) == 0.0

    def test_empty_string_returns_default(self):
        assert _get_safe_stat({"k": ""}, "k", default=-1) == -1

    def test_int_value_returns_float(self):
        result = _get_safe_stat({"k": 3}, "k")
        assert result == 3.0
        assert isinstance(result, float)

    def test_float_value_returns_float(self):
        assert _get_safe_stat({"k": 0.325}, "k") == 0.325

    def test_string_number_parsed(self):
        assert _get_safe_stat({"k": "3.14"}, "k") == 3.14

    def test_invalid_string_returns_default(self):
        assert _get_safe_stat({"k": "bad"}, "k", default=0.0) == 0.0

    def test_missing_key_returns_default(self):
        assert _get_safe_stat({"other": 1.0}, "missing", default=99.0) == 99.0


# ── TestGetTeamName ───────────────────────────────────────────────────────────


class TestGetTeamName:
    def test_known_code_returns_korean(self):
        assert _get_team_name("KIA") == "KIA 타이거즈"

    def test_legacy_code_resolved(self):
        assert _get_team_name("SK") == "SSG 랜더스"

    def test_unknown_code_returns_raw(self):
        assert _get_team_name("ZZZ") == "ZZZ"

    def test_empty_string_returns_empty(self):
        assert _get_team_name("") == ""

    def test_team_map_has_multiple_teams(self):
        assert len(TEAM_MAP) >= 10

    def test_kt_maps_correctly(self):
        assert _get_team_name("KT") == "KT 위즈"


# ── TestBatterRankScore ───────────────────────────────────────────────────────


class TestBatterRankScore:
    def test_both_none_uses_defaults(self):
        result = batter_rank_score(None, None)
        assert result == pytest.approx(0.7 * 80 + 0.3 * 0)

    def test_both_provided(self):
        result = batter_rank_score(100, 5)
        assert result == pytest.approx(0.7 * 100 + 0.3 * (5 * 20))

    def test_wrc_plus_none_uses_80(self):
        result = batter_rank_score(None, 5)
        assert result == pytest.approx(0.7 * 80 + 0.3 * (5 * 20))

    def test_war_none_uses_zero(self):
        result = batter_rank_score(120, None)
        assert result == pytest.approx(0.7 * 120 + 0.3 * 0)

    def test_negative_war_included(self):
        result = batter_rank_score(100, -2)
        assert result == pytest.approx(0.7 * 100 + 0.3 * (-2 * 20))


# ── TestMetaCacheKey ──────────────────────────────────────────────────────────


class TestMetaCacheKey:
    def test_simple_dict_returns_string(self):
        result = _meta_cache_key({"a": 1})
        assert isinstance(result, str)

    def test_sort_keys_stable(self):
        key1 = _meta_cache_key({"b": 2, "a": 1})
        key2 = _meta_cache_key({"a": 1, "b": 2})
        assert key1 == key2

    def test_empty_dict_returns_braces(self):
        assert _meta_cache_key({}) == "{}"

    def test_non_serializable_fallback_to_str(self):
        class _Unserializable:
            def __repr__(self):
                return "Unserializable()"

        result = _meta_cache_key({"obj": _Unserializable()})
        assert isinstance(result, str)


# ── TestPreviewText ───────────────────────────────────────────────────────────


class TestPreviewText:
    def test_short_text_unchanged(self):
        assert _preview_text("hello", 10) == "hello"

    def test_exact_limit_unchanged(self):
        text = "A" * 10
        assert _preview_text(text, 10) == text

    def test_over_limit_truncated_with_ellipsis(self):
        text = "A" * 20
        result = _preview_text(text, 10)
        assert result == "A" * 10 + "..."

    def test_none_returns_empty(self):
        assert _preview_text(None, 10) == ""

    def test_empty_string_returns_empty(self):
        assert _preview_text("", 10) == ""

    def test_max_len_zero_returns_empty(self):
        result = _preview_text("hello", 0)
        assert result == "" or result == "..."


# ── TestAppendUniqueTerm ──────────────────────────────────────────────────────


class TestAppendUniqueTerm:
    def test_new_term_added(self):
        terms, seen = [], set()
        _append_unique_term(terms, seen, "KIA")
        assert terms == ["KIA"]
        assert "kia" in seen

    def test_case_insensitive_dedup(self):
        # "KIA" and "kia" share the same lower-case key → second is ignored
        terms, seen = [], set()
        _append_unique_term(terms, seen, "KIA")
        _append_unique_term(terms, seen, "kia")
        assert len(terms) == 1

    def test_empty_string_not_added(self):
        terms, seen = [], set()
        _append_unique_term(terms, seen, "")
        assert len(terms) == 0

    def test_second_unique_term_appended(self):
        terms, seen = [], set()
        _append_unique_term(terms, seen, "KIA")
        _append_unique_term(terms, seen, "LG")
        assert len(terms) == 2
        assert terms[1] == "LG"


# ── TestRagRetrievalStages ────────────────────────────────────────────────────


class TestRagRetrievalStages:
    def test_rag_reexports_retrieval_stage_helpers(self):
        import app.core.rag as rag_module
        from app.core import rag_retrieval_stages

        for name in (
            "_new_retrieval_state",
            "_record_retrieval_state_error",
            "embed_query_for_retrieval",
            "search_documents_for_embedding",
            "run_single_query_retrieval",
            "run_multi_query_retrieval",
            "should_use_single_query_retrieval",
            "guard_and_rerank_docs",
            "rerank_docs_by_score",
            "record_pipeline_retrieval_event",
        ):
            assert getattr(rag_module, name) is getattr(rag_retrieval_stages, name)

    def test_embed_stage_records_error_state_on_exception_and_empty(self):
        import asyncio
        from types import SimpleNamespace
        from app.core.rag_retrieval_stages import (
            _new_retrieval_state,
            embed_query_for_retrieval,
        )

        settings = SimpleNamespace(default_search_limit=5)

        async def boom(_q, _s):
            raise RuntimeError("embed down")

        state_err = _new_retrieval_state()
        assert (
            asyncio.run(
                embed_query_for_retrieval(
                    "김도영 홈런",
                    settings=settings,
                    embed_query_fn=boom,
                    retrieval_state=state_err,
                )
            )
            is None
        )
        assert state_err["error_type"] == "embedding_failed"
        assert state_err["embedding_error"] == "embed down"

        async def empty(_q, _s):
            return []

        state_empty = _new_retrieval_state()
        assert (
            asyncio.run(
                embed_query_for_retrieval(
                    "김도영 홈런",
                    settings=settings,
                    embed_query_fn=empty,
                    retrieval_state=state_empty,
                )
            )
            is None
        )
        assert state_empty["error_type"] == "embedding_failed"
        assert state_empty["embedding_error"] == "empty embedding"

    def test_guard_and_rerank_docs_updates_retrieval_quality_and_score_rerank(self):
        import asyncio
        from types import SimpleNamespace
        from app.core.rag_retrieval_stages import (
            guard_and_rerank_docs,
            rerank_docs_by_score,
        )

        settings = SimpleNamespace(
            rag_relevance_guard_enabled=True,
            rag_rerank_enabled=True,
            rag_rerank_candidate_limit=5,
            rag_context_limit=2,
        )
        docs = [
            {"id": 1, "combined_score": 0.4, "similarity": 0.4, "quality_score": 0.5},
            {"id": 2, "combined_score": 0.9, "similarity": 0.8, "quality_score": 0.9},
            {"id": 3, "combined_score": 0.7, "similarity": 0.7, "quality_score": 0.7},
        ]

        class _FakeReranker:
            async def rerank(self, _query, candidates, limit):
                return SimpleNamespace(
                    docs=list(reversed(candidates))[:limit],
                    reranker="fake-reranker",
                    version="v1",
                    degraded=False,
                )

        def fake_guard(items, _constraints):
            return SimpleNamespace(
                kept=items[:2],
                dropped=items[2:],
                reasons=["season_mismatch"],
            )

        state = {}
        result = asyncio.run(
            guard_and_rerank_docs(
                "2025 김도영",
                docs,
                settings=settings,
                final_filters={"season_year": 2025},
                intent="stats",
                is_regulation=False,
                protected_filter_keys_fn=lambda *_a, **_kw: ("season_year",),
                apply_relevance_guard_fn=fake_guard,
                build_reranker_fn=lambda _s: _FakeReranker(),
                retrieval_state=state,
            )
        )
        assert [d["id"] for d in result] == [2, 1]
        assert state["retrieval_quality"] == {
            "relevance_guard_dropped": 1,
            "reranker": "fake-reranker",
            "reranker_version": "v1",
            "reranker_degraded": False,
        }

        score_sorted = rerank_docs_by_score(settings, docs)
        assert [d["id"] for d in score_sorted] == [2, 3]
