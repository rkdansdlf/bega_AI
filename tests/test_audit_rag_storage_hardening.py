from __future__ import annotations

from scripts import audit_rag_storage_hardening as audit


def test_where_clause_supports_source_tables_and_active_only() -> None:
    config = audit.AuditConfig(
        source_tables=["teams", "game_lineups"],
        season_years=[2026, 2025, 2024],
        limit=None,
        scan_limit=None,
        batch_size=100,
        sample_size=5,
        active_only=True,
        quality_min_chars=50,
    )

    where, params = audit._where_clause(config, alias="r")

    assert where == (
        "WHERE r.source_table = ANY(%s) "
        "AND r.season_year = ANY(%s) "
        "AND COALESCE(r.is_active, true) = true"
    )
    assert params == [["teams", "game_lineups"], [2026, 2025, 2024]]


def test_scan_rows_for_sensitive_content_reports_types_without_secret_values() -> None:
    rows = [
        {
            "id": 1,
            "source_table": "markdown_docs",
            "source_row_id": "doc=1",
            "content": "OPENAI_API_KEY=sk-live-secret-value",
            "meta": {},
            "metadata": {},
        },
        {
            "id": 2,
            "source_table": "markdown_docs",
            "source_row_id": "doc=2",
            "content": "네",
            "meta": {},
            "metadata": {},
        },
        {
            "id": 3,
            "source_table": "markdown_docs",
            "source_row_id": "doc=3",
            "content": "KBO 규정 설명과 경기 운영 기준을 충분히 담은 검색 가능한 문장입니다.",
            "meta": {"contact": "ops@example.com"},
            "metadata": {},
        },
    ]

    result = audit.scan_rows_for_sensitive_content(
        rows,
        sample_size=5,
        quality_min_chars=10,
    )

    assert result["scanned_rows"] == 3
    assert result["finding_counts"] == {"api_key": 1, "email": 1}
    assert result["sensitive_samples"][0]["finding_types"] == ["api_key"]
    assert "sk-live-secret-value" not in str(result)
    assert result["low_value_samples"][0]["source_row_id"] == "doc=2"


def test_build_recommendations_prioritizes_backfill_sensitive_and_manual_issues() -> (
    None
):
    report = {
        "summary": {
            "missing_topic_key": 4,
            "active_expired": 1,
            "active_future_valid": 1,
        },
        "sensitive_scan": {"finding_counts": {"api_key": 2}},
        "manual_lineup_issues": {"issue_count": 1},
    }

    recommendations = audit.build_recommendations(report)

    # 청크 메타데이터 백필은 크롤러 프로젝트(KBO_playwright)로 이관됐다 (2026-08-17).
    assert any("KBO_playwright" in item for item in recommendations)
    assert any("sensitive_samples" in item for item in recommendations)
    assert any("manual_lineup_issues" in item for item in recommendations)
    assert any("valid_to/expires_at" in item for item in recommendations)
    assert any("future-valid" in item for item in recommendations)


class _FakeCursor:
    def __init__(self, parent: "_FakeConnection") -> None:
        self.parent = parent
        self.last_query = ""

    def execute(self, query: str, params=()) -> None:  # noqa: ANN001
        self.last_query = query
        self.parent.executed.append((query, tuple(params)))

    def fetchone(self):
        return {"issue_count": 2}

    def fetchall(self):
        return [
            {
                "id": 10,
                "source_row_id": "game_id=1|team_code=LG|batting_order=1",
                "player_id": "홍길동",
                "source_type": "kbo_db_table",
                "source_uri": "db:game_lineups:id=10",
                "quality_score": 0.85,
                "notes_source_type": "manual_lineup",
                "confidence": "0.92",
            }
        ]

    def __enter__(self) -> "_FakeCursor":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:  # noqa: ANN001
        return False


class _FakeConnection:
    def __init__(self) -> None:
        self.executed = []

    def cursor(self, row_factory=None):  # noqa: ANN001
        return _FakeCursor(self)


def test_fetch_manual_lineup_issues_reports_count_and_samples() -> None:
    conn = _FakeConnection()
    config = audit.AuditConfig(
        source_tables=[],
        season_years=[],
        limit=None,
        scan_limit=None,
        batch_size=100,
        sample_size=5,
        active_only=False,
        quality_min_chars=50,
    )

    result = audit.fetch_manual_lineup_issues(conn, config)

    assert result["issue_count"] == 2
    assert result["samples"][0]["player_id"] == "홍길동"
    count_sql = conn.executed[0][0]
    sample_sql = conn.executed[1][0]
    assert "source_table = 'game_lineups'" in count_sql
    assert "manual_lineup" in count_sql
    assert "quality_score > 0.70" in sample_sql
