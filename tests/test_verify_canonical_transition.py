import asyncio
from contextlib import asynccontextmanager
import inspect
import pytest

from scripts import verify_canonical_transition as guard
from scripts.verify_canonical_transition import (
    LEGACY_CODES,
    evaluate_canonical_window,
    evaluate_outside_regression,
    run_canonical_window_smoke,
    run_outside_window_regression,
)


def test_parallel_matrix_matches_sequential_and_limits_connections(monkeypatch):
    _install_fake_tools(monkeypatch)
    active = 0
    peak = 0

    @asynccontextmanager
    async def connection_factory():
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            await asyncio.sleep(0)
            yield _FakeAsyncConnection()
        finally:
            active -= 1

    async def run():
        kwargs = dict(teams=["SSG", "KT", "LG"], years=[2018, 2019], phase="dual")
        sequential = await guard._run_matrix(
            _FakeAsyncConnection(),
            profile_samples=guard._new_operation_profile(),
            profile_calls=[],
            **kwargs,
        )
        parallel = await guard._run_matrix(
            _FakeAsyncConnection(),
            profile_samples=guard._new_operation_profile(),
            profile_calls=[],
            connection_factory=connection_factory,
            workers=4,
            **kwargs,
        )
        assert list(parallel.items()) == list(sequential.items())

    asyncio.run(run())
    assert 1 < peak <= 4
    assert active == 0


def test_parallel_report_reuses_connections_across_phases(monkeypatch):
    _install_fake_tools(monkeypatch)
    opened = 0
    closed = 0

    @asynccontextmanager
    async def connection_factory():
        nonlocal opened, closed
        opened += 1
        try:
            yield _FakeAsyncConnection()
        finally:
            closed += 1

    result = asyncio.run(
        run_outside_window_regression(
            _FakeAsyncConnection(),
            teams=["SSG", "KT"],
            years=[2019, 2020],
            window_start=2021,
            window_end=2025,
            outside_mode="dual",
            connection_factory=connection_factory,
            workers=4,
        )
    )
    assert result["total_cases"] == 12
    assert result["error_diff_count"] == 0
    assert opened == closed == 3


def test_parallel_matrix_preserves_error_order_and_counts(monkeypatch):
    class DatabaseTool:
        mapping_dependency_degraded = False

        def __init__(self, _conn):
            pass

        async def _ensure_team_mappings_loaded(self):
            pass

        async def get_team_summary(self, team, _year):
            await asyncio.sleep(0.002 if team == "SSG" else 0)
            return {
                "found": team != "SSG",
                "error": "query_failed" if team == "SSG" else None,
            }

        async def get_team_advanced_metrics(self, _team, _year):
            await asyncio.sleep(0)
            return {"found": True, "error": None}

    class GameTool:
        def __init__(self, _conn):
            pass

        async def get_team_last_game_date(self, _team, _year, _kind):
            await asyncio.sleep(0)
            return {"found": True, "error": None}

    @asynccontextmanager
    async def factory():
        yield _FakeAsyncConnection()

    monkeypatch.setattr(guard, "DatabaseQueryTool", DatabaseTool)
    monkeypatch.setattr(guard, "GameQueryTool", GameTool)

    async def run():
        options = dict(
            teams=["SSG", "KT", "LG"],
            years=[2019],
            window_start=2021,
            window_end=2025,
            outside_mode="dual",
        )
        serial = await run_outside_window_regression(_FakeAsyncConnection(), **options)
        parallel = await run_outside_window_regression(
            _FakeAsyncConnection(), **options, connection_factory=factory, workers=4
        )
        for field in (
            "dual_found_total",
            "canonical_found_total",
            "dual_error_total",
            "canonical_error_total",
            "error_diff_count",
            "error_diff_samples",
            "additional_miss_count",
            "additional_miss_samples",
        ):
            assert serial[field] == parallel[field]
        assert parallel["dual_error_total"] == parallel["canonical_error_total"] == 1

    asyncio.run(run())


def test_parallel_matrix_preloads_team_mapping_before_workers(monkeypatch):
    ready = False
    constructed_before_ready = 0

    class DatabaseTool:
        mapping_dependency_degraded = False

        def __init__(self, _conn):
            nonlocal constructed_before_ready
            if not ready:
                constructed_before_ready += 1

        async def _ensure_team_mappings_loaded(self):
            nonlocal ready
            await asyncio.sleep(0)
            ready = True

        async def get_team_summary(self, *_args):
            return {"found": True}

        async def get_team_advanced_metrics(self, *_args):
            return {"found": True}

    class GameTool:
        def __init__(self, _conn):
            pass

        async def get_team_last_game_date(self, *_args):
            return {"found": True}

    @asynccontextmanager
    async def factory():
        yield _FakeAsyncConnection()

    monkeypatch.setattr(guard, "DatabaseQueryTool", DatabaseTool)
    monkeypatch.setattr(guard, "GameQueryTool", GameTool)
    asyncio.run(
        guard._run_matrix(
            _FakeAsyncConnection(),
            teams=["SSG", "KT", "LG"],
            years=[2020],
            profile_samples=guard._new_operation_profile(),
            profile_calls=[],
            phase="dual",
            workers=4,
            connection_factory=factory,
        )
    )
    assert ready
    assert constructed_before_ready == 1


def test_parallel_matrix_keeps_mapping_retries_after_degraded_preload(monkeypatch):
    class DatabaseTool:
        mapping_dependency_degraded = True

        def __init__(self, _conn):
            self._mapping_load_pending = True

        async def _ensure_team_mappings_loaded(self):
            self._mapping_load_pending = False

        async def get_team_summary(self, *_args):
            return {"found": self._mapping_load_pending}

        async def get_team_advanced_metrics(self, *_args):
            return {"found": True}

    class GameTool:
        def __init__(self, _conn):
            self._mapping_load_pending = True

        async def get_team_last_game_date(self, *_args):
            return {"found": self._mapping_load_pending}

    @asynccontextmanager
    async def factory():
        yield _FakeAsyncConnection()

    monkeypatch.setattr(guard, "DatabaseQueryTool", DatabaseTool)
    monkeypatch.setattr(guard, "GameQueryTool", GameTool)
    rows = asyncio.run(
        guard._run_matrix(
            _FakeAsyncConnection(),
            teams=["SSG", "KT"],
            years=[2020],
            profile_samples=guard._new_operation_profile(),
            profile_calls=[],
            phase="dual",
            workers=2,
            connection_factory=factory,
        )
    )
    assert all(row["found"] for (_, _, op), row in rows.items() if op == "last_game")


@pytest.mark.parametrize("workers", ["0", "5", "9"])
def test_matrix_workers_rejects_out_of_bounds(workers):
    with pytest.raises(SystemExit):
        guard.build_parser().parse_args(["--matrix-workers", workers])


def test_matrix_workers_accepts_valid_range_and_defaults_to_four():
    assert guard.build_parser().parse_args([]).matrix_workers == 4
    for workers in (1, 2, 3, 4):
        assert (
            guard.build_parser()
            .parse_args(["--matrix-workers", str(workers)])
            .matrix_workers
            == workers
        )


def test_canonical_guard_nightly_uses_lightweight_requirements_guard():
    import ast
    from pathlib import Path
    import sys

    project_root = Path(__file__).resolve().parents[1]
    guard_req_path = project_root / "requirements-guard.txt"
    full_req_path = project_root / "requirements.txt"
    workflow_path = (
        project_root / ".github" / "workflows" / "canonical-guard-nightly.yml"
    )

    assert guard_req_path.is_file()
    assert (
        "!/requirements-guard.txt"
        in (project_root / ".gitignore").read_text(encoding="utf-8").splitlines()
    )
    guard_lines = [
        line.strip()
        for line in guard_req_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    full_lines = {
        line.strip()
        for line in full_req_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    assert guard_lines
    for line in guard_lines:
        assert "torch" not in line.lower()
        assert "sentence-transformers" not in line.lower()
        assert line in full_lines

    workflow_text = workflow_path.read_text(encoding="utf-8")
    assert "cache-dependency-path: requirements-guard.txt" in workflow_text
    assert "pip install -r requirements-guard.txt" in workflow_text
    assert "pip install -r requirements.txt" not in workflow_text

    allowed_third_party = {"pydantic", "pydantic_settings", "psycopg", "oracledb"}
    stdlib = sys.stdlib_module_names
    for rel_path in (
        "scripts/verify_canonical_transition.py",
        "scripts/summarize_canonical_guard_profile.py",
    ):
        tree = ast.parse((project_root / rel_path).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module.split(".")[0]]
            for top in names:
                if top in stdlib or top in {"app", "scripts", "__future__"}:
                    continue
                assert (
                    top in allowed_third_party
                ), f"Unexpected import {top} in {rel_path}"


def test_extra_matrix_connection_is_read_only_and_closed(monkeypatch):
    events = []

    class Connection:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            events.append("closed")

        async def execute(self, query):
            events.append(query)

    async def connect(*_args, **_kwargs):
        return Connection()

    monkeypatch.setattr(guard.psycopg.AsyncConnection, "connect", connect)

    async def run():
        async with guard._read_only_matrix_connection("unused"):
            events.append("used")

    asyncio.run(run())
    assert events == ["SET default_transaction_read_only = on", "used", "closed"]


class _FakeAsyncCursor:
    def __init__(self, rows=None):
        self._rows = list(rows or [])
        self._index = 0
        self.executed = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        return False

    async def execute(self, query, params=None):
        self.executed.append((query, params))

    async def fetchone(self):
        if self._index >= len(self._rows):
            return (0,)
        row = self._rows[self._index]
        self._index += 1
        return row


class _FakeAsyncConnection:
    def __init__(self, rows=None):
        self.rows = list(rows or [])
        self.cursors = []

    def cursor(self):
        cursor = _FakeAsyncCursor(self.rows)
        self.cursors.append(cursor)
        return cursor


class _FakeDatabaseQueryTool:
    calls = []
    mapping_dependency_degraded = False

    def __init__(self, conn):
        self.conn = conn

    async def _ensure_team_mappings_loaded(self):
        pass

    async def get_team_summary(self, team, year):
        type(self).calls.append(("summary", team, year))
        return {"found": True, "error": None}

    async def get_team_advanced_metrics(self, team, year):
        type(self).calls.append(("advanced", team, year))
        return {"found": True, "error": None}


class _FakeGameQueryTool:
    calls = []

    def __init__(self, conn):
        self.conn = conn

    async def get_team_last_game_date(self, team, year, league_type):
        type(self).calls.append(("last_game", team, year, league_type))
        return {"found": True, "error": None}


def _install_fake_tools(monkeypatch):
    _FakeDatabaseQueryTool.calls = []
    _FakeGameQueryTool.calls = []
    monkeypatch.setattr(guard, "DatabaseQueryTool", _FakeDatabaseQueryTool)
    monkeypatch.setattr(guard, "GameQueryTool", _FakeGameQueryTool)
    monkeypatch.setattr(guard, "clear_coach_cache", lambda: None)


def _contains_coroutine(value):
    if inspect.iscoroutine(value):
        return True
    if isinstance(value, dict):
        return any(_contains_coroutine(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_coroutine(item) for item in value)
    return False


def test_report_connection_is_read_only_before_queries(monkeypatch, capsys):
    calls = []

    class Connection:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def execute(self, query):
            calls.append(query)

    async def connect(*_args, **_kwargs):
        return Connection()

    async def report(*_args, **_kwargs):
        calls.append("report")
        return {"total_cases": 0}

    monkeypatch.setattr(guard.psycopg.AsyncConnection, "connect", connect)
    monkeypatch.setattr(
        guard, "_resolve_database_url", lambda: "postgresql://localhost/test"
    )
    monkeypatch.setattr(guard, "run_outside_window_regression", report)
    args = guard.build_parser().parse_args(["--mode", "outside_regression"])
    assert asyncio.run(guard._async_main(args)) == 0
    assert calls == ["SET default_transaction_read_only = on", "report"]
    capsys.readouterr()


def test_report_aborts_if_read_only_setup_fails(monkeypatch, capsys):
    class Connection:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def execute(self, _query):
            raise RuntimeError("read-only setup failed")

    async def connect(*_args, **_kwargs):
        return Connection()

    async def report(*_args, **_kwargs):
        raise AssertionError("report must not run")

    monkeypatch.setattr(guard.psycopg.AsyncConnection, "connect", connect)
    monkeypatch.setattr(
        guard, "_resolve_database_url", lambda: "postgresql://localhost/test"
    )
    monkeypatch.setattr(guard, "run_outside_window_regression", report)
    args = guard.build_parser().parse_args(["--mode", "outside_regression"])
    assert asyncio.run(guard._async_main(args)) == 1
    output = capsys.readouterr().out
    assert "RuntimeError" in output
    assert "read-only setup failed" not in output


def test_report_diagnostics_do_not_expose_connection_secrets():
    assert (
        guard._dsn_host("postgresql://user:secret@db.example:5432/app") == "db.example"
    )
    assert (
        guard._dsn_host("host=db.example user=user password=secret@value")
        == "db.example"
    )
    assert guard._dsn_host("invalid secret@value") is None
    report = {
        "failures": [{"error": "password=secret", "found": False}],
        "dual_error": "postgresql://user:secret@host/db",
        "fatal_error": "RuntimeError",
    }
    sanitized = guard._sanitize_report_errors(report)
    assert "secret" not in str(sanitized)
    assert sanitized["failures"][0]["found"] is False


def test_operation_query_profile_counts_success_and_failure_without_sql():
    async def run():
        samples = guard._new_operation_profile()

        async def success():
            return 1

        async def failure():
            raise ValueError("sensitive query text")

        async def operation():
            await guard._profile_query(success())
            try:
                await guard._profile_query(failure())
            except ValueError:
                pass
            return "ok"

        assert (
            await guard._await_profiled(
                samples, "team_summary", operation(), context="test"
            )
            == "ok"
        )
        await guard._profile_query(success())
        return guard._summarize_operation_profile(samples)

    profile = asyncio.run(run())
    stats = profile["db_queries"]["team_summary"]
    assert stats["count"] == 2
    assert stats["failed"] == 1
    assert stats["seconds"] >= 0
    assert "sensitive" not in str(profile)


def test_legacy_residual_domain_matches_backend_guard():
    assert set(LEGACY_CODES) == {
        "SK",
        "OB",
        "HT",
        "WO",
        "DO",
        "KI",
        "KW",
        "NX",
        "SL",
        "BE",
        "MBC",
        "LOT",
    }


def test_evaluate_canonical_window_passes_when_all_green():
    output = {
        "canonical_window": {
            "totals": {"cases": 50, "all_ok": 50},
            "legacy_residuals": {"game": 0, "player_season_batting": 0},
            "runtime_seconds": 6.2,
        }
    }
    evaluation = evaluate_canonical_window(
        output,
        strict_canonical_window=True,
        strict_legacy_residual=True,
    )
    assert evaluation["passed"] is True
    assert evaluation["failed_required_checks"] == []
    assert evaluation["legacy_residual_total"] == 0


def test_evaluate_canonical_window_fails_when_matrix_has_miss():
    output = {
        "canonical_window": {
            "totals": {"cases": 50, "all_ok": 49},
            "legacy_residuals": {"game": 0},
            "runtime_seconds": 7.0,
        }
    }
    evaluation = evaluate_canonical_window(
        output,
        strict_canonical_window=True,
        strict_legacy_residual=True,
    )
    assert evaluation["passed"] is False
    assert "canonical_window_all_cases_ok" in evaluation["failed_required_checks"]


def test_evaluate_canonical_window_honors_non_strict_legacy():
    output = {
        "canonical_window": {
            "totals": {"cases": 10, "all_ok": 10},
            "legacy_residuals": {"game": 12},
            "runtime_seconds": 1.0,
        }
    }
    evaluation = evaluate_canonical_window(
        output,
        strict_canonical_window=True,
        strict_legacy_residual=False,
    )
    assert evaluation["passed"] is True
    assert "legacy_residual_total_zero" in evaluation["failed_optional_checks"]


def test_evaluate_outside_regression_default_report_only():
    output = {
        "outside_regression": {
            "total_cases": 360,
            "additional_miss_count": 3,
            "error_diff_count": 1,
            "runtime_seconds": 4.0,
        }
    }
    evaluation = evaluate_outside_regression(
        output,
        strict_outside_regression=False,
    )
    assert evaluation["passed"] is True
    assert evaluation["failed_required_checks"] == []
    assert "outside_additional_miss_zero" in evaluation["failed_optional_checks"]


def test_evaluate_outside_regression_strict_mode_fails():
    output = {
        "outside_regression": {
            "total_cases": 360,
            "additional_miss_count": 1,
            "error_diff_count": 0,
            "runtime_seconds": 4.0,
        }
    }
    evaluation = evaluate_outside_regression(
        output,
        strict_outside_regression=True,
    )
    assert evaluation["passed"] is False
    assert "outside_additional_miss_zero" in evaluation["failed_required_checks"]


def test_run_canonical_window_smoke_awaits_db_tools_and_populates_totals(monkeypatch):
    _install_fake_tools(monkeypatch)
    conn = _FakeAsyncConnection(rows=[(0,)] * 7)

    result = asyncio.run(
        run_canonical_window_smoke(
            conn,
            teams=["SSG"],
            years=[2024],
            window_start=2021,
            window_end=2025,
            outside_mode="dual",
        )
    )

    assert result["totals"] == {
        "cases": 1,
        "summary_ok": 1,
        "advanced_ok": 1,
        "last_game_ok": 1,
        "all_ok": 1,
    }
    assert set(result["legacy_residuals"]) == {
        "game",
        "player_season_batting",
        "player_season_pitching",
        "game_lineups",
        "game_batting_stats",
        "game_pitching_stats",
        "team_daily_roster",
    }
    assert sum(result["legacy_residuals"].values()) == 0
    assert _FakeDatabaseQueryTool.calls == [
        ("summary", "SSG", 2024),
        ("advanced", "SSG", 2024),
    ]
    assert _FakeGameQueryTool.calls == [
        ("last_game", "SSG", 2024, "regular_season"),
    ]
    assert len(conn.cursors) == 1
    assert len(conn.cursors[0].executed) == 7
    assert result["profile"]["operation_count"] == 3
    assert not _contains_coroutine(result)


def test_run_outside_window_regression_awaits_dual_and_canonical_matrices(
    monkeypatch,
    capsys,
):
    _install_fake_tools(monkeypatch)

    result = asyncio.run(
        run_outside_window_regression(
            _FakeAsyncConnection(),
            teams=["SSG"],
            years=[2019],
            window_start=2021,
            window_end=2025,
            outside_mode="dual",
        )
    )

    assert result["total_cases"] == 3
    assert result["dual_found_total"] == 3
    assert result["canonical_found_total"] == 3
    assert result["additional_miss_count"] == 0
    assert result["additional_hit_count"] == 0
    assert result["error_diff_count"] == 0
    assert result["profile"]["dual"]["operation_count"] == 3
    assert result["profile"]["canonical_only"]["operation_count"] == 3
    progress_lines = capsys.readouterr().out.splitlines()
    assert (
        len([line for line in progress_lines if line.startswith("[profile] start ")])
        == 6
    )
    assert (
        len([line for line in progress_lines if line.startswith("[profile] ok ")]) == 6
    )
    assert any(
        line.startswith(
            "[profile] start operation=team_summary phase=dual year=2019 team=SSG"
        )
        for line in progress_lines
    )
    assert any(
        line.startswith(
            "[profile] ok operation=team_last_game_date phase=canonical_only year=2019 team=SSG seconds="
        )
        for line in progress_lines
    )
    for phase in ("dual", "canonical_only"):
        operations = result["profile"][phase]["operations"]
        assert operations["team_summary"]["count"] == 1
        assert operations["team_advanced_metrics"]["count"] == 1
        assert operations["team_last_game_date"]["count"] == 1
        assert (
            operations["team_summary"]["p95_seconds"]
            >= operations["team_summary"]["p50_seconds"]
        )
        slowest = result["profile"][phase]["slowest_calls"]
        assert len(slowest) == 3
        assert {call["operation"] for call in slowest} == set(guard.PROFILE_OPERATIONS)
        assert all(
            f"phase={phase} year=2019 team=SSG" == call["context"] for call in slowest
        )
    summary = guard._build_step_summary(
        {
            "outside_regression": result,
            "evaluation": {
                "outside_regression": {
                    "total_cases": result["total_cases"],
                    "additional_miss_count": 0,
                    "error_diff_count": 0,
                    "runtime_seconds": result["runtime_seconds"],
                    "strict_outside_regression": False,
                    "passed": True,
                }
            },
        }
    )
    assert any("Outside Regression Operation Profile" in line for line in summary)
    assert any("p95 seconds" in line for line in summary)
    assert any("Slowest Outside Regression Calls" in line for line in summary)
    assert _FakeDatabaseQueryTool.calls == [
        ("summary", "SSG", 2019),
        ("advanced", "SSG", 2019),
        ("summary", "SSG", 2019),
        ("advanced", "SSG", 2019),
    ]
    assert _FakeGameQueryTool.calls == [
        ("last_game", "SSG", 2019, "regular_season"),
        ("last_game", "SSG", 2019, "regular_season"),
    ]
    assert not _contains_coroutine(result)


def test_summarize_operation_profile_reports_nearest_rank_percentiles_and_empty_samples():
    samples = guard._new_operation_profile()
    samples["team_summary"].extend((0.4, 0.1, 0.3, 0.2))

    profile = guard._summarize_operation_profile(samples)

    assert profile["operation_count"] == 4
    assert profile["operation_seconds_total"] == 1.0
    assert profile["operations"]["team_summary"] == {
        "count": 4,
        "total_seconds": 1.0,
        "p50_seconds": 0.2,
        "p95_seconds": 0.4,
        "max_seconds": 0.4,
    }
    assert profile["operations"]["team_advanced_metrics"] == {
        "count": 0,
        "total_seconds": 0.0,
        "p50_seconds": 0.0,
        "p95_seconds": 0.0,
        "max_seconds": 0.0,
    }

    empty_profile = guard._summarize_operation_profile(guard._new_operation_profile())

    assert empty_profile["operation_count"] == 0
    assert empty_profile["operation_seconds_total"] == 0.0
    assert all(
        operation
        == {
            "count": 0,
            "total_seconds": 0.0,
            "p50_seconds": 0.0,
            "p95_seconds": 0.0,
            "max_seconds": 0.0,
        }
        for operation in empty_profile["operations"].values()
    )


def test_outside_report_counts_errors_shared_by_both_phases(monkeypatch):
    _install_fake_tools(monkeypatch)

    async def failed_summary(self, team, year):
        return {"found": False, "error": "query failed"}

    monkeypatch.setattr(_FakeDatabaseQueryTool, "get_team_summary", failed_summary)
    result = asyncio.run(
        run_outside_window_regression(
            _FakeAsyncConnection(),
            teams=["SSG"],
            years=[2019],
            window_start=2021,
            window_end=2025,
            outside_mode="dual",
        )
    )
    assert result["error_diff_count"] == 0
    assert result["dual_error_total"] == 1
    assert result["canonical_error_total"] == 1
    summary = guard._build_step_summary(
        {
            "outside_regression": result,
            "evaluation": {"outside_regression": {"passed": True}},
        }
    )
    assert "| dual_query_errors | 1 |" in summary
    assert "| canonical_query_errors | 1 |" in summary


def test_old_outside_report_does_not_claim_zero_query_errors():
    summary = guard._build_step_summary({"outside_regression": {}})
    assert "| dual_query_errors | unknown |" in summary
    assert "| canonical_query_errors | unknown |" in summary


def test_slowest_profile_calls_are_bounded_and_sorted():
    calls = [
        {"operation": "team_summary", "context": f"case={index}", "seconds": index / 10}
        for index in range(15)
    ]
    profile = guard._summarize_operation_profile(
        guard._new_operation_profile(), calls=calls
    )
    assert len(profile["slowest_calls"]) == 10
    assert [call["seconds"] for call in profile["slowest_calls"]] == [
        index / 10 for index in range(14, 4, -1)
    ]
