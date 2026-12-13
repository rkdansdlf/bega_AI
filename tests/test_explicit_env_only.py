"""BEGA_EXPLICIT_ENV_ONLY=true 일 때 어떤 모듈도 .env 를 프로세스 환경에 주입하지 않는다."""

import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from app.config import explicit_env_only_enabled, get_settings
from scripts.batch_coach_matchup_cache import (
    _preload_workspace_env,
    resolve_default_internal_api_key,
)
from scripts.coach_grounding_audit import (
    _preload_workspace_env as _preload_coach_grounding_env,
    resolve_default_internal_api_key as resolve_coach_grounding_api_key,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

# chat_stream 을 import 하면서 dotenv.load_dotenv 호출 여부를 관찰한다.
_PROBE = textwrap.dedent("""
    import dotenv

    calls = []
    dotenv.load_dotenv = lambda *a, **k: calls.append((a, k)) or True

    import app.routers.chat_stream  # noqa: F401

    print("LOAD_DOTENV_CALLS=%d" % len(calls))
    """)


def _probe(explicit_env_only: str | None) -> int:
    env = {k: v for k, v in os.environ.items() if k != "BEGA_EXPLICIT_ENV_ONLY"}
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["EMBED_PROVIDER"] = "local"
    env["POSTGRES_DB_URL"] = "postgresql://explicit:pw@localhost:5432/explicit"
    if explicit_env_only is not None:
        env["BEGA_EXPLICIT_ENV_ONLY"] = explicit_env_only
    result = subprocess.run(
        [sys.executable, "-c", _PROBE],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    line = next(
        line
        for line in result.stdout.splitlines()
        if line.startswith("LOAD_DOTENV_CALLS=")
    )
    return int(line.split("=", 1)[1])


@pytest.mark.parametrize("value", ["1", "true", "TRUE", " yes ", "on"])
def test_explicit_env_only_enabled_truthy(monkeypatch, value):
    monkeypatch.setenv("BEGA_EXPLICIT_ENV_ONLY", value)
    assert explicit_env_only_enabled() is True


@pytest.mark.parametrize("value", [None, "", "0", "false", "off"])
def test_explicit_env_only_enabled_falsy(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("BEGA_EXPLICIT_ENV_ONLY", raising=False)
    else:
        monkeypatch.setenv("BEGA_EXPLICIT_ENV_ONLY", value)
    assert explicit_env_only_enabled() is False


def test_chat_stream_import_skips_load_dotenv_when_explicit_env_only():
    assert _probe("true") == 0


def test_chat_stream_import_still_loads_dotenv_by_default():
    assert _probe(None) == 1


def test_explicit_postgres_url_wins_when_env_file_is_not_read(monkeypatch, tmp_path):
    (tmp_path / ".env").write_text(
        "OCI_DB_URL=postgresql://leaked:pw@remote:5432/leaked\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OCI_DB_URL", raising=False)
    monkeypatch.setenv("BEGA_EXPLICIT_ENV_ONLY", "true")
    monkeypatch.setenv(
        "POSTGRES_DB_URL", "postgresql://explicit:pw@localhost:5432/explicit"
    )
    get_settings.cache_clear()
    try:
        assert (
            get_settings().database_url
            == "postgresql://explicit:pw@localhost:5432/explicit"
        )
    finally:
        get_settings.cache_clear()


@pytest.mark.parametrize(
    "preload_env,resolve_api_key",
    [
        (_preload_workspace_env, resolve_default_internal_api_key),
        (_preload_coach_grounding_env, resolve_coach_grounding_api_key),
    ],
    ids=["batch-cache", "coach-grounding-audit"],
)
def test_batch_clis_respect_explicit_env_only_for_env_files(
    monkeypatch,
    tmp_path,
    preload_env,
    resolve_api_key,
):
    (tmp_path / ".env.prod").write_text(
        "AI_INTERNAL_TOKEN=file-token\nIMPORT_ENV_LEAK_SENTINEL=present\n"
    )
    monkeypatch.setenv("BEGA_EXPLICIT_ENV_ONLY", "true")
    monkeypatch.delenv("AI_INTERNAL_TOKEN", raising=False)
    monkeypatch.delenv("IMPORT_ENV_LEAK_SENTINEL", raising=False)

    preload_env(tmp_path)

    assert "IMPORT_ENV_LEAK_SENTINEL" not in os.environ
    assert resolve_api_key(tmp_path) == ""

    monkeypatch.setenv("AI_INTERNAL_TOKEN", "process-token")
    assert resolve_api_key(tmp_path) == "process-token"


@pytest.mark.parametrize(
    "preload_env,resolve_api_key",
    [
        (_preload_workspace_env, resolve_default_internal_api_key),
        (_preload_coach_grounding_env, resolve_coach_grounding_api_key),
    ],
    ids=["batch-cache", "coach-grounding-audit"],
)
def test_batch_clis_keep_env_file_fallback_when_explicit_only_is_disabled(
    monkeypatch,
    tmp_path,
    preload_env,
    resolve_api_key,
):
    (tmp_path / ".env.prod").write_text(
        "AI_INTERNAL_TOKEN=file-token\nIMPORT_ENV_LEAK_SENTINEL=present\n"
    )
    monkeypatch.delenv("BEGA_EXPLICIT_ENV_ONLY", raising=False)
    monkeypatch.delenv("AI_INTERNAL_TOKEN", raising=False)
    monkeypatch.delenv("IMPORT_ENV_LEAK_SENTINEL", raising=False)

    preload_env(tmp_path)

    assert os.environ["IMPORT_ENV_LEAK_SENTINEL"] == "present"
    assert resolve_api_key(tmp_path) == "file-token"


def test_coach_backfill_token_fallback_respects_explicit_env_only(
    monkeypatch,
    tmp_path,
):
    from scripts import coach_backfill_audit

    (tmp_path / ".env").write_text("AI_INTERNAL_TOKEN=file-token\n")
    monkeypatch.setattr(coach_backfill_audit, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("BEGA_EXPLICIT_ENV_ONLY", "true")
    monkeypatch.delenv("AI_INTERNAL_TOKEN", raising=False)

    assert coach_backfill_audit.resolve_default_internal_api_key() == ""

    monkeypatch.setenv("AI_INTERNAL_TOKEN", "process-token")
    assert coach_backfill_audit.resolve_default_internal_api_key() == "process-token"

    monkeypatch.delenv("BEGA_EXPLICIT_ENV_ONLY")
    monkeypatch.delenv("AI_INTERNAL_TOKEN")
    assert coach_backfill_audit.resolve_default_internal_api_key() == "file-token"


def test_importing_coach_backfill_audit_does_not_mutate_app_init_environment():
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(REPO_ROOT),
    }
    probe = (
        "import os; "
        "import scripts.coach_backfill_audit; "
        "print(os.environ.get('BEGA_SKIP_APP_INIT', '<unset>'))"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip() == "<unset>"


def test_benchmark_search_uses_explicit_env_only_settings(monkeypatch, tmp_path):
    leaked_url = "postgresql://env-file@example.invalid/private"
    (tmp_path / ".env").write_text(f"OCI_DB_URL={leaked_url}\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BEGA_EXPLICIT_ENV_ONLY", "true")
    monkeypatch.delenv("OCI_DB_URL", raising=False)
    monkeypatch.delenv("POSTGRES_DB_URL", raising=False)
    monkeypatch.setattr(sys, "argv", ["benchmark_search.py"])
    get_settings.cache_clear()

    try:
        from app.core import embeddings
        from scripts import benchmark_search

        observed: dict[str, object] = {}

        def capture_settings(queries, settings):
            observed["oci_db_url"] = settings.oci_db_url
            return []

        monkeypatch.setattr(embeddings, "embed_texts", capture_settings)
        benchmark_search.main()

        assert "oci_db_url" in observed
        assert observed["oci_db_url"] is None
    finally:
        get_settings.cache_clear()


@pytest.mark.parametrize("entrypoint", ["sync", "audit"], ids=["sync", "drift-audit"])
def test_rag_cli_env_file_fallback_is_rejected_in_explicit_env_only_mode(
    monkeypatch,
    tmp_path,
    entrypoint,
):
    from types import SimpleNamespace

    env_file = tmp_path / "source.env"
    env_file.write_text("OCI_DB_URL=postgresql://env-file@example.invalid/private\n")
    monkeypatch.setenv("BEGA_EXPLICIT_ENV_ONLY", "true")
    args = SimpleNamespace(
        source_db_url="",
        dest_db_url="",
        source_env_file=str(env_file),
        dest_env_file=str(env_file),
        allow_same_db=False,
    )

    if entrypoint == "sync":
        from scripts.sync_rag_chunks import resolve_db_urls
    else:
        from scripts.audit_rag_chunk_source_drift import resolve_db_urls

    with pytest.raises(RuntimeError, match="BEGA_EXPLICIT_ENV_ONLY"):
        resolve_db_urls(args)


def test_rag_sync_accepts_explicit_cli_urls_in_explicit_env_only_mode(monkeypatch):
    from types import SimpleNamespace

    from scripts.sync_rag_chunks import resolve_db_urls

    monkeypatch.setenv("BEGA_EXPLICIT_ENV_ONLY", "true")
    args = SimpleNamespace(
        source_db_url="postgresql://source@example.invalid/db",
        dest_db_url="postgresql://dest@example.invalid/db",
        source_env_file=".env",
        dest_env_file="",
        allow_same_db=False,
    )

    assert resolve_db_urls(args) == (
        args.source_db_url,
        args.dest_db_url,
    )


_LOAD_DOTENV_CALL = re.compile(r"^(?P<indent>\s*)(?:\w+\.)?load_dotenv\(", re.MULTILINE)


def _unguarded_load_dotenv_calls() -> list[str]:
    """app/ 과 scripts/ 에서 explicit_env_only_enabled() 가드 없는 load_dotenv( 호출을 찾는다.

    가드는 같은 함수/모듈 안에서 `explicit_env_only_enabled()` 를 호출한 뒤(= 호출보다
    위쪽 어딘가) load_dotenv 를 부르는 형태만 인정한다.
    """
    offenders: list[str] = []
    for base in ("app", "scripts"):
        for path in sorted((REPO_ROOT / base).rglob("*.py")):
            source = path.read_text(encoding="utf-8")
            for match in _LOAD_DOTENV_CALL.finditer(source):
                preceding = source[: match.start()]
                if "explicit_env_only_enabled()" not in preceding:
                    line = preceding.count("\n") + 1
                    offenders.append(f"{path.relative_to(REPO_ROOT)}:{line}")
    return offenders


def test_every_load_dotenv_call_follows_explicit_env_only_flag():
    assert _unguarded_load_dotenv_calls() == []
