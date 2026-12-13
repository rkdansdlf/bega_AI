from __future__ import annotations

import re
from pathlib import Path

import pytest

from app.config import Settings

REPO_ROOT = Path(__file__).resolve().parents[2]


def _compose_default(compose_file: str, key: str) -> str:
    compose_path = REPO_ROOT / compose_file
    if not compose_path.exists():
        pytest.skip(
            f"monorepo compose file is not present in this checkout: {compose_file}"
        )
    content = compose_path.read_text(encoding="utf-8")
    pattern = re.compile(
        rf"^\s*(?:-\s*)?{re.escape(key)}(?:=|:\s*)"
        rf"\$\{{{re.escape(key)}:-([^}}]*)\}}\s*$",
        re.MULTILINE,
    )
    matches = pattern.findall(content)
    assert (
        len(matches) == 1
    ), f"expected one Compose default for {key} in {compose_file}"
    return matches[0]


def _resolve_compose_default(default: str, configured: str | None) -> str:
    # Compose's ${VAR:-default} uses the default for both unset and empty values.
    return default if configured is None or configured == "" else configured


def _oracle_settings(*, worker_enabled: bool) -> Settings:
    return Settings(
        _env_file=None,
        app_env="local",
        rag_profile="local-oracle",
        rag_backend="oracle",
        postgres_db_url="postgresql://user:pass@localhost/ai",
        ai_rag_db_url="oracle+oracledb://rag_user:password@adb_high",
        ingest_worker_enabled=worker_enabled,
    )


@pytest.mark.parametrize("configured", [None, ""], ids=["unset", "empty"])
def test_production_compose_oracle_default_disables_postgresql_ingest_worker(
    configured: str | None,
) -> None:
    backend = _resolve_compose_default(
        _compose_default("docker-compose.prod.yml", "RAG_BACKEND"), None
    )
    worker = _resolve_compose_default(
        _compose_default("docker-compose.prod.yml", "AI_INGEST_WORKER_ENABLED"),
        configured,
    )

    assert backend == "oracle"
    assert worker == "false"
    assert (
        _oracle_settings(worker_enabled=worker.lower() == "true").ingest_worker_enabled
        is False
    )


def test_production_compose_explicitly_enabled_worker_is_rejected_with_oracle_rag() -> (
    None
):
    worker = _resolve_compose_default(
        _compose_default("docker-compose.prod.yml", "AI_INGEST_WORKER_ENABLED"), "true"
    )

    assert worker == "true"
    with pytest.raises(RuntimeError, match="AI_INGEST_WORKER_ENABLED=false"):
        _oracle_settings(worker_enabled=worker.lower() == "true")


def test_local_compose_keeps_postgresql_rag_and_disables_ingest_worker_by_default() -> (
    None
):
    assert _compose_default("docker-compose.local.yml", "RAG_BACKEND") == "postgres"
    assert (
        _compose_default("docker-compose.local.yml", "AI_INGEST_WORKER_ENABLED")
        == "false"
    )


def test_oracle_rag_requires_postgresql_batch_worker_to_be_disabled() -> None:
    with pytest.raises(RuntimeError, match="AI_INGEST_WORKER_ENABLED=false"):
        Settings(
            _env_file=None,
            app_env="local",
            rag_profile="local-oracle",
            rag_backend="oracle",
            postgres_db_url="postgresql://user:pass@localhost/ai",
            ai_rag_db_url="oracle+oracledb://rag_user:password@adb_high",
            ingest_worker_enabled=True,
        )


def test_oracle_rag_can_start_with_manual_ingest_path() -> None:
    settings = Settings(
        _env_file=None,
        app_env="local",
        rag_profile="local-oracle",
        rag_backend="oracle",
        postgres_db_url="postgresql://user:pass@localhost/ai",
        ai_rag_db_url="oracle+oracledb://rag_user:password@adb_high",
        ingest_worker_enabled=False,
    )

    assert settings.rag_db_url.startswith("oracle+oracledb://")
