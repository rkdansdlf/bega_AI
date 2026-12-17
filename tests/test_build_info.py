"""Deployment revision resolution for the health endpoint (⑥ build label)."""

from pathlib import Path

from app.core.build_info import get_build_info


def test_env_sha_wins(monkeypatch):
    monkeypatch.setenv("BEGA_GIT_SHA", "abc123")
    monkeypatch.delenv("GIT_SHA", raising=False)
    assert get_build_info(project_root=Path("/nonexistent")) == {
        "git_sha": "abc123",
        "source": "env",
    }


def test_build_info_file_fallback(tmp_path, monkeypatch):
    monkeypatch.delenv("BEGA_GIT_SHA", raising=False)
    monkeypatch.delenv("GIT_SHA", raising=False)
    monkeypatch.delenv("KBO_GIT_SHA", raising=False)
    (tmp_path / "BUILD_INFO.json").write_text(
        '{"git_sha": "file789"}', encoding="utf-8"
    )
    assert get_build_info(project_root=tmp_path) == {
        "git_sha": "file789",
        "source": "build_info_file",
    }


def test_unknown_when_unresolvable(tmp_path, monkeypatch):
    monkeypatch.delenv("BEGA_GIT_SHA", raising=False)
    monkeypatch.delenv("GIT_SHA", raising=False)
    monkeypatch.delenv("KBO_GIT_SHA", raising=False)
    assert get_build_info(project_root=tmp_path) == {
        "git_sha": "unknown",
        "source": "unknown",
    }
