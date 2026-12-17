"""Resolve the revision this AI process was deployed from.

Mirrors KBO_playwright's ``src/utils/build_info.py`` contract so both
services answer deployment-SHA probes the same way:

1. ``BEGA_GIT_SHA`` (or ``GIT_SHA`` / ``KBO_GIT_SHA``) environment variable,
   set by the deployer.
2. ``BUILD_INFO.json`` written into the image at build time.
3. ``unknown`` — never guess: a wrong SHA is worse than none.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

BUILD_SHA_ENVS = ("BEGA_GIT_SHA", "GIT_SHA", "KBO_GIT_SHA")
UNKNOWN_SHA = "unknown"


def _clean(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def get_build_info(
    *,
    build_info_path: Optional[Path] = None,
    project_root: Optional[Path] = None,
) -> Dict[str, str]:
    """Return ``{"git_sha": ..., "source": ...}`` for the running process."""
    root = project_root or Path(__file__).resolve().parents[2]
    for name in BUILD_SHA_ENVS:
        sha = _clean(os.getenv(name))
        if sha:
            return {"git_sha": sha, "source": "env"}
    try:
        payload = json.loads(
            (build_info_path or root / "BUILD_INFO.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        payload = None
    if isinstance(payload, dict):
        sha = _clean(payload.get("git_sha"))
        if sha:
            return {"git_sha": sha, "source": "build_info_file"}
    return {"git_sha": UNKNOWN_SHA, "source": "unknown"}
