"""The local test provider must agree across ingestion and query processes."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from app.core.embeddings import _embed_signature
from app.core.rag_storage import resolve_embedding_model


def test_local_embeddings_are_stable_across_python_hash_seeds() -> None:
    code = """\
import asyncio
import json
from types import SimpleNamespace
from app.core.embeddings import _embed_local

vectors = asyncio.run(_embed_local(["same input", "different input"], SimpleNamespace(embed_dim=16)))
print(json.dumps(vectors))
"""
    vectors = []
    for seed in ("1", "2"):
        env = os.environ.copy()
        env.update(
            PYTHONHASHSEED=seed,
            BEGA_SKIP_APP_INIT="1",
            BEGA_EXPLICIT_ENV_ONLY="1",
        )
        output = subprocess.check_output(
            [sys.executable, "-c", code],
            cwd=Path(__file__).resolve().parents[1],
            env=env,
            text=True,
            timeout=20,
        )
        vectors.append(json.loads(output))

    assert vectors[0] == vectors[1]
    assert vectors[0][0] != vectors[0][1]
    assert len(vectors[0][0]) == 16


def test_local_embedding_version_separates_legacy_indexes_and_caches() -> None:
    settings = SimpleNamespace(embed_provider="local", embed_dim=16)
    assert resolve_embedding_model(settings) == "local:sha256-v1"
    assert _embed_signature(settings) == "local:sha256-v1:16"
