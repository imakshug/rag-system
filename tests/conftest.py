"""Shared test fixtures."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from rag.config import get_settings

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SETTING_ENV_VARS = [
    "OPENROUTER_API_KEY",
    "OPENROUTER_MODEL",
    "MODEL",
    "REQUEST_TIMEOUT_SECONDS",
    "DATA_DIR",
    "INDEX_DIR",
    "INDEX_RELEASE_URL",
    "EMBEDDING_MODEL",
    "EMBEDDING_MODEL_REVISION",
    "EMBEDDING_BATCH_SIZE",
    "RERANKER_MODEL",
    "RERANKER_MODEL_REVISION",
    "RRF_K",
    "SEARCH_MODE",
    "SEARCH_RERANK",
    "CHECK_CLAIMS",
    "CHUNK_SIZE",
    "CHUNK_OVERLAP",
    "EXCLUDE_PATTERNS",
    "MAX_FILES",
    "MAX_FILE_BYTES",
    "ALLOWED_ORIGINS",
    "DATABASE_URL",
    "TEST_DATABASE_URL",
]


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """Keep the developer's real environment and `.env` out of every test."""
    for name in SETTING_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
