"""PostgresStore against a real database. Runs only when TEST_DATABASE_URL is set.

Each run works in its own new schema, dropped afterwards, so it never touches the
app's tables. Read at import time: the autouse fixture clears the variable per test.
"""

import os
import secrets
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import psycopg
import pytest
from fakes import FakeEmbedder

from rag.document_store import PostgresStore, StoredChunk
from rag.uploads import Uploads

TEST_URL = os.environ.get("TEST_DATABASE_URL", "")
pytestmark = pytest.mark.skipif(not TEST_URL, reason="TEST_DATABASE_URL is not set")

NOW = datetime(2026, 1, 1, tzinfo=UTC)


@pytest.fixture
def url() -> Iterator[str]:
    schema = f"test_{secrets.token_hex(6)}"
    with psycopg.connect(TEST_URL, autocommit=True) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
    separator = "&" if "?" in TEST_URL else "?"
    try:
        yield f"{TEST_URL}{separator}options=-csearch_path%3D{schema}"
    finally:
        with psycopg.connect(TEST_URL, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")


@pytest.fixture
def store(url: str) -> PostgresStore:
    return PostgresStore(url)


def chunks(n: int) -> list[StoredChunk]:
    return [StoredChunk(i, "H", f"text {i}", [1.0, 0.0]) for i in range(n)]


def test_add_open_and_touch(store: PostgresStore) -> None:
    store.add("doc1", "a.md", chunks(3), NOW)
    found = store.open("doc1", NOW + timedelta(days=1), NOW)
    assert found is not None
    assert found.filename == "a.md"
    assert [c.text for c in found.chunks] == ["text 0", "text 1", "text 2"]
    assert found.chunks[0].vector == [1.0, 0.0]
    # Opening moved last_used_at forward, so a cutoff after the upload still finds it.
    assert store.open("doc1", NOW + timedelta(days=2), NOW + timedelta(hours=12)) is not None
    assert store.open("doc1", NOW, NOW + timedelta(days=3)) is None
    assert store.open("missing", NOW, NOW) is None


def test_prune_expires_then_evicts_and_cascades(store: PostgresStore, url: str) -> None:
    store.add("old", "a.md", chunks(1), NOW)
    store.add("mid", "b.md", chunks(1), NOW + timedelta(days=5))
    store.add("new", "c.md", chunks(2), NOW + timedelta(days=6))
    assert store.prune(cutoff=NOW + timedelta(days=1), keep=1) == 2
    assert store.open("new", NOW + timedelta(days=6), NOW) is not None
    assert store.open("mid", NOW + timedelta(days=6), NOW) is None
    assert store.delete("new") is True
    assert store.delete("new") is False
    with psycopg.connect(url) as conn:
        assert conn.execute("SELECT count(*) FROM chunks").fetchone() == (0,)
    assert store.prune(NOW, 10) == 0


def test_upload_round_trip(store: PostgresStore) -> None:
    uploads = Uploads(store, FakeEmbedder(), 1200, 0)
    result = uploads.add("notes.md", b"# Notes\n\nThe launch code is in the blue folder.")
    hits = uploads.searcher(result.document_id).search("blue folder", k=3, mode="hybrid")
    assert hits[0].chunk.source == "notes.md"
    assert "blue folder" in hits[0].chunk.text
