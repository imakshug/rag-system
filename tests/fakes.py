"""Test doubles shared by several test modules."""

import hashlib
import math
import time
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from fastapi.testclient import TestClient

from rag.document_store import DocumentSummary, StoredChunk, StoredDocument
from rag.embedding import QUERY_PREFIX


def upload(client: TestClient, name: str, data: bytes) -> dict[str, Any]:
    """Uploads a file and waits until it is read; returns the final status."""
    response = client.post("/documents", files={"file": (name, data)})
    assert response.status_code == 202, response.text
    body: dict[str, Any] = response.json()
    deadline = time.monotonic() + 10
    while body["status"] in ("waiting", "reading"):
        assert time.monotonic() < deadline, "the document was never read"
        time.sleep(0.01)
        body = client.get(f"/documents/{body['document_id']}").json()
    return body


class FakeEmbedder:
    """Deterministic unit vectors derived from a hash of the text. No model, no network.

    Records every text it embeds so tests can check which chunks were embedded again.
    Set `fail_after` to raise after that many documents, to simulate a crash mid-build.
    """

    def __init__(self, dimension: int = 8, fail_after: int | None = None) -> None:
        self.dimension = dimension
        self.model_name = "fake/model"
        self.revision = "fake-revision"
        self.embedded: list[str] = []
        self.fail_after = fail_after

    def _vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode()).digest()
        raw = [digest[i % len(digest)] - 127.5 for i in range(self.dimension)]
        norm = math.sqrt(sum(x * x for x in raw))
        return [x / norm for x in raw]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if self.fail_after is not None and len(self.embedded) + len(texts) > self.fail_after:
            raise RuntimeError("simulated embedding failure")
        self.embedded.extend(texts)
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(QUERY_PREFIX + text)


class FakeDocumentStore:
    """In-memory DocumentStore with the same expiry and eviction rules as Postgres."""

    def __init__(self) -> None:
        self.documents: dict[str, tuple[str, datetime, list[StoredChunk]]] = {}
        self.overviews: dict[str, str | None] = {}
        self.previews: dict[str, list[bytes]] = {}
        self.files: dict[str, bytes] = {}

    def add(
        self,
        document_id: str,
        filename: str,
        chunks: Sequence[StoredChunk],
        now: datetime,
        overview: str | None = None,
        images: Sequence[bytes] = (),
        file: bytes = b"",
    ) -> None:
        assert document_id not in self.documents
        self.overviews[document_id] = overview
        self.previews[document_id] = list(images)
        self.files[document_id] = file
        self.documents[document_id] = (filename, now, list(chunks))

    def summary(self, document_id: str, cutoff: datetime) -> DocumentSummary | None:
        found = self.documents.get(document_id)
        if found is None or found[1] < cutoff:
            return None
        return DocumentSummary(found[0], len(found[2]), self.overviews[document_id])

    def file(self, document_id: str, cutoff: datetime) -> tuple[str, bytes] | None:
        found = self.documents.get(document_id)
        if found is None or found[1] < cutoff or not self.files[document_id]:
            return None
        return found[0], self.files[document_id]

    def open(self, document_id: str, now: datetime, cutoff: datetime) -> StoredDocument | None:
        found = self.documents.get(document_id)
        if found is None or found[1] < cutoff:
            return None
        self.documents[document_id] = (found[0], now, found[2])
        return StoredDocument(found[0], found[2])

    def image(self, document_id: str, number: int, cutoff: datetime) -> bytes | None:
        found = self.documents.get(document_id)
        previews = self.previews.get(document_id, [])
        if found is None or found[1] < cutoff or not 1 <= number <= len(previews):
            return None
        return previews[number - 1]

    def delete(self, document_id: str) -> bool:
        return self.documents.pop(document_id, None) is not None

    def prune(self, cutoff: datetime, keep: int, max_bytes: int) -> int:
        before = len(self.documents)
        live = [(used, i) for i, (_, used, _) in self.documents.items() if used >= cutoff]
        kept, total = set(), 0
        for _, i in sorted(live, key=lambda p: (-p[0].timestamp(), p[1]))[:keep]:
            total += len(self.files[i])  # Postgres also counts text, vectors and previews
            if total <= max_bytes:
                kept.add(i)
        self.documents = {i: d for i, d in self.documents.items() if i in kept}
        return before - len(self.documents)
