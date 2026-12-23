"""Test doubles shared by several test modules."""

import hashlib
import math
import time
from collections.abc import Sequence
from typing import Any

from fastapi.testclient import TestClient

from evals.memory_store import MemoryStore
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


FakeDocumentStore = MemoryStore
