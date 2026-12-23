"""Test doubles shared by several test modules."""

import hashlib
import math
from collections.abc import Sequence
from datetime import datetime

from rag.document_store import StoredChunk, StoredDocument
from rag.embedding import QUERY_PREFIX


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

    def add(
        self,
        document_id: str,
        filename: str,
        chunks: Sequence[StoredChunk],
        now: datetime,
        overview: str | None = None,
    ) -> None:
        assert document_id not in self.documents
        self.overviews[document_id] = overview
        self.documents[document_id] = (filename, now, list(chunks))

    def open(self, document_id: str, now: datetime, cutoff: datetime) -> StoredDocument | None:
        found = self.documents.get(document_id)
        if found is None or found[1] < cutoff:
            return None
        self.documents[document_id] = (found[0], now, found[2])
        return StoredDocument(found[0], found[2])

    def delete(self, document_id: str) -> bool:
        return self.documents.pop(document_id, None) is not None

    def prune(self, cutoff: datetime, keep: int) -> int:
        before = len(self.documents)
        live = [(used, i) for i, (_, used, _) in self.documents.items() if used >= cutoff]
        kept = {i for _, i in sorted(live, key=lambda p: (-p[0].timestamp(), p[1]))[:keep]}
        self.documents = {i: d for i, d in self.documents.items() if i in kept}
        return before - len(self.documents)
