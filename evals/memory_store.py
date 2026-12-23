"""An in-memory DocumentStore with the same expiry and eviction rules as Postgres.

For tests and evaluation runs, so neither writes to the shared database.
"""

from collections.abc import Sequence
from datetime import datetime

from rag.document_store import DocumentSummary, StoredChunk, StoredDocument, sections


class MemoryStore:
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
        if document_id in self.documents:
            raise ValueError("this document ID is already stored")
        self.overviews[document_id] = overview
        self.previews[document_id] = list(images)
        self.files[document_id] = file
        self.documents[document_id] = (filename, now, list(chunks))

    def summary(self, document_id: str, cutoff: datetime) -> DocumentSummary | None:
        found = self.documents.get(document_id)
        if found is None or found[1] < cutoff:
            return None
        return DocumentSummary(found[0], sections(found[2]), self.overviews[document_id])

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
