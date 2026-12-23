"""Uploaded documents: parse, chunk and embed once, store, and search one document.

A document is searched with the same pipeline as the FastAPI docs (`HybridSearcher`),
over its own chunks loaded from the store, so answers keep the same citation check
and refusal behaviour. Documents are reachable only by their unguessable ID.
"""

import hashlib
import re
import secrets
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from rag.chunking import chunk_document, prepare_document
from rag.document_store import DocumentStore, StoredChunk
from rag.embedding import Embedder, document_input, validate_vectors
from rag.llm import LLM
from rag.models import Chunk
from rag.overview import Overview, build_overview
from rag.parsing import FileTooLargeError, UploadError, parse_upload
from rag.rerank import Reranker
from rag.retrieve import DEFAULT_RRF_K, HybridSearcher

# Embedding is the slow step: measured 0.4 s per chunk with 8 threads and 0.75 s on one
# thread (bge-small, 736-character chunks). 150 chunks is about 1 to 2 minutes on Cloud
# Run's CPU, inside the request timeout; about 40 pages of text, about 0.5 MB stored.
MAX_UPLOAD_CHUNKS = 150
# Worst case about 250 MB of Neon's 1 GB free storage; the least recently used go first.
MAX_DOCUMENTS = 500
DOCUMENT_MAX_AGE = timedelta(days=7)
MAX_FILENAME_CHARS = 120

_UNSAFE_FILENAME = re.compile(r"[^A-Za-z0-9._ -]+")
_UNSAFE_HEADING = re.compile(r'["<]')


class DocumentNotFoundError(LookupError):
    """No document with this ID, or it expired."""


@dataclass(frozen=True)
class UploadResult:
    document_id: str
    filename: str
    chunks: int
    pages: int | None
    overview: Overview | None = None  # None: no model, or its reply was unusable


def safe_filename(name: str) -> str:
    """A display name usable as a chunk source: no path, quotes or control characters."""
    base = name.replace("\\", "/").rsplit("/", 1)[-1]
    cleaned = _UNSAFE_FILENAME.sub("_", base).strip(" .")[:MAX_FILENAME_CHARS]
    return cleaned or "document"


def _chunk_id(document_id: str, position: int) -> str:
    return hashlib.sha256(f"{document_id}\0{position}".encode()).hexdigest()[:16]


def _stored_chunk(document_id: str, source: str, position: int, heading: str, text: str) -> Chunk:
    return Chunk(
        id=_chunk_id(document_id, position),
        text=text,
        source=source,
        heading=heading,
        position=position,
    )


class DocumentSearcher(HybridSearcher):
    """Hybrid search over one document's chunks held in memory."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
        embedder: Embedder,
        rrf_k: int = DEFAULT_RRF_K,
        reranker_loader: Callable[[], Reranker] | None = None,
    ) -> None:
        super().__init__(rrf_k, reranker_loader)
        validate_vectors(vectors, len(chunks), embedder.dimension)
        self._chunks = list(chunks)
        self._vectors = vectors
        self._embedder = embedder

    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def _vector(self, text: str, k: int) -> list[tuple[Chunk, float]]:
        query = self._embedder.embed_query(text)
        # Vectors are normalized, so the dot product is the cosine similarity.
        scored = [
            (chunk, sum(a * b for a, b in zip(query, vector, strict=True)))
            for chunk, vector in zip(self._chunks, self._vectors, strict=True)
        ]
        scored.sort(key=lambda pair: (-pair[1], pair[0].id))
        return scored[:k]


class Uploads:
    """Adds, opens and deletes uploaded documents in a store."""

    def __init__(
        self,
        store: DocumentStore,
        embedder: Embedder,
        chunk_size: int,
        chunk_overlap: int,
        rrf_k: int = DEFAULT_RRF_K,
        reranker_loader: Callable[[], Reranker] | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        llm: LLM | None = None,  # writes the overview
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._rrf_k = rrf_k
        self._reranker_loader = reranker_loader
        self._clock = clock
        self._llm = llm

    def add(self, filename: str, data: bytes) -> UploadResult:
        """Parse, chunk, embed and store a file. Raises UploadError subclasses for bad
        files and StorageError when the database fails."""
        name = safe_filename(filename)
        parsed = parse_upload(filename, data)
        chunks = chunk_document(
            name, prepare_document(parsed.text).body, self._chunk_size, self._chunk_overlap
        )
        if not chunks:  # e.g. a Markdown file that is only front matter
            raise UploadError("No text could be extracted from this file.")
        if len(chunks) > MAX_UPLOAD_CHUNKS:
            raise FileTooLargeError(
                f"The document has too much text ({len(chunks)} sections; the limit is "
                f"{MAX_UPLOAD_CHUNKS}). Upload a shorter document or an excerpt."
            )
        # Headings come from the file and are quoted in the prompt; keep them inert.
        chunks = [
            c.model_copy(update={"heading": _UNSAFE_HEADING.sub("", c.heading)}) for c in chunks
        ]
        vectors = self._embedder.embed_documents([document_input(c) for c in chunks])
        validate_vectors(vectors, len(chunks), self._embedder.dimension)
        document_id = secrets.token_urlsafe(16)
        now = self._clock()
        # Make room first, so the cap holds after this insert (concurrent uploads may
        # briefly exceed it by one each).
        self._store.prune(now - DOCUMENT_MAX_AGE, MAX_DOCUMENTS - 1)
        # After prune, so an unreachable database fails before a model call is paid for.
        overview = None
        if self._llm is not None:
            overview = build_overview(
                [_stored_chunk(document_id, name, c.position, c.heading, c.text) for c in chunks],
                self._llm,
            )
        self._store.add(
            document_id,
            name,
            [
                StoredChunk(c.position, c.heading, c.text, v)
                for c, v in zip(chunks, vectors, strict=True)
            ],
            now,
            overview.model_dump_json() if overview else None,
        )
        return UploadResult(document_id, name, len(chunks), parsed.pages, overview)

    def searcher(self, document_id: str) -> DocumentSearcher:
        now = self._clock()
        document = self._store.open(document_id, now, now - DOCUMENT_MAX_AGE)
        if document is None:
            raise DocumentNotFoundError("This document was not found; it may have expired.")
        chunks = [
            _stored_chunk(document_id, document.filename, c.position, c.heading, c.text)
            for c in document.chunks
        ]
        return DocumentSearcher(
            chunks,
            [c.vector for c in document.chunks],
            self._embedder,
            self._rrf_k,
            self._reranker_loader,
        )

    def delete(self, document_id: str) -> None:
        if not self._store.delete(document_id):
            raise DocumentNotFoundError("This document was not found; it may have expired.")

    def prune(self) -> int:
        now = self._clock()
        return self._store.prune(now - DOCUMENT_MAX_AGE, MAX_DOCUMENTS)
