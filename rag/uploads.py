"""Uploaded documents: parse, chunk and embed once, store, and search one document.

A document is searched with the same pipeline as the FastAPI docs (`HybridSearcher`),
over its own chunks loaded from the store, so answers keep the same citation check
and refusal behaviour. An image is searched through the model's description of
it. Documents are reachable only by their unguessable ID.
"""

import hashlib
import re
import secrets
import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import PurePosixPath
from typing import NamedTuple

from rag.chunking import chunk_document, prepare_document
from rag.document_store import DocumentStore, StoredChunk
from rag.embedding import Embedder, document_input, validate_vectors
from rag.images import DocumentImage, describe
from rag.llm import LLM, VisionLLM
from rag.models import Chunk, SearchResult
from rag.overview import Overview, build_overview
from rag.parsing import FileTooLargeError, UploadError, parse_upload
from rag.rerank import Reranker
from rag.retrieve import DEFAULT_K, DEFAULT_RRF_K, HybridSearcher, SearchMode
from rag.summaries import is_broad, summarize_parts
from rag.timing import step

# Enough for a 1,000-page book. Embedding is the slow step: measured 0.1 to 0.4 s per
# chunk with 8 threads and 0.75 s on one, so uploads are read in the background.
MAX_UPLOAD_CHUNKS = 3000
EMBED_BATCH = 32  # chunks between progress reports
MAX_DOCUMENTS = 500
# Files, text, vectors and previews together, out of Neon's 1 GB free storage; the rest is
# for indexes and deleted rows not yet reclaimed. The least recently used go first.
MAX_STORED_BYTES = 600_000_000
DOCUMENT_MAX_AGE = timedelta(days=7)
MAX_FILENAME_CHARS = 120
MAX_HEADING_CHARS = 200  # a paragraph that starts with "#" must not fill the prompt
# Loading a book from the database takes seconds, so recent ones stay in memory (up to
# about 40 MB each). Reloading hourly keeps last_used_at fresh enough for the expiry.
# shortcut: a delete only clears this process's copy; fine while there is one instance.
CACHED_DOCUMENTS = 4
CACHE_MAX_AGE = timedelta(hours=1)

_UNSAFE_FILENAME = re.compile(r"[^A-Za-z0-9._ -]+")
_UNSAFE_HEADING = re.compile(r'["<]')


class DocumentNotFoundError(LookupError):
    """No document with this ID, or it expired."""


class UploadCancelledError(RuntimeError):
    """Raised by a progress callback to stop reading a document."""


class ImageModelError(RuntimeError):
    """A file that is only images could not be read. Safe to show to users."""


@dataclass(frozen=True)
class UploadResult:
    document_id: str
    filename: str
    chunks: int
    pages: int | None
    overview: Overview | None = None  # None: no model, or its reply was unusable
    images_skipped: int = 0  # found but not described, so not searchable


def safe_filename(name: str) -> str:
    """A display name usable as a chunk source: no path, quotes or control characters."""
    base = name.replace("\\", "/").rsplit("/", 1)[-1]
    cleaned = _UNSAFE_FILENAME.sub("_", base).strip(" .")
    if len(cleaned) > MAX_FILENAME_CHARS:  # keep the extension: it decides how the file opens
        suffix = PurePosixPath(cleaned).suffix[:10]
        cleaned = cleaned[: MAX_FILENAME_CHARS - len(suffix)] + suffix
    return cleaned or "document"


def _chunk_id(document_id: str, position: int) -> str:
    return hashlib.sha256(f"{document_id}\0{position}".encode()).hexdigest()[:16]


class _Section(NamedTuple):
    """A chunk's content before the document has an ID."""

    heading: str
    text: str
    image: int | None = None
    page: int | None = None
    page_end: int | None = None
    summary: bool = False


def _stored_chunk(document_id: str, source: str, position: int, section: _Section) -> Chunk:
    return Chunk(
        id=_chunk_id(document_id, position), source=source, position=position, **section._asdict()
    )


class DocumentSearcher(HybridSearcher):
    """Hybrid search over one document's chunks held in memory.

    A question about the whole document is searched in its part summaries, if it has any;
    every other question sees only the document's own text.
    """

    def __init__(
        self,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
        embedder: Embedder,
        rrf_k: int = DEFAULT_RRF_K,
        reranker_loader: Callable[[], Reranker] | None = None,
        summaries: "DocumentSearcher | None" = None,
    ) -> None:
        super().__init__(rrf_k, reranker_loader)
        self._summaries = summaries
        validate_vectors(vectors, len(chunks), embedder.dimension)
        self._chunks = list(chunks)
        self._vectors = vectors
        self._embedder = embedder

    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def search(
        self,
        question: str,
        k: int = DEFAULT_K,
        mode: SearchMode = "vector",
        rerank: bool = False,
    ) -> list[SearchResult]:
        if self._summaries is not None and is_broad(question):
            return self._summaries.search(question, k, mode, rerank)
        return super().search(question, k, mode, rerank)

    def whole(self, question: str) -> list[SearchResult]:
        """Every part summary, in reading order, for a question about the whole document;
        otherwise nothing."""
        if self._summaries is None or not is_broad(question):
            return []
        parts = self._summaries.chunks()
        return [SearchResult(chunk=c, score=1.0, method="summary") for c in parts]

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
        llm: LLM | None = None,  # writes the overview and the part summaries
        vision: VisionLLM | None = None,  # describes images
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._rrf_k = rrf_k
        self._reranker_loader = reranker_loader
        self._clock = clock
        self._llm = llm
        self._vision = vision
        self._cache: OrderedDict[str, tuple[datetime, DocumentSearcher]] = OrderedDict()
        self._cache_lock = threading.Lock()

    def add(
        self,
        filename: str,
        data: bytes,
        document_id: str | None = None,
        progress: Callable[[int, int], None] = lambda done, total: None,
    ) -> UploadResult:
        """Parse, chunk, embed and store a file. Raises UploadError subclasses for bad
        files and StorageError when the database fails.

        `progress` gets the sections embedded so far and their total; it may raise to stop.
        """
        name = safe_filename(filename)
        parsed = parse_upload(filename, data)
        body = prepare_document(parsed.text).body
        # A chunk holds at most chunk_size characters: refuse hopeless files before chunking.
        if len(body) > MAX_UPLOAD_CHUNKS * self._chunk_size:
            raise FileTooLargeError(
                "The document has too much text. Upload a shorter document or an excerpt."
            )
        cut = len(parsed.text) - len(body)  # what preparing removed from the start
        starts = [max(0, start - cut) for start in parsed.page_starts]
        chunks = chunk_document(name, body, self._chunk_size, self._chunk_overlap, starts)
        if not chunks and not parsed.images:  # e.g. Markdown that is only front matter
            raise UploadError("No text could be extracted from this file.")
        if len(chunks) > MAX_UPLOAD_CHUNKS:
            raise FileTooLargeError(
                f"The document has too much text ({len(chunks)} sections; the limit is "
                f"{MAX_UPLOAD_CHUNKS}). Upload a shorter document or an excerpt."
            )
        # Headings come from the file and are quoted in the prompt; keep them inert.
        sections = [
            _Section(
                _UNSAFE_HEADING.sub("", c.heading)[:MAX_HEADING_CHARS],
                c.text,
                page=c.page,
                page_end=c.page_end,
            )
            for c in chunks
        ]
        document_id = document_id or secrets.token_urlsafe(16)
        now = self._clock()
        size = len(data) + sum(len(c.text.encode()) for c in chunks)
        size += len(chunks) * self._embedder.dimension * 4
        # Make room first, so the cap holds after this insert (concurrent uploads may
        # briefly exceed it by one each). It also makes an unreachable database fail
        # before a model call is paid for.
        self._store.prune(now - DOCUMENT_MAX_AGE, MAX_DOCUMENTS - 1, MAX_STORED_BYTES - size)
        image_sections, previews = self._describe(name, parsed.images, len(sections))
        if not sections and not image_sections:
            raise ImageModelError(
                "This file is only images, and no image model is configured to read them."
                if self._vision is None
                else "The image model could not read this file. Try again in a moment."
            )
        sections += image_sections
        stored = [
            _stored_chunk(document_id, name, position, section)
            for position, section in enumerate(sections)
        ]
        text = stored[: len(chunks)]  # without the images
        if self._llm is not None:
            stored += [
                _stored_chunk(
                    document_id,
                    name,
                    len(stored) + n,
                    _Section(
                        part.heading,
                        part.text,
                        page=part.page,
                        page_end=part.page_end,
                        summary=True,
                    ),
                )
                for n, part in enumerate(summarize_parts(text, self._llm, lambda: progress(0, 0)))
            ]
        vectors: list[list[float]] = []
        progress(0, len(stored))
        for start in range(0, len(stored), EMBED_BATCH):
            batch = stored[start : start + EMBED_BATCH]
            vectors += self._embedder.embed_documents([document_input(c) for c in batch])
            progress(len(vectors), len(stored))
        validate_vectors(vectors, len(stored), self._embedder.dimension)
        own = [c for c in stored if not c.summary]
        overview = build_overview(own, self._llm) if self._llm is not None else None
        stored_at = self._clock()  # reading a book takes minutes
        progress(len(stored), len(stored))  # last chance to stop before it is stored
        self._store.add(
            document_id,
            name,
            [
                StoredChunk(
                    c.position, c.heading, c.text, v, c.image, c.page, c.page_end, c.summary
                )
                for c, v in zip(stored, vectors, strict=True)
            ],
            stored_at,
            overview.model_dump_json() if overview else None,
            previews,
            data,
        )
        self._remember(document_id, stored, vectors, stored_at)  # the first question is next
        return UploadResult(
            document_id,
            name,
            len(own),
            parsed.pages,
            overview,
            len(parsed.images) - len(previews),
        )

    def _describe(
        self, name: str, images: Sequence[DocumentImage], used: int
    ) -> tuple[list[_Section], list[bytes]]:
        """The sections of the images, and their previews.

        Only images that fit under the chunk limit beside `used` text sections are kept.
        """
        sections: list[_Section] = []
        previews: list[bytes] = []
        room = MAX_UPLOAD_CHUNKS - used
        if self._vision is None or room <= 0:
            return sections, previews
        for image, text in describe(images[:room], self._vision):
            pieces = chunk_document(name, text, self._chunk_size, self._chunk_overlap)
            if len(sections) + len(pieces) > room:
                break
            previews.append(image.preview)
            sections += [
                _Section(image.label, piece.text, len(previews), image.page, image.page)
                for piece in pieces
            ]
        return sections, previews

    def image(self, document_id: str, number: int) -> bytes:
        preview = self._store.image(document_id, number, self._clock() - DOCUMENT_MAX_AGE)
        if preview is None:
            raise DocumentNotFoundError("This image was not found; it may have expired.")
        return preview

    def file(self, document_id: str) -> tuple[str, bytes]:
        found = self._store.file(document_id, self._clock() - DOCUMENT_MAX_AGE)
        if found is None:
            raise DocumentNotFoundError("This file was not found; it may have expired.")
        return found

    def result(self, document_id: str) -> UploadResult:
        """What `add` returned, as far as it is stored: no pages or skipped images."""
        found = self._store.summary(document_id, self._clock() - DOCUMENT_MAX_AGE)
        if found is None:
            raise DocumentNotFoundError("This document was not found; it may have expired.")
        overview = Overview.model_validate_json(found.overview) if found.overview else None
        return UploadResult(document_id, found.filename, found.chunks, None, overview)

    def searcher(self, document_id: str) -> DocumentSearcher:
        now = self._clock()
        with self._cache_lock:
            cached = self._cache.get(document_id)
            if cached is not None and now - cached[0] < CACHE_MAX_AGE:
                self._cache.move_to_end(document_id)
                return cached[1]
        with step("load"):
            document = self._store.open(document_id, now, now - DOCUMENT_MAX_AGE)
        if document is None:
            raise DocumentNotFoundError("This document was not found; it may have expired.")
        chunks = [
            _stored_chunk(
                document_id,
                document.filename,
                c.position,
                _Section(c.heading, c.text, c.image, c.page, c.page_end, c.summary),
            )
            for c in document.chunks
        ]
        return self._remember(document_id, chunks, [c.vector for c in document.chunks], now)

    def _remember(
        self, document_id: str, chunks: list[Chunk], vectors: list[list[float]], now: datetime
    ) -> DocumentSearcher:
        first = sum(not c.summary for c in chunks)  # summaries are stored last

        def build(part: slice, summaries: DocumentSearcher | None = None) -> DocumentSearcher:
            return DocumentSearcher(
                chunks[part],
                vectors[part],
                self._embedder,
                self._rrf_k,
                self._reranker_loader,
                summaries,
            )

        summaries = build(slice(first, None)) if first < len(chunks) else None
        searcher = build(slice(first), summaries)
        with self._cache_lock:
            self._cache[document_id] = (now, searcher)
            self._cache.move_to_end(document_id)
            if len(self._cache) > CACHED_DOCUMENTS:
                self._cache.popitem(last=False)
        return searcher

    def delete(self, document_id: str) -> None:
        with self._cache_lock:
            self._cache.pop(document_id, None)
        if not self._store.delete(document_id):
            raise DocumentNotFoundError("This document was not found; it may have expired.")

    def prune(self) -> int:
        now = self._clock()
        return self._store.prune(now - DOCUMENT_MAX_AGE, MAX_DOCUMENTS, MAX_STORED_BYTES)
