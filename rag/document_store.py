"""Storage for uploaded documents: a small protocol and its Postgres implementation.

Each operation opens its own short connection, so a database that was down at
start-up, or a dropped connection, only fails the requests made meanwhile. Vectors
are stored as float32 bytes; search loads one document's rows and runs in process.
"""

import logging
from array import array
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

import psycopg
from psycopg.rows import TupleRow

logger = logging.getLogger(__name__)

CONNECT_TIMEOUT_SECONDS = 10

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id text PRIMARY KEY,
    filename text NOT NULL,
    created_at timestamptz NOT NULL,
    last_used_at timestamptz NOT NULL,
    chunk_count integer NOT NULL CHECK (chunk_count > 0)
);
-- Bytes stored for the document, for the storage cap. The default is an upper estimate
-- for rows older than the column: they had at most 150 chunks and no stored file.
ALTER TABLE documents ADD COLUMN IF NOT EXISTS size bigint NOT NULL DEFAULT 1000000;
-- The table predates the overview, so the column is added separately. JSON as text:
-- jsonb rejects the NUL escapes a model could emit, which would fail the upload.
ALTER TABLE documents ADD COLUMN IF NOT EXISTS overview text;
CREATE TABLE IF NOT EXISTS chunks (
    document_id text NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    position integer NOT NULL CHECK (position >= 0),
    heading text NOT NULL,
    text text NOT NULL,
    embedding bytea NOT NULL,
    PRIMARY KEY (document_id, position)
);
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS image integer;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS page integer;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS page_end integer;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS summary boolean NOT NULL DEFAULT false;
CREATE TABLE IF NOT EXISTS images (
    document_id text NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    number integer NOT NULL CHECK (number > 0),
    preview bytea NOT NULL CHECK (octet_length(preview) <= 100000),
    PRIMARY KEY (document_id, number)
);
CREATE TABLE IF NOT EXISTS files (
    document_id text PRIMARY KEY REFERENCES documents (id) ON DELETE CASCADE,
    data bytea NOT NULL
);
-- Files are already compressed; skip a second attempt that costs CPU on every insert.
ALTER TABLE files ALTER COLUMN data SET STORAGE EXTERNAL;
"""


class StorageError(RuntimeError):
    """The document database cannot be reached or failed. Safe to show to users."""


@dataclass(frozen=True)
class StoredChunk:
    position: int
    heading: str
    text: str
    vector: list[float]
    image: int | None = None  # number of the image this text describes
    page: int | None = None  # first and last PDF page; None for uploads older than the column
    page_end: int | None = None
    summary: bool = False  # written by the model about the pages above


@dataclass(frozen=True)
class StoredDocument:
    filename: str
    chunks: list[StoredChunk]


@dataclass(frozen=True)
class DocumentSummary:
    filename: str
    chunks: int
    overview: str | None


class DocumentStore(Protocol):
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
        """`images` are JPEG previews, numbered from 1 in the order given; `file` is the
        original upload."""
        ...

    def summary(self, document_id: str, cutoff: datetime) -> DocumentSummary | None: ...

    def file(self, document_id: str, cutoff: datetime) -> tuple[str, bytes] | None:
        """The filename and original bytes; None if unknown, expired or never stored."""
        ...

    def image(self, document_id: str, number: int, cutoff: datetime) -> bytes | None: ...

    def open(self, document_id: str, now: datetime, cutoff: datetime) -> StoredDocument | None:
        """The document with its chunks, marked as used at `now`; None if it does not
        exist or was last used before `cutoff`."""
        ...

    def delete(self, document_id: str) -> bool: ...

    def prune(self, cutoff: datetime, keep: int, max_bytes: int) -> int:
        """Delete documents last used before `cutoff`, then all but the most recently used
        that fit in `keep` documents and `max_bytes`. Returns how many were deleted."""
        ...


def sections(chunks: Sequence[StoredChunk]) -> int:
    """The document's own chunks, the number users see; summaries are extra."""
    return sum(not c.summary for c in chunks)


def encode_vector(vector: Sequence[float]) -> bytes:
    return array("f", vector).tobytes()


def decode_vector(data: bytes) -> list[float]:
    values = array("f")
    values.frombytes(data)
    return values.tolist()


class PostgresStore:
    def __init__(self, url: str) -> None:
        self._url = url
        self._schema_ready = False

    @contextmanager
    def _connect(self) -> Iterator[psycopg.Connection[TupleRow]]:
        try:
            with psycopg.connect(self._url, connect_timeout=CONNECT_TIMEOUT_SECONDS) as conn:
                if not self._schema_ready:
                    conn.execute(SCHEMA)
                    conn.commit()  # a later failure must not roll the tables back
                    self._schema_ready = True
                yield conn
        except psycopg.Error as err:
            # The message can name the host; keep it in the log, not in the response.
            logger.error("Document database error: %s: %s", type(err).__name__, err)
            raise StorageError("Document storage is unavailable right now.") from err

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
        vectors = [encode_vector(c.vector) for c in chunks]
        size = len(file) + sum(map(len, images)) + sum(map(len, vectors))
        size += sum(len(c.text.encode()) for c in chunks)
        with self._connect() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute(
                "INSERT INTO documents"
                " (id, filename, created_at, last_used_at, chunk_count, overview, size)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (document_id, filename, now, now, sections(chunks), overview, size),
            )
            cur.executemany(
                "INSERT INTO chunks"
                " (document_id, position, heading, text, embedding, image, page, page_end,"
                " summary) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                [
                    (
                        document_id,
                        c.position,
                        c.heading,
                        c.text,
                        vector,
                        c.image,
                        c.page,
                        c.page_end,
                        c.summary,
                    )
                    for c, vector in zip(chunks, vectors, strict=True)
                ],
            )
            cur.executemany(
                "INSERT INTO images (document_id, number, preview) VALUES (%s, %s, %s)",
                [(document_id, number, preview) for number, preview in enumerate(images, start=1)],
            )
            if file:
                # %b: binary, so a 50 MB file is not doubled into hex text on the way.
                cur.execute(
                    "INSERT INTO files (document_id, data) VALUES (%s, %b)", (document_id, file)
                )

    def summary(self, document_id: str, cutoff: datetime) -> DocumentSummary | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT filename, chunk_count, overview FROM documents"
                " WHERE id = %s AND last_used_at >= %s",
                (document_id, cutoff),
            ).fetchone()
        return None if row is None else DocumentSummary(*row)

    def file(self, document_id: str, cutoff: datetime) -> tuple[str, bytes] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT d.filename, f.data FROM files f JOIN documents d ON d.id = f.document_id"
                " WHERE f.document_id = %s AND d.last_used_at >= %s",
                (document_id, cutoff),
                binary=True,
            ).fetchone()
        return None if row is None else (row[0], bytes(row[1]))

    def image(self, document_id: str, number: int, cutoff: datetime) -> bytes | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT i.preview FROM images i JOIN documents d ON d.id = i.document_id"
                " WHERE i.document_id = %s AND i.number = %s AND d.last_used_at >= %s",
                (document_id, number, cutoff),
            ).fetchone()
        return None if row is None else bytes(row[0])

    def open(self, document_id: str, now: datetime, cutoff: datetime) -> StoredDocument | None:
        with self._connect() as conn, conn.transaction():
            row = conn.execute(
                "UPDATE documents SET last_used_at = %s"
                " WHERE id = %s AND last_used_at >= %s RETURNING filename",
                (now, document_id, cutoff),
            ).fetchone()
            if row is None:
                return None
            rows = conn.execute(
                "SELECT position, heading, text, embedding, image, page, page_end, summary"
                " FROM chunks WHERE document_id = %s ORDER BY position",
                (document_id,),
            ).fetchall()
        return StoredDocument(
            filename=row[0],
            chunks=[
                StoredChunk(position, heading, text, decode_vector(embedding), *rest)
                for position, heading, text, embedding, *rest in rows
            ],
        )

    def delete(self, document_id: str) -> bool:
        with self._connect() as conn:
            return conn.execute("DELETE FROM documents WHERE id = %s", (document_id,)).rowcount > 0

    def prune(self, cutoff: datetime, keep: int, max_bytes: int) -> int:
        with self._connect() as conn, conn.transaction():
            expired = conn.execute(
                "DELETE FROM documents WHERE last_used_at < %s", (cutoff,)
            ).rowcount
            evicted = conn.execute(
                "DELETE FROM documents WHERE id IN (SELECT id FROM ("
                "SELECT id, row_number() OVER newest AS n, sum(size) OVER newest AS total"
                " FROM documents WINDOW newest AS"
                " (ORDER BY last_used_at DESC, id ROWS UNBOUNDED PRECEDING)"
                ") ranked WHERE n > %s OR total > %s)",
                (keep, max_bytes),
            ).rowcount
        return expired + evicted
