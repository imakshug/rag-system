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
"""


class StorageError(RuntimeError):
    """The document database cannot be reached or failed. Safe to show to users."""


@dataclass(frozen=True)
class StoredChunk:
    position: int
    heading: str
    text: str
    vector: list[float]


@dataclass(frozen=True)
class StoredDocument:
    filename: str
    chunks: list[StoredChunk]


class DocumentStore(Protocol):
    def add(
        self,
        document_id: str,
        filename: str,
        chunks: Sequence[StoredChunk],
        now: datetime,
        overview: str | None = None,
    ) -> None: ...

    def open(self, document_id: str, now: datetime, cutoff: datetime) -> StoredDocument | None:
        """The document with its chunks, marked as used at `now`; None if it does not
        exist or was last used before `cutoff`."""
        ...

    def delete(self, document_id: str) -> bool: ...

    def prune(self, cutoff: datetime, keep: int) -> int:
        """Delete documents last used before `cutoff`, then all but the `keep` most
        recently used. Returns how many were deleted."""
        ...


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
    ) -> None:
        with self._connect() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute(
                "INSERT INTO documents"
                " (id, filename, created_at, last_used_at, chunk_count, overview)"
                " VALUES (%s, %s, %s, %s, %s, %s)",
                (document_id, filename, now, now, len(chunks), overview),
            )
            cur.executemany(
                "INSERT INTO chunks (document_id, position, heading, text, embedding)"
                " VALUES (%s, %s, %s, %s, %s)",
                [
                    (document_id, c.position, c.heading, c.text, encode_vector(c.vector))
                    for c in chunks
                ],
            )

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
                "SELECT position, heading, text, embedding FROM chunks"
                " WHERE document_id = %s ORDER BY position",
                (document_id,),
            ).fetchall()
        return StoredDocument(
            filename=row[0],
            chunks=[
                StoredChunk(position, heading, text, decode_vector(embedding))
                for position, heading, text, embedding in rows
            ],
        )

    def delete(self, document_id: str) -> bool:
        with self._connect() as conn:
            return conn.execute("DELETE FROM documents WHERE id = %s", (document_id,)).rowcount > 0

    def prune(self, cutoff: datetime, keep: int) -> int:
        with self._connect() as conn, conn.transaction():
            expired = conn.execute(
                "DELETE FROM documents WHERE last_used_at < %s", (cutoff,)
            ).rowcount
            evicted = conn.execute(
                "DELETE FROM documents WHERE id IN (SELECT id FROM documents"
                " ORDER BY last_used_at DESC, id OFFSET %s)",
                (keep,),
            ).rowcount
        return expired + evicted
