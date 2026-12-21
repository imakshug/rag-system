"""Vector index storage: Chroma collections, manifests, build-then-switch and the writer lock.

Layout of the index folder:

    index/
      ACTIVE                 name of the build that searches use
      ingest.lock            present only while an ingestion runs
      builds/<name>/
        chroma/              Chroma's files
        manifest.json        written last; a build without it is incomplete

A build is never modified after it becomes active. Ingestion builds a complete new
index, validates it, and only then points ACTIVE at it with one atomic file
replace, so a crash at any step leaves the previous index in use.
"""

import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import sys
import tarfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Self

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.client import Client
from chromadb.api.collection_configuration import (
    CreateCollectionConfiguration,
    CreateHNSWConfiguration,
)
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings as ChromaSettings
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from rag.embedding import Embedder, EmbeddingError, document_input, input_hash, validate_vectors
from rag.models import Chunk

logger = logging.getLogger(__name__)

INDEX_SCHEMA_VERSION = 1
DISTANCE: Final = "cosine"
COLLECTION_NAME = "chunks"
ACTIVE_FILE = "ACTIVE"
LOCK_FILE = "ingest.lock"
BUILDS_DIR = "builds"
MANIFEST_FILE = "manifest.json"
REBUILD_HINT = "Rebuild it with `python -m rag.ingest`."
CLEAR_LOCK_HINT = "python -m rag.ingest --clear-stale-lock"

_BUILD_NAME = re.compile(r"^\d{8}T\d{12}Z-[0-9a-f]{8}$")
_READ_PAGE = 500


class IndexStoreError(RuntimeError):
    """Raised when the index is missing, incompatible, corrupted or cannot be built."""


class IndexLockedError(IndexStoreError):
    """Raised when another ingestion holds, or a crashed one left, the writer lock."""


class IndexSpec(BaseModel):
    """Everything an index depends on. Any difference means the index must be rebuilt."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = INDEX_SCHEMA_VERSION
    corpus_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    embedding_model: str = Field(min_length=1)
    embedding_revision: str = Field(min_length=1)
    embedding_format_version: int
    normalized: bool = True
    distance: str = DISTANCE
    chunking_version: int
    chunk_size: int
    chunk_overlap: int
    exclude_patterns: tuple[str, ...]


class IndexManifest(IndexSpec):
    """An index's spec plus what was measured when it was built."""

    embedding_dimension: int = Field(gt=0)
    chunk_count: int = Field(gt=0)
    built_at: datetime


def spec_mismatches(manifest: IndexSpec, expected: IndexSpec) -> list[str]:
    """Names of spec fields whose values differ, in declaration order."""
    return [
        name
        for name in IndexSpec.model_fields
        if getattr(manifest, name) != getattr(expected, name)
    ]


def _embeddings_compatible(manifest: IndexManifest, embedder: Embedder) -> bool:
    """True when vectors stored in `manifest`'s index can be reused with `embedder`."""
    return (
        manifest.embedding_model == embedder.model_name
        and manifest.embedding_revision == embedder.revision
        and manifest.embedding_dimension == embedder.dimension
        and manifest.normalized
        and manifest.distance == DISTANCE
    )


# --- files and folders ---------------------------------------------------------


def _builds_root(index_dir: Path) -> Path:
    return index_dir / BUILDS_DIR


def _build_names(index_dir: Path) -> list[str]:
    root = _builds_root(index_dir)
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and _BUILD_NAME.match(p.name))


def active_build_name(index_dir: Path) -> str | None:
    """The name in ACTIVE, or None when no index has been built yet."""
    try:
        name = (index_dir / ACTIVE_FILE).read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None
    except OSError as err:
        raise IndexStoreError(f"Could not read the active index pointer: {err}") from err
    if not _BUILD_NAME.match(name):
        raise IndexStoreError(f"The active index pointer is corrupted. {REBUILD_HINT}")
    return name


def _switch_active(index_dir: Path, name: str) -> None:
    """Point ACTIVE at `name` with one atomic replace."""
    temporary = index_dir / f"{ACTIVE_FILE}.tmp"
    temporary.write_text(name + "\n", encoding="utf-8")
    os.replace(temporary, index_dir / ACTIVE_FILE)


def _read_manifest(build: Path) -> IndexManifest:
    path = build / MANIFEST_FILE
    if not path.is_file():
        raise IndexStoreError(f"The index is incomplete (no manifest). {REBUILD_HINT}")
    try:
        return IndexManifest.model_validate_json(path.read_bytes())
    except (OSError, ValidationError) as err:
        raise IndexStoreError(
            f"The index manifest is unreadable or invalid. {REBUILD_HINT}"
        ) from err


def _write_manifest(build: Path, manifest: IndexManifest) -> None:
    temporary = build / f"{MANIFEST_FILE}.tmp"
    temporary.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    os.replace(temporary, build / MANIFEST_FILE)


def _new_build_name() -> str:
    return f"{datetime.now(UTC):%Y%m%dT%H%M%S%f}Z-{secrets.token_hex(4)}"


def _remove_build(build: Path) -> None:
    """Delete a build folder; a failure is logged, never raised (cleanup is best effort)."""
    try:
        shutil.rmtree(build)
    except OSError as err:
        logger.warning("Could not delete old index build %s: %s", build.name, err)


# --- the writer lock --------------------------------------------------------------


def _process_running(pid: int) -> bool:
    """Whether a process with this ID exists. Never sends it a signal."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        # On Windows os.kill(pid, 0) would terminate the process, so ask the kernel instead.
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        query_limited_information, still_active, access_denied = 0x1000, 259, 5
        handle = kernel32.OpenProcess(query_limited_information, False, pid)
        if not handle:
            return ctypes.get_last_error() == access_denied
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == still_active
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@dataclass(frozen=True)
class LockInfo:
    pid: int
    started_at: str


def _read_lock(path: Path) -> LockInfo | None:
    """The lock's contents, or None when it cannot be parsed."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return LockInfo(pid=int(data["pid"]), started_at=str(data["started_at"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None


@contextmanager
def ingest_lock(index_dir: Path) -> Iterator[None]:
    """Hold the single-writer lock for the duration of the block."""
    index_dir.mkdir(parents=True, exist_ok=True)
    path = index_dir / LOCK_FILE
    info = {"pid": os.getpid(), "started_at": datetime.now(UTC).isoformat()}
    try:
        with path.open("x", encoding="utf-8") as handle:
            json.dump(info, handle)
    except FileExistsError:
        raise IndexLockedError(_describe_lock(path)) from None
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def _describe_lock(path: Path) -> str:
    info = _read_lock(path)
    if info is None:
        return (
            "An ingestion lock exists but cannot be read. If no ingestion is running, "
            f"clear it with `{CLEAR_LOCK_HINT}`."
        )
    if _process_running(info.pid):
        return (
            f"Another ingestion is running (process {info.pid}, started {info.started_at}). "
            "Wait for it to finish."
        )
    return (
        f"A previous ingestion (process {info.pid}, started {info.started_at}) stopped "
        f"without releasing its lock. Clear it with `{CLEAR_LOCK_HINT}` and try again."
    )


def clear_stale_lock(index_dir: Path) -> str:
    """Remove the lock if the process that took it is gone. Returns what happened."""
    path = index_dir / LOCK_FILE
    if not path.exists():
        return "No ingestion lock found."
    info = _read_lock(path)
    if info is not None and _process_running(info.pid):
        raise IndexLockedError(
            f"The lock belongs to a running process ({info.pid}); not removing it."
        )
    path.unlink(missing_ok=True)
    return "Removed a stale ingestion lock."


# --- Chroma -------------------------------------------------------------------------


def _open_client(build: Path) -> ClientAPI:
    return chromadb.PersistentClient(
        path=str(build / "chroma"),
        settings=ChromaSettings(anonymized_telemetry=False, allow_reset=False),
    )


def _close_client(client: ClientAPI) -> None:
    """Release this client's hold on its files so the folder can be deleted (needed on Windows).

    Chroma shares one store per folder between clients and stops it when the last one closes.
    """
    if isinstance(client, Client):
        client.close()


def _metadata(chunk: Chunk, embed_hash: str) -> dict[str, str | int]:
    return {
        "source": chunk.source,
        "heading": chunk.heading,
        "position": chunk.position,
        "embed_hash": embed_hash,
    }


def _chunk_from_record(chunk_id: str, document: str | None, metadata: Any) -> Chunk:
    try:
        return Chunk(
            id=chunk_id,
            text=document or "",
            source=metadata["source"],
            heading=metadata["heading"],
            position=metadata["position"],
        )
    except (KeyError, TypeError, ValidationError) as err:
        raise IndexStoreError(f"Index record {chunk_id} is invalid. {REBUILD_HINT}") from err


def _iter_records(collection: Collection, include: list[Any]) -> Iterator[dict[str, Any]]:
    """All records of a collection, read in bounded pages."""
    offset = 0
    while True:
        page = collection.get(include=include, limit=_READ_PAGE, offset=offset)
        ids = page["ids"]
        if not ids:
            return
        documents, metadatas, embeddings = page["documents"], page["metadatas"], page["embeddings"]
        for i, chunk_id in enumerate(ids):
            yield {
                "id": chunk_id,
                "document": documents[i] if documents is not None else None,
                "metadata": metadatas[i] if metadatas is not None else None,
                "embedding": embeddings[i] if embeddings is not None else None,
            }
        offset += len(ids)


class ChunkIndex:
    """A validated, read-only view of one index build. Close it when done."""

    def __init__(self, build: Path, manifest: IndexManifest) -> None:
        self.manifest = manifest
        self.name = build.name
        self._client = _open_client(build)
        try:
            self._collection = self._client.get_collection(COLLECTION_NAME)
        except Exception as err:  # Chroma raises several types for a missing collection
            _close_client(self._client)
            raise IndexStoreError(
                f"The index data is missing or corrupted. {REBUILD_HINT}"
            ) from err

    def count(self) -> int:
        return self._collection.count()

    def chunks(self) -> list[Chunk]:
        """Every chunk in the index, ordered by source and position."""
        records = _iter_records(self._collection, ["documents", "metadatas"])
        result = [_chunk_from_record(r["id"], r["document"], r["metadata"]) for r in records]
        return sorted(result, key=lambda c: (c.source, c.position))

    def stored_vectors(self, chunks: Sequence[Chunk]) -> dict[str, list[float]]:
        """Vectors already stored for these chunks, only where the embedded input is unchanged."""
        wanted = {chunk.id: input_hash(document_input(chunk)) for chunk in chunks}
        found = self._collection.get(ids=list(wanted), include=["embeddings", "metadatas"])
        embeddings = found["embeddings"]
        metadatas = found["metadatas"]
        if embeddings is None or metadatas is None:
            return {}
        reusable: dict[str, list[float]] = {}
        for chunk_id, vector, metadata in zip(found["ids"], embeddings, metadatas, strict=True):
            if metadata is not None and metadata.get("embed_hash") == wanted.get(chunk_id):
                reusable[chunk_id] = [float(x) for x in vector]
        return reusable

    def nearest(self, vector: Sequence[float], k: int) -> list[tuple[Chunk, float]]:
        """The `k` chunks closest to `vector`, as (chunk, cosine similarity), best first.

        Equal scores are ordered by chunk ID so results never depend on storage order.
        """
        if k <= 0:
            raise ValueError("k must be positive")
        if len(vector) != self.manifest.embedding_dimension:
            raise IndexStoreError(
                f"Query vector has dimension {len(vector)}, the index expects "
                f"{self.manifest.embedding_dimension}. {REBUILD_HINT}"
            )
        query: list[Sequence[float] | Sequence[int]] = [list(vector)]
        found = self._collection.query(
            query_embeddings=query,
            n_results=min(k, self.manifest.chunk_count),
            include=["documents", "metadatas", "distances"],
        )
        documents, metadatas, distances = found["documents"], found["metadatas"], found["distances"]
        if documents is None or metadatas is None or distances is None:
            raise IndexStoreError(f"The index returned an incomplete result. {REBUILD_HINT}")
        hits = [
            # Chroma's cosine distance is 1 - cosine similarity.
            (_chunk_from_record(chunk_id, document, metadata), 1.0 - float(distance))
            for chunk_id, document, metadata, distance in zip(
                found["ids"][0], documents[0], metadatas[0], distances[0], strict=True
            )
        ]
        return sorted(hits, key=lambda hit: (-hit[1], hit[0].id))

    def close(self) -> None:
        _close_client(self._client)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def open_index(index_dir: Path, expected: IndexSpec | None = None) -> ChunkIndex:
    """Open the active index after checking it is complete and, if given, matches `expected`."""
    name = active_build_name(index_dir)
    if name is None:
        raise IndexStoreError(
            f"No index found in '{index_dir}'. Build it with `python -m rag.ingest`."
        )
    build = _builds_root(index_dir) / name
    if not build.is_dir():
        raise IndexStoreError(f"The active index is missing. {REBUILD_HINT}")
    manifest = _read_manifest(build)
    if expected is not None:
        differences = spec_mismatches(manifest, expected)
        if differences:
            raise IndexStoreError(
                "The index was built with different settings or documents "
                f"({', '.join(differences)}). {REBUILD_HINT}"
            )
    index = ChunkIndex(build, manifest)
    stored = index.count()
    if stored != manifest.chunk_count:
        index.close()
        raise IndexStoreError(
            f"The index holds {stored} chunks but its manifest records "
            f"{manifest.chunk_count}. {REBUILD_HINT}"
        )
    return index


# --- building ---------------------------------------------------------------------


@dataclass(frozen=True)
class BuildResult:
    name: str
    chunk_count: int
    embedded: int
    reused: int
    previous: str | None


def _batches(items: Sequence[Chunk], size: int) -> Iterator[Sequence[Chunk]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _reuse_source(index_dir: Path, embedder: Embedder) -> ChunkIndex | None:
    """The active index if its vectors can be reused with this embedder, else None."""
    try:
        index = open_index(index_dir)
    except IndexStoreError as err:
        if active_build_name(index_dir) is not None:
            logger.warning("Not reusing vectors from the active index: %s", err)
        return None
    if _embeddings_compatible(index.manifest, embedder):
        return index
    index.close()
    return None


def _fill(
    collection: Collection,
    chunks: Sequence[Chunk],
    embedder: Embedder,
    source: ChunkIndex | None,
    batch_size: int,
) -> tuple[int, int]:
    """Add every chunk with its vector; return (embedded, reused) counts."""
    embedded = reused = 0
    for batch in _batches(chunks, batch_size):
        inputs = [document_input(chunk) for chunk in batch]
        stored = source.stored_vectors(batch) if source is not None else {}
        missing = [i for i, chunk in enumerate(batch) if chunk.id not in stored]
        fresh: list[list[float]] = []
        if missing:
            try:
                fresh = embedder.embed_documents([inputs[i] for i in missing])
            except EmbeddingError:
                raise
            except Exception as err:  # a model failure of any kind must stop the build cleanly
                raise EmbeddingError(f"Embedding failed: {type(err).__name__}: {err}") from err
            validate_vectors(fresh, len(missing), embedder.dimension)
        vectors = [stored.get(chunk.id) for chunk in batch]
        for i, vector in zip(missing, fresh, strict=True):
            vectors[i] = vector
        complete: list[Sequence[float] | Sequence[int]] = [v for v in vectors if v is not None]
        validate_vectors(complete, len(batch), embedder.dimension)
        collection.add(
            ids=[chunk.id for chunk in batch],
            embeddings=complete,
            documents=[chunk.text for chunk in batch],
            metadatas=[
                _metadata(chunk, input_hash(text))
                for chunk, text in zip(batch, inputs, strict=True)
            ],
        )
        embedded += len(missing)
        reused += len(batch) - len(missing)
    return embedded, reused


def _validate_build(collection: Collection, chunks: Sequence[Chunk], dimension: int) -> None:
    """Check the stored index matches the chunks exactly before it can become active."""
    expected = {chunk.id: chunk for chunk in chunks}
    if collection.count() != len(expected):
        raise IndexStoreError(
            f"Index validation failed: stored {collection.count()} chunks, "
            f"expected {len(expected)}."
        )
    seen: set[str] = set()
    for record in _iter_records(collection, ["documents", "metadatas", "embeddings"]):
        chunk_id = record["id"]
        if chunk_id not in expected or chunk_id in seen:
            raise IndexStoreError(f"Index validation failed: unexpected chunk {chunk_id}.")
        seen.add(chunk_id)
        if (
            _chunk_from_record(chunk_id, record["document"], record["metadata"])
            != expected[chunk_id]
        ):
            raise IndexStoreError(f"Index validation failed: chunk {chunk_id} was stored wrongly.")
        vector = record["embedding"]
        if vector is None or len(vector) != dimension:
            raise IndexStoreError(f"Index validation failed: chunk {chunk_id} has a bad vector.")
    if seen != expected.keys():
        raise IndexStoreError("Index validation failed: some chunks are missing.")


def _prune(index_dir: Path, keep: set[str]) -> None:
    for name in _build_names(index_dir):
        if name not in keep:
            _remove_build(_builds_root(index_dir) / name)


def build_index(
    index_dir: Path,
    chunks: Sequence[Chunk],
    spec: IndexSpec,
    embedder: Embedder,
    batch_size: int,
) -> BuildResult:
    """Build a new index from `chunks`, validate it, then make it the active one.

    Vectors of chunks whose embedded input is unchanged are copied from the active
    index instead of being computed again. The previous index is kept for rollback;
    older builds are deleted.
    """
    if not chunks:
        raise IndexStoreError("There are no chunks to index. Check DATA_DIR and exclude.txt.")
    if batch_size <= 0:
        raise ValueError("batch size must be positive")
    if len({chunk.id for chunk in chunks}) != len(chunks):
        raise IndexStoreError("Chunk IDs are not unique; refusing to build the index.")
    if (embedder.model_name, embedder.revision) != (spec.embedding_model, spec.embedding_revision):
        raise IndexStoreError(
            f"The embedder ({embedder.model_name} at {embedder.revision}) does not match the "
            f"configured model ({spec.embedding_model} at {spec.embedding_revision})."
        )

    with ingest_lock(index_dir):
        previous = active_build_name(index_dir)
        name = _new_build_name()
        build = _builds_root(index_dir) / name
        build.mkdir(parents=True)
        source = _reuse_source(index_dir, embedder)
        client = _open_client(build)
        try:
            collection = client.create_collection(
                COLLECTION_NAME,
                embedding_function=None,
                configuration=CreateCollectionConfiguration(
                    hnsw=CreateHNSWConfiguration(space=DISTANCE)
                ),
            )
            embedded, reused = _fill(collection, chunks, embedder, source, batch_size)
            _validate_build(collection, chunks, embedder.dimension)
            manifest = IndexManifest(
                **spec.model_dump(),
                embedding_dimension=embedder.dimension,
                chunk_count=len(chunks),
                built_at=datetime.now(UTC),
            )
            _write_manifest(build, manifest)
        except BaseException:
            _close_client(client)
            if source is not None:
                source.close()
            _remove_build(build)
            raise
        _close_client(client)
        if source is not None:
            source.close()

        try:
            _switch_active(index_dir, name)
        except BaseException:
            _remove_build(build)
            raise
        _prune(index_dir, keep={name, previous} if previous else {name})
    return BuildResult(
        name=name, chunk_count=len(chunks), embedded=embedded, reused=reused, previous=previous
    )


def rollback(index_dir: Path) -> str:
    """Make the newest complete build older than the active one active again."""
    with ingest_lock(index_dir):
        active = active_build_name(index_dir)
        candidates = [n for n in _build_names(index_dir) if active is None or n < active]
        for name in reversed(candidates):
            build = _builds_root(index_dir) / name
            try:
                manifest = _read_manifest(build)
                with ChunkIndex(build, manifest) as index:
                    if index.count() != manifest.chunk_count:
                        continue
            except IndexStoreError:
                continue
            _switch_active(index_dir, name)
            return name
    raise IndexStoreError(f"No earlier complete index to roll back to. {REBUILD_HINT}")


# --- archives: publishing a build and installing a published one ----------------------


def _spec_of(manifest: IndexSpec) -> IndexSpec:
    return IndexSpec(**{name: getattr(manifest, name) for name in IndexSpec.model_fields})


def spec_tag(spec: IndexSpec) -> str:
    """A name for the only index that matches `spec`, used as the release tag."""
    digest = hashlib.sha256(_spec_of(spec).model_dump_json().encode()).hexdigest()
    return f"index-{digest[:16]}"


def export_active(index_dir: Path, archive: Path) -> IndexManifest:
    """Write the active build to a .tar.gz archive and return its manifest."""
    with open_index(index_dir) as index:
        name, manifest = index.name, index.manifest
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(_builds_root(index_dir) / name, arcname=name)
    return manifest


def install_archive(archive: Path, index_dir: Path, expected: IndexSpec) -> str:
    """Unpack a published build, check it matches `expected`, and make it active."""
    with ingest_lock(index_dir):
        previous = active_build_name(index_dir)
        staging = index_dir / f"install-{secrets.token_hex(4)}"
        try:
            name = _unpack(archive, staging)
            manifest = _read_manifest(staging / name)
            differences = spec_mismatches(manifest, expected)
            if differences:
                raise IndexStoreError(
                    f"The downloaded index does not match ({', '.join(differences)})."
                )
            target = _builds_root(index_dir) / name
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staging / name, target)
            with ChunkIndex(target, manifest) as index:
                if index.count() != manifest.chunk_count:
                    raise IndexStoreError("The downloaded index is incomplete.")
            _switch_active(index_dir, name)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        _prune(index_dir, keep={name, previous} if previous else {name})
    return name


def _unpack(archive: Path, destination: Path) -> str:
    """Extract an archive holding exactly one build folder; return the folder's name."""
    try:
        with tarfile.open(archive, "r:gz") as tar:
            roots = {Path(member.name).parts[0] for member in tar.getmembers()}
            name = roots.pop() if len(roots) == 1 else ""
            if not _BUILD_NAME.match(name):
                raise IndexStoreError("The archive is not an index build.")
            # The "data" filter refuses absolute paths, ".." and links leaving the folder.
            tar.extractall(destination, filter="data")
    except (tarfile.TarError, OSError, EOFError) as err:
        raise IndexStoreError(f"The index archive is damaged: {type(err).__name__}") from err
    return name
