"""Load Markdown files from the data folder, chunk them and build the vector index.

From the project folder:

    python -m rag.ingest                     build the index (reuses unchanged vectors)
    python -m rag.ingest --dry-run           only report files and chunks
    python -m rag.ingest --rollback          switch back to the previous index
    python -m rag.ingest --clear-stale-lock  remove the lock left by a crashed run
"""

import argparse
import fnmatch
import hashlib
import logging
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from rag.chunking import CHUNKING_VERSION, chunk_document, prepare_document, validate_chunking
from rag.config import (
    DEFAULT_MAX_FILE_BYTES,
    DEFAULT_MAX_FILES,
    ConfigError,
    Settings,
    get_settings,
)
from rag.embedding import EMBEDDING_FORMAT_VERSION, Embedder, EmbeddingError, load_embedder
from rag.index import (
    BuildResult,
    IndexSpec,
    IndexStoreError,
    build_index,
    clear_stale_lock,
    rollback,
)
from rag.models import Chunk

logger = logging.getLogger(__name__)

EXCLUDE_FILE = "exclude.txt"
"""Optional file at the root of the data folder listing patterns to leave out."""


class IngestError(RuntimeError):
    """Raised when ingestion cannot run at all, as opposed to one file failing."""


@dataclass(frozen=True)
class SkippedFile:
    source: str
    reason: str


@dataclass(frozen=True)
class IngestReport:
    """What was read, what was left out and why, and the resulting chunks."""

    chunks: tuple[Chunk, ...]
    loaded: tuple[str, ...]
    empty: tuple[str, ...]
    excluded: tuple[str, ...]
    skipped: tuple[SkippedFile, ...]
    front_matter_removed: tuple[str, ...]
    exclude_patterns: tuple[str, ...]
    corpus_fingerprint: str


@dataclass(frozen=True)
class _Corpus:
    """Files that were read successfully, plus what was left out."""

    documents: list[tuple[str, str]]  # (source, text)
    excluded: list[str]
    skipped: list[SkippedFile]
    patterns: tuple[str, ...]
    fingerprint: str


def read_exclude_file(root: Path) -> tuple[str, ...]:
    """Patterns from `<root>/exclude.txt`, or none if the file does not exist."""
    path = root / EXCLUDE_FILE
    if not path.is_file():
        return ()
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as err:
        raise IngestError(f"Could not read {EXCLUDE_FILE}: {type(err).__name__}") from err
    lines = (line.strip() for line in text.splitlines())
    return tuple(line for line in lines if line and not line.startswith("#"))


def _is_excluded(source: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch.fnmatchcase(source, pattern) for pattern in patterns)


def _find_markdown_files(
    root: Path, patterns: Sequence[str], max_files: int
) -> tuple[list[tuple[str, Path]], list[str], list[SkippedFile]]:
    """Return (source, path) pairs to read, excluded sources and rejected files, sorted."""
    selected: list[tuple[str, Path]] = []
    excluded: list[str] = []
    skipped: list[SkippedFile] = []
    for path in sorted(root.rglob("*.md"), key=lambda p: p.relative_to(root).as_posix()):
        source = path.relative_to(root).as_posix()
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            skipped.append(SkippedFile(source, "points outside the data folder"))
        elif not path.is_file():
            continue
        elif _is_excluded(source, patterns):
            excluded.append(source)
        else:
            selected.append((source, path))
    if len(selected) > max_files:
        raise IngestError(
            f"Found {len(selected)} Markdown files, more than the limit of {max_files}. "
            "Raise MAX_FILES or add patterns to exclude.txt."
        )
    return selected, excluded, skipped


def _read_file(path: Path, max_bytes: int) -> tuple[bytes, str]:
    """Read a UTF-8 file, raising ValueError with a short reason when it cannot be used."""
    try:
        size = path.stat().st_size
        if size > max_bytes:
            raise ValueError(f"larger than {max_bytes} bytes")
        data = path.read_bytes()
    except OSError as err:
        raise ValueError(f"could not be read ({type(err).__name__})") from err
    try:
        return data, data.decode("utf-8")
    except UnicodeDecodeError as err:
        raise ValueError("not valid UTF-8") from err


def _load_corpus(
    data_dir: Path, exclude_patterns: Sequence[str], max_files: int, max_file_bytes: int
) -> _Corpus:
    """Read every usable Markdown file and fingerprint the set (paths and exact bytes)."""
    if not data_dir.is_dir():
        raise IngestError(f"Data folder '{data_dir}' does not exist. Set DATA_DIR or create it.")
    root = data_dir.resolve()
    patterns = (*read_exclude_file(root), *exclude_patterns)
    files, excluded, skipped = _find_markdown_files(root, patterns, max_files)
    digest = hashlib.sha256()
    documents: list[tuple[str, str]] = []
    for source, path in files:
        try:
            data, text = _read_file(path, max_file_bytes)
        except ValueError as err:
            skipped.append(SkippedFile(source, str(err)))
            logger.warning("Skipped %s: %s", source, err)
            continue
        name = source.encode()
        for part in (name, data):
            digest.update(len(part).to_bytes(8, "big"))
            digest.update(part)
        documents.append((source, text))
    return _Corpus(
        documents=documents,
        excluded=excluded,
        skipped=sorted(skipped, key=lambda s: s.source),
        patterns=patterns,
        fingerprint=digest.hexdigest(),
    )


def build_chunks(
    data_dir: Path,
    *,
    chunk_size: int,
    chunk_overlap: int,
    exclude_patterns: Sequence[str] = (),
    max_files: int = DEFAULT_MAX_FILES,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> IngestReport:
    """Load every Markdown file under `data_dir` and split it into chunks.

    Files matching `<data_dir>/exclude.txt` or `exclude_patterns` are left out and
    reported. A file that cannot be used is reported in `skipped` and does not stop
    the run. Raises IngestError when the folder is missing or holds too many files.
    """
    validate_chunking(chunk_size, chunk_overlap)
    corpus = _load_corpus(data_dir, exclude_patterns, max_files, max_file_bytes)

    chunks: list[Chunk] = []
    loaded: list[str] = []
    empty: list[str] = []
    front_matter: list[str] = []
    for source, raw in corpus.documents:
        document = prepare_document(raw)
        if document.front_matter:
            front_matter.append(source)
        file_chunks = chunk_document(source, document.body, chunk_size, chunk_overlap)
        loaded.append(source)
        if not file_chunks:
            empty.append(source)
        chunks.extend(file_chunks)

    ids = [chunk.id for chunk in chunks]
    if len(ids) != len(set(ids)):
        raise IngestError("Duplicate chunk IDs were generated; this is a bug in chunking.")

    return IngestReport(
        chunks=tuple(chunks),
        loaded=tuple(loaded),
        empty=tuple(empty),
        excluded=tuple(corpus.excluded),
        skipped=tuple(corpus.skipped),
        front_matter_removed=tuple(front_matter),
        exclude_patterns=corpus.patterns,
        corpus_fingerprint=corpus.fingerprint,
    )


def build_chunks_from_settings(settings: Settings) -> IngestReport:
    """Run `build_chunks` with the configured folder, chunk sizes and limits."""
    return build_chunks(
        settings.data_dir,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        exclude_patterns=settings.exclude_patterns,
        max_files=settings.max_files,
        max_file_bytes=settings.max_file_bytes,
    )


def _spec(settings: Settings, patterns: tuple[str, ...], fingerprint: str) -> IndexSpec:
    return IndexSpec(
        corpus_fingerprint=fingerprint,
        embedding_model=settings.embedding_model,
        embedding_revision=settings.embedding_model_revision,
        embedding_format_version=EMBEDDING_FORMAT_VERSION,
        chunking_version=CHUNKING_VERSION,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        exclude_patterns=patterns,
    )


def current_spec(settings: Settings) -> IndexSpec:
    """What a freshly built index would record, without chunking or embedding anything.

    Compare it with an index's manifest (`open_index(index_dir, current_spec(settings))`)
    to detect an index built from other documents or settings.
    """
    corpus = _load_corpus(
        settings.data_dir, settings.exclude_patterns, settings.max_files, settings.max_file_bytes
    )
    return _spec(settings, corpus.patterns, corpus.fingerprint)


def build_index_from_settings(
    settings: Settings, embedder: Embedder | None = None
) -> tuple[IngestReport, BuildResult]:
    """Chunk the corpus and build a new active index. Loads the configured model if needed."""
    report = build_chunks_from_settings(settings)
    if embedder is None:
        embedder = load_embedder(
            settings.embedding_model,
            settings.embedding_model_revision,
            settings.embedding_batch_size,
        )
    spec = _spec(settings, report.exclude_patterns, report.corpus_fingerprint)
    result = build_index(
        settings.index_dir, report.chunks, spec, embedder, settings.embedding_batch_size
    )
    return report, result


def summarize(report: IngestReport) -> str:
    """Human-readable summary of an ingestion run."""
    lengths = [len(chunk.text) for chunk in report.chunks]
    lines = [
        f"Files loaded:    {len(report.loaded)}",
        f"Files excluded:  {len(report.excluded)}",
        f"Files skipped:   {len(report.skipped)}",
        f"Empty files:     {len(report.empty)}",
        f"Front matter removed from: {len(report.front_matter_removed)} file(s)",
        f"Chunks:          {len(report.chunks)}",
    ]
    if lengths:
        average = sum(lengths) / len(lengths)
        lines.append(
            f"Chunk length:    min {min(lengths)}, average {average:.0f}, max {max(lengths)}"
        )
    lines += [f"  excluded: {source}" for source in report.excluded]
    lines += [f"  skipped:  {item.source} ({item.reason})" for item in report.skipped]
    lines += [f"  empty:    {source}" for source in report.empty]
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m rag.ingest", description="Build the search index from DATA_DIR."
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--dry-run", action="store_true", help="report files and chunks without building"
    )
    action.add_argument(
        "--rollback", action="store_true", help="make the previous index active again"
    )
    action.add_argument(
        "--clear-stale-lock",
        action="store_true",
        help="remove the lock left behind by an ingestion that crashed",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    args = _parse_args(argv)
    try:
        settings = get_settings()
        if args.clear_stale_lock:
            print(clear_stale_lock(settings.index_dir))
        elif args.rollback:
            print(f"Active index is now {rollback(settings.index_dir)}.")
        elif args.dry_run:
            print(summarize(build_chunks_from_settings(settings)))
        else:
            started = time.perf_counter()
            report, result = build_index_from_settings(settings)
            print(summarize(report))
            print(
                f"Index:           {result.name} is now active "
                f"({result.embedded} chunks embedded, {result.reused} reused, "
                f"{time.perf_counter() - started:.1f} s)"
            )
    except (ConfigError, IngestError, IndexStoreError, EmbeddingError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
