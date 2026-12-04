"""Load Markdown files from the data folder and turn them into chunks.

Embedding and index storage arrive in Phase 3.

Run `python -m rag.ingest` from the project folder to see what would be indexed.
"""

import fnmatch
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from rag.chunking import chunk_document, prepare_document, validate_chunking
from rag.config import (
    DEFAULT_MAX_FILE_BYTES,
    DEFAULT_MAX_FILES,
    ConfigError,
    Settings,
    get_settings,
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


def _read_text(path: Path, max_bytes: int) -> str:
    """Read a UTF-8 file, raising ValueError with a short reason when it cannot be used."""
    try:
        size = path.stat().st_size
        if size > max_bytes:
            raise ValueError(f"larger than {max_bytes} bytes")
        data = path.read_bytes()
    except OSError as err:
        raise ValueError(f"could not be read ({type(err).__name__})") from err
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as err:
        raise ValueError("not valid UTF-8") from err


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
    if not data_dir.is_dir():
        raise IngestError(f"Data folder '{data_dir}' does not exist. Set DATA_DIR or create it.")
    root = data_dir.resolve()
    patterns = (*read_exclude_file(root), *exclude_patterns)
    files, excluded, skipped = _find_markdown_files(root, patterns, max_files)

    chunks: list[Chunk] = []
    loaded: list[str] = []
    empty: list[str] = []
    front_matter: list[str] = []
    for source, path in files:
        try:
            raw = _read_text(path, max_file_bytes)
        except ValueError as err:
            skipped.append(SkippedFile(source, str(err)))
            logger.warning("Skipped %s: %s", source, err)
            continue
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
        excluded=tuple(excluded),
        skipped=tuple(sorted(skipped, key=lambda s: s.source)),
        front_matter_removed=tuple(front_matter),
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


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    try:
        report = build_chunks_from_settings(get_settings())
    except (ConfigError, IngestError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    print(summarize(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
