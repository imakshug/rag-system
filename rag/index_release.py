"""Publish a built index as a release archive, and install the one matching this code.

Each index is published under a tag derived from its spec (documents, model,
chunking), so a host downloads only an index that matches its own code and
documents, never a stale one.

    python -m rag.index_release export dist/index.tar.gz   write the archive, print the tag
    python -m rag.index_release download                   install the matching index
    python -m rag.index_release tag                        print the tag the current code expects
"""

import argparse
import logging
import sys
import tempfile
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path

from rag.config import ConfigError, Settings, get_settings
from rag.index import IndexStoreError, export_active, install_archive, open_index, spec_tag
from rag.ingest import IngestError, current_spec

ARCHIVE_NAME = "index.tar.gz"
MAX_ARCHIVE_BYTES = 200 * 2**20
_ALLOWED_SCHEMES = ("https://", "file:")

logger = logging.getLogger(__name__)


def release_url(settings: Settings) -> str:
    """Download link of the index that matches the current documents and settings."""
    tag = spec_tag(current_spec(settings))
    return f"{settings.index_release_url.rstrip('/')}/{tag}/{ARCHIVE_NAME}"


def download(url: str, destination: Path, timeout: float) -> None:
    """Save `url` to `destination`, refusing other schemes and oversized files."""
    if not url.startswith(_ALLOWED_SCHEMES):
        raise IndexStoreError("INDEX_RELEASE_URL must start with https:// (or file: in tests).")
    try:
        # Scheme checked above, so the audit warning does not apply.
        with (
            urllib.request.urlopen(url, timeout=timeout) as response,  # noqa: S310
            destination.open("wb") as out,
        ):
            total = 0
            while block := response.read(1 << 20):
                total += len(block)
                if total > MAX_ARCHIVE_BYTES:
                    raise IndexStoreError(
                        f"The index archive is larger than {MAX_ARCHIVE_BYTES} bytes."
                    )
                out.write(block)
    except urllib.error.HTTPError as err:
        if err.code == 404:
            raise IndexStoreError(
                "No published index matches these documents and settings. Run the "
                "'Build index' workflow on GitHub, or build locally with `python -m rag.ingest`."
            ) from err
        raise IndexStoreError(f"Downloading the index failed: HTTP {err.code}.") from err
    except (urllib.error.URLError, TimeoutError, OSError) as err:
        reason = getattr(err, "reason", err)
        raise IndexStoreError(f"Downloading the index failed: {reason}.") from err


def ensure_index(settings: Settings) -> str:
    """Make sure a matching index is active, downloading it if needed. Returns what happened."""
    spec = current_spec(settings)
    try:
        with open_index(settings.index_dir, spec):
            return "local index"
    except IndexStoreError as err:
        if not settings.index_release_url:
            raise IndexStoreError(
                f"{err} Downloading is disabled (INDEX_RELEASE_URL is empty)."
            ) from err
        logger.info("No usable local index (%s); downloading the published one.", err)
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=settings.index_dir) as folder:
        archive = Path(folder) / ARCHIVE_NAME
        download(release_url(settings), archive, settings.request_timeout_seconds)
        name = install_archive(archive, settings.index_dir, spec)
    return f"downloaded {name}"


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(prog="python -m rag.index_release")
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="write the active index to an archive")
    export.add_argument("archive", type=Path)
    commands.add_parser("download", help="install the published index matching this code")
    commands.add_parser("tag", help="print the release tag the current code expects")
    args = parser.parse_args(argv)
    try:
        settings = get_settings()
        if args.command == "export":
            spec = current_spec(settings)
            with open_index(settings.index_dir, spec):
                pass  # refuse to publish an index that does not match the documents
            manifest = export_active(settings.index_dir, args.archive)
            print(f"tag={spec_tag(spec)}")
            print(f"chunks={manifest.chunk_count}")
        elif args.command == "tag":
            print(f"tag={spec_tag(current_spec(settings))}")
        else:
            print(ensure_index(settings))
    except (ConfigError, IngestError, IndexStoreError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
