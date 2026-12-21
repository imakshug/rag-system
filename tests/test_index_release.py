"""Hosting check tests: exporting, publishing and installing prebuilt indexes."""

import io
import tarfile
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path

import pytest
from fakes import FakeEmbedder

import rag.index_release
from rag.config import Settings, load_settings
from rag.index import (
    BUILDS_DIR,
    LOCK_FILE,
    IndexStoreError,
    active_build_name,
    export_active,
    install_archive,
    open_index,
    spec_tag,
)
from rag.index_release import ARCHIVE_NAME, download, ensure_index, main, release_url
from rag.ingest import build_index_from_settings, current_spec


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    data = tmp_path / "data"
    write(data / "intro.md", "# Intro\n\nWelcome to the guide.\n")
    write(data / "paths.md", "# Paths\n\nPath parameters are declared.\n")
    fake = FakeEmbedder()
    return load_settings(env_file=None).model_copy(
        update={
            "data_dir": data,
            "index_dir": tmp_path / "built",
            "index_release_url": (tmp_path / "releases").as_uri(),
            "embedding_model": fake.model_name,
            "embedding_model_revision": fake.revision,
        }
    )


def publish(settings: Settings) -> Path:
    """Build an index and place its archive where `index_release_url` points."""
    build_index_from_settings(settings, FakeEmbedder())
    tag = spec_tag(current_spec(settings))
    archive = settings.index_dir.parent / "releases" / tag / ARCHIVE_NAME
    export_active(settings.index_dir, archive)
    return archive


def fresh(settings: Settings, tmp_path: Path) -> Settings:
    """The same settings with an empty index folder, as on a new host."""
    return settings.model_copy(update={"index_dir": tmp_path / "host-index"})


def test_tag_depends_on_the_spec_only(settings: Settings) -> None:
    spec = current_spec(settings)
    build_index_from_settings(settings, FakeEmbedder())

    with open_index(settings.index_dir) as index:
        assert spec_tag(index.manifest) == spec_tag(spec)
    assert spec_tag(spec) != spec_tag(spec.model_copy(update={"chunk_size": 500}))
    assert spec_tag(spec).startswith("index-")


def test_exported_archive_installs_into_an_empty_folder(settings: Settings, tmp_path: Path) -> None:
    archive = publish(settings)
    host = fresh(settings, tmp_path)

    name = install_archive(archive, host.index_dir, current_spec(host))

    assert active_build_name(host.index_dir) == name
    with (
        open_index(settings.index_dir) as built,
        open_index(host.index_dir, current_spec(host)) as got,
    ):
        assert got.chunks() == built.chunks()
    assert not (host.index_dir / LOCK_FILE).exists()
    assert {p.name for p in host.index_dir.iterdir()} == {"ACTIVE", BUILDS_DIR}


def test_archive_for_other_documents_is_refused(settings: Settings, tmp_path: Path) -> None:
    archive = publish(settings)
    host = fresh(settings, tmp_path)
    write(host.data_dir / "intro.md", "# Intro\n\nEdited.\n")

    with pytest.raises(IndexStoreError, match="corpus_fingerprint"):
        install_archive(archive, host.index_dir, current_spec(host))
    assert active_build_name(host.index_dir) is None


def _tar(path: Path, members: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


@pytest.mark.parametrize(
    "members",
    [
        {"not-a-build/manifest.json": b"{}"},
        {"20261204T182401514390Z-858a30c6/x": b"", "other/y": b""},
        {"20261204T182401514390Z-858a30c6/../../escape.txt": b"x"},
    ],
)
def test_archives_that_are_not_a_single_build_are_refused(
    settings: Settings, tmp_path: Path, members: dict[str, bytes]
) -> None:
    archive = _tar(tmp_path / "bad.tar.gz", members)

    with pytest.raises(IndexStoreError):
        install_archive(archive, tmp_path / "host", current_spec(settings))
    assert not (tmp_path / "escape.txt").exists()
    assert active_build_name(tmp_path / "host") is None


def test_damaged_archive_is_refused(settings: Settings, tmp_path: Path) -> None:
    archive = tmp_path / "broken.tar.gz"
    archive.write_bytes(b"not a tar file")

    with pytest.raises(IndexStoreError, match="damaged"):
        install_archive(archive, tmp_path / "host", current_spec(settings))


# --- ensure_index and download ---------------------------------------------------------


def test_ensure_index_uses_a_matching_local_index(settings: Settings) -> None:
    build_index_from_settings(settings, FakeEmbedder())

    assert ensure_index(settings) == "local index"


def test_ensure_index_downloads_the_matching_release(settings: Settings, tmp_path: Path) -> None:
    publish(settings)
    host = fresh(settings, tmp_path)

    assert ensure_index(host).startswith("downloaded ")
    assert ensure_index(host) == "local index"
    assert {p.name for p in host.index_dir.iterdir()} == {"ACTIVE", BUILDS_DIR}


def test_missing_release_gives_instructions(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def not_found(url: str, timeout: float) -> None:
        raise urllib.error.HTTPError(url, 404, "Not Found", Message(), None)

    monkeypatch.setattr(urllib.request, "urlopen", not_found)
    host = fresh(settings, tmp_path).model_copy(update={"index_release_url": "https://x.test/r"})

    with pytest.raises(IndexStoreError, match="Build index"):
        ensure_index(host)


def test_download_can_be_disabled(settings: Settings, tmp_path: Path) -> None:
    host = fresh(settings, tmp_path).model_copy(update={"index_release_url": ""})

    with pytest.raises(IndexStoreError, match="INDEX_RELEASE_URL is empty"):
        ensure_index(host)


def test_release_url_names_the_tag_and_archive(settings: Settings) -> None:
    url = release_url(settings.model_copy(update={"index_release_url": "https://example.org/r/"}))

    assert url == f"https://example.org/r/{spec_tag(current_spec(settings))}/{ARCHIVE_NAME}"


def test_download_refuses_other_schemes(tmp_path: Path) -> None:
    with pytest.raises(IndexStoreError, match="https://"):
        download("http://example.org/index.tar.gz", tmp_path / "a", timeout=1)


def test_download_stops_at_the_size_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "big.bin"
    source.write_bytes(b"x" * 2048)
    monkeypatch.setattr(rag.index_release, "MAX_ARCHIVE_BYTES", 1024)

    with pytest.raises(IndexStoreError, match="larger than 1024"):
        download(source.as_uri(), tmp_path / "out", timeout=1)


def test_command_line_exports_and_downloads(
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    build_index_from_settings(settings, FakeEmbedder())
    tag = spec_tag(current_spec(settings))
    archive = tmp_path / "releases" / tag / ARCHIVE_NAME
    monkeypatch.setattr(rag.index_release, "get_settings", lambda: settings)

    assert main(["tag"]) == 0
    assert capsys.readouterr().out.strip() == f"tag={tag}"
    assert main(["export", str(archive)]) == 0
    assert f"tag={tag}" in capsys.readouterr().out

    host = fresh(settings, tmp_path)
    monkeypatch.setattr(rag.index_release, "get_settings", lambda: host)
    assert main(["download"]) == 0
    assert "downloaded" in capsys.readouterr().out
