"""Phase 3 tests: Chroma storage, manifests, build-then-switch, rollback and the writer lock."""

import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import chromadb
import pytest
from chromadb.config import Settings as ChromaSettings
from fakes import FakeEmbedder

import rag.index
from rag.config import Settings, load_settings
from rag.embedding import EmbeddingError
from rag.index import (
    ACTIVE_FILE,
    BUILDS_DIR,
    LOCK_FILE,
    MANIFEST_FILE,
    IndexLockedError,
    IndexSpec,
    IndexStoreError,
    active_build_name,
    build_index,
    clear_stale_lock,
    ingest_lock,
    open_index,
    rollback,
)
from rag.ingest import build_index_from_settings, current_spec
from rag.models import Chunk


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    data = tmp_path / "data"
    write(data / "intro.md", "# Intro\n\nWelcome to the guide.\n\n## Install\n\nRun pip.\n")
    write(data / "guide" / "paths.md", "# Paths\n\nPath parameters are declared.\n")
    write(data / "guide" / "query.md", "# Query\n\nQuery parameters are optional.\n")
    fake = FakeEmbedder()
    return load_settings(env_file=None).model_copy(
        update={
            "data_dir": data,
            "index_dir": tmp_path / "index",
            "embedding_batch_size": 2,
            "embedding_model": fake.model_name,
            "embedding_model_revision": fake.revision,
        }
    )


def build(settings: Settings, embedder: FakeEmbedder | None = None) -> rag.index.BuildResult:
    return build_index_from_settings(settings, embedder or FakeEmbedder())[1]


def builds(settings: Settings) -> list[str]:
    root = settings.index_dir / BUILDS_DIR
    return sorted(p.name for p in root.iterdir()) if root.is_dir() else []


def spec(**changes: object) -> IndexSpec:
    base = IndexSpec(
        corpus_fingerprint="0" * 64,
        embedding_model="fake/model",
        embedding_revision="fake-revision",
        embedding_format_version=1,
        chunking_version=1,
        chunk_size=800,
        chunk_overlap=100,
        exclude_patterns=(),
    )
    return base.model_copy(update=changes)


def chunk(text: str) -> Chunk:
    return Chunk(id="0123456789abcdef", text=text, source="a.md", heading="", position=0)


# --- building and reopening --------------------------------------------------------


def test_build_stores_every_chunk_with_metadata_and_vectors(settings: Settings) -> None:
    embedder = FakeEmbedder()
    report, result = build_index_from_settings(settings, embedder)

    with open_index(settings.index_dir, current_spec(settings)) as index:
        assert index.name == result.name
        assert index.count() == len(report.chunks) == result.chunk_count
        assert index.chunks() == sorted(report.chunks, key=lambda c: (c.source, c.position))
        vectors = index.stored_vectors(report.chunks)
    assert set(vectors) == {c.id for c in report.chunks}
    assert all(len(v) == embedder.dimension for v in vectors.values())
    assert result.embedded == len(report.chunks) and result.reused == 0


def test_manifest_records_settings_and_measurements(settings: Settings) -> None:
    report, result = build_index_from_settings(settings, FakeEmbedder(dimension=6))

    manifest = json.loads(
        (settings.index_dir / BUILDS_DIR / result.name / MANIFEST_FILE).read_text("utf-8")
    )

    assert manifest["embedding_dimension"] == 6
    assert manifest["chunk_count"] == len(report.chunks)
    assert manifest["chunk_size"] == settings.chunk_size
    assert manifest["corpus_fingerprint"] == report.corpus_fingerprint
    assert manifest["distance"] == "cosine"
    assert manifest["normalized"] is True


def test_chroma_collection_uses_cosine_distance(settings: Settings) -> None:
    result = build(settings)
    client = chromadb.PersistentClient(
        path=str(settings.index_dir / BUILDS_DIR / result.name / "chroma"),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    try:
        configuration = client.get_collection("chunks").configuration
        assert configuration["hnsw"] is not None
        assert configuration["hnsw"]["space"] == "cosine"
    finally:
        client.close()  # type: ignore[attr-defined]


def test_index_reopens_in_a_new_open_call(settings: Settings) -> None:
    build(settings)

    with open_index(settings.index_dir) as first:
        chunks = first.chunks()
    with open_index(settings.index_dir) as second:
        assert second.chunks() == chunks


def test_repeated_build_reuses_every_vector_and_adds_no_duplicates(settings: Settings) -> None:
    first = build(settings)
    embedder = FakeEmbedder()

    second = build(settings, embedder)

    assert embedder.embedded == []
    assert second.reused == first.chunk_count and second.embedded == 0
    with open_index(settings.index_dir) as index:
        assert index.count() == first.chunk_count


def test_modified_file_reembeds_only_changed_chunks_and_drops_stale_ones(
    settings: Settings,
) -> None:
    build(settings)
    write(settings.data_dir / "guide" / "query.md", "# Query\n\nQuery parameters changed.\n")
    (settings.data_dir / "guide" / "paths.md").unlink()
    embedder = FakeEmbedder()

    report, result = build_index_from_settings(settings, embedder)

    assert embedder.embedded == ["Query\n\n# Query\n\nQuery parameters changed."]
    assert result.embedded == 1
    with open_index(settings.index_dir, current_spec(settings)) as index:
        stored = index.chunks()
    assert stored == sorted(report.chunks, key=lambda c: (c.source, c.position))
    assert not any(c.source == "guide/paths.md" for c in stored)


def test_renamed_parent_heading_reembeds_chunks_whose_text_is_unchanged(
    settings: Settings,
) -> None:
    build(settings)
    write(
        settings.data_dir / "intro.md",
        "# Welcome\n\nWelcome to the guide.\n\n## Install\n\nRun pip.\n",
    )
    embedder = FakeEmbedder()

    build(settings, embedder)

    # The "## Install" chunk keeps its ID (same text) but its heading path changed.
    assert "Welcome > Install\n\n## Install\n\nRun pip." in embedder.embedded


def test_vectors_are_not_reused_from_a_different_model(settings: Settings) -> None:
    first = build(settings)
    embedder = FakeEmbedder()
    embedder.revision = "another-revision"

    result = build(
        settings.model_copy(update={"embedding_model_revision": "another-revision"}), embedder
    )

    assert result.embedded == first.chunk_count and result.reused == 0


def test_embedder_that_differs_from_the_settings_is_refused(settings: Settings) -> None:
    embedder = FakeEmbedder()
    embedder.model_name = "some/other-model"

    with pytest.raises(IndexStoreError, match="does not match the configured model"):
        build(settings, embedder)


def test_empty_corpus_is_refused_and_old_index_stays(settings: Settings) -> None:
    first = build(settings)

    with pytest.raises(IndexStoreError, match="no chunks"):
        build_index(settings.index_dir, [], spec(), FakeEmbedder(), batch_size=2)

    assert active_build_name(settings.index_dir) == first.name


def test_only_the_active_and_previous_builds_are_kept(settings: Settings) -> None:
    build(settings)
    second = build(settings)
    third = build(settings)

    assert builds(settings) == sorted([second.name, third.name])
    assert third.previous == second.name


def test_invalid_batch_size_is_rejected(settings: Settings) -> None:
    with pytest.raises(ValueError, match="batch size"):
        build_index(settings.index_dir, [chunk("text")], spec(), FakeEmbedder(), batch_size=0)


# --- failures leave the old index active ---------------------------------------------


def test_failure_while_embedding_keeps_old_index_and_cleans_up(settings: Settings) -> None:
    first = build(settings)
    write(settings.data_dir / "new.md", "# New\n\nNew page.\n")

    with pytest.raises(EmbeddingError, match="simulated"):
        build(settings, FakeEmbedder(fail_after=0))

    assert active_build_name(settings.index_dir) == first.name
    assert builds(settings) == [first.name]
    assert not (settings.index_dir / LOCK_FILE).exists()
    with open_index(settings.index_dir) as index:
        assert index.count() == first.chunk_count


def test_failure_after_build_before_switch_keeps_old_index(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = build(settings)

    def broken_switch(index_dir: Path, name: str) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(rag.index, "_switch_active", broken_switch)
    with pytest.raises(OSError, match="disk full"):
        build(settings)

    assert active_build_name(settings.index_dir) == first.name
    assert builds(settings) == [first.name]
    assert not (settings.index_dir / LOCK_FILE).exists()


def test_bad_vectors_from_the_model_stop_the_build(settings: Settings) -> None:
    class WrongDimension(FakeEmbedder):
        def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
            return [[1.0] for _ in texts]

    with pytest.raises(EmbeddingError, match="dimension"):
        build(settings, WrongDimension())
    assert active_build_name(settings.index_dir) is None


def test_searches_read_the_old_index_while_a_rebuild_runs(settings: Settings) -> None:
    first = build(settings)
    write(settings.data_dir / "new.md", "# New\n\nNew page.\n")
    seen_during_build: list[str] = []

    class Observing(FakeEmbedder):
        def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
            with open_index(settings.index_dir) as index:
                seen_during_build.append(index.name)
            return super().embed_documents(texts)

    second = build(settings, Observing())

    assert seen_during_build == [first.name]
    assert active_build_name(settings.index_dir) == second.name


# --- opening: missing, corrupted, incompatible ----------------------------------------


def test_missing_index_explains_how_to_build(tmp_path: Path) -> None:
    with pytest.raises(IndexStoreError, match="python -m rag.ingest"):
        open_index(tmp_path / "index")


def test_corrupted_pointer_is_reported(settings: Settings) -> None:
    build(settings)
    (settings.index_dir / ACTIVE_FILE).write_text("../../etc\n", encoding="utf-8")

    with pytest.raises(IndexStoreError, match="pointer is corrupted"):
        open_index(settings.index_dir)


def test_missing_manifest_means_incomplete_index(settings: Settings) -> None:
    result = build(settings)
    (settings.index_dir / BUILDS_DIR / result.name / MANIFEST_FILE).unlink()

    with pytest.raises(IndexStoreError, match="incomplete"):
        open_index(settings.index_dir)


def test_invalid_manifest_is_reported(settings: Settings) -> None:
    result = build(settings)
    (settings.index_dir / BUILDS_DIR / result.name / MANIFEST_FILE).write_text("{}", "utf-8")

    with pytest.raises(IndexStoreError, match="manifest is unreadable or invalid"):
        open_index(settings.index_dir)


def test_chunk_count_mismatch_is_reported(settings: Settings) -> None:
    result = build(settings)
    path = settings.index_dir / BUILDS_DIR / result.name / MANIFEST_FILE
    manifest = json.loads(path.read_text("utf-8"))
    manifest["chunk_count"] += 1
    path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(IndexStoreError, match="manifest records"):
        open_index(settings.index_dir)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_version", 99),
        ("corpus_fingerprint", "f" * 64),
        ("embedding_model", "other/model"),
        ("embedding_revision", "other"),
        ("embedding_format_version", 99),
        ("normalized", False),
        ("distance", "l2"),
        ("chunking_version", 99),
        ("chunk_size", 500),
        ("chunk_overlap", 50),
        ("exclude_patterns", ("other.md",)),
    ],
)
def test_every_spec_mismatch_is_detected(settings: Settings, field: str, value: object) -> None:
    build(settings)
    expected = current_spec(settings).model_copy(update={field: value})

    with pytest.raises(IndexStoreError, match=field):
        open_index(settings.index_dir, expected)


def test_changed_corpus_is_detected_until_rebuilt(settings: Settings) -> None:
    build(settings)
    write(settings.data_dir / "intro.md", "# Intro\n\nEdited.\n")

    with pytest.raises(IndexStoreError, match="corpus_fingerprint"):
        open_index(settings.index_dir, current_spec(settings))

    build(settings)
    with open_index(settings.index_dir, current_spec(settings)) as index:
        assert any("Edited." in c.text for c in index.chunks())


def test_changed_chunk_size_is_detected(settings: Settings) -> None:
    build(settings)
    changed = settings.model_copy(update={"chunk_size": 500})

    with pytest.raises(IndexStoreError, match="chunk_size"):
        open_index(settings.index_dir, current_spec(changed))


# --- rollback ---------------------------------------------------------------------


def test_rollback_restores_the_previous_index(settings: Settings) -> None:
    first = build(settings)
    write(settings.data_dir / "new.md", "# New\n\nNew page.\n")
    build(settings)

    assert rollback(settings.index_dir) == first.name
    with open_index(settings.index_dir) as index:
        assert not any(c.source == "new.md" for c in index.chunks())

    with pytest.raises(IndexStoreError, match="No earlier complete index"):
        rollback(settings.index_dir)


# --- the writer lock --------------------------------------------------------------


def test_second_ingestion_is_refused_while_one_runs(settings: Settings) -> None:
    with ingest_lock(settings.index_dir), pytest.raises(IndexLockedError, match="is running"):
        build(settings)

    assert active_build_name(settings.index_dir) is None
    assert not (settings.index_dir / LOCK_FILE).exists()


def _finished_process_id() -> int:
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait()
    return process.pid


def test_stale_lock_is_reported_and_can_be_cleared(settings: Settings) -> None:
    settings.index_dir.mkdir(parents=True)
    lock = settings.index_dir / LOCK_FILE
    lock.write_text(json.dumps({"pid": _finished_process_id(), "started_at": "x"}), "utf-8")

    with pytest.raises(IndexLockedError, match="--clear-stale-lock"):
        build(settings)

    assert clear_stale_lock(settings.index_dir) == "Removed a stale ingestion lock."
    assert build(settings).chunk_count > 0


def test_lock_of_a_running_process_is_not_cleared(settings: Settings) -> None:
    with ingest_lock(settings.index_dir):
        with pytest.raises(IndexLockedError, match="running process"):
            clear_stale_lock(settings.index_dir)
        assert (settings.index_dir / LOCK_FILE).exists()


def test_unreadable_lock_is_reported_and_can_be_cleared(settings: Settings) -> None:
    settings.index_dir.mkdir(parents=True)
    (settings.index_dir / LOCK_FILE).write_text("not json", encoding="utf-8")

    with pytest.raises(IndexLockedError, match="cannot be read"):
        build(settings)
    assert clear_stale_lock(settings.index_dir) == "Removed a stale ingestion lock."


def test_clearing_without_a_lock_says_so(tmp_path: Path) -> None:
    assert clear_stale_lock(tmp_path) == "No ingestion lock found."
