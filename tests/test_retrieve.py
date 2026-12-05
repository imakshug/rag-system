"""Phase 4 tests: vector search through the Retriever."""

from pathlib import Path

import pytest
from fakes import FakeEmbedder

import rag.retrieve
from rag.config import Settings, load_settings
from rag.embedding import document_input
from rag.index import IndexStoreError, open_index
from rag.ingest import build_index_from_settings
from rag.models import Chunk
from rag.retrieve import MAX_K, InvalidQueryError, Retriever, main


class MirrorEmbedder(FakeEmbedder):
    """Embeds a query exactly like a document, so searching a chunk's input finds that chunk."""

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class ConstantEmbedder(FakeEmbedder):
    """Gives every text the same vector, so every chunk ties on score."""

    def _vector(self, text: str) -> list[float]:
        return super()._vector("same")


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
            "embedding_model": fake.model_name,
            "embedding_model_revision": fake.revision,
        }
    )


def open_retriever(settings: Settings, embedder: FakeEmbedder) -> tuple[Retriever, list[Chunk]]:
    report, _ = build_index_from_settings(settings, embedder)
    return Retriever(open_index(settings.index_dir), embedder), list(report.chunks)


def test_exact_chunk_input_is_the_top_result(settings: Settings) -> None:
    embedder = MirrorEmbedder()
    retriever, chunks = open_retriever(settings, embedder)
    target = next(c for c in chunks if c.source == "guide/paths.md")

    with retriever:
        results = retriever.search(document_input(target), k=3)

    assert results[0].chunk == target
    assert results[0].score == pytest.approx(1.0, abs=1e-5)
    assert all(r.method == "vector" for r in results)
    assert [r.score for r in results] == sorted((r.score for r in results), reverse=True)


def test_results_keep_full_chunk_metadata(settings: Settings) -> None:
    retriever, chunks = open_retriever(settings, MirrorEmbedder())

    with retriever:
        results = retriever.search("anything", k=MAX_K)

    assert sorted((r.chunk for r in results), key=lambda c: c.id) == sorted(
        chunks, key=lambda c: c.id
    )


def test_k_larger_than_the_index_returns_every_chunk_once(settings: Settings) -> None:
    retriever, chunks = open_retriever(settings, FakeEmbedder())

    with retriever:
        results = retriever.search("parameters", k=MAX_K)

    ids = [r.chunk.id for r in results]
    assert len(ids) == len(chunks) == len(set(ids))


def test_k_limits_the_number_of_results(settings: Settings) -> None:
    retriever, _ = open_retriever(settings, FakeEmbedder())

    with retriever:
        assert len(retriever.search("parameters", k=2)) == 2


def test_equal_scores_are_ordered_by_chunk_id(settings: Settings) -> None:
    retriever, chunks = open_retriever(settings, ConstantEmbedder())

    with retriever:
        results = retriever.search("parameters", k=MAX_K)

    assert len({round(r.score, 6) for r in results}) == 1
    assert [r.chunk.id for r in results] == sorted(c.id for c in chunks)


def test_repeated_searches_return_identical_results(settings: Settings) -> None:
    retriever, _ = open_retriever(settings, FakeEmbedder())

    with retriever:
        first = retriever.search("parameters", k=3)
        second = retriever.search("parameters", k=3)

    assert first == second


def test_surrounding_whitespace_is_ignored(settings: Settings) -> None:
    retriever, _ = open_retriever(settings, FakeEmbedder())

    with retriever:
        assert retriever.search("  parameters \n") == retriever.search("parameters")


@pytest.mark.parametrize(
    ("question", "k", "mode", "rerank", "message"),
    [
        ("", 5, "vector", False, "empty"),
        ("   \n", 5, "vector", False, "empty"),
        ("x" * 1001, 5, "vector", False, "longer than 1000"),
        ("q", 0, "vector", False, "k must be"),
        ("q", MAX_K + 1, "vector", False, "k must be"),
        ("q", True, "vector", False, "k must be"),
        ("q", 2.5, "vector", False, "k must be"),
        ("q", 5, "bm25", False, "not available yet"),
        ("q", 5, "hybrid", False, "not available yet"),
        ("q", 5, "semantic", False, "Unknown search mode"),
        ("q", 5, "vector", True, "Reranking is not available"),
    ],
)
def test_invalid_queries_are_rejected_before_embedding(
    settings: Settings, question: str, k: int, mode: str, rerank: bool, message: str
) -> None:
    embedder = FakeEmbedder()
    retriever, _ = open_retriever(settings, embedder)
    embedder.embedded.clear()

    with retriever, pytest.raises(InvalidQueryError, match=message):
        retriever.search(question, k=k, mode=mode, rerank=rerank)  # type: ignore[arg-type]

    assert embedder.embedded == []


def test_embedder_that_does_not_match_the_index_is_refused(settings: Settings) -> None:
    build_index_from_settings(settings, FakeEmbedder())
    other = FakeEmbedder(dimension=6)

    with open_index(settings.index_dir) as index, pytest.raises(IndexStoreError, match="match"):
        Retriever(index, other)


def test_query_vector_of_the_wrong_dimension_is_refused(settings: Settings) -> None:
    build_index_from_settings(settings, FakeEmbedder())

    with open_index(settings.index_dir) as index, pytest.raises(IndexStoreError, match="dimension"):
        index.nearest([1.0, 0.0], k=3)


# --- loading from settings ------------------------------------------------------------


@pytest.fixture
def fake_model(monkeypatch: pytest.MonkeyPatch) -> FakeEmbedder:
    embedder = FakeEmbedder()

    def load(model: str, revision: str, batch_size: int) -> FakeEmbedder:
        return embedder

    monkeypatch.setattr(rag.retrieve, "load_embedder", load)
    return embedder


def test_from_settings_searches_a_matching_index(
    settings: Settings, fake_model: FakeEmbedder
) -> None:
    build_index_from_settings(settings, fake_model)

    with Retriever.from_settings(settings) as retriever:
        assert len(retriever.search("parameters", k=2)) == 2


def test_from_settings_without_an_index_explains_how_to_build(
    settings: Settings, fake_model: FakeEmbedder
) -> None:
    with pytest.raises(IndexStoreError, match="python -m rag.ingest"):
        Retriever.from_settings(settings)


def test_from_settings_refuses_an_index_of_older_documents(
    settings: Settings, fake_model: FakeEmbedder
) -> None:
    build_index_from_settings(settings, fake_model)
    write(settings.data_dir / "intro.md", "# Intro\n\nEdited.\n")

    with pytest.raises(IndexStoreError, match="corpus_fingerprint"):
        Retriever.from_settings(settings)


def test_command_line_prints_ranked_results_and_reports_errors(
    settings: Settings,
    fake_model: FakeEmbedder,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    build_index_from_settings(settings, fake_model)
    monkeypatch.setattr(rag.retrieve, "get_settings", lambda: settings)

    assert main(["path parameters", "-k", "2"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("1. ") and "\n2. " in out and "\n3. " not in out

    assert main(["   "]) == 1
    assert "The question is empty." in capsys.readouterr().err
