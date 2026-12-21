"""Phase 10 tests: reranking with a fake cross-encoder."""

from collections.abc import Sequence
from pathlib import Path

import pytest
from fakes import FakeEmbedder

from rag.config import Settings, load_settings
from rag.embedding import EmbeddingError
from rag.index import open_index
from rag.ingest import build_index_from_settings
from rag.models import Chunk
from rag.rerank import MAX_CANDIDATES, rerank
from rag.retrieve import RERANK_CANDIDATES, Retriever


class KeywordReranker:
    """Scores a text by how often it contains `word`; records what it was asked."""

    def __init__(self, word: str) -> None:
        self.word = word
        self.calls: list[int] = []

    def scores(self, question: str, texts: Sequence[str]) -> list[float]:
        self.calls.append(len(texts))
        return [float(t.lower().count(self.word)) for t in texts]


def chunk(n: int, text: str) -> Chunk:
    return Chunk(id=f"{n:016x}", text=text, source=f"d{n}.md", heading=f"H{n}", position=n)


A, B, C = chunk(1, "nothing"), chunk(2, "cookie"), chunk(3, "cookie cookie")


def test_known_example_is_reordered_and_scores_match_candidates() -> None:
    result = rerank("cookies?", [A, B, C], KeywordReranker("cookie"))

    assert [(c.id, s) for c, s in result] == [(C.id, 2.0), (B.id, 1.0), (A.id, 0.0)]
    assert result[0][0] == C  # metadata kept: the same Chunk object


def test_ties_are_broken_by_chunk_id() -> None:
    result = rerank("q", [C, B, A], KeywordReranker("zzz"))

    assert [c.id for c, _ in result] == [A.id, B.id, C.id]


def test_empty_input_does_not_call_the_model() -> None:
    model = KeywordReranker("x")

    assert rerank("q", [], model) == []
    assert model.calls == []


def test_candidate_count_is_bounded() -> None:
    many = [chunk(i, "x") for i in range(MAX_CANDIDATES + 1)]

    with pytest.raises(ValueError, match="At most"):
        rerank("q", many, KeywordReranker("x"))


def test_wrong_number_of_scores_is_an_error() -> None:
    class Broken:
        def scores(self, question: str, texts: Sequence[str]) -> list[float]:
            return [1.0]

    with pytest.raises(EmbeddingError, match="1 scores for 2"):
        rerank("q", [A, B], Broken())


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    data = tmp_path / "data"
    data.mkdir()
    for n in range(6):
        body = "Cookies are read with Cookie." if n == 5 else f"Topic {n} text."
        (data / f"p{n}.md").write_text(f"# Page {n}\n\n{body}\n", "utf-8")
    fake = FakeEmbedder()
    return load_settings(env_file=None).model_copy(
        update={
            "data_dir": data,
            "index_dir": tmp_path / "index",
            "embedding_model": fake.model_name,
            "embedding_model_revision": fake.revision,
        }
    )


def open_with(settings: Settings, model: KeywordReranker) -> Retriever:
    embedder = FakeEmbedder()
    build_index_from_settings(settings, embedder)
    return Retriever(open_index(settings.index_dir), embedder, reranker_loader=lambda: model)


@pytest.mark.parametrize("mode", ["vector", "bm25", "hybrid"])
def test_reranked_search_reorders_candidates_and_bounds_output(
    settings: Settings, mode: str
) -> None:
    model = KeywordReranker("cookie")

    with open_with(settings, model) as retriever:
        results = retriever.search("cookie page text topic", k=2, mode=mode, rerank=True)  # type: ignore[arg-type]

    assert len(results) == 2
    assert results[0].chunk.source == "p5.md" and results[0].chunk.heading == "Page 5"
    assert {r.method for r in results} == {"rerank"}
    assert model.calls and max(model.calls) <= RERANK_CANDIDATES


def test_disabled_reranking_keeps_first_stage_order(settings: Settings) -> None:
    model = KeywordReranker("cookie")

    with open_with(settings, model) as retriever:
        plain = retriever.search("topic text", k=3)
        again = retriever.search("topic text", k=3, rerank=False)

    assert plain == again
    assert {r.method for r in plain} == {"vector"}
    assert model.calls == []


def test_reranker_is_loaded_once(settings: Settings) -> None:
    loads: list[int] = []
    model = KeywordReranker("cookie")
    embedder = FakeEmbedder()
    build_index_from_settings(settings, embedder)

    def loader() -> KeywordReranker:
        loads.append(1)
        return model

    with Retriever(open_index(settings.index_dir), embedder, reranker_loader=loader) as retriever:
        retriever.search("a", k=2, rerank=True)
        retriever.search("b", k=2, rerank=True)

    assert loads == [1]


def test_model_load_failure_is_a_clear_error(settings: Settings) -> None:
    embedder = FakeEmbedder()
    build_index_from_settings(settings, embedder)

    def failing() -> KeywordReranker:
        raise EmbeddingError("Could not load reranker model 'x'")

    with (
        Retriever(open_index(settings.index_dir), embedder, reranker_loader=failing) as retriever,
        pytest.raises(EmbeddingError, match="Could not load reranker"),
    ):
        retriever.search("a", k=2, rerank=True)
