"""Phase 9 tests: BM25 keyword search, Reciprocal Rank Fusion and hybrid search."""

from pathlib import Path

import pytest
from fakes import FakeEmbedder

from rag.bm25 import BM25Index, tokenize
from rag.config import Settings, load_settings
from rag.index import open_index
from rag.ingest import build_index_from_settings
from rag.models import Chunk
from rag.retrieve import Retriever, reciprocal_rank_fusion


def chunk(n: int, text: str, heading: str = "H") -> Chunk:
    return Chunk(id=f"{n:016x}", text=text, source=f"doc{n}.md", heading=heading, position=0)


A = chunk(1, "Use jsonable_encoder to convert data.")
B = chunk(2, "Path parameters are declared with format strings.")
C = chunk(3, "Query parameters are optional parameters.")


def test_tokenize_keeps_identifiers_and_drops_question_words() -> None:
    assert tokenize("How do I use `jsonable_encoder`?") == [
        "jsonable_encoder",
        "jsonable",
        "encoder",
    ]
    assert tokenize("What is it?") == []


def test_bm25_finds_exact_identifiers() -> None:
    index = BM25Index([B, C, A])

    assert [c.id for c, _ in index.search("jsonable_encoder", 3)] == [A.id]
    assert index.search("encoder", 3)[0][0] == A


def test_bm25_ranks_by_term_weight_and_breaks_ties_by_id() -> None:
    index = BM25Index([C, B])

    ranked = index.search("query parameters", 5)
    assert [c.id for c, _ in ranked] == [C.id, B.id]
    assert ranked[0][1] > ranked[1][1] > 0
    twins = BM25Index([chunk(9, "same words"), chunk(4, "same words")])
    assert [c.id for c, _ in twins.search("words", 5)] == [f"{4:016x}", f"{9:016x}"]


def test_bm25_empty_query_corpus_and_unknown_words() -> None:
    assert BM25Index([]).search("anything", 5) == []
    assert BM25Index([A]).search("how is it", 5) == []
    assert BM25Index([A]).search("zebra", 5) == []
    assert BM25Index([A, B]).search("encoder", 0) == []


def test_bm25_respects_k() -> None:
    assert len(BM25Index([A, B, C]).search("parameters encoder", 2)) == 2


def test_rrf_arithmetic() -> None:
    fused = reciprocal_rank_fusion([[(A, 0.9), (B, 0.5)], [(B, 12.0), (C, 3.0)]], rrf_k=60)

    scores = {c.id: s for c, s in fused}
    assert scores[B.id] == pytest.approx(1 / 62 + 1 / 61)
    assert scores[A.id] == pytest.approx(1 / 61)
    assert scores[C.id] == pytest.approx(1 / 62)
    assert [c.id for c, _ in fused] == [B.id, A.id, C.id]


def test_rrf_uses_ranks_not_scores_and_deduplicates() -> None:
    # A huge BM25 score must not outweigh rank position.
    fused = reciprocal_rank_fusion([[(A, 0.1)], [(B, 1e9)]], rrf_k=10)

    assert [c.id for c, _ in fused] == [A.id, B.id]  # equal score, tie broken by ID
    assert len(reciprocal_rank_fusion([[(A, 1.0), (A, 0.5)], [(A, 2.0)]])) == 1


def test_rrf_empty_and_constant() -> None:
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []
    low = reciprocal_rank_fusion([[(A, 1), (B, 1)]], rrf_k=1)
    high = reciprocal_rank_fusion([[(A, 1), (B, 1)]], rrf_k=1000)
    assert low[0][1] / low[1][1] > high[0][1] / high[1][1]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    data = tmp_path / "data"
    data.mkdir()
    (data / "encoder.md").write_text("# Encoder\n\nUse jsonable_encoder for JSON.\n", "utf-8")
    (data / "paths.md").write_text("# Paths\n\nPath parameters are declared.\n", "utf-8")
    (data / "query.md").write_text("# Query\n\nQuery parameters are optional.\n", "utf-8")
    fake = FakeEmbedder()
    return load_settings(env_file=None).model_copy(
        update={
            "data_dir": data,
            "index_dir": tmp_path / "index",
            "embedding_model": fake.model_name,
            "embedding_model_revision": fake.revision,
        }
    )


@pytest.mark.parametrize("mode", ["bm25", "hybrid"])
def test_modes_return_results_with_metadata_and_method(settings: Settings, mode: str) -> None:
    embedder = FakeEmbedder()
    build_index_from_settings(settings, embedder)

    with Retriever(open_index(settings.index_dir), embedder) as retriever:
        results = retriever.search("jsonable_encoder", k=3, mode=mode)  # type: ignore[arg-type]

    assert results[0].chunk.source == "encoder.md"
    assert results[0].chunk.heading == "Encoder"
    assert {r.method for r in results} == {mode}
    ids = [r.chunk.id for r in results]
    assert len(ids) == len(set(ids)) and len(ids) <= 3


def test_hybrid_includes_chunks_found_by_either_method(settings: Settings) -> None:
    embedder = FakeEmbedder()
    build_index_from_settings(settings, embedder)

    with Retriever(open_index(settings.index_dir), embedder) as retriever:
        hybrid = {r.chunk.id for r in retriever.search("jsonable_encoder", k=3, mode="hybrid")}
        vector = {r.chunk.id for r in retriever.search("jsonable_encoder", k=3, mode="vector")}
        keyword = {r.chunk.id for r in retriever.search("jsonable_encoder", k=3, mode="bm25")}

    assert keyword <= hybrid and hybrid <= vector | keyword


def test_invalid_rrf_constant_is_rejected(settings: Settings) -> None:
    embedder = FakeEmbedder()
    build_index_from_settings(settings, embedder)

    with open_index(settings.index_dir) as index, pytest.raises(ValueError, match="rrf_k"):
        Retriever(index, embedder, rrf_k=0)
