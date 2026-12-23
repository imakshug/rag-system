"""Search the index: vector, BM25 keyword, or hybrid (Reciprocal Rank Fusion of both),
optionally reranked by a local cross-encoder.

    with Retriever.from_settings(load_settings()) as retriever:
        results = retriever.search("How do I declare a path parameter?", k=5)

From the project folder, `python -m rag.retrieve "question"` prints the top results.
"""

import argparse
import logging
import sys
from collections.abc import Callable, Sequence
from functools import cached_property
from typing import Literal, Self, get_args

from rag.bm25 import BM25Index
from rag.config import ConfigError, Settings, get_settings
from rag.embedding import Embedder, EmbeddingError, load_embedder
from rag.index import ChunkIndex, IndexStoreError, open_index
from rag.ingest import IngestError, current_spec
from rag.models import Chunk, SearchResult
from rag.rerank import Reranker, load_reranker
from rag.rerank import rerank as rerank_chunks
from rag.timing import step

SearchMode = Literal["vector", "bm25", "hybrid"]

MAX_QUESTION_CHARS = 1000
MAX_K = 50
DEFAULT_K = 5
DEFAULT_RRF_K = 60
RERANK_CANDIDATES = 20  # first-stage results the cross-encoder rescores


class InvalidQueryError(ValueError):
    """Raised for a question, k or mode that cannot be searched."""


def _validate(question: str, k: int, mode: str, rerank: bool) -> str:
    """Return the question stripped of surrounding whitespace, or raise InvalidQueryError."""
    if not isinstance(question, str) or not question.strip():
        raise InvalidQueryError("The question is empty.")
    if len(question) > MAX_QUESTION_CHARS:
        raise InvalidQueryError(f"The question is longer than {MAX_QUESTION_CHARS} characters.")
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= MAX_K:
        raise InvalidQueryError(f"k must be a whole number from 1 to {MAX_K}.")
    if mode not in get_args(SearchMode):
        raise InvalidQueryError(f"Unknown search mode '{mode}'.")
    return question.strip()


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[tuple[Chunk, float]]], rrf_k: int = DEFAULT_RRF_K
) -> list[tuple[Chunk, float]]:
    """Combine ranked lists by rank, not score: each list adds 1 / (rrf_k + rank).

    Chunks are deduplicated by ID; ties are broken by chunk ID.
    """
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, (chunk, _) in enumerate(ranking, start=1):
            scores[chunk.id] = scores.get(chunk.id, 0.0) + 1 / (rrf_k + rank)
            chunks[chunk.id] = chunk
    order = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    return [(chunks[chunk_id], scores[chunk_id]) for chunk_id in order]


class HybridSearcher:
    """The search pipeline over any chunk collection: vector, BM25 or hybrid, then optional
    reranking. Subclasses supply `chunks` and the vector search `_vector`."""

    def __init__(
        self, rrf_k: int = DEFAULT_RRF_K, reranker_loader: Callable[[], Reranker] | None = None
    ) -> None:
        if rrf_k < 1:
            raise ValueError("rrf_k must be at least 1.")
        self._rrf_k = rrf_k
        self._reranker_loader = reranker_loader

    def search(
        self,
        question: str,
        k: int = DEFAULT_K,
        mode: SearchMode = "vector",
        rerank: bool = False,
    ) -> list[SearchResult]:
        """The `k` best chunks for `question`, best first, without duplicates."""
        text = _validate(question, k, mode, rerank)
        if rerank and self._reranker_loader is None:
            raise InvalidQueryError("Reranking is not configured for this retriever.")
        depth = max(k, RERANK_CANDIDATES) if rerank else k
        hits = self._first_stage(text, depth, mode)
        if rerank:
            with step("rerank"):
                reranked = rerank_chunks(text, [chunk for chunk, _ in hits], self._reranker)[:k]
            return [SearchResult(chunk=c, score=s, method="rerank") for c, s in reranked]
        return [SearchResult(chunk=chunk, score=score, method=mode) for chunk, score in hits]

    def _first_stage(self, text: str, k: int, mode: SearchMode) -> list[tuple[Chunk, float]]:
        if mode == "vector":
            return self._timed_vector(text, k)
        if mode == "bm25":
            return self._timed_bm25(text, k)
            # Fuse deeper candidate lists so a chunk ranked lower by one method can still win.
        depth = min(MAX_K, max(20, 4 * k))
        return reciprocal_rank_fusion(
            [self._timed_vector(text, depth), self._timed_bm25(text, depth)], self._rrf_k
        )[:k]

    def _timed_vector(self, text: str, k: int) -> list[tuple[Chunk, float]]:
        with step("vector"):  # embedding the question included
            return self._vector(text, k)

    def _timed_bm25(self, text: str, k: int) -> list[tuple[Chunk, float]]:
        with step("bm25"):
            return self._bm25.search(text, k)

    @cached_property
    def _reranker(self) -> Reranker:
        if self._reranker_loader is None:
            raise InvalidQueryError("Reranking is not configured for this retriever.")
        return self._reranker_loader()

    @cached_property
    def _bm25(self) -> BM25Index:
        # Built on first keyword search (about a second), then reused.
        return BM25Index(self.chunks())

    def _vector(self, text: str, k: int) -> list[tuple[Chunk, float]]:
        raise NotImplementedError

    def chunks(self) -> list[Chunk]:
        raise NotImplementedError


class Retriever(HybridSearcher):
    """Searches one opened index with one loaded embedder. Close it when done."""

    def __init__(
        self,
        index: ChunkIndex,
        embedder: Embedder,
        rrf_k: int = DEFAULT_RRF_K,
        reranker_loader: Callable[[], Reranker] | None = None,
    ) -> None:
        manifest = index.manifest
        actual = (embedder.model_name, embedder.revision, embedder.dimension)
        expected = (
            manifest.embedding_model,
            manifest.embedding_revision,
            manifest.embedding_dimension,
        )
        if actual != expected:
            raise IndexStoreError(
                f"The embedder {actual} does not match the index {expected}. "
                "Rebuild it with `python -m rag.ingest`."
            )
        super().__init__(rrf_k, reranker_loader)
        self._index = index
        self._embedder = embedder

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        """Load the configured model and open the index, checking it matches the documents."""
        embedder = load_embedder(
            settings.embedding_model,
            settings.embedding_model_revision,
            settings.embedding_batch_size,
        )
        index = open_index(settings.index_dir, current_spec(settings))
        try:
            return cls(
                index,
                embedder,
                settings.rrf_k,
                lambda: load_reranker(settings.reranker_model, settings.reranker_model_revision),
            )
        except BaseException:
            index.close()
            raise

    def _vector(self, text: str, k: int) -> list[tuple[Chunk, float]]:
        return self._index.nearest(self._embedder.embed_query(text), k)

    def chunks(self) -> list[Chunk]:
        """Every indexed chunk, ordered by source and position."""
        return self._index.chunks()

    def close(self) -> None:
        self._index.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _format(results: Sequence[SearchResult]) -> str:
    lines = []
    for rank, result in enumerate(results, start=1):
        chunk = result.chunk
        preview = " ".join(chunk.text.split())[:160]
        lines.append(f"{rank}. {result.score:.3f}  {chunk.source}  [{chunk.heading}]\n   {preview}")
    return "\n".join(lines) if lines else "No results."


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(prog="python -m rag.retrieve", description="Search the index.")
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=DEFAULT_K, help=f"results to show (1-{MAX_K})")
    parser.add_argument("--mode", choices=get_args(SearchMode), default="vector")
    parser.add_argument("--rerank", action="store_true", help="rerank with the cross-encoder")
    args = parser.parse_args(argv)
    try:
        with Retriever.from_settings(get_settings()) as retriever:
            print(
                _format(
                    retriever.search(args.question, k=args.k, mode=args.mode, rerank=args.rerank)
                )
            )
    except (ConfigError, IngestError, IndexStoreError, EmbeddingError, InvalidQueryError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
