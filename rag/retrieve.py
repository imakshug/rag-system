"""Search the index: vector search now; BM25, hybrid and reranking come later.

    with Retriever.from_settings(load_settings()) as retriever:
        results = retriever.search("How do I declare a path parameter?", k=5)

From the project folder, `python -m rag.retrieve "question"` prints the top results.
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from typing import Literal, Self, get_args

from rag.config import ConfigError, Settings, get_settings
from rag.embedding import Embedder, EmbeddingError, load_embedder
from rag.index import ChunkIndex, IndexStoreError, open_index
from rag.ingest import IngestError, current_spec
from rag.models import SearchResult

SearchMode = Literal["vector", "bm25", "hybrid"]

MAX_QUESTION_CHARS = 1000
MAX_K = 50
DEFAULT_K = 5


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
    if mode != "vector":
        raise InvalidQueryError(f"Search mode '{mode}' is not available yet; use 'vector'.")
    if rerank:
        raise InvalidQueryError("Reranking is not available yet.")
    return question.strip()


class Retriever:
    """Searches one opened index with one loaded embedder. Close it when done."""

    def __init__(self, index: ChunkIndex, embedder: Embedder) -> None:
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
            return cls(index, embedder)
        except BaseException:
            index.close()
            raise

    def search(
        self,
        question: str,
        k: int = DEFAULT_K,
        mode: SearchMode = "vector",
        rerank: bool = False,
    ) -> list[SearchResult]:
        """The `k` best chunks for `question`, best first, without duplicates."""
        text = _validate(question, k, mode, rerank)
        vector = self._embedder.embed_query(text)
        hits = self._index.nearest(vector, k)
        return [SearchResult(chunk=chunk, score=score, method="vector") for chunk, score in hits]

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
    args = parser.parse_args(argv)
    try:
        with Retriever.from_settings(get_settings()) as retriever:
            print(_format(retriever.search(args.question, k=args.k)))
    except (ConfigError, IngestError, IndexStoreError, EmbeddingError, InvalidQueryError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
