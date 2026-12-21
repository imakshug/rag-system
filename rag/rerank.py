"""Optional reranking stage: a local cross-encoder rescores retrieved candidates.

A cross-encoder reads the question and each chunk together, so it judges relevance
better than either first-stage method, but it is too slow to run on the whole
corpus; it only reorders a bounded candidate list.
"""

from collections.abc import Sequence
from functools import lru_cache
from typing import Protocol

from rag.embedding import EmbeddingError, document_input
from rag.models import Chunk

MAX_CANDIDATES = 50


class Reranker(Protocol):
    def scores(self, question: str, texts: Sequence[str]) -> list[float]: ...


def rerank(question: str, chunks: Sequence[Chunk], reranker: Reranker) -> list[tuple[Chunk, float]]:
    """`chunks` reordered by cross-encoder score, best first; ties broken by chunk ID."""
    if len(chunks) > MAX_CANDIDATES:
        raise ValueError(f"At most {MAX_CANDIDATES} candidates can be reranked.")
    if not chunks:
        return []
    scores = reranker.scores(question, [document_input(c) for c in chunks])
    if len(scores) != len(chunks):
        raise EmbeddingError(
            f"The reranker returned {len(scores)} scores for {len(chunks)} chunks."
        )
    pairs = list(zip(chunks, (float(s) for s in scores), strict=True))
    return sorted(pairs, key=lambda pair: (-pair[1], pair[0].id))


class CrossEncoderReranker:
    """A local sentence-transformers cross-encoder on the CPU, pinned to one revision."""

    def __init__(self, model_name: str, revision: str) -> None:
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(model_name, revision=revision, device="cpu")
        except Exception as err:  # the library raises many unrelated types on failure
            # EmbeddingError covers every local-model failure, so callers handle one type.
            raise EmbeddingError(
                f"Could not load reranker model '{model_name}' at revision '{revision}': "
                f"{type(err).__name__}: {err}. Check the model name, the revision and "
                "your network connection for the first download."
            ) from err

    def scores(self, question: str, texts: Sequence[str]) -> list[float]:
        values = self._model.predict([(question, t) for t in texts], show_progress_bar=False)
        return [float(v) for v in values]


@lru_cache(maxsize=1)
def load_reranker(model_name: str, revision: str) -> CrossEncoderReranker:
    """Load the model once per process and reuse it."""
    return CrossEncoderReranker(model_name, revision)
