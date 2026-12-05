"""Turning text into vectors: the embedder interface and the local model.

Documents and queries go through the same model and the same preprocessing. The
heavy model libraries are imported only when a model is actually loaded, so code
that never embeds (chunking, tests with a fake embedder) stays fast to import.
"""

import hashlib
import math
from collections.abc import Sequence
from functools import lru_cache
from typing import Protocol

from rag.models import Chunk

EMBEDDING_FORMAT_VERSION = 1
"""Version of `document_input` and `QUERY_PREFIX`. Change it when either changes,
so indexes built with the old format are detected and rebuilt."""

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
"""Instruction the BGE model card recommends for short queries against passages."""

_NORM_TOLERANCE = 1e-3


class EmbeddingError(RuntimeError):
    """Raised when the model cannot be loaded or returns unusable vectors."""


class Embedder(Protocol):
    """Anything that turns text into normalized vectors of a fixed dimension."""

    @property
    def model_name(self) -> str: ...

    @property
    def revision(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def document_input(chunk: Chunk) -> str:
    """The exact text embedded for a chunk: its heading path, then its text.

    The heading gives context to chunks that do not contain their own heading line.
    """
    return f"{chunk.heading}\n\n{chunk.text}" if chunk.heading else chunk.text


def input_hash(text: str) -> str:
    """Fingerprint of an embedding input, used to decide whether a vector can be reused."""
    return hashlib.sha256(text.encode()).hexdigest()


def validate_vectors(vectors: Sequence[Sequence[float]], count: int, dimension: int) -> None:
    """Raise EmbeddingError unless there are `count` finite unit vectors of `dimension`."""
    if len(vectors) != count:
        raise EmbeddingError(f"Expected {count} vectors, got {len(vectors)}.")
    for vector in vectors:
        if len(vector) != dimension:
            raise EmbeddingError(f"Expected vectors of dimension {dimension}, got {len(vector)}.")
        if not all(math.isfinite(x) for x in vector):
            raise EmbeddingError("The model returned a vector containing NaN or infinity.")
        norm = math.sqrt(sum(x * x for x in vector))
        if abs(norm - 1.0) > _NORM_TOLERANCE:
            raise EmbeddingError(f"Expected normalized vectors, got one with length {norm:.4f}.")


class SentenceTransformerEmbedder:
    """A local sentence-transformers model on the CPU, pinned to one revision."""

    def __init__(self, model_name: str, revision: str, batch_size: int) -> None:
        if batch_size <= 0:
            raise ValueError("batch size must be positive")
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(model_name, revision=revision, device="cpu")
        except Exception as err:  # the library raises many unrelated types on failure
            raise EmbeddingError(
                f"Could not load embedding model '{model_name}' at revision '{revision}': "
                f"{type(err).__name__}: {err}. Check the model name, the revision and "
                "your network connection for the first download."
            ) from err
        dimension = self._model.get_embedding_dimension()
        if not dimension:
            raise EmbeddingError(f"Model '{model_name}' does not report an embedding dimension.")
        self._model_name = model_name
        self._revision = revision
        self._dimension = int(dimension)
        self._batch_size = batch_size

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def revision(self) -> str:
        return self._revision

    @property
    def dimension(self) -> int:
        return self._dimension

    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        array = self._model.encode(
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        vectors: list[list[float]] = array.tolist()
        validate_vectors(vectors, len(texts), self._dimension)
        return vectors

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._encode([QUERY_PREFIX + text])[0]


@lru_cache(maxsize=2)
def load_embedder(model_name: str, revision: str, batch_size: int) -> SentenceTransformerEmbedder:
    """Load a model once per process and reuse it."""
    return SentenceTransformerEmbedder(model_name, revision, batch_size)
