"""Phase 3 tests: embedding input format, vector validation and the real local model."""

import math
import sys
import types

import pytest

from rag.config import load_settings
from rag.embedding import (
    EmbeddingError,
    SentenceTransformerEmbedder,
    document_input,
    input_hash,
    load_embedder,
    validate_vectors,
)
from rag.models import Chunk


def make_chunk(text: str, heading: str) -> Chunk:
    return Chunk(id="0123456789abcdef", text=text, source="a.md", heading=heading, position=0)


def test_document_input_puts_heading_path_before_text() -> None:
    assert document_input(make_chunk("Body.", "A > B")) == "A > B\n\nBody."
    assert document_input(make_chunk("Body.", "")) == "Body."


def test_input_hash_changes_with_any_character() -> None:
    assert input_hash("a") == input_hash("a")
    assert input_hash("a") != input_hash("a ")


def test_valid_vectors_pass() -> None:
    validate_vectors([[1.0, 0.0], [0.6, 0.8]], count=2, dimension=2)


@pytest.mark.parametrize(
    ("vectors", "message"),
    [
        ([[1.0, 0.0]], "Expected 2 vectors"),
        ([[1.0, 0.0], [1.0]], "dimension 2"),
        ([[1.0, 0.0], [math.nan, 0.0]], "NaN"),
        ([[1.0, 0.0], [2.0, 0.0]], "normalized"),
    ],
)
def test_invalid_vectors_are_rejected(vectors: list[list[float]], message: str) -> None:
    with pytest.raises(EmbeddingError, match=message):
        validate_vectors(vectors, count=2, dimension=2)


def test_model_load_failure_gives_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    # A stub library: importing the real one takes about 30 s on Windows, and the
    # real loader is covered by the `model` test below.
    def fail(*args: object, **kwargs: object) -> None:
        raise OSError("repository not found")

    stub = types.ModuleType("sentence_transformers")
    stub.SentenceTransformer = fail  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", stub)

    with pytest.raises(EmbeddingError, match=r"'some/model' at revision 'main'.*not found"):
        SentenceTransformerEmbedder("some/model", "main", batch_size=4)


def test_non_positive_batch_size_is_rejected() -> None:
    with pytest.raises(ValueError, match="batch size"):
        SentenceTransformerEmbedder("any", "main", batch_size=0)


@pytest.mark.model
def test_real_model_embeds_documents_and_queries() -> None:
    settings = load_settings(env_file=None)
    embedder = load_embedder(
        settings.embedding_model, settings.embedding_model_revision, batch_size=4
    )

    documents = embedder.embed_documents(
        [
            "Path parameters are declared with the same syntax as Python format strings.",
            "Use Docker to build a container image for deployment.",
        ]
    )
    query = embedder.embed_query("How do I declare a path parameter?")

    assert embedder.dimension == 384
    validate_vectors(documents, count=2, dimension=384)
    validate_vectors([query], count=1, dimension=384)
    similarity = [sum(q * d for q, d in zip(query, doc, strict=True)) for doc in documents]
    assert similarity[0] > similarity[1]
    assert (
        load_embedder(settings.embedding_model, settings.embedding_model_revision, batch_size=4)
        is embedder
    )
    assert embedder.embed_documents([]) == []
