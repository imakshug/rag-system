"""Streamlit page tests, run with Streamlit's test runner and fake models."""

from collections.abc import Iterator
from pathlib import Path

import pytest
import streamlit as st
from fakes import FakeEmbedder
from streamlit.testing.v1 import AppTest

import rag.llm
import rag.retrieve
from rag.config import get_settings, load_settings
from rag.ingest import build_index_from_settings
from rag.llm import Completion, LLMError

APP = Path(__file__).resolve().parent.parent / "app.py"


class FakeLLM:
    def __init__(self, reply: str | Exception) -> None:
        self.reply = reply
        self.calls = 0

    def complete(self, system: str, user: str) -> Completion:
        self.calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return Completion(self.reply, 10, 5, 0.0001, 0.1)


@pytest.fixture
def configured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeEmbedder]:
    """A small corpus and settings pointing at it, with fake models and no credentials."""
    st.cache_resource.clear()  # the app caches its retriever for the whole process
    data = tmp_path / "data"
    data.mkdir()
    (data / "paths.md").write_text("# Paths\n\nPath parameters are declared.\n", "utf-8")
    embedder = FakeEmbedder()
    monkeypatch.setenv("EMBEDDING_MODEL", embedder.model_name)
    monkeypatch.setenv("EMBEDDING_MODEL_REVISION", embedder.revision)
    monkeypatch.setenv("INDEX_RELEASE_URL", "")
    monkeypatch.setenv("SEARCH_RERANK", "false")  # no real cross-encoder in tests
    monkeypatch.setattr(rag.retrieve, "load_embedder", lambda *args: embedder)
    get_settings.cache_clear()
    yield embedder
    st.cache_resource.clear()


def with_llm(monkeypatch: pytest.MonkeyPatch, reply: str | Exception) -> FakeLLM:
    llm = FakeLLM(reply)
    monkeypatch.setattr(rag.llm.OpenRouterClient, "from_settings", classmethod(lambda cls, s: llm))
    return llm


def run_app() -> AppTest:
    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    return app


def ask(app: AppTest, question: str) -> AppTest:
    app.text_input[0].input(question)
    app.button[0].click()
    app.run()
    return app


def build(embedder: FakeEmbedder) -> str:
    report, _ = build_index_from_settings(load_settings(env_file=None), embedder)
    return report.chunks[0].id


def test_without_credentials_the_page_searches(configured: FakeEmbedder) -> None:
    build(configured)
    app = ask(run_app(), "How do I declare a path parameter?")

    assert not app.exception
    assert "Answers are off" in app.info[0].value
    assert app.expander[0].label.startswith("1. Paths")
    assert "Index: local index" in app.caption[-1].value


def test_answer_is_shown_with_numbered_sources(
    configured: FakeEmbedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    chunk_id = build(configured)
    with_llm(monkeypatch, f"Declare them in the path [{chunk_id}].")

    app = ask(run_app(), "How do I declare a path parameter?")

    assert not app.exception
    assert app.markdown[0].value == "Declare them in the path [1]."
    assert app.expander[0].label == "[1] Paths"
    assert "15 tokens" in app.caption[-2].value


def test_refusal_is_shown_as_information(
    configured: FakeEmbedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    build(configured)
    with_llm(monkeypatch, "INSUFFICIENT_EVIDENCE")

    app = ask(run_app(), "What is the mascot?")

    assert "does not contain enough evidence" in app.info[0].value
    assert not app.expander


def test_model_failure_shows_an_error(
    configured: FakeEmbedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    build(configured)
    with_llm(monkeypatch, LLMError("The model call failed after 3 attempts: HTTP 503"))

    app = ask(run_app(), "How do I declare a path parameter?")

    assert not app.exception
    assert "could not be generated" in app.error[0].value


def test_session_question_limit(configured: FakeEmbedder, monkeypatch: pytest.MonkeyPatch) -> None:
    build(configured)
    llm = with_llm(monkeypatch, "INSUFFICIENT_EVIDENCE")
    app = run_app()
    app.session_state["asked"] = 20

    ask(app, "Anything?")

    assert "limit of 20 questions" in app.warning[0].value
    assert llm.calls == 0


def test_rejected_questions_do_not_use_the_session_limit(
    configured: FakeEmbedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    build(configured)
    llm = with_llm(monkeypatch, LLMError("The model call failed after 3 attempts: HTTP 503"))
    app = run_app()

    ask(app, "   ")  # empty: rejected before the model
    ask(app, "How do I declare a path parameter?")  # model failure
    assert "asked" not in app.session_state

    llm.reply = "INSUFFICIENT_EVIDENCE"
    ask(app, "How do I declare a path parameter?")
    assert app.session_state["asked"] == 1


def test_empty_question_shows_a_warning(configured: FakeEmbedder) -> None:
    build(configured)
    app = run_app()

    app.button[0].click()
    app.run()

    assert app.warning[0].value == "The question is empty."
    assert not app.expander


def test_missing_index_shows_an_error_instead_of_a_crash(configured: FakeEmbedder) -> None:
    app = run_app()

    assert not app.exception
    assert "could not be loaded" in app.error[0].value
    assert "INDEX_RELEASE_URL is empty" in app.error[0].value
