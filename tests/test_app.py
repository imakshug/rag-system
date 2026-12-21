"""Hosting check tests: the Streamlit search page, run with Streamlit's test runner."""

from collections.abc import Iterator
from pathlib import Path

import pytest
import streamlit as st
from fakes import FakeEmbedder
from streamlit.testing.v1 import AppTest

import rag.retrieve
from rag.config import get_settings, load_settings
from rag.ingest import build_index_from_settings

APP = Path(__file__).resolve().parent.parent / "app.py"


@pytest.fixture
def configured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeEmbedder]:
    """A small corpus and settings pointing at it, with the fake model loaded instead."""
    st.cache_resource.clear()  # the app caches its retriever for the whole process
    data = tmp_path / "data"
    data.mkdir()
    (data / "paths.md").write_text("# Paths\n\nPath parameters are declared.\n", "utf-8")
    embedder = FakeEmbedder()
    monkeypatch.setenv("EMBEDDING_MODEL", embedder.model_name)
    monkeypatch.setenv("EMBEDDING_MODEL_REVISION", embedder.revision)
    monkeypatch.setenv("INDEX_RELEASE_URL", "")
    monkeypatch.setattr(rag.retrieve, "load_embedder", lambda *args: embedder)
    get_settings.cache_clear()
    yield embedder
    st.cache_resource.clear()


def run_app() -> AppTest:
    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    return app


def test_search_shows_ranked_results(configured: FakeEmbedder) -> None:
    build_index_from_settings(load_settings(env_file=None), configured)
    app = run_app()

    app.text_input[0].input("How do I declare a path parameter?")
    app.button[0].click()
    app.run()

    assert not app.exception
    assert app.expander[0].label.startswith("1. Paths")
    assert "Index: local index" in app.caption[-1].value


def test_empty_question_shows_a_warning(configured: FakeEmbedder) -> None:
    build_index_from_settings(load_settings(env_file=None), configured)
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
