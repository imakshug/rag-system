"""Streamlit page: grounded answers about FastAPI with validated citations.

Business logic stays in the `rag` package; this file only displays it. Without
OpenRouter credentials the page still works as a search page.
"""

import re
import time
from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from rag.answer import ask
from rag.config import ConfigError, Settings, get_settings
from rag.embedding import EmbeddingError
from rag.index import IndexStoreError
from rag.index_release import ensure_index
from rag.ingest import IngestError
from rag.llm import LLM, LLMError, OpenRouterClient
from rag.models import Chunk
from rag.retrieve import MAX_QUESTION_CHARS, InvalidQueryError, Retriever

LOAD_ERRORS = (ConfigError, IngestError, IndexStoreError, EmbeddingError)
QUESTIONS_PER_SESSION = 20  # protects the shared spending limit on a public page
_CITATION = re.compile(r"\[([0-9a-f]{16})\]")


@dataclass(frozen=True)
class Loaded:
    settings: Settings
    retriever: Retriever
    llm: LLM | None  # None: no credentials, search only
    source: str
    seconds: float


def memory_mb() -> str:
    """Current and peak memory of this process, read from Linux's /proc (blank elsewhere)."""
    try:
        status = Path("/proc/self/status").read_text(encoding="utf-8").splitlines()
    except OSError:
        return ""
    fields = dict(line.split(":", 1) for line in status if ":" in line)
    current = int(fields["VmRSS"].split()[0]) // 1024
    peak = int(fields["VmHWM"].split()[0]) // 1024
    return f" · memory {current} MB (peak {peak} MB)"


# One retriever and client per process, shared by every visitor; they hold no per-user state.
@st.cache_resource(show_spinner="Loading the models and index (first visit only)...")
def load() -> Loaded:
    started = time.perf_counter()
    settings = get_settings()
    source = ensure_index(settings)
    retriever = Retriever.from_settings(settings)
    try:
        llm: LLM | None = OpenRouterClient.from_settings(settings)
    except ConfigError:
        llm = None
    return Loaded(settings, retriever, llm, source, time.perf_counter() - started)


def numbered(text: str, citations: list[Chunk]) -> str:
    """Replace chunk IDs in the answer with [1], [2]... matching the source list."""
    order = {chunk.id: n for n, chunk in enumerate(citations, start=1)}
    return _CITATION.sub(lambda m: f"[{order[m.group(1)]}]" if m.group(1) in order else "", text)


def show_answer(loaded: Loaded, llm: LLM, question: str) -> None:
    settings = loaded.settings
    with st.spinner("Searching the docs and writing an answer..."):
        answer = ask(
            question,
            loaded.retriever,
            llm,
            mode=settings.search_mode,
            rerank=settings.search_rerank,
        )
    if not answer.found:
        st.info(answer.text)
    else:
        # Markdown with HTML disabled (Streamlit's default): model output cannot inject markup.
        st.markdown(numbered(answer.text, answer.citations))
        st.subheader("Sources")
        for n, chunk in enumerate(answer.citations, start=1):
            with st.expander(f"[{n}] {chunk.heading or chunk.source}"):
                st.caption(chunk.source)
                st.text(chunk.text)
    cost = f" · ${answer.cost:.4f}" if answer.cost is not None else ""
    st.caption(f"{answer.tokens} tokens · {answer.seconds:.1f} s{cost}")


def show_results(loaded: Loaded, question: str) -> None:
    settings = loaded.settings
    started = time.perf_counter()
    results = loaded.retriever.search(
        question, k=5, mode=settings.search_mode, rerank=settings.search_rerank
    )
    elapsed = time.perf_counter() - started
    if not results:
        st.info("No passages found.")
    st.caption(f"{len(results)} results in {elapsed:.2f} s")
    for rank, result in enumerate(results, start=1):
        chunk = result.chunk
        with st.expander(f"{rank}. {chunk.heading or chunk.source}", expanded=rank == 1):
            st.caption(f"{chunk.source} · score {result.score:.3f} ({result.method})")
            st.text(chunk.text)


st.set_page_config(page_title="FastAPI docs assistant", page_icon=":mag:")
st.title("FastAPI documentation assistant")
st.caption(
    "Answers only from the FastAPI docs, with sources. If the docs do not cover it, it says so."
)

try:
    loaded = load()
except LOAD_ERRORS as err:
    st.error(f"The search index could not be loaded. {err}")
    st.stop()

if loaded.llm is None:
    st.info("Answers are off (no model credentials configured); showing matching passages instead.")

with st.form("search"):
    question = st.text_input("Question", max_chars=MAX_QUESTION_CHARS)
    submitted = st.form_submit_button("Ask" if loaded.llm else "Search")

if submitted:
    asked = st.session_state.get("asked", 0)
    try:
        if loaded.llm is None:
            show_results(loaded, question)
        elif asked >= QUESTIONS_PER_SESSION:
            st.warning(f"This session has reached its limit of {QUESTIONS_PER_SESSION} questions.")
        else:
            st.session_state["asked"] = asked + 1
            show_answer(loaded, loaded.llm, question)
    except InvalidQueryError as err:
        st.warning(str(err))
    except LLMError as err:
        st.error(f"The answer could not be generated. {err}")
    except EmbeddingError as err:
        st.error(f"The search failed. {err}")

st.caption(f"Index: {loaded.source}, loaded in {loaded.seconds:.1f} s{memory_mb()}")
