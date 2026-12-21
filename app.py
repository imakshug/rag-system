"""Streamlit search page: a search-only build for the hosting check.

The full interface (answers with citations) is added after Phase 11. Business logic
stays in the `rag` package; this file only displays it.
"""

import time
from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from rag.config import ConfigError, get_settings
from rag.embedding import EmbeddingError
from rag.index import IndexStoreError
from rag.index_release import ensure_index
from rag.ingest import IngestError
from rag.retrieve import MAX_QUESTION_CHARS, InvalidQueryError, Retriever

LOAD_ERRORS = (ConfigError, IngestError, IndexStoreError, EmbeddingError)


@dataclass(frozen=True)
class Loaded:
    retriever: Retriever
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


# One retriever per process, shared by every visitor; it holds no per-user state.
@st.cache_resource(show_spinner="Loading the model and index (first visit only)...")
def load() -> Loaded:
    started = time.perf_counter()
    settings = get_settings()
    source = ensure_index(settings)
    retriever = Retriever.from_settings(settings)
    return Loaded(retriever, source, time.perf_counter() - started)


st.set_page_config(page_title="FastAPI docs search", page_icon=":mag:")
st.title("FastAPI documentation search")
st.caption("Search-only preview: finds the passages of the FastAPI docs closest to your question.")

try:
    loaded = load()
except LOAD_ERRORS as err:
    st.error(f"The search index could not be loaded. {err}")
    st.stop()

with st.form("search"):
    question = st.text_input("Question", max_chars=MAX_QUESTION_CHARS)
    submitted = st.form_submit_button("Search")

if submitted:
    try:
        started = time.perf_counter()
        results = loaded.retriever.search(question, k=5)
        elapsed = time.perf_counter() - started
    except InvalidQueryError as err:
        st.warning(str(err))
    else:
        if not results:
            st.info("No passages found.")
        st.caption(f"{len(results)} results in {elapsed:.2f} s")
        for rank, result in enumerate(results, start=1):
            chunk = result.chunk
            with st.expander(f"{rank}. {chunk.heading or chunk.source}", expanded=rank == 1):
                st.caption(f"{chunk.source} · similarity {result.score:.3f}")
                st.text(chunk.text)

st.caption(f"Index: {loaded.source}, loaded in {loaded.seconds:.1f} s{memory_mb()}")
