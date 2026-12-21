# Documentation Intelligence RAG

[![CI](https://github.com/imakshug/rag-system/actions/workflows/ci.yml/badge.svg)](https://github.com/imakshug/rag-system/actions/workflows/ci.yml)

Answers questions about the FastAPI documentation with citations, or says the documentation does not cover the question. Retrieval quality is measured with Recall@5 and MRR.

## Architecture

```mermaid
flowchart LR
    D[FastAPI docs<br/>Markdown] --> I[Ingest<br/>heading-aware chunks]
    I --> V[(Chroma<br/>vector index)]
    I --> B[(BM25<br/>keyword index)]
    Q[Question] --> V & B
    V & B --> F[Reciprocal rank fusion]
    F --> R[Rerank<br/>top 5]
    R --> L[LLM via OpenRouter]
    L --> A[Cited answer<br/>or refusal]
```

Embedding and reranking run locally. Only answer generation calls a hosted model, and every citation is checked against the chunks that were actually retrieved.

## Status

Phase 10 of 11: the FastAPI docs are loaded, split into chunks (155 files, about 1,650 chunks), embedded locally and stored in Chroma; search works by vector, BM25 keywords, hybrid (Reciprocal Rank Fusion) and optional cross-encoder reranking; grounded answers with validated citations come from OpenRouter (`python -m rag.answer "question"`); a 50-question evaluation set and script measure retrieval. Chunk-size experiments, the held-out run and the full web interface remain. See the [implementation plan](docs/PLAN.md) and the [architecture and flow guide](docs/architecture.html).

## Results

Measured numbers only. 50 questions: 35 for tuning (`dev`), 15 held back for one final run. Results below are `dev` only, chunk size 800, k=5 (`python -m evals.run --mode ... [--rerank]`). Seconds are median per query on a laptop CPU.

| Retrieval | Recall@5 | MRR | Seconds per query (p50) |
|---|---|---|---|
| Vector only | 0.629 (22/35) | 0.380 | 0.07 |
| BM25 only | 0.543 (19/35) | 0.451 | 0.01 |
| Hybrid (RRF) | 0.629 (22/35) | 0.427 | 0.07 |
| Hybrid + rerank | 0.714 (25/35) | 0.409 | 2.16 |

## Design decisions

- **Chunks are exact slices of the source text.** Each evaluation question stores a short exact quote from its source document. A retrieved chunk counts as correct if it comes from that source and contains the quote, so the test set stays valid when chunk size changes. That only works if chunking never rewrites text, which is why the chunker is a small offset-based scanner instead of a Markdown library that parses and re-renders.
- **Split by heading first, then by size.** Each chunk keeps its heading path (for example `Request Files > Import File`) for citations, and breaks prefer blank lines outside code blocks.
- **Stable chunk IDs.** IDs are derived from the source path and the chunk text, so re-running ingestion does not create duplicates and editing one section does not change the IDs of unrelated chunks.
- **The index is never edited in place.** Ingestion builds a complete new index, validates it, writes a manifest last, then switches an `ACTIVE` pointer with one atomic file replace. A crash at any step leaves the previous index in use, and the previous index is kept for rollback.
- **Every index records what it was built from.** The manifest holds a corpus fingerprint, the embedding model and pinned revision, the chunking settings and versions; an index that no longer matches is refused with a "rebuild" message instead of returning wrong results.
- **Unchanged chunks are not embedded again.** A stored vector is reused only when the chunk ID and a hash of the exact embedded text (heading path plus chunk text) both match.
- **Plain Python, no RAG framework.** Every retrieval step is visible and testable on its own.
- **One module talks to the model provider** (`rag/llm.py`), so the provider can change without touching retrieval or answering.
- **The corpus is kept byte-for-byte.** `data/fastapi/` is a copy of the upstream docs at a pinned commit; `.gitattributes` stops Git from changing its line endings.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

Windows (PowerShell):

```powershell
uv python install 3.12
uv sync
Copy-Item .env.example .env   # then edit .env; needed only from Phase 5
```

macOS or Linux:

```bash
uv python install 3.12
uv sync
cp .env.example .env          # then edit .env; needed only from Phase 5
```

On Windows, PyTorch needs a current [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist) (x64). An older one fails with `Error loading ... shm.dll`.

Build the index (the first run downloads the embedding model, about 130 MB):

```bash
uv run python -m rag.ingest                     # build; reuses vectors of unchanged chunks
uv run python -m rag.ingest --dry-run           # only report files and chunks
```

Recovery:

```bash
uv run python -m rag.ingest --rollback          # switch back to the previous index
uv run python -m rag.ingest --clear-stale-lock  # after a crashed ingestion; refuses if one is running
```

A corrupted or incompatible index is fixed by building again; delete the `index/` folder to start from nothing.

Search from the command line:

```bash
uv run python -m rag.retrieve "How do I declare a path parameter?" -k 5
```

From another Python project, pass the paths explicitly; relative paths in a `.env` file are resolved against that file's folder:

```python
from pathlib import Path
from rag.config import load_settings
from rag.retrieve import Retriever

settings = load_settings(env_file=Path("/path/to/rag-system/.env"))
with Retriever.from_settings(settings) as retriever:
    results = retriever.search("How do I declare a path parameter?", k=5)
```

## Checks

The same checks run in CI on every push and pull request.

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy
```

## Configuration

Settings come from environment variables or `.env` (saved as UTF-8), with environment variables taking priority. Run commands from the `rag-system` folder: `.env` and the paths below are found relative to the folder you run commands from.

| Variable | Default | Purpose |
|---|---|---|
| `OPENROUTER_API_KEY` | none | Model provider key (needed from Phase 5) |
| `OPENROUTER_MODEL` | none | OpenRouter model ID (needed from Phase 5) |
| `REQUEST_TIMEOUT_SECONDS` | `60` | Model request timeout |
| `DATA_DIR` | `data` | Source documents |
| `INDEX_DIR` | `index` | Generated search index (not committed) |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local embedding model |
| `EMBEDDING_MODEL_REVISION` | `5c38ec7c…` | Pinned Hugging Face commit of the embedding model |
| `EMBEDDING_BATCH_SIZE` | `32` | Chunks embedded per batch (bounds memory) |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Local reranker |
| `RERANKER_MODEL_REVISION` | `233902d2…` | Pinned Hugging Face commit of the reranker |
| `RRF_K` | `60` | Reciprocal Rank Fusion constant for hybrid search (higher flattens rank differences) |
| `CHUNK_SIZE` | `800` | Maximum chunk length in characters |
| `CHUNK_OVERLAP` | `100` | Characters shared between neighbouring chunks |
| `EXCLUDE_PATTERNS` | none | Extra JSON list of paths under `DATA_DIR` to leave out, added to the corpus's own list in `data/exclude.txt`; `*` matches any characters |
| `MAX_FILES` | `2000` | Ingestion stops with an error above this many files |
| `MAX_FILE_BYTES` | `2000000` | Larger files are skipped and reported |
| `INDEX_RELEASE_URL` | `https://github.com/imakshug/rag-system/releases/download` | Where the app downloads a prebuilt index when none matches locally; empty disables downloading |

## Deployment dependencies

`uv.lock` pins every dependency. `requirements.txt` is exported from it for hosts that need pip, and CI fails if the committed copy is out of date. PyTorch comes from its CPU-only package index (the default Linux build adds several GB of GPU libraries), which pip must be told about:

```bash
uv export --frozen --no-dev --no-hashes --no-emit-project -o requirements.txt
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

## Hosting (search-only preview)

`app.py` is a search-only Streamlit page, hosted on Streamlit Community Cloud (entry point `app.py`, Python 3.12). The host does not build the index:

1. After changing the documents, chunking or embedding settings, run the **Build index** workflow on GitHub (Actions tab, or `gh workflow run "Build index"`). It builds the index and publishes it as a release tagged with a fingerprint of the documents and settings, and skips the build if that release already exists.
2. At start-up the app uses a matching local index, or downloads the release whose tag matches its own code. A mismatched index is never used; if no release matches, the page says to run the workflow.

```bash
uv run python -m rag.index_release tag                        # tag the current code expects
uv run python -m rag.index_release export dist/index.tar.gz   # archive the active index
uv run python -m rag.index_release download                   # install the matching release
uv run streamlit run app.py                                   # run the page locally
```

## Corpus and license

The corpus is the English FastAPI documentation in `data/fastapi/`, used under the MIT license (see `data/fastapi/LICENSE`; source commit in `data/fastapi/SOURCE.txt`).
