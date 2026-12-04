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

Phase 2 of 11: the FastAPI docs are loaded and split into chunks (155 files, about 1,650 chunks). Embeddings, retrieval, answering, evaluation and the web interface are not built yet. See the [implementation plan](docs/PLAN.md) for all phases.

## Results

Filled in only with measured numbers, once evaluation runs (Phase 8 onward). 50 questions: 35 for tuning, 15 held back for one final run.

| Retrieval | Recall@5 | MRR | Seconds per query |
|---|---|---|---|
| Vector only | – | – | – |
| BM25 only | – | – | – |
| Hybrid (RRF) | – | – | – |
| Hybrid + rerank | – | – | – |

## Design decisions

- **Chunks are exact slices of the source text.** Each evaluation question stores a short exact quote from its source document. A retrieved chunk counts as correct if it comes from that source and contains the quote, so the test set stays valid when chunk size changes. That only works if chunking never rewrites text, which is why the chunker is a small offset-based scanner instead of a Markdown library that parses and re-renders.
- **Split by heading first, then by size.** Each chunk keeps its heading path (for example `Request Files > Import File`) for citations, and breaks prefer blank lines outside code blocks.
- **Stable chunk IDs.** IDs are derived from the source path and the chunk text, so re-running ingestion does not create duplicates and editing one section does not change the IDs of unrelated chunks.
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

To see what would be indexed:

```bash
uv run python -m rag.ingest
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
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Local reranker |
| `CHUNK_SIZE` | `800` | Maximum chunk length in characters |
| `CHUNK_OVERLAP` | `100` | Characters shared between neighbouring chunks |
| `EXCLUDE_PATTERNS` | none | Extra JSON list of paths under `DATA_DIR` to leave out, added to the corpus's own list in `data/exclude.txt`; `*` matches any characters |
| `MAX_FILES` | `2000` | Ingestion stops with an error above this many files |
| `MAX_FILE_BYTES` | `2000000` | Larger files are skipped and reported |

## Deployment dependencies

`uv.lock` pins every dependency. `requirements.txt` is exported from it for hosts that need pip, and CI fails if the committed copy is out of date:

```bash
uv export --frozen --no-dev --no-hashes --no-emit-project -o requirements.txt
```

## Corpus and license

The corpus is the English FastAPI documentation in `data/fastapi/`, used under the MIT license (see `data/fastapi/LICENSE`; source commit in `data/fastapi/SOURCE.txt`).
