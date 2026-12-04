# Documentation Intelligence RAG

Answers questions about the FastAPI documentation with citations, or says the documentation does not cover the question. Retrieval quality is measured with Recall@5 and MRR.

## Status

Phase 1 of 11: project setup and configuration. Ingestion, retrieval, answering, evaluation and the web interface are not built yet.

## Setup (Windows, PowerShell)

Requires [uv](https://docs.astral.sh/uv/).

```powershell
uv python install 3.12
uv sync
Copy-Item .env.example .env   # then edit .env; needed only from Phase 5
```

## Checks

```powershell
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

## Deployment dependencies

`uv.lock` pins every dependency. `requirements.txt` is exported from it for hosts that need pip:

```powershell
uv export --frozen --no-dev --no-hashes --no-emit-project -o requirements.txt
```
