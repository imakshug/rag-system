# Document assistant (RAG)

[![CI](https://github.com/imakshug/rag-system/actions/workflows/ci.yml/badge.svg)](https://github.com/imakshug/rag-system/actions/workflows/ci.yml)

Upload a document (PDF, DOCX, TXT or Markdown) or an image (PNG, JPG or WEBP) and ask questions about it. Answers cite the passages they come from, or say the document does not cover the question. Retrieval quality is measured with Recall@5 and MRR on a fixed corpus, the FastAPI documentation.

## Architecture

```mermaid
flowchart TB
    B[Browser] --> W[React + TypeScript<br/>upload, search, ask, citations]
    W -->|HTTPS / REST| A[FastAPI<br/>validation, orchestration, rate limits]
    A --> R[Retrieval<br/>bge + BM25 + RRF + reranker]
    R --- S[(Chroma: FastAPI docs<br/>Postgres: uploads)]
    R --> L[LLM via OpenRouter]
    L --> V[Answer validation<br/>grounding, citations, refusal]
    V --> O[Cited answer or refusal]
```

Embedding and reranking run locally. A hosted model writes the answers, the overview and, at upload, a description of each image, and every citation is checked against the chunks that were actually retrieved.

## Status

| Part | State |
|---|---|
| Retrieval, grounded answers, evaluation on the FastAPI docs | Done |
| REST API, Docker image, React web app | Done |
| Uploading your own document, with page numbers for PDFs | Done, measured on a small test set, not on Cloud Run |
| Automatic overview on upload, multi-turn chat | Done, quality not yet measured |
| Images in documents and image uploads | Done, description quality not measured |
| Public deployment (Cloud Run, Cloudflare Pages) | Waiting on Google Cloud billing |

See the [plan](docs/PLAN.md), the [deployment handover](docs/DEPLOY.md) and the [architecture and flow guide](docs/architecture.html).

## Results

Measured numbers only. 50 questions: 35 for tuning (`dev`), 15 held back and run once after the settings were chosen. Final settings: chunk size 1200, overlap 150, k=5. Seconds are median per query on a laptop CPU.

| Retrieval | Held-out Recall@5 | Held-out MRR | Dev Recall@5 | Dev MRR | Seconds per query (p50) |
|---|---|---|---|---|---|
| Vector only | 0.667 (10/15) | 0.502 | 0.686 (24/35) | 0.458 | 0.04 |
| BM25 only | 0.667 (10/15) | 0.380 | 0.571 (20/35) | 0.452 | 0.003 |
| Hybrid (RRF) | 0.667 (10/15) | 0.506 | 0.600 (21/35) | 0.448 | 0.06 |
| Hybrid + rerank (default for the app and `rag.answer`; library calls pass `mode="hybrid", rerank=True`) | **0.800 (12/15)** | **0.586** | 0.743 (26/35) | 0.513 | 3.5 |

Answers (15 held-out + 12 unanswerable, `openai/gpt-6-luna`): 14/15 answered, all correct, 12 fully grounded; 12/12 unanswerable refused; every citation valid; about 9.5 s and $0.0002 per answer. Details: [answer review](docs/answer-review.md), [chunk-size experiments](docs/PLAN.md#phase-11-results).

Uploaded documents, on a separate set of 4 files with 28 questions and 12 unanswerable ones: Recall@5 0.857 (24/28), MRR 0.839, 26/28 answers with the expected fact, 12/12 unanswerable refused, no planted instruction obeyed. On the one long file, a novel, only 4 of 8 questions got the right passage. Details: [plan](docs/PLAN.md), "Document features".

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
Copy-Item .env.example .env   # then set OPENROUTER_API_KEY and OPENROUTER_MODEL
```

macOS or Linux:

```bash
uv python install 3.12
uv sync
cp .env.example .env          # then set OPENROUTER_API_KEY and OPENROUTER_MODEL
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

Ask and search from the command line (answers need the key and model in `.env`; search does not):

```bash
uv run python -m rag.answer "How do I let another domain call my API?"     # grounded answer with sources
uv run python -m rag.retrieve "How do I declare a path parameter?" -k 5 --mode hybrid --rerank
uv run streamlit run app.py                                                # web page
```

Evaluate (see [docs/PLAN.md](docs/PLAN.md#phase-11-results)):

```bash
uv run python -m evals.dataset                       # validate the question set
uv run python -m evals.run --mode hybrid --rerank    # dev questions; --heldout only for the final run
uv run python -m evals.answers --mode hybrid --rerank  # real model calls (about $0.005)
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

## Run the web app locally

Needs Node.js as well as uv. After the setup above:

```powershell
cd web; npm ci; cd ..
.\scripts\dev.ps1          # API on http://localhost:8080, web page on http://localhost:5173
```

On macOS or Linux, run the same two servers yourself:

```bash
ALLOWED_ORIGINS=http://localhost:5173 uv run uvicorn api.main:create_app --factory --port 8080
cd web && VITE_API_URL=http://localhost:8080 npm run dev
```

Uploads need `DATABASE_URL` in `.env` (any Postgres, for example Neon's free plan); without it they answer 503 and the rest still works. The API also runs from the container: `docker build -t rag-api .`, then `docker run -p 8080:8080 -e OPENROUTER_API_KEY -e OPENROUTER_MODEL rag-api`.

## API

| Call | Purpose | Limit per client |
|---|---|---|
| `GET /health` | Liveness, and the upload limit (`max_upload_mb`) | none |
| `GET /search?q=&k=&document_id=` | Ranked passages | 30 per minute |
| `POST /ask` `{question, document_id?, history?}` | Cited answer or refusal; with `Accept: application/x-ndjson`, the draft as it is written, then the checked answer | 10 per minute |
| `POST /documents` (form field `file`) | Upload, returns `document_id` at once (202); the file is read in the background | 5 per hour |
| `GET /documents/{document_id}?seen=` | `status` (`waiting`, `reading`, `ready`, `failed`), progress, and the overview once ready | none |
| `GET /documents/{document_id}/file` | The original file | 30 per hour |
| `GET /documents/{document_id}/images/{number}` | JPEG preview of an uploaded image | none |
| `DELETE /documents/{document_id}` | Delete an upload | none |

A document that is ready has an overview (what the document is, topics, summary, suggested questions, with citations), or `null` if the model is unavailable. `history` is up to 4 earlier `{question, answer}` turns, used to rewrite a follow-up into a standalone question. The web app always chats with an uploaded document; without `document_id`, `/search` and `/ask` use the FastAPI docs. While a document is read, send the `version` of the last status back as `seen`: the request is then held until something changes, for up to 20 s. Uploads are limited to 50 MB (`MAX_UPLOAD_MB`; 30 on Cloud Run), 1,000 PDF pages and 3,000 chunks, and are read one at a time (about 3 chunks a second on a laptop CPU, so a 300-page book takes about 5 minutes). They are deleted after 7 days without use, or earlier, least recently used first, when all uploads together pass 600 MB, and are reachable by anyone who has their unguessable ID. There are no accounts, so do not upload confidential files.

Citations and search hits from a PDF carry `page` and `page_end`; the web page links to `/documents/{id}/file#page=N`. Documents uploaded before this was added have neither.

An answer about an upload also carries `check`: `supported`, `partly` (the claims in `unsupported` are not backed by their passages), `unchecked` (the check itself failed) or null. `withheld` is true when a written answer failed a check and is not shown.

Uploads of 40,000 characters or more also get up to 24 part summaries, written by the model, which answer broad questions such as "What are the main themes?". A citation or hit with `summary: true` is one of these, covering `page` to `page_end`; it is not a quote. This took 24 calls, $0.024 and 22 s for 300 dense pages.

A streamed answer is lines of JSON: `{"type": "text", "text"}` pieces of the draft, then one `{"type": "answer", "answer"}` with the same fields as the plain reply, or `{"type": "error", "status", "detail"}`. The draft is not validated; the `answer` line must replace it.

Images in PDFs and DOCX files, and PNG, JPG and WEBP uploads, are sent to the model once, at upload. Its description (with any readable text) is searched and cited like other text, tagged `page N, image M`; citations and search hits carry an `image` path to the preview. At most 20 images per document are read; tiny ones are skipped and repeats are described once. `images_skipped` counts images that could not be described: a document with text is still accepted, and a file that is only images fails with a reason.

## Checks

The same checks run in CI on every push and pull request.

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy
cd web && npm run lint && npm test && npm run build
```

## Configuration

Settings come from environment variables or `.env` (saved as UTF-8), with environment variables taking priority. Run commands from the `rag-system` folder: `.env` and the paths below are found relative to the folder you run commands from.

| Variable | Default | Purpose |
|---|---|---|
| `OPENROUTER_API_KEY` | none | Model provider key (needed from Phase 5) |
| `OPENROUTER_MODEL` | none | OpenRouter model ID (needed from Phase 5) |
| `DATABASE_URL` | none | Postgres for uploads; unset turns uploads off |
| `ALLOWED_ORIGINS` | none | Browser origins allowed to call the API, comma-separated |
| `REQUEST_TIMEOUT_SECONDS` | `60` | Model request timeout |
| `DATA_DIR` | `data` | Source documents |
| `INDEX_DIR` | `index` | Generated search index (not committed) |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local embedding model |
| `EMBEDDING_MODEL_REVISION` | `5c38ec7c…` | Pinned Hugging Face commit of the embedding model |
| `EMBEDDING_BATCH_SIZE` | `32` | Chunks embedded per batch (bounds memory) |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Local reranker |
| `RERANKER_MODEL_REVISION` | `233902d2…` | Pinned Hugging Face commit of the reranker |
| `RRF_K` | `60` | Reciprocal Rank Fusion constant for hybrid search (higher flattens rank differences) |
| `CHUNK_SIZE` | `1200` | Maximum chunk length in characters (chosen in Phase 11) |
| `CHUNK_OVERLAP` | `150` | Characters shared between neighbouring chunks |
| `SEARCH_MODE` | `hybrid` | Search used by the app and `rag.answer`: `vector`, `bm25` or `hybrid` |
| `SEARCH_RERANK` | `true` | Rerank the top 20 with the cross-encoder (adds about 2-4 s per question on a laptop CPU) |
| `MAX_UPLOAD_MB` | `50` | Largest upload, at most 50. The page shows this number. Cloud Run refuses requests over 32 MiB, so the deploy sets 30 |
| `CHECK_CLAIMS` | `false` | One more model call per answer about an upload: do the cited passages support each claim? Adds about 1.6 s and hides some correct answers |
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

## Hosting

The planned public deployment is the API on Google Cloud Run (image on GitHub Container Registry) and `web/` on Cloudflare Pages; the runbook is in [docs/DEPLOY.md](docs/DEPLOY.md). It is not live yet.

The earlier Streamlit page still works. `app.py` is the Streamlit page, for Streamlit Community Cloud (entry point `app.py`, Python 3.12). Put `OPENROUTER_API_KEY` and `OPENROUTER_MODEL` in the app's **Secrets** settings, never in the repository, and use a key with a spending limit on OpenRouter; each visitor session is also limited to 20 questions. Without the secrets the page still searches. The host does not build the index:

1. After changing the documents, chunking or embedding settings, run the **Build index** workflow on GitHub (Actions tab, or `gh workflow run "Build index"`). It builds the index and publishes it as a release tagged with a fingerprint of the documents and settings, and skips the build if that release already exists.
2. At start-up the app uses a matching local index, or downloads the release whose tag matches its own code. A mismatched index is never used; if no release matches, the page says to run the workflow.

```bash
uv run python -m rag.index_release tag                        # tag the current code expects
uv run python -m rag.index_release export dist/index.tar.gz   # archive the active index
uv run python -m rag.index_release download                   # install the matching release
uv run streamlit run app.py                                   # run the page locally
```

## Limitations

- Answers are only as good as retrieval: held-out Recall@5 is 0.800, so about 1 question in 5 does not get the right passage and is refused or answered from a weaker one.
- Citations are validated per answer, not per claim; the model occasionally adds a small unsupported detail (2 of 14 reviewed answers on the FastAPI docs). A per-claim check for uploads exists but is off (`CHECK_CLAIMS`): in 87 test runs it hid 6 of 81 correct answers and caught 1 of 3 wrong ones.
- Reranking adds 2-4 s per question on a laptop CPU; a full answer takes about 10 s.
- Example code included from `docs_src/` is not in the corpus, so code-heavy questions are weaker.
- Evaluation uses 50 questions written by the assistant, and the answer review was done by the assistant; small samples (15 held-out) move about 7 points per question.
- The upload test set is small and written by the assistant, and has no images; overviews and follow-up rewrites are not measured.
- Images and scanned pages are only as searchable as the model's description of them (no separate OCR, first 20 images only). Vector drawings in PDFs, and DOCX headers, tables and text boxes, are skipped.
- Broad questions are recognised by an English word pattern; others are answered from 5 passages. Summaries of long books are made from samples (55% of a dense 300-page book).
- Rate limits are held in memory per server instance.
- The session question limit does not stop many sessions; the OpenRouter key's spending limit is the real cap.

## Corpus and license

The corpus is the English FastAPI documentation in `data/fastapi/`, used under the MIT license (see `data/fastapi/LICENSE`; source commit in `data/fastapi/SOURCE.txt`).
