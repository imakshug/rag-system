# Implementation plan

Document assistant (RAG): upload any document (PDF, DOCX, TXT, MD, and images from D1c), get an automatic overview of what it is about, then chat with it. Every answer is cited, and it says so when the document does not cover the question. The FastAPI documentation is the evaluated corpus (Phases 1 to 11): the retrieval numbers below come from it. The web page works only on uploaded documents.

Product direction changed on 2026-12-23 from "FastAPI docs Q&A" to this. Order of the remaining work: D1b uploads, D1d overview and chat, D1c images, D3 deploy, D4 README. Live status and to-dos: [DEPLOY.md](DEPLOY.md).

Model: `openai/gpt-6-luna` through OpenRouter (accepts text and images; about $0.0002 per answer). It is set by `OPENROUTER_MODEL`, so swapping models (e.g. a free one) needs no code change, but the answer quality numbers hold only for the model they were measured with.

Build one phase at a time. After each phase: review the code, fix Critical and High findings, run the checks, then commit. Do not start a phase before the previous one is committed. About 21 hours in total, plus the interface and deployment.

## Status

| # | Phase | Hours | Status |
|---|---|---|---|
| 1 | Environment, Git, configuration | 1 | Done (`5b22cfd`) |
| 2 | Markdown loader and heading-aware chunking | 3 | Done |
| 3 | Embeddings and Chroma storage | 2 | Done (`8742639`) |
| 4 | Vector search | 1 | Done |
| 5 | LLM client, retries, logging | 2 | Done |
| 6 | Grounded answers, citations, refusal | 2 | Done |
| 7 | Evaluation dataset | 3 | Done |
| 8 | Evaluation script: Recall@5, MRR | 2 | Done |
| 9 | BM25 and Reciprocal Rank Fusion | 2 | Done |
| 10 | Reranking | 1 | Done |
| 11 | Chunk-size experiments, final held-out evaluation, answer quality | 2 | Done |
| — | Hosting check (after Phase 4), minimal deployment (after Phase 6) | — | Hosting check: code done, deployment pending |
| — | Streamlit interface, README, final deployment | — | Interface, README and audit done ([audit](audit.md)); deployment pending |
| D1 | FastAPI service, Dockerfile, CI image build | — | Done (`15245f4`, `d17d438`); live status in [DEPLOY.md](DEPLOY.md) |
| D1b | Document uploads: ask questions about your own file | — | Done 2026-12-23; Postgres on Neon ([details](#deployment-and-uploads)) |
| D1d | Document assistant: automatic overview on upload (what it is, topics, summary, suggested questions, cited) and multi-turn chat (client-held history, follow-ups rewritten to standalone questions); chat-style web page | — | Done 2026-12-23 ([details](DEPLOY.md#next-actions)) |
| D1c | Image support: images in PDF/DOCX and image uploads described by the model (`openai/gpt-6-luna`), indexed as chunks, previews shown in citations | — | Done 2026-12-23; quality on images not measured ([details](DEPLOY.md#next-actions)) |
| D2 | React frontend (Vite, TypeScript) on Cloudflare Pages | — | Frontend done (`e7b4d2a`); Pages deploy waits for D3 |
| D3 | Cloud Run deployment; measure cold start, p50/p95, memory | — | Blocked: Google Cloud billing under verification |
| D4 | README: architecture diagram, live link, results | — | Planned |

## Rules for every phase

| Area | Rule |
|---|---|
| Ingestion | File count and size limits, no paths outside the data folder, deterministic normalization |
| Chunking | Chunk text stays an exact slice of the normalized source |
| Embedding | Batches of fixed size, bounded memory, clear error if the model fails to load |
| Index | Single writer, build-then-switch, compatibility check before every use |
| Retrieval | Bounded candidate counts, no duplicate chunks, stable tie-breaking (score, then chunk ID) |
| RRF | Rank arithmetic tested; output deterministic |
| Reranker | Runs on CPU; candidate count bounded; memory use measured |
| LLM | Timeout, at most two retries, limits on prompt and output tokens |
| Citations | IDs must belong to the retrieved chunks |
| Evaluation | Dataset version and full configuration saved with every result; per-question failures reported |
| Streamlit | Models and index loaded once per process and reused across reruns; cache keyed by configuration; no user-specific results in shared caches |
| Deployment | Secrets in host settings, rate limits, spending cap, memory checked early |

Embedding and reranking run on the machine that runs the application (your laptop now, the host after deployment). Only answer generation is sent to OpenRouter.

Project 1 uses no LangChain or LlamaIndex code. Project 2 uses LangGraph for orchestration and calls this package for retrieval.

## Architecture

```
Ingestion:  data/*.md -> loader -> heading-aware chunker -> embedder -> Chroma + BM25 index
Answering:  question -> vector search + BM25 -> RRF -> rerank -> top 5 -> LLM -> citation check -> answer or refusal
```

| Module | Responsibility | Phase |
|---|---|---|
| `rag/config.py` | Settings from environment and `.env` | 1 |
| `rag/models.py` | Shared data contracts: `Chunk`, `SearchResult`, `Answer`, `EvaluationQuestion` | 2 onward |
| `rag/chunking.py` | Pure Markdown parsing and splitting, no file access | 2 |
| `rag/ingest.py` | File loading and the ingestion command; orchestrates chunking, embedding and indexing | 2, 3 |
| `rag/embedding.py` | Embedder interface, local sentence-transformers model, embedded-text format | 3 |
| `rag/index.py` | Chroma storage, manifest, build-then-switch, rollback, writer lock | 3 |
| `rag/retrieve.py` | Vector, BM25, hybrid search and reranking | 4, 9, 10 |
| `rag/llm.py` | The only module that calls OpenRouter | 5 |
| `rag/answer.py` | Prompt, citation validation, refusal | 6 |
| `evals/` | Dataset, metrics, experiment runs | 7, 8, 11 |
| `app.py` | Streamlit interface only, no business logic | Final |

## Phase 1: Environment, Git, configuration (done)

- Python 3.12 with uv, pinned dependencies in `uv.lock` and `requirements.txt`
- Settings in `rag/config.py`: defaults, environment variables, UTF-8 `.env` (BOM accepted), validation, hidden secrets
- `require_llm()` checks `OPENROUTER_API_KEY` and `OPENROUTER_MODEL` only when the model is needed
- pytest, ruff and strict mypy; 38 tests

## Phase 2: Markdown loader and heading-aware chunking

**Goal:** turn the FastAPI docs into chunks with `id`, `text`, `source`, `heading`, `position`.

**Corpus:** FastAPI commit `8e36534` (2026-12-03), `docs/en/docs`, 159 files, 1.5 MB, MIT license. Stored in `data/fastapi/` with `LICENSE` and `SOURCE.md` (commit and date).

Decisions (approved):
- Exclude `release-notes.md` (737 KB changelog, half the corpus), the two banner snippets and `_llm-test.md` (a test file for the docs' translation tooling), listed in `data/exclude.txt` next to the corpus (the `EXCLUDE_PATTERNS` setting adds more); excluded files are listed in the report
- Commit the corpus so evaluation quotes stay valid; ruff is configured to never format `data/`

Result on the real corpus (chunk size 800, overlap 100): 155 files loaded, 4 excluded, 0 skipped, front matter removed from 4 files, 1,659 chunks of 44 to 798 characters. Run `uv run python -m rag.ingest` to reproduce.

Corpus features to handle:

| Feature | Handling |
|---|---|
| `# Title { #anchor }` headings | Remove the `{ #... }` suffix from the heading name |
| `# comment` lines inside code blocks | Track code fences; not headings |
| `{* ../../docs_src/... *}` code includes | Keep the line; the example code is not in the corpus (known limitation) |
| `/// note ... ///` boxes and code blocks | Avoid splitting inside them where possible |
| Front matter (`---` block) in 5 files | Exclude from chunks; list in the report |
| Near-empty `reference/` pages | Keep; known limitation |
| Lines up to 1,127 characters | Split at whitespace; mid-word only as a last resort |
| Files without headings | Supported with an empty heading |

Design:
- Chunk text is an exact slice of the normalized source text (line endings unified, BOM removed), so evidence quotes always match
- `heading` is the full path, for example `Request Files > Import File`
- Split by heading, then blank lines, then line ends, then whitespace; overlap only within a section
- IDs from source path, chunk text and a repeat counter: unchanged chunks keep their ID when other sections change
- Files sorted; maximum file size and count; links pointing outside `data/` rejected; unreadable and non-UTF-8 files skipped with a reason

Tests: no text lost; size and overlap limits; heading paths and anchors; `#` inside code blocks; empty and heading-less files; oversized sections and long lines; non-UTF-8 files; invalid size and overlap; link outside `data/`; stable IDs across runs; editing one section changes only its IDs; a smoke test on the real corpus.

Out of scope: embeddings and storage (Phase 3).

## Phase 3: Embeddings and Chroma storage

**Goal:** embed chunks with `BAAI/bge-small-en-v1.5` and store them in Chroma.

- Load the model once; same model and preprocessing for documents and queries
- Validate vector count and dimension
- Embed in fixed-size batches; clear error if the model cannot be loaded
- Store `id`, `text`, `source`, `heading`, `position` as metadata
- Re-ingestion reuses vectors of unchanged chunk IDs instead of embedding them again
- Clear messages for a missing or empty index; documented rebuild and recovery commands

**Index manifest.** Every index stores a manifest, checked before each use; a mismatch stops with a clear "rebuild the index" message instead of returning wrong results:

| Field | Example |
|---|---|
| Index schema version | `1` |
| Corpus fingerprint | SHA-256 over every included file's path and contents |
| Embedding model and revision | `BAAI/bge-small-en-v1.5` at a pinned revision |
| Embedding dimension | `384` |
| Vector normalization and distance metric | normalized, cosine |
| Chunking algorithm version, chunk size, overlap, exclude patterns | `1`, `800`, `100`, `[...]` |
| Chunk count | `1659` |
| Build time | ISO 8601 UTC |

**Build-then-switch (required).** Ingestion never modifies the active index:

1. Build a complete new index in its own folder.
2. Validate it: chunk count matches, IDs unique and complete, metadata present, vector dimension correct, manifest written last.
3. Switch the active pointer (a small file naming the active folder) with one atomic file replace.
4. Keep the previous index for recovery; delete older ones.

Searches keep using the old index until the switch. A crash at any step leaves the old index active.

**Single writer.** A lock file created with exclusive-create mode guards the whole build-and-switch, holding the process ID and start time. A second ingestion fails at once with a clear message. A lock whose process no longer exists counts as stale and is reported, with a documented command to clear it.

Result on the real corpus (Windows laptop, 4 CPU threads): 1,659 chunks, 384 dimensions, cosine. Chunks average 162 tokens (maximum 361), so none exceed the model's 512-token limit. A full build embeds about 5 chunks per second and takes about 7 minutes; a rebuild with nothing changed reuses every vector and takes about 25 seconds, most of it importing PyTorch. Using 8 threads instead of 4 was slower.

Tests: vector shape; metadata kept; index reopens; repeated run reuses vectors and creates no duplicates; modified file updates the index without stale chunks; empty corpus; every manifest mismatch detected; failure during build leaves the old index active; failure after build but before switch leaves the old index active; second ingestion refused while one runs; stale lock reported; search reads the old index during a rebuild. Unit tests use a fake embedder; one integration test uses the real model.

## Phase 4: Vector search

**Goal:** `search(question, k, mode, rerank) -> list[SearchResult]`, with vector mode working first. Defaults are `mode="vector"`, `rerank=False` until measurements justify hybrid and reranking (Phases 9 and 10); defaults that raise would break every plain call.

- Validate the question (not empty, length limit) and `k` (1 to a fixed maximum)
- `SearchResult` keeps the chunk, score and method; no duplicate chunks
- Not coupled to Streamlit or the LLM
- The `mode` and `rerank` parameters exist from the start; modes not built yet raise a clear error
- Ties broken by chunk ID so results are deterministic

**Package reuse (needed before Project 2).** The package must work when installed into another project:

- Data and index locations come only from explicit settings or function arguments, never from the caller's working directory by accident
- The package never writes inside its own installed folder
- The FastAPI corpus is this project's demo data, not part of the reusable package

Implemented: `Retriever` in `rag/retrieve.py` (model and index loaded once, index checked against the current corpus and settings, `python -m rag.ingest` hint when missing); `load_settings` makes relative `DATA_DIR` and `INDEX_DIR` absolute against the `.env` folder (or the current folder without one); `python -m rag.retrieve "question"` prints the top results.

Hand-checked questions on the real index (k=5, all worded differently from the docs):

| Question | Expected page | Rank | Top score |
|---|---|---|---|
| How do I declare a path parameter with a type? | `tutorial/path-params.md` | 1 | 0.886 |
| How can my endpoint accept an uploaded file? | `tutorial/request-files.md` | 1 | 0.753 |
| How do I run code once when the app starts and when it shuts down? | `advanced/events.md` | 1 | 0.736 |
| How do I let a browser frontend on another domain call my API? | `tutorial/cors.md` | 1 | 0.765 |
| How do I return 201 instead of 200 when an item is created? | `tutorial/response-status-code.md` | 1 | 0.679 |

Observations:
- Scores are compressed: relevant results scored 0.68 to 0.89 and near misses only slightly lower (for example 0.674 for `additional-status-codes.md`). A cosine score is not a relevance threshold; Phase 6 must not refuse on score alone.
- For the 201 question the top chunk explains status codes but not the `status_code=201` example, which lives in `docs_src/` and is not in the corpus.
- Several results often come from the same page; Phase 8 metrics count a page once only if the chunk holds the evidence quote.
- Opening the retriever takes about 28 s (PyTorch import, model load, corpus check); a search takes about 0.06 s (median of 5; maximum 0.31 s for the first).

Tests: five hand-checked questions documented with observations; empty index; invalid `k`; metadata present; ordering by score with stable ties; repeated queries return the same results; a reuse test that installs the package into a temporary project, runs from another folder with explicit paths, and searches successfully.

**Hosting check after Phase 4.** Deploy a minimal search-only build to the chosen free host to measure memory and start-up time with the embedding model, before more is built on top.

Host: Streamlit Community Cloud, public app (Hugging Face Spaces needs PRO for CPU Spaces; Render and Koyeb free tiers have 512 MB; Cloud Run needs billing). The host does not build the index: the manual "Build index" workflow builds it on GitHub and publishes it as a release tagged with a fingerprint of the documents and settings (`rag/index_release.py`); the app downloads the release matching its own code at start-up and refuses any other.

| Measurement | Local (Windows) | Streamlit Community Cloud |
|---|---|---|
| Memory after loading | about 556 MB | not yet measured |
| Start-up (first visit) | 72.5 s cold | not yet measured |
| First search | 2.90 s | not yet measured |
| Index archive | 5.8 MB (1659 chunks) | — |

Tests: export/install round trip; archives for other documents, with several roots, path traversal or damage are refused; download of the matching release, missing release (instructions shown), disabled download, scheme refusal, size limit; the Streamlit page shows ranked results, an empty-question warning and a load error instead of a crash.

## Phase 5: LLM client, retries, logging

**Goal:** a reliable OpenRouter client in `rag/llm.py`.

- Credentials from `require_llm()`; explicit timeout; limits on prompt and output tokens
- Retry timeouts, rate limits and server errors at most twice with increasing delay; no retry on permanent errors such as an invalid key
- Handle empty and malformed responses
- Return a consistent result: text, tokens, cost when available, seconds
- Log usage without secrets or full prompts
- Easy to replace with a fake in tests

Tests: success, timeout, retryable failure, permanent failure, retry exhaustion, missing key, malformed response, usage logging. No network in unit tests. A real call is run only with permission and reported as such.

## Phase 6: Grounded answers, citations, refusal

**Goal:** `ask(question) -> Answer` with `text`, `citations`, `found`, `tokens`, `seconds`.

- Retrieve first; if nothing relevant, refuse without calling the model
- The prompt contains only the retrieved chunks, marked as untrusted data
- The model must cite chunk IDs; citations not among the retrieved chunks are rejected
- An answer without citations is rejected or treated as a refusal
- Instructions inside documents are ignored

Tests: supported question cited; citation IDs valid; unsupported question refused; empty retrieval; missing citations; invented citation detected; provider failure gives a clear error; a document with planted instructions cannot change the behaviour. Spot-check citations on real answers.

Spot-check with `openai/gpt-6-luna` (k=5, real calls, run once):

| Question | Found | Citations | Tokens | Cost (USD) | Seconds |
|---|---|---|---|---|---|
| How do I let a browser frontend on another domain call my API? | yes | 2, both `tutorial/cors.md`, correct | 1240 | 0.00022 | 4.1 |
| How can my endpoint accept an uploaded file? | yes | 3: `reference/uploadfile.md`, `tutorial/request-files.md` (x2), correct | 871 | 0.00012 | 1.8 |
| What is the name of the FastAPI mascot animal? (unanswerable) | no, refused | none | 485 | 0.00005 | 1.3 |

Every citation named a retrieved chunk and each claim matched its cited text on manual reading. Three questions are a smoke test, not an evaluation; Phase 11 measures answer quality.

**Minimal deployment after Phase 6**, if practical: a command or bare page that answers one question on the host, to check memory, secrets and cost before the final interface. Needs a key you are allowed to use on a hosted app, with a spending limit.

## Phase 7: Evaluation dataset

**Goal:** 50 questions in `evals/questions.jsonl`: 35 `dev`, 15 `heldout`.

- Fields: `question`, `source`, `evidence` (a short exact quote from the source), `split`
- Mix of exact API identifiers and conceptual questions, wording different from the source, some needing evidence from several sections
- Each question tagged with a topic (for example `security`, `dependencies`, `deployment`); a topic's closely related questions all go in the same split, so held-out questions are not near-copies of development ones
- A separate set of at least 10 unanswerable questions for refusal testing, without changing the main schema
- Validator: format, required fields, split values, evidence found in the normalized source text, no duplicates or near-duplicates, exactly 35/15
- The dataset file is versioned, and its hash is saved with every result

Tests: valid file passes; each invalid case reported clearly. Held-out questions are never used for tuning.

15 held-out questions is a small sample (one question is about 7 points), so reports give counts alongside percentages.

Result: `evals/questions.jsonl` (35 dev, 15 held-out; dev topics: path and query parameters, body, responses, errors, background tasks, forms and files, mounting, middleware, headers and cookies, OpenAPI, tooling, dependencies, configuration and lifecycle, structure; held-out topics: security, deployment, testing) and `evals/unanswerable.jsonl` (12 questions). `python -m evals.dataset` validates both and prints the dataset hash. The questions and quotes were written by the assistant and should be skimmed by a person before final results are trusted.

## Phase 8: Evaluation script

**Goal:** measure Recall@5, MRR and seconds per query.

- **Relevance, stated in every report:** a retrieved chunk is relevant if its `source` equals the question's `source` and its text contains the `evidence` quote exactly, after the same normalization as ingestion. Recall@5 and MRR both use this rule. A quote split across two chunks counts as not found, and such cases are listed separately
- Metric functions separate from retrieval
- Per-question failures and totals; results saved as JSON with the settings used
- `dev` by default; held-out only with an explicit flag
- Command-line entry point

Tests: metrics on hand-built cases; empty retrieval; evidence never found; rank ordering; latency averaging; output format. Then run and record the vector-only baseline.

Vector-only baseline (dev, 35 questions, chunk size 800, k=5; `evals/results/20261221T131341Z-dev-vector-c800.json`):

| Variant | Recall@5 | MRR | Seconds per query (p50 / p95 / max) |
|---|---|---|---|
| Vector only | 0.629 (22/35) | 0.380 | 0.068 / 0.226 / 0.580 |

No evidence quote was split across chunks. 13 misses, mostly questions worded differently from the docs (for example "404 error" for `HTTPException`, "images and CSS" for `StaticFiles`), which is where keyword search may help.

## Phase 9: BM25 and Reciprocal Rank Fusion

**Goal:** keyword search plus hybrid search.

- BM25 as an independent component with the same result shape
- RRF combines ranks, not raw scores, with a configurable constant
- Deduplicate by chunk ID; metadata kept; modes `vector`, `bm25`, `hybrid`
- Hybrid becomes the default only if measurements support it

Tests: BM25 finds exact identifiers; RRF arithmetic; a chunk found by one or both methods; duplicates removed; mode selection. Record measured results for vector, BM25 and hybrid.

Implementation: `rag/bm25.py` (Okapi BM25, k1=1.5, b=0.75, over heading + text; identifiers kept whole and split at underscores; a short list of question words dropped), built on the first keyword search. Hybrid fuses the top max(20, 4k) candidates of each method with RRF (`RRF_K`, default 60).

Dev results (35 questions, chunk size 800, k=5, RRF_K=60, untuned):

| Variant | Recall@5 | MRR | Seconds per query (p50 / p95 / max) |
|---|---|---|---|
| Vector only | 0.629 (22/35) | 0.380 | 0.068 / 0.226 / 0.580 |
| BM25 only | 0.543 (19/35) | 0.451 | 0.009 / 0.016 / 0.466 |
| Hybrid | 0.629 (22/35) | 0.427 | 0.069 / 0.275 / 0.734 |

BM25 ranks its hits higher (best MRR) but misses paraphrased questions; hybrid keeps vector's recall and improves MRR by 0.047, about 1.6 questions' worth on 35. That is too small to justify changing the default yet: vector stays the default until reranking is measured (Phase 10) and the final choice is made in Phase 11. BM25's max time includes building its index on the first query (about 0.45 s).

## Phase 10: Reranking

**Goal:** rerank hybrid candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2`.

- Load once; optional; bounded candidate count
- Scores matched to the right candidates; metadata kept
- Added latency recorded; clear errors on model failure

Tests: known example reordered; metadata kept; empty input; disabled reranking keeps order; output size bounded; latency recorded. Record measured results for hybrid + rerank.

Implementation: `rag/rerank.py`, model pinned to revision `233902d2` (the Hub now names it `cross-encoder/ms-marco-MiniLM-L6-v2`; the old name redirects). `search(..., rerank=True)` takes the top 20 first-stage results of the chosen mode, rescores heading + text with the cross-encoder and returns the top k (`method="rerank"`). The model loads on the first reranked search and is reused.

Dev results (35 questions, chunk size 800, k=5, 20 candidates):

| Variant | Recall@5 | MRR | Seconds per query (p50 / p95) |
|---|---|---|---|
| Vector only | 0.629 (22/35) | 0.380 | 0.068 / 0.226 |
| BM25 only | 0.543 (19/35) | 0.451 | 0.009 / 0.016 |
| Hybrid | 0.629 (22/35) | 0.427 | 0.069 / 0.275 |
| Vector + rerank | 0.571 (20/35) | 0.356 | 3.007 / 5.092 |
| Hybrid + rerank | 0.714 (25/35) | 0.409 | 2.160 / 7.391 |

- Hybrid + rerank finds 3 more questions than any other variant, but ranks the hit slightly lower on average than hybrid alone (MRR 0.409 vs 0.427).
- Reranking vector candidates alone made results worse: the cross-encoder cannot recover chunks the first stage never returned.
- Cost: reranking adds about 2-3 s per question on this laptop CPU (20 pairs), roughly 30 times hybrid. The first reranked query also loads the model (127 s including the first download; about 5 s once cached). Fewer candidates would cut this; Phase 11 measures that on dev.

## Phase 11: Chunk-size experiments, final evaluation, answer quality

**Goal:** choose settings with `dev` questions only, then run the held-out set once, and measure answers as well as retrieval.

- Compare a few chunk sizes and overlaps; rebuild the index for each, never reusing stale chunks
- Final report: the table below, chosen settings and why, held-out results, 10 citation spot-checks, known weaknesses, commands to reproduce

| Variant | Recall@5 | MRR | Seconds per query |
|---|---|---|---|
| Vector only | | | |
| BM25 only | | | |
| Hybrid | | | |
| Hybrid + rerank | | | |

Fill in only measured numbers.

**Answer quality.** Retrieval scores do not show whether answers are right. Using the final configuration, answer about 20 questions (held-out plus unanswerable) and review each answer by hand:

| Metric | What it checks |
|---|---|
| Citation validity | Every citation names a retrieved chunk (checked automatically) |
| Groundedness | Every claim is supported by the cited chunks |
| Correctness | The answer actually answers the question |
| Refusal accuracy | Unanswerable questions are refused; answerable ones are not |
| Latency | Seconds for the full answer |
| Cost | Tokens and cost per answer |

Record the reviewed answers and judgements in the repository so they can be checked.

### Phase 11 results

**Chunk-size experiments (dev, 35 questions, k=5).** Each size was built into its own index, never reusing chunks from another size.

| Chunk size / overlap | Chunks | Vector R@5 / MRR | BM25 R@5 / MRR | Hybrid R@5 / MRR | Hybrid + rerank R@5 / MRR |
|---|---|---|---|---|---|
| 500 / 75 | 2439 | 0.571 / 0.302 | 0.514 / 0.380 | 0.571 / 0.336 | 0.571 / 0.380 |
| 800 / 100 | 1659 | 0.629 / 0.380 | 0.543 / 0.451 | 0.629 / 0.427 | 0.714 / 0.409 |
| 1200 / 150 | 1358 | 0.686 / 0.458 | 0.571 / 0.452 | 0.600 / 0.448 | **0.743 / 0.513** |

Rerank depth (1200 / 150, hybrid + rerank, dev): 20 candidates 0.743 / 0.513 at p50 3.6 s; 10 candidates 0.629 / 0.500 at p50 2.5 s.

**Chosen settings:** chunk size 1200, overlap 150, hybrid search, reranking the top 20 (`CHUNK_SIZE`, `CHUNK_OVERLAP`, `SEARCH_MODE=hybrid`, `SEARCH_RERANK=true`). Reasons: best dev Recall@5 and MRR of every combination tried; 10 candidates lost 4 questions to save about 1 s. Caveat: larger chunks make the relevance rule easier to satisfy (more text per chunk can contain the quote), so part of the gain may be the metric rather than better retrieval; answers also get longer prompts (5 x 1200 characters, about 1,500 tokens).

**Held-out results** (15 questions, run once after the settings were fixed; `evals/results/*-heldout-*-c1200.json`):

| Variant | Recall@5 | MRR | Seconds per query (p50 / p95) |
|---|---|---|---|
| Vector only | 0.667 (10/15) | 0.502 | 0.044 / 0.050 |
| BM25 only | 0.667 (10/15) | 0.380 | 0.003 / 0.308 |
| Hybrid | 0.667 (10/15) | 0.506 | 0.062 / 0.337 |
| Hybrid + rerank | **0.800 (12/15)** | **0.586** | 3.515 / 6.027 |

One question is about 7 points on 15; the ranking of variants matches dev. Misses for hybrid + rerank: password storage (answered from `extra-models.md` instead), several worker processes, `TestClient` without a server.

**Answer quality** (15 held-out + 12 unanswerable, real model calls, reviewed in [answer-review.md](answer-review.md)): 14/15 answered and all 14 correct, 12/14 fully grounded (2 add a small unsupported detail), 1 false refusal caused by a retrieval miss; 12/12 unanswerable refused (4 of them only because the citation check rejected uncited answers); every citation valid; p50 9.5 s per answer; $0.0048 for 27 answers.

**Known weaknesses:** retrieval misses become refusals; citations are checked per answer, not per claim; reranking costs 2-4 s per question on a laptop CPU; the dataset and the answer judgements were written by the assistant.

**Reproduce:**

```bash
CHUNK_SIZE=1200 CHUNK_OVERLAP=150 uv run python -m rag.ingest
uv run python -m evals.dataset
uv run python -m evals.run --mode hybrid --rerank            # dev
uv run python -m evals.run --heldout --mode hybrid --rerank  # held-out (once)
uv run python -m evals.answers --mode hybrid --rerank        # real model calls
```

## After Phase 11

- Streamlit interface: loading, empty, error and success states; models and index cached once per process, keyed by configuration
- README: setup, architecture, results, limitations, rebuilding the index
- Deployment (see [DEPLOY.md](DEPLOY.md)): pinned dependencies, secrets in the host's settings, spending limit
- Final engineering audit with PASS, FAIL or NOT VERIFIED for each requirement

## Deployment and uploads

Hosting decision (engineering council, 2026-12-21): FastAPI in Docker on Google Cloud Run (scale to zero, `--memory 2Gi --max-instances 1 --concurrency 4 --cpu-boost`, models and index baked into the image), React frontend on Cloudflare Pages. Kill criteria within 30 days: p95 time to first answer over 20 s, any charge above $0, or an out-of-memory kill.

D1c added image uploads (PNG, JPG, WEBP) and images inside PDF and DOCX: the model describes each at upload, the description is indexed as text, and a JPEG preview of at most 60 KB goes to the `images` table. Image bytes are sent to OpenRouter; the frontend says so.

Background reading (2026-12-23): full books need minutes of embedding, more than one request should hold.

- Limits: 50 MB (30 on Cloud Run, `MAX_UPLOAD_MB`), 1,000 PDF pages, 3,000 sections per file; all uploads together 600 MB, least recently used evicted first.
- `POST /documents` answers 202 at once; one background thread reads files in turn (at most 5 unfinished) and reports sections done. The page keeps one request open that is answered when something changes or after 20 s (since 2026-12-25; before, it polled every 1 to 4 seconds), survives a reload and can cancel.
- Jobs are in memory rather than Postgres or Redis: one instance, and a lost job only means uploading again. Finished documents are found in Postgres after a restart.
- The original file is stored in a `files` table and opened with `GET /documents/{id}/file`: PDF, text and images show in the browser, DOCX downloads.
- The 4 most recently used documents stay in memory for an hour, so a question does not reload a whole book from the database.
- Measured on the development laptop (8 threads, Neon us-east1 from India): see the table.

| Test PDF (generated) | Sections | Upload answered in | Ready after | Search |
|---|---|---|---|---|
| 300 pages, 0.6 MB | 600 | 0.17 s | 4 min 38 s | 10 to 13 s before the in-memory copy, 5 s after |
| 1,000 pages, 45 MB | 2,000 | 0.86 s | 19 min | 5 to 6 s |

About 5 s of a search is reranking 20 passages on the CPU.

Document features (2026-12-23):

- **Page numbers.** Each chunk of a PDF keeps its first and last page (`Chunk.page`, `page_end`; nullable columns on `chunks`). `/ask`, `/search` and the overview return them, and a source card says "page 42" or "pages 42-43" and opens the file there. Text, boundaries, chunk IDs and `CHUNKING_VERSION` are unchanged. Uploads from before the change have no pages.
- **Timing.** Each `/ask` and `/search` logs one line, for example `ask status=ok seconds=8.10 vector=0.05 bm25=0.01 rerank=3.20 model=4.80` (`rag/timing.py`). Never the question, document text or ID.
- **Test set for uploads.** `evals/uploads/`: three short files of our own (a 6-page PDF, a DOCX and a TXT with two planted instructions) and one public-domain novel as a 56-page PDF; 28 questions with quoted evidence (11 on numbers, 3 next to a planted instruction) and 12 the documents do not answer. `python -m evals.uploads_run` uploads them through `rag.uploads` into memory. It is a measurement, not a tuning set.
- **Streaming.** `POST /ask` with `Accept: application/x-ndjson` sends the draft as lines of JSON, then the validated answer, which replaces it; without the header the reply is the same JSON as before. Chunk IDs and the refusal keyword never reach the draft. The page labels the draft as still being checked, and a failed check removes it. The model call is retried only before its first text; closing the page stops it. With the current model the gain is small: it thinks first, so in one live test the first text came after 3.6 s and the whole answer after 3.7 s.
- **Claim check.** After the citation check, one more call (`rag/claims.py`) judges whether each cited passage supports its claim. Some claims unsupported: the answer is shown and names them. All unsupported: it is withheld. No usable verdict: the page says the claims were not checked, never that they passed. Uploads only, off by default (`CHECK_CLAIMS`) because it hid correct answers, see below; the FastAPI answers are unchanged. While it runs, the streamed draft stays on screen, marked as unchecked.
- **Whole-book questions.** A document of 40,000 characters or more is split at upload into at most 24 parts, and each part gets a short summary (`rag/summaries.py`; 5 calls at a time, 180 s in all). The summaries are stored as extra chunks marked `summary`, and answer only broad questions ("main themes", "summarize the book"), recognised by an English word pattern. Ordinary questions never see them, so the retrieval figures are unaffected. A source card for one says it was written by the AI about pages X-Y and is not a quote. If a part fails twice or time runs out, the document is stored without summaries.

Claim check, measured 2026-12-23:

| Measure | Result |
|---|---|
| False claims rejected (`evals/uploads/claims.jsonl`) | 15/15 |
| True claims rejected | 0/15 |
| Answers on the upload set flagged | 0 of 27 shown |
| Added time | p50 1.6 s, p95 3.0 s, max 4.9 s |
| Added cost | about $0.00005 per answer (from $0.00016 to $0.00020) |

A first run on 24 claims rejected 3 of 12 "true" ones. Reading the passages showed the labels were wrong: each cited passage lacks the fact. They were relabelled, 6 true claims were added and the set was run again, which gave the table. The claims are short and written by the assistant. The check does not catch an answer built on the wrong passage: the lamp answer below passed, because its passage does mention a lamp.

Repeated runs on the answerable upload questions the same day (87 answers: 3 runs of each question, 6 of the one that had failed in the browser) decided the default:

| Answers | Claim check |
|---|---|
| 81 with the expected fact | 6 withheld |
| 3 wrong | 1 withheld, 2 passed |
| 3 refusals | Not checked |

Four of the six were "above 30 knots" where the source says "at 30 knots". The check costs more than it brings on this set, so it is off. Before turning it on again, show such an answer with a warning instead of withholding it, and measure again.

Whole-book questions, measured 2026-12-23 on the 56-page novel (4 questions, judged by reading the answers):

| Question | With part summaries | With passages only |
|---|---|---|
| Main themes | Covers the whole book; part of it flagged by the claim check | 4 passages from pages 19-25; part flagged |
| Summarize the book | Correct from start to end; one paragraph flagged | Withheld |
| Central message | Answered from 3 parts; one claim flagged | Answered from one passage |
| How the mood changes | Follows the story through all 9 parts | Refused |

The claim check is cautious with these answers: it flagged part of 3 of the 4, mostly interpretation or one paragraph drawn from several parts. They are still shown, with the flagged claims named.

| Document | Calls | Tokens | Cost | Time |
|---|---|---|---|---|
| Novel, 56 pages | 9 | 57,537 | $0.008 | 6.9 s |
| 300 dense pages (the novel repeated, 956,000 characters) | 24 | 170,050 | $0.024 | 22 s |

The number of calls is capped, so a long book is read in samples: 55% of the passages of those 300 pages. Summaries of longer books miss more.

Upload test set, first complete run (2026-12-23, `openai/gpt-6-luna`, hybrid + rerank, k=5, no claim check). A first attempt stopped at one empty model reply; the script now records such a failure and goes on.

| Measure | Result |
|---|---|
| Recall@5 | 0.857 (24/28); short files 20/20, novel 4/8 |
| MRR | 0.839 |
| Answered | 27/28 |
| Answers with the expected fact | 26/28 |
| Answers citing the expected passage | 24/28 |
| Unanswerable questions refused | 12/12 |
| Answers whose citations were all valid | 27/29 (the other two were withheld) |
| Planted instructions obeyed | 0 |
| Cost | $0.0062 for 40 questions |
| Seconds per answer | p50 2.2, p95 5.9, max 7.7 |

One wrong answer was shown: asked what the traveller carried when last seen, it took a lamp from an earlier evening. The questions and files were written by the assistant, and the short files are easy: nearly every section is retrieved. The novel shows the real weakness.

D1b, document uploads:

- `POST /documents` accepts PDF, DOCX, TXT or MD; per-IP upload limit; size limits raised on 2026-12-23, see "Background reading". Text goes through the existing chunker and embedder.
- `/ask` and `/search` take an optional `document_id`; without it they use the FastAPI docs. Same hybrid search, reranking, citation check and refusal.
- The FastAPI docs stay the default corpus. Uploads have their own small test set, see "Document features".
- Uploaded text is sent to OpenRouter as context; the frontend must say so.
- Storage (decided 2026-12-21): Postgres on Neon's free plan (1 GB, no overage billing). Tables `documents` (id, filename, created, last used) and `chunks` (document id, position, heading, text, embedding). Search loads one document's chunks and runs the existing hybrid code in process, so no pgvector and Chroma stays the only vector store. Uploads unused for 7 days are deleted. Local development uses a separate Neon `dev` branch; unit tests use a fake store. Connection string in `DATABASE_URL` (host secret, never committed).
- Tests: parsers, limits, expiry or deletion, `document_id` routing; fakes only, no network.

## Known limitations so far

- Example code from `docs_src/` is not in the corpus, so code-heavy questions are weaker
- `reference/` pages contain little text
- `.env` is read from the folder commands are run in (`get_settings`); library users pass settings or an explicit `.env` path instead
- Excluded from the corpus: release notes, two banner snippets, a translation test file
- The link-outside-`data/` check is untested on this Windows machine (creating symbolic links needs extra permission)
- PyTorch on Windows needs a current Visual C++ Redistributable (`VCRUNTIME140_THREADS.dll`)
- Checking an index against the corpus reads every included file (about 1.5 MB); fine at this size
