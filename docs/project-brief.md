# Implementation plan: RAG system (weeks 1-2)

## Goal and success measures

Answer questions about a documentation set with citations.

- Recall@5 and MRR are measured for every retrieval variant
- Answers cite their sources, or say the documents do not contain the answer

## Architecture

```
Indexing:  documents -> loader -> chunker -> embedder -> Chroma + BM25 index
Asking:    question -> vector search + BM25 -> merge -> rerank -> top 5 -> model -> cited answer
```

## Folder structure

```
rag-system/
  rag/
    config.py      settings from .env
    llm.py         the only place that calls the model; logs tokens, cost, time
    ingest.py      load, chunk, embed, store
    retrieve.py    vector, BM25, merge, rerank
    answer.py      prompt and citations
  evals/
    questions.jsonl
    run.py
  tests/
  data/
  app.py
  pyproject.toml   lets project 2 install this package
  requirements.txt
  .env.example
  .gitignore
  README.md
```

## Data shapes

| Item | Fields |
|---|---|
| Chunk | `id`, `text`, `source`, `heading`, `position` |
| Search result | `chunk`, `score`, `method` |
| Answer | `text`, `citations`, `found`, `tokens`, `seconds` |
| Test question | `question`, `source`, `evidence`, `split` |

`evidence` is a short exact quote from the source. A retrieved chunk counts as correct if it comes from that source and contains the quote. This keeps the test set valid when chunk size changes.

## Main functions

```
ingest(folder, chunk_size, overlap) -> number of chunks
search(question, k, mode="hybrid", rerank=True) -> list of results
ask(question) -> Answer
```

## Tasks

| # | Task | Check | Hours |
|---|---|---|---|
| 1 | Set up environment, Git, config | Settings load; `.env` is ignored | 1 |
| 2 | Load Markdown and split by heading, then size | Unit test: no text lost, sources kept | 3 |
| 3 | Embed and store in Chroma | Re-running creates no duplicates | 2 |
| 4 | Vector search | 5 hand-checked questions look sensible | 1 |
| 5 | `llm.py` with retries and logging | A test call succeeds | 2 |
| 6 | Cited answers and refusal | An off-topic question is refused | 2 |
| 7 | Write 50 questions: 35 for tuning, 15 held back | File passes a format check | 3 |
| 8 | Evaluation script | Prints recall@5 and MRR | 2 |
| 9 | Add BM25 and merge with reciprocal rank fusion | Scores recorded | 2 |
| 10 | Add reranker | Scores and added time recorded | 1 |
| 11 | Try chunk sizes; run the held-back set once at the end | Results table complete | 1 |

Total: about 20 hours.

## Experiments to report

| Variant | Recall@5 | MRR | Seconds per query |
|---|---|---|---|
| Vector only | | | |
| BM25 only | | | |
| Hybrid | | | |
| Hybrid + rerank | | | |

## Error handling

- No documents indexed: show how to run ingestion
- Model call fails: retry twice with increasing delay, then show a clear message
- Weak retrieval: answer that the documents do not cover it

## Definition of done

- [ ] All tests pass
- [ ] Results table filled with measured numbers
- [ ] Citations spot-checked on 10 answers
- [ ] README explains setup, design, results and limits
