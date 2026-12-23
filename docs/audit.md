# Final engineering audit

Date: 2026-12-21. Scope: the requirements in `CLAUDE.md` and `docs/PLAN.md` after Phase 11. PASS means implemented and checked by a test or a measurement named here; NOT VERIFIED means not checked; PARTIAL means partly met.

Checks run: `uv run pytest` (281 passed, 1 skipped), `ruff check .`, `ruff format --check .`, `mypy` (35 files), `python -m evals.dataset`, the held-out evaluation, and 27 real answers (`docs/answer-review.md`).

## Definition of done

| Requirement | Status | Evidence |
|---|---|---|
| All phase requirements implemented | PASS | Phases 1-11 in `docs/PLAN.md`; deployment items below |
| Tests pass | PASS | 281 passed; the symbolic-link test is skipped on this Windows machine (runs in Linux CI) |
| Retrieval metadata preserved | PASS | `test_retrieve.py`, `test_hybrid.py`, `test_rerank.py` check source and heading after every stage |
| Citations are valid | PASS | `ask` rejects unknown IDs (`test_answer.py`); 27 real answers, every citation a retrieved chunk |
| Insufficient evidence produces a refusal | PASS | 12/12 unanswerable questions refused; empty retrieval refuses without a model call |
| Secrets are protected | PARTIAL | `.env` git-ignored and never committed; errors and logs omit the key (`test_llm.py`). Both OpenRouter keys were pasted in chat and should be rotated |
| Error handling is explicit | PASS | Typed errors per layer; page shows load, model and query errors (`test_app.py`) |
| Evaluation results are measured | PASS | Dev and held-out tables in `docs/PLAN.md`; results files in `evals/results/` (not committed) |
| README explains architecture, setup, results, limitations | PASS | `README.md`, `docs/architecture.html` |
| Package reusable by Project 2 | PASS | `test_package_reuse.py` installs the wheel elsewhere and searches |

## Other requirements

| Requirement | Status | Evidence / gap |
|---|---|---|
| Held-out set run once, not used for tuning | PASS | Settings fixed on dev, then one held-out run per variant |
| LLM: timeout, at most two retries, no retry on permanent errors | PASS | `test_llm.py` with a fake transport; behaviour against a real provider outage NOT VERIFIED |
| Prompt injection: document text treated as data | PARTIAL | Source fences defused and uncited claims rejected (tests); 35 attacks tried on the real model 2026-12-23, results in `docs/CHECKLIST.md` |
| Per-claim grounding | PARTIAL | Citations are checked per answer; 2 of 14 reviewed answers added a small unsupported detail |
| Models loaded once | PASS | `lru_cache` loaders and `st.cache_resource`; reranker load-once test |
| Bounded inputs and outputs | PASS | Question 1,000 characters, k 1-50, rerank 50 candidates, prompt 30,000 characters, 2,000 output tokens |
| Latency measured | PASS | p50/p95 in every table; answer p50 9.5 s with reranking |
| Memory measured | PARTIAL | Windows working set: 623 MB vector only, 867 MB (peak 951 MB) with BM25 and the reranker. Hosted memory NOT VERIFIED |
| Dataset and answer review checked by a person | NOT VERIFIED | Both written by the assistant |
| Streamlit states: loading, success, empty, error | PASS | `test_app.py` (7 tests) and one real headless run |
| Rate limit and spending cap | PARTIAL | 20 questions per session plus the key's spending limit ($20); no limit across sessions |
| CI green on the latest code | NOT VERIFIED | Commits after `f738990` are not pushed |
| Hosted deployment (memory, start-up, secrets) | NOT VERIFIED | Needs: push, public repo, "Build index" workflow, Streamlit Cloud deploy |

## Risks to act on

1. **Memory on the host.** With reranking the process uses about 0.87-0.95 GB before Streamlit's own overhead. If the host limit is lower, set `SEARCH_RERANK=false` in the app's secrets (about 0.62 GB; held-out Recall@5 drops from 0.800 to 0.667).
2. **Answer latency.** About 10 s per answer on a laptop CPU, mostly reranking and the model; the hosted CPU may be slower.
3. **Keys.** Rotate both OpenRouter keys; give the hosted app its own key with a low spending limit.
