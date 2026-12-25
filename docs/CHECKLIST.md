# Launch checklist

Checked 2026-12-23 against the working tree. "Claude" means it can be done in code; "You" needs your account or decision.

## Yours

| Item | State |
|---|---|
| Rotate any keys that leaked | **Open.** Both OpenRouter keys were pasted in chat |
| Spend caps and billing alerts | Set a limit on the OpenRouter key. The Google budget is in `scripts/gcp-setup.sh`, not run yet (billing pending) |
| Test on multiple devices and slow networks | Open. Needs a real phone; browser throttling covers slow networks |
| Custom domain and SSL | Optional. Cloud Run and Pages URLs already have SSL |
| Privacy policy and terms | Open. Your decision on wording; Claude can draft |

## Done

| Item | Evidence |
|---|---|
| CI | `ci.yml`, `web.yml`, `image.yml` |
| Unit and regression tests | pytest and Vitest; retrieval evals run by hand |
| Smoke tests | Image workflow and `deploy.yml` call `/health` |
| Keep secrets out of the repo | `.env` ignored, keyless deploy, Secret Manager |
| Rate limiting | Per client on search, ask and upload |
| Model API goes down | Retries, then search-only fallback |
| Token limits and context overflow | Prompt, output, history and chunk caps |
| Rollback plan | `docs/DEPLOY.md` |
| README | Yes |
| Favicon | `web/public/favicon.svg` |
| Loading, empty, error and not-found states | In the UI, plus a crash page and `web/404.html` (seen in Chrome from a local static server; Cloudflare not tried) |
| robots.txt, structured data | Built by `web/site.ts` and in `web/index.html` |
| Web dependency audit | `npm audit`: 0 findings. Runs in `.github/workflows/audit.yml` (passed on GitHub 2026-12-23) |
| Delete user data | "Delete document" removes the original file, its chunks, image previews and the copy in memory |

## Partly

| Item | Gap |
|---|---|
| CD | Workflow written, never run (billing) |
| Python dependency audit | `pip-audit`: advisories on chromadb 1.5.9, orjson 3.13.0, pillow 13.0.0; all are the newest releases, so no fix to install yet. `.github/workflows/audit.yml` accepts these nine advisories, each with a reason, and fails on any other: on dependency changes and every Monday (passed on GitHub 2026-12-23). Chroma runs embedded, not as a server; pillow now decodes uploaded images (limited to PNG, JPEG, WEBP, GIF and BMP, with a pixel cap), so re-check its advisories before going public |
| Evals | FastAPI corpus, and a small upload set (`evals/uploads/`, run by hand); no images in it |
| Prompt injection | Unit tests for fencing; live test of 35 attacks, run by hand with `python -m evals.injection_run`. 2026-12-23, three runs each (105): none reached the user. **Open:** a source forged inside a document still fooled the model in 1 run of 105 (6 before the fix); the citation check withheld that answer. Not covered: attacks tried by a person over several turns, instructions in low-contrast image text, other languages than German |
| Logging | Server logs only. One line per question and search with the seconds each step took. The access log leaves out questions and document IDs. **Open:** Cloud Run's own request log keeps full URLs; exclude it at deploy (`docs/DEPLOY.md`) |
| Accessibility | Audited in Chrome 2026-12-23 (axe-core 4.14.1, keyboard, 320 px, 200% zoom, contrast): no WCAG A or AA rule failed in axe. Its six findings (phone overflow, lost focus, unannounced documents, citation focus, duplicate names, new tabs) were fixed and re-checked in Chrome. **Open:** cancelling a reading document still loses focus. No screen reader was used |
| Performance monitoring | `scripts/measure.py`, run by hand |
| Database backup and restore | Restore tested 2026-12-24 on a temporary Neon branch: a deleted document came back with its text, overview and identical file, and the other 11 documents were unchanged; the restore took 10 s. Steps in `docs/DEPLOY.md`. **Open:** the free plan keeps only 6 hours of history, and there is no other backup |
| Staging | Neon `dev` branch; no staging deployment |
| Caching | Models, and the 4 most recently used documents for an hour, in memory; answers are not cached |

| Sitemap, OG image | Built, but only written when `VITE_SITE_URL` is set; waits for the live address |

## Missing

Alerting, error tracking, uptime monitoring, analytics.

## Queue

Agreed 2026-12-23, in this order. Each step is its own change.

1. Page numbers on PDF sources: done 2026-12-23.
2. 404 page, robots.txt, sitemap, structured data and OG image: done 2026-12-23. Dependency audits in GitHub Actions: done 2026-12-23. Wider prompt-injection test: done 2026-12-23. Accessibility audit and fixes: done 2026-12-24.
3. Test set for uploaded documents: done 2026-12-23. Also done: request timing, streamed answers, a claim check on answers about uploads (off: it hid correct answers), and part summaries for whole-book questions.
4. Restore test on a Neon branch: done 2026-12-24.
5. After the first deploy (blocked by billing): run the deploy workflow, staging, uptime monitoring, alerting, error tracking, performance monitoring, analytics. The monitoring tools need an account, so the choice is yours.

## Not needed here

No accounts, email or cookies: endpoint auth (public demo by design), password reset, email verification, SPF/DKIM/DMARC, cookie consent. Image optimisation (the only images are upload previews, already resized).

## NVIDIA example comparison

[NVIDIA RAG examples](https://docs.nvidia.com/ai-workbench/quickstart/example-rag): hybrid RAG is what this project does (load, split, embed, store; then retrieve, prompt, model, answer). Multimodal is covered by the image phase (D1c): images are described as text at upload. Agentic RAG is out of scope (no agent framework). NIM is NVIDIA-specific. That page says AI Workbench retires on 2027-01-15.
