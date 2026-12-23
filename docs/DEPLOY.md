# Deployment status and handover

This is the single place to pick up the deployment work. **Update it after every completed step.** No secrets belong here: keys and connection strings stay in `.env` (git-ignored) or in host secret settings.

Last updated: 2026-12-23

## Decisions

| Topic | Decision | Why |
|---|---|---|
| Audience | Portfolio demo for recruiters and hiring managers | Professional, industry-standard stack |
| Backend host | FastAPI in Docker on Google Cloud Run, region `us-east1`, scale to zero | Only free option that fits about 0.9 GB of models; costs $0 when idle |
| Cloud Run flags | `--memory 2Gi --max-instances 1 --concurrency 4 --cpu-boost` | Memory headroom; max-instances caps cost |
| Frontend host | React (Vite + TypeScript) in `web/` on Cloudflare Pages | Free static hosting with a preview build for each pull request |
| Upload storage (D1b) | Postgres on Neon's free plan: `main` branch for production, `dev` branch for local work | Survives Cloud Run restarts; no overage billing |
| Upload search | Load one document's chunks from Postgres and run the existing hybrid search in process (no pgvector) | Chroma stays the only vector store |
| Kill criteria (30 days) | p95 time to first answer over 20 s, any charge above $0, or an out-of-memory kill. Then switch to vector-only (`SEARCH_RERANK=false`) or another host. | Set by the council |

Full reasoning: [PLAN.md, Deployment and uploads](PLAN.md#deployment-and-uploads).

## Accounts and identifiers (no secrets)

| Item | Value |
|---|---|
| GitHub repo | `imakshug/rag-system` (public) |
| Google Cloud project ID | `rag-demo-518606` |
| Google Cloud billing account (rupee billing) | `01C2C2-E02003-B7161F` ("My Billing Account 1") |
| Budget alert | ₹100 (about $1) at 50/90/100%; it only sends email, it doesn't cap spending |
| Index release | tag `index-4c420f75dc43a4da`, published by the "Build index" workflow |
| LLM | OpenRouter, model `openai/gpt-6-luna`; key in `.env` only (rotate: it was pasted in chat) |
| Neon | Project `rag-demo` (to be created); `DATABASE_URL` from the `dev` branch goes in `.env` |

## Step status

| Step | Status | Evidence |
|---|---|---|
| Hosting decision (council) | Done 2026-12-21 | PLAN.md |
| D1: FastAPI service (`api/`), Dockerfile, image CI | Done | Commits `15245f4`, `d17d438`; Image workflow passed; `/health` answered about 14 s after container start in CI |
| D1 fixes: rate limit on the proxy-added last X-Forwarded-For entry, reranker warm-up at start-up, `/search` limit of 30/min, `Retry-After` header | Done | `15245f4`, `d17d438` |
| D2: React frontend (`web/`), Web CI | Done | `e7b4d2a`; Web, Image and CI passed; local end-to-end test with one real answer (11 s, $0.0002) |
| Google Cloud project created | Done | `rag-demo-518606` |
| Google Cloud CLI installed and signed in, project set | Done | `gcloud config list` |
| Billing linked to `rag-demo-518606` | **Blocked** | All billing accounts show `open: False`; account verification under review at Google (can take days) |
| Cloud Run Admin API and Artifact Registry API enabled | Blocked by billing | `gcloud services list --enabled` showed neither |
| Neon project, `dev` branch, `DATABASE_URL` in `.env` | **Waiting on user** | `.env` has no `DATABASE_URL` |
| D1b: document uploads (PDF/DOCX/TXT/MD, Postgres) | Not started; needs Neon | Design in PLAN.md |
| D3: Cloud Run deploy plus measurements (cold start, p50/p95, memory) | Not started; needs billing | |
| Cloudflare Pages deploy of `web/` | Not started; needs the API URL from D3 | Steps in `web/README.md` |
| D4: README with diagram, live link, results | Not started | |

## Next actions

1. **User:** wait for Google's verification email. Then in Billing → Account management, check that the account is active and link `rag-demo-518606`. Say "check".
2. **User:** create the Neon project and `dev` branch, and put `DATABASE_URL=...` in `rag-system/.env`. Don't paste it in chat. Say "neon done".
3. **Claude, once Neon is ready:** build D1b, with the plan gate (more than 3 files) already approved: `POST /documents`, an optional `document_id` on `/ask` and `/search`, limits (10 MB, about 300 pages, per IP), deletion after 7 days unused, tests with a fake store. New packages: `psycopg`, `pypdf`, `python-docx`.
4. **Claude, once billing is active:**
   - Enable both APIs.
   - Create the Artifact Registry repo in `us-east1`.
   - Push the image (CI with workload identity, or `gcloud builds`).
   - Deploy with the flags above, with secrets (`OPENROUTER_API_KEY`, `DATABASE_URL`) as Cloud Run secrets and `ALLOWED_ORIGINS` set to the Pages URL.
   - Measure, and record the results here and in PLAN.md.
5. Deploy `web/` to Cloudflare Pages with `VITE_API_URL` set to the Cloud Run URL. Add the Pages URL to `ALLOWED_ORIGINS`.
6. D4: README update.

## Known limitations and open items

- The API's rate limits are held in memory per instance. That's fine at `max-instances=1`; they'd need a shared store before scaling out.
- Start-up loads the models and warms the reranker: 73.8 s locally, about 14 s in GitHub CI. The Cloud Run cold start is not measured yet.
- Local private memory is about 1.38 GB, close to the 2 GiB limit. Measure on Cloud Run.
- The corpus fingerprint is computed twice at start-up (0.33 s); left as is.
- Include markers (`{* ... *}`) stay in the stored chunks; the frontend shows `[code example not included]` instead.
- Answer quality on uploaded documents won't be measured (only the FastAPI docs are evaluated).
- Two OpenRouter keys were pasted in chat; rotate both.

## Working rules (from CLAUDE.md and user instructions)

- Commit or push only when the user asks, every time. No AI attribution in commits.
- Plan first if a change touches more than 3 files. Never commit `.env` or other secrets.
- Large build steps run in a separate agent when the user asks ("in a different agent").
