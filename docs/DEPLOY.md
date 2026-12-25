# Deployment status and handover

This is the single place to pick up the deployment work. **Update it after every completed step.** No secrets belong here: keys and connection strings stay in `.env` (git-ignored) or in host secret settings.

Last updated: 2026-12-23

## Your to-do list (user)

Checked 2026-12-23 with `gcloud` and a check that `DATABASE_URL` exists in `.env` (its value was never printed).

| # | Task | Status | Unblocks |
|---|---|---|---|
| 1 | Neon: create project `rag-demo` (AWS US East), branch `dev`, put `DATABASE_URL=...` in `rag-system/.env`, say "neon done" | **Done** 2026-12-23 (linked with `neon init --no-config`; connection tested) | D1b uploads |
| 2 | Google: wait for the account verification email; answer quickly if Google asks for documents | **Waiting** (all 3 billing accounts `open: False`) | Billing |
| 3 | Google: once verified, Billing → Account management → link `rag-demo-518606` to "My Billing Account 1"; say "check" | Blocked by 2 (`billingEnabled: False`) | APIs, D3 |
| 4 | Google: create the ₹100 budget alert (50/90/100%), if not done yet | Unknown (I can't see budgets until billing is active); `scripts/gcp-setup.sh` creates it if missing | Cost safety |
| 5 | Rotate both OpenRouter keys (pasted in chat): create a new key at openrouter.ai, replace it in `.env`, delete the old ones | To do | Security |
| 6 | Cloudflare: create a free account (no card needed) | **Done** 2026-12-23, email verified | Frontend deploy |
| 7 | Skim `evals/questions.jsonl` and `docs/answer-review.md` (marked NOT VERIFIED in the audit) | To do (optional) | Audit sign-off |
| 8 | Once billing is active: run `bash scripts/gcp-setup.sh`, add the `OPENROUTER_API_KEY` secret value and run the `gh variable set` commands it prints (runbook steps 1 to 3) | Blocked by 3 | D3 deploy |
| 9 | After the first deploy: connect the repo to Cloudflare Pages (see "Cloudflare Pages" below) | Blocked by 8 and the Cloud Run URL | Frontend deploy |

Done by you: Google Cloud project `rag-demo-518606`, Google Cloud CLI installed, `gcloud auth login`, project set.

## Decisions

| Topic | Decision | Why |
|---|---|---|
| Audience | Portfolio demo for recruiters and hiring managers | Professional, industry-standard stack |
| Backend host | FastAPI in Docker on Google Cloud Run, region `us-east1`, scale to zero | Only free option that fits about 0.9 GB of models; costs $0 when idle |
| Cloud Run flags | `--memory 2Gi --max-instances 1 --concurrency 10 --cpu-boost` | Memory headroom; max-instances caps cost |
| Frontend host | React (Vite + TypeScript) in `web/` on Cloudflare Pages | Free static hosting with a preview build for each pull request |
| Upload storage (D1b) | Postgres on Neon's free plan: `production` branch (Neon's default) for Cloud Run, `dev` branch for local work | Survives Cloud Run restarts; no overage billing |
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
| Neon | Project `rag-demo` (`jolly-leaf-59300060`), org `org-fragrant-hat-95896283`, Postgres 18. Branches: `production` (default, for Cloud Run) and `dev` (`br-lingering-union-bmubic9d`, no expiry, used locally). `neon init` wrote `DATABASE_URL`, `DATABASE_URL_UNPOOLED` and `NEON_BRANCH*` into `.env`; `.neon` (git-ignored) pins the branch. Switch with `neon checkout <branch>` |
| Cloud Run service (planned) | `rag-api` in `us-east1` |
| Container image (planned) | `ghcr.io/imakshug/rag-system-api:<commit>`, public on GitHub (free storage; Artifact Registry's 0.5 GB free tier is too small for the ~1 GB image) |
| Service accounts (planned) | runtime `rag-api-runtime@rag-demo-518606.iam.gserviceaccount.com`, deployer `rag-api-deployer@rag-demo-518606.iam.gserviceaccount.com` |
| Workload Identity (planned) | pool `github`, provider `github-oidc`; only `imakshug/rag-system` on `refs/heads/main` |
| Secret Manager (planned) | `OPENROUTER_API_KEY`, `DATABASE_URL` (values added by you from stdin) |

## Step status

| Step | Status | Evidence |
|---|---|---|
| Hosting decision (council) | Done 2026-12-21 | PLAN.md |
| D1: FastAPI service (`api/`), Dockerfile, image CI | Done | Commits `15245f4`, `d17d438`; Image workflow passed; `/health` answered about 14 s after container start in CI |
| D1 fixes: rate limit on the proxy-added last X-Forwarded-For entry, reranker warm-up at start-up, `/search` limit of 30/min, `Retry-After` header | Done | `15245f4`, `d17d438` |
| D1d: overview on upload and multi-turn chat (`rag/overview.py`, `rag/chat.py`, chat UI) | Done 2026-12-23, `c4930b2`; CI, Web and Image passed | 373 Python tests (4 skipped: 3 Postgres tests need `TEST_DATABASE_URL`, 1 symlink) and 16 web tests pass; one local end-to-end run against Neon `dev` (upload with overview 18 s; answer, follow-up and refusal 8 to 14 s each; test document deleted). Not checked in a browser; not measured on Cloud Run |
| Web page redesigned as a chat (sidebar, drop zone, animations), no FastAPI sample in the UI, "Delete document" removes the stored file | Done 2026-12-23, `c4930b2` | 16 web tests; live upload, question, follow-up and delete through the API. Not reviewed in a browser by Claude |
| Fixes: NUL characters in PDF text; follow-ups could outlast the page's wait (rewrite now has a 30 s timeout, page waits 300 s) | Done 2026-12-23 | 371 Python tests (4 skipped), 16 web tests; PDF case simulated, not reproduced with a real file |
| D1c: image support (`rag/images.py`, `images` table, previews in source cards) | Done 2026-12-23 | 391 Python tests (5 skipped, including 4 Postgres tests that need `TEST_DATABASE_URL`) and 17 web tests pass; one real run against Neon `dev` with a PNG (upload 12.7 s) and a two-page PDF (16.9 s), both cited with preview, then deleted. Not measured on Cloud Run or with 20 images |
| Full books: 50 MB, 1,000 pages and 3,000 sections; background reading with progress (`rag/reading.py`); original file kept and viewable; recent documents cached in memory | Done 2026-12-23 | 404 Python tests (7 skipped; the 6 Postgres ones pass against Neon `dev`) and 21 web tests. See PLAN.md, "Background reading". For Cloud Run see "Before the first deploy: three Cloud Run problems" |
| D2: React frontend (`web/`), Web CI | Done | `e7b4d2a`; Web, Image and CI passed; local end-to-end test with one real answer (11 s, $0.0002) |
| Google Cloud project created | Done | `rag-demo-518606` |
| Google Cloud CLI installed and signed in, project set | Done | `gcloud config list` |
| Billing linked to `rag-demo-518606` | **Blocked** | All billing accounts show `open: False`; account verification under review at Google (can take days) |
| Cloud Run Admin API enabled (the setup script does it) | Blocked by billing | `gcloud services list --enabled` showed neither |
| Neon project, `dev` branch, `DATABASE_URL` in `.env` | Done 2026-12-23 | `neon branches list`; psycopg connected to the `dev` branch (Postgres 18) |
| D1b: document uploads (PDF/DOCX/TXT/MD, Postgres) | Done 2026-12-23 | 350 tests pass; upload, search and delete run against Neon `dev`. Not yet measured on Cloud Run |
| D3 prep: `scripts/gcp-setup.sh`, `.github/workflows/deploy.yml`, `scripts/measure.py`, runbook below | Done 2026-12-23, not run (no cloud changes) | `bash -n`, shellcheck 0.12.0, actionlint 1.7.12, ruff and mypy on the script; measure script tested against a local stub server; gcloud flags checked with `--help` |
| Free-cost changes: image moved to public GHCR (no Artifact Registry), `scripts/dev.ps1` runs everything locally | Done 2026-12-23 | Expected cloud cost $0: Cloud Run free tier, public GHCR, Neon free, Cloudflare Pages free. Only OpenRouter costs money (about $0.0002 per answer) |
| D3: Cloud Run deploy plus measurements (cold start, p50/p95, memory) | Not started; needs billing | Follow "Deploy runbook" |
| Cloudflare Pages deploy of `web/` | Not started; needs the API URL from D3 | Steps in `web/README.md` |
| D4: README with diagram, live link, results | Not started | |

## Next actions

1. **User:** items 1 to 3 of "Your to-do list" above.
2. D1b uploads: done 2026-12-23.
3. **Product direction (2026-12-23):** a general "chat with your documents" assistant. The FastAPI docs remain the evaluated corpus and the API's default without a `document_id`; the web page no longer shows them. D1d and D1c run one after the other, not in parallel: both change `rag/uploads.py` and the web UI.
   - **D1d: done 2026-12-23 (`c4930b2`).**
     - Upload returns an overview (what the document is, topics, summary, 3 to 4 suggested questions), cited against a sample of up to 10 passages and stored in `documents.overview`. It is `null` when there is no key, the call fails or the citations don't check out.
     - `POST /ask` accepts `history`: at most 4 turns of `{question, answer}` (1,000 and 2,000 characters). A follow-up is rewritten to a standalone question before search, which costs one extra model call.
     - Uploaded documents get their own prompt and refusal wording; the FastAPI prompt is unchanged, so the evaluation numbers still apply.
     - The column is added by `ALTER TABLE ... ADD COLUMN IF NOT EXISTS` on first database use, so `production` needs no manual migration.
4. **D1c image support: done 2026-12-23.**
   - Images inside PDF/DOCX, plus PNG/JPG/WEBP uploads, are each described once at upload by the model through `rag/llm.py` (`rag/images.py`). The description is a chunk tagged "page N, image M" ("image M" for DOCX and image files).
   - Previews (JPEG, at most 60 KB) are in a new `images` table, served by `GET /documents/{id}/images/{n}` and shown in the source card. The table and the `chunks.image` column are added on first database use, so `production` needs no manual migration.
   - Limits: 20 images per document, tiny images skipped, duplicates described once, 25 megapixels. Image calls: 5 in parallel, 20 s each, 60 s in total.
5. Docs (`docs/architecture.html`, `CLAUDE.md`, `README.md`): updated 2026-12-23. `CLAUDE.md` is git-ignored, so it stays local. Launch gaps are tracked in [CHECKLIST.md](CHECKLIST.md).
6. **Once billing is active:** follow "Deploy runbook" below (setup script, secrets, repo variables, Deploy workflow, measurements).
7. Deploy `web/` to Cloudflare Pages after the Cloud Run URL exists (see "Cloudflare Pages"), then add the Pages URL to `ALLOWED_ORIGINS` and redeploy.
8. D4: README update (live link, measurements).

## Run locally (free)

`.\scripts\dev.ps1` from `rag-system/` opens two windows: the API on http://localhost:8080 and the web page on http://localhost:5173 (opened in the browser). It uses `.env` as usual: OpenRouter key, Neon `dev` branch. The page shows a warm-up state for about 1 to 2 minutes while the models load. Stop it by closing both windows. A temporary public link to this local setup (e.g. for an interview) is possible with Cloudflare Tunnel; not set up.

## Deploy runbook (once billing is active)

Prepared files: `scripts/gcp-setup.sh` (one-time, idempotent Google Cloud setup), `.github/workflows/deploy.yml` (manual "Deploy" workflow), `scripts/measure.py` (latency measurements). Nothing has been run against Google Cloud yet.

What the setup script creates, and why:

| Resource | Permissions | Why |
|---|---|---|
| APIs: run, secretmanager, iam, iamcredentials, sts, cloudresourcemanager, billingbudgets | | Cloud Run, secrets, service accounts, keyless GitHub sign-in, project IAM, budget. Images live on GHCR, so no Artifact Registry |
| Runtime account `rag-api-runtime` | `secretmanager.secretAccessor` on the two secrets only | The service reads its secrets and nothing else |
| Deployer account `rag-api-deployer` | `run.admin` on the project; `iam.serviceAccountUser` on the runtime account only | Deploy and set public access (`run.developer` can't set the service's IAM policy, which `--allow-unauthenticated` needs); run revisions as the runtime account |
| Workload Identity pool `github`, OIDC provider `github-oidc` | `iam.workloadIdentityUser` on the deployer for this repo | GitHub Actions signs in without JSON keys; the provider condition accepts only `imakshug/rag-system` on `refs/heads/main` |
| Secrets `OPENROUTER_API_KEY`, `DATABASE_URL` | | Created empty; you add the values |
| Budget `rag-demo-budget` (₹100, 50/90/100%) | | Only if no budget with that name exists |

Repo variables the Deploy workflow reads (`gh variable set`, none secret): `GCP_PROJECT_ID`, `GCP_REGION`, `GCP_WIF_PROVIDER`, `GCP_DEPLOYER_SA`, `GCP_RUNTIME_SA`, `CLOUD_RUN_SERVICE`, `OPENROUTER_MODEL`, `ALLOWED_ORIGINS` (comma-separated; empty allows no browser origin), `USE_DATABASE_URL` (`true` only after the `DATABASE_URL` secret has a version; a secret with no version fails the deploy), optional `CLOUD_RUN_CPU` (default `1`) and `DEPLOY_ON_PUSH` (`true` also deploys every push to main; default off).

Deploy settings: `--memory 2Gi --cpu 1 --cpu-boost --cpu-throttling --min-instances 0 --max-instances 1 --concurrency 10 --timeout 300`, `MAX_UPLOAD_MB=30`, public, HTTP startup probe on `/health` every 10 s for up to 240 s (start-up measured 14 to 74 s elsewhere). CPU 1 rather than 2: the free tier is 180,000 vCPU-seconds and 360,000 GiB-seconds a month; at 2 GiB memory both run out after 50 instance-hours with 1 vCPU, while 2 vCPU halves that to 25 hours. Reranker latency on 1 vCPU is **not measured**: if `/search` p95 or the time to answer is too slow, set `CLOUD_RUN_CPU=2`, redeploy and measure again.

Steps:

1. **User:** confirm billing is linked: `gcloud billing projects describe rag-demo-518606` shows `billingEnabled: true`.
2. **User:** in Git Bash, from `rag-system/`: `bash scripts/gcp-setup.sh`. Re-running it is safe.
3. **User:** add the OpenRouter key (rotated first, to-do item 5) with the `read -rs v && printf ...` line the script prints, so the value never appears in history or arguments. Add `DATABASE_URL` (Neon `production` branch; get it with `neon connection-string production` in your own terminal, never in chat) only once uploads ship. Then run the printed `gh variable set` commands.
4. **User or Claude:** start the deploy: `gh workflow run deploy.yml --ref main`, then `gh run watch`. The job builds the image, pushes it to GHCR, deploys, checks `/health` and writes the URL to the job summary. **The first run fails at the deploy step** because a new GitHub package starts private: make `rag-system-api` public once (GitHub > Packages > rag-system-api > Package settings > Change visibility), then re-run.
5. **Claude:** verify:
   - `gcloud run services describe rag-api --region us-east1 --format="value(status.url)"`
   - `curl -s <URL>/health` returns `{"status":"ok","max_upload_mb":30}`
   - `gcloud run services logs read rag-api --region us-east1 --limit 50` shows no out-of-memory or start-up errors
6. **Claude:** after 15+ minutes with no traffic: `python scripts/measure.py <URL>` (add `--ask` for one paid `/ask` call). Paste the table into "Measurements" below and into PLAN.md. Check memory in Cloud Run > Metrics (container memory utilisation).
7. **User:** Cloudflare Pages (below), then set `ALLOWED_ORIGINS` to the Pages URL and run step 4 again.
8. **Both:** check billing reports after a few days: any charge above $0 is a kill criterion.

Rollback:

- Previous revision: `gcloud run revisions list --service rag-api --region us-east1`, then `gcloud run services update-traffic rag-api --region us-east1 --to-revisions <REVISION>=100`. Every image stays on GHCR, tagged by commit, so any earlier revision can be restored.
- Take it offline: `gcloud run services delete rag-api --region us-east1` (no cost when deleted).

Database restore (tested 2026-12-24 on a temporary branch):

- Neon's free plan keeps **6 hours** of history. Data lost earlier than that cannot be recovered; there is no other backup.
- Check first: `neon branches create --name restore-check --parent <BRANCH>`, then `neon branches restore restore-check "<BRANCH>@<UTC time, e.g. 2026-12-23T18:35:10Z>"`. Look at the data there; the branch itself is unchanged. Creating a branch prints its password, so do not share that output.
- Then restore for real: `neon branches restore <BRANCH> "^self@<UTC time>" --preserve-under-name before-restore`. Everything written after that time is lost from the branch, but kept in `before-restore`. This last command has not been run.
- Delete the branches you no longer need: `neon branches delete <NAME>`.
- For the same 6 hours, a document a user deleted can still be recovered this way.

Measurements: not taken yet.

## Cloudflare Pages

Connect the repo only after the Cloud Run URL exists: `VITE_API_URL` is baked in at build time, so an earlier build would publish a page that can't reach any API.

1. Cloudflare dashboard > Workers & Pages > Create > Pages > Connect to Git, choose `imakshug/rag-system`.
2. Build settings: framework preset none or Vite, root directory `web`, build command `npm run build`, output directory `dist`.
3. Environment variable (Production and Preview): `VITE_API_URL` = the Cloud Run URL, no trailing slash. For Production also `VITE_SITE_URL` = the page's own address (`https://<project>.pages.dev` or the custom domain), for the sitemap and link previews. No keys here.
4. Deploy, and note the `https://<project>.pages.dev` URL.
5. `gh variable set ALLOWED_ORIGINS --body "https://<project>.pages.dev"` (comma-separate any extra origin, such as a custom domain), then redeploy the API: `gh workflow run deploy.yml --ref main`.
6. Open the Pages URL; the first visit after idle waits for the cold start. Changing `VITE_API_URL` later needs a Pages rebuild.

No Pages workflow: Cloudflare's Git integration builds every push and gives each pull request a preview. More detail in `web/README.md`.

## Before the first deploy: three Cloud Run problems

Chosen and built 2026-12-25: option A for each problem. **Still open:** run the Memory workflow, then pick 2 or 4 GiB. Prices are for `us-east1`, read from Google's pages that day ([pricing](https://cloud.google.com/run/pricing), [limits](https://docs.cloud.google.com/run/quotas), [billing settings](https://docs.cloud.google.com/run/docs/configuring/billing-settings), [memory](https://docs.cloud.google.com/run/docs/configuring/services/memory-limits)); check them again before deploying.

### 1. Reading stops once the upload is answered

With request-based billing (`--cpu-throttling`) the container has CPU only while a request is open. `POST /documents` answers at once, so the background reading would stall. At 0.75 s per section on one CPU, a 300-page book needs about 7 minutes and a 1,000-page one about 25.

| Option | Work | Cost | Catch |
|---|---|---|---|
| **A. Hold the progress request open (built)** | Small: `GET /documents/{id}?seen=<version>` answers when progress changes or after 20 s, and the page asks again at once, without a timer, because browsers slow the timers of hidden tabs | $0 within the free tier | Reading pauses if the page is closed, and is lost if Cloud Run stops the container meanwhile |
| B. Instance-based billing | One flag | Free for about 62 hours of container life a month at 2 GiB, 31 at 4 GiB; idle time after each visit (up to 15 minutes) counts. If bots kept it awake all month: about $53 to $63 | Can leave $0; a closed page still gets at most about 15 minutes |
| C. Cloud Tasks doing the reading in a request | Large: a queue, a protected endpoint, and the file stored before it is read | $0 (first million operations a month free) | A task may run 30 minutes at most, so the longest books are close to the limit |

A held request uses one of the `--concurrency` places, so that went from 4 to 10. The page now says to keep it open while a document is read; a reload carries on.

### 2. Files over 32 MiB are refused

Cloud Run refuses larger HTTP/1 requests, and uvicorn speaks only HTTP/1. The app allows 50 MB.

| Option | Work | Cost | Catch |
|---|---|---|---|
| **A. Limit of 30 MB on the public site (built)** | Small: `MAX_UPLOAD_MB`, which the page reads from `/health` | $0 | Large scanned books are refused, with a clear message |
| B. Send the file in pieces | Medium: new endpoints, and unfinished uploads to limit and clean up | $0 | More to go wrong on a slow phone; opening a file over 32 MiB needs a streamed response |
| C. HTTP/2 with another server (Hypercorn) | Medium: replaces uvicorn and the access-log filter that hides document IDs | $0 | Not verified: its documentation describes HTTP/2 without TLS only through an upgrade request, which may not be what Cloud Run sends |
| D. Upload straight to Cloud Storage | Large: signed links, cross-origin rules, clean-up | Not checked | One more place where user files are kept |

50 MB stays the limit when running locally. B is the next step if visitors really hit the limit.

### 3. Memory is close to the limit

The local peak was about 1.8 GB of a planned 2 GiB, measured on Windows. A container over its limit is killed. Files written to disk also count as memory on Cloud Run, so an upload can count twice.

| Option | Work | Cost | Catch |
|---|---|---|---|
| **A. Measure first (first run 2026-12-25)** | Small: `gh workflow run memory.yml` runs the image with 2 GB and 1 CPU, reads a PDF of 1,000 pages and 28 MB with 20 very large images while 3 more wait and a search runs every 30 s, and writes the peak to the run summary | $0 | Close to Cloud Run, not identical |
| **B. 4 GiB if the peak is over 1.5 GiB** | One flag; 4 GiB is the most one CPU allows | Free hours drop from 50 to 25 a month; after that about $0.12 an hour instead of $0.10 | Less room in the free tier |
| C. Turn the reranker off | One setting | $0 | Worse search order; the fallback already named in the kill criteria |

### Order

1. Done 2026-12-25: upload limit setting, held progress requests, concurrency 10, Memory workflow.
2. Memory workflow, first run ([51802222486](https://github.com/imakshug/rag-system/actions/runs/51802222486), 2 GB, 1 CPU): a full book of 1,000 pages and 2,986 sections was read in 11.4 minutes and the container was not killed. Peak 1,091 MiB, **without** the model and library files, which the script missed. Second run ([51805308269](https://github.com/imakshug/rag-system/actions/runs/51805308269)), with 25-megapixel images: read in 8.8 minutes, not killed, but the script failed to take any memory reading. Run it once more with the corrected script, then pick 2 or 4 GiB. It has no model key, so summaries and image descriptions are not in the measurement.
3. After billing: deploy, read a 300-page book on the real site, then check progress, memory and the bill.

With request-based billing and 4 GiB, 25 free hours cover about 200 books of 300 pages a month, questions and cold starts not counted. The free tier is shared by every project on the same billing account.

## Before going public: Cloud Run request logs

The API keeps questions and document IDs out of its own access log, but Cloud Run writes a separate request log with full URLs, and an ID is all it takes to open a document. Exclude that log (not run yet, needs the project's logging admin role):

```bash
gcloud logging sinks update _Default --project "$PROJECT_ID" --add-exclusion='name=private-urls,filter=resource.type="cloud_run_revision" AND log_id("run.googleapis.com/requests")'
```

Afterwards, check in Logs Explorer that a new `/search` request does not appear.

## Known limitations and open items

- Reading jobs are held in memory: a restart loses the ones in progress and the page asks for the file again. Finished documents are in Postgres.
- Uploads together are capped at 600 MB of Neon's 1 GB; a few large books evict the least recently used ones before 7 days.

- The API's rate limits are held in memory per instance. That's fine at `max-instances=1`; they'd need a shared store before scaling out.
- Start-up loads the models and warms the reranker: 73.8 s locally, about 14 s in GitHub CI. The Cloud Run cold start is not measured yet.
- Local private memory is about 1.38 GB at rest and peaked at about 1.8 GB, close to the 2 GiB limit; see "three Cloud Run problems".
- The corpus fingerprint is computed twice at start-up (0.33 s); left as is.
- Include markers (`{* ... *}`) stay in the stored chunks; the frontend shows `[code example not included]` instead.
- `chunks` gets three columns by `ADD COLUMN IF NOT EXISTS` on first database use: `page`, `page_end` (nullable) and `summary` (default false). No manual migration.
- Rolling back past the page-number change: the older code does not know `summary`, so it treats part summaries as ordinary passages, and it cannot read the overview of a PDF uploaded since. Delete those uploads or let them expire.
- Uploading a long document makes up to 24 more model calls ($0.024 for 300 dense pages), and `CHECK_CLAIMS=true` (off by default) adds one to each answer about an upload.
- Answer quality on uploads is measured on a small set only (PLAN.md, "Document features"); overviews and follow-up rewrites are not measured.
- Two OpenRouter keys were pasted in chat; rotate both.

## Working rules (from CLAUDE.md and user instructions)

- Commit or push only when the user asks, every time. No AI attribution in commits.
- Plan first if a change touches more than 3 files. Never commit `.env` or other secrets.
- Large build steps run in a separate agent when the user asks ("in a different agent").
