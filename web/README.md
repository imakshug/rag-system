# Web frontend

React + TypeScript (Vite) page for the API in `api/main.py`: ask a question and get an answer with cited sources, or search the passages only. No UI framework; styles are plain CSS with design tokens in `src/index.css`.

## Run locally

```powershell
# terminal 1, from the repo root: start the API and allow the dev origin
$env:ALLOWED_ORIGINS='http://localhost:5173'; uv run uvicorn api.main:create_app --factory --port 8080

# terminal 2
cd web
copy .env.example .env.local   # VITE_API_URL=http://localhost:8080
npm install
npm run dev                    # http://localhost:5173
```

The page polls `/health` and shows a warm-up state until the API answers, so it is fine to open it before the API has started.

## Checks

```powershell
npm run lint
npm run typecheck
npm test -- --run
npm run build
```

CI runs the same steps (`.github/workflows/web.yml`) when `web/**` changes.

## Deploy to Cloudflare Pages

1. Create a Pages project connected to this repository, with:
   - Root directory: `web`
   - Build command: `npm run build`
   - Build output directory: `dist`
2. In the project's environment variables, set `VITE_API_URL` to the public API URL (for example the Cloud Run service URL, without a trailing slash). Vite inlines it at build time, so redeploy after changing it. Never put API keys here. Set `VITE_SITE_URL` to the page's own public address: it adds the sitemap, the canonical link and the link-preview image, and is left out when unset. Unknown addresses get `404.html`.
3. Add the Pages URL (for example `https://<project>.pages.dev`, plus any custom domain) to the API's `ALLOWED_ORIGINS` environment variable, comma-separated, and redeploy the API. Without it the browser blocks every request (CORS) and the page stays in its warm-up state until it reports that the server did not start.

The API scales to zero, so the first visit after an idle period waits 60 to 90 s for a cold start; the page shows progress and queues a question asked meanwhile.
