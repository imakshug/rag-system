# syntax=docker/dockerfile:1
# API image for Cloud Run. Both models and the search index are baked in at build
# time, so a cold start reads only local files and makes no network calls.
FROM python:3.12.16-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14

# Same uv as CI, so the lockfile is read the same way.
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# The project itself is not installed: uvicorn and python -m import rag/ and api/
# from the working folder.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project && rm /bin/uv

# data/ is needed at run time too: the index is checked against the documents' fingerprint.
COPY data/ data/
COPY rag/ rag/
COPY api/ api/

# The index and the model cache are written by the app user itself: a chown in a
# later layer would copy them (about 250 MB) into the image a second time.
# Chroma opens its SQLite file read-write, so the index must stay writable.
RUN useradd --system --uid 10001 --no-create-home app \
    && mkdir -p index .cache \
    && chown app index .cache
USER app

# Install the published index matching this code (fails the build if none exists) and
# download both models at their pinned revisions. Then prove the baked files are enough:
# a full search with the network off. One layer, so the search's writes to the index
# do not copy it into a second layer.
RUN python -m rag.index_release download \
    && python -c "from rag.config import get_settings; \
from rag.embedding import load_embedder; from rag.rerank import load_reranker; \
s = get_settings(); \
load_embedder(s.embedding_model, s.embedding_model_revision, s.embedding_batch_size); \
load_reranker(s.reranker_model, s.reranker_model_revision)" \
    && HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -c "from rag.config import get_settings; \
from rag.retrieve import Retriever; \
s = get_settings(); \
r = Retriever.from_settings(s); \
assert r.search('How do I declare a path parameter?', mode=s.search_mode, rerank=s.search_rerank)"

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

EXPOSE 8080
# Cloud Run sets $PORT. One worker: one copy of the models in memory.
CMD ["sh", "-c", "exec uvicorn api.main:create_app --factory --host 0.0.0.0 --port ${PORT:-8080} --workers 1"]
