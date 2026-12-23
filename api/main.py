"""HTTP API: search the FastAPI docs and get grounded answers with citations, as JSON.

    uvicorn api.main:create_app --factory --port 8080

Business logic stays in the `rag` package; this module only exposes it. Without
OpenRouter credentials /ask answers 503 and /search still works.
"""

import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, Protocol

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from rag.answer import Searcher, ask, numbered
from rag.config import ConfigError, Settings, get_settings
from rag.embedding import EmbeddingError
from rag.index_release import ensure_index
from rag.llm import LLM, LLMError, OpenRouterClient
from rag.retrieve import DEFAULT_K, MAX_K, MAX_QUESTION_CHARS, InvalidQueryError, Retriever

ASK_LIMIT = 10  # questions per client per window: protects the shared spending limit
SEARCH_LIMIT = 30  # searches per client per window: each reranks on the single instance's CPU
WINDOW_SECONDS = 60.0


class Index(Searcher, Protocol):
    def close(self) -> None: ...


@dataclass(frozen=True)
class Services:
    retriever: Index
    llm: LLM | None  # None: no credentials, search only


def load_services(settings: Settings) -> Services:
    ensure_index(settings)
    retriever = Retriever.from_settings(settings)
    # Load the reranker and build BM25 now, so the first visitor after a cold start
    # does not wait about 13 s for them.
    retriever.search("warm up", k=1, mode=settings.search_mode, rerank=settings.search_rerank)
    try:
        llm: LLM | None = OpenRouterClient.from_settings(settings)
    except ConfigError:
        llm = None
    return Services(retriever, llm)


class RateLimiter:
    """Sliding window: at most `limit` calls per key in any `window` seconds."""

    # shortcut: per-instance memory, so the limit is per container; fine while Cloud Run
    # runs with max-instances=1. Move to a shared store (e.g. Redis) before scaling out.
    def __init__(
        self, limit: int, window: float, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._limit = limit
        self._window = window
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()  # sync endpoints run in a thread pool

    def allow(self, key: str) -> bool:
        now = self._clock()
        with self._lock:
            # Drop expired keys too, so the table holds only clients seen in the last window.
            for k in [k for k, hits in self._hits.items() if hits[-1] <= now - self._window]:
                del self._hits[k]
            hits = self._hits.setdefault(key, deque())
            while hits and hits[0] <= now - self._window:
                hits.popleft()
            if len(hits) >= self._limit:
                return False
            hits.append(now)
            return True


def client_key(request: Request) -> str:
    # Cloud Run's proxy appends the real client IP last; earlier entries are client-supplied
    # and could be faked on every request to dodge the limit.
    last = request.headers.get("x-forwarded-for", "").split(",")[-1].strip()
    return last or (request.client.host if request.client else "unknown")


class SearchHit(BaseModel):
    id: str
    source: str
    heading: str
    text: str
    score: float
    method: str


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


class Citation(BaseModel):
    n: int
    id: str
    source: str
    heading: str
    text: str


class AskResponse(BaseModel):
    text: str
    found: bool
    citations: list[Citation]
    tokens: int
    seconds: float
    cost: float | None


def _error(status: int) -> Callable[[Request, Exception], JSONResponse]:
    # These errors carry messages written to be shown to users (no keys, no paths).
    return lambda _request, err: JSONResponse({"detail": str(err)}, status_code=status)


def create_app(
    settings: Settings | None = None,
    load: Callable[[Settings], Services] = load_services,
) -> FastAPI:
    settings = settings or get_settings()
    services: list[Services] = []  # filled once at start-up, shared by every request
    ask_limiter = RateLimiter(ASK_LIMIT, WINDOW_SECONDS)
    search_limiter = RateLimiter(SEARCH_LIMIT, WINDOW_SECONDS)

    def check(limiter: RateLimiter, request: Request, message: str) -> None:
        if not limiter.allow(client_key(request)):
            # The full window is an upper bound on the wait; good enough for a retry hint.
            raise HTTPException(429, message, headers={"Retry-After": str(int(WINDOW_SECONDS))})

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        services.append(load(settings))
        try:
            yield
        finally:
            services[0].retriever.close()

    app = FastAPI(title="FastAPI docs assistant", lifespan=lifespan)
    origins = [o.strip() for o in settings.allowed_origins.split(",") if o.strip()]
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
            expose_headers=["Retry-After"],  # browsers hide non-safelisted headers otherwise
        )
    app.add_exception_handler(InvalidQueryError, _error(422))
    app.add_exception_handler(LLMError, _error(502))
    app.add_exception_handler(EmbeddingError, _error(503))

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/search")
    def search(
        q: Annotated[str, Query(min_length=1, max_length=MAX_QUESTION_CHARS)],
        request: Request,
        k: Annotated[int, Query(ge=1, le=MAX_K)] = DEFAULT_K,
    ) -> list[SearchHit]:
        check(search_limiter, request, "Too many searches; try again in a minute.")
        results = services[0].retriever.search(
            q, k=k, mode=settings.search_mode, rerank=settings.search_rerank
        )
        return [
            SearchHit(
                id=r.chunk.id,
                source=r.chunk.source,
                heading=r.chunk.heading,
                text=r.chunk.text,
                score=r.score,
                method=r.method,
            )
            for r in results
        ]

    @app.post("/ask")
    def ask_question(body: AskRequest, request: Request) -> AskResponse:
        llm = services[0].llm
        if llm is None:
            raise HTTPException(503, "Answers are off: no model credentials are configured.")
        check(ask_limiter, request, "Too many questions; try again in a minute.")
        answer = ask(
            body.question,
            services[0].retriever,
            llm,
            mode=settings.search_mode,
            rerank=settings.search_rerank,
        )
        return AskResponse(
            text=numbered(answer.text, answer.citations),
            found=answer.found,
            citations=[
                Citation(n=n, id=c.id, source=c.source, heading=c.heading, text=c.text)
                for n, c in enumerate(answer.citations, start=1)
            ],
            tokens=answer.tokens,
            seconds=answer.seconds,
            cost=answer.cost,
        )

    return app
