"""HTTP API: search the FastAPI docs and get grounded answers with citations, as JSON.

    uvicorn api.main:create_app --factory --port 8080

Business logic stays in the `rag` package; this module only exposes it. Without
OpenRouter credentials /ask answers 503 and /search still works.
"""

import asyncio
import json
import logging
import re
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Annotated, Literal, Protocol

from fastapi import FastAPI, HTTPException, Path, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from starlette.datastructures import UploadFile
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from rag.answer import Searcher, ask, numbered
from rag.chat import MAX_HISTORY_TURNS, Turn
from rag.config import ConfigError, Settings, get_settings
from rag.document_store import PostgresStore, StorageError
from rag.embedding import EmbeddingError, load_embedder
from rag.images import MAX_IMAGES
from rag.index_release import ensure_index
from rag.llm import LLM, LLMError, OpenRouterClient, VisionLLM
from rag.models import CheckResult, Chunk
from rag.overview import Overview
from rag.parsing import (
    FileTooLargeError,
    UnsupportedFileError,
    UploadError,
    check_upload,
)
from rag.reading import QueueFullError, Reading, ReadingQueue
from rag.rerank import load_reranker
from rag.retrieve import DEFAULT_K, MAX_K, MAX_QUESTION_CHARS, InvalidQueryError, Retriever
from rag.timing import timed
from rag.uploads import DocumentNotFoundError, DocumentSearcher, UploadResult, Uploads

ASK_LIMIT = 10  # questions per client per window: protects the shared spending limit
SEARCH_LIMIT = 30  # searches per client per window: each reranks on the single instance's CPU
WINDOW_SECONDS = 60.0
UPLOAD_LIMIT = 5  # uploads per client per hour: each embeds up to MAX_UPLOAD_CHUNKS on the CPU
FILE_LIMIT = 30  # opened files per client per hour: each can be a full-size upload of traffic
UPLOAD_WINDOW_SECONDS = 3600.0
FORM_OVERHEAD_BYTES = 64_000  # multipart boundaries and part headers around the file
# How long a progress request is held open. Cloud Run gives CPU only while a request is
# open, so these are also what keeps the background reading going.
PROGRESS_WAIT_SECONDS = 20.0
PROGRESS_CHECK_SECONDS = 0.25
DOCUMENT_ID = r"^[A-Za-z0-9_-]{22}$"  # secrets.token_urlsafe(16)
# For the follow-up rewrite, so rewrite plus answer fits in Cloud Run's 300 s, and for the
# overview: at most about 93 s with both retries.
SHORT_TIMEOUT_SECONDS = 30.0
# Per image call. All of an upload's image calls also share one deadline (rag/images.py).
IMAGE_TIMEOUT_SECONDS = 20.0
# Only types a browser shows without running anything from the file; others download.
INLINE_TYPES = {
    ".pdf": "application/pdf",
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/plain; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}
NDJSON = "application/x-ndjson"  # one JSON object per line
UPLOADS_OFF = "Uploads are off: no document database is configured."

logger = logging.getLogger(__name__)


class Index(Searcher, Protocol):
    def close(self) -> None: ...


@dataclass(frozen=True)
class Services:
    retriever: Index
    llm: LLM | None  # None: no credentials, search only
    uploads: Uploads | None = None  # None: no DATABASE_URL, uploads answer 503
    quick_llm: LLM | None = None  # shorter timeout, for follow-up rewrites; None: use llm


def load_uploads(
    settings: Settings, llm: LLM | None, vision: VisionLLM | None = None
) -> Uploads | None:
    url = settings.database_url.get_secret_value().strip() if settings.database_url else ""
    if not url:
        return None
    uploads = Uploads(
        PostgresStore(url),
        # Cached: the same model instance the retriever already loaded.
        load_embedder(
            settings.embedding_model,
            settings.embedding_model_revision,
            settings.embedding_batch_size,
        ),
        settings.chunk_size,
        settings.chunk_overlap,
        settings.rrf_k,
        lambda: load_reranker(settings.reranker_model, settings.reranker_model_revision),
        llm=llm,
        vision=vision,
    )
    try:
        logger.info("Deleted %d unused uploaded documents.", uploads.prune())
    except StorageError:
        # Already logged; uploads answer 503 until the database is reachable again.
        logger.warning("Document database unreachable at start-up.")
    return uploads


def load_services(settings: Settings) -> Services:
    ensure_index(settings)
    retriever = Retriever.from_settings(settings)
    # Load the reranker and build BM25 now, so the first visitor after a cold start
    # does not wait about 13 s for them.
    retriever.search("warm up", k=1, mode=settings.search_mode, rerank=settings.search_rerank)
    llm: LLM | None = None
    quick_llm: LLM | None = None
    vision: VisionLLM | None = None
    try:
        llm = OpenRouterClient.from_settings(settings)
        quick_llm = OpenRouterClient(
            settings.require_llm(),
            min(settings.request_timeout_seconds, SHORT_TIMEOUT_SECONDS),
        )
        vision = OpenRouterClient(
            settings.require_llm(),
            min(settings.request_timeout_seconds, IMAGE_TIMEOUT_SECONDS),
        )
    except ConfigError:
        pass
    uploads = load_uploads(settings, quick_llm, vision)
    return Services(retriever, llm, uploads, quick_llm)


class RateLimiter:
    """Sliding window: at most `limit` calls per key in any `window` seconds."""

    # shortcut: per-instance memory, so the limit is per container; fine while Cloud Run
    # runs with max-instances=1. Move to a shared store (e.g. Redis) before scaling out.
    def __init__(
        self, limit: int, window: float, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._limit = limit
        self.window = window
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()  # sync endpoints run in a thread pool

    def allow(self, key: str) -> bool:
        now = self._clock()
        with self._lock:
            # Drop expired keys too, so the table holds only clients seen in the last window.
            for k in [k for k, hits in self._hits.items() if hits[-1] <= now - self.window]:
                del self._hits[k]
            hits = self._hits.setdefault(key, deque())
            while hits and hits[0] <= now - self.window:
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
    image: str | None = None  # path of the preview, for a chunk that describes an image
    page: int | None = None  # first and last page, for a PDF
    page_end: int | None = None
    summary: bool = False  # written by the model about those pages, not a quote


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    document_id: str | None = Field(default=None, pattern=DOCUMENT_ID)
    history: list[Turn] = Field(default_factory=list, max_length=MAX_HISTORY_TURNS)


class Citation(BaseModel):
    n: int
    id: str
    source: str
    heading: str
    text: str
    image: str | None = None  # path of the preview, for a chunk that describes an image
    page: int | None = None  # first and last page, for a PDF
    page_end: int | None = None
    summary: bool = False  # written by the model about those pages, not a quote


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    max_upload_mb: int


class OverviewResponse(BaseModel):
    about: str  # about and summary contain [n] markers that match citations[].n
    topics: list[str]
    summary: str
    questions: list[str]
    citations: list[Citation]


class DocumentResponse(BaseModel):
    document_id: str
    filename: str
    status: Literal["waiting", "reading", "ready", "failed"]
    done: int = 0  # sections indexed so far, while reading
    total: int = 0  # 0 until the text is extracted
    version: int = 0  # send it back as `seen` to wait for the next change
    error: str | None = None  # why it failed
    chunks: int = 0  # this and the fields below are set once ready
    pages: int | None = None
    overview: OverviewResponse | None = None
    images_skipped: int = 0  # images that could not be described, so are not searchable


def _image_path(document_id: str | None, chunk: Chunk) -> str | None:
    if document_id is None or chunk.image is None:
        return None
    return f"/documents/{document_id}/images/{chunk.image}"


def _citations(chunks: list[Chunk], document_id: str | None) -> list[Citation]:
    return [
        Citation(
            n=n,
            id=c.id,
            source=c.source,
            heading=c.heading,
            text=c.text,
            image=_image_path(document_id, c),
            page=c.page,
            page_end=c.page_end,
            summary=c.summary,
        )
        for n, c in enumerate(chunks, start=1)
    ]


def _overview(overview: Overview | None, document_id: str) -> OverviewResponse | None:
    if overview is None:
        return None
    return OverviewResponse(
        about=numbered(overview.about, overview.citations),
        topics=overview.topics,
        summary=numbered(overview.summary, overview.citations),
        questions=overview.questions,
        citations=_citations(overview.citations, document_id),
    )


def _ready(result: UploadResult) -> DocumentResponse:
    return DocumentResponse(
        document_id=result.document_id,
        filename=result.filename,
        status="ready",
        chunks=result.chunks,
        pages=result.pages,
        overview=_overview(result.overview, result.document_id),
        images_skipped=result.images_skipped,
    )


def _status(job: Reading) -> DocumentResponse:
    if job.result is not None:
        return _ready(job.result)
    return DocumentResponse(
        document_id=job.document_id,
        filename=job.filename,
        status="failed" if job.error else "reading" if job.started else "waiting",
        done=job.done,
        total=job.total,
        version=job.version,
        error=job.error,
    )


class AskResponse(BaseModel):
    text: str
    found: bool
    citations: list[Citation]
    tokens: int
    seconds: float
    cost: float | None
    withheld: bool = False  # found is false because the draft failed a check
    # Whether the cited passages support the claims; null: the check is off or not needed.
    check: CheckResult | None = None
    unsupported: list[str] = []  # the claims they do not support, when "partly"


UNEXPECTED = "Something went wrong on the server."

# These errors carry messages written to be shown to users (no keys, no paths).
ERROR_STATUS: dict[type[Exception], int] = {
    InvalidQueryError: 422,
    LLMError: 502,
    EmbeddingError: 503,
    StorageError: 503,
    QueueFullError: 503,
    DocumentNotFoundError: 404,
    FileTooLargeError: 413,
    UnsupportedFileError: 415,
    UploadError: 422,
}


def _error(status: int) -> Callable[[Request, Exception], JSONResponse]:
    return lambda _request, err: JSONResponse({"detail": str(err)}, status_code=status)


class _PrivateUrls(logging.Filter):
    """Keeps questions and document IDs out of uvicorn's access log: an ID is the only
    thing that protects a document."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple) and len(record.args) == 5:
            client, method, url, *rest = record.args
            path = re.sub(r"(?<=/documents/)[^/]+", "{id}", str(url).split("?")[0])
            record.args = (client, method, path, *rest)
        return True


_private_urls = _PrivateUrls()  # one instance, so a logger never gets it twice


class _UnexpectedErrors:
    """Answers an unforeseen error with JSON and status 500.

    Starlette's own 500 is sent outside the CORS middleware, so a browser hides it and the
    page can only say that the server was not reached.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        started = False

        async def watch(message: Message) -> None:
            nonlocal started
            started = True
            await send(message)

        try:
            await self.app(scope, receive, watch)
        except Exception:
            if scope["type"] != "http" or started:
                raise
            logger.exception("Unexpected error.")
            await JSONResponse({"detail": UNEXPECTED}, status_code=500)(scope, receive, send)


class _ClientGoneError(Exception):
    """The browser closed the stream, so the rest of the answer is not worth paying for."""


async def _stream(
    answer: Callable[[Callable[[str], None]], AskResponse],
) -> StreamingResponse:
    """Runs `answer` in a thread and sends its draft as lines of JSON, then the result.

    The lines are {"type": "text", "text"}, then one {"type": "answer", "answer"} or
    {"type": "error", "status", "detail"}. An error before the first text is raised here
    instead, so it still gets its own HTTP status.
    """
    loop = asyncio.get_running_loop()
    events: asyncio.Queue[str | AskResponse | Exception] = asyncio.Queue()
    gone = threading.Event()

    def put(event: str | AskResponse | Exception) -> None:
        loop.call_soon_threadsafe(events.put_nowait, event)

    def on_text(text: str) -> None:
        if gone.is_set():
            raise _ClientGoneError
        put(text)

    def work() -> None:
        try:
            put(answer(on_text))
        except _ClientGoneError:
            pass
        except Exception as err:
            put(err)

    worker = asyncio.create_task(run_in_threadpool(work))
    first = await events.get()
    if isinstance(first, Exception):
        raise first

    async def lines() -> AsyncIterator[str]:
        event: str | AskResponse | Exception = first
        try:
            while isinstance(event, str):
                yield json.dumps({"type": "text", "text": event}) + "\n"
                event = await events.get()
            if isinstance(event, AskResponse):
                yield json.dumps({"type": "answer", "answer": event.model_dump()}) + "\n"
            else:
                status = ERROR_STATUS.get(type(event), 500)
                if status == 500:
                    logger.error("A streamed answer failed.", exc_info=event)
                detail = str(event) if status != 500 else UNEXPECTED
                yield json.dumps({"type": "error", "status": status, "detail": detail}) + "\n"
            await worker
        finally:
            gone.set()

    return StreamingResponse(lines(), media_type=NDJSON, headers={"Cache-Control": "no-store"})


def create_app(
    settings: Settings | None = None,
    load: Callable[[Settings], Services] = load_services,
) -> FastAPI:
    settings = settings or get_settings()
    # uvicorn configures only its own loggers; without this no INFO line of ours is shown.
    logging.basicConfig(format="%(levelname)s %(name)s %(message)s")
    for name in ("api", "rag"):
        logging.getLogger(name).setLevel(logging.INFO)
    logging.getLogger("uvicorn.access").addFilter(_private_urls)
    services: list[Services] = []  # filled once at start-up, shared by every request
    ask_limiter = RateLimiter(ASK_LIMIT, WINDOW_SECONDS)
    search_limiter = RateLimiter(SEARCH_LIMIT, WINDOW_SECONDS)
    upload_limiter = RateLimiter(UPLOAD_LIMIT, UPLOAD_WINDOW_SECONDS)
    file_limiter = RateLimiter(FILE_LIMIT, UPLOAD_WINDOW_SECONDS)
    queues: list[ReadingQueue] = []  # like services; empty when uploads are off

    def check(limiter: RateLimiter, request: Request, message: str) -> None:
        if not limiter.allow(client_key(request)):
            # The full window is an upper bound on the wait; good enough for a retry hint.
            raise HTTPException(429, message, headers={"Retry-After": str(int(limiter.window))})

    def uploads() -> Uploads:
        found = services[0].uploads
        if found is None:
            raise HTTPException(503, UPLOADS_OFF)
        return found

    def searcher_for(document_id: str | None) -> Searcher:
        if document_id is None:
            return services[0].retriever
        return uploads().searcher(document_id)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        services.append(load(settings))
        if (library := services[0].uploads) is not None:
            queues.append(ReadingQueue(library))
        try:
            yield
        finally:
            for queue in queues:
                queue.close()
            services[0].retriever.close()

    app = FastAPI(title="Document assistant", lifespan=lifespan)
    app.add_middleware(_UnexpectedErrors)  # added first, so it runs inside CORS
    origins = [o.strip() for o in settings.allowed_origins.split(",") if o.strip()]
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["Content-Type"],
            expose_headers=["Retry-After"],  # browsers hide non-safelisted headers otherwise
        )
    for error_type, status in ERROR_STATUS.items():
        app.add_exception_handler(error_type, _error(status))

    @app.get("/health")
    def health() -> HealthResponse:
        return HealthResponse(max_upload_mb=settings.max_upload_mb)

    @app.get("/search")
    def search(
        q: Annotated[str, Query(min_length=1, max_length=MAX_QUESTION_CHARS)],
        request: Request,
        k: Annotated[int, Query(ge=1, le=MAX_K)] = DEFAULT_K,
        document_id: Annotated[str | None, Query(pattern=DOCUMENT_ID)] = None,
    ) -> list[SearchHit]:
        check(search_limiter, request, "Too many searches; try again in a minute.")
        with timed("search"):
            results = searcher_for(document_id).search(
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
                image=_image_path(document_id, r.chunk),
                page=r.chunk.page,
                page_end=r.chunk.page_end,
                summary=r.chunk.summary,
            )
            for r in results
        ]

    @app.post("/ask", response_model=AskResponse, responses={200: {"content": {NDJSON: {}}}})
    async def ask_question(body: AskRequest, request: Request) -> AskResponse | StreamingResponse:
        """One JSON answer, or with `Accept: application/x-ndjson` the draft as it is
        written, then the validated answer that replaces it."""
        llm = services[0].llm
        if llm is None:
            raise HTTPException(503, "Answers are off: no model credentials are configured.")
        check(ask_limiter, request, "Too many questions; try again in a minute.")

        def respond(on_text: Callable[[str], None] | None = None) -> AskResponse:
            with timed("ask"):
                searcher = searcher_for(body.document_id)
                answer = ask(
                    body.question,
                    searcher,
                    llm,
                    mode=settings.search_mode,
                    rerank=settings.search_rerank,
                    history=body.history,
                    document=body.document_id is not None,
                    rewrite_llm=services[0].quick_llm,
                    on_text=on_text,
                    # Uploads only: the FastAPI answers stay as they were evaluated.
                    check_llm=(services[0].quick_llm or llm)
                    if settings.check_claims and body.document_id
                    else None,
                    whole=searcher.whole if isinstance(searcher, DocumentSearcher) else None,
                )
            return AskResponse(
                text=numbered(answer.text, answer.citations),
                found=answer.found,
                citations=_citations(answer.citations, body.document_id),
                tokens=answer.tokens,
                seconds=answer.seconds,
                cost=answer.cost,
                withheld=answer.withheld,
                check=answer.check,
                unsupported=answer.unsupported,
            )

        if NDJSON in request.headers.get("accept", ""):
            return await _stream(respond)
        return await run_in_threadpool(respond)

    @app.post("/documents", status_code=202)
    async def upload_document(request: Request) -> DocumentResponse:
        """Accepts the file and answers at once; follow GET /documents/{id} until it is read."""
        uploads()
        check(upload_limiter, request, "Too many uploads; try again in an hour.")
        filename, data = await _read_upload(request, settings.max_upload_mb)
        check_upload(filename, data)
        return _status(queues[0].submit(filename, data))

    @app.get("/documents/{document_id}")
    async def document_status(
        document_id: Annotated[str, Path(pattern=DOCUMENT_ID)],
        request: Request,
        seen: Annotated[int | None, Query(ge=0)] = None,
    ) -> DocumentResponse:
        """How far the reading is. With `seen`, the `version` of the last answer, it answers
        when that has changed or after PROGRESS_WAIT_SECONDS, whichever comes first."""
        library = uploads()
        job = queues[0].get(document_id)
        if job is not None:
            # Waits in the event loop, so held requests take no worker thread.
            deadline = time.monotonic() + PROGRESS_WAIT_SECONDS
            while (
                job.version == seen
                and job.finished_at is None
                and not job.cancelled.is_set()
                and time.monotonic() < deadline
                and not await request.is_disconnected()
            ):
                await asyncio.sleep(PROGRESS_CHECK_SECONDS)
            return _status(job)
        return _ready(await run_in_threadpool(library.result, document_id))

    @app.get("/documents/{document_id}/file")
    def document_file(
        document_id: Annotated[str, Path(pattern=DOCUMENT_ID)], request: Request
    ) -> Response:
        library = uploads()
        check(file_limiter, request, "Too many files opened; try again in an hour.")
        filename, data = library.file(document_id)
        media_type = INLINE_TYPES.get(PurePosixPath(filename).suffix.lower())
        # The stored filename has only safe characters, so it can be quoted as it is.
        disposition = f'{"inline" if media_type else "attachment"}; filename="{filename}"'
        return Response(
            data,
            media_type=media_type or "application/octet-stream",
            headers={
                "Cache-Control": "private, max-age=3600",
                "Content-Disposition": disposition,
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.get("/documents/{document_id}/images/{number}")
    def document_image(
        document_id: Annotated[str, Path(pattern=DOCUMENT_ID)],
        number: Annotated[int, Path(ge=1, le=MAX_IMAGES)],
    ) -> Response:
        return Response(
            uploads().image(document_id, number),
            media_type="image/jpeg",
            headers={"Cache-Control": "private, max-age=3600", "X-Content-Type-Options": "nosniff"},
        )

    @app.delete("/documents/{document_id}", status_code=204)
    def delete_document(document_id: Annotated[str, Path(pattern=DOCUMENT_ID)]) -> None:
        library = uploads()
        reading = queues[0].cancel(document_id)
        try:
            library.delete(document_id)
        except DocumentNotFoundError:
            if not reading:  # a document still being read is not stored yet
                raise

    return app


async def _read_upload(request: Request, max_mb: int) -> tuple[str, bytes]:
    """The uploaded file's name and bytes, from a multipart form with a `file` field.

    The body is counted as it arrives, so an oversized upload is cut off at the limit
    instead of being received in full first.
    """
    max_bytes = max_mb * 1_000_000
    too_large = FileTooLargeError(f"The file is larger than {max_mb} MB.")
    length = request.headers.get("content-length", "")
    if length.isdigit() and int(length) > max_bytes + FORM_OVERHEAD_BYTES:
        raise too_large
    received = 0

    async def receive() -> Message:
        nonlocal received
        message = await request.receive()
        received += len(message.get("body", b""))
        if received > max_bytes + FORM_OVERHEAD_BYTES:
            raise too_large
        return message

    async with Request(request.scope, receive).form(max_files=1, max_fields=1) as form:
        file = form.get("file")
        if not isinstance(file, UploadFile):
            raise HTTPException(422, "Send the document as a multipart form field named 'file'.")
        data = await file.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise too_large
        return file.filename or "", data
