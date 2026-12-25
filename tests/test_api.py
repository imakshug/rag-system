"""HTTP API tests with a fake retriever and fake model: no network, no model loading."""

import asyncio
import json
import logging
import threading
import time
from collections.abc import AsyncGenerator, Callable, Iterator
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient

from api.main import (
    ASK_LIMIT,
    SEARCH_LIMIT,
    AskResponse,
    RateLimiter,
    Services,
    _stream,
    create_app,
)
from rag.config import Settings
from rag.embedding import EmbeddingError
from rag.llm import Completion, LLMError
from rag.models import Chunk, SearchResult
from rag.retrieve import InvalidQueryError, SearchMode

CHUNK = Chunk(
    id="0123456789abcdef",
    text="Declare path parameters with Python format strings.",
    source="tutorial/path-params.md",
    heading="Path Parameters",
    position=0,
)


class FakeRetriever:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[tuple[str, int, SearchMode, bool]] = []
        self.closed = False

    def search(
        self, question: str, k: int = 5, mode: SearchMode = "vector", rerank: bool = False
    ) -> list[SearchResult]:
        self.calls.append((question, k, mode, rerank))
        if self.error:
            raise self.error
        return [SearchResult(chunk=CHUNK, score=0.75, method="rerank")]

    def close(self) -> None:
        self.closed = True


class FakeLLM:
    def __init__(self, text: str = f"Use braces [{CHUNK.id}].", error: Exception | None = None):
        self.text = text
        self.error = error

    def complete(self, system: str, user: str) -> Completion:
        if self.error:
            raise self.error
        return Completion(self.text, 10, 5, 0.0001, 0.1)


def client_for(retriever: FakeRetriever, llm: FakeLLM | None) -> TestClient:
    settings = Settings(_env_file=None, search_mode="hybrid", search_rerank=True)
    return TestClient(create_app(settings, lambda _s: Services(retriever, llm)))


@pytest.fixture
def client() -> Iterator[TestClient]:
    with client_for(FakeRetriever(), FakeLLM()) as c:
        yield c


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "max_upload_mb": 50}


def test_retriever_is_closed_on_shutdown() -> None:
    retriever = FakeRetriever()
    with client_for(retriever, None):
        assert not retriever.closed
    assert retriever.closed


def test_search_returns_ranked_chunks_with_configured_mode() -> None:
    retriever = FakeRetriever()
    with client_for(retriever, None) as c:
        response = c.get("/search", params={"q": "path params", "k": 3})
    assert response.status_code == 200
    assert response.json() == [
        {
            "id": CHUNK.id,
            "source": CHUNK.source,
            "heading": CHUNK.heading,
            "text": CHUNK.text,
            "score": 0.75,
            "method": "rerank",
            "image": None,
            "page": None,
            "page_end": None,
            "summary": False,
        }
    ]
    assert retriever.calls == [("path params", 3, "hybrid", True)]


@pytest.mark.parametrize("params", [{"q": ""}, {"q": "x" * 1001}, {"q": "x", "k": 0}, {"k": 3}])
def test_search_rejects_invalid_input(client: TestClient, params: dict[str, str | int]) -> None:
    assert client.get("/search", params=params).status_code == 422


def test_ask_returns_numbered_answer_with_citations(client: TestClient) -> None:
    response = client.post("/ask", json={"question": "How do I declare a path parameter?"})
    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "Use braces [1]."
    assert body["found"] is True
    assert body["citations"] == [
        {
            "n": 1,
            "id": CHUNK.id,
            "source": CHUNK.source,
            "heading": CHUNK.heading,
            "text": CHUNK.text,
            "image": None,
            "page": None,
            "page_end": None,
            "summary": False,
        }
    ]
    assert body["tokens"] == 15
    assert body["cost"] == 0.0001
    assert body["seconds"] >= 0
    # The FastAPI corpus answers as it was evaluated, without the claim check.
    assert (body["withheld"], body["check"], body["unsupported"]) == (False, None, [])


def test_ask_without_llm_is_503_and_search_still_works() -> None:
    with client_for(FakeRetriever(), None) as c:
        response = c.post("/ask", json={"question": "anything"})
        assert response.status_code == 503
        assert "credentials" in response.json()["detail"]
        assert c.get("/search", params={"q": "anything"}).status_code == 200


@pytest.mark.parametrize("body", [{}, {"question": ""}, {"question": "x" * 1001}])
def test_ask_rejects_invalid_body(client: TestClient, body: dict[str, str]) -> None:
    assert client.post("/ask", json=body).status_code == 422


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (InvalidQueryError("The question is empty."), 422),
        (EmbeddingError("The model returned a vector containing NaN."), 503),
    ],
)
def test_retrieval_errors_are_mapped(error: Exception, status: int) -> None:
    with client_for(FakeRetriever(error), FakeLLM()) as c:
        for response in (c.post("/ask", json={"question": "q"}), c.get("/search?q=q")):
            assert response.status_code == status
            assert response.json() == {"detail": str(error)}


def test_llm_error_is_502() -> None:
    with client_for(FakeRetriever(), FakeLLM(error=LLMError("The model is unavailable."))) as c:
        response = c.post("/ask", json={"question": "q"})
    assert response.status_code == 502
    assert response.json() == {"detail": "The model is unavailable."}


class StreamingLLM(FakeLLM):
    """Streams its text word by word; `cut` fails after the first word."""

    cut = False

    def stream(self, system: str, user: str, on_text: Callable[[str], None]) -> Completion:
        completion = self.complete(system, user)
        for word in completion.text.split(" "):
            on_text(word + " ")
            if self.cut:
                raise LLMError("The model stopped in the middle of its answer.")
        return completion


STREAM = {"Accept": "application/x-ndjson"}


def lines(response: Any) -> list[dict[str, Any]]:
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/x-ndjson"
    return [json.loads(line) for line in response.text.splitlines()]


def test_ask_streams_the_draft_then_the_validated_answer() -> None:
    with client_for(FakeRetriever(), StreamingLLM()) as c:
        *draft, last = lines(c.post("/ask", json={"question": "q"}, headers=STREAM))
        plain = c.post("/ask", json={"question": "q"}).json()
    assert "".join(d["text"] for d in draft) == "Use braces."
    assert {d["type"] for d in draft} == {"text"}
    assert last["type"] == "answer"
    assert last["answer"] | {"seconds": 0} == plain | {"seconds": 0}


def test_streamed_answer_that_fails_the_citation_check_is_replaced() -> None:
    with client_for(FakeRetriever(), StreamingLLM("Made up, no source.")) as c:
        *draft, last = lines(c.post("/ask", json={"question": "q"}, headers=STREAM))
    assert draft
    assert last["answer"]["found"] is False and last["answer"]["citations"] == []
    assert "Made up" not in last["answer"]["text"]


def test_stream_error_after_the_first_text_is_sent_as_a_line() -> None:
    llm = StreamingLLM()
    llm.cut = True
    with client_for(FakeRetriever(), llm) as c:
        *_, last = lines(c.post("/ask", json={"question": "q"}, headers=STREAM))
    detail = "The model stopped in the middle of its answer."
    assert last == {"type": "error", "status": 502, "detail": detail}


@pytest.mark.parametrize(
    ("error", "status"), [(InvalidQueryError("Empty."), 422), (EmbeddingError("NaN"), 503)]
)
def test_stream_error_before_any_text_keeps_its_http_status(error: Exception, status: int) -> None:
    with client_for(FakeRetriever(error), StreamingLLM()) as c:
        response = c.post("/ask", json={"question": "q"}, headers=STREAM)
    assert (response.status_code, response.json()) == (status, {"detail": str(error)})


def test_closing_the_stream_stops_the_model_call() -> None:
    stopped = threading.Event()

    async def run() -> None:
        def answer(on_text: Callable[[str], None]) -> AskResponse:
            try:
                while True:
                    on_text("word ")
                    time.sleep(0.01)
            except Exception:
                stopped.set()
                raise

        response = await _stream(answer)
        body = cast(AsyncGenerator[str], response.body_iterator)
        assert "word" in await anext(body)
        await body.aclose()

    asyncio.run(run())
    assert stopped.wait(5)


def test_streamed_and_plain_answers_share_one_rate_limit(client: TestClient) -> None:
    for i in range(ASK_LIMIT):
        headers = STREAM if i % 2 else {}
        assert client.post("/ask", json={"question": "q"}, headers=headers).status_code == 200
    limited = client.post("/ask", json={"question": "q"}, headers=STREAM)
    assert limited.status_code == 429 and limited.headers["retry-after"] == "60"


def test_ask_is_rate_limited_per_forwarded_client(client: TestClient) -> None:
    first = {"X-Forwarded-For": "203.0.113.1"}
    for _ in range(ASK_LIMIT):
        assert client.post("/ask", json={"question": "q"}, headers=first).status_code == 200
    # A faked leading entry does not reset the budget: the proxy-added last entry counts.
    spoofed = {"X-Forwarded-For": "198.51.100.7, 203.0.113.1"}
    assert client.post("/ask", json={"question": "q"}, headers=spoofed).status_code == 429
    other = {"X-Forwarded-For": "198.51.100.7, 203.0.113.2"}
    assert client.post("/ask", json={"question": "q"}, headers=other).status_code == 200


def test_search_has_its_own_rate_limit_with_retry_after(client: TestClient) -> None:
    for _ in range(SEARCH_LIMIT):
        assert client.get("/search", params={"q": "path"}).status_code == 200
    limited = client.get("/search", params={"q": "path"})
    assert limited.status_code == 429
    assert limited.headers["retry-after"] == "60"
    # Searching does not use up the question budget.
    assert client.post("/ask", json={"question": "q"}).status_code == 200


def test_rate_limiter_window_slides() -> None:
    now = [0.0]
    limiter = RateLimiter(2, 60.0, clock=lambda: now[0])
    assert limiter.allow("a") and limiter.allow("a")
    assert not limiter.allow("a")
    now[0] = 60.0
    assert limiter.allow("a")


def test_cors_allows_only_configured_origins() -> None:
    settings = Settings(_env_file=None, allowed_origins="https://app.example")
    app = create_app(settings, lambda _s: Services(FakeRetriever(), None))
    with TestClient(app) as c:
        allowed = c.get("/health", headers={"Origin": "https://app.example"})
        denied = c.get("/health", headers={"Origin": "https://evil.example"})
    assert allowed.headers["access-control-allow-origin"] == "https://app.example"
    assert allowed.headers["access-control-expose-headers"] == "Retry-After"
    assert "access-control-allow-origin" not in denied.headers


@pytest.mark.parametrize("path", ["/search", "/ask"])
def test_an_unexpected_error_is_a_json_500_the_browser_can_read(path: str) -> None:
    retriever = FakeRetriever(error=RuntimeError("secret detail"))
    settings = Settings(_env_file=None, allowed_origins="https://ui.example")
    app = create_app(settings, lambda _s: Services(retriever, FakeLLM("unused")))
    headers = {"Origin": "https://ui.example"}
    with TestClient(app) as c:
        if path == "/search":
            response = c.get(path, params={"q": "hi"}, headers=headers)
        else:
            response = c.post(path, json={"question": "hi"}, headers=headers)
    assert response.status_code == 500
    assert response.json() == {"detail": "Something went wrong on the server."}
    assert response.headers["access-control-allow-origin"] == "https://ui.example"


@pytest.mark.parametrize(
    ("url", "logged"),
    [
        ("/search?q=my%20secret&document_id=AAAAAAAAAAAAAAAAAAAAAA", "/search"),
        ("/documents/AAAAAAAAAAAAAAAAAAAAAA", "/documents/{id}"),
        ("/documents/AAAAAAAAAAAAAAAAAAAAAA/images/2", "/documents/{id}/images/2"),
        ("/documents", "/documents"),
        ("/health", "/health"),
    ],
)
def test_access_log_has_no_questions_or_document_ids(
    client: TestClient, caplog: pytest.LogCaptureFixture, url: str, logged: str
) -> None:
    access = logging.getLogger("uvicorn.access")
    # As uvicorn itself logs a request.
    with caplog.at_level(logging.INFO, "uvicorn.access"):
        access.info('%s - "%s %s HTTP/%s" %d', "127.0.0.1:5", "GET", url, "1.1", 200)
    assert caplog.messages == [f'127.0.0.1:5 - "GET {logged} HTTP/1.1" 200']
