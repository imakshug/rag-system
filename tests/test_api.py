"""HTTP API tests with a fake retriever and fake model: no network, no model loading."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from api.main import ASK_LIMIT, SEARCH_LIMIT, RateLimiter, Services, create_app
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
    assert response.json() == {"status": "ok"}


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
        }
    ]
    assert body["tokens"] == 15
    assert body["cost"] == 0.0001
    assert body["seconds"] >= 0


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
