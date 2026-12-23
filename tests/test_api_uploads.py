"""HTTP API tests for document uploads, with a fake store, embedder and model."""

import re
from collections.abc import Iterator
from datetime import UTC, datetime

import pytest
from fakes import FakeDocumentStore, FakeEmbedder, upload
from fastapi.testclient import TestClient
from test_api import CHUNK, FakeLLM, FakeRetriever

from api.main import UPLOAD_LIMIT, UPLOADS_OFF, Services, create_app
from rag.claims import CHECK_PROMPT
from rag.config import Settings
from rag.llm import Completion
from rag.parsing import MAX_UPLOAD_BYTES
from rag.uploads import Uploads

DOC = b"# Cooking\n\nBoil pasta for nine minutes.\n\n## Storage\n\nKeep basil in water.\n"


class CitingLLM(FakeLLM):
    """Cites the first source it is shown, so the test sees which chunks were searched."""

    verdict = '{"supported": [1], "unsupported": []}'

    def complete(self, system: str, user: str) -> Completion:
        if system == CHECK_PROMPT:
            self.text = self.verdict
            return super().complete(system, user)
        _, found, source = user.partition('<source id="')
        self.text = f"Answer [{source[:16]}]." if found else "basil?"  # else: a rewrite
        return super().complete(system, user)


def make_client(store: FakeDocumentStore | None, check_claims: bool = True) -> TestClient:
    settings = Settings(
        _env_file=None, search_mode="hybrid", search_rerank=False, check_claims=check_claims
    )
    uploads = Uploads(store, FakeEmbedder(), 1200, 0) if store is not None else None
    return TestClient(
        create_app(settings, lambda _s: Services(FakeRetriever(), CitingLLM(), uploads))
    )


@pytest.fixture
def client() -> Iterator[TestClient]:
    with make_client(FakeDocumentStore()) as c:
        yield c


def file(name: str = "recipes.md", data: bytes = DOC) -> dict[str, tuple[str, bytes]]:
    return {"file": (name, data)}


def test_upload_then_ask_and_search_use_the_document(client: TestClient) -> None:
    body = upload(client, "recipes.md", DOC)
    assert body["status"] == "ready" and body["done"] == body["total"] == 0
    assert body["filename"] == "recipes.md" and body["chunks"] == 2 and body["pages"] is None
    document_id = body["document_id"]

    answer = client.post("/ask", json={"question": "basil?", "document_id": document_id}).json()
    assert answer["found"] is True
    assert answer["citations"][0]["source"] == "recipes.md"
    assert answer["citations"][0]["id"] != CHUNK.id

    hits = client.get("/search", params={"q": "basil", "document_id": document_id}).json()
    assert {h["source"] for h in hits} == {"recipes.md"}
    # Without an id the FastAPI docs are used as before.
    assert client.get("/search", params={"q": "basil"}).json()[0]["id"] == CHUNK.id


def test_each_request_logs_its_steps_without_content(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO")
    document_id = upload(client, "recipes.md", DOC)["document_id"]
    history = [{"question": "secret-q", "answer": "secret-a"}]
    body = {"question": "basil?", "document_id": document_id, "history": history}
    client.post("/ask", json=body)
    client.get("/search", params={"q": "basil", "document_id": document_id})
    client.get("/search", params={"q": "basil", "document_id": "A" * 22})
    lines = [r.getMessage() for r in caplog.records if r.name == "rag.timing"]
    assert [re.sub(r"\d+\.\d\d", "N", line) for line in lines] == [
        "ask status=ok seconds=N rewrite=N vector=N bm25=N model=N check=N",
        "search status=ok seconds=N vector=N bm25=N",
        "search status=DocumentNotFoundError seconds=N load=N",
    ]
    ours = [r.getMessage() for r in caplog.records if r.name.startswith(("rag", "api"))]
    assert not re.search(f"basil|pasta|secret|{document_id}", " ".join(ours))


@pytest.mark.parametrize(("on", "check"), [(True, "supported"), (False, None)])
def test_claim_check_is_one_setting(on: bool, check: str | None) -> None:
    with make_client(FakeDocumentStore(), check_claims=on) as c:
        document_id = upload(c, "recipes.md", DOC)["document_id"]
        body = c.post("/ask", json={"question": "basil?", "document_id": document_id}).json()
    assert (body["check"], body["tokens"]) == (check, 30 if on else 15)


def test_unknown_document_is_404(client: TestClient) -> None:
    missing = "A" * 22
    assert client.get("/search", params={"q": "x", "document_id": missing}).status_code == 404
    response = client.post("/ask", json={"question": "x", "document_id": missing})
    assert response.status_code == 404
    assert "expired" in response.json()["detail"]
    assert client.delete(f"/documents/{missing}").status_code == 404


def test_malformed_document_id_is_422(client: TestClient) -> None:
    assert client.get("/search", params={"q": "x", "document_id": "../x"}).status_code == 422
    assert client.post("/ask", json={"question": "x", "document_id": "short"}).status_code == 422


def test_delete_document(client: TestClient) -> None:
    document_id = upload(client, "recipes.md", DOC)["document_id"]
    assert client.delete(f"/documents/{document_id}").status_code == 204
    assert client.get(f"/documents/{document_id}").status_code == 404
    assert client.get(f"/documents/{document_id}/file").status_code == 404
    assert client.get("/search", params={"q": "x", "document_id": document_id}).status_code == 404


def test_without_database_uploads_are_503_and_the_rest_works() -> None:
    with make_client(None) as c:
        response = c.post("/documents", files=file())
        assert response.status_code == 503
        assert response.json()["detail"] == UPLOADS_OFF
        assert c.get("/search", params={"q": "x", "document_id": "A" * 22}).status_code == 503
        assert c.post("/ask", json={"question": "path"}).status_code == 200
        assert c.get("/search", params={"q": "path"}).status_code == 200


@pytest.mark.parametrize(
    ("name", "data", "status", "message"),
    [
        ("big.txt", b"a" * (MAX_UPLOAD_BYTES + 1), 413, "50 MB"),
        ("huge.txt", b"a" * (MAX_UPLOAD_BYTES + 200_000), 413, "50 MB"),
        ("photo.gif", b"GIF89a", 415, "Only PDF"),
    ],
)
def test_bad_uploads_are_refused_at_once(
    client: TestClient, name: str, data: bytes, status: int, message: str
) -> None:
    response = client.post("/documents", files=file(name, data))
    assert response.status_code == status
    assert message in response.json()["detail"]


@pytest.mark.parametrize(
    ("name", "data", "message"),
    [
        ("photo.png", b"\x89PNG", "not a valid image"),
        ("fake.pdf", b"hello", "not a valid PDF"),
        ("empty.md", b"  ", "No text"),
        ("latin1.txt", b"caf\xe9", "UTF-8"),
    ],
)
def test_unreadable_uploads_fail_with_the_reason(
    client: TestClient, name: str, data: bytes, message: str
) -> None:
    body = upload(client, name, data)
    assert body["status"] == "failed" and message in body["error"]


def test_finished_document_is_found_after_a_restart() -> None:
    store = FakeDocumentStore()
    with make_client(store) as c:
        document_id = upload(c, "recipes.md", DOC)["document_id"]
    with make_client(store) as c:
        body = c.get(f"/documents/{document_id}").json()
    assert (body["status"], body["filename"], body["chunks"]) == ("ready", "recipes.md", 2)


@pytest.mark.parametrize(
    ("name", "media_type", "disposition"),
    [
        ("Recipes <1>.md", "text/plain; charset=utf-8", 'inline; filename="Recipes _1_.md"'),
        ("page.txt", "text/plain; charset=utf-8", 'inline; filename="page.txt"'),
    ],
)
def test_original_file_opens_without_running_as_a_page(
    client: TestClient, name: str, media_type: str, disposition: str
) -> None:
    data = b"<script>alert(1)</script>"
    document_id = upload(client, name, data)["document_id"]
    response = client.get(f"/documents/{document_id}/file")
    assert response.content == data
    assert response.headers["content-type"] == media_type
    assert response.headers["content-disposition"] == disposition
    assert response.headers["x-content-type-options"] == "nosniff"


def test_docx_downloads() -> None:
    store = FakeDocumentStore()
    store.add("A" * 22, "a.docx", [], datetime.now(UTC), file=b"PK")
    with make_client(store) as c:
        response = c.get(f"/documents/{'A' * 22}/file")
    assert response.headers["content-type"] == "application/octet-stream"
    assert response.headers["content-disposition"].startswith("attachment")


def test_missing_file_field_is_422(client: TestClient) -> None:
    response = client.post("/documents", data={"other": "x"})
    assert response.status_code == 422


def test_uploads_are_rate_limited_per_client(client: TestClient) -> None:
    first = {"X-Forwarded-For": "203.0.113.9"}
    for _ in range(UPLOAD_LIMIT):
        assert client.post("/documents", files=file(), headers=first).status_code != 429
    limited = client.post("/documents", files=file(), headers=first)
    assert limited.status_code == 429
    assert limited.headers["retry-after"] == "3600"
    other = {"X-Forwarded-For": "203.0.113.10"}
    assert client.post("/documents", files=file(), headers=other).status_code != 429
