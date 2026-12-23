"""Phase 5 tests: the OpenRouter client, with a fake transport (no network)."""

import http.client
import json
import logging

import pytest
from pydantic import SecretStr

from rag.config import ConfigError, LLMCredentials, load_settings
from rag.llm import MAX_PROMPT_CHARS, RETRY_DELAYS, LLMError, OpenRouterClient

KEY = "sk-test-secret-key"


def ok_body(text: str = "Answer [c1]", cost: float | None = 0.0012) -> bytes:
    usage: dict[str, object] = {"prompt_tokens": 120, "completion_tokens": 30}
    if cost is not None:
        usage["cost"] = cost
    return json.dumps({"choices": [{"message": {"content": text}}], "usage": usage}).encode()


class FakePost:
    """Returns the queued responses in order; an exception in the queue is raised."""

    def __init__(self, *responses: tuple[int, bytes] | Exception) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, object]] = []

    def __call__(
        self, url: str, headers: dict[str, str], body: bytes, timeout: float
    ) -> tuple[int, bytes]:
        self.calls.append({"url": url, "headers": headers, "body": json.loads(body)})
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def client(post: FakePost, sleeps: list[float] | None = None) -> OpenRouterClient:
    waits = sleeps if sleeps is not None else []
    return OpenRouterClient(
        LLMCredentials(api_key=SecretStr(KEY), model="test/model"),
        timeout=5,
        post=post,
        sleep=waits.append,
    )


def test_success_returns_text_tokens_cost_and_time() -> None:
    post = FakePost((200, ok_body()))

    result = client(post).complete("system", "question")

    assert result.text == "Answer [c1]"
    assert (result.prompt_tokens, result.completion_tokens, result.tokens) == (120, 30, 150)
    assert result.cost == pytest.approx(0.0012)
    assert result.seconds >= 0
    sent = post.calls[0]
    assert sent["headers"]["Authorization"] == f"Bearer {KEY}"  # type: ignore[index]
    assert sent["body"]["model"] == "test/model"  # type: ignore[index]
    assert sent["body"]["max_tokens"] > 0  # type: ignore[index]


def test_missing_cost_is_none() -> None:
    assert client(FakePost((200, ok_body(cost=None)))).complete("s", "q").cost is None


@pytest.mark.parametrize("failure", [TimeoutError("slow"), (429, b"{}"), (503, b"busy")])
def test_transient_failure_is_retried(failure: tuple[int, bytes] | Exception) -> None:
    sleeps: list[float] = []
    post = FakePost(failure, (200, ok_body()))

    assert client(post, sleeps).complete("s", "q").text == "Answer [c1]"
    assert sleeps == [RETRY_DELAYS[0]]


def test_retries_stop_after_two_with_increasing_delay() -> None:
    sleeps: list[float] = []
    post = FakePost((500, b""), (502, b""), (503, b""), (200, ok_body()))

    with pytest.raises(LLMError, match="after 3 attempts"):
        client(post, sleeps).complete("s", "q")
    assert len(post.calls) == 3
    assert sleeps == list(RETRY_DELAYS)
    assert sleeps[0] < sleeps[1]


@pytest.mark.parametrize("status", [400, 401, 402, 403, 404])
def test_permanent_failure_is_not_retried(status: int) -> None:
    post = FakePost((status, b'{"error": {"message": "nope"}}'), (200, ok_body()))

    with pytest.raises(LLMError, match=f"HTTP {status}") as err:
        client(post).complete("s", "q")
    assert len(post.calls) == 1
    assert KEY not in str(err.value)


def test_error_inside_a_200_response_uses_its_code() -> None:
    post = FakePost((200, b'{"error": {"code": 502, "message": "upstream"}}'), (200, ok_body()))

    assert client(post).complete("s", "q").text == "Answer [c1]"
    assert len(post.calls) == 2


@pytest.mark.parametrize(
    "raw",
    [b"not json", b"[]", b"{}", b'{"choices": []}', b'{"choices": [{"message": {}}]}'],
)
def test_malformed_response_is_an_error(raw: bytes) -> None:
    with pytest.raises(LLMError, match="malformed"):
        client(FakePost((200, raw))).complete("s", "q")


def test_empty_answer_is_an_error() -> None:
    with pytest.raises(LLMError, match="empty"):
        client(FakePost((200, ok_body(text="  ")))).complete("s", "q")


def test_prompt_limits_are_checked_before_calling() -> None:
    post = FakePost()
    with pytest.raises(LLMError, match="longer than"):
        client(post).complete("s", "x" * MAX_PROMPT_CHARS)
    with pytest.raises(LLMError, match="empty"):
        client(post).complete("s", " ")
    assert post.calls == []


def test_missing_key_gives_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="OPENROUTER_API_KEY"):
        OpenRouterClient.from_settings(load_settings(env_file=None))


def test_usage_is_logged_without_key_or_prompt(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="rag.llm")

    client(FakePost((429, b""), (200, ok_body()))).complete("system", "secret question text")

    log = caplog.text
    assert "prompt_tokens=120" in log and "attempts=2" in log
    assert KEY not in log and "secret question text" not in log


def test_truncated_response_is_retried_then_reported() -> None:
    def post(url: str, headers: dict[str, str], body: bytes, timeout: float) -> tuple[int, bytes]:
        raise http.client.IncompleteRead(b"")

    credentials = LLMCredentials(api_key=SecretStr("k"), model="m")
    client = OpenRouterClient(credentials, 1.0, post=post, sleep=lambda _s: None)
    with pytest.raises(LLMError, match="3 attempts"):
        client.complete("system", "user")


def test_describe_image_sends_a_data_url() -> None:
    post = FakePost((200, ok_body("A cat.")))

    assert client(post).describe_image("system", b"\xff\xd8jpeg").text == "A cat."

    part = post.calls[0]["body"]["messages"][1]["content"][0]  # type: ignore[index]
    assert part["image_url"]["url"].startswith("data:image/jpeg;base64,/9hq")
