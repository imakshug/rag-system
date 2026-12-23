"""Phase 5 tests: the OpenRouter client, with a fake transport (no network)."""

import http.client
import json
import logging
from collections.abc import Iterable, Iterator
from contextlib import contextmanager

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


def sse(*texts: str, end: bytes = b"data: [DONE]\n") -> list[bytes]:
    lines = [b": OPENROUTER PROCESSING\n", b"\n"]
    for text in texts:
        chunk = {"choices": [{"delta": {"content": text}}]}
        lines += [b"data: " + json.dumps(chunk).encode() + b"\n", b"\n"]
    usage = {"prompt_tokens": 120, "completion_tokens": 30, "cost": 0.0012}
    return [*lines, b"data: " + json.dumps({"choices": [], "usage": usage}).encode(), end]


def streaming(
    *replies: tuple[int, Iterable[bytes]] | Exception, waits: list[float] | None = None
) -> tuple[OpenRouterClient, list[dict[str, object]]]:
    queue, sent = list(replies), []

    @contextmanager
    def open_stream(
        url: str, headers: dict[str, str], body: bytes, timeout: float
    ) -> Iterator[tuple[int, Iterable[bytes]]]:
        sent.append(json.loads(body))
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        yield reply

    credentials = LLMCredentials(api_key=SecretStr(KEY), model="test/model")
    sleep = (waits if waits is not None else []).append
    return OpenRouterClient(credentials, 5, sleep=sleep, open_stream=open_stream), sent


def test_stream_hands_over_text_and_returns_the_whole_completion() -> None:
    llm, sent = streaming((200, sse("Use ", "braces.")))
    pieces: list[str] = []

    result = llm.stream("s", "q", pieces.append)

    assert pieces == ["Use ", "braces."]
    assert (result.text, result.tokens, result.cost) == ("Use braces.", 150, 0.0012)
    assert sent[0]["stream"] is True


@pytest.mark.parametrize(
    "failure",
    [
        TimeoutError("slow"),
        (503, []),
        (200, [b'data: {"error": {"code": 502}}']),
        (200, sse(end=b"")),  # cut off before any text
    ],
)
def test_stream_is_retried_before_the_first_text(
    failure: tuple[int, Iterable[bytes]] | Exception,
) -> None:
    waits: list[float] = []
    llm, sent = streaming(failure, (200, sse("ok")), waits=waits)
    assert llm.stream("s", "q", lambda _t: None).text == "ok"
    assert len(sent) == 2 and waits == [RETRY_DELAYS[0]]


@pytest.mark.parametrize("end", [b"", b'data: {"error": {"code": 502, "message": "x"}}'])
def test_stream_cut_after_the_first_text_is_an_error_not_a_retry(end: bytes) -> None:
    llm, sent = streaming((200, sse("half an ans", end=end)), (200, sse("ok")))
    with pytest.raises(LLMError, match="middle of its answer"):
        llm.stream("s", "q", lambda _t: None)
    assert len(sent) == 1


def test_stream_stops_when_the_receiver_raises() -> None:
    class GoneError(Exception):
        pass

    def on_text(_text: str) -> None:
        raise GoneError

    llm, sent = streaming((200, sse("a", "b")), (200, sse("ok")))
    with pytest.raises(GoneError):
        llm.stream("s", "q", on_text)
    assert len(sent) == 1


@pytest.mark.parametrize(
    ("reply", "message"),
    [((401, []), "HTTP 401"), ((200, [b"data: not json"]), "malformed"), ((200, sse()), "empty")],
)
def test_stream_permanent_failures(reply: tuple[int, Iterable[bytes]], message: str) -> None:
    llm, sent = streaming(reply)
    with pytest.raises(LLMError, match=message):
        llm.stream("s", "q", lambda _t: None)
    assert len(sent) == 1


def test_stream_that_trickles_past_the_timeout_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = iter([0.0, 1.0, 1.0, 1.0, 1.0, 99.0])
    monkeypatch.setattr("rag.llm.time.monotonic", lambda: next(clock))
    llm, _ = streaming((200, sse("a", "b", "c")))
    with pytest.raises(LLMError, match="middle of its answer"):
        llm.stream("s", "q", lambda _t: None)
