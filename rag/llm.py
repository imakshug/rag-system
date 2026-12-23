"""The only module that calls the model provider (OpenRouter).

`OpenRouterClient.complete(system, user)` sends one chat request and returns a
`Completion`; `stream(system, user, on_text)` also hands over the text as it is written;
`describe_image(system, jpeg)` sends one image. Timeouts, rate limits and
server errors are retried at most twice with increasing delay, a stream only before its
first text; permanent errors (bad key, bad request) fail at once. Errors never contain the
key or the prompt.
"""

import base64
import http.client
import json
import logging
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from rag.config import LLMCredentials, Settings

API_URL = "https://openrouter.ai/api/v1/chat/completions"
MAX_PROMPT_CHARS = 30_000  # about 7,500 tokens: the system prompt plus a few chunks
MAX_OUTPUT_TOKENS = 2_000  # the model's thinking counts too; at 700 it could leave no answer
RETRY_DELAYS = (1.0, 2.0)  # at most two retries, increasing delay
RETRYABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """The model call failed; the message is safe to show to users."""


class _Retryable(Exception):
    """Internal: a failure worth another attempt."""


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int
    cost: float | None  # US dollars, when the provider reports it
    seconds: float

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLM(Protocol):
    def complete(self, system: str, user: str) -> Completion: ...


@runtime_checkable
class StreamingLLM(LLM, Protocol):
    def stream(self, system: str, user: str, on_text: Callable[[str], None]) -> Completion: ...


class VisionLLM(Protocol):
    def describe_image(self, system: str, jpeg: bytes) -> Completion: ...


# (url, headers, body, timeout) -> (HTTP status, response body)
Post = Callable[[str, dict[str, str], bytes, float], tuple[int, bytes]]
# The same request -> (HTTP status, response lines as they arrive)
OpenStream = Callable[
    [str, dict[str, str], bytes, float], AbstractContextManager[tuple[int, Iterable[bytes]]]
]


def _post(url: str, headers: dict[str, str], body: bytes, timeout: float) -> tuple[int, bytes]:
    # Only ever called with the fixed https API_URL, so the scheme audit does not apply.
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")  # noqa: S310
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            return response.status, response.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()


@contextmanager
def _open_stream(
    url: str, headers: dict[str, str], body: bytes, timeout: float
) -> Iterator[tuple[int, Iterable[bytes]]]:
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")  # noqa: S310
    try:
        response = urllib.request.urlopen(request, timeout=timeout)  # noqa: S310
    except urllib.error.HTTPError as err:
        response = err  # also a readable response
    with response:
        yield response.status, response


class OpenRouterClient:
    def __init__(
        self,
        credentials: LLMCredentials,
        timeout: float,
        post: Post = _post,
        sleep: Callable[[float], None] = time.sleep,
        open_stream: OpenStream = _open_stream,
    ) -> None:
        self.model = credentials.model
        self._key = credentials.api_key
        self._timeout = timeout
        self._post = post
        self._sleep = sleep
        self._open_stream = open_stream

    @classmethod
    def from_settings(cls, settings: Settings) -> "OpenRouterClient":
        return cls(settings.require_llm(), settings.request_timeout_seconds)

    def complete(self, system: str, user: str) -> Completion:
        _check_prompt(system, user)
        return self._send(system, user)

    def stream(self, system: str, user: str, on_text: Callable[[str], None]) -> Completion:
        """Like `complete`, and calls `on_text` with each piece as it arrives.

        An exception raised by `on_text` stops the call and reaches the caller.
        """
        _check_prompt(system, user)
        extra = {"stream": True, "stream_options": {"include_usage": True}}
        body = self._body(system, user) | extra
        return self._retry(lambda: self._attempt_stream(body, on_text))

    def describe_image(self, system: str, jpeg: bytes) -> Completion:
        url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
        return self._send(system, [{"type": "image_url", "image_url": {"url": url}}])

    def _body(self, system: str, content: str | list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
            "max_tokens": MAX_OUTPUT_TOKENS,
            "temperature": 0,
        }

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._key.get_secret_value()}",
            "Content-Type": "application/json",
        }

    def _send(self, system: str, content: str | list[dict[str, Any]]) -> Completion:
        body = json.dumps(self._body(system, content)).encode()
        return self._retry(lambda: self._attempt(body))

    def _retry(self, attempt_call: Callable[[], dict[str, Any]]) -> Completion:
        started = time.perf_counter()
        for attempt, delay in enumerate((*RETRY_DELAYS, None), start=1):
            try:
                data = attempt_call()
            except _Retryable as err:
                if delay is None:
                    raise LLMError(
                        f"The model call failed after {attempt} attempts: {err}"
                    ) from err
                logger.warning("Model call attempt %d failed (%s); retrying.", attempt, err)
                self._sleep(delay)
                continue
            completion = _parse(data, time.perf_counter() - started)
            logger.info(
                "model=%s attempts=%d prompt_tokens=%d completion_tokens=%d cost=%s seconds=%.2f",
                self.model,
                attempt,
                completion.prompt_tokens,
                completion.completion_tokens,
                completion.cost,
                completion.seconds,
            )
            return completion
        raise AssertionError("unreachable")

    def _attempt(self, body: bytes) -> dict[str, Any]:
        try:
            status, raw = self._post(API_URL, self._headers(), body, self._timeout)
        # HTTPException covers a response cut off mid-body, which is not an OSError.
        except (TimeoutError, urllib.error.URLError, OSError, http.client.HTTPException) as err:
            raise _Retryable(f"network error ({type(err).__name__})") from err
        try:
            data = json.loads(raw)
        except ValueError:
            data = None
        return _checked(status, data)

    def _attempt_stream(
        self, request: dict[str, Any], on_text: Callable[[str], None]
    ) -> dict[str, Any]:
        """One streamed reply, returned in the shape of a normal one."""
        parts: list[str] = []
        usage: dict[str, Any] = {}
        deadline = time.monotonic() + self._timeout
        body = json.dumps(request).encode()
        try:
            with self._open_stream(API_URL, self._headers(), body, self._timeout) as opened:
                status, lines = opened
                if status != 200:
                    _checked(status, None)
                for line in lines:
                    # The socket timeout only covers one read, not a reply that trickles.
                    if time.monotonic() > deadline:
                        raise TimeoutError
                    event = line.strip()
                    if not event.startswith(b"data:"):
                        continue  # blank lines and keep-alive comments
                    payload = event.removeprefix(b"data:").strip()
                    if payload == b"[DONE]":
                        return {
                            "choices": [{"message": {"content": "".join(parts)}}],
                            "usage": usage,
                        }
                    data = _checked(status, json.loads(payload))
                    usage = data.get("usage") or usage
                    for choice in data.get("choices") or []:
                        if text := (choice.get("delta") or {}).get("content"):
                            parts.append(text)
                            on_text(text)
            raise _Retryable("the reply was cut off")
        except _Retryable as err:
            reason = err
        except (TimeoutError, urllib.error.URLError, OSError, http.client.HTTPException) as err:
            reason = _Retryable(f"network error ({type(err).__name__})")
        except (ValueError, AttributeError, TypeError) as err:
            raise LLMError("The model provider returned a malformed response.") from err
        if parts:  # part of the answer is already on the user's screen
            raise LLMError("The model stopped in the middle of its answer.") from reason
        raise reason


def _check_prompt(system: str, user: str) -> None:
    if not user.strip():
        raise LLMError("The prompt is empty.")
    if len(system) + len(user) > MAX_PROMPT_CHARS:
        raise LLMError(f"The prompt is longer than {MAX_PROMPT_CHARS} characters.")


def _checked(status: int, data: Any) -> dict[str, Any]:
    """`data` if the provider reports success, else the matching error."""
    error = data.get("error") if isinstance(data, dict) else None
    if isinstance(error, dict) and isinstance(error.get("code"), int):
        status = error["code"]  # OpenRouter can report errors inside a 200 response
    if status in RETRYABLE_STATUS:
        raise _Retryable(f"HTTP {status}")
    if status != 200 or error is not None:
        raise LLMError(f"The model provider refused the request (HTTP {status}).")
    if not isinstance(data, dict):
        raise LLMError("The model provider returned a malformed response.")
    return data


def _parse(data: dict[str, Any], seconds: float) -> Completion:
    try:
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        cost = usage.get("cost")
        cost = float(cost) if cost is not None else None
    except (KeyError, IndexError, TypeError, ValueError) as err:
        raise LLMError("The model provider returned a malformed response.") from err
    if not isinstance(text, str) or not text.strip():
        raise LLMError("The model returned an empty answer.")
    return Completion(text.strip(), prompt_tokens, completion_tokens, cost, seconds)
