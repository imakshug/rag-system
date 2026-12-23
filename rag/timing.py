"""Seconds spent in each step of a request, collected for one log line.

    with timed("ask"):          # logs "ask status=ok seconds=4.10 vector=0.05 model=2.90"
        with step("model"): ...

Only names and numbers are logged: never questions, document text or IDs.
"""

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

logger = logging.getLogger(__name__)

_steps: ContextVar[dict[str, float] | None] = ContextVar("steps", default=None)


@contextmanager
def step(name: str) -> Iterator[None]:
    """Add the time spent inside to the surrounding `timed` request, if there is one."""
    started = time.perf_counter()
    try:
        yield
    finally:
        steps = _steps.get()
        if steps is not None:
            steps[name] = steps.get(name, 0.0) + time.perf_counter() - started


@contextmanager
def timed(request: str) -> Iterator[None]:
    """Log one line with the total time and every step inside, also when it fails."""
    steps: dict[str, float] = {}
    token = _steps.set(steps)
    started = time.perf_counter()
    status = "ok"
    try:
        yield
    except BaseException as err:
        status = type(err).__name__
        raise
    finally:
        _steps.reset(token)
        parts = {"seconds": time.perf_counter() - started, **steps}
        values = " ".join(f"{name}={seconds:.2f}" for name, seconds in parts.items())
        logger.info("%s status=%s %s", request, status, values)
