"""Background reading: progress, one at a time, the queue limit and cancelling."""

import threading
import time
from collections.abc import Callable, Sequence

import pytest
from fakes import FakeDocumentStore, FakeEmbedder

from rag.reading import MAX_UNFINISHED, QueueFullError, ReadingQueue
from rag.uploads import EMBED_BATCH, Uploads

LONG = "\n\n".join(f"Paragraph {i} " + "word " * 15 for i in range(EMBED_BATCH + 5)).encode()


class GatedEmbedder(FakeEmbedder):
    """Blocks before the second batch until the test opens the gate."""

    def __init__(self) -> None:
        super().__init__()
        self.gate = threading.Event()

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if self.embedded:
            assert self.gate.wait(10)
        return super().embed_documents(texts)


def wait(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.005)


def make(embedder: FakeEmbedder) -> tuple[ReadingQueue, FakeDocumentStore]:
    store = FakeDocumentStore()
    return ReadingQueue(Uploads(store, embedder, 100, 0)), store


def test_reports_progress_then_the_result() -> None:
    embedder = GatedEmbedder()
    queue, store = make(embedder)
    job = queue.submit("long.txt", LONG)
    wait(lambda: job.done == EMBED_BATCH)
    assert job.total > EMBED_BATCH and job.result is None and store.documents == {}
    embedder.gate.set()
    wait(lambda: job.result is not None)
    assert job.result is not None and job.result.chunks == job.total == job.done
    assert set(store.documents) == {job.document_id}
    queue.close()


def test_queue_is_bounded_and_reads_one_at_a_time() -> None:
    embedder = GatedEmbedder()
    queue, _ = make(embedder)
    jobs = [queue.submit("long.txt", LONG) for _ in range(MAX_UNFINISHED)]
    wait(lambda: jobs[0].done > 0)
    assert not jobs[1].started
    with pytest.raises(QueueFullError):
        queue.submit("long.txt", LONG)
    embedder.gate.set()
    wait(lambda: all(j.finished_at is not None for j in jobs))
    queue.submit("long.txt", LONG)
    queue.close()


def test_cancelling_stops_at_the_next_batch_and_stores_nothing() -> None:
    embedder = GatedEmbedder()
    queue, store = make(embedder)
    job = queue.submit("long.txt", LONG)
    wait(lambda: job.done > 0)
    assert queue.cancel(job.document_id)
    embedder.gate.set()
    wait(lambda: queue.get(job.document_id) is None)
    assert store.documents == {} and job.error is None
    assert not queue.cancel(job.document_id)
    queue.close()


def test_cancelling_while_it_is_being_stored_deletes_it() -> None:
    class SlowStore(FakeDocumentStore):
        def add(self, document_id: str, *args: object, **kwargs: object) -> None:
            assert queue.cancel(document_id)
            super().add(document_id, *args, **kwargs)  # type: ignore[arg-type]

    store = SlowStore()
    queue = ReadingQueue(Uploads(store, FakeEmbedder(), 100, 0))
    queue.submit("a.txt", b"hello")
    queue.close()
    assert store.documents == {}


def test_unexpected_errors_are_reported_without_details(caplog: pytest.LogCaptureFixture) -> None:
    queue, _ = make(FakeEmbedder(fail_after=0))
    job = queue.submit("a.txt", b"hello")
    wait(lambda: job.finished_at is not None)
    assert job.error == "Something went wrong while reading this file."
    assert "simulated embedding failure" in caplog.text
    queue.close()
