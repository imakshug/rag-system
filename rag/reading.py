"""Reads uploaded documents in the background, one at a time, and reports progress.

shortcut: jobs live in this process, so a restart loses the ones still being read (the
client gets "not found" and uploads again) and every instance has its own queue; move
the jobs to a shared queue before running more than one instance.
"""

import contextlib
import logging
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from rag.document_store import StorageError
from rag.embedding import EmbeddingError
from rag.parsing import UploadError
from rag.uploads import (
    DocumentNotFoundError,
    ImageModelError,
    UploadCancelledError,
    UploadResult,
    Uploads,
    safe_filename,
)

MAX_UNFINISHED = 5  # each holds its file, up to MAX_UPLOAD_BYTES, in memory
KEEP_FINISHED_SECONDS = 3600.0

logger = logging.getLogger(__name__)


class QueueFullError(RuntimeError):
    """Too many documents are waiting to be read. Safe to show to users."""


@dataclass
class Reading:
    document_id: str
    filename: str
    started: bool = False
    done: int = 0  # sections indexed
    total: int = 0  # 0 until the text is extracted
    version: int = 0  # goes up with every change above, so a client can wait for the next
    result: UploadResult | None = None
    error: str | None = None
    finished_at: float | None = None
    cancelled: threading.Event = field(default_factory=threading.Event)


class ReadingQueue:
    def __init__(self, uploads: Uploads) -> None:
        self._uploads = uploads
        self._jobs: dict[str, Reading] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reading")

    def submit(self, filename: str, data: bytes) -> Reading:
        job = Reading(secrets.token_urlsafe(16), safe_filename(filename))
        now = time.monotonic()
        with self._lock:
            self._jobs = {
                i: j
                for i, j in self._jobs.items()
                if j.finished_at is None or now - j.finished_at < KEEP_FINISHED_SECONDS
            }
            if sum(j.finished_at is None for j in self._jobs.values()) >= MAX_UNFINISHED:
                raise QueueFullError(
                    "Several documents are already being read. Try again in a few minutes."
                )
            self._jobs[job.document_id] = job
        self._pool.submit(self._read, job, filename, data)
        return job

    def get(self, document_id: str) -> Reading | None:
        with self._lock:
            return self._jobs.get(document_id)

    def cancel(self, document_id: str) -> bool:
        """Forget a document; if it is still being read, stop at the next batch."""
        with self._lock:
            job = self._jobs.get(document_id)
            if job is None:
                return False
            job.cancelled.set()
            if job.finished_at is not None:
                del self._jobs[document_id]
            return True

    def close(self) -> None:
        with self._lock:
            for job in self._jobs.values():
                job.cancelled.set()
        self._pool.shutdown(cancel_futures=True)

    def _read(self, job: Reading, filename: str, data: bytes) -> None:
        def progress(done: int, total: int) -> None:
            if job.cancelled.is_set():
                raise UploadCancelledError
            job.done, job.total = done, total
            job.version += 1  # only this thread writes it

        job.started = True
        try:
            progress(0, 0)
            job.result = self._uploads.add(filename, data, job.document_id, progress)
        except UploadCancelledError:
            pass
        except (UploadError, ImageModelError, StorageError, EmbeddingError) as err:
            job.error = str(err)  # written to be shown to users
        except Exception:
            logger.exception("Reading an upload failed.")
            job.error = "Something went wrong while reading this file."
        with self._lock:
            job.finished_at = time.monotonic()
            cancelled = job.cancelled.is_set()
            if cancelled:
                self._jobs.pop(job.document_id, None)
        # Cancelled after the last progress check: the document was stored anyway.
        if cancelled and job.result is not None:
            # Already gone, or it expires like any unused document.
            with contextlib.suppress(DocumentNotFoundError, StorageError):
                self._uploads.delete(job.document_id)
