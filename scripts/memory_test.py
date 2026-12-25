"""Peak memory of the API container while it reads the largest documents it accepts.

Usage:  python scripts/memory_test.py CONTAINER [--url http://127.0.0.1:8080] [--pages 1000]

Run by .github/workflows/memory.yml. It uploads several PDFs of nearly 30 MB, so that one is
read while the others wait in memory, and searches now and then. Images are the largest the
API decodes. Prints a markdown table; exits 1 if the container was killed or a step failed.
shortcut: no model key, so summaries and image descriptions are not part of the measurement
(they hold text and small JPEGs); check the real peak again after the first deploy.
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zlib
from typing import Any

FILE_BYTES = 29_000_000  # just under the 30 MB the deployed service accepts
IMAGES = 20  # MAX_IMAGES in rag/images.py
WIDTH, HEIGHT = 5000, 5000  # MAX_PIXELS in rag/images.py
WAITING = 3  # more files in the queue behind the one being read
SEARCH_EVERY_SECONDS = 30
MIB = 1024 * 1024
TEXT = "the ferry leaves harbour at dawn when crew cargo and papers are ready to sail"
WORDS = TEXT.split()


def pdf(pages: int, seed: int) -> bytes:
    """A PDF with about 2,400 characters a page and IMAGES large pictures."""
    objects: list[bytes] = []

    def stream(head: str, data: bytes) -> bytes:
        return f"<< {head} /Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream"

    noise = FILE_BYTES // IMAGES - 420_000  # the rest is text and blank pixels
    raw_size = WIDTH * HEIGHT * 3
    for _ in range(IMAGES):
        pixels = zlib.compress(os.urandom(noise) + bytes(raw_size - noise), 1)
        objects.append(
            stream(
                f"/Type /XObject /Subtype /Image /Width {WIDTH} /Height {HEIGHT} "
                "/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode",
                pixels,
            )
        )
    font, tree = IMAGES + 1, IMAGES + 2
    objects += [b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>", b""]
    kids = []
    for page in range(pages):
        lines = [
            f"Rule {seed}.{page}.{n}: "
            + " ".join(WORDS[(page * 7 + n * k) % len(WORDS)] for k in range(1, 13))
            for n in range(30)
        ]
        text = "BT /F1 9 Tf 40 780 Td 12 TL " + " ".join(f"({line}) Tj T*" for line in lines)
        image = f"/Im{page} Do" if page < IMAGES else ""
        objects.append(stream("/Filter /FlateDecode", zlib.compress(f"{text} ET {image}".encode())))
        content = len(objects)
        xobject = f"/XObject << /Im{page} {page + 1} 0 R >>" if image else ""
        objects.append(
            f"<< /Type /Page /Parent {tree} 0 R /MediaBox [0 0 595 842] /Contents {content} 0 R "
            f"/Resources << /Font << /F1 {font} 0 R >> {xobject} >> >>".encode()
        )
        kids.append(f"{len(objects)} 0 R")
    objects[tree - 1] = f"<< /Type /Pages /Count {pages} /Kids [{' '.join(kids)}] >>".encode()
    objects.append(f"<< /Type /Catalog /Pages {tree} 0 R >>".encode())

    out = bytearray(b"%PDF-1.7\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer << /Size %d /Root %d 0 R >>\nstartxref\n%d\n%%%%EOF" % (
        len(objects) + 1,
        len(objects),
        xref,
    )
    return bytes(out)


def parse(text: str) -> tuple[int, int]:
    """From memory.stat and /proc/1/status: bytes the container cannot give back, and the
    same plus the model and library files the API has mapped.

    The page cache is left out: Linux drops it when memory runs short. /tmp is a tmpfs, so
    files written there count, as they do on Cloud Run. Mapped files are read from the
    process, because the container's own count leaves out files that were loaded before it.
    """
    stat = {
        line.split()[0]: int(line.split()[1]) for line in text.splitlines() if line[:1].islower()
    }
    mapped = next(line for line in text.splitlines() if line.startswith("RssFile:")).split()[1]
    private = stat["anon"] + stat["shmem"] + stat.get("kernel", 0)
    return private, private + int(mapped) * 1024


def used(container: str) -> tuple[int, int]:
    files = ["/sys/fs/cgroup/memory.stat", "/proc/1/status"]  # 1: the API itself
    return parse(
        subprocess.run(  # noqa: S603
            ["docker", "exec", container, "cat", *files],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout
    )


class Sampler(threading.Thread):
    def __init__(self, container: str) -> None:
        super().__init__(daemon=True)
        self.container = container
        self.phase = "Models loaded, nothing to do"
        self.peaks: dict[str, tuple[int, int]] = {}
        self.missed = 0
        self.stop = threading.Event()

    def run(self) -> None:
        while not self.stop.is_set():
            phase = self.phase
            try:
                now = used(self.container)
            except (subprocess.SubprocessError, KeyError, ValueError, StopIteration):
                self.missed += 1
            else:
                old = self.peaks.get(phase, (0, 0))
                self.peaks[phase] = (max(old[0], now[0]), max(old[1], now[1]))
            self.stop.wait(0.5)


class Api:
    def __init__(self, url: str) -> None:
        self.url = url

    def call(
        self, path: str, data: bytes | None = None, method: str = "GET", kind: str = ""
    ) -> Any:
        # The API takes the last forwarded address as the client; a new one each time keeps
        # the rate limits out of the measurement.
        client = str(uuid.uuid4())
        headers = {"X-Forwarded-For": client, **({"Content-Type": kind} if kind else {})}
        request = urllib.request.Request(  # noqa: S310
            self.url + path, data=data, method=method, headers=headers
        )
        with urllib.request.urlopen(request, timeout=300) as response:  # noqa: S310
            body = response.read()
        return (
            json.loads(body)
            if body and "json" in response.headers.get("Content-Type", "")
            else body
        )

    def upload(self, name: str, data: bytes) -> str:
        edge = uuid.uuid4().hex
        head = f'--{edge}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n\r\n'
        body = head.encode() + data + f"\r\n--{edge}--\r\n".encode()
        kind = f"multipart/form-data; boundary={edge}"
        return str(self.call("/documents", body, "POST", kind)["document_id"])

    def search(self, document_id: str | None) -> None:
        params = {"q": "When does the ferry leave the harbour?"}
        if document_id:
            params["document_id"] = document_id
        self.call(f"/search?{urllib.parse.urlencode(params)}")


def follow(api: Api, document_id: str, sampler: Sampler) -> dict[str, Any]:
    seen = ""
    while True:
        body: dict[str, Any] = api.call(f"/documents/{document_id}{seen}")
        if body["status"] == "failed":
            raise RuntimeError(f"the document was not read: {body['error']}")
        if body["status"] == "ready":
            return body
        if body["total"]:
            sampler.phase = "Indexing sections, files waiting, searches"
            print(f"{body['done']} of {body['total']} sections", flush=True)
        seen = f"?seen={body['version']}"


def measure(api: Api, sampler: Sampler, pages: int) -> str:
    files = [pdf(pages, seed) for seed in range(WAITING + 1)]
    print(f"Files of {len(files[0]) / 1e6:.1f} MB, {pages} pages.", flush=True)
    time.sleep(2)  # a few idle samples
    done = threading.Event()
    failures: list[str] = []

    def keep_searching() -> None:
        while True:
            try:
                api.search(None)
            except (OSError, urllib.error.HTTPError) as err:
                failures.append(str(err))
            # Searches take the CPU from the reading, which then would not finish in time.
            if done.wait(SEARCH_EVERY_SECONDS):
                return

    searching = threading.Thread(target=keep_searching, daemon=True)
    documents: list[str] = []
    try:
        sampler.phase = "Uploading and getting the text and images out"
        searching.start()
        start = time.monotonic()
        documents += [api.upload(f"book{n}.pdf", data) for n, data in enumerate(files)]
        result = follow(api, documents[0], sampler)
        seconds = time.monotonic() - start
        sampler.phase = "Searching the finished document and opening its file"
        for _ in range(5):
            api.search(documents[0])
        api.call(f"/documents/{documents[0]}/file")
        time.sleep(1)
    finally:
        done.set()
        for document_id in documents:
            try:
                api.call(f"/documents/{document_id}", method="DELETE")
            except OSError as err:
                print(f"Not deleted: {err}", flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} searches failed, the first with: {failures[0]}")
    return f"{pages} pages, {result['chunks']} sections, read in {seconds / 60:.1f} minutes."


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("container")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--pages", type=int, default=1000)
    args = parser.parse_args()

    sampler = Sampler(args.container)
    sampler.start()
    error = ""
    summary = ""
    try:
        summary = measure(Api(args.url), sampler, args.pages)
    except (OSError, RuntimeError) as err:
        error = f"{type(err).__name__}: {err}"
    sampler.stop.set()
    sampler.join()

    print("\n| Step | Peak | Peak with mapped files |\n|---|---|---|")
    for phase, (private, mapped) in sampler.peaks.items():
        print(f"| {phase} | {private / MIB:.0f} MiB | {mapped / MIB:.0f} MiB |")
    print(f"\n{summary or 'Not finished.'} Samples missed: {sampler.missed}.")
    if error:
        print(f"\n**Failed:** {error}")
    return 1 if error or not sampler.peaks else 0


if __name__ == "__main__":
    sys.exit(main())
