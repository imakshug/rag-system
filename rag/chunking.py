"""Heading-aware Markdown chunking. Pure functions: no file or network access.

Every chunk is an exact slice of the normalized document body, so quotes taken
from the source file can always be found in the chunk that contains them.
"""

import bisect
import hashlib
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from rag.models import Chunk

# Any indentation: fenced code inside list items is indented by four or more spaces.
_FENCE_OPEN = re.compile(r"^[ \t]*(`{3,}|~{3,})")
_HEADING = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?))?[ \t]*$")
_CLOSING_HASHES = re.compile(r"(?:^|[ \t]+)#+$")
_ANCHOR = re.compile(r"[ \t]*\{[ \t]*#[^}]*\}$")
_BOX_OPEN = re.compile(r"^/{3,}[ \t]*\S")  # "/// note", "//// tab | Python"
_BOX_CLOSE = re.compile(r"^/{3,}[ \t]*$")
_FRONT_MATTER = re.compile(r"\A---\n.*?\n---[ \t]*(?:\n|\Z)", re.DOTALL)

HEADING_SEPARATOR = " > "

CHUNKING_VERSION = 1
"""Change this whenever chunk boundaries, text or headings would come out differently,
so indexes built by the old code are detected and rebuilt."""


@dataclass(frozen=True)
class PreparedDocument:
    """A document after normalization, with any front matter split off."""

    body: str
    front_matter: str


@dataclass(frozen=True)
class Section:
    """Text under one heading: `body[start:end]`, including the heading line."""

    heading: str
    start: int
    end: int


@dataclass(frozen=True)
class _Line:
    start: int
    blank: bool
    in_block: bool  # inside a code fence or a /// box


def prepare_document(raw: str) -> PreparedDocument:
    """Remove a byte-order mark, unify line endings and split off YAML front matter."""
    text = raw.removeprefix("﻿").replace("\r\n", "\n").replace("\r", "\n")
    match = _FRONT_MATTER.match(text)
    if match is None:
        return PreparedDocument(body=text, front_matter="")
    return PreparedDocument(body=text[match.end() :], front_matter=match.group(0))


def _clean_heading(raw: str) -> str:
    title = _CLOSING_HASHES.sub("", raw.strip())
    return _ANCHOR.sub("", title).strip()


def _scan(text: str) -> tuple[list[_Line], list[tuple[int, int, str]]]:
    """Return per-line structure and the headings (offset, level, title) outside code."""
    lines: list[_Line] = []
    headings: list[tuple[int, int, str]] = []
    fence: str | None = None
    box_depth = 0
    offset = 0
    for raw_line in text.split("\n"):
        stripped = raw_line.strip()
        in_block = fence is not None or box_depth > 0
        lines.append(_Line(start=offset, blank=not stripped, in_block=in_block))

        if fence is not None:
            if stripped.startswith(fence) and set(stripped) == {fence[0]}:
                fence = None
        elif match := _FENCE_OPEN.match(raw_line):
            fence = match.group(1)
        elif _BOX_CLOSE.match(raw_line):
            box_depth = max(0, box_depth - 1)
        elif _BOX_OPEN.match(raw_line):
            box_depth += 1
        elif match := _HEADING.match(raw_line):
            headings.append((offset, len(match.group(1)), _clean_heading(match.group(2) or "")))

        offset += len(raw_line) + 1
    return lines, headings


def split_sections(body: str) -> list[Section]:
    """Split a document at its headings.

    A heading with no text of its own is merged into the following section, so it
    is kept as context instead of becoming a chunk on its own.
    """
    return _sections(body, _scan(body)[1])


def _sections(body: str, headings: list[tuple[int, int, str]]) -> list[Section]:
    sections: list[Section] = []
    first = headings[0][0] if headings else len(body)
    if body[:first].strip():
        sections.append(Section(heading="", start=0, end=first))

    stack: list[tuple[int, str]] = []
    pending_start: int | None = None
    for index, (offset, level, title) in enumerate(headings):
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        end = headings[index + 1][0] if index + 1 < len(headings) else len(body)
        heading_line_end = body.find("\n", offset, end)
        has_text = heading_line_end != -1 and bool(body[heading_line_end:end].strip())
        is_last = index + 1 == len(headings)
        if not has_text and not is_last:
            pending_start = offset if pending_start is None else pending_start
            continue
        path = HEADING_SEPARATOR.join(t for _, t in stack if t)
        start = offset if pending_start is None else pending_start
        sections.append(Section(heading=path, start=start, end=end))
        pending_start = None
    return sections


def _skip_whitespace(text: str, pos: int, end: int) -> int:
    while pos < end and text[pos].isspace():
        pos += 1
    return pos


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    start = _skip_whitespace(text, start, end)
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _best_break(
    text: str, lines: list[_Line], starts: list[int], pos: int, limit: int, size: int
) -> int:
    """Choose where a chunk starting at `pos` should end, at or before `limit`."""
    min_end = pos + max(1, size // 4)
    low = bisect.bisect_right(starts, min_end)
    high = bisect.bisect_right(starts, limit)
    window = range(high - 1, low - 1, -1)

    def after_blank(i: int) -> bool:
        return i > 0 and lines[i - 1].blank

    tiers = (
        lambda i: after_blank(i) and not lines[i].in_block,  # between blocks
        after_blank,  # blank line inside a code block or box
        lambda i: True,  # any line break
    )
    for accept in tiers:
        for i in window:
            if accept(i):
                return lines[i].start
    for i in range(limit - 1, min_end - 1, -1):
        if text[i].isspace():
            return i
    return limit


def _overlap_start(text: str, pos: int, end: int, overlap: int) -> int:
    """Start of the next chunk: up to `overlap` characters back, at a word boundary."""
    if overlap == 0:
        return end
    candidate = max(end - overlap, pos + 1)
    if text[candidate - 1].isspace():
        return candidate
    for i in range(candidate, end):
        if text[i].isspace():
            return i + 1
    return end


def _split_span(
    text: str,
    lines: list[_Line],
    starts: list[int],
    start: int,
    end: int,
    size: int,
    overlap: int,
) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    pos = _skip_whitespace(text, start, end)
    while pos < end:
        fits = end - pos <= size
        stop = end if fits else _best_break(text, lines, starts, pos, pos + size, size)
        a, b = _trim(text, pos, stop)
        if a < b:
            spans.append((a, b))
        if stop >= end:
            break
        pos = _skip_whitespace(text, _overlap_start(text, pos, stop, overlap), end)
    return spans


def _chunk_id(source: str, text: str, occurrence: int) -> str:
    digest = hashlib.sha256(f"{source}\0{occurrence}\0{text}".encode())
    return digest.hexdigest()[:16]


def validate_chunking(chunk_size: int, chunk_overlap: int) -> None:
    """Raise ValueError for chunk settings that cannot work."""
    if chunk_size <= 0:
        raise ValueError("chunk size must be positive")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk overlap must be at least 0 and smaller than chunk size")


def chunk_document(
    source: str,
    body: str,
    chunk_size: int,
    chunk_overlap: int,
    page_starts: Sequence[int] = (),
) -> list[Chunk]:
    """Split a prepared document body into chunks no longer than `chunk_size` characters.

    `page_starts` holds the offset in `body` where each page begins, for documents that
    have pages; it only labels the chunks and never moves their boundaries.

    IDs depend on the source, the chunk text and how often that exact text appeared
    earlier in the same document, so editing one section leaves other chunks' IDs
    unchanged.
    """
    validate_chunking(chunk_size, chunk_overlap)
    lines, headings = _scan(body)
    starts = [line.start for line in lines]
    seen: Counter[str] = Counter()
    chunks: list[Chunk] = []
    for section in _sections(body, headings):
        spans = _split_span(
            body, lines, starts, section.start, section.end, chunk_size, chunk_overlap
        )
        for a, b in spans:
            text = body[a:b]
            chunks.append(
                Chunk(
                    id=_chunk_id(source, text, seen[text]),
                    text=text,
                    source=source,
                    heading=section.heading,
                    position=len(chunks),
                    page=bisect.bisect_right(page_starts, a) or None,
                    page_end=bisect.bisect_right(page_starts, b - 1) or None,
                )
            )
            seen[text] += 1
    return chunks
