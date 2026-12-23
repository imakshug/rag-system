"""Phase 2 tests: document preparation, heading-aware sections and chunk splitting."""

import re

import pytest
from pydantic import ValidationError

from rag.chunking import chunk_document, prepare_document, split_sections
from rag.models import Chunk


def assert_no_text_lost(body: str, chunks: list[Chunk]) -> None:
    """Every non-whitespace character of `body` is inside at least one chunk."""
    covered = [False] * len(body)
    search_from = 0
    for chunk in chunks:
        start = body.find(chunk.text, search_from)
        assert start != -1, f"chunk {chunk.position} is not an exact slice of the body"
        for i in range(start, start + len(chunk.text)):
            covered[i] = True
        search_from = start + 1
    missing = [i for i, ch in enumerate(body) if not ch.isspace() and not covered[i]]
    assert not missing, (
        f"text lost at offsets {missing[:5]}: {body[missing[0] : missing[0] + 40]!r}"
    )


def unique_token(length: int) -> str:
    """A string with no whitespace and no repeating pattern, so slices are unambiguous."""
    return "".join(f"{i:05d}" for i in range(length // 5 + 1))[:length]


def paragraph(prefix: str) -> str:
    """About 800 characters of words that appear nowhere else in the document."""
    return " ".join(f"{prefix}{i}" for i in range(110))


def long_document() -> str:
    # Every piece of text is unique, so a chunk's position in the body is unambiguous.
    code = "```python\n" + "\n".join(f"x{i} = {i}  # comment {i}" for i in range(30)) + "\n```"
    return (
        "Intro text before any heading.\n\n"
        f"# Title {{ #title }}\n\n{paragraph('t')}\n\n{code}\n\n"
        f"## Part A\n\n{paragraph('a')}\n\n- item one\n- item two\n\n"
        f"## Part B\n\n{unique_token(1500)}\n\n{paragraph('b')}\n"
    )


# --- prepare_document ---------------------------------------------------------


def test_prepare_removes_bom_and_unifies_line_endings() -> None:
    doc = prepare_document("﻿# A\r\nline one\rline two\r\n")

    assert doc.body == "# A\nline one\nline two\n"
    assert doc.front_matter == ""


def test_prepare_splits_front_matter() -> None:
    doc = prepare_document("---\nhide:\n  - navigation\n---\n\n# Title\n")

    assert doc.front_matter == "---\nhide:\n  - navigation\n---\n"
    assert doc.body == "\n# Title\n"


@pytest.mark.parametrize(
    "raw",
    [
        "# Title\n\n---\n\nnot front matter\n",  # rule later in the file
        "---\nnever closed\n# Title\n",  # unclosed block stays in the body
    ],
)
def test_prepare_keeps_text_that_is_not_front_matter(raw: str) -> None:
    doc = prepare_document(raw)

    assert doc.front_matter == ""
    assert doc.body == raw


# --- sections and headings -----------------------------------------------------


def test_heading_path_and_anchor_removal() -> None:
    body = (
        "# Request Files { #request-files }\n\nIntro.\n\n"
        "## Import `File` { #import-file }\n\nImport it.\n\n"
        "### Deeper ###\n\nDetail.\n\n"
        "## Next\n\nMore.\n"
    )

    headings = [s.heading for s in split_sections(body)]

    assert headings == [
        "Request Files",
        "Request Files > Import `File`",
        "Request Files > Import `File` > Deeper",
        "Request Files > Next",
    ]


def test_hash_inside_title_is_kept() -> None:
    assert split_sections("# Using C#\n\ntext\n")[0].heading == "Using C#"


@pytest.mark.parametrize(
    "code_block",
    [
        "```bash\n# not a heading\n```",
        "~~~\n# not a heading\n~~~",
        "* list item\n\n    ```console\n    # not a heading\n    ```",  # fence inside a list
        "````\n```\n# not a heading\n```\n````",  # longer fence containing a shorter one
    ],
)
def test_hash_lines_inside_code_blocks_are_not_headings(code_block: str) -> None:
    body = f"# Real\n\n{code_block}\n\nafter\n"

    sections = split_sections(body)

    assert [s.heading for s in sections] == ["Real"]


def test_heading_without_text_is_merged_into_next_section() -> None:
    body = "# Tutorial\n\n## First Steps\n\nHello.\n"

    sections = split_sections(body)

    assert len(sections) == 1
    assert sections[0].heading == "Tutorial > First Steps"
    assert body[sections[0].start : sections[0].end].startswith("# Tutorial")


def test_last_heading_without_text_is_kept() -> None:
    chunks = chunk_document("a.md", "# A\n\ntext\n\n## Empty end\n", 800, 100)

    assert chunks[-1].text == "## Empty end"
    assert chunks[-1].heading == "A > Empty end"


def test_text_before_first_heading_has_empty_heading() -> None:
    sections = split_sections("Preamble.\n\n# A\n\ntext\n")

    assert [s.heading for s in sections] == ["", "A"]


def test_file_without_headings_is_supported() -> None:
    chunks = chunk_document("plain.md", "Just a paragraph.\n\nAnother one.\n", 800, 100)

    assert len(chunks) == 1
    assert chunks[0].heading == ""
    assert chunks[0].text == "Just a paragraph.\n\nAnother one."


@pytest.mark.parametrize("body", ["", "   \n\n\t\n"])
def test_empty_or_whitespace_body_gives_no_chunks(body: str) -> None:
    assert chunk_document("empty.md", body, 800, 100) == []


# --- splitting ---------------------------------------------------------------


@pytest.mark.parametrize(("size", "overlap"), [(800, 100), (400, 50), (200, 0), (120, 100)])
def test_no_text_lost_and_size_respected(size: int, overlap: int) -> None:
    body = long_document()

    chunks = chunk_document("doc.md", body, size, overlap)

    assert all(len(c.text) <= size for c in chunks)
    assert all(c.text == c.text.strip() for c in chunks)
    assert_no_text_lost(body, chunks)


def test_positions_are_sequential() -> None:
    chunks = chunk_document("doc.md", long_document(), 300, 50)

    assert [c.position for c in chunks] == list(range(len(chunks)))


def test_neighbouring_chunks_overlap_within_a_section() -> None:
    body = "# A\n\n" + " ".join(f"w{i}" for i in range(400)) + "\n"

    chunks = chunk_document("doc.md", body, 300, 60)

    assert len(chunks) > 2
    for first, second in zip(chunks, chunks[1:], strict=False):
        shared = first.text[-60:]
        start_word = second.text.split()[0]
        assert start_word in shared, "next chunk should start inside the previous one"
        assert body.find(second.text) < body.find(first.text) + len(first.text)


def test_zero_overlap_means_no_shared_text() -> None:
    body = "# A\n\n" + " ".join(f"w{i}" for i in range(400)) + "\n"

    chunks = chunk_document("doc.md", body, 300, 0)
    ends = [body.find(c.text) + len(c.text) for c in chunks]
    starts = [body.find(c.text) for c in chunks]

    assert all(starts[i + 1] >= ends[i] for i in range(len(chunks) - 1))


def test_overlap_does_not_cross_headings() -> None:
    body = "# A\n\nalpha text\n\n# B\n\nbeta text\n"

    chunks = chunk_document("doc.md", body, 800, 100)

    assert [c.text for c in chunks] == ["# A\n\nalpha text", "# B\n\nbeta text"]


def test_split_prefers_block_boundary_over_code_block_interior() -> None:
    para = "First paragraph " * 15  # about 240 characters
    code = "```\n" + "line\n\n" * 40 + "```"  # blank lines inside the fence
    body = f"# A\n\n{para}\n\n{code}\n\nLast paragraph.\n"

    chunks = chunk_document("doc.md", body, len(code) + 20, 0)

    assert any(code in c.text for c in chunks), "the code block should stay in one chunk"


def test_split_prefers_block_boundary_over_admonition_interior() -> None:
    para = "Opening paragraph " * 12
    box = "/// note\n\n" + "Inside the note.\n\n" * 12 + "///"
    body = f"# A\n\n{para}\n\n{box}\n\nClosing paragraph.\n"

    chunks = chunk_document("doc.md", body, len(box) + 20, 0)

    assert any(box in c.text for c in chunks), "the note should stay in one chunk"


def test_very_long_word_is_cut_hard() -> None:
    body = "# A\n\n" + unique_token(1000) + "\n"

    chunks = chunk_document("doc.md", body, 300, 50)

    assert all(len(c.text) <= 300 for c in chunks)
    assert_no_text_lost(body, chunks)


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (-5, 0), (100, 100), (100, 150), (100, -1)])
def test_invalid_chunk_settings_are_rejected(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_document("doc.md", "# A\n\ntext\n", size, overlap)


# --- IDs ---------------------------------------------------------------------


def test_ids_are_deterministic_and_hex() -> None:
    first = chunk_document("doc.md", long_document(), 400, 50)
    second = chunk_document("doc.md", long_document(), 400, 50)

    assert first == second
    assert all(re.fullmatch(r"[0-9a-f]{16}", c.id) for c in first)


def test_same_text_in_different_sources_gets_different_ids() -> None:
    a = chunk_document("a.md", "# A\n\nsame\n", 800, 100)
    b = chunk_document("b.md", "# A\n\nsame\n", 800, 100)

    assert a[0].id != b[0].id


def test_repeated_text_in_one_document_gets_distinct_ids() -> None:
    body = "# A\n\nRepeated.\n\n# A\n\nRepeated.\n"

    chunks = chunk_document("doc.md", body, 800, 100)

    assert chunks[0].text == chunks[1].text
    assert chunks[0].id != chunks[1].id


def test_editing_one_section_changes_only_its_ids() -> None:
    original = long_document()
    edited = original.replace("- item two", "- item two, now edited")

    def ids_by_heading(body: str) -> dict[str, set[str]]:
        result: dict[str, set[str]] = {}
        for c in chunk_document("d.md", body, 400, 50):
            result.setdefault(c.heading, set()).add(c.id)
        return result

    old, new = ids_by_heading(original), ids_by_heading(edited)

    assert old["Title > Part A"] != new["Title > Part A"]
    for heading in ("", "Title", "Title > Part B"):
        assert old[heading] == new[heading]


# --- Chunk contract ----------------------------------------------------------


@pytest.mark.parametrize(
    "changes",
    [
        {"id": "XYZ"},
        {"text": "   "},
        {"source": "../secret.md"},
        {"source": "dir\\file.md"},
        {"source": "/abs/file.md"},
        {"source": ""},
        {"position": -1},
    ],
)
def test_chunk_contract_rejects_invalid_values(changes: dict[str, object]) -> None:
    valid: dict[str, object] = {
        "id": "0123456789abcdef",
        "text": "text",
        "source": "a/b.md",
        "heading": "H",
        "position": 0,
    }

    with pytest.raises(ValidationError):
        Chunk.model_validate(valid | changes)


def test_page_starts_label_chunks_without_moving_them() -> None:
    pages = ["one " * 20, "", "two " * 20, "three " * 5]
    body = "\n\n".join(p.strip() for p in pages)
    starts = [body.index("one"), body.index("two") - 2, body.index("two"), body.index("three")]

    plain = chunk_document("a.pdf", body, 100, 10)
    paged = chunk_document("a.pdf", body, 100, 10, starts)

    assert [(c.id, c.text) for c in paged] == [(c.id, c.text) for c in plain]
    assert [(c.page, c.page_end) for c in paged] == [(1, 1), (1, 3), (3, 4)]  # overlap counts
    assert {c.page for c in plain} == {None}


def test_chunk_is_immutable() -> None:
    chunk = Chunk(id="0123456789abcdef", text="t", source="a.md", heading="", position=0)

    with pytest.raises(ValidationError):
        chunk.text = "changed"  # type: ignore[misc]
