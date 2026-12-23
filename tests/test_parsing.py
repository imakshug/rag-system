"""Upload parsing: type checks, size limits and text extraction, on fixtures built here."""

import io
import zipfile

import docx
import pytest

from rag.parsing import (
    MAX_DOCX_UNCOMPRESSED_BYTES,
    MAX_PDF_PAGES,
    MAX_UPLOAD_BYTES,
    FileTooLargeError,
    UnsupportedFileError,
    UploadError,
    parse_upload,
)


def make_pdf(pages: list[str]) -> bytes:
    """A minimal valid PDF with one line of Helvetica text per page, xref offsets exact."""
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {5 + 2 * i} 0 R"
            " /Resources << /Font << /F1 3 0 R >> >> >>".encode()
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return bytes(out)


def make_docx() -> bytes:
    document = docx.Document()
    document.add_heading("Guide", level=1)
    document.add_paragraph("Intro text.")
    document.add_heading("Install", level=2)
    document.add_paragraph("Run the installer.")
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_pdf_text_and_page_count() -> None:
    parsed = parse_upload("report.PDF", make_pdf(["Hello upload", "Second page"]))
    assert parsed.pages == 2
    assert "Hello upload" in parsed.text and "Second page" in parsed.text


def test_docx_headings_become_markdown() -> None:
    parsed = parse_upload("guide.docx", make_docx())
    assert parsed.pages is None
    assert parsed.text == "# Guide\n\nIntro text.\n\n## Install\n\nRun the installer."


@pytest.mark.parametrize("name", ["notes.txt", "notes.md"])
def test_text_files_are_utf8(name: str) -> None:
    assert parse_upload(name, "# Titre\n\ncaf\u00e9".encode()).text == "# Titre\n\ncaf\u00e9"


def test_invalid_utf8_is_rejected() -> None:
    with pytest.raises(UploadError, match="UTF-8"):
        parse_upload("notes.txt", b"caf\xe9")


@pytest.mark.parametrize("name", ["image.png", "noextension", "script.py", "doc.pdf.exe"])
def test_unsupported_extensions(name: str) -> None:
    with pytest.raises(UnsupportedFileError):
        parse_upload(name, b"text")


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("fake.pdf", b"just text"),
        ("fake.docx", b"just text"),
        ("zip.docx", b"PK\x03\x04garbage"),
        ("disguised.txt", b"%PDF-1.4 ..."),
        ("binary.md", b"abc\x00def"),
    ],
)
def test_magic_bytes_must_match_extension(name: str, data: bytes) -> None:
    with pytest.raises(UnsupportedFileError):
        parse_upload(name, data)


def test_zip_without_word_document_is_not_docx() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("hello.txt", "hi")
    with pytest.raises(UnsupportedFileError):
        parse_upload("x.docx", buffer.getvalue())


def test_docx_zip_bomb_is_rejected() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", "<w/>")
        archive.writestr("word/media/big.bin", b"\0" * (MAX_DOCX_UNCOMPRESSED_BYTES + 1))
    assert len(buffer.getvalue()) < 1_000_000
    with pytest.raises(FileTooLargeError, match="expands"):
        parse_upload("bomb.docx", buffer.getvalue())


def test_file_size_limit() -> None:
    with pytest.raises(FileTooLargeError, match="50 MB"):
        parse_upload("big.txt", b"a" * (MAX_UPLOAD_BYTES + 1))


def test_pdf_page_limit() -> None:
    with pytest.raises(FileTooLargeError, match=f"limit is {MAX_PDF_PAGES}"):
        parse_upload("long.pdf", make_pdf(["p"] * (MAX_PDF_PAGES + 1)))


def test_pdf_without_text_or_images_is_rejected() -> None:
    with pytest.raises(UploadError, match="No text or usable images"):
        parse_upload("scan.pdf", make_pdf([""]))


def test_damaged_pdf_is_422() -> None:
    with pytest.raises(UploadError, match="damaged") as caught:
        parse_upload("bad.pdf", b"%PDF-1.4\nnot really a pdf")
    assert type(caught.value) is UploadError


@pytest.mark.parametrize("data", [b"", b"   \n\t"])
def test_empty_text_is_rejected(data: bytes) -> None:
    with pytest.raises(UploadError, match="No text"):
        parse_upload("empty.txt", data)


def test_pdf_page_starts_survive_removed_characters(monkeypatch: pytest.MonkeyPatch) -> None:
    pages = iter(["a\x00b\r\nc", "", "third"])
    monkeypatch.setattr("pypdf.PageObject.extract_text", lambda _page: next(pages))
    parsed = parse_upload("x.pdf", make_pdf(["", "", ""]))
    assert parsed.text == "ab\nc\n\n\n\nthird"
    assert parsed.text[parsed.page_starts[2] :] == "third"
    assert parsed.page_starts == (0, 6, 8)
