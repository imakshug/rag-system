"""Text extraction from uploaded files: PDF, DOCX, TXT and Markdown.

Uploads are untrusted: the type is checked by extension and by magic bytes, and every
size that could exhaust memory or time is bounded before the parser runs. DOCX headings
become Markdown headings, so the heading-aware chunker sees the document's structure.
"""

import io
import zipfile
from dataclasses import dataclass

MAX_UPLOAD_BYTES = 10_000_000
MAX_PDF_PAGES = 300
# A DOCX is a zip: a few MB can expand to GBs. Real text-heavy documents stay far below.
MAX_DOCX_UNCOMPRESSED_BYTES = 50_000_000
EXTENSIONS = (".pdf", ".docx", ".txt", ".md")

_PDF_MAGIC = b"%PDF-"
_ZIP_MAGIC = b"PK\x03\x04"


class UploadError(ValueError):
    """An upload that cannot be used. Messages are written to be shown to users."""


class UnsupportedFileError(UploadError):
    """Wrong extension, or content that does not match it."""


class FileTooLargeError(UploadError):
    """Over a size, page or chunk limit."""


@dataclass(frozen=True)
class ParsedDocument:
    text: str
    pages: int | None  # PDFs only


def parse_upload(filename: str, data: bytes) -> ParsedDocument:
    """Extract the text of an uploaded file, or raise an UploadError subclass."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise FileTooLargeError(f"The file is larger than {MAX_UPLOAD_BYTES // 1_000_000} MB.")
    extension = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if extension not in EXTENSIONS:
        raise UnsupportedFileError("Only PDF, DOCX, TXT and MD files are supported.")
    if extension == ".pdf":
        parsed = _parse_pdf(data)
    elif extension == ".docx":
        parsed = ParsedDocument(_parse_docx(data), None)
    else:
        parsed = ParsedDocument(_parse_text(data), None)
    if not parsed.text.strip():
        raise UploadError(
            "No text could be extracted from this file. Scanned documents and images "
            "need OCR, which is not supported."
        )
    return parsed


def _mismatch(kind: str) -> UnsupportedFileError:
    return UnsupportedFileError(f"The file content is not a valid {kind} file.")


def _parse_pdf(data: bytes) -> ParsedDocument:
    if not data.startswith(_PDF_MAGIC):
        raise _mismatch("PDF")
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise UploadError("Password-protected PDFs are not supported.")
        pages = len(reader.pages)
        if pages > MAX_PDF_PAGES:
            raise FileTooLargeError(f"The PDF has {pages} pages; the limit is {MAX_PDF_PAGES}.")
        text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
    except (PyPdfError, ValueError, KeyError, TypeError) as err:
        if isinstance(err, UploadError):
            raise
        raise UploadError("The PDF could not be read; it may be damaged.") from err
    return ParsedDocument(text, pages)


def _parse_docx(data: bytes) -> str:
    if not data.startswith(_ZIP_MAGIC):
        raise _mismatch("DOCX")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = archive.namelist()
            # Declared sizes; python-docx reads every part, so this bounds what it inflates.
            size = sum(info.file_size for info in archive.infolist())
    except zipfile.BadZipFile as err:
        raise _mismatch("DOCX") from err
    if "word/document.xml" not in names:
        raise _mismatch("DOCX")
    if size > MAX_DOCX_UNCOMPRESSED_BYTES:
        raise FileTooLargeError(
            f"The DOCX expands to more than {MAX_DOCX_UNCOMPRESSED_BYTES // 1_000_000} MB."
        )
    import docx

    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as err:  # python-docx and lxml raise many unrelated types
        raise UploadError("The DOCX could not be read; it may be damaged.") from err
    # shortcut: paragraphs only; table and text-box content is skipped. Add tables if
    # users upload table-heavy documents.
    lines = []
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            lines.append(_heading_prefix(paragraph.style.name if paragraph.style else "") + text)
    return "\n\n".join(lines)


def _heading_prefix(style: str) -> str:
    if style == "Title":
        return "# "
    level = style.removeprefix("Heading ")
    if level != style and level.isdigit() and 1 <= int(level) <= 6:
        return "#" * int(level) + " "
    return ""


def _parse_text(data: bytes) -> str:
    if data.startswith((_PDF_MAGIC, _ZIP_MAGIC)) or b"\x00" in data:
        raise UnsupportedFileError("The file content is not plain text.")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as err:
        raise UploadError("The text file is not valid UTF-8; re-save it as UTF-8.") from err
