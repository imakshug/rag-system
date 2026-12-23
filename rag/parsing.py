"""Text and image extraction from uploaded files: PDF, DOCX, TXT, Markdown and images.

Uploads are untrusted: the type is checked by extension and by magic bytes, and every
size that could exhaust memory or time is bounded before the parser runs. DOCX headings
become Markdown headings, so the heading-aware chunker sees the document's structure.
Images are only extracted here; `rag.uploads` has them described.
"""

import io
import zipfile
from dataclasses import dataclass
from itertools import accumulate

from rag.images import (
    DocumentImage,
    collect,
    docx_candidates,
    open_image,
    pdf_candidates,
    prepare,
)

MAX_UPLOAD_BYTES = 50_000_000
MAX_PDF_PAGES = 1000
# A DOCX is a zip: a few MB can expand to GBs. Real text-heavy documents stay far below.
MAX_DOCX_UNCOMPRESSED_BYTES = 150_000_000
# Extension to the format the content must really be.
IMAGE_FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP"}
EXTENSIONS = (".pdf", ".docx", ".txt", ".md", *IMAGE_FORMATS)

PAGE_BREAK = "\n\n"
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
    images: tuple[DocumentImage, ...] = ()
    page_starts: tuple[int, ...] = ()  # offset in `text` of each page's first character


def check_upload(filename: str, data: bytes) -> str:
    """The file's extension, or an UploadError subclass if it is refused without parsing."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise FileTooLargeError(f"The file is larger than {MAX_UPLOAD_BYTES // 1_000_000} MB.")
    extension = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if extension not in EXTENSIONS:
        raise UnsupportedFileError(
            "Only PDF, DOCX, TXT, MD, PNG, JPG and WEBP files are supported."
        )
    return extension


def parse_upload(filename: str, data: bytes) -> ParsedDocument:
    """Extract the text and images of an uploaded file, or raise an UploadError subclass."""
    extension = check_upload(filename, data)
    if extension == ".pdf":
        parsed = _parse_pdf(data)
    elif extension == ".docx":
        parsed = _parse_docx(data)
    elif extension in IMAGE_FORMATS:
        parsed = _parse_image(data, IMAGE_FORMATS[extension])
    else:
        parsed = ParsedDocument(_parse_text(data), None)
    if not parsed.text.strip() and not parsed.images:
        raise UploadError("No text or usable images were found in this file.")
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
        # Postgres rejects NUL. Line endings are unified here, before offsets are taken.
        texts = [
            (page.extract_text() or "")
            .replace("\x00", "")
            .replace("\r\n", "\n")
            .replace("\r", "\n")
            for page in reader.pages
        ]
    except (PyPdfError, ValueError, KeyError, TypeError) as err:
        if isinstance(err, UploadError):
            raise
        raise UploadError("The PDF could not be read; it may be damaged.") from err
    starts = tuple(accumulate((len(t) + len(PAGE_BREAK) for t in texts[:-1]), initial=0))
    images = tuple(collect(pdf_candidates(reader.pages)))
    return ParsedDocument(PAGE_BREAK.join(texts), pages, images, starts)


def _parse_image(data: bytes, expected: str) -> ParsedDocument:
    try:
        image = open_image(data)
    except ValueError as err:  # open_image's own size limit
        raise FileTooLargeError("The image dimensions are too large.") from err
    except Exception as err:  # not an image, or Pillow's decompression bomb error
        raise _mismatch("image") from err
    if image.format != expected:
        raise _mismatch(expected)
    # No tiny-image rule: the user chose this file.
    try:
        prepared = prepare("image 1", image)
    except Exception as err:
        raise UploadError("The image could not be read; it may be damaged.") from err
    return ParsedDocument("", None, (prepared,))


def _parse_docx(data: bytes) -> ParsedDocument:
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
    images = tuple(collect(docx_candidates(document)))
    return ParsedDocument("\n\n".join(lines), None, images)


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
