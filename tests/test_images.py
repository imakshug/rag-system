"""Images in uploads: extraction limits, description, storage and the API, with fakes only."""

import io
import time
import zlib

import docx
import pytest
from fakes import FakeDocumentStore, FakeEmbedder, upload
from fastapi.testclient import TestClient
from PIL import Image
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DictionaryObject, NameObject, NumberObject, StreamObject
from test_api import FakeLLM, FakeRetriever

from api.main import Services, create_app
from rag import images
from rag.config import Settings
from rag.llm import Completion, LLMError
from rag.parsing import FileTooLargeError, UnsupportedFileError, UploadError, parse_upload
from rag.uploads import ImageModelError, Uploads


class FakeVision:
    def __init__(self, text: str = "A red square.", fail: bool = False) -> None:
        self.text, self.fail = text, fail

    def describe_image(self, system: str, jpeg: bytes) -> Completion:
        if self.fail:
            raise LLMError("The model call failed.")
        return Completion(self.text, 1, 1, None, 0.0)


def picture(color: str = "red", size: tuple[int, int] = (300, 200), fmt: str = "PNG") -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, color).save(out, fmt)
    return out.getvalue()


def docx_with(*pictures: bytes, text: str = "") -> bytes:
    document = docx.Document()
    if text:
        document.add_paragraph(text)
    for data in pictures:
        document.add_picture(io.BytesIO(data))
    out = io.BytesIO()
    document.save(out)
    return out.getvalue()


def pdf_with(*colors: str) -> bytes:
    """One page per color, each drawing that picture."""
    writer = PdfWriter()
    for color in colors:
        page = io.BytesIO()
        Image.new("RGB", (300, 200), color).save(page, "PDF")
        writer.add_page(PdfReader(page).pages[0])
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def make(vision: FakeVision | None) -> tuple[Uploads, FakeDocumentStore]:
    store = FakeDocumentStore()
    return Uploads(store, FakeEmbedder(), 1200, 0, vision=vision), store


def test_pdf_images_are_tagged_by_page() -> None:
    parsed = parse_upload("a.pdf", pdf_with("red", "blue"))
    assert [i.label for i in parsed.images] == ["page 1, image 1", "page 2, image 1"]
    assert [i.page for i in parsed.images] == [1, 2]
    assert parsed.text.strip() == ""  # an image-only PDF is accepted for the model to read


@pytest.mark.parametrize(("mode", "filter_"), [("RGB", "DCT"), ("RGB", "Flate"), ("CMYK", "Flate")])
def test_pdf_images_up_to_our_own_size_limit_are_read(mode: str, filter_: str) -> None:
    side = 5000
    assert side * side == images.MAX_PIXELS
    image = Image.new(mode, (side, side), 0)
    if filter_ == "DCT":
        out = io.BytesIO()
        image.save(out, "JPEG")
        data = out.getvalue()
    else:
        data = zlib.compress(image.tobytes(), 1)
    writer = PdfWriter()
    page = writer.add_blank_page(100, 100)
    drawing = StreamObject()
    drawing.set_data(data)
    drawing.update(
        {
            NameObject("/Type"): NameObject("/XObject"),
            NameObject("/Subtype"): NameObject("/Image"),
            NameObject("/Width"): NumberObject(side),
            NameObject("/Height"): NumberObject(side),
            NameObject("/BitsPerComponent"): NumberObject(8),
            NameObject("/ColorSpace"): NameObject("/DeviceRGB" if mode == "RGB" else "/DeviceCMYK"),
            NameObject("/Filter"): NameObject(f"/{filter_}Decode"),
        }
    )
    xobjects = DictionaryObject({NameObject("/Im0"): writer._add_object(drawing)})
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/XObject"): xobjects})
    content = StreamObject()
    content.set_data(b"/Im0 Do")
    page[NameObject("/Contents")] = writer._add_object(content)
    out = io.BytesIO()
    writer.write(out)
    assert [i.label for i in parse_upload("scan.pdf", out.getvalue()).images] == ["page 1, image 1"]


def test_pdf_image_drawn_on_every_page_is_read_once() -> None:
    reader = PdfReader(io.BytesIO(pdf_with("red")))
    writer = PdfWriter()
    writer.add_page(reader.pages[0])
    writer.add_page(reader.pages[0])
    out = io.BytesIO()
    writer.write(out)
    assert [i.label for i in parse_upload("a.pdf", out.getvalue()).images] == ["page 1, image 1"]


def test_docx_skips_tiny_images_and_repeats() -> None:
    data = docx_with(picture(size=(20, 20)), picture(), picture(), picture("blue"), text="Hi")
    assert [i.label for i in parse_upload("a.docx", data).images] == ["image 2", "image 3"]


def test_at_most_twenty_images_per_document() -> None:
    data = docx_with(*(picture(f"#{n * 10:02x}0000") for n in range(images.MAX_IMAGES + 3)))
    assert len(parse_upload("a.docx", data).images) == images.MAX_IMAGES


def test_previews_are_small_jpegs_even_for_noise() -> None:
    noise = Image.effect_noise((2000, 2000), 100).convert("RGB")
    prepared = images.prepare("image 1", noise)
    assert len(prepared.preview) <= images.MAX_PREVIEW_BYTES
    assert max(Image.open(io.BytesIO(prepared.jpeg)).size) == images.MODEL_SIDE


@pytest.mark.parametrize(("name", "fmt"), [("a.png", "PNG"), ("a.jpg", "JPEG"), ("a.webp", "WEBP")])
def test_image_uploads_are_checked_by_content(name: str, fmt: str) -> None:
    assert parse_upload(name, picture(fmt=fmt)).images[0].label == "image 1"
    other = "PNG" if fmt != "PNG" else "JPEG"
    with pytest.raises(UnsupportedFileError):
        parse_upload(name, picture(fmt=other))
    with pytest.raises(UnsupportedFileError):
        parse_upload(name, b"not an image")


def test_huge_dimensions_are_refused_before_decoding(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(images, "MAX_PIXELS", 1000)
    with pytest.raises(FileTooLargeError, match="dimensions"):
        parse_upload("a.png", picture())
    # Inside a document the image is skipped and the text survives.
    assert parse_upload("a.docx", docx_with(picture(), text="Hi")).images == ()
    with pytest.raises(UploadError, match="No text or usable images"):
        parse_upload("a.pdf", pdf_with("red"))


def test_image_upload_is_stored_searchable_and_has_a_preview() -> None:
    uploads, store = make(FakeVision("A bar chart.\n\nText in the image: Q3 \x00 revenue \ud800"))
    result = uploads.add("chart.png", picture())
    assert (result.chunks, result.images_skipped) == (1, 0)
    chunk = uploads.searcher(result.document_id).search("revenue", k=1, mode="hybrid")[0].chunk
    assert (chunk.heading, chunk.image) == ("image 1", 1)
    assert "\x00" not in chunk.text and "\ud800" not in chunk.text
    assert uploads.image(result.document_id, 1) == store.previews[result.document_id][0]


@pytest.mark.parametrize("vision", [None, FakeVision(fail=True)])
def test_text_document_survives_without_image_descriptions(vision: FakeVision | None) -> None:
    uploads, store = make(vision)
    result = uploads.add("a.docx", docx_with(picture(), text="Boil pasta."))
    assert (result.chunks, result.images_skipped) == (1, 1)
    assert store.previews[result.document_id] == []


@pytest.mark.parametrize(
    ("vision", "message"), [(None, "no image model"), (FakeVision(fail=True), "could not read")]
)
def test_image_only_upload_needs_the_model(vision: FakeVision | None, message: str) -> None:
    uploads, store = make(vision)
    with pytest.raises(ImageModelError, match=message):
        uploads.add("a.png", picture())
    assert store.documents == {}


def test_long_descriptions_never_exceed_the_chunk_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("rag.uploads.MAX_UPLOAD_CHUNKS", 150)
    store = FakeDocumentStore()
    uploads = Uploads(store, FakeEmbedder(), 100, 0, vision=FakeVision("word " * 2000))
    result = uploads.add("a.docx", docx_with(picture(), picture("blue"), text="Hi"))
    assert result.chunks <= 150
    assert result.images_skipped == 1


def test_a_slow_image_call_is_dropped_at_the_deadline() -> None:
    class Slow(FakeVision):
        def describe_image(self, system: str, jpeg: bytes) -> Completion:
            time.sleep(0.5)
            return super().describe_image(system, jpeg)

    prepared = images.prepare("image 1", Image.new("RGB", (100, 100)))
    assert images.describe([prepared], Slow(), deadline=0.05) == []


def client_for(services: Services) -> TestClient:
    settings = Settings(_env_file=None, search_mode="hybrid", search_rerank=False)
    return TestClient(create_app(settings, lambda _s: services))


def test_api_returns_the_preview_of_a_cited_image() -> None:
    with client_for(Services(FakeRetriever(), FakeLLM(), make(FakeVision())[0])) as client:
        body = upload(client, "a.png", picture())
        assert body["images_skipped"] == 0
        path = f"/documents/{body['document_id']}/images/1"
        hit = client.get("/search", params={"q": "red", "document_id": body["document_id"]})
        assert hit.json()[0]["image"] == path
        preview = client.get(path)
        assert preview.headers["content-type"] == "image/jpeg"
        assert preview.headers["x-content-type-options"] == "nosniff"
        assert preview.content.startswith(b"\xff\xd8")
        assert client.get(path[:-1] + "2").status_code == 404
        assert client.get(path[:-1] + "0").status_code == 422


def test_api_image_upload_without_a_model_fails() -> None:
    with client_for(Services(FakeRetriever(), None, make(None)[0])) as client:
        body = upload(client, "a.png", picture())
        assert body["status"] == "failed" and "no image model" in body["error"]
