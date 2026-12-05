"""Phase 2 tests: loading Markdown files from the data folder."""

import os
from pathlib import Path

import pytest

from rag.config import get_settings, load_settings
from rag.ingest import (
    IngestError,
    IngestReport,
    build_chunks,
    build_chunks_from_settings,
    main,
    read_exclude_file,
    summarize,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORPUS = PROJECT_ROOT / "data"


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    write(root / "guide" / "intro.md", "# Intro\n\nWelcome.\n")
    write(root / "guide" / "advanced" / "deep.md", "# Deep\n\nDetails.\n")
    write(root / "about.md", "# About\n\nAbout text.\n")
    write(root / "notes.txt", "not markdown")
    return root


def ingest(root: Path) -> IngestReport:
    return build_chunks(root, chunk_size=800, chunk_overlap=100)


def test_loads_markdown_with_relative_sorted_sources(data_dir: Path) -> None:
    report = build_chunks(data_dir, chunk_size=800, chunk_overlap=100)

    assert report.loaded == ("about.md", "guide/advanced/deep.md", "guide/intro.md")
    assert [c.source for c in report.chunks] == list(report.loaded)
    assert report.chunks[2].heading == "Intro"
    assert report.skipped == ()


def test_exclude_patterns_are_reported(data_dir: Path) -> None:
    report = build_chunks(
        data_dir, chunk_size=800, chunk_overlap=100, exclude_patterns=["guide/advanced/*"]
    )

    assert report.excluded == ("guide/advanced/deep.md",)
    assert "guide/advanced/deep.md" not in report.loaded


def test_exclude_file_is_honored_ignoring_comments_and_blanks(data_dir: Path) -> None:
    write(data_dir / "exclude.txt", "# a comment\n\n  about.md  \n#guide/intro.md\n")

    report = ingest(data_dir)

    assert report.excluded == ("about.md",)
    assert report.loaded == ("guide/advanced/deep.md", "guide/intro.md")


def test_exclude_file_combines_with_extra_patterns(data_dir: Path) -> None:
    write(data_dir / "exclude.txt", "about.md\n")

    report = build_chunks(
        data_dir, chunk_size=800, chunk_overlap=100, exclude_patterns=["guide/advanced/*"]
    )

    assert report.excluded == ("about.md", "guide/advanced/deep.md")
    assert report.loaded == ("guide/intro.md",)


def test_exclude_file_with_bom_is_read(data_dir: Path) -> None:
    (data_dir / "exclude.txt").write_bytes(b"\xef\xbb\xbfabout.md\n")

    assert read_exclude_file(data_dir) == ("about.md",)


def test_missing_exclude_file_means_no_patterns(data_dir: Path) -> None:
    assert read_exclude_file(data_dir) == ()


def test_unreadable_exclude_file_raises(data_dir: Path) -> None:
    (data_dir / "exclude.txt").write_bytes(b"\xff\xfe bad")

    with pytest.raises(IngestError, match="exclude.txt"):
        ingest(data_dir)


def test_non_utf8_file_is_skipped_and_others_still_load(data_dir: Path) -> None:
    (data_dir / "latin1.md").write_bytes("# Caf\xe9\n".encode("latin-1"))

    report = build_chunks(data_dir, chunk_size=800, chunk_overlap=100)

    assert [(s.source, s.reason) for s in report.skipped] == [("latin1.md", "not valid UTF-8")]
    assert len(report.loaded) == 3


def test_oversized_file_is_skipped(data_dir: Path) -> None:
    write(data_dir / "big.md", "# Big\n\n" + "a" * 500)

    report = build_chunks(data_dir, chunk_size=800, chunk_overlap=100, max_file_bytes=100)

    assert [(s.source, s.reason) for s in report.skipped] == [("big.md", "larger than 100 bytes")]


def test_empty_file_is_reported_without_chunks(data_dir: Path) -> None:
    write(data_dir / "blank.md", "\n\n   \n")

    report = build_chunks(data_dir, chunk_size=800, chunk_overlap=100)

    assert report.empty == ("blank.md",)
    assert all(c.source != "blank.md" for c in report.chunks)


def test_front_matter_is_removed_and_reported(data_dir: Path) -> None:
    write(data_dir / "fm.md", "---\nhide: toc\n---\n\n# Page\n\nBody.\n")

    report = build_chunks(data_dir, chunk_size=800, chunk_overlap=100)

    assert report.front_matter_removed == ("fm.md",)
    page = [c for c in report.chunks if c.source == "fm.md"]
    assert all("hide: toc" not in c.text for c in page)


def test_missing_folder_raises_clear_error(tmp_path: Path) -> None:
    with pytest.raises(IngestError, match="does not exist"):
        build_chunks(tmp_path / "nope", chunk_size=800, chunk_overlap=100)


def test_too_many_files_raises_before_reading(data_dir: Path) -> None:
    with pytest.raises(IngestError, match="more than the limit of 2"):
        build_chunks(data_dir, chunk_size=800, chunk_overlap=100, max_files=2)


def test_invalid_chunk_settings_raise(data_dir: Path) -> None:
    with pytest.raises(ValueError):
        build_chunks(data_dir, chunk_size=100, chunk_overlap=100)


def test_repeated_runs_give_identical_chunks(data_dir: Path) -> None:
    first = build_chunks(data_dir, chunk_size=800, chunk_overlap=100)
    second = build_chunks(data_dir, chunk_size=800, chunk_overlap=100)

    assert first == second


def test_modified_document_changes_only_its_chunks(data_dir: Path) -> None:
    before = {c.source: c.id for c in ingest(data_dir).chunks}
    write(data_dir / "about.md", "# About\n\nAbout text, now changed.\n")

    after = {c.source: c.id for c in ingest(data_dir).chunks}

    assert before["about.md"] != after["about.md"]
    assert before["guide/intro.md"] == after["guide/intro.md"]


def test_symlink_pointing_outside_is_skipped(data_dir: Path, tmp_path: Path) -> None:
    outside = tmp_path / "secret.md"
    write(outside, "# Secret\n\nprivate\n")
    try:
        os.symlink(outside, data_dir / "link.md")
    except OSError:
        pytest.skip("creating symbolic links is not permitted on this system")

    report = build_chunks(data_dir, chunk_size=800, chunk_overlap=100)

    assert [(s.source, s.reason) for s in report.skipped] == [
        ("link.md", "points outside the data folder")
    ]
    assert all("private" not in c.text for c in report.chunks)


def test_summary_lists_counts_and_reasons(data_dir: Path) -> None:
    (data_dir / "latin1.md").write_bytes(b"\xff\xfe")

    text = summarize(build_chunks(data_dir, chunk_size=800, chunk_overlap=100))

    assert "Files loaded:    3" in text
    assert "skipped:  latin1.md (not valid UTF-8)" in text


def test_main_uses_settings_and_reports_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write(tmp_path / "data" / "a.md", "# A\n\ntext\n")
    assert main(["--dry-run"]) == 0
    assert "Chunks:          1" in capsys.readouterr().out
    assert not (tmp_path / "index").exists()

    (tmp_path / ".env").write_text("DATA_DIR=missing\n", encoding="utf-8")
    get_settings.cache_clear()
    assert main(["--dry-run"]) == 1
    assert "does not exist" in capsys.readouterr().err


# --- the real FastAPI corpus ---------------------------------------------------


@pytest.mark.skipif(not (CORPUS / "fastapi").is_dir(), reason="FastAPI corpus not present")
def test_real_corpus_smoke() -> None:
    settings = load_settings(env_file=None).model_copy(update={"data_dir": CORPUS})

    report = build_chunks_from_settings(settings)

    assert report.skipped == ()
    assert report.excluded == (
        "fastapi/_llm-test.md",
        "fastapi/agent-banner.md",
        "fastapi/release-notes.md",
        "fastapi/translation-banner.md",
    )
    assert len(report.loaded) == 155
    assert all(len(c.text) <= settings.chunk_size for c in report.chunks)
    assert not any("{ #" in c.heading or "{#" in c.heading for c in report.chunks)
    first = next(c for c in report.chunks if c.source == "fastapi/tutorial/request-files.md")
    assert first.heading == "Request Files"
    assert first.text.startswith("# Request Files { #request-files }")
