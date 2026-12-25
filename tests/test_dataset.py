"""Phase 7 tests: evaluation dataset loading and validation."""

import json
import subprocess
from pathlib import Path

import pytest
from conftest import PROJECT_ROOT

from evals.dataset import (
    QUESTIONS_FILE,
    DatasetError,
    code_version,
    dataset_hash,
    load_questions,
    load_unanswerable,
    validate,
)
from rag.models import EvaluationQuestion

SPLITS = {"dev": 2, "heldout": 1}


def q(question: str, split: str = "dev", topic: str = "paths", **kw: str) -> EvaluationQuestion:
    row = {"source": "paths.md", "evidence": "declared with format strings"} | kw
    return EvaluationQuestion(question=question, split=split, topic=topic, **row)


@pytest.fixture
def data(tmp_path: Path) -> Path:
    (tmp_path / "paths.md").write_text(
        "---\ntitle: x\n---\n# Paths\r\n\r\nPath parameters are declared with format strings.\n",
        encoding="utf-8",
    )
    return tmp_path


GOOD = [
    q("How do I declare a path parameter?"),
    q("Which syntax defines URL variables?"),
    q("What is a security scope?", split="heldout", topic="security"),
]
UNANSWERABLE = ["What is the mascot?"]


def check(questions: list[EvaluationQuestion], data: Path, unanswerable: list[str]) -> list[str]:
    return validate(questions, data, unanswerable, expected_splits=SPLITS, min_unanswerable=1)


def test_valid_dataset_has_no_problems(data: Path) -> None:
    assert check(GOOD, data, UNANSWERABLE) == []


def test_evidence_must_occur_in_the_normalized_source(data: Path) -> None:
    bad = [*GOOD[:2], q("Q3?", split="heldout", topic="security", evidence="not in the file")]

    assert check(bad, data, UNANSWERABLE) == ["evidence not found in paths.md: 'not in the file'"]


@pytest.mark.parametrize("source", ["missing.md", "../paths.md", "/etc/passwd", "a\\b.md"])
def test_missing_or_unsafe_source_is_reported(data: Path, source: str) -> None:
    bad = [*GOOD[:2], q("Q3?", split="heldout", topic="security", source=source)]

    assert check(bad, data, UNANSWERABLE) == [f"source not found or unsafe: {source}"]


def test_split_sizes_must_match(data: Path) -> None:
    problems = check(GOOD[:2], data, UNANSWERABLE)

    assert problems == ["split sizes {'dev': 2}, expected {'dev': 2, 'heldout': 1}"]


def test_a_topic_cannot_span_both_splits(data: Path) -> None:
    bad = [*GOOD[:2], q("What is a security scope?", split="heldout", topic="paths")]

    assert check(bad, data, UNANSWERABLE) == ["topic 'paths' appears in both splits"]


def test_duplicates_and_near_duplicates_are_reported(data: Path) -> None:
    dup = [GOOD[0], q("how do I  declare a path parameter?"), GOOD[2]]
    near = [GOOD[0], q("How do I declare a path parameter please?"), GOOD[2]]

    assert any("duplicate question" in p for p in check(dup, data, UNANSWERABLE))
    assert any("near-duplicate" in p for p in check(near, data, UNANSWERABLE))
    clash = check(GOOD, data, ["How do I declare a path parameter?"])
    assert any("duplicate question" in p for p in clash)


def test_too_few_unanswerable_questions(data: Path) -> None:
    assert check(GOOD, data, []) == ["0 unanswerable questions, need 1"]


def test_format_errors_name_the_line_and_field(tmp_path: Path) -> None:
    path = tmp_path / "q.jsonl"
    good = {"question": "Q?", "source": "a.md", "evidence": "x", "split": "dev", "topic": "t"}
    lines = [
        json.dumps(good),
        "{not json",
        json.dumps(good | {"split": "train"}),
        json.dumps({k: v for k, v in good.items() if k != "evidence"}),
        json.dumps(good | {"extra": 1}),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(DatasetError, match="line 2: not valid JSON"):
        load_questions(path)
    path.write_text("\n".join(lines[:1] + lines[2:]) + "\n", encoding="utf-8")
    with pytest.raises(DatasetError) as err:
        load_questions(path)
    message = str(err.value)
    assert "line 2: invalid or missing split" in message
    assert "line 3: invalid or missing evidence" in message
    assert "line 4: invalid or missing extra" in message


@pytest.mark.parametrize(
    "line", ['{"question": ""}', '{"q": "x"}', '["x"]', '{"question": "x", "a": 1}']
)
def test_unanswerable_format_is_checked(tmp_path: Path, line: str) -> None:
    path = tmp_path / "u.jsonl"
    path.write_text(line + "\n", encoding="utf-8")

    with pytest.raises(DatasetError, match="line 1"):
        load_unanswerable(path)


def test_missing_file_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="Cannot read"):
        load_questions(tmp_path / "nope.jsonl")


def test_hash_changes_with_content(tmp_path: Path) -> None:
    path = tmp_path / "q.jsonl"
    path.write_text("a\n", encoding="utf-8")
    first = dataset_hash(path)
    path.write_text("b\n", encoding="utf-8")

    assert first != dataset_hash(path) and len(first) == 64


def test_code_version_names_the_commit_and_uncommitted_changes(tmp_path: Path) -> None:
    def git(*args: str) -> str:
        who = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
        command = ["git", *who, *args]
        return subprocess.run(
            command, cwd=tmp_path, check=True, capture_output=True, text=True
        ).stdout

    git("init")
    (tmp_path / "a.py").write_text("1\n", encoding="utf-8")
    git("add", "a.py")
    git("commit", "-m", "first")
    git("tag", "-a", "v1", "-m", "v1")  # a tag must not replace the commit
    commit = git("rev-parse", "HEAD").strip()
    assert code_version(tmp_path) == commit
    (tmp_path / "a.py").write_text("2\n", encoding="utf-8")
    assert code_version(tmp_path) == f"{commit}-dirty"


def test_the_real_dataset_is_valid() -> None:
    data_dir = PROJECT_ROOT / "data"  # tests run from a temporary folder

    assert validate(load_questions(QUESTIONS_FILE), data_dir, load_unanswerable()) == []
