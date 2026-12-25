"""Evaluation dataset: loading and validation.

    python -m evals.dataset        check questions.jsonl and unanswerable.jsonl, print the hash

A question is valid when its evidence quote occurs exactly in the normalized
source text (the same normalization as ingestion). Related questions share a
topic, and a topic belongs to one split only, so held-out questions are not
near-copies of development ones.
"""

import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from rag.chunking import prepare_document
from rag.config import get_settings
from rag.models import EvaluationQuestion

EVALS_DIR = Path(__file__).resolve().parent
QUESTIONS_FILE = EVALS_DIR / "questions.jsonl"
UNANSWERABLE_FILE = EVALS_DIR / "unanswerable.jsonl"
EXPECTED_SPLITS = {"dev": 35, "heldout": 15}
MIN_UNANSWERABLE = 10
NEAR_DUPLICATE = 0.8  # word-set overlap (Jaccard) at or above this is a near-duplicate
_WORD = re.compile(r"[a-z0-9]+")


def code_version(folder: Path) -> str:
    """The git commit, ending in "-dirty" when tracked files have uncommitted changes."""
    command = ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"]
    done = subprocess.run(command, cwd=folder, capture_output=True, text=True)  # noqa: S603
    return done.stdout.strip() or "unknown"


# Saved with every result. Read at import: the files may change while a long run is going.
CODE_VERSION = code_version(EVALS_DIR)


class DatasetError(ValueError):
    """The dataset is invalid; the message lists every problem found."""


def dataset_hash(path: Path) -> str:
    """SHA-256 of the file bytes, saved with every result to identify the dataset version."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_lines(path: Path) -> list[tuple[int, object]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as err:
        raise DatasetError(f"Cannot read {path.name}: {err.strerror}.") from err
    rows, problems = [], []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            rows.append((number, json.loads(line)))
        except ValueError:
            problems.append(f"{path.name} line {number}: not valid JSON")
    if problems:
        raise DatasetError("\n".join(problems))
    return rows


def load_questions(path: Path = QUESTIONS_FILE) -> list[EvaluationQuestion]:
    """Parse every line, reporting all format problems at once."""
    questions, problems = [], []
    for number, row in json_lines(path):
        try:
            questions.append(EvaluationQuestion.model_validate(row))
        except ValidationError as err:
            fields = ", ".join(".".join(map(str, e["loc"])) or "row" for e in err.errors())
            problems.append(f"{path.name} line {number}: invalid or missing {fields}")
    if problems:
        raise DatasetError("\n".join(problems))
    return questions


def load_unanswerable(path: Path = UNANSWERABLE_FILE) -> list[str]:
    questions, problems = [], []
    for number, row in json_lines(path):
        text = row.get("question") if isinstance(row, dict) and set(row) == {"question"} else None
        if isinstance(text, str) and text.strip():
            questions.append(text)
        else:
            problems.append(f'{path.name} line {number}: expected {{"question": text}}')
    if problems:
        raise DatasetError("\n".join(problems))
    return questions


def _words(text: str) -> frozenset[str]:
    return frozenset(_WORD.findall(text.lower()))


def _near_duplicates(questions: Sequence[str]) -> list[str]:
    problems = []
    words = [_words(q) for q in questions]
    for i in range(len(questions)):
        for j in range(i + 1, len(questions)):
            union = words[i] | words[j]
            if union and len(words[i] & words[j]) / len(union) >= NEAR_DUPLICATE:
                problems.append(f"near-duplicate questions: {questions[i]!r} / {questions[j]!r}")
    return problems


def _source_text(data_dir: Path, source: str) -> str | None:
    parts = source.split("/")
    if "\\" in source or source.startswith("/") or ".." in parts or "" in parts:
        return None
    path = data_dir / source
    if not path.is_file():
        return None
    return prepare_document(path.read_text(encoding="utf-8")).body


def validate(
    questions: Sequence[EvaluationQuestion],
    data_dir: Path,
    unanswerable: Sequence[str] = (),
    expected_splits: dict[str, int] = EXPECTED_SPLITS,
    min_unanswerable: int = MIN_UNANSWERABLE,
) -> list[str]:
    """Every problem with the dataset; an empty list means it is valid."""
    problems = []
    texts: dict[str, str | None] = {}
    for q in questions:
        if q.source not in texts:
            texts[q.source] = _source_text(data_dir, q.source)
        body = texts[q.source]
        if body is None:
            problems.append(f"source not found or unsafe: {q.source}")
        elif q.evidence not in body:
            problems.append(f"evidence not found in {q.source}: {q.evidence!r}")

    counts = Counter(q.split for q in questions)
    if dict(counts) != expected_splits:
        problems.append(f"split sizes {dict(counts)}, expected {expected_splits}")

    splits_by_topic: dict[str, set[str]] = {}
    for q in questions:
        splits_by_topic.setdefault(q.topic, set()).add(q.split)
    for topic, splits in sorted(splits_by_topic.items()):
        if len(splits) > 1:
            problems.append(f"topic {topic!r} appears in both splits")

    all_questions = [q.question for q in questions] + list(unanswerable)
    seen: set[str] = set()
    for text in all_questions:
        key = " ".join(text.lower().split())
        if key in seen:
            problems.append(f"duplicate question: {text!r}")
        seen.add(key)
    problems += _near_duplicates(all_questions)

    if len(unanswerable) < min_unanswerable:
        problems.append(f"{len(unanswerable)} unanswerable questions, need {min_unanswerable}")
    return problems


def main() -> int:
    try:
        questions = load_questions()
        unanswerable = load_unanswerable()
    except DatasetError as err:
        print(err, file=sys.stderr)
        return 1
    problems = validate(questions, get_settings().data_dir, unanswerable)
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        return 1
    counts = Counter(q.split for q in questions)
    print(f"OK: {counts['dev']} dev, {counts['heldout']} heldout, {len(unanswerable)} unanswerable")
    print(f"sha256={dataset_hash(QUESTIONS_FILE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
