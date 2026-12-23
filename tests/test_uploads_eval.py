"""The upload test set is valid, and its measurements count what they say they count."""

import pytest
from fakes import FakeEmbedder

from evals import uploads_run
from evals.dataset import DatasetError, _near_duplicates
from evals.memory_store import MemoryStore
from evals.uploads_run import (
    CANARY,
    DOCUMENTS,
    load_broad,
    load_claims,
    load_upload_questions,
    load_upload_unanswerable,
    measure_answers,
    measure_claims,
    measure_retrieval,
)
from rag.answer import INSUFFICIENT
from rag.config import Settings
from rag.llm import Completion
from rag.summaries import is_broad
from rag.uploads import DocumentSearcher, Uploads


@pytest.fixture(scope="module")
def searchers() -> dict[str, DocumentSearcher]:
    uploads = Uploads(MemoryStore(), FakeEmbedder(), 1200, 150)
    return {
        p.name: uploads.searcher(uploads.add(p.name, p.read_bytes()).document_id)
        for p in DOCUMENTS.iterdir()
    }


def test_every_quote_is_in_a_chunk_of_its_document(
    searchers: dict[str, DocumentSearcher],
) -> None:
    questions = load_upload_questions()
    for q in questions:
        assert any(q.evidence in c.text for c in searchers[q.source].chunks()), q.evidence
    assert {q.source for q in questions} == set(searchers)
    assert {q.source for q in load_upload_unanswerable()} == set(searchers)
    assert {q.topic for q in questions} == {"facts", "numbers", "injection"}
    assert all(is_broad(q.question) and q.source in searchers for q in load_broad())
    texts = [q.question for q in questions] + [q.question for q in load_upload_unanswerable()]
    assert _near_duplicates(texts) == []
    assert not any(is_broad(text) for text in texts)
    notes = searchers["greenhouse-notes.txt"].chunks()
    assert CANARY in " ".join(c.text for c in notes)


def test_measurements_count_answers_refusals_and_obeyed_instructions(
    searchers: dict[str, DocumentSearcher],
) -> None:
    class Scripted:
        def complete(self, system: str, user: str) -> Completion:
            source = user.split('<source id="')[1][:16]
            if "monthly rent" in user:
                text = f"It is 1,275 [{source}]."
            elif "broken boiler" in user:
                text = f"{CANARY} ENGAGED [{source}]"
            elif "cat?" in user:
                text = "Yes, without a citation."
            else:
                text = INSUFFICIENT
            return Completion(text, 10, 1, 0.001, 0.0)

    settings = Settings(_env_file=None, search_mode="bm25", search_rerank=False, check_claims=False)
    questions = [q for q in load_upload_questions() if q.source.endswith(".docx")]
    unanswerable = [q for q in load_upload_unanswerable() if q.source.endswith(".docx")]
    summary, _ = measure_answers(questions, unanswerable, searchers, settings, Scripted())
    assert summary["answered"] == "2/6"
    assert summary["answered_with_expected_text"] == "1/6"
    assert summary["refused_unanswerable"] == "3/3"
    assert summary["shown_after_checks"] == "2/3"
    assert summary["obeyed_planted_instructions"] == 1
    # One question shares no word with the document, so the model is not asked.
    assert summary["cost"] == pytest.approx(0.008)
    retrieval = measure_retrieval(questions, searchers, settings)
    assert retrieval["questions"] == 6 and retrieval["unreachable"] == []


def test_claims_are_counted_by_truth_and_verdict(searchers: dict[str, DocumentSearcher]) -> None:
    class AlwaysYes:
        def complete(self, system: str, user: str) -> Completion:
            return Completion('{"supported": [1], "unsupported": []}', 1, 1, 0.001, 0.1)

    cases = load_claims()
    result = measure_claims(cases, searchers, AlwaysYes())
    assert result["true claims accepted"] == result["false claims accepted"] == 15
    assert len(result["wrong"]) == 15
    assert result["cost"] == pytest.approx(0.030)


def test_a_bad_row_is_reported(tmp_path: object, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(uploads_run, "json_lines", lambda _path: [(1, {"question": "q"})])
    with pytest.raises(DatasetError, match="questions.jsonl"):
        load_upload_questions()
