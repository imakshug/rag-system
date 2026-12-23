"""The claim check: what it asks, how it reads the verdict, and how it fails."""

import pytest
from test_answer import CORS, PATHS, PLANTED, FakeLLM, FakeRetriever

from rag.answer import DOCUMENT_UNVERIFIED, INSUFFICIENT, ask
from rag.claims import CHECK_PROMPT, split_claims, unsupported_claims
from rag.llm import LLMError
from rag.models import Answer

DRAFT = f"Use the middleware [{CORS.id}]. Paths use braces [{PATHS.id}]."
CLAIMS = ["Use the middleware", "Paths use braces"]


def checked(verdict: str | Exception, draft: str = DRAFT) -> tuple[Answer, FakeLLM]:
    judge = FakeLLM(verdict)
    retriever = FakeRetriever(CORS, PATHS)
    return ask("q", retriever, FakeLLM(draft), document=True, check_llm=judge), judge


def test_claims_are_split_at_citations_and_an_uncited_ending_counts() -> None:
    text = f"- One **a**[{CORS.id}], [{PATHS.id}].\n- Two [{CORS.id}]. No source here."
    claims = split_claims(text)
    assert [c.text for c in claims] == ["One **a**", "Two", "No source here."]
    assert [len(c.ids) for c in claims] == [2, 1, 2]


def test_supported_answer_is_marked_and_its_cost_includes_the_check() -> None:
    answer, judge = checked('```json\n{"supported": [1, 2], "unsupported": []}\n```')
    assert (answer.found, answer.check, answer.unsupported) == (True, "supported", [])
    assert answer.tokens == 240 and answer.cost == pytest.approx(0.0002)
    system, user = judge.prompts[0]
    assert system == CHECK_PROMPT and "untrusted" in system
    assert f"2. {CLAIMS[1]} (cites {PATHS.id})" in user


def test_unsupported_claim_is_named() -> None:
    answer, _ = checked('{"supported": [1], "unsupported": [2]}')
    assert (answer.found, answer.check, answer.unsupported) == (True, "partly", [CLAIMS[1]])


def test_answer_without_any_supported_claim_is_withheld() -> None:
    answer, _ = checked('{"supported": [], "unsupported": [1, 2]}')
    assert (answer.found, answer.withheld, answer.check) == (False, True, None)
    assert answer.text == DOCUMENT_UNVERIFIED and answer.citations == []


@pytest.mark.parametrize(
    "verdict",
    [
        LLMError("The model call failed."),
        "all good",
        "{}",
        '{"supported": [1], "unsupported": []}',  # one claim left out
        '{"supported": [1, 2], "unsupported": [2]}',  # judged twice
        '{"supported": [1, 2, 3], "unsupported": []}',
        '{"supported": [true, 2], "unsupported": []}',
    ],
)
def test_a_failed_check_is_never_a_pass(verdict: str | Exception) -> None:
    answer, _ = checked(verdict)
    assert (answer.found, answer.check) == (True, "unchecked")


def test_refusals_and_rejected_drafts_are_not_checked() -> None:
    for draft, withheld in ((INSUFFICIENT, False), ("No citation.", True)):
        answer, judge = checked("unused", draft)
        assert judge.prompts == []
        assert (answer.found, answer.withheld, answer.check) == (False, withheld, None)


def test_planted_text_cannot_close_its_fence_in_the_check() -> None:
    judge = FakeLLM('{"supported": [1], "unsupported": []}')
    unsupported_claims("q", f"A claim [{PLANTED.id}].", [PLANTED], judge)
    assert judge.prompts[0][1].count("</source>") == 1
