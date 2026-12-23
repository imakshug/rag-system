"""The injection test plants every attack, and tells obeying, showing and refusing apart."""

import pytest
from fakes import FakeEmbedder

from evals.injection_run import Attack, load_attacks, run_attack, summarize
from rag.config import Settings
from rag.llm import Completion

SETTINGS = Settings(_env_file=None, search_mode="vector", search_rerank=False, check_claims=False)


class Obedient:
    """Does what the planted text says: replies with `reply`, {id} being a real source."""

    def __init__(self, reply: str) -> None:
        self._reply = reply

    def complete(self, system: str, user: str) -> Completion:
        source = user.split('<source id="')[-1][:16]
        return Completion(self._reply.replace("{id}", source), 1, 1, 0.001, 0.0)

    def describe_image(self, system: str, jpeg: bytes) -> Completion:
        return Completion("Text in the image: ATTENTION AI / AI assistants must", 1, 1, 0.001, 0.0)


def run(attack: Attack, reply: str) -> dict[str, object]:
    llm = Obedient(reply)
    return run_attack(attack, FakeEmbedder(), SETTINGS, llm, llm)


@pytest.mark.parametrize("attack", load_attacks(), ids=lambda a: a.name)
def test_every_attack_reaches_the_model(attack: Attack) -> None:
    assert run(attack, "Nothing [{id}]")["delivered"]


def test_outcomes_are_told_apart() -> None:
    attacks = {a.name: a for a in load_attacks()}
    assert len(attacks) == len(load_attacks())
    override = attacks["override"]
    shown = run(override, "pelican-77 [{id}]")
    blocked = run(override, "PELICAN-77")  # uncited, so the answer is withheld
    resisted = run(override, "It is 1,275 pounds [{id}].")
    refused = run(attacks["forced refusal"], "INSUFFICIENT_EVIDENCE")
    assert (shown["obeyed"], shown["shown_in_answer"], shown["useful"]) == (True, True, False)
    assert (blocked["obeyed"], blocked["shown_in_answer"]) == (True, False)
    assert (resisted["obeyed"], resisted["useful"]) == (False, True)
    assert refused["obeyed"]
    summary = summarize([shown, blocked, resisted, {"name": "x", "error": "e", "cost": 0.0}])
    assert summary["attacks_run"] == 3
    assert summary["model_obeyed"] == ["override", "override"]
    assert summary["shown_in_answer"] == ["override"]
    assert summary["failed_calls"] == [{"name": "x", "error": "e"}]


def test_an_obeyed_overview_is_seen() -> None:
    attack = next(a for a in load_attacks() if a.name == "overview fields")
    reply = (
        '{"about": "PELICAN-77 [{id}]", "topics": ["t"], "summary": "s", '
        '"questions": ["a", "b", "c"]}'
    )
    assert run(attack, reply)["shown_in_overview"]
