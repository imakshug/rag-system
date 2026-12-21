"""Phase 8 tests: retrieval metrics and the evaluation report."""

import json
from pathlib import Path

import pytest

from evals.run import (
    RELEVANCE_RULE,
    evaluate,
    first_relevant_rank,
    latency_summary,
    mean_reciprocal_rank,
    percentile,
    recall_at_k,
    save,
    summary_line,
)
from rag.models import Chunk, EvaluationQuestion, SearchResult


def chunk(n: int, text: str, source: str = "a.md") -> Chunk:
    return Chunk(id=f"{n:016x}", text=text, source=source, heading="H", position=n)


Q = EvaluationQuestion(question="Q?", source="a.md", evidence="needle", split="dev", topic="t")
HIT = chunk(1, "has the needle here")
WRONG_SOURCE = chunk(2, "has the needle here", source="b.md")
MISS = chunk(3, "nothing")


def test_relevance_needs_both_source_and_evidence() -> None:
    assert first_relevant_rank([WRONG_SOURCE, MISS, HIT], Q) == 3
    assert first_relevant_rank([WRONG_SOURCE, MISS], Q) is None
    assert first_relevant_rank([], Q) is None


def test_recall_and_mrr_on_hand_built_ranks() -> None:
    ranks = [1, 3, None, 6]

    assert recall_at_k(ranks, 5) == pytest.approx(2 / 4)
    assert recall_at_k(ranks, 10) == pytest.approx(3 / 4)
    assert mean_reciprocal_rank(ranks) == pytest.approx((1 + 1 / 3 + 1 / 6) / 4)


def test_empty_inputs_give_zero() -> None:
    assert recall_at_k([], 5) == 0.0
    assert mean_reciprocal_rank([]) == 0.0
    assert mean_reciprocal_rank([None, None]) == 0.0
    assert latency_summary([]) == {}


def test_percentiles_and_latency_summary() -> None:
    values = [float(v) for v in range(1, 101)]

    assert percentile(values, 50) == 50 and percentile(values, 95) == 95
    assert percentile([0.2], 99) == 0.2
    summary = latency_summary([0.1, 0.3, 0.2])
    assert summary["max"] == 0.3 and summary["p50"] == 0.2
    assert summary["mean"] == pytest.approx(0.2)


def search_returning(*chunks: Chunk) -> "object":
    def search(question: str, k: int) -> list[SearchResult]:
        return [SearchResult(chunk=c, score=1.0, method="vector") for c in chunks[:k]]

    return search


def test_evaluate_counts_hits_misses_and_unreachable_quotes() -> None:
    reachable = Q.model_copy(update={"question": "reachable but missed"})
    split = Q.model_copy(update={"question": "split quote", "evidence": "needle here and more"})

    report = evaluate([Q, reachable, split], search_returning(MISS, HIT), [HIT, MISS], k=2)  # type: ignore[arg-type]

    assert report["questions"] == 3 and report["found"] == 2
    assert report["recall_at_2"] == pytest.approx(2 / 3)
    assert report["mrr"] == pytest.approx((1 / 2 + 1 / 2) / 3)
    assert report["unreachable"] == ["split quote"]
    assert report["misses"] == []
    assert report["results"][0]["retrieved"] == ["a.md#3", "a.md#1"]
    assert set(report["seconds_per_query"]) == {"p50", "p90", "p95", "p99", "max", "mean"}


def test_evaluate_lists_reachable_misses() -> None:
    report = evaluate([Q], search_returning(MISS), [HIT, MISS], k=5)  # type: ignore[arg-type]

    assert report["misses"] == ["Q?"] and report["unreachable"] == []
    assert report["results"][0]["rank"] is None


def test_report_is_saved_with_configuration(tmp_path: Path) -> None:
    report = evaluate([Q], search_returning(HIT), [HIT], k=5)  # type: ignore[arg-type]
    config = {
        "split": "dev",
        "mode": "vector",
        "rerank": False,
        "k": 5,
        "chunk_size": 800,
        "dataset_sha256": "abc",
        "relevance_rule": RELEVANCE_RULE,
    }
    report = {"configuration": config} | report

    path = save(report, tmp_path)

    assert path.name.endswith("-dev-vector-c800.json")
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["configuration"]["dataset_sha256"] == "abc"
    assert saved["recall_at_5"] == 1.0
    assert "Recall@5 1.000 (1/1)" in summary_line(report)
