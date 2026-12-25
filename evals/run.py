"""Retrieval evaluation: Recall@k, MRR and seconds per query.

    python -m evals.run                       dev questions, vector search, k=5
    python -m evals.run --mode hybrid --rerank
    python -m evals.run --heldout             the held-out set: run once, at the end

Relevance rule (stated in every report): a retrieved chunk is relevant if its
`source` equals the question's `source` and its text contains the `evidence` quote
exactly. A quote that no single indexed chunk contains (split across chunks) can
never be found; such questions count as misses and are listed separately.
"""

import argparse
import json
import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, get_args

from evals.dataset import CODE_VERSION, QUESTIONS_FILE, DatasetError, dataset_hash, load_questions
from rag.config import ConfigError, Settings, get_settings
from rag.embedding import EmbeddingError
from rag.index import IndexStoreError
from rag.ingest import IngestError
from rag.models import Chunk, EvaluationQuestion, SearchResult
from rag.retrieve import DEFAULT_K, Retriever, SearchMode

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RELEVANCE_RULE = (
    "A retrieved chunk is relevant if its source equals the question's source and its "
    "text contains the evidence quote exactly. Quotes split across chunks count as not found."
)

# (question, k) -> ranked results
Search = Callable[[str, int], list[SearchResult]]


def is_relevant(chunk: Chunk, question: EvaluationQuestion) -> bool:
    return chunk.source == question.source and question.evidence in chunk.text


def first_relevant_rank(chunks: Sequence[Chunk], question: EvaluationQuestion) -> int | None:
    """1-based rank of the first relevant chunk, or None."""
    return next((i for i, c in enumerate(chunks, start=1) if is_relevant(c, question)), None)


def recall_at_k(ranks: Sequence[int | None], k: int) -> float:
    """Share of questions with a relevant chunk in the top k."""
    if not ranks:
        return 0.0
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def mean_reciprocal_rank(ranks: Sequence[int | None]) -> float:
    if not ranks:
        return 0.0
    return sum(1 / r for r in ranks if r is not None) / len(ranks)


def percentile(values: Sequence[float], p: float) -> float:
    """Nearest-rank percentile."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


def latency_summary(seconds: Sequence[float]) -> dict[str, float]:
    if not seconds:
        return {}
    summary = {f"p{p}": percentile(seconds, p) for p in (50, 90, 95, 99)}
    return summary | {"max": max(seconds), "mean": sum(seconds) / len(seconds)}


@dataclass(frozen=True)
class QuestionResult:
    question: str
    source: str
    topic: str
    rank: int | None
    reachable: bool  # some indexed chunk contains the evidence
    seconds: float
    retrieved: list[str]  # "source#position" of each result, best first


def evaluate(
    questions: Sequence[EvaluationQuestion],
    search: Search,
    all_chunks: Sequence[Chunk],
    k: int = DEFAULT_K,
) -> dict[str, Any]:
    """Run every question once and return totals plus per-question results."""
    rows = []
    for q in questions:
        started = time.perf_counter()
        results = search(q.question, k)
        seconds = time.perf_counter() - started
        chunks = [r.chunk for r in results]
        rows.append(
            QuestionResult(
                question=q.question,
                source=q.source,
                topic=q.topic,
                rank=first_relevant_rank(chunks, q),
                reachable=any(is_relevant(c, q) for c in all_chunks),
                seconds=seconds,
                retrieved=[f"{c.source}#{c.position}" for c in chunks],
            )
        )
    ranks = [r.rank for r in rows]
    found = sum(1 for r in ranks if r is not None)
    return {
        "questions": len(rows),
        "found": found,
        f"recall_at_{k}": recall_at_k(ranks, k),
        "mrr": mean_reciprocal_rank(ranks),
        "seconds_per_query": latency_summary([r.seconds for r in rows]),
        "unreachable": [r.question for r in rows if not r.reachable],
        "misses": [r.question for r in rows if r.rank is None and r.reachable],
        "results": [asdict(r) for r in rows],
    }


def _configuration(
    settings: Settings, mode: str, rerank: bool, k: int, split: str
) -> dict[str, Any]:
    return {
        "split": split,
        "mode": mode,
        "rerank": rerank,
        "k": k,
        "embedding_model": settings.embedding_model,
        "embedding_model_revision": settings.embedding_model_revision,
        "reranker_model": settings.reranker_model if rerank else None,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "code_version": CODE_VERSION,
        "dataset_sha256": dataset_hash(QUESTIONS_FILE),
        "relevance_rule": RELEVANCE_RULE,
    }


def save(report: dict[str, Any], folder: Path = RESULTS_DIR) -> Path:
    config = report["configuration"]
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    name = f"{stamp}-{config['split']}-{config['mode']}{'-rerank' if config['rerank'] else ''}"
    name += f"-c{config['chunk_size']}.json"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path


def summary_line(report: dict[str, Any]) -> str:
    c = report["configuration"]
    lat = report["seconds_per_query"]
    variant = c["mode"] + (" + rerank" if c["rerank"] else "")
    k, total = c["k"], report["questions"]
    recall = report[f"recall_at_{k}"]
    return (
        f"{variant} ({c['split']}, {total} questions, chunk {c['chunk_size']}): "
        f"Recall@{k} {recall:.3f} ({report['found']}/{total}), MRR {report['mrr']:.3f}, "
        f"s/query p50 {lat['p50']:.3f} p95 {lat['p95']:.3f} max {lat['max']:.3f}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.run")
    parser.add_argument("--mode", choices=get_args(SearchMode), default="vector")
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("-k", type=int, default=DEFAULT_K)
    parser.add_argument("--heldout", action="store_true", help="evaluate the held-out split")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args(argv)
    split = "heldout" if args.heldout else "dev"
    try:
        settings = get_settings()
        questions = [q for q in load_questions() if q.split == split]
        with Retriever.from_settings(settings) as retriever:
            report = evaluate(
                questions,
                lambda text, k: retriever.search(text, k=k, mode=args.mode, rerank=args.rerank),
                retriever.chunks(),
                args.k,
            )
    except (ConfigError, DatasetError, IngestError, IndexStoreError, EmbeddingError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    report = {
        "configuration": _configuration(settings, args.mode, args.rerank, args.k, split)
    } | report
    print(summary_line(report))
    for question in report["unreachable"]:
        print(f"  evidence split across chunks: {question}")
    for question in report["misses"]:
        print(f"  miss: {question}")
    if not args.no_save:
        print(f"Saved {save(report)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
