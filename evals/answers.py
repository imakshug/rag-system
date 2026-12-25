"""Answer-quality run: answer held-out and unanswerable questions with real model calls.

    python -m evals.answers --mode hybrid --rerank

Costs money (OpenRouter). Citation validity is checked automatically (every
citation names a retrieved chunk, enforced by `ask`); whether a cited chunk holds
the expected evidence is checked automatically too. Groundedness and correctness
need a person: the output is written for review in docs/answer-review.md.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, get_args

from evals.dataset import (
    CODE_VERSION,
    QUESTIONS_FILE,
    DatasetError,
    dataset_hash,
    load_questions,
    load_unanswerable,
)
from evals.run import RESULTS_DIR, is_relevant, latency_summary
from rag.answer import ask
from rag.config import ConfigError, get_settings
from rag.embedding import EmbeddingError
from rag.index import IndexStoreError
from rag.ingest import IngestError
from rag.llm import LLMError, OpenRouterClient
from rag.retrieve import DEFAULT_K, Retriever, SearchMode


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.answers")
    parser.add_argument("--mode", choices=get_args(SearchMode), default="vector")
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("-k", type=int, default=DEFAULT_K)
    args = parser.parse_args(argv)
    rows: list[dict[str, Any]] = []
    try:
        settings = get_settings()
        llm = OpenRouterClient.from_settings(settings)
        heldout = [q for q in load_questions() if q.split == "heldout"]
        cases = [(q.question, q) for q in heldout] + [(t, None) for t in load_unanswerable()]
        with Retriever.from_settings(settings) as retriever:
            for text, expected in cases:
                answer = ask(text, retriever, llm, args.k, args.mode, args.rerank)
                rows.append(
                    {
                        "question": text,
                        "answerable": expected is not None,
                        "expected_source": expected.source if expected else None,
                        "found": answer.found,
                        "cites_evidence": any(is_relevant(c, expected) for c in answer.citations)
                        if expected
                        else None,
                        "text": answer.text,
                        "citations": [
                            {"id": c.id, "source": c.source, "heading": c.heading, "text": c.text}
                            for c in answer.citations
                        ],
                        "tokens": answer.tokens,
                        "cost": answer.cost,
                        "seconds": answer.seconds,
                    }
                )
    except (
        ConfigError,
        DatasetError,
        IngestError,
        IndexStoreError,
        EmbeddingError,
        LLMError,
    ) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1

    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    costs = [r["cost"] for r in rows if r["cost"] is not None]
    cited = sum(bool(r["cites_evidence"]) for r in answerable)
    summary = {
        "model": llm.model,
        "mode": args.mode,
        "rerank": args.rerank,
        "k": args.k,
        "chunk_size": settings.chunk_size,
        "code_version": CODE_VERSION,
        "dataset_sha256": dataset_hash(QUESTIONS_FILE),
        "answered": f"{sum(r['found'] for r in answerable)}/{len(answerable)}",
        "answered_citing_evidence": f"{cited}/{len(answerable)}",
        "refused_unanswerable": f"{sum(not r['found'] for r in unanswerable)}/{len(unanswerable)}",
        "tokens_total": sum(r["tokens"] for r in rows),
        "cost_total": sum(costs) if costs else None,
        "seconds": latency_summary([r["seconds"] for r in rows]),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = RESULTS_DIR / f"{stamp}-answers-{args.mode}{'-rerank' if args.rerank else ''}.json"
    path.write_text(json.dumps({"summary": summary, "answers": rows}, indent=2) + "\n", "utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
