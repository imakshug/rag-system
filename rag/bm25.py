"""Okapi BM25 keyword search over chunks, independent of the vector index.

Text is the chunk heading plus its body (as embedded), lower-cased and split into
words; identifiers such as `jsonable_encoder` are kept whole and also split at
underscores, so both `jsonable_encoder` and `encoder` match.
"""

import math
import re
from collections import Counter
from collections.abc import Sequence

from rag.embedding import document_input
from rag.models import Chunk

K1 = 1.5
B = 0.75
_TOKEN = re.compile(r"[a-z0-9_]+")
# Question words that carry no topic; dropping them keeps scores on the content words.
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "so",
        "that",
        "the",
        "this",
        "to",
        "use",
        "using",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    ]
)


def tokenize(text: str) -> list[str]:
    tokens = []
    for word in _TOKEN.findall(text.lower()):
        parts = [p for p in word.split("_") if p]
        tokens += [word, *parts] if len(parts) > 1 else parts
    return [t for t in tokens if t not in STOPWORDS]


class BM25Index:
    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self._chunks = list(chunks)
        self._counts = [Counter(tokenize(document_input(c))) for c in self._chunks]
        self._lengths = [sum(c.values()) for c in self._counts]
        self._average = sum(self._lengths) / len(self._lengths) if self._lengths else 0.0
        frequency: Counter[str] = Counter()
        for counts in self._counts:
            frequency.update(counts.keys())
        n = len(self._chunks)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in frequency.items()}

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        """The `k` best-scoring chunks, best first; ties broken by chunk ID. Zero scores dropped."""
        terms = [t for t in set(tokenize(query)) if t in self._idf]
        if not terms or k < 1:
            return []
        scored = []
        for chunk, counts, length in zip(self._chunks, self._counts, self._lengths, strict=True):
            norm = K1 * (1 - B + B * length / self._average)
            score = sum(
                self._idf[t] * counts[t] * (K1 + 1) / (counts[t] + norm)
                for t in terms
                if t in counts
            )
            if score > 0:
                scored.append((chunk, score))
        scored.sort(key=lambda pair: (-pair[1], pair[0].id))
        return scored[:k]
