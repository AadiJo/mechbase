"""BM25 sparse vectors for exact-term matching (team numbers, part names like "MK4i").

Documents carry the BM25 term-frequency part. Qdrant applies IDF at query time through the
collection's `Modifier.IDF`, so the index needs no global statistics beyond average length.
"""

import re
import unicodedata
from collections import Counter
from hashlib import blake2b

from qdrant_client import models

K1 = 1.2
B = 0.75
TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    {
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
        "has",
        "have",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "my",
        "of",
        "on",
        "or",
        "our",
        "so",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
)


def tokenize(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return [_stem(token) for token in TOKEN.findall(normalized) if token not in STOPWORDS]


def document_vector(text: str, average_length: float) -> models.SparseVector:
    tokens = tokenize(text)
    counts = Counter(tokens)
    norm = K1 * (1 - B + B * len(tokens) / max(average_length, 1.0))
    weights = {_index(token): count * (K1 + 1) / (count + norm) for token, count in counts.items()}
    return _sparse(weights)


def query_vector(text: str) -> models.SparseVector:
    return _sparse({_index(token): 1.0 for token in set(tokenize(text))})


def _stem(token: str) -> str:
    """Fold simple plurals so "rollers" matches "roller". Leaves numbers and short words alone."""
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss") and not token.isdigit():
        return token[:-1]
    return token


def _index(token: str) -> int:
    return int.from_bytes(blake2b(token.encode(), digest_size=4).digest(), "big")


def _sparse(weights: dict[int, float]) -> models.SparseVector:
    indices = sorted(weights)
    return models.SparseVector(indices=indices, values=[weights[index] for index in indices])
