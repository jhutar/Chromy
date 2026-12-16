"""Pure ranking helpers for keyword (BM25) and hybrid (RRF) search."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from enum import Enum

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class QueryMode(str, Enum):
    """Search mode for the ``query`` command."""

    KEYWORD = "keyword"
    SEMANTIC = "semantic"
    HYBRID = "hybrid"


def tokenize(text: str) -> list[str]:
    """Lowercase ``text`` and split it into alphanumeric word tokens."""
    return _TOKEN_RE.findall(text.lower())


def bm25_scores(
    query_tokens: Sequence[str],
    documents: Sequence[str],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """
    Compute the BM25 relevance score of each document for the query tokens.

    Args:
        query_tokens (Sequence[str]): Tokenized query terms.
        documents (Sequence[str]): The candidate document texts.
        k1 (float): Term-frequency saturation parameter.
        b (float): Length-normalization parameter.

    Returns:
        list[float]: One BM25 score per document (higher is more relevant).
    """

    if not query_tokens or not documents:
        return [0.0] * len(documents)

    doc_tokens = [tokenize(document) for document in documents]
    doc_lengths = [len(tokens) for tokens in doc_tokens]
    avgdl = sum(doc_lengths) / len(doc_lengths) or 1.0
    doc_frequencies = Counter(token for tokens in doc_tokens for token in set(tokens))
    total_docs = len(documents)

    scores: list[float] = []
    for tokens, doc_length in zip(doc_tokens, doc_lengths, strict=True):
        term_frequencies = Counter(tokens)
        score = 0.0
        for term in query_tokens:
            tf = term_frequencies.get(term, 0)
            if tf == 0:
                continue
            df = doc_frequencies[term]
            idf = math.log(1 + (total_docs - df + 0.5) / (df + 0.5))
            score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_length / avgdl))
        scores.append(score)

    return scores


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    k: int = 60,
) -> list[tuple[str, float]]:
    """
    Fuse multiple ranked id lists into one ranking with Reciprocal Rank Fusion.

    Each id earns ``1 / (k + rank)`` points from every ranking it appears in,
    and ids are returned sorted by total score (descending).

    Args:
        rankings (Sequence[Sequence[str]]): Ranked lists of record ids, best
            first. Empty or partial lists are allowed.
        k (int): The smoothing constant in the RRF formula.

    Returns:
        list[tuple[str, float]]: ``(id, fused_score)`` pairs, best first.
    """

    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, record_id in enumerate(ranking, start=1):
            scores[record_id] = scores.get(record_id, 0.0) + 1 / (k + rank)

    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
