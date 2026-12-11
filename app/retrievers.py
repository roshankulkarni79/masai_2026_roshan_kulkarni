"""Dense, BM25, reciprocal-rank-fusion, and cross-encoder retrieval."""

from __future__ import annotations

import math
import re
from functools import lru_cache
from typing import Any

from app.retrieval import dense_retrieve, indexed_text, load_corpus

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
RRF_K = 60
TOP_K = 10


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def bm25_retrieve(question: str, top_k: int = TOP_K) -> list[tuple[str, float]]:
    documents = load_corpus()
    tokenized = [tokenize(indexed_text(document)) for document in documents]
    query_terms = tokenize(question)
    if not query_terms:
        return []

    document_frequencies: dict[str, int] = {}
    for terms in tokenized:
        for term in set(terms):
            document_frequencies[term] = document_frequencies.get(term, 0) + 1

    average_length = sum(map(len, tokenized)) / len(tokenized)
    k1, b = 1.5, 0.75
    scored: list[tuple[str, float]] = []
    for document, terms in zip(documents, tokenized):
        frequencies: dict[str, int] = {}
        for term in terms:
            frequencies[term] = frequencies.get(term, 0) + 1
        score = 0.0
        for term in query_terms:
            frequency = frequencies.get(term, 0)
            if not frequency:
                continue
            df = document_frequencies[term]
            inverse_frequency = math.log1p(
                (len(documents) - df + 0.5) / (df + 0.5)
            )
            length_norm = frequency + k1 * (
                1.0 - b + b * len(terms) / average_length
            )
            score += inverse_frequency * frequency * (k1 + 1.0) / length_norm
        if score > 0:
            scored.append((document["doc_id"], score))
    return sorted(scored, key=lambda item: (-item[1], item[0]))[:top_k]


def hybrid_retrieve(question: str, top_k: int = TOP_K) -> list[tuple[str, float]]:
    dense = dense_retrieve(question, top_k=TOP_K)
    sparse = bm25_retrieve(question, top_k=TOP_K)
    scores: dict[str, float] = {}
    for ranking in (dense, sparse):
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]


@lru_cache(maxsize=1)
def get_cross_encoder() -> Any:
    from sentence_transformers import CrossEncoder

    model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    return CrossEncoder(model_name)


def cross_encoder_retrieve(question: str, top_k: int = TOP_K) -> list[tuple[str, float]]:
    candidates = hybrid_retrieve(question, top_k=TOP_K)
    if not candidates:
        return []
    by_id = {document["doc_id"]: indexed_text(document) for document in load_corpus()}
    pairs = [[question, by_id[doc_id]] for doc_id, _ in candidates]
    scores = get_cross_encoder().predict(pairs)
    reranked = [
        (doc_id, float(score))
        for (doc_id, _), score in zip(candidates, scores)
    ]
    return sorted(reranked, key=lambda item: (-item[1], item[0]))[:top_k]


def retrieve(question: str, strategy: str, top_k: int = TOP_K) -> list[tuple[str, float]]:
    strategies = {
        "dense": dense_retrieve,
        "bm25": bm25_retrieve,
        "hybrid_rrf": hybrid_retrieve,
        "hybrid_cross_encoder": cross_encoder_retrieve,
    }
    if strategy not in strategies:
        raise ValueError(f"Unknown retrieval strategy: {strategy}")
    return strategies[strategy](question, top_k=top_k)
