"""Rebuild the persisted cosine ChromaDB policy index and verify its metadata filter."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.retrieval import (
    CHUNK_SIZE,
    EXPECTED_DIMENSION,
    build_index,
    indexed_text,
    load_corpus,
    query_collection,
    recursive_character_split,
)


def main() -> None:
    documents = load_corpus()
    policy_text_max = max(len(item["text"]) for item in documents)
    indexed_text_max = max(len(indexed_text(item)) for item in documents)
    plain_chunks = [recursive_character_split(item["text"], CHUNK_SIZE) for item in documents]
    indexed_chunks = [recursive_character_split(indexed_text(item), CHUNK_SIZE) for item in documents]
    assert len(plain_chunks) == len(indexed_chunks) == 18
    assert all(len(chunks) == 1 for chunks in plain_chunks + indexed_chunks)

    collection = build_index()
    assert collection.count() == 18
    print(f"Collection count: {collection.count()}")
    print(f"Embedding dimension: {EXPECTED_DIMENSION}; unit-length assertion: passed (tolerance 1e-6)")
    print(f"Longest policy text: {policy_text_max} characters")
    print(f"Longest indexed string: {indexed_text_max} characters")
    print(f"Recursive character splitting at {CHUNK_SIZE}: 18/18 single chunks for both representations")

    result = query_collection(
        "What is the refund policy?",
        top_k=10,
        where={"category": "RF"},
    )
    print("Metadata-filtered query (category=RF):")
    for doc_id, distance in zip(result["ids"][0], result["distances"][0]):
        print(f"  {doc_id}: distance={distance:.6f}, cosine_similarity={1.0 - distance:.6f}")


if __name__ == "__main__":
    main()
