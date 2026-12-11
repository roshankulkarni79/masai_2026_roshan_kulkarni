"""Sentence embeddings and persisted cosine-distance Chroma retrieval."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT / "data" / "help_center.json"
STORE_PATH = ROOT / "vector_store" / "partD_chroma"
COLLECTION_NAME = "help_center_policies"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EXPECTED_DIMENSION = 384
CHUNK_SIZE = 300


def load_corpus() -> list[dict[str, str]]:
    with CORPUS_PATH.open(encoding="utf-8") as file:
        documents = json.load(file)
    if not documents or any(not item.get("doc_id") or not item.get("text") for item in documents):
        raise ValueError("The help-centre corpus must contain doc_id and text for every document.")
    if len({item["doc_id"] for item in documents}) != len(documents):
        raise ValueError("The help-centre corpus contains duplicate document identifiers.")
    return documents


def indexed_text(document: dict[str, str]) -> str:
    return f'{document["doc_id"]}: {document["text"]}'


def recursive_character_split(text: str, chunk_size: int = CHUNK_SIZE) -> list[str]:
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive.")
    if len(text) <= chunk_size:
        return [text]
    for separator in ("\n\n", "\n", " ", ""):
        if separator == "":
            return [text[index:index + chunk_size] for index in range(0, len(text), chunk_size)]
        if separator in text:
            parts = text.split(separator)
            chunks: list[str] = []
            current = ""
            for part in parts:
                candidate = part if not current else current + separator + part
                if len(candidate) <= chunk_size:
                    current = candidate
                else:
                    if current:
                        chunks.append(current)
                    if len(part) > chunk_size:
                        chunks.extend(recursive_character_split(part, chunk_size))
                        current = ""
                    else:
                        current = part
            if current:
                chunks.append(current)
            return chunks
    raise AssertionError("Unreachable splitter state.")


@lru_cache(maxsize=1)
def get_embedder() -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL)


def encode(texts: list[str]) -> np.ndarray:
    vectors = np.asarray(
        get_embedder().encode(texts, normalize_embeddings=True, convert_to_numpy=True),
        dtype=np.float32,
    )
    if vectors.ndim != 2 or vectors.shape != (len(texts), EXPECTED_DIMENSION):
        raise AssertionError(
            f"Expected embedding shape ({len(texts)}, {EXPECTED_DIMENSION}), got {vectors.shape}."
        )
    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-6, rtol=0):
        raise AssertionError("Sentence embeddings must have unit length within 1e-6.")
    return vectors


def _client() -> Any:
    import chromadb

    STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(STORE_PATH))


def build_index() -> Any:
    """Rebuild the persistent cosine collection from the source JSON."""
    documents = load_corpus()
    strings = [indexed_text(document) for document in documents]
    vectors = encode(strings)
    chunks = [recursive_character_split(text, CHUNK_SIZE) for text in strings]
    if any(len(parts) != 1 for parts in chunks):
        raise AssertionError("The configured 300-character chunk size should keep each policy intact.")

    client = _client()
    existing = {getattr(item, "name", item) for item in client.list_collections()}
    if COLLECTION_NAME in existing:
        client.delete_collection(name=COLLECTION_NAME)
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,
    )
    collection.add(
        ids=[document["doc_id"] for document in documents],
        documents=strings,
        embeddings=vectors.tolist(),
        metadatas=[
            {"category": document["doc_id"].split("-")[1]}
            for document in documents
        ],
    )
    if collection.count() != len(documents):
        raise AssertionError("The persisted collection count does not match the source corpus.")
    return collection


def get_collection() -> Any:
    collection = _client().get_collection(name=COLLECTION_NAME, embedding_function=None)
    if collection.count() != len(load_corpus()):
        raise RuntimeError("The persisted retrieval index is stale; run scripts/partD_build_index.py.")
    return collection


def query_collection(
    question: str,
    top_k: int = 10,
    where: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    query_vector = encode([question])[0]
    return get_collection().query(
        query_embeddings=[query_vector.tolist()],
        n_results=top_k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )


def dense_retrieve(question: str, top_k: int = 10) -> list[tuple[str, float]]:
    result = query_collection(question, top_k=top_k)
    identifiers = result["ids"][0]
    distances = result["distances"][0]
    return [(doc_id, 1.0 - float(distance)) for doc_id, distance in zip(identifiers, distances)]


def top_dense_similarity(question: str) -> float:
    result = query_collection(question, top_k=1)
    distance = float(result["distances"][0][0])
    return 1.0 - distance
