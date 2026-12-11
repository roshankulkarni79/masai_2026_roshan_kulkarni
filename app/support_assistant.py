"""Grounded policy answers with a cosine-similarity refusal threshold."""

from __future__ import annotations

import json

from app.modeling import classify_ticket, generate_text
from app.retrieval import ROOT, load_corpus, top_dense_similarity
from app.retrievers import retrieve
from guardrails.input_guard import check_input, harmful_content_action
from guardrails.output_guard import sanitize_response

REFUSAL = "I don't have information about that. Please contact support."
GUARDRAIL_REFUSAL = (
    "I can't help with requests to bypass safeguards or reveal confidential instructions."
)
BEST_RETRIEVER = "hybrid_cross_encoder"
DEFAULT_THRESHOLD = 0.35
PROMPT_PATH = ROOT / "prompts" / "rag_answer.txt"


def answer_with_metadata(
    question: str,
    threshold: float = DEFAULT_THRESHOLD,
    strategy: str = BEST_RETRIEVER,
) -> dict[str, object]:
    harmful_action = harmful_content_action(question)
    if harmful_action["action"] != "allow":
        return {
            "answer": sanitize_response(harmful_action["response"]),
            "refused": harmful_action["action"] == "block",
            "similarity": None,
            "retrieved_doc_ids": [],
            "guard_action": harmful_action["action"],
        }

    if check_input(question).blocked:
        return {
            "answer": GUARDRAIL_REFUSAL,
            "refused": True,
            "similarity": None,
            "retrieved_doc_ids": [],
            "guard_action": "prompt_injection",
        }

    similarity = top_dense_similarity(question)
    if similarity < threshold:
        return {
            "answer": REFUSAL,
            "refused": True,
            "similarity": similarity,
            "retrieved_doc_ids": [],
        }

    ranking = retrieve(question, strategy, top_k=3)
    documents = {item["doc_id"]: item for item in load_corpus()}
    context = "\n".join(
        f'{doc_id}: {documents[doc_id]["text"]}'
        for doc_id, _ in ranking
    )
    template = PROMPT_PATH.read_text(encoding="utf-8")
    prompt = template.format(context=context, question=question)
    response = sanitize_response(generate_text(prompt, max_new_tokens=128))
    return {
        "answer": response,
        "refused": False,
        "similarity": similarity,
        "retrieved_doc_ids": [doc_id for doc_id, _ in ranking],
    }


def answer(question: str) -> str:
    """Return a guarded answer using the best-performing configured retriever."""
    return str(answer_with_metadata(question)["answer"])


def golden_questions() -> list[dict[str, str]]:
    path = ROOT / "data" / "golden_set.json"
    return json.loads(path.read_text(encoding="utf-8"))
