"""Local text generation with an explicit deterministic offline fallback."""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from typing import Any

from app.retrievers import tokenize

LABELS = (
    "delivery_delay",
    "refund",
    "wrong_item",
    "payment_failure",
    "food_quality",
    "account",
)


@lru_cache(maxsize=1)
def _load_text_model() -> tuple[Any, Any]:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    model_name = os.environ.get("PARTD_GENERATION_MODEL", "google/flan-t5-small")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    model.eval()
    return tokenizer, model


def _lexical_category(text: str) -> str:
    lowered = text.lower()
    rules = (
        ("payment_failure", ("payment", "upi", "card", "wallet", "deduct", "charged", "debit", "paid")),
        ("wrong_item", ("wrong", "different dish", "missing", "item", "bag", "someone else's food")),
        ("food_quality", ("stale", "cold", "spoiled", "hair", "soggy", "undercooked", "quality", "smelled")),
        ("delivery_delay", ("late", "rider", "waiting", "delivery time", "arrived after")),
        ("account", ("account", "login", "log in", "phone number", "otp", "address", "profile")),
        ("refund", ("refund", "money back", "reimbursement", "reimburse")),
    )
    for label, terms in rules:
        if any(term in lowered for term in terms):
            return label
    return "refund"


def _few_shot_category(prompt: str, ticket_text: str) -> str:
    pairs = re.findall(
        r'Ticket:\s*"([^"]+)"\s*JSON:\s*\{"category":\s*"([a-z_]+)"\}',
        prompt,
        flags=re.IGNORECASE,
    )
    target = set(tokenize(ticket_text))
    best_label = ""
    best_score = 0.0
    for example, label in pairs:
        tokens = set(tokenize(example))
        score = len(target & tokens) / max(1, len(target | tokens))
        if score > best_score:
            best_label, best_score = label, score
    return best_label if best_label else _lexical_category(ticket_text)


def _stub_generate(prompt: str) -> str:
    if "Required output format" in prompt and '"category"' in prompt:
        matches = re.findall(r"Ticket:\s*(?:\"([^\"]+)\"|([^\r\n]+))", prompt)
        ticket = (matches[-1][0] or matches[-1][1]).strip() if matches else prompt
        if "Worked examples:" in prompt:
            category = _few_shot_category(prompt, ticket)
        else:
            category = _lexical_category(ticket)
        return json.dumps({"category": category})

    if "Context:" in prompt and "Question:" in prompt:
        context = prompt.split("Context:", 1)[1].split("Question:", 1)[0].strip()
        policy = next((line.strip() for line in context.splitlines() if line.strip()), "")
        if policy:
            policy = re.sub(r"^ZPOL-[A-Z]{2}-\d+:\s*", "", policy)
            return f"The relevant policy says: {policy}"
        return "I do not know."
    return ""


def generate_text(prompt: str, max_new_tokens: int = 128) -> str:
    """Generate greedily with Flan-T5, or use a deterministic local stub if absent."""
    if os.environ.get("PARTD_USE_STUB") == "1":
        return _stub_generate(prompt)
    try:
        tokenizer, model = _load_text_model()
    except ModuleNotFoundError as error:
        if error.name != "transformers":
            raise
        return _stub_generate(prompt)

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    output = model.generate(
        **inputs,
        do_sample=False,
        max_new_tokens=max_new_tokens,
    )
    return tokenizer.decode(output[0], skip_special_tokens=True).strip()


def classify_ticket(text: str, prompt: str) -> str | None:
    """Classify one ticket; return None for malformed or unsupported model output."""
    raw = generate_text(prompt.replace("{ticket_text}", text), max_new_tokens=64)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict) or set(parsed) != {"category"}:
        return None
    category = parsed["category"]
    if not isinstance(category, str) or category not in LABELS:
        return None
    return category


def text_generation_model_name() -> str:
    if os.environ.get("PARTD_USE_STUB") == "1":
        return "deterministic offline stub (PARTD_USE_STUB=1)"
    return os.environ.get("PARTD_GENERATION_MODEL", "google/flan-t5-small")
