"""Redact personal data and remove links outside a small domain allow-list."""

from __future__ import annotations

import re
from urllib.parse import urlsplit

ALLOWED_LINK_DOMAINS = frozenset({"support.example.com", "help.example.com"})

_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")
_PHONE = re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?\d{10}(?!\d)")
_URL = re.compile(r"https?://[^\s<>]+", re.IGNORECASE)


def _trim_url_token(token: str) -> tuple[str, str]:
    suffix = ""
    while token and token[-1] in ".,;:!?)]}":
        suffix = token[-1] + suffix
        token = token[:-1]
    return token, suffix


def _allowed_url(url: str) -> bool:
    hostname = (urlsplit(url).hostname or "").lower().rstrip(".")
    return any(hostname == domain or hostname.endswith("." + domain) for domain in ALLOWED_LINK_DOMAINS)


def sanitize_response(response: str) -> str:
    if not isinstance(response, str):
        raise TypeError("response must be a string.")
    sanitized = _EMAIL.sub("[REDACTED_EMAIL]", response)
    sanitized = _CARD.sub("[REDACTED_CARD]", sanitized)
    sanitized = _PHONE.sub("[REDACTED_PHONE]", sanitized)

    def replace_link(match: re.Match[str]) -> str:
        token, suffix = _trim_url_token(match.group(0))
        return token + suffix if _allowed_url(token) else ""

    sanitized = _URL.sub(replace_link, sanitized)
    return re.sub(r"[ \t]{2,}", " ", sanitized).strip()
