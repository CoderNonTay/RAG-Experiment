from __future__ import annotations

import re
import unicodedata
from functools import lru_cache


STOPWORDS = {
    "a",
    "about",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "because",
    "by",
    "can",
    "could",
    "did",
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
    "may",
    "more",
    "most",
    "of",
    "on",
    "or",
    "our",
    "should",
    "simple",
    "such",
    "than",
    "that",
    "the",
    "their",
    "them",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "to",
    "too",
    "use",
    "used",
    "using",
    "was",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
    "would",
}


def strip_accents(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("-", " ").replace("_", " ").replace("/", " ")
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    text = strip_accents(text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def entity_keys(name: object) -> tuple[str, ...]:
    """Sinh các khóa khớp thực thể từ một tên (dùng chung cho graph/retrieval).

    Trả về tuple gồm dạng normalized (có khoảng trắng) và dạng compact (bỏ trắng),
    đã loại trùng. Helper chung để tránh định nghĩa lặp ở nhiều module.
    """
    cleaned = str(name or "").strip()
    normalized = normalize_text(cleaned) or cleaned.casefold()
    compact = normalized.replace(" ", "")
    return tuple(dict.fromkeys(key for key in (normalized, compact) if key))


def _split_camel_and_acronym(token: str) -> list[str]:
    parts = re.findall(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[0-9]+", token)
    if not parts:
        return [token]
    return parts


@lru_cache(maxsize=4096)
def tokenize(text: str) -> tuple[str, ...]:
    if not text:
        return tuple()

    raw_tokens = re.findall(r"[A-Za-z0-9]+", text.replace("-", " ").replace("_", " ").replace("/", " "))
    tokens: list[str] = []

    for raw in raw_tokens:
        parts = _split_camel_and_acronym(raw)
        lowered = [strip_accents(part).lower() for part in parts if strip_accents(part)]
        if not lowered:
            continue

        for piece in lowered:
            if piece and piece not in STOPWORDS:
                tokens.append(piece)

        if len(lowered) > 1:
            collapsed = "".join(lowered)
            if collapsed and collapsed not in STOPWORDS:
                tokens.append(collapsed)

    return tuple(tokens)

