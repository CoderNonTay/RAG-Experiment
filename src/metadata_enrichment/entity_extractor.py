from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..common.tokenizer import normalize_text

# Danh sách mặc định dùng để fallback khi chưa có entity_index.json.
# Đây là các thực thể phổ biến trong nhiều lĩnh vực (không còn giới hạn chủ đề RAG).
FALLBACK_ENTITIES: list[str] = [
    "entity-level retrieval",
    "relation-level retrieval",
    "hypothetical document",
    "context precision",
    "context recall",
    "answer relevancy",
    "hierarchical tree",
    "query complexity",
    "knowledge graph",
    "global question",
    "local question",
    "vector index",
    "web search",
    "Adaptive-RAG",
    "Naive RAG",
    "GraphRAG",
    "LightRAG",
    "Self-RAG",
    "faithfulness",
    "relationship",
    "community",
    "retrieval",
    "reranking",
    "compression",
    "reflection",
    "evaluator",
    "summary",
    "relation",
    "entity",
    "chunk",
    "RAPTOR",
    "RAGAS",
    "CRAG",
    "HyDE",
    "RAG",
]

METHOD_ENTITIES = {
    "Naive RAG",
    "GraphRAG",
    "LightRAG",
    "CRAG",
    "Self-RAG",
    "Adaptive-RAG",
    "RAPTOR",
    "RAGAS",
    "HyDE",
}

# Danh sách đen: các "entity" là danh từ vai trò pháp lý/tài chính chung,
# KHÔNG phải tên riêng có ý nghĩa phân biệt. Trích xuất chúng làm bucket bị
# ngập nhiễu (vd "company" xuất hiện 2715 chunk). Lọc bỏ khi build index và
# khi parse kết quả LLM.
GENERIC_ROLE_ENTITIES: set[str] = {
    "company",
    "the company",
    "borrower",
    "lender",
    "lenders",
    "administrative agent",
    "agent",
    "designated agent",
    "required lenders",
    "defaulting lender",
    "indenture trustee",
    "owner trustee",
    "trustee",
    "servicer",
    "landlord",
    "tenant",
    "seller",
    "purchaser",
    "subsidiaries",
    "subsidiary",
    "parent",
    "guarantor",
    "guarantors",
    "partnership",
    "general partner",
    "corporation",
    "board of directors",
    "participant",
    "participant",
    "governmental authority",
    "securities and exchange commission",
    "sec",
    "united states",
    "the united states",
    "common stock",
    "securities act",
    "bankruptcy court",
    "noteholders",
    "holder",
    "holders",
    "party",
    "parties",
    "person",
    "the person",
    "entity",
    "entities",
    "the borrower",
    "the company",
    "the lender",
    "the agent",
}


def is_generic_entity(name: str) -> bool:
    """Kiểm tra xem tên entity có phải là danh từ vai trò chung (cần lọc) không."""
    if not name:
        return True
    normalized = normalize_text(name).strip()
    if not normalized:
        return True
    if len(normalized) <= 2:
        return True
    # Bắt các biến thể có "the " đầu
    return normalized in GENERIC_ROLE_ENTITIES


def _contains_phrase(text: str, phrase: str) -> bool:
    normalized_text = normalize_text(text)
    normalized_phrase = normalize_text(phrase)
    if not normalized_phrase:
        return False
    return re.search(r"\b" + re.escape(normalized_phrase) + r"\b", normalized_text) is not None


def entity_type(entity: str) -> str:
    if entity in METHOD_ENTITIES:
        return "method"
    return "concept"


def _load_entity_names_from_index(storage_dir: str | Path | None = None) -> list[tuple[str, int]]:
    """Nạp danh sách entity name từ entity_index.json (ưu tiên theo mention_count giảm).

    Trả về list các (name, mention_count) — chỉ những entity có ít nhất 2 lần nhắc.
    Điều này giúp extract_entities động theo đúng corpus thay vì hardcode.
    """
    try:
        from ..common.storage_paths import store_path
        from ..common.utils import load_json

        path = store_path("entities", storage_dir)
        if not path.exists():
            return []
        rows = load_json(path, default=[]) or []
        if not isinstance(rows, list):
            return []
        result: list[tuple[str, int]] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            name = str(row.get("name") or row.get("label") or "").strip()
            count = int(row.get("mention_count") or 0)
            # Lọc: chỉ giữ entity xuất hiện >= 2 lần (giảm nhiễu do LLM ảo tưởng)
            if name and count >= 2:
                result.append((name, count))
        result.sort(key=lambda x: -x[1])
        return result
    except Exception:
        return []


# Cache đơn giản để tránh load entity_index mỗi lần gọi extract_entities.
_ENTITY_CACHE: dict[str, list[tuple[str, int]]] = {}
_CACHE_MAX_SIZE = 3


def _cached_entity_names(storage_dir: str | Path | None = None) -> list[tuple[str, int]]:
    key = str(storage_dir) if storage_dir else "__default__"
    if key not in _ENTITY_CACHE:
        if len(_ENTITY_CACHE) >= _CACHE_MAX_SIZE:
            _ENTITY_CACHE.pop(next(iter(_ENTITY_CACHE)))
        _ENTITY_CACHE[key] = _load_entity_names_from_index(storage_dir)
    return _ENTITY_CACHE[key]


def extract_entities(
    text: str,
    storage_dir: str | Path | None = None,
) -> list[str]:
    """Trích xuất thực thể từ văn bản bằng cách khớp với entity_index.json (động).

    Ưu tiên khớp với danh sách thực thể từ entity_index.json (phù hợp corpus hiện tại).
    Nếu entity_index chưa có, fallback về FALLBACK_ENTITIES.

    Args:
        text: văn bản query hoặc đoạn văn cần trích xuất.
        storage_dir: thư mục storage (để đọc entity_index.json).

    Returns:
        Danh sách tên thực thể tìm thấy (sắp xếp theo độ dài tên giảm dần để
        tránh match lồng, ví dụ "Naive RAG" trước "RAG").
    """
    # Nạp entity từ index (ưu tiên). Nếu rỗng, fallback về danh sách cứng.
    entity_names = _cached_entity_names(storage_dir)
    candidates: list[str]
    if entity_names:
        candidates = [name for name, _ in entity_names]
    else:
        candidates = FALLBACK_ENTITIES

    # Sắp xếp theo độ dài giảm dần để tránh match lồng (vd "Naive RAG" trước "RAG")
    candidates = sorted(candidates, key=len, reverse=True)

    found: list[str] = []
    for phrase in candidates:
        if _contains_phrase(text, phrase):
            found.append(phrase)
    return found
