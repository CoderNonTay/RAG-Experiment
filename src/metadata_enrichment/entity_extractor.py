from __future__ import annotations

import re

from ..common.tokenizer import normalize_text


KNOWN_ENTITIES = [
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


def extract_entities(text: str) -> list[str]:
    return [
        entity
        for entity in sorted(KNOWN_ENTITIES, key=len, reverse=True)
        if _contains_phrase(text, entity)
    ]
