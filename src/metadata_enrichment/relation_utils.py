from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..common.tokenizer import normalize_text


STANDARD_RELATION_FIELDS = ("source", "relation", "target")
ALTERNATE_RELATION_FIELDS = (
    ("head", "predicate", "tail"),
    ("subject", "type", "object"),
)
GENERIC_ENTITY_SUFFIXES = {"system", "framework", "method", "approach", "module"}
BLACKLISTED_ENTITY_NAMES = {
    "method",
    "methods",
    "system",
    "systems",
    "approach",
    "approaches",
    "model",
    "models",
    "data",
    "paper",
    "result",
    "results",
    "experiment",
    "experiments",
    "task",
    "performance",
    "section",
    "table",
    "figure",
}
RELATION_ALIASES = {
    "utilizes": "uses",
    "utilises": "uses",
    "used": "uses",
    "constructs": "builds",
    "creates": "builds",
    "produces": "generates",
    "retrieval": "retrieves",
    "evaluation": "evaluates",
    "measures_by": "measures",
    "improves_performance": "improves",
    "addresses_problem": "addresses",
    "depends": "depends_on",
    "includes": "contains",
    "compared_with": "compares_with",
    "compares": "compares_with",
    "compress": "compresses",
    "routes": "routes_to",
    "falls_back_to": "fallback_to",
    "summarizes_into": "summarizes",
    "cluster": "clusters",
    "fetches": "retrieves",
    "handles": "addresses",
    "includes": "contains",
    "is_trained_using": "uses",
    "outperforms": "compares_with",
}
ALLOWED_RELATION_PREDICATES = {
    "uses",
    "builds",
    "extracts",
    "retrieves",
    "generates",
    "evaluates",
    "measures",
    "improves",
    "addresses",
    "depends_on",
    "contains",
    "compares_with",
    "compresses",
    "routes_to",
    "fallback_to",
    "summarizes",
    "clusters",
    "other",
}
ENTITY_ALIASES = {
    "retrieval augmented generation": "RAG",
    "corrective retrieval augmented generation": "CRAG",
    "light rag": "LightRAG",
    "graph rag": "GraphRAG",
    "self rag": "Self-RAG",
    "retrieved documents": "retrieved document",
    "graph structures": "knowledge graph",
}


@dataclass(slots=True)
class ParsedRelation:
    classification: str
    source: str = ""
    relation: str = ""
    target: str = ""
    evidence: str = ""
    reason: str = ""
    original: Any = None


def parse_relation(raw: Any) -> ParsedRelation:
    if not isinstance(raw, dict):
        return ParsedRelation(
            classification="malformed_relation",
            reason="relation is not an object",
            original=raw,
        )

    source = str(raw.get("source") or "").strip()
    relation = str(raw.get("relation") or "").strip()
    target = str(raw.get("target") or "").strip()
    evidence = str(raw.get("evidence") or "").strip()
    if source and relation and target:
        return ParsedRelation(
            classification="valid_relation",
            source=source,
            relation=relation,
            target=target,
            evidence=evidence,
            original=raw,
        )

    for source_key, relation_key, target_key in ALTERNATE_RELATION_FIELDS:
        alt_source = str(raw.get(source_key) or "").strip()
        alt_relation = str(raw.get(relation_key) or "").strip()
        alt_target = str(raw.get(target_key) or "").strip()
        if alt_source and alt_relation and alt_target:
            return ParsedRelation(
                classification="alternate_format_relation",
                source=alt_source,
                relation=alt_relation,
                target=alt_target,
                evidence=evidence,
                reason=f"uses {source_key}/{relation_key}/{target_key}",
                original=raw,
            )

    missing = [
        field
        for field, value in (("source", source), ("relation", relation), ("target", target))
        if not value
    ]
    return ParsedRelation(
        classification="invalid_relation",
        source=source,
        relation=relation,
        target=target,
        evidence=evidence,
        reason="missing required fields: " + ", ".join(missing),
        original=raw,
    )


def normalize_relation_predicate(value: Any) -> str:
    normalized = normalize_text(str(value or "")).replace(" ", "_")
    normalized = RELATION_ALIASES.get(normalized, normalized or "other")
    return normalized if normalized in ALLOWED_RELATION_PREDICATES else "other"


def _strip_generic_suffix(normalized_name: str) -> str:
    parts = normalized_name.split()
    while len(parts) > 1 and parts[-1] in GENERIC_ENTITY_SUFFIXES:
        parts.pop()
    return " ".join(parts)


def canonical_alias_name(value: Any) -> str:
    normalized = normalize_text(str(value or ""))
    stripped = _strip_generic_suffix(normalized)
    alias = ENTITY_ALIASES.get(stripped) or ENTITY_ALIASES.get(normalized)
    return alias or stripped or normalized


def entity_match_keys(value: Any) -> tuple[str, ...]:
    raw_normalized = normalize_text(str(value or ""))
    canonical = canonical_alias_name(value)
    canonical_normalized = normalize_text(canonical)
    keys = [
        raw_normalized,
        raw_normalized.replace(" ", ""),
        _strip_generic_suffix(raw_normalized),
        _strip_generic_suffix(raw_normalized).replace(" ", ""),
        canonical_normalized,
        canonical_normalized.replace(" ", ""),
    ]
    return tuple(dict.fromkeys(key for key in keys if key))


def is_blacklisted_entity(value: Any) -> bool:
    normalized = normalize_text(str(value or ""))
    return normalized in BLACKLISTED_ENTITY_NAMES


def relation_has_usable_shape(raw: Any) -> bool:
    return parse_relation(raw).classification in {"valid_relation", "alternate_format_relation"}


def metadata_needs_relation_reenrichment(metadata: Any) -> bool:
    if not isinstance(metadata, dict):
        return True
    relations = metadata.get("relations")
    if not isinstance(relations, list) or not relations:
        return True
    return any(not relation_has_usable_shape(relation) for relation in relations)


def relation_display(raw: Any) -> str:
    parsed = parse_relation(raw)
    if parsed.source or parsed.relation or parsed.target:
        return f"{parsed.source} --{parsed.relation}--> {parsed.target}"
    return re.sub(r"\s+", " ", str(raw))[:240]
