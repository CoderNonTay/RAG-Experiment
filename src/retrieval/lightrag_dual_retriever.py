from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from ..common.storage_paths import store_path, storage_root, trace_path
from ..common.tokenizer import normalize_text
from ..common.utils import append_jsonl, load_json, shorten_text
from ..common.vectorizer import build_tfidf_matrix, score_query
from ..metadata_enrichment.entity_extractor import extract_entities
from ..embedding.embedding_model import encode_texts


ENTITY_WEIGHT = 0.55
RELATION_WEIGHT = 0.45
PREVIEW_LIMIT = 500
QUERY_STOPWORDS = {
    "la",
    "gi",
    "nhu",
    "the",
    "nao",
    "khac",
    "voi",
    "va",
    "cua",
    "trong",
    "cho",
    "mot",
    "nhung",
    "duoc",
    "ve",
    "hay",
    "cac",
    "phuong",
    "phap",
    "sanh",
    "does",
    "what",
    "which",
    "with",
    "from",
    "the",
    "and",
}
HIGH_LEVEL_HINTS = {
    "compare": ["comparison", "compares_with", "difference"],
    "comparison": ["comparison", "compares_with", "difference"],
    "khac": ["comparison", "compares_with", "difference"],
    "so sanh": ["comparison", "compares_with", "difference"],
    "why": ["reason", "addresses", "improves"],
    "tai sao": ["reason", "addresses", "improves"],
    "vi sao": ["reason", "addresses", "improves"],
    "how": ["method", "mechanism", "uses", "builds"],
    "cach": ["method", "mechanism", "uses", "builds"],
    "nhu the nao": ["method", "mechanism", "uses", "builds"],
    "overview": ["overview", "global", "themes", "relationships"],
    "tong quan": ["overview", "global", "themes", "relationships"],
    "global": ["overview", "global", "themes", "relationships"],
    "cac phuong phap": ["comparison", "methods", "approaches", "rag systems"],
    "nhieu phuong phap": ["comparison", "methods", "approaches", "rag systems"],
    "methods": ["comparison", "methods", "approaches"],
    "approaches": ["comparison", "methods", "approaches"],
}
GLOBAL_SCOPE_HINTS = {
    "cac phuong phap",
    "nhieu phuong phap",
    "cac loai",
    "toan cuc",
    "tong quan",
    "global",
    "overall",
    "methods",
    "approaches",
}
COMPARISON_HINTS = {"so sanh", "khac", "compare", "comparison", "versus", " vs "}
GENERIC_ENTITY_NAMES = {
    "rag",
    "rag baseline methods",
    "rag models",
    "rag systems",
    "retrieval augmented generation",
    "retrieval augmented generation rag",
}
NON_RAG_METHOD_NAMES = {
    "bart",
    "bm25",
    "fine tuning",
    "llm",
    "ragas",
    "t5",
}
METHOD_ENTITY_TYPES = {
    "approach",
    "framework",
    "method",
    "model",
    "rag method",
    "system",
}
COMPARISON_RELATIONS = {
    "addresses",
    "compares with",
    "contains",
    "improves",
}


def lightrag_paths(storage_dir: str | Path | None = None) -> dict[str, Path]:
    root = storage_root(storage_dir)
    return {
        "storage_dir": root,
        "chunks": store_path("chunks", root),
        "entities": store_path("entities", root),
        "graph": store_path("graph", root),
        "relation_embeddings": store_path("relation_embeddings", root),
        "relation_embedding_index": store_path("relation_embedding_index", root),
        "retrieval_trace": trace_path("retrieval_trace.jsonl", root),
    }


def _load_list(path: Path) -> list[dict[str, Any]]:
    rows = load_json(path, default=[]) or []
    return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []


def _entity_keys(value: Any) -> set[str]:
    normalized = normalize_text(str(value or ""))
    if not normalized:
        return set()
    return {normalized, normalized.replace(" ", "")}


def _query_contains_entity(query: str, name: str) -> bool:
    name_keys = _entity_keys(name)
    normalized_query = normalize_text(query)
    if not normalized_query or not name_keys:
        return False
    compact_query = normalized_query.replace(" ", "")
    return any(
        (len(key) >= 4 and (key in normalized_query or key.replace(" ", "") in compact_query))
        for key in name_keys
    )


def _detect_entities(query: str, entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    known_names = {normalize_text(name) for name in extract_entities(query)}
    detected_by_name: dict[str, dict[str, Any]] = {}
    normalized_query = normalize_text(query)
    for entity in entities:
        entity_id = str(entity.get("entity_id") or entity.get("id") or "").strip()
        name = str(entity.get("name") or entity.get("label") or "").strip()
        if not entity_id or not name:
            continue
        normalized_name = normalize_text(name)
        if normalized_name in known_names or _query_contains_entity(query, name):
            current = detected_by_name.get(normalized_name)
            if current is None:
                detected_by_name[normalized_name] = {
                    "entity_id": entity_id,
                    "name": name,
                    "type": entity.get("type", ""),
                    "chunk_ids": list(entity.get("chunk_ids", []) or []),
                }
            else:
                current["chunk_ids"] = list(
                    dict.fromkeys([*current["chunk_ids"], *(entity.get("chunk_ids", []) or [])])
                )
                if not current.get("type") and entity.get("type"):
                    current["type"] = entity["type"]

    detected = list(detected_by_name.values())
    detected.sort(
        key=lambda row: (
            normalized_query.find(normalize_text(str(row["name"])))
            if normalize_text(str(row["name"])) in normalized_query
            else 10_000,
            -len(str(row["name"])),
            str(row["name"]).casefold(),
        )
    )
    compact_names = [normalize_text(str(row["name"])).replace(" ", "") for row in detected]
    return [
        row
        for row in detected
        if len(normalize_text(str(row["name"])).replace(" ", "")) > 4
        or not any(
            normalize_text(str(row["name"])).replace(" ", "") in other and
            normalize_text(str(row["name"])).replace(" ", "") != other
            for other in compact_names
        )
    ]


def _is_generic_entity(name: str) -> bool:
    return normalize_text(name) in GENERIC_ENTITY_NAMES


def _method_priority(entity: dict[str, Any]) -> float:
    entity_type = normalize_text(str(entity.get("type") or ""))
    name = str(entity.get("name") or entity.get("label") or "")
    normalized_name = normalize_text(name)
    compact_name = normalized_name.replace(" ", "")
    if (
        entity_type not in METHOD_ENTITY_TYPES
        or not normalized_name
        or normalized_name in GENERIC_ENTITY_NAMES
        or normalized_name in NON_RAG_METHOD_NAMES
    ):
        return 0.0

    doc_ids = [normalize_text(str(doc_id)).replace(" ", "") for doc_id in entity.get("doc_ids", []) or []]
    if compact_name in doc_ids:
        return 1.0
    if "rag" in compact_name:
        return 0.85
    return 0.0


def _query_analysis(query: str, detected_entities: list[dict[str, Any]]) -> dict[str, Any]:
    normalized_query = normalize_text(query)
    low_level_keywords = [str(entity["name"]) for entity in detected_entities]
    specific_entities = [
        name for name in low_level_keywords if not _is_generic_entity(name)
    ]
    entity_tokens = {
        token
        for name in low_level_keywords
        for token in normalize_text(name).split()
    }
    high_level_keywords: list[str] = []

    for phrase, hints in HIGH_LEVEL_HINTS.items():
        if phrase in normalized_query:
            high_level_keywords.extend(hints)

    for token in normalized_query.split():
        if len(token) < 3 or token in QUERY_STOPWORDS or token in entity_tokens:
            continue
        high_level_keywords.append(token)

    is_comparison = any(hint in f" {normalized_query} " for hint in COMPARISON_HINTS)
    has_global_hint = any(hint in normalized_query for hint in GLOBAL_SCOPE_HINTS)
    scope = "global" if has_global_hint or (is_comparison and len(specific_entities) < 2) else "local"
    if is_comparison:
        intent = "comparison"
    elif scope == "global":
        intent = "overview"
    else:
        intent = "entity_explanation"

    return {
        "low_level_keywords": list(dict.fromkeys(low_level_keywords)),
        "high_level_keywords": list(dict.fromkeys(high_level_keywords))[:12],
        "specific_entities": list(dict.fromkeys(specific_entities)),
        "scope": scope,
        "intent": intent,
        "coverage_target": 3 if scope == "global" else 1,
    }


def _evidence_text(value: Any) -> str:
    if isinstance(value, dict):
        value = value.get("text") or value.get("evidence") or value.get("summary") or ""
    return str(value or "").strip()


def _relation_text(edge: dict[str, Any]) -> str:
    evidence = " ".join(
        text
        for text in (_evidence_text(value) for value in edge.get("evidence_texts", []) or [])
        if text
    )
    if not evidence:
        evidence = str(edge.get("evidence") or "")
    return " ".join(
        [
            str(edge.get("source") or ""),
            str(edge.get("relation") or ""),
            str(edge.get("target") or ""),
            evidence,
        ]
    ).strip()


def _edge_chunk_ids(edge: dict[str, Any]) -> list[str]:
    values = edge.get("evidence_chunk_ids") or edge.get("chunk_ids") or []
    if not isinstance(values, list):
        values = []
    chunk_id = str(edge.get("chunk_id") or "").strip()
    ordered = [str(value).strip() for value in values if str(value).strip()]
    if chunk_id:
        ordered.append(chunk_id)
    return list(dict.fromkeys(ordered))


def _score_relations(
    query: str,
    edges: list[dict[str, Any]],
    detected_entity_ids: set[str],
    query_analysis: dict[str, Any],
    entity_name_by_id: dict[str, str],
    method_priority_by_id: dict[str, float],
    limit: int,
    storage_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    semantic_edges = [edge for edge in edges if edge.get("edge_type") == "llm_extracted"]
    if not semantic_edges:
        return []

    paths = lightrag_paths(storage_dir)
    relation_embeddings_path = paths["relation_embeddings"]
    relation_index_path = paths["relation_embedding_index"]

    use_semantic = False
    relation_scores = []

    if relation_embeddings_path.exists() and relation_index_path.exists():
        try:
            relation_matrix = np.load(relation_embeddings_path)
            relation_index = load_json(relation_index_path, default=[]) or []
            if len(relation_index) == len(semantic_edges) and relation_matrix.shape[0] == len(semantic_edges):
                query_embeddings = encode_texts([query])
                if query_embeddings:
                    query_vector = np.asarray(query_embeddings[0], dtype=np.float32)
                    sims = cosine_similarity(query_vector.reshape(1, -1), relation_matrix).ravel().tolist()
                    relation_scores = sims
                    use_semantic = True
        except Exception:
            use_semantic = False

    if not use_semantic:
        # Fallback to TF-IDF if relation index is not available
        texts = [_relation_text(edge) for edge in semantic_edges]
        vectorizer, matrix = build_tfidf_matrix(texts, ngram_range=(1, 2))
        relation_scores = score_query(vectorizer, matrix, query)

    scored: list[dict[str, Any]] = []
    broad_query = query_analysis.get("scope") == "global"
    comparison_query = query_analysis.get("intent") == "comparison"
    for edge, lexical_score in zip(semantic_edges, relation_scores):
        endpoint_ids = {
            str(edge.get("source_id") or ""),
            str(edge.get("target_id") or ""),
        }
        touches_entity = bool(
            detected_entity_ids & endpoint_ids
        )
        related_methods = [
            entity_name_by_id[entity_id]
            for entity_id in endpoint_ids
            if method_priority_by_id.get(entity_id, 0.0) > 0
            and entity_name_by_id.get(entity_id)
            and not _is_generic_entity(entity_name_by_id[entity_id])
        ]
        method_priority = max(
            (method_priority_by_id.get(entity_id, 0.0) for entity_id in endpoint_ids),
            default=0.0,
        )
        relation_name = normalize_text(str(edge.get("relation") or ""))
        entity_touch_bonus = 0.1 if broad_query and touches_entity else 0.35 if touches_entity else 0.0
        intent_bonus = 0.2 if comparison_query and relation_name in COMPARISON_RELATIONS else 0.0
        method_bonus = 0.12 * method_priority if broad_query and related_methods else 0.0
        raw_score = min(
            1.0,
            float(lexical_score) + entity_touch_bonus + intent_bonus + method_bonus,
        )
        if raw_score <= 0:
            continue
        scored.append(
            {
                **edge,
                "lexical_score": round(float(lexical_score), 6),
                "entity_touch_bonus": entity_touch_bonus,
                "intent_bonus": intent_bonus,
                "method_bonus": method_bonus,
                "method_priority": method_priority,
                "related_methods": sorted(set(related_methods)),
                "relation_score": round(raw_score, 6),
                "evidence_chunk_ids": _edge_chunk_ids(edge),
            }
        )

    scored.sort(key=lambda row: float(row["relation_score"]), reverse=True)
    if not broad_query:
        return scored[:limit]

    selected: list[dict[str, Any]] = []
    seen_methods: set[str] = set()
    for row in scored:
        methods = {normalize_text(name) for name in row.get("related_methods", []) if name}
        if methods - seen_methods:
            selected.append(row)
            seen_methods.update(methods)
        if len(selected) >= limit:
            return selected

    selected_ids = {str(row.get("id") or "") for row in selected}
    for row in scored:
        if str(row.get("id") or "") in selected_ids:
            continue
        selected.append(row)
        if len(selected) >= limit:
            break
    return selected


def _select_diverse_chunks(
    rows: list[dict[str, Any]],
    top_k: int,
    broad_query: bool,
) -> list[dict[str, Any]]:
    if not broad_query:
        return rows[:top_k]

    remaining = list(rows)
    selected: list[dict[str, Any]] = []
    seen_docs: set[str] = set()
    seen_methods: set[str] = set()
    while remaining and len(selected) < top_k:
        best_index = 0
        best_utility = float("-inf")
        for index, row in enumerate(remaining):
            doc_id = str(row.get("doc_id") or "")
            methods = {
                normalize_text(name)
                for name in row.get("matched_methods", []) or []
                if name and not _is_generic_entity(str(name))
            }
            new_method_count = len(methods - seen_methods)
            doc_bonus = 0.08 if doc_id and doc_id not in seen_docs else 0.0
            method_bonus = 0.09 if new_method_count else 0.0
            method_specificity_bonus = 0.08 * float(row.get("method_priority", 0.0) or 0.0)
            repeated_doc_penalty = 0.05 if doc_id in seen_docs else 0.0
            utility = (
                float(row.get("score", 0.0) or 0.0)
                + doc_bonus
                + method_bonus
                + method_specificity_bonus
                - repeated_doc_penalty
            )
            if utility > best_utility:
                best_index = index
                best_utility = utility

        chosen = remaining.pop(best_index)
        chosen["selection_utility"] = round(best_utility, 6)
        selected.append(chosen)
        doc_id = str(chosen.get("doc_id") or "")
        if doc_id:
            seen_docs.add(doc_id)
        seen_methods.update(
            normalize_text(name)
            for name in chosen.get("matched_methods", []) or []
            if name and not _is_generic_entity(str(name))
        )
    return selected


def _retrieval_quality(
    selected_chunks: list[dict[str, Any]],
    query_analysis: dict[str, Any],
) -> dict[str, Any]:
    doc_ids = sorted(
        {
            str(row.get("doc_id") or "")
            for row in selected_chunks
            if str(row.get("doc_id") or "")
        }
    )
    methods = sorted(
        {
            str(method)
            for row in selected_chunks
            for method in row.get("matched_methods", []) or []
            if str(method).strip() and not _is_generic_entity(str(method))
        },
        key=str.casefold,
    )
    target = int(query_analysis.get("coverage_target", 1) or 1)
    method_coverage = min(1.0, len(methods) / target)
    document_coverage = min(1.0, len(doc_ids) / target)
    coverage_score = (method_coverage + document_coverage) / 2
    return {
        "query_scope": query_analysis.get("scope", "local"),
        "query_intent": query_analysis.get("intent", "entity_explanation"),
        "coverage_target": target,
        "covered_methods": methods,
        "covered_doc_ids": doc_ids,
        "method_count": len(methods),
        "document_count": len(doc_ids),
        "coverage_score": round(coverage_score, 6),
        "sufficient_coverage": coverage_score >= 0.8,
    }


def retrieve_lightrag_dual(
    query: str,
    top_k: int = 5,
    storage_dir: str | Path | None = None,
    relation_top_k: int | None = None,
) -> dict[str, Any]:
    paths = lightrag_paths(storage_dir)
    chunks = _load_list(paths["chunks"])
    entities = _load_list(paths["entities"])
    graph = load_json(paths["graph"], default={}) or {}
    edges = graph.get("edges", []) if isinstance(graph, dict) else []
    edges = [edge for edge in edges if isinstance(edge, dict)]
    chunk_by_id = {
        str(chunk.get("chunk_id") or ""): chunk
        for chunk in chunks
        if str(chunk.get("chunk_id") or "")
    }

    detected_entities = _detect_entities(query, entities)
    query_analysis = _query_analysis(query, detected_entities)
    detected_ids = {str(row["entity_id"]) for row in detected_entities}
    entity_name_by_id = {
        str(entity.get("entity_id") or entity.get("id") or ""): str(
            entity.get("name") or entity.get("label") or ""
        )
        for entity in entities
    }
    method_priority_by_id = {
        str(entity.get("entity_id") or entity.get("id") or ""): _method_priority(entity)
        for entity in entities
    }
    relation_query = " ".join([query, *query_analysis["high_level_keywords"]]).strip()
    selected_relations = _score_relations(
        relation_query,
        edges,
        detected_ids,
        query_analysis,
        entity_name_by_id,
        method_priority_by_id,
        limit=relation_top_k or max(top_k * 4, 12),
        storage_dir=storage_dir,
    )

    candidates: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "entity_raw": 0.0,
            "relation_raw": 0.0,
            "matched_entities": set(),
            "matched_methods": set(),
            "method_priority": 0.0,
            "matched_relations": [],
        }
    )
    for entity in detected_entities:
        for chunk_id in entity.get("chunk_ids", []) or []:
            chunk_key = str(chunk_id)
            entity_raw = (
                0.15
                if query_analysis["scope"] == "global" and _is_generic_entity(str(entity["name"]))
                else 1.0
            )
            candidates[chunk_key]["entity_raw"] = max(
                candidates[chunk_key]["entity_raw"],
                entity_raw,
            )
            candidates[chunk_key]["matched_entities"].add(str(entity["name"]))
            if not _is_generic_entity(str(entity["name"])):
                candidates[chunk_key]["matched_methods"].add(str(entity["name"]))

    for relation in selected_relations:
        for chunk_id in relation["evidence_chunk_ids"]:
            entry = candidates[str(chunk_id)]
            entry["relation_raw"] = max(entry["relation_raw"], float(relation["relation_score"]))
            entry["matched_methods"].update(relation.get("related_methods", []) or [])
            entry["method_priority"] = max(
                entry["method_priority"],
                float(relation.get("method_priority", 0.0) or 0.0),
            )
            entry["matched_relations"].append(
                {
                    "source": relation.get("source", ""),
                    "relation": relation.get("relation", ""),
                    "target": relation.get("target", ""),
                    "score": relation["relation_score"],
                    "evidence": _evidence_text(
                        (relation.get("evidence_texts") or [relation.get("evidence", "")])[0]
                    ),
                }
            )

    rows: list[dict[str, Any]] = []
    for chunk_id, signals in candidates.items():
        chunk = chunk_by_id.get(chunk_id)
        if not chunk:
            continue
        entity_score = ENTITY_WEIGHT * float(signals["entity_raw"])
        relation_score = RELATION_WEIGHT * float(signals["relation_raw"])
        rows.append(
            {
                "chunk_id": chunk_id,
                "doc_id": chunk.get("doc_id", ""),
                "doc_title": chunk.get("doc_title") or chunk.get("title", ""),
                "section_title": chunk.get("section_title", ""),
                "text": chunk.get("text", ""),
                "preview": shorten_text(str(chunk.get("text") or ""), PREVIEW_LIMIT),
                "score": round(entity_score + relation_score, 6),
                "score_breakdown": {
                    "entity": round(entity_score, 6),
                    "relation": round(relation_score, 6),
                },
                "matched_entities": sorted(signals["matched_entities"]),
                "matched_methods": sorted(signals["matched_methods"]),
                "method_priority": signals["method_priority"],
                "matched_relations": signals["matched_relations"],
            }
        )

    rows.sort(
        key=lambda row: (
            -float(row["score"]),
            -float(row["score_breakdown"]["relation"]),
            str(row["chunk_id"]),
        )
    )
    selected_chunks = _select_diverse_chunks(
        rows,
        top_k,
        broad_query=query_analysis["scope"] == "global",
    )
    for rank, row in enumerate(selected_chunks, start=1):
        row["rank"] = rank
    retrieval_quality = _retrieval_quality(selected_chunks, query_analysis)

    trace = {
        "query": query,
        "mode": "lightrag_dual",
        "query_analysis": query_analysis,
        "detected_entities": [
            {key: value for key, value in entity.items() if key != "chunk_ids"}
            for entity in detected_entities
        ],
        "selected_relations": [
            {
                "source": relation.get("source", ""),
                "relation": relation.get("relation", ""),
                "target": relation.get("target", ""),
                "score": relation["relation_score"],
                "lexical_score": relation["lexical_score"],
                "entity_touch_bonus": relation["entity_touch_bonus"],
                "intent_bonus": relation["intent_bonus"],
                "method_bonus": relation["method_bonus"],
                "method_priority": relation["method_priority"],
                "related_methods": relation["related_methods"],
                "evidence_chunk_ids": relation["evidence_chunk_ids"],
            }
            for relation in selected_relations
        ],
        "candidate_chunks": [
            {
                "chunk_id": row["chunk_id"],
                "score": row["score"],
                "score_breakdown": row["score_breakdown"],
            }
            for row in rows
        ],
        "selected_chunks": [
            {
                "rank": row["rank"],
                "chunk_id": row["chunk_id"],
                "doc_id": row["doc_id"],
                "section_title": row["section_title"],
                "score": row["score"],
                "selection_utility": row.get("selection_utility", row["score"]),
                "score_breakdown": row["score_breakdown"],
                "matched_methods": row["matched_methods"],
            }
            for row in selected_chunks
        ],
        "score_weights": {"entity": ENTITY_WEIGHT, "relation": RELATION_WEIGHT},
        "retrieval_quality": retrieval_quality,
    }
    append_jsonl(paths["retrieval_trace"], trace)

    context = "\n\n".join(
        f"[{row['chunk_id']}] {row['doc_title']} :: {row['section_title']}\n{row['text']}"
        for row in selected_chunks
    )
    return {
        "rag_type": "LightRAG",
        "query": query,
        "mode": "dual",
        "backend": "entity_relation_dual",
        "model_name": "",
        "detected_entities": trace["detected_entities"],
        "query_analysis": query_analysis,
        "selected_relations": trace["selected_relations"],
        "retrieved_chunks": selected_chunks,
        "candidate_chunks": rows,
        "retrieval_quality": retrieval_quality,
        "context": context,
        "trace": [trace],
    }
