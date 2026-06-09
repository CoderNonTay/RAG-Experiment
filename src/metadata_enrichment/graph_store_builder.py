from __future__ import annotations

import json
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from ..common.tokenizer import normalize_text
from ..common.storage_paths import store_path, storage_root, trace_path
from ..common.utils import ensure_dir, load_json, project_root, save_json
from ..embedding.embedding_model import encode_texts
from .relation_utils import (
    entity_match_keys,
    is_blacklisted_entity,
    normalize_relation_predicate,
    parse_relation,
)


DEFAULT_GRAPH_CONFIG: dict[str, Any] = {
    "exclude_entity_types": ["author", "authors", "citation", "reference", "person"],
    "exclude_citation_like_names": True,
    "exclude_entity_names": [],
    "include_cooccurrence_edges": False,
}

_CITATION_LIKE_NAME_RE = re.compile(
    r"(?i)(?:\bet\s+al\.?\b|\(\s*(?:19|20)\d{2}[a-z]?\s*\)|,\s*(?:19|20)\d{2}[a-z]?\b)"
)


def graph_artifact_paths(storage_dir: str | Path) -> dict[str, Path]:
    root = storage_root(storage_dir)
    return {
        "storage_dir": root,
        "metadata_store": store_path("metadata", root),
        "entity_index": store_path("entities", root),
        "chunk_store": store_path("chunks", root),
        "graph_store": store_path("graph", root),
        "relation_embeddings": store_path("relation_embeddings", root),
        "relation_embedding_index": store_path("relation_embedding_index", root),
        "trace": trace_path("graph_build_trace.jsonl", root),
    }


def load_graph_config(
    config_path: str | Path | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    merged = dict(DEFAULT_GRAPH_CONFIG)
    if config is not None:
        raw = config
    else:
        target = Path(config_path) if config_path is not None else project_root() / "config" / "graph_config.json"
        raw = load_json(target, default={}) or {}
    if isinstance(raw, dict):
        merged.update(raw)

    excluded_types = merged.get("exclude_entity_types", [])
    if not isinstance(excluded_types, list):
        excluded_types = DEFAULT_GRAPH_CONFIG["exclude_entity_types"]
    merged["exclude_entity_types"] = sorted(
        {
            str(entity_type).strip().casefold()
            for entity_type in excluded_types
            if str(entity_type).strip()
        }
    )
    merged["exclude_citation_like_names"] = bool(merged.get("exclude_citation_like_names", True))
    merged["include_cooccurrence_edges"] = bool(merged.get("include_cooccurrence_edges", False))
    excluded_names = merged.get("exclude_entity_names", [])
    if not isinstance(excluded_names, list):
        excluded_names = []
    merged["exclude_entity_names"] = sorted(
        {normalize_text(str(name)) for name in excluded_names if normalize_text(str(name))}
    )
    return merged


def _load_json_list(path: Path) -> list[dict[str, Any]]:
    data = load_json(path, default=None)
    if data is None:
        raise FileNotFoundError(f"Missing input file: {path}")
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array in {path}")
    return [record for record in data if isinstance(record, dict)]


def _entity_keys(name: Any) -> tuple[str, ...]:
    return entity_match_keys(name)


def _entity_frequency(record: dict[str, Any]) -> int:
    return int(record.get("mention_count") or record.get("frequency") or 0)


def _entity_filter_reason(record: dict[str, Any], config: dict[str, Any]) -> str:
    entity_type = str(record.get("type") or "unknown").strip().casefold()
    if entity_type in set(config["exclude_entity_types"]):
        return f"excluded_entity_type:{entity_type}"

    label = str(record.get("name") or record.get("label") or "").strip()
    normalized_label = normalize_text(label)
    if is_blacklisted_entity(label) or normalized_label in set(config.get("exclude_entity_names", [])):
        return "blacklisted_generic_entity"
    if config["exclude_citation_like_names"] and _CITATION_LIKE_NAME_RE.search(label):
        return "citation_like_entity_name"
    return ""


def _build_nodes_and_aliases(
    entity_records: list[dict[str, Any]],
    config: dict[str, Any],
) -> tuple[
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
    set[str],
    list[dict[str, Any]],
]:
    nodes: list[dict[str, Any]] = []
    aliases: dict[str, dict[str, Any]] = {}
    filtered_entity_keys: set[str] = set()
    warnings: list[dict[str, Any]] = []

    for position, record in enumerate(entity_records):
        label = str(record.get("name") or record.get("label") or "").strip()
        if not label:
            warnings.append(
                {
                    "event": "warning",
                    "file": "entity_index.json",
                    "position": position,
                    "reason": "entity_missing_name",
                }
            )
            continue

        filter_reason = _entity_filter_reason(record, config)
        if filter_reason:
            filtered_entity_keys.update(_entity_keys(label))
            warnings.append(
                {
                    "event": "entity_filtered",
                    "file": "entity_index.json",
                    "entity": label,
                    "entity_type": str(record.get("type") or "unknown"),
                    "reason": filter_reason,
                }
            )
            continue

        node_id = str(record.get("entity_id") or record.get("id") or f"entity_{position + 1:04d}").strip()
        node = {
            "id": node_id,
            "label": label,
            "type": str(record.get("type") or "unknown").strip() or "unknown",
            "frequency": _entity_frequency(record),
        }
        nodes.append(node)

        for key in _entity_keys(label):
            current = aliases.get(key)
            if current is None or int(node["frequency"]) > int(current["frequency"]):
                if current is not None and current["id"] != node_id:
                    warnings.append(
                        {
                            "event": "warning",
                            "file": "entity_index.json",
                            "entity": label,
                            "reason": "ambiguous_canonical_entity",
                            "selected_id": node_id,
                        }
                    )
                aliases[key] = node

    return nodes, aliases, filtered_entity_keys, warnings


def _canonical_entity(
    raw_name: Any,
    aliases: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    for key in _entity_keys(raw_name):
        node = aliases.get(key)
        if node is not None:
            return node
    return None


def _new_edge(
    source: dict[str, Any],
    target: dict[str, Any],
    relation: str,
    edge_type: str,
) -> dict[str, Any]:
    return {
        "id": "",
        "source_id": source["id"],
        "source": source["label"],
        "relation": relation,
        "target_id": target["id"],
        "target": target["label"],
        "edge_type": edge_type,
        "weight": 0,
        "evidence": "",
        "chunk_id": "",
        "chunk_ids": [],
        "evidence_chunk_ids": [],
        "evidence_texts": [],
    }


def _append_unique(values: list[str], value: str) -> None:
    if value and value not in values:
        values.append(value)


def _build_llm_edges(
    metadata_records: list[dict[str, Any]],
    aliases: dict[str, dict[str, Any]],
    filtered_entity_keys: set[str],
    chunk_ids: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    edges: dict[tuple[str, str, str], dict[str, Any]] = {}
    warnings: list[dict[str, Any]] = []

    for record in metadata_records:
        chunk_id = str(record.get("chunk_id") or "").strip()
        metadata = record.get("metadata") or {}
        relations = metadata.get("relations", []) if isinstance(metadata, dict) else []

        if not chunk_id or chunk_id not in chunk_ids:
            warnings.append(
                {
                    "event": "warning",
                    "file": "llm_metadata_store.json",
                    "chunk_id": chunk_id,
                    "reason": "metadata_chunk_not_found",
                }
            )
        if not isinstance(relations, list):
            warnings.append(
                {
                    "event": "warning",
                    "file": "llm_metadata_store.json",
                    "chunk_id": chunk_id,
                    "reason": "relations_not_array",
                }
            )
            continue

        for relation_position, relation_data in enumerate(relations):
            if not isinstance(relation_data, dict):
                warnings.append(
                    {
                        "event": "warning",
                        "file": "llm_metadata_store.json",
                        "chunk_id": chunk_id,
                        "relation_position": relation_position,
                        "reason": "relation_not_object",
                    }
                )
                continue

            parsed = parse_relation(relation_data)
            raw_source = parsed.source
            raw_relation = parsed.relation
            raw_target = parsed.target
            if parsed.classification not in {"valid_relation", "alternate_format_relation"}:
                warnings.append(
                    {
                        "event": "warning",
                        "file": "llm_metadata_store.json",
                        "chunk_id": chunk_id,
                        "relation_position": relation_position,
                        "reason": "relation_invalid_format",
                        "classification": parsed.classification,
                        "detail": parsed.reason,
                        "source": raw_source,
                        "relation": raw_relation,
                        "target": raw_target,
                    }
                )
                continue

            if is_blacklisted_entity(raw_source) or is_blacklisted_entity(raw_target):
                warnings.append(
                    {
                        "event": "warning",
                        "file": "llm_metadata_store.json",
                        "chunk_id": chunk_id,
                        "relation_position": relation_position,
                        "reason": "relation_blacklisted_entity",
                        "source": raw_source,
                        "target": raw_target,
                    }
                )
                continue

            source = _canonical_entity(raw_source, aliases)
            target = _canonical_entity(raw_target, aliases)
            missing_entities = [
                name for name, node in ((raw_source, source), (raw_target, target)) if node is None
            ]
            if missing_entities:
                filtered_entities = [
                    name
                    for name in missing_entities
                    if any(key in filtered_entity_keys for key in _entity_keys(name))
                ]
                warnings.append(
                    {
                        "event": "warning",
                        "file": "llm_metadata_store.json",
                        "chunk_id": chunk_id,
                        "relation_position": relation_position,
                        "reason": (
                            "relation_entity_filtered"
                            if len(filtered_entities) == len(missing_entities)
                            else "relation_entity_not_found"
                        ),
                        "entities": missing_entities,
                    }
                )
                continue

            if source["id"] == target["id"]:
                warnings.append(
                    {
                        "event": "warning",
                        "file": "llm_metadata_store.json",
                        "chunk_id": chunk_id,
                        "relation_position": relation_position,
                        "reason": "self_edge_skipped",
                        "entity": source["label"],
                    }
                )
                continue

            relation_name = normalize_relation_predicate(raw_relation)
            key = (str(source["id"]), relation_name.casefold(), str(target["id"]))
            edge = edges.setdefault(
                key,
                _new_edge(source, target, relation_name, "llm_extracted"),
            )
            edge["weight"] += 1
            _append_unique(edge["chunk_ids"], chunk_id)
            _append_unique(edge["evidence_chunk_ids"], chunk_id)
            if not edge["chunk_id"] and chunk_id:
                edge["chunk_id"] = chunk_id
            evidence = parsed.evidence
            _append_unique(edge["evidence_texts"], evidence)
            if evidence and len(evidence) > len(str(edge["evidence"])):
                edge["evidence"] = evidence

    return list(edges.values()), warnings


def _build_cooccurrence_edges(
    metadata_records: list[dict[str, Any]],
    aliases: dict[str, dict[str, Any]],
    filtered_entity_keys: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    edges: dict[tuple[str, str], dict[str, Any]] = {}
    warnings: list[dict[str, Any]] = []

    for record in metadata_records:
        chunk_id = str(record.get("chunk_id") or "").strip()
        metadata = record.get("metadata") or {}
        entities = metadata.get("entities", []) if isinstance(metadata, dict) else []
        if not isinstance(entities, list):
            warnings.append(
                {
                    "event": "warning",
                    "file": "llm_metadata_store.json",
                    "chunk_id": chunk_id,
                    "reason": "entities_not_array",
                }
            )
            continue

        chunk_nodes: dict[str, dict[str, Any]] = {}
        for entity_position, entity_data in enumerate(entities):
            if not isinstance(entity_data, dict):
                warnings.append(
                    {
                        "event": "warning",
                        "file": "llm_metadata_store.json",
                        "chunk_id": chunk_id,
                        "entity_position": entity_position,
                        "reason": "entity_not_object",
                    }
                )
                continue

            raw_name = str(entity_data.get("name") or "").strip()
            node = _canonical_entity(raw_name, aliases)
            if node is None:
                if any(key in filtered_entity_keys for key in _entity_keys(raw_name)):
                    continue
                warnings.append(
                    {
                        "event": "warning",
                        "file": "llm_metadata_store.json",
                        "chunk_id": chunk_id,
                        "entity_position": entity_position,
                        "reason": "cooccurrence_entity_not_found",
                        "entity": raw_name,
                    }
                )
                continue
            chunk_nodes[str(node["id"])] = node

        ordered_nodes = sorted(chunk_nodes.values(), key=lambda node: str(node["id"]))
        for source, target in combinations(ordered_nodes, 2):
            if source["id"] == target["id"]:
                continue
            key = (str(source["id"]), str(target["id"]))
            edge = edges.setdefault(
                key,
                _new_edge(source, target, "co_occurs_with", "co_occurrence"),
            )
            edge["weight"] += 1
            _append_unique(edge["chunk_ids"], chunk_id)
            _append_unique(edge["evidence_chunk_ids"], chunk_id)
            if not edge["chunk_id"] and chunk_id:
                edge["chunk_id"] = chunk_id

    return list(edges.values()), warnings


def _assign_edge_ids(edges: list[dict[str, Any]]) -> None:
    edges.sort(
        key=lambda edge: (
            -int(edge.get("weight", 0)),
            str(edge.get("edge_type", "")),
            str(edge.get("source", "")).casefold(),
            str(edge.get("relation", "")).casefold(),
            str(edge.get("target", "")).casefold(),
        )
    )
    for position, edge in enumerate(edges, start=1):
        edge["id"] = f"edge_{position:04d}"


def _graph_summary(nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> dict[str, Any]:
    degree: dict[str, int] = defaultdict(int)
    node_by_id = {str(node["id"]): node for node in nodes}
    for edge in edges:
        degree[str(edge["source_id"])] += 1
        degree[str(edge["target_id"])] += 1

    top_nodes = []
    for node_id, node_degree in sorted(
        degree.items(),
        key=lambda item: (-item[1], -int(node_by_id[item[0]].get("frequency", 0)), node_by_id[item[0]]["label"].casefold()),
    )[:20]:
        node = node_by_id[node_id]
        top_nodes.append(
            {
                "id": node_id,
                "label": node["label"],
                "degree": node_degree,
                "frequency": node["frequency"],
            }
        )

    top_edges = [
        {
            "id": edge["id"],
            "source": edge["source"],
            "relation": edge["relation"],
            "target": edge["target"],
            "edge_type": edge["edge_type"],
            "weight": edge["weight"],
        }
        for edge in edges[:20]
    ]

    return {
        "num_nodes": len(nodes),
        "num_edges": len(edges),
        "num_llm_edges": sum(edge["edge_type"] == "llm_extracted" for edge in edges),
        "num_cooccurrence_edges": sum(edge["edge_type"] == "co_occurrence" for edge in edges),
        "top_nodes_by_degree": top_nodes,
        "top_edges_by_weight": top_edges,
    }


def _write_trace(path: Path, events: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as file:
        for event in events:
            file.write(json.dumps(event, ensure_ascii=False) + "\n")
        file.write(
            json.dumps(
                {
                    "event": "graph_build_completed",
                    **summary,
                    "warning_count": sum(event.get("event") == "warning" for event in events),
                },
                ensure_ascii=False,
            )
            + "\n"
        )


def build_graph_artifact(
    storage_dir: str | Path,
    config_path: str | Path | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    paths = graph_artifact_paths(storage_dir)
    graph_config = load_graph_config(config_path=config_path, config=config)
    metadata_records = _load_json_list(paths["metadata_store"])
    entity_records = _load_json_list(paths["entity_index"])
    chunk_records = _load_json_list(paths["chunk_store"])
    chunk_ids = {
        str(record.get("chunk_id") or "").strip()
        for record in chunk_records
        if str(record.get("chunk_id") or "").strip()
    }

    nodes, aliases, filtered_entity_keys, node_events = _build_nodes_and_aliases(
        entity_records,
        graph_config,
    )
    llm_edges, llm_warnings = _build_llm_edges(
        metadata_records,
        aliases,
        filtered_entity_keys,
        chunk_ids,
    )
    if graph_config["include_cooccurrence_edges"]:
        cooccurrence_edges, cooccurrence_warnings = _build_cooccurrence_edges(
            metadata_records,
            aliases,
            filtered_entity_keys,
        )
    else:
        cooccurrence_edges, cooccurrence_warnings = [], []
    edges = [*llm_edges, *cooccurrence_edges]
    if not llm_edges:
        llm_warnings.append(
            {
                "event": "warning",
                "file": "graph_store.json",
                "reason": "no_llm_extracted_edges",
                "message": "No semantic LLM relations were materialized.",
            }
        )
    _assign_edge_ids(edges)

    summary = _graph_summary(nodes, edges)
    graph_store = {
        "nodes": nodes,
        "edges": edges,
        "edge_type_counts": {
            "llm_extracted": summary["num_llm_edges"],
            "co_occurrence": summary["num_cooccurrence_edges"],
        },
    }
    events = [*node_events, *llm_warnings, *cooccurrence_warnings]
    filtered_entity_count = sum(event.get("event") == "entity_filtered" for event in events)
    warnings = [event for event in events if event.get("event") == "warning"]

    save_json(paths["graph_store"], graph_store)

    # Generate relation embeddings for semantic edges
    semantic_edges = [edge for edge in edges if edge.get("edge_type") == "llm_extracted"]
    if semantic_edges:
        relation_texts = []
        for edge in semantic_edges:
            evidence = " ".join(
                text
                for text in (str(val or "").strip() for val in edge.get("evidence_texts", []) or [])
                if text
            )
            if not evidence:
                evidence = str(edge.get("evidence") or "")
            relation_text = " ".join(
                [
                    str(edge.get("source") or ""),
                    str(edge.get("relation") or ""),
                    str(edge.get("target") or ""),
                    evidence,
                ]
            ).strip()
            relation_texts.append(relation_text)

        try:
            embeddings = encode_texts(relation_texts)
            matrix = np.asarray(embeddings, dtype=np.float32)
            np.save(paths["relation_embeddings"], matrix)

            relation_index = []
            for row_idx, edge in enumerate(semantic_edges):
                relation_index.append({
                    "row": row_idx,
                    "relation_id": edge.get("id", ""),
                    "source_id": edge.get("source_id", ""),
                    "source": edge.get("source", ""),
                    "relation": edge.get("relation", ""),
                    "target_id": edge.get("target_id", ""),
                    "target": edge.get("target", ""),
                })
            save_json(paths["relation_embedding_index"], relation_index)
        except Exception as e:
            llm_warnings.append({
                "event": "warning",
                "file": "relation_embeddings",
                "reason": "relation_embeddings_failed",
                "message": f"Failed to generate relation embeddings: {e}"
            })
    else:
        np.save(paths["relation_embeddings"], np.empty((0, 0), dtype=np.float32))
        save_json(paths["relation_embedding_index"], [])

    _write_trace(
        paths["trace"],
        events,
        {
            **summary,
            "filtered_entity_count": filtered_entity_count,
            "excluded_entity_types": graph_config["exclude_entity_types"],
            "include_cooccurrence_edges": graph_config["include_cooccurrence_edges"],
        },
    )

    return {
        "paths": paths,
        "graph_store": graph_store,
        "config": graph_config,
        "filtered_entity_count": filtered_entity_count,
        "warnings": warnings,
        **summary,
    }
