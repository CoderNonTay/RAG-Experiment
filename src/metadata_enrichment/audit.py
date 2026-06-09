from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from ..common.tokenizer import normalize_text
from ..common.storage_paths import report_path, store_path, storage_root
from ..common.utils import load_json, save_json
from .graph_store_builder import load_graph_config
from .relation_utils import (
    entity_match_keys,
    is_blacklisted_entity,
    normalize_relation_predicate,
    parse_relation,
    relation_display,
)


def _load_list(path: Path, required: bool = True) -> list[dict[str, Any]]:
    data = load_json(path, default=None)
    if data is None:
        if required:
            raise FileNotFoundError(f"Missing input file: {path}")
        return []
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array in {path}")
    return [row for row in data if isinstance(row, dict)]


def _load_graph(path: Path) -> dict[str, Any]:
    data = load_json(path, default={}) or {}
    return data if isinstance(data, dict) else {}


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        values = [str(value).replace("|", "\\|").replace("\n", " ") for value in row]
        lines.append("| " + " | ".join(values) + " |")
    return lines


def _write_markdown(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def audit_metadata(storage_dir: str | Path) -> dict[str, Any]:
    storage = storage_root(storage_dir)
    chunk_path = store_path("chunks", storage)
    metadata_path = store_path("metadata", storage)
    entity_path = store_path("entities", storage)
    graph_path = store_path("graph", storage)

    chunks = _load_list(chunk_path)
    metadata_records = _load_list(metadata_path)
    entity_index = _load_list(entity_path, required=False)
    graph_store = _load_graph(graph_path)

    chunk_ids = {str(row.get("chunk_id") or "").strip() for row in chunks}
    metadata_by_chunk = {
        str(row.get("chunk_id") or "").strip(): row
        for row in metadata_records
        if str(row.get("chunk_id") or "").strip()
    }
    missing_metadata = sorted(chunk_ids - set(metadata_by_chunk))
    orphan_metadata = sorted(set(metadata_by_chunk) - chunk_ids)

    counts = Counter()
    entity_frequency: Counter[str] = Counter()
    entity_display: dict[str, str] = {}
    predicate_frequency: Counter[str] = Counter()
    relation_classification: Counter[str] = Counter()
    invalid_examples: list[dict[str, Any]] = []
    abnormal_examples: list[dict[str, Any]] = []
    entity_rich_without_relations: list[dict[str, Any]] = []
    total_entities = 0
    total_raw_relations = 0

    for record in metadata_records:
        chunk_id = str(record.get("chunk_id") or "").strip()
        metadata = record.get("metadata")
        if not isinstance(metadata, dict):
            abnormal_examples.append(
                {"chunk_id": chunk_id, "classification": "invalid_metadata", "reason": "metadata is not an object"}
            )
            continue

        for field in ("summary", "main_topic"):
            if str(metadata.get(field) or "").strip():
                counts[f"chunks_with_{field}"] += 1
        for field in ("keywords", "entities"):
            values = metadata.get(field)
            if isinstance(values, list) and values:
                counts[f"chunks_with_{field}"] += 1

        entities = metadata.get("entities", [])
        entity_count = 0
        if isinstance(entities, list):
            for entity in entities:
                if not isinstance(entity, dict):
                    continue
                name = str(entity.get("name") or "").strip()
                if not name:
                    continue
                entity_count += 1
                key = normalize_text(name) or name.casefold()
                entity_frequency[key] += 1
                entity_display.setdefault(key, name)
        total_entities += entity_count

        relations = metadata.get("relations")
        if relations is None or relations == []:
            relation_classification["empty_relation"] += 1
            if entity_count:
                entity_rich_without_relations.append(
                    {
                        "chunk_id": chunk_id,
                        "doc_id": record.get("doc_id", ""),
                        "section_title": record.get("section_title", ""),
                        "entity_count": entity_count,
                        "entities": [
                            str(entity.get("name") or "")
                            for entity in entities
                            if isinstance(entity, dict) and str(entity.get("name") or "").strip()
                        ],
                    }
                )
            continue
        if not isinstance(relations, list):
            relation_classification["malformed_relation"] += 1
            invalid_examples.append(
                {
                    "chunk_id": chunk_id,
                    "classification": "malformed_relation",
                    "reason": "metadata.relations is not an array",
                    "raw": relations,
                }
            )
            continue

        counts["chunks_with_relations"] += 1
        for position, raw_relation in enumerate(relations):
            total_raw_relations += 1
            parsed = parse_relation(raw_relation)
            relation_classification[parsed.classification] += 1
            if parsed.relation:
                predicate_frequency[normalize_relation_predicate(parsed.relation)] += 1
            if parsed.classification != "valid_relation":
                example = {
                    "chunk_id": chunk_id,
                    "position": position,
                    "classification": parsed.classification,
                    "reason": parsed.reason,
                    "relation": relation_display(raw_relation),
                    "raw": raw_relation,
                }
                abnormal_examples.append(example)
                if parsed.classification in {"invalid_relation", "malformed_relation"}:
                    invalid_examples.append(example)

    metadata_count = len(metadata_records)
    relation_ratio = counts["chunks_with_relations"] / metadata_count if metadata_count else 0.0
    average_entities = total_entities / metadata_count if metadata_count else 0.0
    average_relations = total_raw_relations / metadata_count if metadata_count else 0.0
    entity_rich_without_relations.sort(key=lambda row: (-int(row["entity_count"]), str(row["chunk_id"])))

    extraction_active = total_raw_relations > 0
    graph_ready = (
        len(missing_metadata) == 0
        and extraction_active
        and relation_ratio >= 0.25
        and relation_classification["valid_relation"] + relation_classification["alternate_format_relation"]
        >= total_raw_relations * 0.8
    )
    warnings: list[str] = []
    if not extraction_active:
        warnings.append("Relation extraction is not working: no raw relations were found.")
    elif relation_ratio < 0.1:
        warnings.append("Relation coverage is near zero; semantic graph construction is not reliable.")
    elif relation_ratio < 0.25:
        warnings.append("Relation extraction works, but coverage is sparse and co-occurrence edges will dominate.")
    if missing_metadata:
        warnings.append(f"{len(missing_metadata)} chunks do not have metadata records.")
    if invalid_examples:
        warnings.append(f"{len(invalid_examples)} invalid or malformed relation examples need attention.")

    top_entities = [
        {"name": entity_display[key], "frequency": count}
        for key, count in entity_frequency.most_common(30)
    ]
    top_predicates = [
        {"relation": predicate, "frequency": count}
        for predicate, count in predicate_frequency.most_common(30)
    ]
    edge_type_counts = Counter(
        str(edge.get("edge_type") or "unknown")
        for edge in graph_store.get("edges", [])
        if isinstance(edge, dict)
    )

    report = {
        "inputs": {
            "chunk_store": str(chunk_path),
            "llm_metadata_store": str(metadata_path),
            "entity_index": str(entity_path),
            "graph_store": str(graph_path),
        },
        "summary": {
            "num_chunks": len(chunks),
            "num_metadata_records": metadata_count,
            "num_missing_metadata_chunks": len(missing_metadata),
            "num_orphan_metadata_records": len(orphan_metadata),
            "chunks_with_summary": counts["chunks_with_summary"],
            "chunks_with_main_topic": counts["chunks_with_main_topic"],
            "chunks_with_keywords": counts["chunks_with_keywords"],
            "chunks_with_entities": counts["chunks_with_entities"],
            "chunks_with_relations": counts["chunks_with_relations"],
            "relation_chunk_ratio": round(relation_ratio, 6),
            "total_extracted_entities": total_entities,
            "total_raw_relations": total_raw_relations,
            "average_entities_per_chunk": round(average_entities, 6),
            "average_relations_per_chunk": round(average_relations, 6),
            "entity_index_records": len(entity_index),
            "graph_edge_type_counts": dict(edge_type_counts),
        },
        "relation_format_counts": {
            "valid_relation_count": relation_classification["valid_relation"],
            "alternate_format_relation_count": relation_classification["alternate_format_relation"],
            "invalid_relation_count": relation_classification["invalid_relation"],
            "malformed_relation_count": relation_classification["malformed_relation"],
            "empty_relation_chunk_count": relation_classification["empty_relation"],
        },
        "missing_metadata_chunk_ids": missing_metadata,
        "orphan_metadata_chunk_ids": orphan_metadata,
        "top_entities": top_entities,
        "top_relation_predicates": top_predicates,
        "entity_rich_chunks_without_relations": entity_rich_without_relations[:30],
        "abnormal_relation_examples": abnormal_examples[:30],
        "invalid_relation_examples": invalid_examples[:20],
        "assessment": {
            "metadata_sufficient_for_graph": graph_ready,
            "relation_extraction_active": extraction_active,
            "warnings": warnings,
            "conclusion": (
                "Metadata is sufficiently populated for semantic graph construction."
                if graph_ready
                else "Metadata is incomplete for a balanced semantic graph; relation extraction or endpoint compatibility needs improvement."
            ),
        },
    }

    json_path = report_path("metadata_audit_report.json", storage)
    markdown_path = report_path("metadata_audit_report.md", storage)
    save_json(json_path, report)

    lines = [
        "# Metadata Audit Report",
        "",
        "## Kết luận",
        "",
        f"- Metadata đủ dùng cho graph cân bằng: **{'Có' if graph_ready else 'Chưa'}**",
        f"- Relation extraction đang hoạt động: **{'Có' if extraction_active else 'Không'}**",
        f"- Tỷ lệ chunk có relation: **{relation_ratio:.2%}**",
        f"- Nhận xét: {report['assessment']['conclusion']}",
    ]
    for warning in warnings:
        lines.append(f"- Cảnh báo: {warning}")
    lines.extend(
        [
            "",
            "## Tổng quan",
            "",
            *_markdown_table(
                ["Metric", "Value"],
                [[key, value] for key, value in report["summary"].items()],
            ),
            "",
            "## Format relation",
            "",
            *_markdown_table(
                ["Classification", "Count"],
                [[key, value] for key, value in report["relation_format_counts"].items()],
            ),
            "",
            "## Top 30 entities",
            "",
            *_markdown_table(
                ["Entity", "Frequency"],
                [[row["name"], row["frequency"]] for row in top_entities],
            ),
            "",
            "## Top 30 relation predicates",
            "",
            *_markdown_table(
                ["Relation", "Frequency"],
                [[row["relation"], row["frequency"]] for row in top_predicates],
            ),
            "",
            "## Chunks có nhiều entities nhưng không có relations",
            "",
            *_markdown_table(
                ["Chunk", "Entities", "Entity names"],
                [
                    [row["chunk_id"], row["entity_count"], ", ".join(row["entities"][:12])]
                    for row in entity_rich_without_relations[:30]
                ],
            ),
            "",
            "## Relation bất thường",
            "",
            *_markdown_table(
                ["Chunk", "Classification", "Reason", "Relation"],
                [
                    [row["chunk_id"], row["classification"], row["reason"], row["relation"]]
                    for row in abnormal_examples[:30]
                ],
            ),
        ]
    )
    _write_markdown(markdown_path, lines)
    report["outputs"] = {"json": str(json_path), "markdown": str(markdown_path)}
    return report


def _is_filtered_entity(record: dict[str, Any], graph_config: dict[str, Any]) -> bool:
    entity_type = str(record.get("type") or "").strip().casefold()
    if entity_type in set(graph_config.get("exclude_entity_types", [])):
        return True
    return is_blacklisted_entity(record.get("name") or record.get("label"))


def _build_entity_aliases(
    entity_records: list[dict[str, Any]],
    graph_config: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], set[str]]:
    aliases: dict[str, dict[str, Any]] = {}
    filtered_keys: set[str] = set()
    for record in entity_records:
        name = str(record.get("name") or record.get("label") or "").strip()
        if not name:
            continue
        keys = entity_match_keys(name)
        if _is_filtered_entity(record, graph_config):
            filtered_keys.update(keys)
            continue
        frequency = int(record.get("mention_count") or record.get("frequency") or 0)
        for key in keys:
            current = aliases.get(key)
            current_frequency = int(current.get("mention_count") or current.get("frequency") or 0) if current else -1
            if current is None or frequency > current_frequency:
                aliases[key] = record
    return aliases, filtered_keys


def _match_entity(value: str, aliases: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    for key in entity_match_keys(value):
        if key in aliases:
            return aliases[key]
    return None


def audit_graph_relation_compatibility(
    storage_dir: str | Path,
    graph_config_path: str | Path | None = None,
) -> dict[str, Any]:
    storage = storage_root(storage_dir)
    metadata_path = store_path("metadata", storage)
    entity_path = store_path("entities", storage)
    graph_path = store_path("graph", storage)

    metadata_records = _load_list(metadata_path)
    entity_records = _load_list(entity_path)
    graph_store = _load_graph(graph_path)
    graph_config = load_graph_config(config_path=graph_config_path)
    aliases, filtered_keys = _build_entity_aliases(entity_records, graph_config)

    status_counts: Counter[str] = Counter()
    drop_reasons: Counter[str] = Counter()
    usable_examples: list[dict[str, Any]] = []
    dropped_examples: list[dict[str, Any]] = []
    total_raw_relations = 0

    for record in metadata_records:
        chunk_id = str(record.get("chunk_id") or "").strip()
        metadata = record.get("metadata") or {}
        relations = metadata.get("relations", []) if isinstance(metadata, dict) else []
        if not isinstance(relations, list):
            status_counts["dropped_invalid_format"] += 1
            drop_reasons["relations_not_array"] += 1
            dropped_examples.append(
                {"chunk_id": chunk_id, "status": "dropped_invalid_format", "reason": "relations_not_array"}
            )
            continue

        for position, raw_relation in enumerate(relations):
            total_raw_relations += 1
            parsed = parse_relation(raw_relation)
            base = {
                "chunk_id": chunk_id,
                "position": position,
                "source": parsed.source,
                "relation": normalize_relation_predicate(parsed.relation),
                "target": parsed.target,
                "classification": parsed.classification,
            }
            if parsed.classification not in {"valid_relation", "alternate_format_relation"}:
                status = "dropped_invalid_format"
                reason = parsed.reason or parsed.classification
            elif is_blacklisted_entity(parsed.source) or is_blacklisted_entity(parsed.target):
                status = "dropped_blacklisted_entity"
                reason = "generic endpoint is blacklisted"
            else:
                source = _match_entity(parsed.source, aliases)
                target = _match_entity(parsed.target, aliases)
                source_filtered = any(key in filtered_keys for key in entity_match_keys(parsed.source))
                target_filtered = any(key in filtered_keys for key in entity_match_keys(parsed.target))
                if source is None:
                    status = "dropped_blacklisted_entity" if source_filtered else "dropped_source_not_found"
                    reason = "source endpoint was filtered" if source_filtered else "source endpoint not found"
                elif target is None:
                    status = "dropped_blacklisted_entity" if target_filtered else "dropped_target_not_found"
                    reason = "target endpoint was filtered" if target_filtered else "target endpoint not found"
                else:
                    source_id = str(source.get("entity_id") or source.get("id") or "")
                    target_id = str(target.get("entity_id") or target.get("id") or "")
                    if source_id == target_id:
                        status = "dropped_self_loop"
                        reason = "source and target resolve to the same canonical entity"
                    else:
                        status = "usable_for_graph"
                        reason = ""
                        base.update(
                            {
                                "canonical_source": source.get("name") or source.get("label"),
                                "canonical_target": target.get("name") or target.get("label"),
                            }
                        )

            status_counts[status] += 1
            if status == "usable_for_graph":
                if len(usable_examples) < 30:
                    usable_examples.append(base)
            else:
                drop_reasons[reason] += 1
                if len(dropped_examples) < 30:
                    dropped_examples.append({**base, "status": status, "reason": reason, "raw": raw_relation})

    current_edge_counts = Counter(
        str(edge.get("edge_type") or "unknown")
        for edge in graph_store.get("edges", [])
        if isinstance(edge, dict)
    )
    usable_count = status_counts["usable_for_graph"]
    dropped_count = total_raw_relations - usable_count
    if total_raw_relations == 0:
        conclusion = "Graph has no semantic edges because metadata contains no raw relations."
    elif usable_count == 0:
        conclusion = "Raw relations exist, but all are dropped by format, filtering, endpoint matching, or self-loop checks."
    elif current_edge_counts.get("llm_extracted", 0) == 0:
        conclusion = "Usable relations exist, but the current graph builder did not materialize them as llm_extracted edges."
    elif current_edge_counts.get("co_occurrence", 0) > current_edge_counts.get("llm_extracted", 0) * 5:
        conclusion = "Semantic edges exist, but sparse relation coverage makes co-occurrence edges dominate visualization."
    else:
        conclusion = "The graph contains usable semantic relations and they are represented as llm_extracted edges."

    report = {
        "inputs": {
            "llm_metadata_store": str(metadata_path),
            "entity_index": str(entity_path),
            "graph_store": str(graph_path),
        },
        "summary": {
            "total_raw_relations": total_raw_relations,
            "usable_for_graph_count": usable_count,
            "dropped_count": dropped_count,
            "usable_ratio": round(usable_count / total_raw_relations, 6) if total_raw_relations else 0.0,
            "edge_type_counts": dict(current_edge_counts),
        },
        "classification_counts": dict(status_counts),
        "drop_reasons": dict(drop_reasons),
        "dropped_relation_examples": dropped_examples,
        "usable_relation_examples": usable_examples,
        "conclusion": conclusion,
    }

    json_path = report_path("graph_relation_compatibility_report.json", storage)
    markdown_path = report_path("graph_relation_compatibility_report.md", storage)
    save_json(json_path, report)
    lines = [
        "# Graph Relation Compatibility Report",
        "",
        "## Kết luận",
        "",
        conclusion,
        "",
        "## Tổng quan",
        "",
        *_markdown_table(
            ["Metric", "Value"],
            [[key, value] for key, value in report["summary"].items()],
        ),
        "",
        "## Phân loại relation",
        "",
        *_markdown_table(
            ["Status", "Count"],
            [[key, value] for key, value in status_counts.items()],
        ),
        "",
        "## Lý do bị drop",
        "",
        *_markdown_table(
            ["Reason", "Count"],
            [[key, value] for key, value in drop_reasons.most_common()],
        ),
        "",
        "## 30 relation bị drop",
        "",
        *_markdown_table(
            ["Chunk", "Status", "Source", "Relation", "Target", "Reason"],
            [
                [
                    row["chunk_id"],
                    row["status"],
                    row["source"],
                    row["relation"],
                    row["target"],
                    row["reason"],
                ]
                for row in dropped_examples
            ],
        ),
    ]
    _write_markdown(markdown_path, lines)
    report["outputs"] = {"json": str(json_path), "markdown": str(markdown_path)}
    return report
