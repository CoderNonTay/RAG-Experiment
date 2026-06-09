from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import shutil
from typing import Any

from ..common.tokenizer import normalize_text
from ..common.storage_paths import ensure_storage_layout, store_path, storage_root, trace_path
from ..common.utils import append_jsonl, ensure_dir, load_json, project_root, save_json, shorten_text
from ..embedding.embedding_model import load_chunk_store, resolve_chunk_store_path
from .graph_store_builder import build_graph_artifact
from .llm_client import (
    DEFAULT_LLM_CONFIG,
    LLMClient,
    load_llm_config,
    parse_metadata_json,
    resolve_llm_runtime,
    validate_metadata_payload,
)
from .relation_utils import metadata_needs_relation_reenrichment


def metadata_storage_dir(storage_dir: str | Path | None = None) -> Path:
    return storage_root(storage_dir)


def metadata_storage_paths(storage_dir: str | Path | None = None) -> dict[str, Path]:
    root = metadata_storage_dir(storage_dir)
    return {
        "storage_dir": root,
        "chunk_store": store_path("chunks", root),
        "llm_metadata_store": store_path("metadata", root),
        "llm_metadata_store_backup": store_path("metadata", root).parent / "llm_metadata_store.old.json",
        "llm_metadata_trace": trace_path("llm_metadata_trace.jsonl", root),
        "llm_metadata_reenrich_trace": trace_path("llm_metadata_reenrich_trace.jsonl", root),
        "entity_index": store_path("entities", root),
        "graph_store": store_path("graph", root),
    }


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_metadata_config(config_path: str | Path | None = None, config: dict[str, Any] | None = None) -> dict[str, Any]:
    if config is not None:
        merged = dict(DEFAULT_LLM_CONFIG)
        merged.update(config)
        return merged
    return load_llm_config(config_path)


def _normalize_metadata_record(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "chunk_id": str(record.get("chunk_id", "")).strip(),
        "doc_id": str(record.get("doc_id", "")).strip(),
        "section_title": str(record.get("section_title", "")).strip(),
        "metadata": record.get("metadata", {}),
        "backend": str(record.get("backend", "")).strip(),
        "created_at": str(record.get("created_at", "")).strip(),
    }


def _log_trace(paths: dict[str, Path], event: dict[str, Any], trace_key: str = "llm_metadata_trace") -> None:
    append_jsonl(paths[trace_key], event)


def _entity_sort_key(item: dict[str, Any]) -> tuple[int, int, str]:
    return (-int(item.get("mention_count", 0) or 0), -len(item.get("chunk_ids", []) or []), str(item.get("name", "")).lower())


def _relation_sort_key(item: dict[str, Any]) -> tuple[int, str, str, str]:
    return (-int(item.get("count", 0) or 0), str(item.get("source", "")).lower(), str(item.get("relation", "")).lower(), str(item.get("target", "")).lower())


def _dedupe_ordered(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        cleaned = str(value).strip()
        if not cleaned:
            continue
        key = normalize_text(cleaned) or cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        ordered.append(cleaned)
    return ordered


def build_entity_index(metadata_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    aggregated: dict[tuple[str, str], dict[str, Any]] = {}
    type_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)

    for record in metadata_records:
        metadata = record.get("metadata", {}) or {}
        chunk_id = str(record.get("chunk_id", "")).strip()
        doc_id = str(record.get("doc_id", "")).strip()
        section_title = str(record.get("section_title", "")).strip()
        summary = str(metadata.get("summary", "")).strip()
        main_topic = str(metadata.get("main_topic", "")).strip()

        for entity in metadata.get("entities", []) or []:
            if not isinstance(entity, dict):
                continue
            name = str(entity.get("name", "")).strip()
            entity_type = str(entity.get("type", "")).strip() or "topic"
            if not name:
                continue
            key = (normalize_text(name) or name.lower(), entity_type.lower())
            if key not in aggregated:
                aggregated[key] = {
                    "entity_id": "",
                    "name": name,
                    "type": entity_type,
                    "chunk_ids": [],
                    "doc_ids": [],
                    "section_titles": [],
                    "mention_count": 0,
                    "summary": "",
                    "main_topics": [],
                }
            row = aggregated[key]
            row["chunk_ids"].append(chunk_id)
            row["doc_ids"].append(doc_id)
            row["section_titles"].append(section_title)
            row["mention_count"] += 1
            if summary and len(summary) > len(str(row.get("summary", ""))):
                row["summary"] = summary
            if main_topic:
                row["main_topics"].append(main_topic)
            type_counts[key][entity_type] += 1

    rows: list[dict[str, Any]] = []
    for key, row in aggregated.items():
        entity_id = f"ent_{len(rows) + 1:03d}"
        types = type_counts[key]
        row["entity_id"] = entity_id
        row["chunk_ids"] = _dedupe_ordered(row["chunk_ids"])
        row["doc_ids"] = _dedupe_ordered(row["doc_ids"])
        row["section_titles"] = _dedupe_ordered(row["section_titles"])
        row["main_topics"] = _dedupe_ordered(row["main_topics"])
        if types:
            row["type"] = types.most_common(1)[0][0]
        rows.append(row)

    rows.sort(key=_entity_sort_key)
    for idx, row in enumerate(rows, start=1):
        row["entity_id"] = f"ent_{idx:03d}"
    return rows


def build_graph_store(metadata_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    aggregated: dict[tuple[str, str, str], dict[str, Any]] = {}

    for record in metadata_records:
        metadata = record.get("metadata", {}) or {}
        chunk_id = str(record.get("chunk_id", "")).strip()
        doc_id = str(record.get("doc_id", "")).strip()
        section_title = str(record.get("section_title", "")).strip()
        for relation in metadata.get("relations", []) or []:
            if not isinstance(relation, dict):
                continue
            source = str(relation.get("source", "")).strip()
            relation_name = str(relation.get("relation", "")).strip()
            target = str(relation.get("target", "")).strip()
            evidence = str(relation.get("evidence", "")).strip()
            if not source or not relation_name or not target:
                continue
            key = (normalize_text(source) or source.lower(), normalize_text(relation_name) or relation_name.lower(), normalize_text(target) or target.lower())
            if key not in aggregated:
                aggregated[key] = {
                    "relation_id": "",
                    "source": source,
                    "relation": relation_name,
                    "target": target,
                    "evidence": shorten_text(evidence, 220),
                    "chunk_ids": [],
                    "doc_ids": [],
                    "section_titles": [],
                    "count": 0,
                }
            row = aggregated[key]
            row["chunk_ids"].append(chunk_id)
            row["doc_ids"].append(doc_id)
            row["section_titles"].append(section_title)
            row["count"] += 1
            if evidence and len(evidence) > len(str(row.get("evidence", ""))):
                row["evidence"] = shorten_text(evidence, 220)

    rows = list(aggregated.values())
    rows.sort(key=_relation_sort_key)
    for idx, row in enumerate(rows, start=1):
        row["relation_id"] = f"rel_{idx:03d}"
        row["chunk_ids"] = _dedupe_ordered(row["chunk_ids"])
        row["doc_ids"] = _dedupe_ordered(row["doc_ids"])
        row["section_titles"] = _dedupe_ordered(row["section_titles"])
    return rows


def enrich_metadata_storage(
    input_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    config_path: str | Path | None = None,
    config: dict[str, Any] | None = None,
    client: LLMClient | None = None,
    retry_on_parse_error: bool | None = None,
    max_chunks: int | None = None,
    only_missing_relations: bool = False,
) -> dict[str, Any]:
    paths = metadata_storage_paths(output_dir)
    ensure_storage_layout(paths["storage_dir"])

    chunk_store_path = resolve_chunk_store_path(input_path, output_dir)
    chunks = load_chunk_store(input_path=input_path, storage_dir=output_dir)
    if not chunks:
        raise FileNotFoundError(f"No chunks found at {chunk_store_path}")
    if chunk_store_path.resolve() != paths["chunk_store"].resolve():
        save_json(paths["chunk_store"], chunks)

    config_data = _load_metadata_config(config_path=config_path, config=config)
    if max_chunks is not None:
        config_data["max_chunks"] = max_chunks
    if retry_on_parse_error is not None:
        config_data["retry_on_parse_error"] = retry_on_parse_error

    runtime = resolve_llm_runtime(config_data) if client is None else {
        "client": client,
        "requested_backend": getattr(client, "backend", "mock"),
        "backend": getattr(client, "backend", "mock"),
        "model": getattr(client, "model", str(config_data.get("model", "")) or "unknown"),
        "fallback_reason": "",
        "max_output_tokens": int(config_data.get("max_output_tokens", DEFAULT_LLM_CONFIG["max_output_tokens"])),
        "temperature": float(config_data.get("temperature", DEFAULT_LLM_CONFIG["temperature"])),
    }

    llm_client = runtime["client"]
    backend = str(runtime["backend"])
    model_name = str(runtime["model"])
    fallback_reason = str(runtime.get("fallback_reason", ""))
    existing_records_raw = load_json(paths["llm_metadata_store"], default=[]) or []
    existing_records = [
        _normalize_metadata_record(record)
        for record in existing_records_raw
        if isinstance(record, dict)
    ]
    existing_by_chunk = {
        record["chunk_id"]: record
        for record in existing_records
        if record["chunk_id"]
    }

    if only_missing_relations:
        candidate_chunks = [
            chunk
            for chunk in chunks
            if str(chunk.get("chunk_id") or "").strip() not in existing_by_chunk
            or metadata_needs_relation_reenrichment(
                existing_by_chunk[str(chunk.get("chunk_id") or "").strip()].get("metadata")
            )
        ]
        trace_key = "llm_metadata_reenrich_trace"
    else:
        candidate_chunks = chunks
        trace_key = "llm_metadata_trace"

    max_items = int(config_data.get("max_chunks", DEFAULT_LLM_CONFIG["max_chunks"]))
    chunks_to_process = candidate_chunks[:max_items] if max_items > 0 else candidate_chunks

    if only_missing_relations and paths["llm_metadata_store"].exists():
        shutil.copy2(paths["llm_metadata_store"], paths["llm_metadata_store_backup"])

    _log_trace(
        paths,
        {
            "event": "reenrich_run_started" if only_missing_relations else "run_started",
            "requested_backend": runtime["requested_backend"],
            "effective_backend": backend,
            "model": model_name,
            "chunk_count": len(chunks_to_process),
            "candidate_chunk_count": len(candidate_chunks),
            "total_chunks_available": len(chunks),
            "fallback_reason": fallback_reason,
            "only_missing_relations": only_missing_relations,
            "mock_relation_quality_warning": (
                "Mock mode uses heuristic relations and is not equivalent to semantic LLM extraction."
                if backend == "mock"
                else ""
            ),
        },
        trace_key=trace_key,
    )

    metadata_records: list[dict[str, Any]] = []
    replacement_records: dict[str, dict[str, Any]] = {}
    processed = 0
    failures = 0
    parse_failures = 0

    for chunk in chunks_to_process:
        processed += 1
        chunk_id = str(chunk.get("chunk_id", "")).strip()
        doc_id = str(chunk.get("doc_id", "")).strip()
        section_title = str(chunk.get("section_title", "")).strip()
        raw_output = ""
        last_error = ""
        parsed_metadata: dict[str, Any] | None = None
        attempts = 2 if bool(config_data.get("retry_on_parse_error", True)) else 1

        for attempt in range(1, attempts + 1):
            try:
                raw_output = llm_client.generate_metadata(chunk, retry_reason=last_error or None)
                parsed_metadata = parse_metadata_json(raw_output)
                break
            except Exception as exc:
                last_error = str(exc)
                _log_trace(
                    paths,
                    {
                        "event": "chunk_attempt_failed",
                        "chunk_id": chunk_id,
                        "doc_id": doc_id,
                        "section_title": section_title,
                        "backend": backend,
                        "model": model_name,
                        "attempt": attempt,
                        "attempts": attempts,
                        "status": "retrying" if attempt < attempts else "failed",
                        "error": last_error,
                        "raw_preview": shorten_text(raw_output or "", 280),
                    },
                    trace_key=trace_key,
                )
                raw_output = raw_output or ""
                if attempt >= attempts:
                    parsed_metadata = None
                continue

        if parsed_metadata is None:
            failures += 1
            parse_failures += 1 if "JSON" in last_error.upper() or "json" in last_error.lower() else 0
            _log_trace(
                paths,
                {
                    "event": "chunk_failed",
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "section_title": section_title,
                    "backend": backend,
                    "model": model_name,
                    "attempts": attempts,
                    "status": "failed",
                    "error": last_error or "metadata validation failed",
                    "raw_preview": shorten_text(raw_output, 280),
                },
                trace_key=trace_key,
            )
            continue

        normalized_metadata = validate_metadata_payload(parsed_metadata)
        record = _normalize_metadata_record(
            {
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "section_title": section_title,
                "metadata": normalized_metadata,
                "backend": backend,
                "created_at": _utc_now_iso(),
            }
        )
        if only_missing_relations:
            replacement_records[chunk_id] = record
        else:
            metadata_records.append(record)
        _log_trace(
            paths,
            {
                "event": "chunk_enriched",
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "section_title": section_title,
                "backend": backend,
                "model": model_name,
                "attempts": attempts,
                "status": "success",
                "summary_length": len(str(normalized_metadata.get("summary", ""))),
                "keyword_count": len(normalized_metadata.get("keywords", []) or []),
                "entity_count": len(normalized_metadata.get("entities", []) or []),
                "relation_count": len(normalized_metadata.get("relations", []) or []),
                "question_types_supported": normalized_metadata.get("question_types_supported", []),
                "raw_preview": shorten_text(raw_output, 280),
            },
            trace_key=trace_key,
        )

    if only_missing_relations:
        metadata_records = []
        seen_chunk_ids: set[str] = set()
        for chunk in chunks:
            chunk_id = str(chunk.get("chunk_id") or "").strip()
            record = replacement_records.get(chunk_id) or existing_by_chunk.get(chunk_id)
            if record is not None:
                metadata_records.append(record)
                seen_chunk_ids.add(chunk_id)
        for record in existing_records:
            if record["chunk_id"] and record["chunk_id"] not in seen_chunk_ids:
                metadata_records.append(record)

    entity_index = build_entity_index(metadata_records)
    save_json(paths["llm_metadata_store"], metadata_records)
    save_json(paths["entity_index"], entity_index)
    graph_summary = build_graph_artifact(paths["storage_dir"])

    summary = {
        "paths": paths,
        "config": config_data,
        "requested_backend": runtime["requested_backend"],
        "backend": backend,
        "model": model_name,
        "chunk_count_available": len(chunks),
        "chunk_count_processed": processed,
        "chunk_count_enriched": len(replacement_records) if only_missing_relations else len(metadata_records),
        "metadata_record_count": len(metadata_records),
        "chunk_count_failed": failures,
        "parse_failures": parse_failures,
        "entity_count": len(entity_index),
        "relation_count": graph_summary["num_llm_edges"],
        "graph_edge_count": graph_summary["num_edges"],
        "cooccurrence_edge_count": graph_summary["num_cooccurrence_edges"],
        "only_missing_relations": only_missing_relations,
        "candidate_chunk_count": len(candidate_chunks),
        "mock_relation_quality_warning": (
            "Mock mode uses heuristic relations and should not be treated as high-quality semantic extraction."
            if backend == "mock"
            else ""
        ),
    }

    _log_trace(
        paths,
        {
            "event": "reenrich_run_completed" if only_missing_relations else "run_completed",
            "requested_backend": runtime["requested_backend"],
            "effective_backend": backend,
            "model": model_name,
            "chunk_count_processed": processed,
            "chunk_count_enriched": len(replacement_records) if only_missing_relations else len(metadata_records),
            "metadata_record_count": len(metadata_records),
            "chunk_count_failed": failures,
            "entity_count": len(entity_index),
            "relation_count": graph_summary["num_llm_edges"],
            "graph_edge_count": graph_summary["num_edges"],
            "cooccurrence_edge_count": graph_summary["num_cooccurrence_edges"],
        },
        trace_key=trace_key,
    )

    return summary
