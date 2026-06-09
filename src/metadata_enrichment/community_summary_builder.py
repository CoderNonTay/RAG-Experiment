from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from ..common.openai_service import openai_client, openai_model
from ..common.storage_paths import store_path, storage_root, trace_path
from ..common.utils import ensure_dir, load_json, save_json, shorten_text


DEFAULT_QUESTION_TYPES = ["global", "comparison", "method_explanation"]
MAX_REPRESENTATIVE_CHUNKS = 8
MAX_CONTEXT_CHARS = 7000


def community_summary_paths(storage_dir: str | Path | None = None) -> dict[str, Path]:
    root = storage_root(storage_dir)
    return {
        "storage_dir": root,
        "community_store": store_path("communities", root),
        "chunk_store": store_path("chunks", root),
        "metadata_store": store_path("metadata", root),
        "summary_store": store_path("community_summaries", root),
        "trace": trace_path("community_summary_trace.jsonl", root),
    }


def _load_json_list(path: Path) -> list[dict[str, Any]]:
    data = load_json(path, default=None)
    if data is None:
        raise FileNotFoundError(f"Missing input file: {path}")
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array in {path}")
    return [record for record in data if isinstance(record, dict)]


def _write_trace(path: Path, events: list[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as file:
        for event in events:
            file.write(json.dumps(event, ensure_ascii=False) + "\n")


def _top_labels(top_entities: Any, limit: int = 10) -> list[str]:
    if not isinstance(top_entities, list):
        return []
    labels: list[str] = []
    seen: set[str] = set()
    for entity in top_entities:
        if not isinstance(entity, dict):
            continue
        label = str(entity.get("label") or entity.get("name") or "").strip()
        if not label or label.casefold() in seen:
            continue
        labels.append(label)
        seen.add(label.casefold())
        if len(labels) >= limit:
            break
    return labels


def _metadata_for_chunks(
    chunk_ids: list[str],
    metadata_by_chunk: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for chunk_id in chunk_ids:
        record = metadata_by_chunk.get(chunk_id)
        if record:
            rows.append(record)
    return rows


def _keywords_and_topics(metadata_records: list[dict[str, Any]], limit: int = 10) -> tuple[list[str], list[str]]:
    topic_counts: Counter[str] = Counter()
    keyword_counts: Counter[str] = Counter()
    for record in metadata_records:
        metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
        main_topic = str(metadata.get("main_topic") or "").strip()
        if main_topic:
            topic_counts[main_topic] += 1
        keywords = metadata.get("keywords", [])
        if isinstance(keywords, list):
            for keyword in keywords:
                cleaned = str(keyword).strip()
                if cleaned:
                    keyword_counts[cleaned] += 1

    topics = [topic for topic, _ in topic_counts.most_common(limit)]
    keywords = [keyword for keyword, _ in keyword_counts.most_common(limit)]
    return topics, keywords


def _representative_chunk_ids(
    community: dict[str, Any],
    metadata_by_chunk: dict[str, dict[str, Any]],
    limit: int = MAX_REPRESENTATIVE_CHUNKS,
) -> list[str]:
    chunk_ids = [str(chunk_id).strip() for chunk_id in community.get("chunk_ids", []) or [] if str(chunk_id).strip()]
    scored: list[tuple[int, int, str]] = []
    for index, chunk_id in enumerate(chunk_ids):
        metadata_record = metadata_by_chunk.get(chunk_id, {})
        metadata = metadata_record.get("metadata") if isinstance(metadata_record.get("metadata"), dict) else {}
        score = 0
        if metadata.get("summary"):
            score += 3
        if metadata.get("main_topic"):
            score += 1
        if metadata.get("keywords"):
            score += 1
        scored.append((-score, index, chunk_id))
    scored.sort()
    return [chunk_id for _, _, chunk_id in scored[:limit]]


def _summary_snippets(metadata_records: list[dict[str, Any]], limit: int = 4) -> list[str]:
    snippets: list[str] = []
    seen: set[str] = set()
    for record in metadata_records:
        metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
        summary = shorten_text(str(metadata.get("summary") or "").strip(), 260)
        if not summary or summary.casefold() in seen:
            continue
        snippets.append(summary)
        seen.add(summary.casefold())
        if len(snippets) >= limit:
            break
    return snippets


def _extractive_summary(
    community: dict[str, Any],
    key_entities: list[str],
    key_topics: list[str],
    key_keywords: list[str],
    snippets: list[str],
) -> str:
    label = str(community.get("label") or "This community").strip()
    parts = [f"{label} groups evidence about {', '.join(key_entities[:5]) or 'related entities'}."]
    if key_topics:
        parts.append(f"Main topics: {', '.join(key_topics[:4])}.")
    if key_keywords:
        parts.append(f"Important keywords: {', '.join(key_keywords[:6])}.")
    if snippets:
        parts.append("Representative evidence: " + " ".join(snippets[:3]))
    return shorten_text(" ".join(parts), 1200)


def _build_llm_input(
    community: dict[str, Any],
    key_entities: list[str],
    key_topics: list[str],
    key_keywords: list[str],
    metadata_records: list[dict[str, Any]],
    chunk_by_id: dict[str, dict[str, Any]],
    representative_chunk_ids: list[str],
) -> str:
    payload = {
        "community_id": community.get("community_id", ""),
        "label": community.get("label", ""),
        "key_entities": key_entities,
        "key_topics": key_topics,
        "key_keywords": key_keywords,
        "metadata_summaries": [
            {
                "chunk_id": record.get("chunk_id", ""),
                "summary": (record.get("metadata") or {}).get("summary", ""),
                "main_topic": (record.get("metadata") or {}).get("main_topic", ""),
                "keywords": (record.get("metadata") or {}).get("keywords", []),
            }
            for record in metadata_records[:MAX_REPRESENTATIVE_CHUNKS]
            if isinstance(record.get("metadata"), dict)
        ],
        "chunks": [
            {
                "chunk_id": chunk_id,
                "doc_id": chunk_by_id.get(chunk_id, {}).get("doc_id", ""),
                "section_title": chunk_by_id.get(chunk_id, {}).get("section_title", ""),
                "text": shorten_text(str(chunk_by_id.get(chunk_id, {}).get("text") or ""), 700),
            }
            for chunk_id in representative_chunk_ids
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)[:MAX_CONTEXT_CHARS]


def _llm_summary(
    community: dict[str, Any],
    key_entities: list[str],
    key_topics: list[str],
    key_keywords: list[str],
    metadata_records: list[dict[str, Any]],
    chunk_by_id: dict[str, dict[str, Any]],
    representative_chunk_ids: list[str],
    model_name: str,
) -> str:
    client = openai_client()
    if client is None:
        raise RuntimeError("OPENAI_API_KEY is not set or OpenAI SDK is unavailable.")

    instructions = (
        "You write short community summaries for a GraphRAG-style retrieval system.\n"
        "Use only the provided community entities, chunk snippets, and metadata summaries.\n"
        "Do not add outside facts. Do not cite papers or authors unless they are central entities.\n"
        "Write 3-5 concise sentences. Focus on what global questions this community can support.\n"
    )
    response = client.responses.create(
        model=model_name,
        instructions=instructions,
        input=_build_llm_input(
            community=community,
            key_entities=key_entities,
            key_topics=key_topics,
            key_keywords=key_keywords,
            metadata_records=metadata_records,
            chunk_by_id=chunk_by_id,
            representative_chunk_ids=representative_chunk_ids,
        ),
        max_output_tokens=300,
        temperature=0,
    )
    return str(getattr(response, "output_text", "") or "").strip()


def _summary_record(
    community: dict[str, Any],
    mode: str,
    metadata_by_chunk: dict[str, dict[str, Any]],
    chunk_by_id: dict[str, dict[str, Any]],
    model_name: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    events: list[dict[str, Any]] = []
    key_entities = _top_labels(community.get("top_entities", []))
    representative_chunk_ids = _representative_chunk_ids(community, metadata_by_chunk)
    metadata_records = _metadata_for_chunks(representative_chunk_ids, metadata_by_chunk)
    key_topics, key_keywords = _keywords_and_topics(metadata_records)
    snippets = _summary_snippets(metadata_records)

    effective_mode = mode
    if mode == "llm":
        try:
            summary = _llm_summary(
                community=community,
                key_entities=key_entities,
                key_topics=key_topics,
                key_keywords=key_keywords,
                metadata_records=metadata_records,
                chunk_by_id=chunk_by_id,
                representative_chunk_ids=representative_chunk_ids,
                model_name=model_name,
            )
            if not summary:
                raise RuntimeError("LLM returned an empty summary.")
        except Exception as exc:
            effective_mode = "extractive_fallback"
            events.append(
                {
                    "event": "warning",
                    "community_id": community.get("community_id", ""),
                    "reason": "llm_summary_failed",
                    "error": str(exc),
                }
            )
            summary = _extractive_summary(community, key_entities, key_topics, key_keywords, snippets)
    else:
        summary = _extractive_summary(community, key_entities, key_topics, key_keywords, snippets)

    record = {
        "community_id": community.get("community_id", ""),
        "label": community.get("label", ""),
        "summary": summary,
        "key_entities": key_entities,
        "key_topics": key_topics or key_keywords[:8],
        "representative_chunk_ids": representative_chunk_ids,
        "doc_ids": list(community.get("doc_ids", []) or []),
        "question_types_supported": DEFAULT_QUESTION_TYPES,
    }
    events.append(
        {
            "event": "community_summary_created",
            "community_id": record["community_id"],
            "mode": effective_mode,
            "label": record["label"],
            "representative_chunk_count": len(representative_chunk_ids),
            "summary_length": len(summary),
        }
    )
    return record, events


def build_community_summary_artifacts(
    storage_dir: str | Path | None = None,
    mode: str = "extractive",
    model_name: str | None = None,
) -> dict[str, Any]:
    normalized_mode = mode.strip().lower()
    if normalized_mode not in {"extractive", "llm"}:
        raise ValueError("mode must be either 'extractive' or 'llm'.")

    paths = community_summary_paths(storage_dir)
    communities = _load_json_list(paths["community_store"])
    chunks = _load_json_list(paths["chunk_store"])
    metadata_records = _load_json_list(paths["metadata_store"])

    chunk_by_id = {
        str(chunk.get("chunk_id") or "").strip(): chunk
        for chunk in chunks
        if str(chunk.get("chunk_id") or "").strip()
    }
    metadata_by_chunk = {
        str(record.get("chunk_id") or "").strip(): record
        for record in metadata_records
        if str(record.get("chunk_id") or "").strip()
    }
    model = model_name or openai_model()

    trace_events: list[dict[str, Any]] = [
        {
            "event": "community_summary_build_started",
            "mode": normalized_mode,
            "model": model if normalized_mode == "llm" else "",
            "community_count": len(communities),
        }
    ]
    summary_records: list[dict[str, Any]] = []
    for community in communities:
        record, events = _summary_record(
            community=community,
            mode=normalized_mode,
            metadata_by_chunk=metadata_by_chunk,
            chunk_by_id=chunk_by_id,
            model_name=model,
        )
        summary_records.append(record)
        trace_events.extend(events)

    save_json(paths["summary_store"], summary_records)
    trace_events.append(
        {
            "event": "community_summary_build_completed",
            "mode": normalized_mode,
            "community_count": len(summary_records),
            "output": str(paths["summary_store"]),
        }
    )
    _write_trace(paths["trace"], trace_events)

    return {
        "paths": paths,
        "mode": normalized_mode,
        "model": model if normalized_mode == "llm" else "",
        "community_count": len(summary_records),
        "summary_store": summary_records,
        "trace_events": trace_events,
    }
