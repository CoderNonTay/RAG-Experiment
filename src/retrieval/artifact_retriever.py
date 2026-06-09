from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from ..common.tokenizer import normalize_text
from ..common.storage_paths import store_path, storage_root, trace_path
from ..common.utils import append_jsonl, load_json, project_root, shorten_text
from ..embedding.embedding_model import (
    encode_texts,
    ensure_embedding_storage,
    resolve_embedding_backend,
    resolve_embedding_model_name,
)
from ..metadata_enrichment.entity_extractor import extract_entities
from ..common.vectorizer import build_tfidf_matrix, score_query
from ..common.openai_service import openai_client, openai_chat_model


PREVIEW_LIMIT = 500
DEFAULT_COMMUNITY_TOP_K = 3


def artifact_paths(storage_dir: str | Path | None = None) -> dict[str, Path]:
    root = storage_root(storage_dir)
    return {
        "storage_dir": root,
        "chunk_store": store_path("chunks", root),
        "embedding_index": store_path("embedding_index", root),
        "entity_index": store_path("entities", root),
        "graph_store": store_path("graph", root),
        "metadata_store": store_path("metadata", root),
        "community_summary_store": store_path("community_summaries", root),
        "retrieval_trace": trace_path("retrieval_trace.jsonl", root),
    }


def _load_list(path: Path) -> list[dict[str, Any]]:
    rows = load_json(path, default=[]) or []
    return rows if isinstance(rows, list) else []


def _load_graph(path: Path) -> dict[str, list[dict[str, Any]]]:
    graph = load_json(path, default={}) or {}
    if not isinstance(graph, dict):
        return {"nodes": [], "edges": []}
    nodes = graph.get("nodes", [])
    edges = graph.get("edges", [])
    return {
        "nodes": nodes if isinstance(nodes, list) else [],
        "edges": edges if isinstance(edges, list) else [],
    }


def _entity_keys(name: Any) -> tuple[str, ...]:
    cleaned = str(name or "").strip()
    normalized = normalize_text(cleaned) or cleaned.casefold()
    compact = normalized.replace(" ", "")
    return tuple(dict.fromkeys(key for key in (normalized, compact) if key))


def _plain_normalize(text: str) -> str:
    lowered = normalize_text(text.lower())
    return lowered.replace("light rag", "lightrag").replace("graph rag", "graphrag")


def _query_contains_entity(query: str, normalized_query: str, entity_name: str) -> bool:
    keys = _entity_keys(entity_name)
    padded_query = f" {normalized_query} "
    plain_query = f" {_plain_normalize(query)} "
    compact_query = normalized_query.replace(" ", "")
    for key in keys:
        if " " in key and f" {key} " in padded_query:
            return True
        if len(key) <= 4:
            if f" {key} " in plain_query:
                return True
            continue
        if len(key) >= 3 and key in compact_query:
            return True
    return False


def _prune_nested_short_entities(query: str, detected: dict[str, dict[str, str]]) -> dict[str, dict[str, str]]:
    plain_query = f" {_plain_normalize(query)} "
    compact_names = {entity_id: normalize_text(row["name"]).replace(" ", "") for entity_id, row in detected.items()}
    long_names = [name for name in compact_names.values() if len(name) > 4]
    pruned: dict[str, dict[str, str]] = {}

    for entity_id, row in detected.items():
        keys = _entity_keys(row["name"])
        is_short = all(len(key.replace(" ", "")) <= 4 for key in keys)
        if not is_short:
            pruned[entity_id] = row
            continue

        explicit_match = any(f" {key} " in plain_query for key in keys if len(key) <= 4)
        nested_in_longer_entity = any(
            key.replace(" ", "") and key.replace(" ", "") in long_name and key.replace(" ", "") != long_name
            for key in keys
            for long_name in long_names
        )
        if explicit_match or not nested_in_longer_entity:
            pruned[entity_id] = row

    return pruned


def _chunk_title(chunk: dict[str, Any]) -> str:
    return str(chunk.get("doc_title") or chunk.get("title") or chunk.get("doc_id") or "")


def _chunk_preview(chunk: dict[str, Any]) -> str:
    return shorten_text(str(chunk.get("text") or ""), PREVIEW_LIMIT)


def _build_context(storage_dir: str | Path | None) -> dict[str, Any]:
    paths = artifact_paths(storage_dir)
    chunks = _load_list(paths["chunk_store"])
    embedding_index = _load_list(paths["embedding_index"])
    entity_records = _load_list(paths["entity_index"])
    graph = _load_graph(paths["graph_store"])
    communities = _load_list(paths["community_summary_store"])

    chunk_by_id = {
        str(chunk.get("chunk_id") or "").strip(): chunk
        for chunk in chunks
        if str(chunk.get("chunk_id") or "").strip()
    }
    row_by_chunk_id = {
        str(record.get("chunk_id") or "").strip(): int(record.get("row", -1))
        for record in embedding_index
        if str(record.get("chunk_id") or "").strip()
    }
    entity_by_id: dict[str, dict[str, Any]] = {}
    entity_alias_to_ids: dict[str, list[str]] = defaultdict(list)
    for entity in entity_records:
        entity_id = str(entity.get("entity_id") or entity.get("id") or "").strip()
        name = str(entity.get("name") or entity.get("label") or "").strip()
        if not entity_id or not name:
            continue
        entity_by_id[entity_id] = entity
        for key in _entity_keys(name):
            if entity_id not in entity_alias_to_ids[key]:
                entity_alias_to_ids[key].append(entity_id)

    node_by_id: dict[str, dict[str, Any]] = {}
    for node in graph["nodes"]:
        node_id = str(node.get("id") or "").strip()
        label = str(node.get("label") or "").strip()
        if not node_id:
            continue
        node_by_id[node_id] = node
        if label and node_id not in entity_by_id:
            entity_by_id[node_id] = {"entity_id": node_id, "name": label, "chunk_ids": []}
        if label:
            for key in _entity_keys(label):
                if node_id not in entity_alias_to_ids[key]:
                    entity_alias_to_ids[key].append(node_id)

    adjacency: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for edge in graph["edges"]:
        if edge.get("edge_type") != "llm_extracted":
            continue
        source_id = str(edge.get("source_id") or "").strip()
        target_id = str(edge.get("target_id") or "").strip()
        if not source_id or not target_id:
            continue
        adjacency[source_id].append(edge)
        reverse = dict(edge)
        reverse["source_id"], reverse["target_id"] = target_id, source_id
        reverse["source"], reverse["target"] = edge.get("target", ""), edge.get("source", "")
        adjacency[target_id].append(reverse)

    return {
        "paths": paths,
        "chunks": chunks,
        "chunk_by_id": chunk_by_id,
        "row_by_chunk_id": row_by_chunk_id,
        "entity_records": entity_records,
        "entity_by_id": entity_by_id,
        "entity_alias_to_ids": entity_alias_to_ids,
        "node_by_id": node_by_id,
        "edges": graph["edges"],
        "adjacency": adjacency,
        "communities": communities,
    }


def _detect_query_entities(query: str, context: dict[str, Any]) -> list[dict[str, str]]:
    normalized_query = normalize_text(query)
    detected: dict[str, dict[str, str]] = {}

    for name in extract_entities(query):
        for key in _entity_keys(name):
            for entity_id in context["entity_alias_to_ids"].get(key, []):
                entity = context["entity_by_id"].get(entity_id, {})
                label = str(entity.get("name") or entity.get("label") or name)
                detected[entity_id] = {"entity_id": entity_id, "name": label}

    for entity in context["entity_records"]:
        name = str(entity.get("name") or entity.get("label") or "").strip()
        entity_id = str(entity.get("entity_id") or entity.get("id") or "").strip()
        if entity_id and name and _query_contains_entity(query, normalized_query, name):
            detected[entity_id] = {"entity_id": entity_id, "name": name}

    for node in context["node_by_id"].values():
        label = str(node.get("label") or "").strip()
        node_id = str(node.get("id") or "").strip()
        if node_id and label and _query_contains_entity(query, normalized_query, label):
            detected[node_id] = {"entity_id": node_id, "name": label}

    detected = _prune_nested_short_entities(query, detected)
    rows = list(detected.values())
    rows.sort(key=lambda row: (-len(row["name"]), row["name"].casefold()))
    return rows


def _empty_candidate(chunk_id: str) -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "breakdown": {"dense": 0.0, "entity": 0.0, "graph": 0.0, "community": 0.0},
        "reasons": [],
        "entities": set(),
        "communities": set(),
    }


def _add_candidate_score(
    candidate_map: dict[str, dict[str, Any]],
    chunk_id: str,
    channel: str,
    score: float,
    reason: str,
    entity: str | None = None,
    community_id: str | None = None,
) -> None:
    if not chunk_id:
        return
    entry = candidate_map.setdefault(chunk_id, _empty_candidate(chunk_id))
    entry["breakdown"][channel] += float(score)
    entry["reasons"].append({"source": channel, "delta": round(float(score), 6), "reason": reason})
    if entity:
        entry["entities"].add(entity)
    if community_id:
        entry["communities"].add(community_id)


def _dense_scores_for_chunks(
    query: str,
    chunk_ids: list[str],
    storage_dir: str | Path | None,
) -> tuple[dict[str, float], dict[str, str]]:
    if not chunk_ids:
        return {}, {}
    storage = ensure_embedding_storage(storage_dir)
    matrix = storage["embedding_matrix"]
    index = storage["embedding_index"]
    backend = str(storage.get("backend") or resolve_embedding_backend())
    model_name = str(storage.get("model_name") or resolve_embedding_model_name(backend))

    query_embedding = encode_texts([query], backend=backend, model_name=model_name)[0]
    query_vector = np.asarray(query_embedding, dtype=np.float32)
    scores = cosine_similarity(query_vector.reshape(1, -1), matrix).ravel().tolist()
    row_by_chunk_id = {str(record.get("chunk_id")): int(record.get("row", -1)) for record in index}

    selected: dict[str, float] = {}
    for chunk_id in chunk_ids:
        row = row_by_chunk_id.get(chunk_id, -1)
        if row >= 0:
            selected[chunk_id] = float(scores[row])
    return selected, {"backend": backend, "model_name": model_name}


def _fallback_tfidf_scores(query: str, texts: list[str]) -> list[float]:
    if not texts:
        return []
    vectorizer, matrix = build_tfidf_matrix(texts)
    return [float(score) for score in score_query(vectorizer, matrix, query)]


def _fallback_scores_for_chunks(
    query: str,
    chunk_ids: list[str],
    context: dict[str, Any],
) -> dict[str, float]:
    available_chunk_ids = [chunk_id for chunk_id in chunk_ids if chunk_id in context["chunk_by_id"]]
    texts = [str(context["chunk_by_id"][chunk_id].get("text") or "") for chunk_id in available_chunk_ids]
    return dict(zip(available_chunk_ids, _fallback_tfidf_scores(query, texts)))


def _score_communities(
    query: str,
    communities: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str]:
    if not communities:
        return [], "none"
    texts = [
        " ".join(
            [
                str(community.get("label") or ""),
                str(community.get("summary") or ""),
                " ".join(community.get("key_entities", []) or []),
                " ".join(community.get("key_topics", []) or []),
            ]
        )
        for community in communities
    ]

    try:
        backend = resolve_embedding_backend()
        model_name = resolve_embedding_model_name(backend)
        vectors = encode_texts([query, *texts], backend=backend, model_name=model_name)
        query_vector = np.asarray(vectors[0], dtype=np.float32)
        matrix = np.asarray(vectors[1:], dtype=np.float32)
        scores = cosine_similarity(query_vector.reshape(1, -1), matrix).ravel().tolist()
        method = f"embedding:{backend}:{model_name}"
    except Exception:
        scores = _fallback_tfidf_scores(query, texts)
        method = "tfidf"

    rows: list[dict[str, Any]] = []
    for community, score in zip(communities, scores):
        row = dict(community)
        row["score"] = round(float(score), 6)
        rows.append(row)
    rows.sort(key=lambda row: float(row.get("score", 0.0)), reverse=True)
    return rows, method


def _add_dense_top_candidates(
    query: str,
    context: dict[str, Any],
    candidate_map: dict[str, dict[str, Any]],
    storage_dir: str | Path | None,
    limit: int,
) -> dict[str, str]:
    chunk_ids = [str(chunk.get("chunk_id")) for chunk in context["chunks"] if chunk.get("chunk_id")]
    try:
        dense_scores, metadata = _dense_scores_for_chunks(query, chunk_ids, storage_dir)
        reason = "dense chunk retrieval"
    except Exception as exc:
        dense_scores = _fallback_scores_for_chunks(query, chunk_ids, context)
        metadata = {"backend": "tfidf_fallback", "model_name": "", "error": str(exc)}
        reason = "tfidf fallback chunk retrieval"
    for chunk_id, score in sorted(dense_scores.items(), key=lambda item: item[1], reverse=True)[:limit]:
        _add_candidate_score(candidate_map, chunk_id, "dense", score, reason)
    return metadata


def _apply_dense_rerank(
    query: str,
    candidate_map: dict[str, dict[str, Any]],
    storage_dir: str | Path | None,
    context: dict[str, Any],
) -> dict[str, str]:
    chunk_ids = list(candidate_map.keys())
    try:
        dense_scores, metadata = _dense_scores_for_chunks(query, chunk_ids, storage_dir)
        reason = "dense rerank over candidates"
    except Exception as exc:
        dense_scores = _fallback_scores_for_chunks(query, chunk_ids, context)
        metadata = {"backend": "tfidf_fallback", "model_name": "", "error": str(exc)}
        reason = "tfidf fallback rerank over candidates"
    for chunk_id, score in dense_scores.items():
        _add_candidate_score(candidate_map, chunk_id, "dense", score, reason)
    return metadata


def _local_retrieval(
    detected_entities: list[dict[str, str]],
    context: dict[str, Any],
    candidate_map: dict[str, dict[str, Any]],
) -> list[dict[str, str]]:
    expanded_entities: dict[str, dict[str, str]] = {}
    entity_by_id = context["entity_by_id"]

    for detected in detected_entities:
        entity_id = detected["entity_id"]
        entity_name = detected["name"]
        entity = entity_by_id.get(entity_id, {})
        for chunk_id in entity.get("chunk_ids", []) or []:
            _add_candidate_score(
                candidate_map,
                str(chunk_id),
                "entity",
                0.45,
                f"direct entity match: {entity_name}",
                entity=entity_name,
            )

        for edge in context["adjacency"].get(entity_id, []):
            neighbor_id = str(edge.get("target_id") or "")
            neighbor = entity_by_id.get(neighbor_id) or context["node_by_id"].get(neighbor_id, {})
            neighbor_name = str(neighbor.get("name") or neighbor.get("label") or edge.get("target") or neighbor_id)
            if neighbor_id:
                expanded_entities[neighbor_id] = {"entity_id": neighbor_id, "name": neighbor_name}
            for chunk_id in edge.get("chunk_ids", []) or []:
                _add_candidate_score(
                    candidate_map,
                    str(chunk_id),
                    "graph",
                    0.3,
                    f"relation evidence: {edge.get('source')} {edge.get('relation')} {edge.get('target')}",
                    entity=entity_name,
                )
            if edge.get("chunk_id"):
                _add_candidate_score(
                    candidate_map,
                    str(edge["chunk_id"]),
                    "graph",
                    0.3,
                    f"relation evidence: {edge.get('source')} {edge.get('relation')} {edge.get('target')}",
                    entity=entity_name,
                )
            for chunk_id in neighbor.get("chunk_ids", []) or []:
                _add_candidate_score(
                    candidate_map,
                    str(chunk_id),
                    "graph",
                    0.15,
                    f"neighbor expansion from {entity_name} to {neighbor_name}",
                    entity=neighbor_name,
                )

    return sorted(expanded_entities.values(), key=lambda row: row["name"].casefold())


def _global_retrieval(
    query: str,
    context: dict[str, Any],
    candidate_map: dict[str, dict[str, Any]],
    community_top_k: int,
) -> tuple[list[dict[str, Any]], str]:
    scored_communities, method = _score_communities(query, context["communities"])
    selected = scored_communities[:community_top_k]
    for community in selected:
        community_id = str(community.get("community_id") or "")
        score = float(community.get("score", 0.0) or 0.0)
        for chunk_id in community.get("representative_chunk_ids", []) or []:
            _add_candidate_score(
                candidate_map,
                str(chunk_id),
                "community",
                score,
                f"representative chunk from community {community_id}",
                community_id=community_id,
            )
    return selected, method


def _finalize_rows(
    candidate_map: dict[str, dict[str, Any]],
    context: dict[str, Any],
    top_k: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    for chunk_id, entry in candidate_map.items():
        chunk = context["chunk_by_id"].get(chunk_id)
        if not chunk:
            continue
        breakdown = {key: round(float(value), 6) for key, value in entry["breakdown"].items()}
        final_score = round(sum(breakdown.values()), 6)
        rows.append(
            {
                "chunk_id": chunk_id,
                "row": context["row_by_chunk_id"].get(chunk_id, -1),
                "doc_id": chunk.get("doc_id", ""),
                "doc_title": _chunk_title(chunk),
                "section_title": chunk.get("section_title", ""),
                "text": chunk.get("text", ""),
                "preview": _chunk_preview(chunk),
                "score": final_score,
                "score_breakdown": breakdown,
                "reasons": entry["reasons"],
                "matched_entities": sorted(entry["entities"]),
                "community_ids": sorted(entry["communities"]),
            }
        )
    rows.sort(key=lambda row: row["score"], reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    return rows[:top_k], rows


def _generate_community_map_answer(query: str, community: dict[str, Any]) -> dict[str, Any]:
    community_id = str(community.get("community_id") or "")
    label = str(community.get("label") or "Untitled Community")
    summary = str(community.get("summary") or "")
    key_entities = community.get("key_entities", []) or []
    key_topics = community.get("key_topics", []) or community.get("key_keywords", []) or []

    client = openai_client()
    model = openai_chat_model()

    default_report = {
        "community_id": community_id,
        "label": label,
        "answer": f"Cộng đồng {community_id} liên quan đến các thực thể: {', '.join(key_entities[:5])}. Tóm tắt cộng đồng: {summary[:500]}...",
        "score": 5,
        "reasons": "Fallback due to API error or missing key.",
        "key_entities": key_entities,
        "key_topics": key_topics,
    }

    if client is None:
        return default_report

    prompt = (
        "Bạn là một chuyên gia phân tích tri thức. Hãy trả lời câu hỏi dựa trên Tóm tắt Cộng đồng (Community Summary) sau đây.\n\n"
        f"[Tóm tắt Cộng đồng]\n"
        f"Cộng đồng: {label} (ID: {community_id})\n"
        f"Tóm tắt: {summary}\n"
        f"Các thực thể chính: {', '.join(key_entities)}\n"
        f"Chủ đề chính: {', '.join(key_topics)}\n\n"
        f"[Câu hỏi]\n"
        f"{query}\n\n"
        "Hãy viết một báo cáo phân tích cục bộ ngắn gọn (3-5 câu) bằng tiếng Việt để trả lời câu hỏi dựa trên các thông tin của cộng đồng này.\n"
        "Đồng thời, đánh giá mức độ liên quan và hữu ích của thông tin trong cộng đồng này đối với câu hỏi trên thang điểm từ 0 đến 10.\n\n"
        "Bạn PHẢI trả về kết quả ở định dạng JSON chính xác như sau:\n"
        "{\n"
        '  "answer": "Nội dung câu trả lời cục bộ bằng tiếng Việt...",\n'
        '  "score": 8,\n'
        '  "reasons": "Lý do ngắn gọn cho điểm số..."\n'
        "}\n"
        "Chú ý: Chỉ trả về chuỗi JSON thô, không kèm markdown block hay văn bản khác."
    )

    try:
        response = client.responses.create(
            model=model,
            instructions="You parse context and return exact JSON as requested.",
            input=prompt,
            max_output_tokens=400,
            temperature=0,
        )
        output_text = str(getattr(response, "output_text", "") or "").strip()

        # Clean potential markdown formatting
        if output_text.startswith("```json"):
            output_text = output_text[7:]
        if output_text.endswith("```"):
            output_text = output_text[:-3]
        output_text = output_text.strip()

        data = json.loads(output_text)
        return {
            "community_id": community_id,
            "label": label,
            "answer": str(data.get("answer") or default_report["answer"]).strip(),
            "score": int(data.get("score") if data.get("score") is not None else 5),
            "reasons": str(data.get("reasons") or "").strip(),
            "key_entities": key_entities,
            "key_topics": key_topics,
        }
    except Exception as exc:
        default_report["reasons"] = f"Error generating report: {exc}"
        return default_report


def retrieve_artifact_rag(
    query: str,
    rag_type: str = "LightRAG-inspired",
    mode: str = "hybrid",
    top_k: int = 5,
    storage_dir: str | Path | None = None,
    community_top_k: int = DEFAULT_COMMUNITY_TOP_K,
) -> dict[str, Any]:
    resolved_mode = mode.lower().strip()
    if resolved_mode not in {"local", "global", "hybrid"}:
        raise ValueError("mode must be one of: local, global, hybrid")

    context = _build_context(storage_dir)
    detected_entities = _detect_query_entities(query, context)
    candidate_map: dict[str, dict[str, Any]] = {}
    expanded_entities: list[dict[str, str]] = []
    selected_communities: list[dict[str, Any]] = []
    dense_metadata: dict[str, str] = {}
    community_scoring_method = ""

    if resolved_mode == "global":
        # Global RAG Map-Reduce Implementation
        scored_communities, community_scoring_method = _score_communities(query, context["communities"])
        selected_communities = scored_communities[:community_top_k]

        intermediate_reports = []
        for community in selected_communities:
            report = _generate_community_map_answer(query, community)
            intermediate_reports.append(report)

        selected_chunks = []
        for rank, report in enumerate(intermediate_reports, start=1):
            score_normalized = round(report["score"] / 10.0, 6)
            selected_chunks.append({
                "rank": rank,
                "chunk_id": f"{report['community_id']}_map_report",
                "doc_id": report['community_id'],
                "doc_title": f"Báo cáo Cộng đồng {report['community_id']} ({report['label']})",
                "section_title": "Map Phase Analysis",
                "text": report['answer'],
                "preview": shorten_text(report['answer'], PREVIEW_LIMIT),
                "score": score_normalized,
                "score_breakdown": {"community": score_normalized},
                "reasons": [{"source": "community_map", "delta": score_normalized, "reason": report['reasons']}],
                "matched_entities": report['key_entities'],
                "matched_methods": report['key_topics'],
                "community_ids": [report['community_id']]
            })
        candidate_rows = selected_chunks
    else:
        if resolved_mode in {"local", "hybrid"}:
            expanded_entities = _local_retrieval(detected_entities, context, candidate_map)

        if resolved_mode == "hybrid":
            selected_communities, community_scoring_method = _global_retrieval(
                query=query,
                context=context,
                candidate_map=candidate_map,
                community_top_k=community_top_k,
            )
            dense_metadata = _add_dense_top_candidates(
                query=query,
                context=context,
                candidate_map=candidate_map,
                storage_dir=storage_dir,
                limit=max(top_k * 5, 20),
            )
        elif candidate_map:
            dense_metadata = _apply_dense_rerank(query, candidate_map, storage_dir, context)

        selected_chunks, candidate_rows = _finalize_rows(candidate_map, context, top_k)

    context_text = "\n\n".join(
        f"[{row['chunk_id']}] {row['doc_title']} :: {row['section_title']}\n{row['text']}"
        for row in selected_chunks
    )

    trace_payload = {
        "query": query,
        "rag_type": rag_type,
        "mode": resolved_mode,
        "detected_entities": detected_entities,
        "selected_communities": [
            {
                "community_id": community.get("community_id", ""),
                "label": community.get("label", ""),
                "score": community.get("score", 0.0),
                "representative_chunk_ids": community.get("representative_chunk_ids", []),
            }
            for community in selected_communities
        ],
        "expanded_entities": expanded_entities,
        "candidate_chunks": [
            {
                "chunk_id": row["chunk_id"],
                "row": row.get("row", -1),
                "score": row["score"],
                "score_breakdown": row["score_breakdown"],
                "community_ids": row.get("community_ids", []),
            }
            for row in candidate_rows[:50]
        ],
        "selected_chunks": [
            {
                "rank": row["rank"],
                "chunk_id": row["chunk_id"],
                "row": row.get("row", -1),
                "doc_id": row["doc_id"],
                "section_title": row["section_title"],
                "score": row["score"],
                "score_breakdown": row["score_breakdown"],
            }
            for row in selected_chunks
        ],
        "score_breakdown": {row["chunk_id"]: row["score_breakdown"] for row in candidate_rows[:50]},
        "dense_backend": dense_metadata,
        "community_scoring_method": community_scoring_method,
    }
    append_jsonl(context["paths"]["retrieval_trace"], trace_payload)

    return {
        "rag_type": rag_type,
        "query": query,
        "mode": resolved_mode,
        "backend": "artifact_hybrid" if resolved_mode != "global" else "artifact_global_mapreduce",
        "model_name": dense_metadata.get("model_name", ""),
        "detected_entities": detected_entities,
        "expanded_entities": expanded_entities,
        "selected_communities": trace_payload["selected_communities"],
        "retrieved_chunks": selected_chunks,
        "candidate_chunks": candidate_rows,
        "context": context_text,
        "trace": [trace_payload],
    }
