from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from ..common.logging_utils import get_logger
from ..common.tokenizer import entity_keys as _entity_keys, normalize_text

_log = get_logger(__name__)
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
from ..common.llm_service import openai_client, openai_chat_model, expand_query


PREVIEW_LIMIT = 500
DEFAULT_COMMUNITY_TOP_K = 3
LOCAL_DENSE_SUPPLEMENT_FACTOR = 4
GLOBAL_REPRESENTATIVE_CHUNK_LIMIT = 4
GLOBAL_REPRESENTATIVE_CHUNK_WEIGHT = 0.6

# GraphRAG Paper Global Search: tầng phân cấp Leiden dùng để map-reduce. Câu hỏi
# global khảo sát TOÀN BỘ community ở tầng này (KHÔNG pre-filter cosine). Level 1
# là tầng tổng hợp rộng (cụm nhiều entity), tránh tầng 0 toàn singleton vô nghĩa.
GLOBAL_MAP_LEVEL = 1
# Số summary gom vào 1 LLM call ở map phase (giảm số call thay vì 1 call/community).
GLOBAL_MAP_BATCH_SIZE = 50


def artifact_paths(storage_dir: str | Path | None = None) -> dict[str, Path]:
    root = storage_root(storage_dir)
    return {
        "storage_dir": root,
        "chunk_store": store_path("chunks", root),
        "embedding_index": store_path("embedding_index", root),
        "entity_index": store_path("entities", root),
        "graph_store": store_path("graph", root),
        "metadata_store": store_path("metadata", root),
        "community_store": store_path("communities", root),
        "community_summary_store": store_path("community_summaries", root),
        "community_embeddings": store_path("community_embeddings", root),
        "community_embedding_index": store_path("community_embedding_index", root),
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

    # Nối trường level (tầng phân cấp Leiden) từ community_store vào summary, vì
    # community_summary_store không lưu level. Cần level để Global Search map đúng tầng.
    level_by_id = {
        str(c.get("community_id")): int(c.get("level", 0))
        for c in _load_list(paths["community_store"])
        if c.get("community_id") is not None
    }
    for community in communities:
        community["level"] = level_by_id.get(str(community.get("community_id")), 0)

    # Nạp pre-computed community embeddings nếu có
    comm_embeddings_path = paths.get("community_embeddings")
    comm_embedding_index_path = paths.get("community_embedding_index")
    community_embeddings = None
    community_embedding_index = []
    if comm_embeddings_path and comm_embedding_index_path and comm_embeddings_path.exists() and comm_embedding_index_path.exists():
        try:
            community_embeddings = np.load(str(comm_embeddings_path))
            community_embedding_index = load_json(comm_embedding_index_path, default=[]) or []
        except Exception as e:
            _log.warning("Không thể nạp community embeddings: %s", e)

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
        "storage_dir": storage_dir,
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
        "community_embeddings": community_embeddings,
        "community_embedding_index": community_embedding_index,
    }


def _detect_query_entities(query: str, context: dict[str, Any]) -> list[dict[str, str]]:
    normalized_query = normalize_text(query)
    detected: dict[str, dict[str, str]] = {}
    storage_dir = context.get("storage_dir")

    for name in extract_entities(query, storage_dir=storage_dir):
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
    context: dict[str, Any],
) -> tuple[list[dict[str, Any]], str]:
    communities = context.get("communities", [])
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

    import os
    scoring_method = os.getenv("GRAPH_COMMUNITY_SCORING", "embedding").lower().strip()
    comm_embeds = context.get("community_embeddings")
    comm_index = context.get("community_embedding_index")

    if scoring_method == "tfidf":
        print("      [Trace GraphRAG] GRAPH_COMMUNITY_SCORING=tfidf được thiết lập. Sử dụng TF-IDF...", flush=True)
        scores = _fallback_tfidf_scores(query, texts)
        method = "tfidf"
    elif scoring_method == "embedding" and comm_embeds is not None and comm_index:
        try:
            backend = resolve_embedding_backend()
            model_name = resolve_embedding_model_name(backend)
            print(f"      [Trace GraphRAG] GRAPH_COMMUNITY_SCORING=embedding. Sử dụng vector index cộng đồng đã nhúng sẵn ({backend}:{model_name})...", flush=True)
            
            # Chỉ nhúng duy nhất truy vấn
            query_embedding = encode_texts([query], backend=backend, model_name=model_name)[0]
            query_vector = np.asarray(query_embedding, dtype=np.float32)
            matrix = np.asarray(comm_embeds, dtype=np.float32)
            
            raw_scores = cosine_similarity(query_vector.reshape(1, -1), matrix).ravel().tolist()
            id_to_score = {str(item.get("community_id")): float(score) for item, score in zip(comm_index, raw_scores)}
            scores = [id_to_score.get(str(c.get("community_id")), 0.0) for c in communities]
            method = f"pre-embedded:{backend}:{model_name}"
        except Exception as exc:
            print(f"      [Trace GraphRAG] Lỗi khi so khớp vector sẵn ({exc}). Fallback về TF-IDF...", flush=True)
            scores = _fallback_tfidf_scores(query, texts)
            method = "tfidf"
    else:
        try:
            backend = resolve_embedding_backend()
            model_name = resolve_embedding_model_name(backend)
            print(f"      [Warning] Chưa nhúng sẵn. Đang nhúng nóng {len(texts)} tóm tắt cộng đồng...", flush=True)
            vectors = encode_texts([query, *texts], backend=backend, model_name=model_name)
            query_vector = np.asarray(vectors[0], dtype=np.float32)
            matrix = np.asarray(vectors[1:], dtype=np.float32)
            scores = cosine_similarity(query_vector.reshape(1, -1), matrix).ravel().tolist()
            method = f"embedding_runtime:{backend}:{model_name}"
        except Exception as exc:
            print(f"      [Trace GraphRAG] Lỗi khi nhúng nóng ({exc}). Fallback về TF-IDF...", flush=True)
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
    scored_communities, method = _score_communities(query, context)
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
        "Bạn là bộ phân tích GraphRAG bị ràng buộc theo tài liệu. Chỉ dùng Tóm tắt Cộng đồng dưới đây; "
        "không dùng kiến thức huấn luyện, kiến thức ngoài, hoặc suy đoán. Nếu tóm tắt không chứa bằng chứng trực tiếp, hãy nói không đủ dữ kiện.\n\n"
        f"[Tóm tắt Cộng đồng]\n"
        f"Cộng đồng: {label} (ID: {community_id})\n"
        f"Tóm tắt: {summary}\n"
        f"Các thực thể chính: {', '.join(key_entities)}\n"
        f"Chủ đề chính: {', '.join(key_topics)}\n\n"
        f"[Câu hỏi]\n"
        f"{query}\n\n"
        "Hãy viết một báo cáo phân tích cục bộ ngắn gọn (3-5 câu) bằng tiếng Việt chỉ dựa trên thông tin của cộng đồng này. "
        "Mỗi kết luận phải bám vào nội dung có trong tóm tắt cộng đồng.\n"
        "Đồng thời, đánh giá mức độ liên quan và hữu ích của thông tin trong cộng đồng này đối với câu hỏi trên thang điểm từ 0 đến 10. "
        "Cho 0 nếu cộng đồng không chứa bằng chứng trực tiếp cho câu hỏi.\n\n"
        "Bạn PHẢI trả về kết quả ở định dạng JSON chính xác như sau:\n"
        "{\n"
        '  "answer": "Nội dung câu trả lời cục bộ bằng tiếng Việt...",\n'
        '  "score": 8,\n'
        '  "reasons": "Lý do ngắn gọn cho điểm số..."\n'
        "}\n"
        "Chú ý: Chỉ trả về chuỗi JSON thô, không kèm markdown block hay văn bản khác."
    )

    print(f"      [Trace GraphRAG Global] Đang gửi yêu cầu LLM phân tích cộng đồng {community_id} ({label})...", flush=True)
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


def _generate_community_map_answers_batch(query: str, communities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Map phase theo lô: gom nhiều tóm tắt cộng đồng vào 1 LLM call.

    Đây là cách paper GraphRAG kiểm soát chi phí khi khảo sát TOÀN BỘ community ở
    một tầng: thay vì 1 call/community, nhồi nhiều summary vào 1 call rồi yêu cầu
    LLM chấm điểm + trả answer cho từng community. Trả về list report cùng schema
    với _generate_community_map_answer.
    """
    def _fallback(community: dict[str, Any]) -> dict[str, Any]:
        cid = str(community.get("community_id") or "")
        ents = community.get("key_entities", []) or []
        return {
            "community_id": cid,
            "label": str(community.get("label") or "Untitled Community"),
            "answer": f"Cộng đồng {cid} liên quan đến các thực thể: {', '.join(ents[:5])}. Tóm tắt: {str(community.get('summary') or '')[:300]}...",
            "score": 5,
            "reasons": "Fallback due to API error or missing key.",
            "key_entities": ents,
            "key_topics": community.get("key_topics", []) or community.get("key_keywords", []) or [],
        }

    client = openai_client()
    model = openai_chat_model()
    if client is None or not communities:
        return [_fallback(c) for c in communities]

    blocks = []
    for idx, community in enumerate(communities):
        cid = str(community.get("community_id") or "")
        label = str(community.get("label") or "Untitled Community")
        summary = str(community.get("summary") or "")
        key_entities = community.get("key_entities", []) or []
        key_topics = community.get("key_topics", []) or community.get("key_keywords", []) or []
        blocks.append(
            f"### Cộng đồng #{idx} (ID: {cid})\n"
            f"Nhãn: {label}\n"
            f"Tóm tắt: {summary}\n"
            f"Thực thể chính: {', '.join(key_entities)}\n"
            f"Chủ đề chính: {', '.join(key_topics)}"
        )

    prompt = (
        "Bạn là bộ phân tích GraphRAG bị ràng buộc theo tài liệu. Với MỖI cộng đồng dưới đây, "
        "chỉ dùng tóm tắt của chính cộng đồng đó; không dùng kiến thức ngoài hay suy đoán. "
        "Nếu tóm tắt không chứa bằng chứng trực tiếp cho câu hỏi, cho điểm 0.\n\n"
        f"[Câu hỏi]\n{query}\n\n"
        f"[Danh sách cộng đồng]\n" + "\n\n".join(blocks) + "\n\n"
        "Với mỗi cộng đồng, viết báo cáo phân tích ngắn gọn (2-4 câu, tiếng Việt) chỉ dựa trên "
        "tóm tắt của nó, và chấm mức độ liên quan tới câu hỏi từ 0 đến 10.\n\n"
        "Trả về DUY NHẤT một mảng JSON, mỗi phần tử ứng với một cộng đồng theo index:\n"
        '[{"index": 0, "answer": "...", "score": 8, "reasons": "..."}, ...]\n'
        "Chú ý: Chỉ trả về chuỗi JSON thô, không kèm markdown block hay văn bản khác."
    )

    print(f"      [Trace GraphRAG Global] Map lô {len(communities)} cộng đồng trong 1 LLM call...", flush=True)
    try:
        response = client.responses.create(
            model=model,
            instructions="You parse context and return exact JSON array as requested.",
            input=prompt,
            max_output_tokens=4000,
            temperature=0,
        )
        output_text = str(getattr(response, "output_text", "") or "").strip()
        if output_text.startswith("```json"):
            output_text = output_text[7:]
        elif output_text.startswith("```"):
            output_text = output_text[3:]
        if output_text.endswith("```"):
            output_text = output_text[:-3]
        output_text = output_text.strip()

        parsed = json.loads(output_text)
        by_index = {int(item.get("index")): item for item in parsed if isinstance(item, dict) and item.get("index") is not None}

        reports = []
        for idx, community in enumerate(communities):
            item = by_index.get(idx)
            if not item:
                reports.append(_fallback(community))
                continue
            reports.append({
                "community_id": str(community.get("community_id") or ""),
                "label": str(community.get("label") or "Untitled Community"),
                "answer": str(item.get("answer") or "").strip() or _fallback(community)["answer"],
                "score": int(item.get("score") if item.get("score") is not None else 5),
                "reasons": str(item.get("reasons") or "").strip(),
                "key_entities": community.get("key_entities", []) or [],
                "key_topics": community.get("key_topics", []) or community.get("key_keywords", []) or [],
            })
        return reports
    except Exception as exc:
        print(f"      [Trace GraphRAG Global] Lỗi map lô ({exc}). Fallback từng cộng đồng.", flush=True)
        return [_fallback(c) for c in communities]


def _run_global_map_reduce(
    query: str,
    communities: list[dict[str, Any]],
    workers: int = 4,
) -> list[dict[str, Any]]:
    """Map-reduce thuần trên TẤT CẢ community được truyền vào (đã lọc theo tầng).

    Map: chia lô GLOBAL_MAP_BATCH_SIZE, mỗi lô 1 LLM call, chạy song song.
    Reduce: gộp report, lọc score>0, sort giảm dần.
    """
    if not communities:
        return []

    batches = [
        communities[i : i + GLOBAL_MAP_BATCH_SIZE]
        for i in range(0, len(communities), GLOBAL_MAP_BATCH_SIZE)
    ]

    all_reports: list[dict[str, Any]] = []
    max_workers = min(max(1, workers), len(batches))
    if max_workers == 1:
        for batch in batches:
            all_reports.extend(_generate_community_map_answers_batch(query, batch))
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(_generate_community_map_answers_batch, query, batch): batch for batch in batches}
            for future in as_completed(futures):
                all_reports.extend(future.result())

    relevant = [r for r in all_reports if float(r.get("score", 0) or 0) > 0]
    if not relevant:
        relevant = all_reports
    relevant.sort(key=lambda r: float(r.get("score", 0) or 0), reverse=True)
    return relevant


def retrieve_graphrag_paper(
    query: str,
    rag_type: str = "GraphRAG Paper",
    mode: str = "global",
    top_k: int = 5,
    storage_dir: str | Path | None = None,
    community_top_k: int = DEFAULT_COMMUNITY_TOP_K,
) -> dict[str, Any]:
    """GraphRAG paper-first: bám sát Microsoft GraphRAG paper.

    Paper Global Search (map-reduce thuần, KHÔNG pre-filter cosine):
      - Lấy TOÀN BỘ community ở một tầng phân cấp Leiden (GLOBAL_MAP_LEVEL)
      - Map phase: gom lô community summary, LLM chấm điểm + sinh answer mỗi community
      - Reduce phase: lọc score>0, sort giảm dần, lấy top_k làm context
      - KHÔNG thêm raw chunks

    Paper Local Search:
      - Detect query entities
      - Entity neighborhood: direct entity chunks + relation evidence + 1-hop neighbor chunks
      - KHÔNG dùng dense supplement / dense rerank
    """
    resolved_mode = mode.lower().strip()
    if resolved_mode not in {"local", "global"}:
        raise ValueError("GraphRAG Paper mode must be one of: local, global")

    original_query = query
    query = expand_query(query)

    context = _build_context(storage_dir)
    detected_entities = _detect_query_entities(query, context)
    candidate_map: dict[str, dict[str, Any]] = {}
    expanded_entities: list[dict[str, str]] = []
    selected_communities: list[dict[str, Any]] = []
    dense_metadata: dict[str, str] = {}
    community_scoring_method = ""

    if resolved_mode == "global":
        # === PAPER GLOBAL SEARCH: community map-reduce THUẦN ===
        # Khảo sát TOÀN BỘ community ở một tầng phân cấp (mặc định level 1), KHÔNG
        # pre-filter cosine — đúng tinh thần global search của paper GraphRAG. Map
        # phase gom lô nhiều summary/call để khống chế chi phí; reduce sort theo điểm.
        level_communities = [
            c for c in context["communities"]
            if int(c.get("level", 0)) == GLOBAL_MAP_LEVEL
        ]
        if not level_communities:
            # Fallback: nếu artifact không có tầng này, dùng toàn bộ community.
            level_communities = list(context["communities"])
            community_scoring_method = "map_reduce:all_levels"
        else:
            community_scoring_method = f"map_reduce:level_{GLOBAL_MAP_LEVEL}"

        selected_communities = level_communities
        relevant_reports = _run_global_map_reduce(query, level_communities, workers=5)

        # Reduce: chỉ giữ top_k báo cáo điểm cao nhất làm context cho generator.
        relevant_reports = relevant_reports[:top_k]

        # Chỉ trả community map chunks — KHÔNG thêm raw representative chunks
        selected_chunks = []
        for report in relevant_reports:
            score_normalized = round(report["score"] / 10.0, 6)
            community_id = str(report["community_id"])
            selected_chunks.append({
                "rank": len(selected_chunks) + 1,
                "chunk_id": f"{community_id}_map_report",
                "doc_id": community_id,
                "doc_title": f"Community Report {community_id} ({report['label']})",
                "section_title": "Map Phase Analysis",
                "text": report['answer'],
                "preview": shorten_text(report['answer'], PREVIEW_LIMIT),
                "score": score_normalized,
                "score_breakdown": {"community": score_normalized},
                "reasons": [{"source": "community_map", "delta": score_normalized, "reason": report['reasons']}],
                "matched_entities": report['key_entities'],
                "matched_methods": report['key_topics'],
                "community_ids": [community_id]
            })
        candidate_rows = selected_chunks

    else:
        # === PAPER LOCAL SEARCH: entity neighborhood + text units ===
        # Chỉ dùng graph neighborhood, KHÔNG dense supplement
        expanded_entities = _local_retrieval(detected_entities, context, candidate_map)

        selected_chunks, candidate_rows = _finalize_rows(candidate_map, context, top_k)

    context_text = "\n\n".join(
        f"[{row['chunk_id']}] {row.get('doc_title', '')} :: {row.get('section_title', '')}\n{row['text']}"
        for row in selected_chunks
    )

    trace_payload = {
        "query": query,
        "original_query": original_query,
        "rag_type": rag_type,
        "mode": resolved_mode,
        "detected_entities": detected_entities,
        "selected_communities": [
            {
                "community_id": community.get("community_id", ""),
                "label": community.get("label", ""),
                "level": community.get("level", 0),
                "score": community.get("score", 0.0),
            }
            for community in selected_communities
        ],
        "expanded_entities": expanded_entities,
        "candidate_chunks": [
            {
                "chunk_id": row["chunk_id"],
                "row": row.get("row", -1),
                "score": row["score"],
                "score_breakdown": row.get("score_breakdown", {}),
                "community_ids": row.get("community_ids", []),
            }
            for row in candidate_rows[:50]
        ],
        "selected_chunks": [
            {
                "rank": row.get("rank", 0),
                "chunk_id": row["chunk_id"],
                "row": row.get("row", -1),
                "doc_id": row.get("doc_id", ""),
                "section_title": row.get("section_title", ""),
                "score": row["score"],
                "score_breakdown": row.get("score_breakdown", {}),
            }
            for row in selected_chunks
        ],
        "score_breakdown": {row["chunk_id"]: row.get("score_breakdown", {}) for row in candidate_rows[:50]},
        "dense_backend": dense_metadata,
        "community_scoring_method": community_scoring_method,
    }
    append_jsonl(context["paths"]["retrieval_trace"], trace_payload)

    return {
        "rag_type": rag_type,
        "query": original_query,
        "mode": resolved_mode,
        "backend": "graphrag_paper_local" if resolved_mode == "local" else "graphrag_paper_global",
        "model_name": "",
        "detected_entities": detected_entities,
        "expanded_entities": expanded_entities,
        "selected_communities": trace_payload["selected_communities"],
        "retrieved_chunks": selected_chunks,
        "candidate_chunks": candidate_rows,
        "context": context_text,
        "trace": [trace_payload],
    }


def retrieve_graphrag_opt(
    query: str,
    rag_type: str = "GraphRAG Optimized",
    mode: str = "hybrid",
    top_k: int = 5,
    storage_dir: str | Path | None = None,
    community_top_k: int = DEFAULT_COMMUNITY_TOP_K,
) -> dict[str, Any]:
    return retrieve_artifact_rag(
        query=query,
        rag_type=rag_type,
        mode=mode,
        top_k=top_k,
        storage_dir=storage_dir,
        community_top_k=community_top_k,
    )


def retrieve_artifact_rag(
    query: str,
    rag_type: str = "GraphRAG Optimized",
    mode: str = "hybrid",
    top_k: int = 5,
    storage_dir: str | Path | None = None,
    community_top_k: int = DEFAULT_COMMUNITY_TOP_K,
) -> dict[str, Any]:
    resolved_mode = mode.lower().strip()
    if resolved_mode not in {"local", "global", "hybrid"}:
        raise ValueError("mode must be one of: local, global, hybrid")

    original_query = query
    query = expand_query(query)

    context = _build_context(storage_dir)
    detected_entities = _detect_query_entities(query, context)
    candidate_map: dict[str, dict[str, Any]] = {}
    expanded_entities: list[dict[str, str]] = []
    selected_communities: list[dict[str, Any]] = []
    dense_metadata: dict[str, str] = {}
    community_scoring_method = ""

    if resolved_mode == "global":
        # Global RAG Map-Reduce Implementation
        scored_communities, community_scoring_method = _score_communities(query, context)
        selected_communities = scored_communities[:community_top_k]

        intermediate_reports = []
        for community in selected_communities:
            report = _generate_community_map_answer(query, community)
            intermediate_reports.append(report)

        # REDUCE PHASE: xếp hạng các báo cáo cộng đồng theo điểm liên quan (do LLM
        # chấm 0-10 ở map phase), loại bỏ báo cáo không liên quan (score <= 0), rồi
        # rank lại. Đây là bước reduce đúng tinh thần GraphRAG (tổng hợp + xếp hạng)
        # thay vì xếp chồng theo thứ tự cộng đồng gốc.
        relevant_reports = [r for r in intermediate_reports if float(r.get("score", 0) or 0) > 0]
        if not relevant_reports:
            relevant_reports = intermediate_reports  # fallback: giữ tất cả nếu mọi báo cáo đều 0 điểm
        relevant_reports.sort(key=lambda r: float(r.get("score", 0) or 0), reverse=True)

        selected_chunks = []
        seen_global_chunk_ids: set[str] = set()
        for rank, report in enumerate(relevant_reports, start=1):
            score_normalized = round(report["score"] / 10.0, 6)
            community_id = str(report["community_id"])
            selected_chunks.append({
                "rank": len(selected_chunks) + 1,
                "chunk_id": f"{community_id}_map_report",
                "doc_id": community_id,
                "doc_title": f"Báo cáo Cộng đồng {community_id} ({report['label']})",
                "section_title": "Map Phase Analysis",
                "text": report['answer'],
                "preview": shorten_text(report['answer'], PREVIEW_LIMIT),
                "score": score_normalized,
                "score_breakdown": {"community": score_normalized},
                "reasons": [{"source": "community_map", "delta": score_normalized, "reason": report['reasons']}],
                "matched_entities": report['key_entities'],
                "matched_methods": report['key_topics'],
                "community_ids": [community_id]
            })

            source_community = next(
                (community for community in selected_communities if str(community.get("community_id") or "") == community_id),
                {},
            )
            for raw_chunk_id in (source_community.get("representative_chunk_ids", []) or [])[:GLOBAL_REPRESENTATIVE_CHUNK_LIMIT]:
                raw_chunk_id = str(raw_chunk_id)
                if raw_chunk_id in seen_global_chunk_ids:
                    continue
                raw_chunk = context["chunk_by_id"].get(raw_chunk_id)
                if not raw_chunk:
                    continue
                seen_global_chunk_ids.add(raw_chunk_id)
                raw_score = round(score_normalized * GLOBAL_REPRESENTATIVE_CHUNK_WEIGHT, 6)
                selected_chunks.append({
                    "rank": len(selected_chunks) + 1,
                    "chunk_id": raw_chunk_id,
                    "row": context["row_by_chunk_id"].get(raw_chunk_id, -1),
                    "doc_id": raw_chunk.get("doc_id", ""),
                    "doc_title": _chunk_title(raw_chunk),
                    "section_title": raw_chunk.get("section_title", ""),
                    "text": raw_chunk.get("text", ""),
                    "preview": _chunk_preview(raw_chunk),
                    "score": raw_score,
                    "score_breakdown": {"community_raw": raw_score},
                    "reasons": [{"source": "community_raw", "delta": raw_score, "reason": f"raw representative chunk from community {community_id}"}],
                    "matched_entities": report["key_entities"],
                    "matched_methods": report["key_topics"],
                    "community_ids": [community_id],
                })

        # Bổ sung dense top-k raw chunks cho GraphRAG Optimized global để tăng context recall.
        dense_candidate_map: dict[str, dict[str, Any]] = {}
        dense_metadata = _add_dense_top_candidates(
            query=query,
            context=context,
            candidate_map=dense_candidate_map,
            storage_dir=storage_dir,
            limit=max(top_k, 1),
        )
        dense_rows, _ = _finalize_rows(dense_candidate_map, context, max(top_k, 1))
        for dense_row in dense_rows:
            dense_chunk_id = str(dense_row.get("chunk_id") or "")
            if not dense_chunk_id or dense_chunk_id in seen_global_chunk_ids:
                continue
            if any(str(row.get("chunk_id") or "") == dense_chunk_id for row in selected_chunks):
                continue
            dense_score = round(float(dense_row.get("score", 0.0) or 0.0) * 0.5, 6)
            dense_row["rank"] = len(selected_chunks) + 1
            dense_row["score"] = dense_score
            dense_row["score_breakdown"] = {"dense_global_raw": dense_score}
            dense_row["reasons"] = [
                {
                    "source": "dense_global_raw",
                    "delta": dense_score,
                    "reason": "dense top-k raw chunk for optimized global",
                }
            ]
            selected_chunks.append(dense_row)
            seen_global_chunk_ids.add(dense_chunk_id)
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
        elif resolved_mode == "local":
            dense_metadata = _add_dense_top_candidates(
                query=query,
                context=context,
                candidate_map=candidate_map,
                storage_dir=storage_dir,
                limit=max(top_k * LOCAL_DENSE_SUPPLEMENT_FACTOR, 12),
            )
            if candidate_map:
                rerank_metadata = _apply_dense_rerank(query, candidate_map, storage_dir, context)
                dense_metadata = {**dense_metadata, "rerank": json.dumps(rerank_metadata, ensure_ascii=False)}
        elif candidate_map:
            dense_metadata = _apply_dense_rerank(query, candidate_map, storage_dir, context)

        if resolved_mode == "hybrid":
            selected_chunks, candidate_rows = _finalize_rows(candidate_map, context, top_k)
            # Resort theo hybrid score dense-dominant: cosine semantic (0-1) là tín hiệu chính,
            # graph/entity/community chỉ boost thứ cấp để không lấn át chunk dense cao như Naive.
            def _hybrid_score(row: dict[str, Any]) -> float:
                bd = row.get("score_breakdown") or {}
                graph_part = float(bd.get("entity", 0.0)) + float(bd.get("graph", 0.0)) + float(bd.get("community", 0.0))
                dense_part = float(bd.get("dense", 0.0))
                # Dense-backbone: cosine làm tín hiệu CHÍNH (×1.0), graph chỉ boost rất nhẹ (×0.05).
                # Graph topology cộng dồn có thể phình ~4 nhưng chỉ đóng góp 0.05×4=0.2 → gần như
                # không lấn át cosine (0-1). Chunk cosine cao (như Naive) luôn top; graph chỉ tie-break
                # khi cosine gần bằng. Đảm bảo GraphRAG Opt ít nhất = Naive (dense dominant).
                return dense_part * 1.0 + graph_part * 0.05

            # Mở rộng pool: lấy tất cả candidate_rows (không chỉ top_k) để resort rộng hơn.
            if candidate_rows:
                selected_chunks = sorted(candidate_rows, key=_hybrid_score, reverse=True)[:top_k]
                # Cập nhật score + rank cho trace.
                for rank, row in enumerate(selected_chunks, start=1):
                    row["rank"] = rank
                    row["score"] = round(_hybrid_score(row), 6)
                    row["score_breakdown"] = {**(row.get("score_breakdown") or {}), "hybrid_rescore": round(_hybrid_score(row), 6)}
        else:
            selected_chunks, candidate_rows = _finalize_rows(candidate_map, context, top_k)

    context_text = "\n\n".join(
        f"[{row['chunk_id']}] {row['doc_title']} :: {row['section_title']}\n{row['text']}"
        for row in selected_chunks
    )

    trace_payload = {
        "query": query,
        "original_query": original_query,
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
        "query": original_query,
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
