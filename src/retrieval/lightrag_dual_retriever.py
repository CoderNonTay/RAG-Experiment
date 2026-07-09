from __future__ import annotations

import json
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
from ..embedding.embedding_model import encode_texts, ensure_embedding_storage
from ..common.env import get_env
from ..common.llm_service import openai_client, openai_model, expand_query
from ..common.local_t5_client import get_t5_client

ENTITY_WEIGHT = 0.5
RELATION_WEIGHT = 0.45
PREVIEW_LIMIT = 500
EXPANSION_THRESHOLD = 0.55
MAX_EDGES_PER_ENTITY = 10

# Số evidence chunk tối đa được inject cho mỗi entity/relation (sau khi rank theo query).
EVIDENCE_TOP_N = 5
# Trọng số đóng góp của cosine chunk↔query vào score evidence (phần còn lại là entity/relation match score).
EVIDENCE_COSINE_WEIGHT = 0.5

# Các từ khóa gợi ý và bộ lọc giống bản cũ để dự phòng
QUERY_STOPWORDS = {"la", "gi", "nhu", "the", "nao", "khac", "voi", "va", "cua", "trong", "cho", "mot", "nhung", "duoc", "ve", "hay", "cac", "phuong", "phap", "sanh"}
GENERIC_ENTITY_NAMES = {"rag", "rag baseline methods", "rag models", "rag systems", "retrieval augmented generation"}

def _load_entity_profiles_grouped(entities_path: Path) -> dict[str, dict[str, Any]]:
    """Tải entity profiles và GOM theo normalize_text(str(name)) — KHÔNG mù type.

    Paper LightRAG (Section 3.1 Dedupe) merge entity trùng exact name + source_id accumulation,
    entity khác type KHÔNG collapse về cùng key mù type. Bản build (pipeline.py) phân biệt type,
    nên ở đây ta GỘP chunk_ids + description của TẤT CẢ entity cùng normalized name để khôi phục
    đầy đủ evidence (ví dụ CytoSorb có entity type=product 65 chunks + type=trademark 1 chunk;
    trước đây dict key=name ghi đè mất 64/65 chunks).
    """
    rows = load_json(entities_path, default=[]) or []
    grouped: dict[str, dict[str, Any]] = {}
    for ent in rows:
        if not isinstance(ent, dict):
            continue
        name = str(ent.get("name") or "").strip()
        if not name:
            continue
        key = normalize_text(str(name))
        if not key:
            continue
        existing = grouped.get(key)
        if existing is None:
            grouped[key] = {
                "name": name,
                "type": str(ent.get("type") or "unknown"),
                "description": str(ent.get("description") or ""),
                "mention_count": int(ent.get("mention_count") or 1),
                "chunk_ids": list(ent.get("chunk_ids") or []),
            }
        else:
            # Gộp chunk_ids (dedup giữ thứ tự) + cộng mention_count + nối description dài nhất.
            existing_ids = [str(x) for x in (existing.get("chunk_ids") or [])]
            for cid in (ent.get("chunk_ids") or []):
                if str(cid) not in existing_ids:
                    existing_ids.append(str(cid))
            existing["chunk_ids"] = existing_ids
            existing["mention_count"] = int(existing.get("mention_count") or 1) + int(ent.get("mention_count") or 1)
            desc = str(ent.get("description") or "")
            if len(desc) > len(existing.get("description") or ""):
                existing["description"] = desc
            if existing.get("type") == "unknown":
                existing["type"] = str(ent.get("type") or "unknown")
    return grouped


def _rank_evidence_chunks(
    query_vec: np.ndarray,
    chunk_ids: list[str],
    embed_matrix: np.ndarray | None,
    row_by_chunk_id: dict[str, int],
    top_n: int,
) -> list[dict[str, Any]]:
    """Rank các evidence chunk theo cosine similarity chunk↔query, lấy top_n.

    Paper LightRAG dùng kg_chunk_pick_method=VECTOR (embedding similarity chunk↔query) để chọn
    evidence. Hàm này tra embedding chunk ĐÃ TÍNH SẴN trong embeddings.npy theo chunk_id (giống
    Naive) thay vì encode lại text chunk lúc query — encode lại từng chunk qua Ollama
    là nguyên nhân retrieval phình lên hàng trăm giây/truy vấn.
    """
    if not chunk_ids or embed_matrix is None or len(embed_matrix) == 0:
        return []
    if query_vec.shape[0] != embed_matrix.shape[1]:
        return []

    rows: list[int] = []
    valid_ids: list[str] = []
    for cid in chunk_ids:
        r = row_by_chunk_id.get(str(cid), -1)
        if 0 <= r < embed_matrix.shape[0]:
            rows.append(r)
            valid_ids.append(str(cid))
    if not rows:
        return []

    sims = cosine_similarity(query_vec.reshape(1, -1), embed_matrix[rows]).ravel()
    scored = [{"chunk_id": valid_ids[i], "cosine": float(sims[i])} for i in range(len(valid_ids))]
    scored.sort(key=lambda x: x["cosine"], reverse=True)
    return scored[:top_n]

def lightrag_paths(storage_dir: str | Path | None = None) -> dict[str, Path]:
    root = storage_root(storage_dir)
    return {
        "storage_dir": root,
        "chunks": store_path("chunks", root),
        "entities": store_path("entities", root),
        "graph": store_path("graph", root),
        
        # Đường dẫn mới của LightRAG Key-Value Store & Vector Index
        "light_entities": store_path("lightrag_entities", root),
        "light_relations": store_path("lightrag_relations", root),
        "light_ent_embeddings": store_path("lightrag_entity_embeddings", root),
        "light_ent_index": store_path("lightrag_entity_embedding_index", root),
        "light_rel_embeddings": store_path("lightrag_relation_embeddings", root),
        "light_rel_index": store_path("lightrag_relation_embedding_index", root),
        
        "retrieval_trace": trace_path("retrieval_trace.jsonl", root),
    }

def _load_list(path: Path) -> list[dict[str, Any]]:
    rows = load_json(path, default=[]) or []
    return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []

def _extract_keywords_with_llm(query: str) -> dict[str, list[str]]:
    """Gọi LLM để trích xuất Local và Global Keywords từ truy vấn."""
    client = openai_client()
    model_name = openai_model()
    if client is None or getattr(client, "backend", "real_llm") == "mock":
        return {"local": [], "global": []}
        
    prompt = (
        f"Nhiệm vụ: Phân tích câu hỏi người dùng và trích xuất hai nhóm từ khóa phục vụ tìm kiếm đồ thị kiến thức:\n"
        f"1. 'local': Các tên thực thể cụ thể, thuật toán, mô hình, hoặc hệ thống xuất hiện trong câu hỏi (ví dụ: 'LightRAG', 'GraphRAG', 'LLM').\n"
        f"2. 'global': Các khái niệm trừu tượng, chủ đề thảo luận, hành động so sánh hoặc cơ chế hoạt động (ví dụ: 'so sánh', 'cơ chế hoạt động', 'hiệu năng').\n\n"
        f"Câu hỏi: {query}\n\n"
        f"Trả về kết quả ở định dạng JSON nghiêm ngặt như sau:\n"
        f"{{\n"
        f"  \"local\": [\"từ_khóa_1\", \"từ_khóa_2\"],\n"
        f"  \"global\": [\"từ_khóa_3\", \"từ_khóa_4\"]\n"
        f"}}\n"
        f"Không thêm markdown, code fences hay ký tự thừa nào khác."
    )
    
    try:
        response = client.responses.create(
            model=model_name,
            input=prompt,
            max_output_tokens=150,
            temperature=0.0
        )
        content = getattr(response, "output_text", "") or ""
        content_clean = content.strip()
        if content_clean.startswith("```"):
            import re
            content_clean = re.sub(r"^```(?:json)?\s*", "", content_clean, flags=re.IGNORECASE)
            content_clean = re.sub(r"\s*```$", "", content_clean)
        data = json.loads(content_clean.strip())
        return {
            "local": [str(x).strip() for x in data.get("local", []) if str(x).strip()],
            "global": [str(x).strip() for x in data.get("global", []) if str(x).strip()]
        }
    except Exception:
        return {"local": [], "global": []}

def _query_analysis(query: str, paths: dict[str, Path]) -> dict[str, Any]:
    """Phân tích truy vấn để trích xuất keywords và xác định scope."""
    # Mặc định sử dụng LLM keyword extraction. Có thể tắt bằng biến env LIGHTRAG_LLM_KEYWORD=false.
    use_llm_keyword = get_env("LIGHTRAG_LLM_KEYWORD", "true").lower() != "false"
    
    local_keywords = []
    global_keywords = []
    
    if use_llm_keyword:
        print("[LightRAG Retrieval] Đang sử dụng LLM để trích xuất từ khóa...")
        keywords = _extract_keywords_with_llm(query)
        local_keywords = keywords["local"]
        global_keywords = keywords["global"]
    
    # Fallback hoặc nếu dùng T5/Rules
    if not local_keywords or not global_keywords:
        if get_env("LLM_BACKEND") == "local_t5":
            try:
                t5 = get_t5_client()
                prompt_low = f"Task: Extract specific entities, systems, datasets, or technical methods from the user query.\nQuery: {query}\nEntities:"
                prompt_high = f"Task: Extract high-level themes, mechanisms, comparison topics, or research goals from the user query.\nQuery: {query}\nThemes:"
                t5_low = t5.generate(prompt_low, max_new_tokens=40, temperature=0.0)
                t5_high = t5.generate(prompt_high, max_new_tokens=40, temperature=0.0)
                local_keywords = [k.strip() for k in t5_low.split(",") if k.strip()]
                global_keywords = [k.strip() for k in t5_high.split(",") if k.strip()]
            except Exception:
                pass
                
        # Quy tắc thủ công (Rule-based) nếu các phương pháp trên không có từ khóa
        if not local_keywords:
            local_keywords = extract_entities(query, storage_dir=paths.get("storage_dir"))
            
        if not global_keywords:
            # Tách các từ đơn có nghĩa để làm global keywords dự phòng
            normalized_query = normalize_text(query)
            for token in normalized_query.split():
                if len(token) >= 3 and token not in QUERY_STOPWORDS:
                    global_keywords.append(token)
                    
    # Chuẩn hóa từ khóa
    local_keywords = list(dict.fromkeys([k for k in local_keywords if k]))
    global_keywords = list(dict.fromkeys([k for k in global_keywords if k]))
    
    # Xác định scope
    normalized_query = normalize_text(query)
    is_comparison = any(hint in normalized_query for hint in ["so sanh", "khac nhau", "compare", "comparison"])
    scope = "global" if is_comparison or len(local_keywords) == 0 else "local"
    intent = "comparison" if is_comparison else "entity_explanation" if scope == "local" else "overview"

    return {
        "local_keywords": local_keywords,
        "global_keywords": global_keywords,
        "scope": scope,
        "intent": intent,
        "coverage_target": 3 if scope == "global" else 1,
    }

def _match_entities_vector(
    local_keywords: list[str],
    paths: dict[str, Path],
    threshold: float = 0.5,
    max_matched: int = 100
) -> list[dict[str, Any]]:
    """Khớp Local Keywords của truy vấn với Entity Keys bằng Vector similarity."""
    embed_path = paths["light_ent_embeddings"]
    index_path = paths["light_ent_index"]
    entities_path = paths["light_entities"]
    
    if not embed_path.exists() or not index_path.exists():
        return []
        
    try:
        ent_matrix = np.load(embed_path)
        ent_index = load_json(index_path, default=[]) or []
        # GOM profile theo normalize_text(str(name)) — KHÔNG mù type (fix collision mất chunk_ids).
        ent_profiles = _load_entity_profiles_grouped(entities_path)

        if len(ent_index) != ent_matrix.shape[0] or not local_keywords:
            return []

        # Sinh embeddings cho các từ khóa truy vấn
        print(f"      [Trace Entity Matching] Đang sinh vector embedding cho {len(local_keywords)} local keywords...", flush=True)
        query_embeddings = encode_texts(local_keywords)
        print(f"      [Trace Entity Matching] Sinh vector thành công. Đang tính tương đồng cosine với {ent_matrix.shape[0]} thực thể...", flush=True)
        if query_embeddings is None or (hasattr(query_embeddings, '__len__') and len(query_embeddings) == 0):
            return []

        matched = {}
        for kw_idx, kw in enumerate(local_keywords):
            kw_vec = np.asarray(query_embeddings[kw_idx], dtype=np.float32).reshape(1, -1)
            sims = cosine_similarity(kw_vec, ent_matrix).ravel()

            # Lấy các thực thể có độ tương tương đồng vượt ngưỡng
            for idx, score in enumerate(sims):
                if score >= threshold:
                    ent_info = ent_index[idx]
                    name = ent_info["name"]
                    # Dùng key normalize_text(str(name)) — gom mọi entity cùng tên (khác type) vào 1 profile
                    key = normalize_text(str(name)) or name.lower()
                    profile = ent_profiles.get(key, {})

                    if key not in matched or score > matched[key]["score"]:
                        matched[key] = {
                            "name": profile.get("name", name),
                            "type": profile.get("type", ent_info.get("type", "unknown")),
                            "description": profile.get("description", ""),
                            "mention_count": profile.get("mention_count", 1),
                            # chunk_ids giờ là GỘP của mọi entity cùng tên — KHÔNG còn bị cắt.
                            "chunk_ids": profile.get("chunk_ids", []),
                            "score": round(float(score), 6),
                            "matched_by_keyword": kw
                        }

        result = list(matched.values())
        result.sort(key=lambda x: x["score"], reverse=True)
        return result[:max_matched]
    except Exception as e:
        print(f"[LightRAG Retrieval Lỗi] Khớp vector thực thể thất bại: {e}")
        return []

def _match_relations_vector(
    global_keywords: list[str],
    paths: dict[str, Path],
    threshold: float = 0.45,
    max_matched: int = 100
) -> list[dict[str, Any]]:
    """Khớp Global Keywords của truy vấn với Relation Keys bằng Vector similarity."""
    embed_path = paths["light_rel_embeddings"]
    index_path = paths["light_rel_index"]
    relations_path = paths["light_relations"]
    
    if not embed_path.exists() or not index_path.exists():
        return []
        
    try:
        rel_matrix = np.load(embed_path)
        rel_index = load_json(index_path, default=[]) or []
        rel_profiles = {str(rel["relation_id"]): rel for rel in load_json(relations_path, default=[]) or []}
        
        if len(rel_index) != rel_matrix.shape[0] or not global_keywords:
            return []
            
        # Sinh embeddings cho các từ khóa truy vấn
        print(f"      [Trace Relation Matching] Đang sinh vector embedding cho {len(global_keywords)} global keywords...", flush=True)
        query_embeddings = encode_texts(global_keywords)
        print(f"      [Trace Relation Matching] Sinh vector thành công. Đang tính tương đồng cosine với {rel_matrix.shape[0]} quan hệ...", flush=True)
        if not query_embeddings:
            return []
            
        matched_relations = {}
        for kw_idx, kw in enumerate(global_keywords):
            kw_vec = np.asarray(query_embeddings[kw_idx], dtype=np.float32).reshape(1, -1)
            sims = cosine_similarity(kw_vec, rel_matrix).ravel()
            
            for idx, score in enumerate(sims):
                if score >= threshold:
                    rel_info = rel_index[idx]
                    rel_id = rel_info["relation_id"]
                    profile = rel_profiles.get(rel_id, {})
                    
                    if rel_id not in matched_relations or score > matched_relations[rel_id]["score"]:
                        matched_relations[rel_id] = {
                            "relation_id": rel_id,
                            "source": profile.get("source", ""),
                            "relation": profile.get("relation", ""),
                            "target": profile.get("target", ""),
                            "description": profile.get("description", ""),
                            "relation_keys": profile.get("relation_keys", []),
                            "weight": profile.get("weight", 1),
                            "evidence_chunk_ids": profile.get("evidence_chunk_ids", []),
                            "score": round(float(score), 6),
                            "matched_by_key": rel_info["key"],
                            "matched_by_keyword": kw
                        }
                        
        result = list(matched_relations.values())
        result.sort(key=lambda x: x["score"], reverse=True)
        return result[:max_matched]
    except Exception as e:
        print(f"[LightRAG Retrieval Lỗi] Khớp vector quan hệ thất bại: {e}")
        return []

def _expand_1_hop_neighborhood(
    matched_entities: list[dict[str, Any]],
    matched_relations: list[dict[str, Any]],
    paths: dict[str, Path]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Mở rộng tập hợp bằng cách lấy các lân cận 1-hop trên đồ thị (Higher-Order Relatedness)."""
    graph_data = load_json(paths["graph"], default={}) or {}
    edges = graph_data.get("edges", []) or []
    
    # Đọc profile gốc — GOM theo normalize_text(str(name)) để lấy đầy đủ chunk_ids (fix collision).
    ent_profiles = _load_entity_profiles_grouped(paths["light_entities"])
    ent_profiles_by_name = {normalize_text(k): v for k, v in ent_profiles.items()}
    rel_profiles = {str(rel["relation_id"]): rel for rel in load_json(paths["light_relations"], default=[]) or []}

    # Tập hợp các entities đã khớp trực tiếp
    direct_entity_names = {normalize_text(e["name"]) for e in matched_entities}
    direct_entity_by_name = {normalize_text(e["name"]): e for e in matched_entities}

    # Tập hợp các relations đã khớp trực tiếp
    direct_relation_ids = {r["relation_id"] for r in matched_relations}
    direct_relation_by_id = {r["relation_id"]: r for r in matched_relations}

    expanded_entities = list(matched_entities)
    expanded_relations = list(matched_relations)

    # Duyệt qua các relations trực tiếp để gom thêm các entities đầu/cuối của chúng
    for rel in matched_relations:
        if float(rel.get("score", 0.0) or 0.0) < EXPANSION_THRESHOLD:
            continue
        for ent_name in (rel["source"], rel["target"]):
            ent_key = normalize_text(ent_name)
            if ent_key not in direct_entity_names and ent_key in ent_profiles_by_name:
                profile = ent_profiles_by_name[ent_key]
                new_ent = {
                    "name": profile.get("name", ent_name),
                    "type": profile.get("type", "unknown"),
                    "description": profile.get("description", ""),
                    "mention_count": profile.get("mention_count", 1),
                    # chunk_ids gộp đầy đủ (KHÔNG bị collision mất).
                    "chunk_ids": profile.get("chunk_ids", []),
                    "score": round(rel["score"] * 0.75, 6),  # Giảm điểm cho node gián tiếp
                    "matched_by_keyword": f"1-hop-from-relation:{rel['relation_id']}"
                }
                expanded_entities.append(new_ent)
                direct_entity_names.add(ent_key)
                direct_entity_by_name[ent_key] = new_ent
                
    # Xây dựng chỉ mục ngược từ entity_key sang các edges liên quan O(E) để tránh duyệt lặp lồng
    edges_by_entity_key = defaultdict(list)
    for edge in edges:
        edge_id = edge.get("id")
        if not edge_id or edge.get("edge_type") != "llm_extracted":
            continue
        src = edge.get("source")
        tgt = edge.get("target")
        if src:
            edges_by_entity_key[normalize_text(src)].append(edge)
        if tgt:
            edges_by_entity_key[normalize_text(tgt)].append(edge)
            
    # Duyệt qua các entities trực tiếp để gom thêm các relations nối trực tiếp với chúng O(V * deg(V))
    for ent in matched_entities:
        if float(ent.get("score", 0.0) or 0.0) < EXPANSION_THRESHOLD:
            continue
        ent_key = normalize_text(ent["name"])
        related_edges = sorted(
            edges_by_entity_key.get(ent_key, []),
            key=lambda edge: float((rel_profiles.get(edge.get("id")) or {}).get("score", (rel_profiles.get(edge.get("id")) or {}).get("weight", 0.0)) or 0.0),
            reverse=True,
        )[:MAX_EDGES_PER_ENTITY]
        for edge in related_edges:
            edge_id = edge.get("id")
            if edge_id in direct_relation_ids:
                continue
                
            profile = rel_profiles.get(edge_id)
            if profile:
                new_rel = {
                    "relation_id": edge_id,
                    "source": profile.get("source", ""),
                    "relation": profile.get("relation", ""),
                    "target": profile.get("target", ""),
                    "description": profile.get("description", ""),
                    "relation_keys": profile.get("relation_keys", []),
                    "weight": profile.get("weight", 1),
                    "evidence_chunk_ids": profile.get("evidence_chunk_ids", []),
                    "score": round(ent["score"] * 0.75, 6),
                    "matched_by_key": "1-hop-from-entity",
                    "matched_by_keyword": f"1-hop-from-entity:{ent['name']}"
                }
                expanded_relations.append(new_rel)
                direct_relation_ids.add(edge_id)
                direct_relation_by_id[edge_id] = new_rel
                    
    return expanded_entities, expanded_relations

def _select_diverse_chunks(
    rows: list[dict[str, Any]],
    top_k: int,
    broad_query: bool,
) -> list[dict[str, Any]]:
    """Lựa chọn đa dạng hóa tài liệu context (tương tự bản cũ)."""
    if not broad_query:
        return rows[:top_k]

    remaining = list(rows)
    selected: list[dict[str, Any]] = []
    seen_methods: set[str] = set()
    
    while remaining and len(selected) < top_k:
        best_index = 0
        best_utility = float("-inf")
        for index, row in enumerate(remaining):
            methods = {
                normalize_text(str(name))
                for name in row.get("matched_methods", []) or []
                if name and normalize_text(str(name)) not in GENERIC_ENTITY_NAMES
            }
            new_method_count = len(methods - seen_methods)
            method_bonus = 0.15 if new_method_count else 0.0
            utility = float(row.get("score", 0.0) or 0.0) + method_bonus
            
            if utility > best_utility:
                best_index = index
                best_utility = utility

        chosen = remaining.pop(best_index)
        chosen["selection_utility"] = round(best_utility, 6)
        selected.append(chosen)
        seen_methods.update(
            normalize_text(str(name))
            for name in chosen.get("matched_methods", []) or []
            if name and normalize_text(str(name)) not in GENERIC_ENTITY_NAMES
        )
    return selected

def _retrieval_quality(
    selected_chunks: list[dict[str, Any]],
    query_analysis: dict[str, Any],
) -> dict[str, Any]:
    """Đánh giá độ phủ và chất lượng của kết quả truy xuất."""
    methods = sorted(
        {
            str(method)
            for row in selected_chunks
            for method in row.get("matched_methods", []) or []
            if str(method).strip() and normalize_text(str(method)) not in GENERIC_ENTITY_NAMES
        },
        key=str.casefold,
    )
    target = int(query_analysis.get("coverage_target", 1) or 1)
    method_coverage = min(1.0, len(methods) / target)
    
    # Vì LightRAG trả về profiles chứ không phải raw chunks theo document,
    # chúng ta đếm số document nguồn của các profile để tính doc coverage
    doc_ids = sorted(
        {
            str(row.get("doc_id") or "")
            for row in selected_chunks
            if str(row.get("doc_id") or "")
        }
    )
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

def retrieve_lightrag_paper(
    query: str,
    top_k: int = 5,
    storage_dir: str | Path | None = None,
    relation_top_k: int | None = None,
) -> dict[str, Any]:
    """LightRAG paper-first: entity/relation dual retrieval, no heuristic bonus."""
    result = retrieve_lightrag_dual(
        query,
        top_k=top_k,
        storage_dir=storage_dir,
        relation_top_k=relation_top_k,
        paper_mode=True,
    )
    result["rag_type"] = "LightRAG Paper"
    result["mode"] = "dual"
    result["backend"] = "lightrag_paper"
    return result


def retrieve_lightrag_opt(
    query: str,
    top_k: int = 5,
    storage_dir: str | Path | None = None,
    relation_top_k: int | None = None,
) -> dict[str, Any]:
    result = retrieve_lightrag_dual(
        query,
        top_k=top_k,
        storage_dir=storage_dir,
        relation_top_k=relation_top_k,
        paper_mode=False,
    )
    result["rag_type"] = "LightRAG Optimized"
    result["backend"] = "lightrag_opt"
    return result


def retrieve_lightrag_dual(
    query: str,
    top_k: int = 5,
    storage_dir: str | Path | None = None,
    relation_top_k: int | None = None,
    paper_mode: bool = False,
) -> dict[str, Any]:
    """Hàm chính thực hiện truy xuất LightRAG Dual-level chuẩn bài báo."""
    paths = lightrag_paths(storage_dir)

    original_query = query
    query = expand_query(query)

    # Phân tích truy vấn
    print(f"    [Trace LightRAG] Đang trích xuất từ khóa (Local/Global Keywords)...", flush=True)
    query_analysis = _query_analysis(query, paths)
    local_kws = query_analysis["local_keywords"]
    global_kws = query_analysis["global_keywords"]
    print(f"    [Trace LightRAG] Trích xuất thành công: Local={local_kws}, Global={global_kws}.", flush=True)
    
    # 1. KHỚP VECTOR KEYWORD
    print(f"    [Trace LightRAG] Bắt đầu so khớp vector Thực thể...", flush=True)
    matched_entities = _match_entities_vector(local_kws, paths)
    print(f"    [Trace LightRAG] Bắt đầu so khớp vector Quan hệ...", flush=True)
    matched_relations = _match_relations_vector(global_kws, paths)
    print(f"    [Trace LightRAG] Đã khớp xong: tìm thấy {len(matched_entities)} thực thể và {len(matched_relations)} quan hệ.", flush=True)
    
    # Dự phòng sang thuật toán cũ (TF-IDF và so khớp chuỗi) nếu chưa build index vector
    use_fallback = False
    if paper_mode:
        use_fallback = False  # Paper-first: KHÔNG fallback, trả rỗng nếu thiếu index
    elif not paths["light_entities"].exists() or (not matched_entities and not matched_relations):
        use_fallback = True
        
    if use_fallback:
        print("[LightRAG Retrieval] Đang sử dụng chế độ dự phòng (Fallback) do thiếu index LightRAG...")
        # Sử dụng logic cũ để tìm kiếm trên chunks thô và graph thô
        chunks = _load_list(paths["chunks"])
        entities = _load_list(paths["entities"])
        graph = load_json(paths["graph"], default={}) or {}
        edges = graph.get("edges", []) or []
        chunk_by_id = {str(c.get("chunk_id")): c for c in chunks if c.get("chunk_id")}
        
        # Logic khớp thô của bản cũ
        known_names = {normalize_text(str(name)) for name in extract_entities(query, storage_dir=paths.get("storage_dir"))}
        detected_entities = []
        for ent in entities:
            name = str(ent.get("name") or ent.get("label") or "")
            if normalize_text(str(name)) in known_names:
                detected_entities.append({
                    "entity_id": ent.get("entity_id") or ent.get("id"),
                    "name": name,
                    "type": ent.get("type", ""),
                    "chunk_ids": list(ent.get("chunk_ids", []) or [])
                })
                
        # TF-IDF trên quan hệ
        semantic_edges = [edge for edge in edges if edge.get("edge_type") == "llm_extracted"]
        relation_scores = []
        if semantic_edges:
            texts = [
                " ".join([str(edge.get("source", "")), str(edge.get("relation", "")), str(edge.get("target", "")), str(edge.get("evidence", ""))])
                for edge in semantic_edges
            ]
            try:
                vectorizer, matrix = build_tfidf_matrix(texts, ngram_range=(1, 2))
                relation_scores = score_query(vectorizer, matrix, query)
            except Exception:
                relation_scores = [0.0] * len(semantic_edges)
                
        scored_relations = []
        for edge, score in zip(semantic_edges, relation_scores):
            if score > 0:
                scored_relations.append({
                    **edge,
                    "relation_score": round(score, 6),
                    "evidence_chunk_ids": edge.get("evidence_chunk_ids") or edge.get("chunk_ids") or []
                })
        scored_relations.sort(key=lambda x: x["relation_score"], reverse=True)
        
        # Map về candidate chunks thô
        candidates = defaultdict(lambda: {"entity_raw": 0.0, "relation_raw": 0.0, "matched_methods": set()})
        for ent in detected_entities:
            for cid in ent["chunk_ids"]:
                candidates[str(cid)]["entity_raw"] = 1.0
                candidates[str(cid)]["matched_methods"].add(ent["name"])
        for rel in scored_relations[:relation_top_k or 12]:
            for cid in rel["evidence_chunk_ids"]:
                candidates[str(cid)]["relation_raw"] = max(candidates[str(cid)]["relation_raw"], rel["relation_score"])
                candidates[str(cid)]["matched_methods"].add(rel["source"])
                candidates[str(cid)]["matched_methods"].add(rel["target"])
                
        rows = []
        for cid, signals in candidates.items():
            chunk = chunk_by_id.get(cid)
            if not chunk:
                continue
            score = ENTITY_WEIGHT * signals["entity_raw"] + RELATION_WEIGHT * signals["relation_raw"]
            rows.append({
                "chunk_id": cid,
                "doc_id": chunk.get("doc_id", ""),
                "doc_title": chunk.get("doc_title") or chunk.get("title", ""),
                "section_title": chunk.get("section_title", ""),
                "text": chunk.get("text", ""),
                "score": round(score, 6),
                "score_breakdown": {"entity": ENTITY_WEIGHT * signals["entity_raw"], "relation": RELATION_WEIGHT * signals["relation_raw"]},
                "matched_methods": sorted(signals["matched_methods"]),
            })
        rows.sort(key=lambda x: x["score"], reverse=True)
        selected_chunks = _select_diverse_chunks(rows, top_k, query_analysis["scope"] == "global")
        for rank, row in enumerate(selected_chunks, start=1):
            row["rank"] = rank
        retrieval_quality = _retrieval_quality(selected_chunks, query_analysis)
        
        return {
            "rag_type": "LightRAG (Fallback)",
            "query": original_query,
            "mode": "dual",
            "backend": "entity_relation_dual",
            "detected_entities": detected_entities,
            "query_analysis": query_analysis,
            "retrieved_chunks": selected_chunks,
            "context": "\n\n".join(f"[{r['chunk_id']}] {r['doc_title']} :: {r['section_title']}\n{r['text']}" for r in selected_chunks),
            "retraw": True
        }

    # 2. MỞ RỘNG 1-HOP NEIGHBORHOOD (Higher-Order Relatedness)
    print(f"    [Trace LightRAG] Bắt đầu duyệt đồ thị mở rộng 1-hop lân cận...", flush=True)
    expanded_entities, expanded_relations = _expand_1_hop_neighborhood(matched_entities, matched_relations, paths)
    print(f"    [Trace LightRAG] Mở rộng thành công: Tổng thực thể={len(expanded_entities)}, Quan hệ={len(expanded_relations)}.", flush=True)
    
    # 3. CẤU TRÚC LẠI CONTEXT: hồ sơ tóm tắt + bằng chứng chunk gốc
    print(f"    [Trace LightRAG] Đang cấu trúc lại ngữ cảnh (profile + evidence chunks)...", flush=True)
    rows = []

    # Load chunks và tạo bảng tra cứu O(1) bên ngoài vòng lặp
    chunks_data = _load_list(paths["chunks"])
    chunk_by_id = {str(c.get("chunk_id")): c for c in chunks_data if c.get("chunk_id")}
    doc_id_by_chunk_id = {str(c.get("chunk_id")): c.get("doc_id", "") for c in chunks_data if c.get("chunk_id")}

    # Encode query 1 lần để RANK evidence chunk theo cosine chunk↔query (paper kg_chunk_pick_method=VECTOR).
    # Dùng embedding chunk ĐÃ TÍNH SẴN (embeddings.npy) thay vì encode lại text chunk lúc query.
    query_vec: np.ndarray | None = None
    embed_matrix: np.ndarray | None = None
    row_by_chunk_id: dict[str, int] = {}
    try:
        query_vec = np.asarray(encode_texts([query])[0], dtype=np.float32)
        storage = ensure_embedding_storage(paths.get("storage_dir"))
        embed_matrix = storage["embedding_matrix"]
        row_by_chunk_id = {
            str(rec.get("chunk_id")): int(rec.get("row", -1))
            for rec in storage["embedding_index"]
        }
    except Exception as exc:
        print(f"[LightRAG Evidence Ranking] chuẩn bị embedding thất bại ({exc}); dùng insertion order cũ.", flush=True)

    # Theo dõi chunk_id đã thêm để tránh trùng lặp
    seen_chunk_ids: set[str] = set()

    # Thêm hồ sơ thực thể vào context (profile description)
    # Paper LightRAG dùng thẳng entity score (không downweight). Opt-mode mới ×0.4
    # để profile xếp dưới evidence chunk.
    for ent in expanded_entities:
        raw_ent_score = float(ent["score"])
        ent_score = raw_ent_score if paper_mode else raw_ent_score * 0.4
        doc_id = ""
        if ent.get("chunk_ids"):
            doc_id = doc_id_by_chunk_id.get(str(ent["chunk_ids"][0]), "")

        rows.append({
            "chunk_id": f"entity_{normalize_text(ent['name'])}",
            "doc_id": doc_id,
            "doc_title": f"Hồ sơ thực thể: {ent['name']}",
            "section_title": f"Loại: {ent['type']}",
            "text": f"Hồ sơ thực thể '{ent['name']}' (Loại: {ent['type']}):\n{ent['description']}",
            "score": round(ent_score, 6),
            "score_breakdown": {"entity": round(ent_score, 6), "relation": 0.0},
            "matched_methods": [ent["name"]] if normalize_text(ent["name"]) not in GENERIC_ENTITY_NAMES else [],
            "matched_entities": [ent["name"]],
        })

        # Bổ sung bằng chứng chunk gốc cho entity (text thật, ưu tiên cao hơn profile).
        # RANK theo cosine chunk↔query (paper kg_chunk_pick_method=VECTOR) thay vì [:5] insertion order.
        candidate_ids = [str(c) for c in ent.get("chunk_ids", []) if str(c) not in seen_chunk_ids]
        if query_vec is not None:
            ranked = _rank_evidence_chunks(query_vec, candidate_ids, embed_matrix, row_by_chunk_id, EVIDENCE_TOP_N)
            evidence_rows = ranked  # list [{'chunk_id', 'cosine'}]
        else:
            # Fallback: insertion order cũ khi encode query thất bại.
            evidence_rows = [{"chunk_id": cid, "cosine": 0.0} for cid in candidate_ids[:EVIDENCE_TOP_N]]

        for er in evidence_rows:
            cid_str = er["chunk_id"]
            cosine_sim = float(er.get("cosine", 0.0))
            chunk = chunk_by_id.get(cid_str)
            if not chunk:
                continue
            if cid_str in seen_chunk_ids:
                continue
            seen_chunk_ids.add(cid_str)
            raw_text = str(chunk.get("text") or "")
            if not raw_text:
                continue
            # Score evidence = kết hợp entity match score + cosine chunk↔query.
            ev_score = raw_ent_score * (1.0 - EVIDENCE_COSINE_WEIGHT) + cosine_sim * EVIDENCE_COSINE_WEIGHT
            rows.append({
                "chunk_id": cid_str,
                "doc_id": chunk.get("doc_id", ""),
                "doc_title": chunk.get("doc_title") or chunk.get("title", ""),
                "section_title": chunk.get("section_title", ""),
                "text": raw_text,
                "score": round(ev_score, 6),
                "score_breakdown": {"entity": round(ev_score, 6), "relation": 0.0, "chunk_cosine": round(cosine_sim, 6)},
                "matched_methods": [ent["name"]] if normalize_text(ent["name"]) not in GENERIC_ENTITY_NAMES else [],
                "matched_entities": [ent["name"]],
            })

    # Thêm hồ sơ quan hệ vào context (profile description)
    # Paper LightRAG dùng thẳng relation score (không downweight). Opt-mode mới ×0.4.
    for rel in expanded_relations:
        raw_rel_score = float(rel["score"])
        rel_score = raw_rel_score if paper_mode else raw_rel_score * 0.4
        doc_id = ""
        if rel.get("evidence_chunk_ids"):
            doc_id = doc_id_by_chunk_id.get(str(rel["evidence_chunk_ids"][0]), "")

        rows.append({
            "chunk_id": f"relation_{rel['relation_id']}",
            "doc_id": doc_id,
            "doc_title": f"Mối quan hệ: {rel['source']} -> {rel['target']}",
            "section_title": f"Mô tả quan hệ: {rel['relation']}",
            "text": f"Bối cảnh liên kết giữa '{rel['source']}' và '{rel['target']}' ({rel['relation']}):\n{rel['description']}",
            "score": round(rel_score, 6),
            "score_breakdown": {"entity": 0.0, "relation": round(rel_score, 6)},
            "matched_methods": [rel["source"], rel["target"]],
            "matched_relations": [f"{rel['source']}-{rel['relation']}-{rel['target']}"],
        })

        # Bổ sung bằng chứng chunk gốc cho relation (text thật, ưu tiên cao hơn profile).
        # RANK theo cosine chunk↔query giống entity (thay [:5] insertion order).
        candidate_ids = [str(c) for c in rel.get("evidence_chunk_ids", []) if str(c) not in seen_chunk_ids]
        if query_vec is not None:
            ranked = _rank_evidence_chunks(query_vec, candidate_ids, embed_matrix, row_by_chunk_id, EVIDENCE_TOP_N)
            evidence_rows = ranked
        else:
            evidence_rows = [{"chunk_id": cid, "cosine": 0.0} for cid in candidate_ids[:EVIDENCE_TOP_N]]

        for er in evidence_rows:
            cid_str = er["chunk_id"]
            cosine_sim = float(er.get("cosine", 0.0))
            chunk = chunk_by_id.get(cid_str)
            if not chunk:
                continue
            if cid_str in seen_chunk_ids:
                continue
            seen_chunk_ids.add(cid_str)
            raw_text = str(chunk.get("text") or "")
            if not raw_text:
                continue
            ev_score = raw_rel_score * (1.0 - EVIDENCE_COSINE_WEIGHT) + cosine_sim * EVIDENCE_COSINE_WEIGHT
            rows.append({
                "chunk_id": cid_str,
                "doc_id": chunk.get("doc_id", ""),
                "doc_title": chunk.get("doc_title") or chunk.get("title", ""),
                "section_title": chunk.get("section_title", ""),
                "text": raw_text,
                "score": round(ev_score, 6),
                "score_breakdown": {"entity": 0.0, "relation": round(ev_score, 6), "chunk_cosine": round(cosine_sim, 6)},
                "matched_methods": [rel["source"], rel["target"]],
                "matched_relations": [f"{rel['source']}-{rel['relation']}-{rel['target']}"],
            })

    if not paper_mode:
        # Dense-backbone: ghép dense top-k raw chunks (cosine thuần, không qua entity) vào pool.
        # Đảm bảo chunk có cosine cao nhất (như Naive Dense) luôn có mặt và lên top, cứu case khi
        # entity match sai/không liên quan. LightRAG không thua Naive vì luôn có dense backbone.
        try:
            from ..embedding.embedding_model import run_naive_dense_query as _dense_query
            dense_res = _dense_query(query, top_k=top_k * 2, storage_dir=paths.get("storage_dir"))
            dense_chunks = dense_res.get("retrieved_chunks", []) or []
            for r in dense_chunks:
                cid = str(r.get("chunk_id") or "")
                if not cid or cid in seen_chunk_ids:
                    continue
                chunk = chunk_by_id.get(cid)
                if not chunk:
                    continue
                raw_text = str(chunk.get("text") or "")
                if not raw_text:
                    continue
                # Score = cosine thuần (dense dominant). Graph/entity rows có score tối đa
                # raw_ent_score*0.5+cosine*0.5 ~ 1.0, dense cosine 0.7-0.9 cũng cạnh tranh được.
                dense_cos = float(r.get("score") or 0.0)
                rows.append({
                    "chunk_id": cid,
                    "doc_id": chunk.get("doc_id", ""),
                    "doc_title": chunk.get("doc_title") or chunk.get("title", ""),
                    "section_title": chunk.get("section_title", ""),
                    "text": raw_text,
                    "score": round(dense_cos, 6),
                    "score_breakdown": {"entity": 0.0, "relation": 0.0, "dense_backbone": round(dense_cos, 6)},
                    "matched_methods": ["dense_backbone"],
                    "matched_entities": [],
                })
        except Exception as exc:
            print(f"[LightRAG Dense-Backbone] fallback dense thất bại: {exc}", flush=True)

    # Sắp xếp theo score giảm dần
    rows.sort(key=lambda x: x["score"], reverse=True)

    def _is_profile_row(row: dict[str, Any]) -> bool:
        chunk_id = str(row.get("chunk_id") or "")
        return chunk_id.startswith("entity_") or chunk_id.startswith("relation_")

    if paper_mode:
        # Paper LightRAG: entity/relation dùng để TÌM text chunk; chunk gốc là đơn vị
        # mang fact để generator trả lời. Ưu tiên raw chunk lên trước, profile (mô tả
        # entity/relation trừu tượng) chỉ điền phần còn lại — tránh profile lấn hết top_k
        # khiến generator không thấy điều luật cụ thể. KHÔNG dense backbone, KHÔNG ×0.4
        # (giữ Paper khác Opt).
        raw_rows = [row for row in rows if not _is_profile_row(row)]
        profile_rows = [row for row in rows if _is_profile_row(row)]
        selected_chunks = (raw_rows + profile_rows)[:top_k]
    else:
        # Opt-mode: áp quota chunk gốc trước để profile không lấn át bằng chứng thật.
        raw_rows = [row for row in rows if not _is_profile_row(row)]
        profile_rows = [row for row in rows if _is_profile_row(row)]
        raw_quota = (top_k * 3 + 4) // 5  # ceil(top_k * 0.6)
        quota_rows = raw_rows[:raw_quota]
        raw_selected_count = len(quota_rows)

        # Chỉ giữ profile khi entity/relation đó chưa có chunk gốc trong phần đã chọn.
        entities_with_raw = {
            normalize_text(str(name))
            for row in quota_rows
            for name in row.get("matched_entities", []) or []
            if normalize_text(str(name))
        }
        relations_with_raw = {
            normalize_text(str(name))
            for row in quota_rows
            for name in row.get("matched_relations", []) or []
            if normalize_text(str(name))
        }
        for row in profile_rows:
            if len(quota_rows) >= top_k:
                break
            row_entities = {
                normalize_text(str(name))
                for name in row.get("matched_entities", []) or []
                if normalize_text(str(name))
            }
            row_relations = {
                normalize_text(str(name))
                for name in row.get("matched_relations", []) or []
                if normalize_text(str(name))
            }
            if row_entities and row_entities.issubset(entities_with_raw):
                continue
            if row_relations and row_relations.issubset(relations_with_raw):
                continue
            quota_rows.append(row)

        if len(quota_rows) < top_k:
            quota_rows.extend(raw_rows[raw_selected_count:raw_selected_count + (top_k - len(quota_rows))])
        quota_rows = quota_rows[:top_k]
        selected_chunks = _select_diverse_chunks(
            quota_rows,
            top_k,
            broad_query=query_analysis["scope"] == "global",
        )
    for rank, row in enumerate(selected_chunks, start=1):
        row["rank"] = rank
        
    retrieval_quality = _retrieval_quality(selected_chunks, query_analysis)
    
    # Ghi log trace để phân tích
    trace = {
        "query": query,
        "original_query": original_query,
        "mode": "lightrag_dual_v2",
        "query_analysis": query_analysis,
        "matched_entities": [
            {"name": e["name"], "score": e["score"], "keyword": e["matched_by_keyword"]}
            for e in expanded_entities
        ],
        "matched_relations": [
            {"id": r["relation_id"], "source": r["source"], "target": r["target"], "score": r["score"]}
            for r in expanded_relations
        ],
        "selected_profiles": [
            {"rank": r["rank"], "id": r["chunk_id"], "score": r["score"]}
            for r in selected_chunks
        ],
        "selected_chunks_text": [
            {
                "rank": r["rank"],
                "chunk_id": r["chunk_id"],
                "doc_id": r.get("doc_id", ""),
                "doc_title": r.get("doc_title", ""),
                "text_preview": str(r.get("text", ""))[:200],
                "score": r["score"],
                "is_profile": _is_profile_row(r),
                "chunk_cosine": r.get("score_breakdown", {}).get("chunk_cosine", 0.0),
            }
            for r in selected_chunks
        ]
    }
    append_jsonl(paths["retrieval_trace"], trace)
    
    # Tạo context từ các profile mô tả đã được chọn
    context = "\n\n".join(
        f"[{row['chunk_id']}] {row['doc_title']}\n{row['text']}"
        for row in selected_chunks
    )
    
    return {
        "rag_type": "LightRAG chuẩn (Hồ sơ)",
        "query": original_query,
        "mode": "dual",
        "backend": "entity_relation_dual",
        "detected_entities": [{"name": e["name"]} for e in matched_entities],
        "query_analysis": query_analysis,
        "retrieved_chunks": selected_chunks,
        "context": context,
        "trace": [trace]
    }
