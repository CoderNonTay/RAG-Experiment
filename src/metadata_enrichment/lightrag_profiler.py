from __future__ import annotations

import json
import os
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from ..common.storage_paths import store_path, storage_root
from ..common.utils import ensure_dir, load_json, save_json
from ..embedding.embedding_model import encode_texts
from ..common.tokenizer import normalize_text
from ..common.llm_service import create_with_fallback
from .llm_client import load_llm_config, resolve_batch_size, resolve_llm_runtime

# Khóa Lock để đảm bảo an toàn luồng khi cập nhật file checkpoint chung
save_lock = threading.Lock()

def _get_entity_evidence(
    entity: dict[str, Any], 
    edges_by_entity: dict[str, list[dict[str, Any]]], 
    chunk_by_id: dict[str, dict[str, Any]]
) -> list[str]:
    """Thu thập các đoạn trích dẫn văn bản liên quan đến thực thể từ các cạnh và chunks nguồn."""
    evidence = []
    entity_name = entity.get("name") or entity.get("label")
    if not entity_name:
        return []
    entity_key = normalize_text(entity_name)
    
    # 1. Thu thập từ các evidence của quan hệ liên quan qua chỉ mục ngược O(1)
    related_edges = edges_by_entity.get(entity_key, [])
    for edge in related_edges:
        for text in edge.get("evidence_texts", []):
            if text and text not in evidence:
                evidence.append(text)
        ev = edge.get("evidence", "")
        if ev and ev not in evidence:
            evidence.append(ev)
                
    # 2. Thu thập trực tiếp từ các chunk nguồn có liên kết (thay vì duyệt toàn bộ)
    if len(evidence) < 3:
        for chunk_id in entity.get("chunk_ids", []):
            chunk = chunk_by_id.get(str(chunk_id))
            if not chunk:
                continue
            text = chunk.get("text", "")
            if entity_name in text:
                for sentence in text.split("."):
                    if entity_name in sentence:
                        sent_clean = sentence.strip()
                        if sent_clean and sent_clean not in evidence:
                            evidence.append(sent_clean)
                            if len(evidence) >= 10:
                                break
            if len(evidence) >= 10:
                break
                            
    return evidence[:10]

def _profile_single_entity_llm(entity: dict[str, Any], evidence: list[str], client: Any, model_name: str) -> str:
    """Gọi LLM để tổng hợp hồ sơ thực thể (Entity Profile) có nhiều bằng chứng."""
    entity_name = entity.get("label") or entity.get("name")
    entity_type = entity.get("type", "unknown")
    
    evidence_block = "\n".join(f"- {text}" for text in evidence)
    prompt = (
        f"Bạn là một trợ lý phân tích dữ liệu thông minh.\n"
        f"Nhiệm vụ: Hãy viết một đoạn mô tả (hồ sơ) khách quan, mạch lạc và súc tích về thực thể '{entity_name}' (loại: '{entity_type}') dựa trên các trích dẫn thông tin dưới đây.\n"
        f"Yêu cầu:\n"
        f"1. Chỉ sử dụng thông tin được cung cấp trong các trích dẫn. Không tự suy diễn hay thêm thông tin ngoài.\n"
        f"2. Mô tả viết bằng tiếng Việt, súc tích trong khoảng 50 - 150 từ.\n"
        f"3. Trả về trực tiếp nội dung mô tả, không thêm lời chào hay dẫn giải nào khác.\n\n"
        f"Trích dẫn thông tin về {entity_name}:\n"
        f"{evidence_block}\n\n"
        f"Mô tả:"
    )

    try:
        content, _mu, _err = create_with_fallback(
            client,
            primary_model=model_name,
            label="LightRAG-entity",
            require_nonempty=False,
            input=prompt,
            max_output_tokens=300,
            temperature=0.0,
        )
        content = (content or "").strip()
        if content:
            return content
        return f"Thực thể {entity_name} ({entity_type}). Thông tin tham khảo: {evidence[0] if evidence else ''}"
    except Exception:
        return f"Thực thể {entity_name} ({entity_type}). Thông tin tham khảo: {evidence[0] if evidence else ''}"

def _profile_single_relation_llm(edge: dict[str, Any], client: Any, model_name: str) -> tuple[str, list[str]]:
    """Gọi LLM tổng hợp mô tả mối quan hệ và trích xuất các Relation Keys ngữ nghĩa."""
    source = edge.get("source", "")
    relation = edge.get("relation", "")
    target = edge.get("target", "")
    evidence_texts = edge.get("evidence_texts", []) or []
    evidence = " ".join([str(t) for t in evidence_texts if t]) or edge.get("evidence", "")
    
    default_keys = [normalize_text(relation), f"{normalize_text(source)} {normalize_text(relation)}"]
    
    prompt = (
        f"Nhiệm vụ:\n"
        f"1. Tổng hợp ngữ cảnh của mối quan hệ '{source}' -> '{relation}' -> '{target}' dựa vào bằng chứng sau đây thành một mô tả ngắn bằng tiếng Việt (khoảng 30-80 từ).\n"
        f"2. Trích xuất 3-4 từ khóa/chủ đề khái quát (Relation Keys) đại diện cho mối quan hệ này để phục vụ tìm kiếm ngữ nghĩa.\n"
        f"Yêu cầu: Trả về kết quả theo định dạng JSON nghiêm ngặt:\n"
        f"{{\n"
        f"  \"description\": \"mô tả ngắn bằng tiếng Việt\",\n"
        f"  \"keys\": [\"từ_khóa_1\", \"từ_khóa_2\"]\n"
        f"}}\n"
        f"Không thêm markdown, code fences hay ký tự thừa nào.\n\n"
        f"Bằng chứng:\n"
        f"{evidence}\n\n"
        f"Kết quả JSON:"
    )
    
    try:
        content, _mu, _err = create_with_fallback(
            client,
            primary_model=model_name,
            label="LightRAG-relation",
            require_nonempty=False,
            input=prompt,
            max_output_tokens=250,
            temperature=0.0,
        )
        content_clean = (content or "").strip()
        if content_clean.startswith("```"):
            import re
            content_clean = re.sub(r"^```(?:json)?\s*", "", content_clean, flags=re.IGNORECASE)
            content_clean = re.sub(r"\s*```$", "", content_clean)
        import json
        data = json.loads(content_clean.strip())
        desc = data.get("description", "").strip() or f"Mối quan hệ {relation} giữa {source} và {target}."
        keys = [str(k).strip() for k in data.get("keys", []) if str(k).strip()]
        return desc, keys or default_keys
    except Exception:
        desc = f"Quan hệ '{relation}' giữa '{source}' và '{target}'. Bằng chứng: {evidence[:100]}..."
        return desc, default_keys

def _parse_json_results(raw_text: str) -> list[dict[str, Any]]:
    text = str(raw_text or "").strip()
    if text.startswith("```json"):
        text = text[7:]
    if text.endswith("```"):
        text = text[:-3]
    payload = json.loads(text.strip())
    if isinstance(payload, dict) and isinstance(payload.get("results"), list):
        return [item for item in payload["results"] if isinstance(item, dict)]
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    return []


def _profile_entity_batch_llm(entities: list[dict[str, Any]], client: Any, model_name: str) -> dict[str, str]:
    payload = {
        "results": [
            {
                "name": entity.get("name") or entity.get("label"),
                "type": entity.get("type", "unknown"),
                "evidence": entity.get("_evidence_cache", [])[:10],
            }
            for entity in entities
        ]
    }
    raw, _mu, _err = create_with_fallback(
        client,
        primary_model=model_name,
        label="LightRAG-entity-batch",
        require_nonempty=False,
        input=json.dumps(payload, ensure_ascii=False),
        instructions=(
            "Viết hồ sơ thực thể cho LightRAG bằng tiếng Việt. "
            "Chỉ dùng evidence được cung cấp. Trả JSON có results, mỗi item gồm name và description."
        ),
        max_output_tokens=max(300, 220 * len(entities)),
        temperature=0.0,
    )
    rows = _parse_json_results(raw or "")
    return {
        str(row.get("name") or "").strip(): str(row.get("description") or "").strip()
        for row in rows
        if str(row.get("name") or "").strip() and str(row.get("description") or "").strip()
    }


def _profile_relation_batch_llm(relations: list[dict[str, Any]], client: Any, model_name: str) -> dict[str, tuple[str, list[str]]]:
    payload = {
        "results": [
            {
                "relation_id": rel.get("id"),
                "source": rel.get("source", ""),
                "relation": rel.get("relation", ""),
                "target": rel.get("target", ""),
                "evidence": rel.get("evidence_texts", [])[:10] or [rel.get("evidence", "")],
            }
            for rel in relations
        ]
    }
    raw, _mu, _err = create_with_fallback(
        client,
        primary_model=model_name,
        label="LightRAG-relation-batch",
        require_nonempty=False,
        input=json.dumps(payload, ensure_ascii=False),
        instructions=(
            "Tổng hợp hồ sơ quan hệ cho LightRAG bằng tiếng Việt. "
            "Trả JSON có results, mỗi item gồm relation_id, description và keys."
        ),
        max_output_tokens=max(300, 260 * len(relations)),
        temperature=0.0,
    )
    rows = _parse_json_results(raw or "")
    results: dict[str, tuple[str, list[str]]] = {}
    for row in rows:
        relation_id = str(row.get("relation_id") or "").strip()
        description = str(row.get("description") or "").strip()
        keys = [str(key).strip() for key in row.get("keys", []) or [] if str(key).strip()]
        if relation_id and description:
            results[relation_id] = (description, keys)
    return results
def build_lightrag_profiles(
    storage_dir: str | Path | None = None,
    workers: int = 5,
    resume: bool = True,
    min_llm_citations: int = 15,
    min_llm_relation_citations: int = 8
) -> dict[str, Any]:
    """Xây dựng hồ sơ Key-Value cho LightRAG chạy song song thực sự 2 luồng LLM và Offline (Fallback)."""
    root = storage_root(storage_dir)
    
    # Các file nguồn
    chunks_path = store_path("chunks", root)
    entities_path = store_path("entities", root)
    graph_path = store_path("graph", root)
    
    # Các file đích
    light_entities_path = store_path("lightrag_entities", root)
    light_relations_path = store_path("lightrag_relations", root)
    light_ent_embed_path = store_path("lightrag_entity_embeddings", root)
    light_ent_index_path = store_path("lightrag_entity_embedding_index", root)
    light_rel_embed_path = store_path("lightrag_relation_embeddings", root)
    light_rel_index_path = store_path("lightrag_relation_embedding_index", root)
    
    # Load dữ liệu đầu vào
    chunks_data = load_json(chunks_path, default=[]) or []
    entities_data = load_json(entities_path, default=[]) or []
    graph_data = load_json(graph_path, default={}) or {}
    edges_data = graph_data.get("edges", []) or []
    
    chunk_by_id = {str(c.get("chunk_id")): c for c in chunks_data if c.get("chunk_id")}
    
    # Khởi tạo API client theo llm_config.json
    config = load_llm_config(None)
    backends = config.get("backends")
    models = config.get("models")
    if isinstance(backends, list) and backends:
        config["backend"] = str(backends[0]).strip()
    if isinstance(models, list) and models:
        config["model"] = str(models[0]).strip()
    runtime = resolve_llm_runtime(config)
    client = runtime["client"]
    model_name = runtime["model"]
    backend = runtime["backend"]
    batch_size = resolve_batch_size(backend, config)
    is_mock = (client is None or backend == "mock" or not hasattr(client, "responses"))
    
    # Đọc checkpoint nếu có
    existing_entities = {}
    existing_relations = {}
    if resume:
        if light_entities_path.exists():
            existing_entities = {str(ent["name"]): ent for ent in load_json(light_entities_path, default=[]) or []}
        if light_relations_path.exists():
            existing_relations = {str(rel["relation_id"]): rel for rel in load_json(light_relations_path, default=[]) or []}
        print(f"[Resume] Đã nạp {len(existing_entities)} entity và {len(existing_relations)} relation profiles từ checkpoint cũ.")

    # Kiểm tra thư viện tqdm
    try:
        from tqdm import tqdm
        has_tqdm = True
    except ImportError:
        has_tqdm = False

    # Định nghĩa hàm lưu checkpoint an toàn (atomic write: ghi .tmp rồi rename)
    def save_entities_checkpoint(data_list):
        with save_lock:
            tmp = light_entities_path.with_suffix('.json.tmp')
            save_json(tmp, data_list)
            tmp.replace(light_entities_path)

    def save_relations_checkpoint(data_list):
        with save_lock:
            tmp = light_relations_path.with_suffix('.json.tmp')
            save_json(tmp, data_list)
            tmp.replace(light_relations_path)

    # =================================================================
    # GIAI ĐOẠN 1: PROFILE ENTITIES
    # =================================================================
    entities_to_process = []
    final_entities = []
    
    for ent in entities_data:
        name = ent.get("name") or ent.get("label")
        if not name:
            continue
        if resume and name in existing_entities:
            final_entities.append(existing_entities[name])
        else:
            entities_to_process.append(ent)
            
    # Xây dựng chỉ mục ngược từ tên thực thể sang các cạnh liên quan để tra cứu nhanh O(1)
    print("[LightRAG Profile] Đang xây dựng chỉ mục ngược cho các cạnh đồ thị...")
    edges_by_entity = defaultdict(list)
    for edge in edges_data:
        src = edge.get("source")
        tgt = edge.get("target")
        if src:
            edges_by_entity[normalize_text(src)].append(edge)
        if tgt:
            edges_by_entity[normalize_text(tgt)].append(edge)

    # Phân loại thực thể: LLM (trích dẫn >= min_llm_citations) và Offline/Fallback (trích dẫn < min_llm_citations)
    llm_entities = []
    offline_entities = []
    
    for ent in entities_to_process:
        evidence = _get_entity_evidence(ent, edges_by_entity, chunk_by_id)
        ent["_evidence_cache"] = evidence
        if len(evidence) >= min_llm_citations and not is_mock:
            llm_entities.append(ent)
        else:
            offline_entities.append(ent)
            
    print(f"\n[Phân loại Thực thể] Tổng thực thể cần chạy mới: {len(entities_to_process)}")
    print(f"  - Nhóm tóm tắt bằng LLM batch (trích dẫn >= {min_llm_citations}): {len(llm_entities)} | backend={backend} | model={model_name} | batch_size={batch_size}")
    print(f"  - Nhóm tóm tắt Offline (Fallback, trích dẫn < {min_llm_citations}): {len(offline_entities)}")
    
    if entities_to_process:
        # 1. Xử lý nhóm Offline (Fallback) trước - chạy cực nhanh đồng bộ trên luồng chính
        if offline_entities:
            pbar_off = tqdm(total=len(offline_entities), desc="Entity Profile (Offline)", unit="thực thể") if has_tqdm else None
            for idx, ent in enumerate(offline_entities, start=1):
                name = ent.get("name") or ent.get("label")
                evidence = ent.get("_evidence_cache", [])
                # Value = các đoạn evidence thật nối lại (tối đa 3 câu), KHÔNG dùng template
                # "thuộc loại X" vốn vô nghĩa cho embedding. Nếu không có evidence → để rỗng,
                # vector indexing sẽ chỉ embed tên.
                desc = " ".join(t.strip() for t in evidence[:3] if t and t.strip())

                record = {
                    "name": name,
                    "type": ent.get("type", "unknown"),
                    "description": desc,
                    "mention_count": ent.get("frequency") or ent.get("mention_count") or 1,
                    "chunk_ids": list(ent.get("chunk_ids") or [])
                }
                
                final_entities.append(record)
                if idx % 200 == 0 or idx == len(offline_entities):
                    save_entities_checkpoint(final_entities)
                    
                if pbar_off:
                    pbar_off.update(1)
            if pbar_off:
                pbar_off.close()
                
        # 2. Xử lý nhóm LLM - chạy SONG SONG qua ThreadPoolExecutor để tăng tốc API call.
        if llm_entities:
            ent_batches = [
                llm_entities[i : i + max(1, batch_size)]
                for i in range(0, len(llm_entities), max(1, batch_size))
            ]

            def _process_entity_batch(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
                try:
                    descriptions = _profile_entity_batch_llm(batch, client, model_name)
                except Exception:
                    descriptions = {}
                records = []
                for ent in batch:
                    name = ent.get("name") or ent.get("label")
                    evidence = ent.get("_evidence_cache", [])
                    # Ưu tiên mô tả LLM tổng hợp; nếu LLM lỗi → nối evidence thật (tối đa 3),
                    # KHÔNG dùng template "thuộc loại X".
                    desc = descriptions.get(str(name)) or " ".join(
                        t.strip() for t in evidence[:3] if t and t.strip()
                    )
                    records.append({
                        "name": name,
                        "type": ent.get("type", "unknown"),
                        "description": desc,
                        "mention_count": ent.get("frequency") or ent.get("mention_count") or 1,
                        "chunk_ids": list(ent.get("chunk_ids") or [])
                    })
                return records

            pbar_llm = tqdm(total=len(llm_entities), desc="Entity Profile (LLM batch)", unit="thực thể") if has_tqdm else None
            with ThreadPoolExecutor(max_workers=min(max(1, workers), len(ent_batches))) as executor:
                futures = [executor.submit(_process_entity_batch, b) for b in ent_batches]
                for done, future in enumerate(as_completed(futures), start=1):
                    records = future.result()
                    with save_lock:
                        final_entities.extend(records)
                        if pbar_llm:
                            pbar_llm.update(len(records))
                        if done % 20 == 0:
                            save_json(light_entities_path, final_entities)
            save_entities_checkpoint(final_entities)
            if pbar_llm:
                pbar_llm.close()
                
        save_entities_checkpoint(final_entities)
    else:
        save_json(light_entities_path, final_entities)

    # =================================================================
    # GIAI ĐOẠN 2: PROFILE RELATIONS
    # =================================================================
    relations_to_process = []
    final_relations = []
    
    for edge in edges_data:
        edge_id = edge.get("id")
        if not edge_id or edge.get("edge_type") != "llm_extracted":
            continue
        if resume and edge_id in existing_relations:
            final_relations.append(existing_relations[edge_id])
        else:
            relations_to_process.append(edge)
            
    # Phân loại quan hệ: LLM (từ min_llm_relation_citations evidence_texts trở lên) và Offline (ít hơn)
    llm_relations = []
    offline_relations = []
    
    for rel in relations_to_process:
        ev_texts = rel.get("evidence_texts", []) or []
        evidence_count = sum(1 for t in ev_texts if str(t).strip())
        rel["_evidence_count"] = evidence_count
        
        if evidence_count >= min_llm_relation_citations and not is_mock:
            llm_relations.append(rel)
        else:
            offline_relations.append(rel)
            
    print(f"\n[Phân loại Quan hệ] Tổng quan hệ cần chạy mới: {len(relations_to_process)}")
    print(f"  - Nhóm tóm tắt bằng LLM batch (bằng chứng >= {min_llm_relation_citations}): {len(llm_relations)} | backend={backend} | model={model_name} | batch_size={batch_size}")
    print(f"  - Nhóm tóm tắt Offline (Fallback, bằng chứng < {min_llm_relation_citations}): {len(offline_relations)}")

    if relations_to_process:
        # 1. Xử lý nhóm Offline trước
        if offline_relations:
            pbar_off = tqdm(total=len(offline_relations), desc="Relation Profile (Offline)", unit="quan hệ") if has_tqdm else None
            for idx, rel in enumerate(offline_relations, start=1):
                edge_id = rel["id"]
                source = rel.get("source", "")
                relation = rel.get("relation", "")
                target = rel.get("target", "")
                ev_texts = rel.get("evidence_texts", []) or []
                evidence = " ".join(t.strip() for t in ev_texts[:3] if t and t.strip())
                if not evidence:
                    evidence = rel.get("evidence", "").strip()

                desc = evidence if evidence else f"Mối quan hệ '{relation}' liên kết '{source}' và '{target}'."
                default_keys = [normalize_text(relation), f"{normalize_text(source)} {normalize_text(relation)}"]
                
                record = {
                    "relation_id": edge_id,
                    "source": source,
                    "relation": relation,
                    "target": target,
                    "description": desc,
                    "relation_keys": default_keys,
                    "weight": rel.get("weight", 1),
                    "evidence_chunk_ids": rel.get("evidence_chunk_ids") or rel.get("chunk_ids") or []
                }
                
                final_relations.append(record)
                if idx % 200 == 0 or idx == len(offline_relations):
                    save_relations_checkpoint(final_relations)
                    
                if pbar_off:
                    pbar_off.update(1)
            if pbar_off:
                pbar_off.close()

        # 2. Xử lý nhóm LLM - chạy SONG SONG qua ThreadPoolExecutor để tăng tốc API call.
        if llm_relations:
            rel_batches = [
                llm_relations[i : i + max(1, batch_size)]
                for i in range(0, len(llm_relations), max(1, batch_size))
            ]

            def _process_relation_batch(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
                try:
                    profiles = _profile_relation_batch_llm(batch, client, model_name)
                except Exception:
                    profiles = {}
                records = []
                for rel in batch:
                    edge_id = rel.get("id")
                    default_keys = [normalize_text(rel.get("relation", "")), f"{normalize_text(rel.get('source', ''))} {normalize_text(rel.get('relation', ''))}"]
                    desc, keys = profiles.get(str(edge_id), ("", []))
                    if not desc:
                        ev_texts = rel.get("evidence_texts", []) or []
                        evidence = " ".join(t.strip() for t in ev_texts[:3] if t and t.strip())
                        if not evidence:
                            evidence = rel.get("evidence", "").strip()
                        desc = evidence if evidence else f"Quan hệ '{rel.get('relation')}' liên kết '{rel.get('source')}' và '{rel.get('target')}'."
                    records.append({
                        "relation_id": edge_id,
                        "source": rel.get("source"),
                        "relation": rel.get("relation"),
                        "target": rel.get("target"),
                        "description": desc,
                        "relation_keys": keys or default_keys,
                        "weight": rel.get("weight", 1),
                        "evidence_chunk_ids": rel.get("evidence_chunk_ids") or rel.get("chunk_ids") or []
                    })
                return records

            pbar_llm = tqdm(total=len(llm_relations), desc="Relation Profile (LLM batch)", unit="quan hệ") if has_tqdm else None
            with ThreadPoolExecutor(max_workers=min(max(1, workers), len(rel_batches))) as executor:
                futures = [executor.submit(_process_relation_batch, b) for b in rel_batches]
                for done, future in enumerate(as_completed(futures), start=1):
                    records = future.result()
                    with save_lock:
                        final_relations.extend(records)
                        if pbar_llm:
                            pbar_llm.update(len(records))
                        if done % 20 == 0:
                            save_json(light_relations_path, final_relations)
            save_relations_checkpoint(final_relations)
            if pbar_llm:
                pbar_llm.close()
                
        save_relations_checkpoint(final_relations)
    else:
        save_json(light_relations_path, final_relations)

    # =================================================================
    # GIAI ĐOẠN 3: VECTOR INDEXING CHO KEYS
    # =================================================================
    print("\n[Vector Indexing] Đang tạo embeddings cho các Entity Keys...")
    entity_names = [str(ent["name"]) for ent in final_entities]
    # Theo paper LightRAG: vector của entity = tên + mô tả tổng hợp (description), KHÔNG chỉ tên.
    # Description (do LLM tổng hợp xuyên chunk) là phần ngữ nghĩa giúp khớp truy vấn tốt hơn.
    entity_embed_texts = []
    for ent in final_entities:
        name = str(ent.get("name") or "")
        desc = str(ent.get("description") or "").strip()
        entity_embed_texts.append(f"{name}\n{desc}" if desc else name)

    entity_embeddings = []
    if entity_names:
        try:
            entity_embeddings = encode_texts(entity_embed_texts)
            ent_matrix = np.asarray(entity_embeddings, dtype=np.float32)
            np.save(light_ent_embed_path, ent_matrix)

            ent_type_lookup = {str(e["name"]): e.get("type", "unknown") for e in final_entities}
            ent_index = []
            for idx, name in enumerate(entity_names):
                ent_index.append({
                    "row": idx,
                    "name": name,
                    "type": existing_entities.get(name, {}).get("type", "unknown") if name in existing_entities else ent_type_lookup.get(name, "unknown")
                })
            save_json(light_ent_index_path, ent_index)
            print(f"[Vector Indexing] Đã embed {len(entity_names)} entity keys thành công.")
        except Exception as e:
            print(f"[Vector Indexing Lỗi] Không thể tạo embeddings cho entity keys: {e}")
            np.save(light_ent_embed_path, np.empty((0, 0), dtype=np.float32))
            save_json(light_ent_index_path, [])
            
    print("\n[Vector Indexing] Đang tạo embeddings cho các Relation Keys...")
    relation_keys_to_embed = []
    relation_mapping = []
    # Theo paper LightRAG: vector của relation = keyword + cặp entity + mô tả tổng hợp.
    # Ghép thêm description để khớp ngữ nghĩa high-level, không chỉ chuỗi tên + key.
    for rel in final_relations:
        rel_id = rel["relation_id"]
        desc = str(rel.get("description") or "").strip()
        for key in rel.get("relation_keys", []):
            if key and key.strip():
                formatted_key = f"{rel['source']} {rel['relation']} {rel['target']} :: {key}"
                if desc:
                    formatted_key = f"{formatted_key}\n{desc}"
                relation_keys_to_embed.append(formatted_key)
                relation_mapping.append({
                    "relation_id": rel_id,
                    "key": key
                })
                
    if relation_keys_to_embed:
        try:
            relation_embeddings = encode_texts(relation_keys_to_embed)
            rel_matrix = np.asarray(relation_embeddings, dtype=np.float32)
            np.save(light_rel_embed_path, rel_matrix)
            
            rel_index = []
            for idx, mapping in enumerate(relation_mapping):
                rel_index.append({
                    "row": idx,
                    "relation_id": mapping["relation_id"],
                    "key": mapping["key"]
                })
            save_json(light_rel_index_path, rel_index)
            print(f"[Vector Indexing] Đã embed {len(relation_keys_to_embed)} relation keys thành công.")
        except Exception as e:
            print(f"[Vector Indexing Lỗi] Không thể tạo embeddings cho relation keys: {e}")
            np.save(light_rel_embed_path, np.empty((0, 0), dtype=np.float32))
            save_json(light_rel_index_path, [])
            
    return {
        "num_entities": len(final_entities),
        "num_relations": len(final_relations),
        "entity_index_path": str(light_ent_index_path),
        "relation_index_path": str(light_rel_index_path)
    }
