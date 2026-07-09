from __future__ import annotations

"""RAPTOR retrieval (Sarthi et al., 2024) — khâu TRUY VẤN.

Đây là phần bổ sung để RAPTOR thực sự dùng được lúc query (trước đây chỉ có
leaf_builder + tree_builder ở khâu index-time, KHÔNG có retriever nên artifact
RAPTOR bị bỏ không).

Hai cơ chế retrieval theo đúng paper gốc:

  retrieve_raptor              — Collapsed tree (gộp mọi node mọi tầng → cosine → top-k)
  retrieve_raptor_traversal    — Tree traversal (duyệt tham lam từ root xuống leaf)

Collapsed tree mạnh nhất về độ phủ, phù hợp câu hỏi cần cả chi tiết lẫn khái quát.
Tree traversal ưu việt ở cây lớn: mỗi tầng chọn top-k node, đi xuống con của chúng,
lặp đến leaf — giảm số node phải xét, tận dụng cấu trúc phân cấp.

Tái dùng artifact đã build sẵn (KHÔNG embed lại corpus):
  - storage/stores/raptor/raptor_node_store.json     (node mọi tầng, có child_ids/parent_id)
  - storage/stores/raptor/raptor_embeddings.npy      (vector từng node)
  - storage/stores/raptor/raptor_embedding_index.json (row -> node_id)
  - storage/stores/raptor/raptor_tree.json            (root_node_ids, levels, ...)
  - storage/stores/documents/chunk_store.json         (text gốc cho leaf)
"""

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from ..common.storage_paths import store_path, storage_root, trace_path
from ..common.utils import append_jsonl, load_json, shorten_text
from ..embedding.embedding_model import (
    encode_texts,
    resolve_embedding_backend,
    resolve_embedding_model_name,
)


PREVIEW_LIMIT = 500
DEFAULT_TRAVERSAL_BRANCHES = 3   # Mỗi tầng giữ top-k node để đi xuống con


def raptor_paths(storage_dir: str | Path | None = None) -> dict[str, Path]:
    root = storage_root(storage_dir)
    return {
        "storage_dir": root,
        "chunks": store_path("chunks", root),
        "raptor_nodes": store_path("raptor_nodes", root),
        "raptor_embeddings": store_path("raptor_embeddings", root),
        "raptor_embedding_index": store_path("raptor_embedding_index", root),
        "raptor_tree": store_path("raptor_tree", root),
        "retrieval_trace": trace_path("retrieval_trace.jsonl", root),
    }


def _empty_result(query: str, mode: str, reason: str) -> dict[str, Any]:
    return {
        "rag_type": "RAPTOR",
        "query": query,
        "mode": mode,
        "backend": "raptor",
        "retrieved_chunks": [],
        "context": "",
        "trace": [{"query": query, "mode": mode, "status": "empty", "reason": reason}],
    }


def _node_text(
    node: dict[str, Any],
    chunk_by_id: dict[str, dict[str, Any]],
    max_leaf_chunks: int = 2,
) -> str:
    """Leaf (summary rỗng) trả text chunk gốc; node trong trả summary của cụm."""
    summary = str(node.get("summary") or "").strip()
    if summary:
        return summary
    parts = []
    for chunk_id in node.get("source_chunk_ids", []) or []:
        text = str(chunk_by_id.get(str(chunk_id), {}).get("text") or "").strip()
        if text:
            parts.append(text)
            if len(parts) >= max_leaf_chunks:
                break
    return " ".join(parts)


# ──────────────────────────── COLLAPSED TREE ────────────────────────────

def retrieve_raptor(
    query: str,
    top_k: int = 5,
    storage_dir: str | Path | None = None,
    levels: list[int] | None = None,
) -> dict[str, Any]:
    """Truy xuất RAPTOR theo collapsed-tree.

    Gộp toàn bộ node ở MỌI tầng vào một mặt phẳng, tính cosine giữa query và tất
    cả node, rồi lấy top-k. Đây là biến thể mặc định, mạnh nhất về độ phủ.

    Args:
        query: câu hỏi người dùng.
        top_k: số node trả về.
        storage_dir: thư mục storage (mặc định storage/).
        levels: nếu truyền, chỉ xét các tầng trong danh sách (vd [0] = chỉ leaf,
            [1, 2, 3] = chỉ các tầng summary). Mặc định None = gộp toàn bộ tầng.

    Returns:
        dict cùng khuôn với các retriever khác.
    """
    mode = "collapsed_tree"
    paths = raptor_paths(storage_dir)
    guard = _validate_artifacts(paths)
    if guard:
        return guard

    matrix = np.load(paths["raptor_embeddings"])
    nodes = load_json(paths["raptor_nodes"], default=[]) or []
    index = load_json(paths["raptor_embedding_index"], default=[]) or []
    chunks = load_json(paths["chunks"], default=[]) or []
    node_by_id, chunk_by_id, row_to_node = _index_nodes(nodes, index, chunks, matrix)
    if row_to_node is None:
        return _empty_result(query, mode, "Không khớp được row embedding với node RAPTOR.")

    backend, model_name, query_vector = _encode_query(query, matrix)
    if query_vector is None:
        return _empty_result(
            query, mode,
            "Không sinh được embedding cho query (thiếu API key hoặc backend không khả dụng).",
        )
    if query_vector.shape[0] != matrix.shape[1]:
        return _empty_result(
            query, mode,
            f"Dim query ({query_vector.shape[0]}) khác dim RAPTOR ({matrix.shape[1]}). "
            "Kiểm tra EMBEDDING_BACKEND/model có khớp lúc build không.",
        )

    scores = cosine_similarity(query_vector.reshape(1, -1), matrix).ravel()
    order = np.argsort(scores)[::-1]

    level_filter = set(levels) if levels else None
    selected = _collect_nodes(
        order, scores, row_to_node, chunk_by_id, level_filter, top_k,
    )

    return _format_result(query, mode, backend, model_name, matrix, selected, level_filter, paths)


# ──────────────────────────── TREE TRAVERSAL ────────────────────────────

def retrieve_raptor_traversal(
    query: str,
    top_k: int = 5,
    storage_dir: str | Path | None = None,
    branches_per_level: int = DEFAULT_TRAVERSAL_BRANCHES,
) -> dict[str, Any]:
    """Truy xuất RAPTOR theo tree-traversal (duyệt tham lam từ root xuống leaf).

    Thuật toán:
      1. Bắt đầu từ các root node (tầng cao nhất).
      2. Cosine query với các node hiện tại → chọn top-K' node (K' = branches_per_level).
      3. Với mỗi node được chọn: nếu là leaf → giữ lại; nếu không → đưa tất cả con
         vào tập ứng viên cho vòng lặp sau.
      4. Lặp cho đến khi tập ứng viên rỗng.
      5. Lấy top-K node từ tập đã chọn (sau khi đã traverse hết), ưu tiên leaf
         (level thấp được bonus nhẹ để khuyến khích chi tiết).

    Tree traversal tận dụng cấu trúc phân cấp để khoanh vùng, giảm số node phải
    cosine so với collapsed tree. Phù hợp cây rất lớn.

    Args:
        query: câu hỏi người dùng.
        top_k: số node cuối cùng trả về.
        storage_dir: thư mục storage.
        branches_per_level: số node giữ lại mỗi tầng (beam width). Mặc định 3.

    Returns:
        dict cùng khuôn với các retriever khác.
    """
    mode = "tree_traversal"
    paths = raptor_paths(storage_dir)
    guard = _validate_artifacts(paths)
    if guard:
        guard["mode"] = mode
        return guard

    matrix = np.load(paths["raptor_embeddings"])
    nodes = load_json(paths["raptor_nodes"], default=[]) or []
    index = load_json(paths["raptor_embedding_index"], default=[]) or []
    chunks = load_json(paths["chunks"], default=[]) or []
    tree = load_json(paths["raptor_tree"], default={}) or {}
    node_by_id, chunk_by_id, row_to_node = _index_nodes(nodes, index, chunks, matrix)
    if row_to_node is None:
        return _empty_result(query, mode, "Không khớp được row embedding với node RAPTOR.")

    # Xác định node gốc (tầng cao nhất). Ưu tiên raptor_tree.json → fallback node không có parent.
    root_ids = list(tree.get("root_node_ids", []) or [])
    if not root_ids:
        max_level = max(int(n.get("level", 0)) for n in nodes)
        root_ids = [
            str(n.get("node_id") or "")
            for n in nodes
            if int(n.get("level", 0)) == max_level and n.get("node_id")
        ]
    if not root_ids:
        return _empty_result(query, mode, "Không xác định được root node của cây RAPTOR.")

    # Xây child map: parent -> list[child node].  Dựa trên parent_id của mỗi node.
    parent_map: dict[str, list[dict[str, Any]]] = {}
    node_level: dict[str, int] = {}
    for node in nodes:
        nid = str(node.get("node_id") or "")
        if not nid:
            continue
        node_level[nid] = int(node.get("level", 0))
        pid = str(node.get("parent_id") or "")
        if pid:
            parent_map.setdefault(pid, []).append(node)

    backend, model_name, query_vector = _encode_query(query, matrix)
    if query_vector is None or query_vector.shape[0] != matrix.shape[1]:
        return _empty_result(
            query, mode,
            f"Không sinh được embedding hợp lệ (dim query={getattr(query_vector, 'shape', '?')}).",
        )

    # --- Traversal tham lam ---
    selected: list[tuple[int, float, dict[str, Any]]] = []   # (row, score, node)
    visited: set[str] = set()                                   # node_id đã cosine rồi

    candidate_ids: set[str] = set()
    for rid in root_ids:
        if rid in node_by_id:
            candidate_ids.add(rid)

    while candidate_ids:
        # Cosine mọi ứng viên hiện tại
        cand_rows = []
        for cid in candidate_ids:
            node = node_by_id.get(cid)
            if node is None:
                continue
            row = int(node.get("embedding_row", -1))
            if row < 0 or row >= matrix.shape[0]:
                continue
            cand_rows.append(row)
            visited.add(cid)

        if not cand_rows:
            break

        cand_matrix = matrix[cand_rows]
        cand_scores = cosine_similarity(query_vector.reshape(1, -1), cand_matrix).ravel()
        scored = sorted(zip(cand_rows, cand_scores), key=lambda x: x[1], reverse=True)

        # Giữ lại top branches_per_level
        kept = scored[:max(1, branches_per_level)]

        next_candidates: set[str] = set()
        for row, score in kept:
            node = row_to_node.get(row)
            if node is None:
                continue
            level = int(node.get("level", 0))
            # Leaf (level 0) → giữ lại; node trong → đưa con vào vòng sau
            if level == 0:
                selected.append((row, score, node))
            else:
                nid = str(node.get("node_id") or "")
                children = parent_map.get(nid, [])
                for child in children:
                    cid = str(child.get("node_id") or "")
                    if cid and cid not in visited and cid in node_by_id:
                        next_candidates.add(cid)

        candidate_ids = next_candidates

    # Paper RAPTOR (tree traversal) xếp hạng node THUẦN theo cosine, không thiên vị
    # leaf. Bỏ bonus +0.03 cũ để đúng paper — node tầng nào điểm cao thì xếp trước.
    selected.sort(key=lambda item: item[1], reverse=True)

    # Gom thành kết quả cuối
    result_nodes: list[dict[str, Any]] = []
    for rank, (row, score, node) in enumerate(selected, start=1):
        text = _node_text(node, chunk_by_id)
        if not text:
            continue
        level = int(node.get("level", 0))
        node_kind = "leaf" if level == 0 else f"summary_L{level}"
        preview = shorten_text(text, PREVIEW_LIMIT)
        result_nodes.append({
            "rank": rank,
            "score": round(float(score), 6),
            "row": int(row),
            "chunk_id": str(node.get("node_id") or ""),
            "doc_id": str(node.get("doc_id") or ""),
            "doc_title": str(node.get("doc_title") or "") or f"RAPTOR {node_kind}",
            "section_title": str(node.get("section_title") or "")
            or (f"Tóm tắt cụm RAPTOR tầng {level}" if level else ""),
            "level": level,
            "node_kind": node_kind,
            "source_chunk_ids": list(node.get("source_chunk_ids") or []),
            "text": text,
            "preview": preview,
            "text_preview": preview,
            "score_breakdown": {"raptor_cosine": round(float(score), 6)},
        })
        if len(result_nodes) >= top_k:
            break

    context = "\n\n".join(
        f"[{row['chunk_id']} | {row['node_kind']}] {row['doc_title']} :: {row['section_title']}\n{row['text']}"
        for row in result_nodes
    )

    all_levels = sorted({int(n.get("level", 0)) for n in nodes})
    trace = {
        "query": query,
        "mode": f"raptor_{mode}",
        "embedding_backend": backend,
        "model_name": model_name,
        "top_k": top_k,
        "branches_per_level": branches_per_level,
        "root_node_ids": root_ids[:10],
        "tree_levels": all_levels,
        "traversed_node_count": len(visited),
        "selected_nodes": [
            {"rank": row["rank"], "node_id": row["chunk_id"], "level": row["level"], "score": row["score"]}
            for row in result_nodes
        ],
    }
    append_jsonl(paths["retrieval_trace"], trace)

    return {
        "rag_type": "RAPTOR",
        "query": query,
        "mode": mode,
        "backend": "raptor_tree_traversal",
        "model_name": model_name,
        "retrieved_chunks": result_nodes,
        "context": context,
        "trace": [trace],
    }


# ──────────────────────────── HELPERS CHUNG ────────────────────────────

def _validate_artifacts(paths: dict[str, Path]) -> dict[str, Any] | None:
    if not paths["raptor_embeddings"].exists() or not paths["raptor_nodes"].exists():
        return _empty_result(
            "", "collapsed_tree",
            "Thiếu artifact RAPTOR. Hãy chạy build_raptor_leaves.py rồi build_raptor_tree.py.",
        )
    matrix = np.load(paths["raptor_embeddings"])
    if matrix.ndim != 2 or matrix.size == 0:
        return _empty_result(
            "", "collapsed_tree",
            f"raptor_embeddings.npy không hợp lệ (shape={matrix.shape}).",
        )
    return None


def _index_nodes(
    nodes: list[dict[str, Any]],
    index: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    matrix: np.ndarray,
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[int, dict[str, Any]] | None,
]:
    node_by_id = {
        str(n.get("node_id")): n
        for n in nodes if isinstance(n, dict) and n.get("node_id")
    }
    chunk_by_id = {
        str(c.get("chunk_id")): c
        for c in chunks if isinstance(c, dict) and c.get("chunk_id")
    }

    row_to_node: dict[int, dict[str, Any]] = {}
    if isinstance(index, list) and len(index) == matrix.shape[0]:
        for rec in index:
            if not isinstance(rec, dict):
                continue
            row = rec.get("row")
            nid = str(rec.get("node_id") or "")
            if row is not None and nid in node_by_id:
                row_to_node[int(row)] = node_by_id[nid]
    if not row_to_node:
        for node in nodes:
            if not isinstance(node, dict):
                continue
            row = node.get("embedding_row")
            if row is not None and 0 <= int(row) < matrix.shape[0]:
                row_to_node[int(row)] = node
    return node_by_id, chunk_by_id, (row_to_node if row_to_node else None)


def _encode_query(
    query: str,
    matrix: np.ndarray,
) -> tuple[str, str, np.ndarray | None]:
    backend = resolve_embedding_backend()
    model_name = resolve_embedding_model_name(backend)
    encoded = encode_texts([query], backend=backend, model_name=model_name)
    if not encoded:
        return backend, model_name, None
    return backend, model_name, np.asarray(encoded[0], dtype=np.float32)


def _collect_nodes(
    order: np.ndarray,
    scores: np.ndarray,
    row_to_node: dict[int, dict[str, Any]],
    chunk_by_id: dict[str, dict[str, Any]],
    level_filter: set[int] | None,
    top_k: int,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for row_idx in order:
        node = row_to_node.get(int(row_idx))
        if node is None:
            continue
        level = int(node.get("level", 0))
        if level_filter is not None and level not in level_filter:
            continue
        text = _node_text(node, chunk_by_id)
        if not text:
            continue
        rank = len(result) + 1
        preview = shorten_text(text, PREVIEW_LIMIT)
        node_kind = "leaf" if level == 0 else f"summary_L{level}"
        result.append({
            "rank": rank,
            "score": round(float(scores[row_idx]), 6),
            "row": int(row_idx),
            "chunk_id": str(node.get("node_id") or ""),
            "doc_id": str(node.get("doc_id") or ""),
            "doc_title": str(node.get("doc_title") or "") or f"RAPTOR {node_kind}",
            "section_title": str(node.get("section_title") or "")
            or (f"Tóm tắt cụm RAPTOR tầng {level}" if level else ""),
            "level": level,
            "node_kind": node_kind,
            "source_chunk_ids": list(node.get("source_chunk_ids") or []),
            "text": text,
            "preview": preview,
            "text_preview": preview,
            "score_breakdown": {"raptor_cosine": round(float(scores[row_idx]), 6)},
        })
        if len(result) >= top_k:
            break
    return result


def _format_result(
    query: str,
    mode: str,
    backend: str,
    model_name: str,
    matrix: np.ndarray,
    selected: list[dict[str, Any]],
    level_filter: set[int] | None,
    paths: dict[str, Path],
) -> dict[str, Any]:
    context = "\n\n".join(
        f"[{row['chunk_id']} | {row['node_kind']}] {row['doc_title']} :: {row['section_title']}\n{row['text']}"
        for row in selected
    )
    trace = {
        "query": query,
        "mode": f"raptor_{mode}",
        "embedding_backend": backend,
        "model_name": model_name,
        "top_k": len(selected),
        "levels": sorted(level_filter) if level_filter else "all",
        "node_count": matrix.shape[0],
        "selected_nodes": [
            {"rank": row["rank"], "node_id": row["chunk_id"], "level": row["level"], "score": row["score"]}
            for row in selected
        ],
    }
    append_jsonl(paths["retrieval_trace"], trace)
    return {
        "rag_type": "RAPTOR",
        "query": query,
        "mode": mode,
        "backend": "raptor",
        "model_name": model_name,
        "retrieved_chunks": selected,
        "context": context,
        "trace": [trace],
    }
