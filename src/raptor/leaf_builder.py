from __future__ import annotations

"""RAPTOR node schema và leaf-layer builder (khâu XỬ LÝ DỮ LIỆU).

Đây là bước chuẩn bị dữ liệu cho RAPTOR (Sarthi et al., 2024) — chỉ dựng **leaf
layer (level 0)** từ chunk + embedding sẵn có, đúng schema để tree builder
(cluster → summarize bằng LLM) dùng ở bước sau.

Tái dùng artifact đã có, KHÔNG embed lại:
  - storage/stores/documents/chunk_store.json   (text + metadata của chunk)
  - storage/stores/naive_rag/embeddings.npy     (vector từng chunk)
  - storage/stores/naive_rag/embedding_index.json (ánh xạ row -> chunk_id)

Output (khớp plan section 8.2):
  - storage/stores/raptor/raptor_node_store.json  : list node có schema chuẩn
  - storage/stores/raptor/raptor_embeddings.npy   : ma trận embedding của node
  - storage/stores/raptor/raptor_embedding_index.json : ánh xạ row -> node_id

Schema mỗi node:
  node_id, level, parent_id, child_ids, summary, source_chunk_ids,
  embedding_row, token_count, doc_id, doc_title, section_title
"""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..common.storage_paths import ensure_storage_layout, store_path
from ..common.utils import load_json, save_json


@dataclass
class RaptorNode:
    node_id: str
    level: int
    parent_id: str | None
    child_ids: list[str]
    summary: str
    source_chunk_ids: list[str]
    embedding_row: int
    token_count: int
    doc_id: str = ""
    doc_title: str = ""
    section_title: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _count_tokens(text: str) -> int:
    """Đếm token bằng tiktoken nếu có; nếu không thì xấp xỉ theo số từ."""
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return int(len((text or "").split()) * 1.3)


def _load_chunk_lookup(storage_dir: str | Path | None) -> dict[str, dict[str, Any]]:
    rows = load_json(store_path("chunks", storage_dir), default=[]) or []
    lookup: dict[str, dict[str, Any]] = {}
    for chunk in rows:
        if isinstance(chunk, dict) and chunk.get("chunk_id"):
            lookup[str(chunk["chunk_id"])] = chunk
    return lookup


def build_raptor_leaf_layer(storage_dir: str | Path | None = None) -> dict[str, Any]:
    """Dựng leaf layer (level 0) cho RAPTOR từ chunk + embedding sẵn có."""
    ensure_storage_layout(storage_dir)

    # 1. Nạp ánh xạ embedding row -> chunk (giữ đúng thứ tự row của embeddings.npy)
    embedding_index = load_json(store_path("embedding_index", storage_dir), default=[]) or []
    if not isinstance(embedding_index, list) or not embedding_index:
        raise FileNotFoundError(
            "Thiếu embedding_index.json. Chạy build_embeddings.py trước khi dựng leaf RAPTOR."
        )

    matrix_path = store_path("embeddings", storage_dir)
    if not matrix_path.exists():
        raise FileNotFoundError(
            f"Thiếu embeddings.npy tại {matrix_path}. Chạy build_embeddings.py trước."
        )
    chunk_matrix = np.load(matrix_path)
    if chunk_matrix.ndim != 2:
        raise ValueError(f"embeddings.npy phải là ma trận 2D, hiện shape {chunk_matrix.shape}.")

    chunk_lookup = _load_chunk_lookup(storage_dir)

    # 2. Mỗi chunk -> một leaf node; embedding của leaf = đúng row của chunk đó.
    nodes: list[RaptorNode] = []
    leaf_vectors: list[np.ndarray] = []
    skipped = 0

    for record in embedding_index:
        if not isinstance(record, dict):
            continue
        src_row = record.get("row")
        chunk_id = str(record.get("chunk_id", "")).strip()
        if src_row is None or not chunk_id:
            skipped += 1
            continue
        if not (0 <= int(src_row) < chunk_matrix.shape[0]):
            skipped += 1
            continue

        chunk = chunk_lookup.get(chunk_id, {})
        text = str(chunk.get("text") or "")
        new_row = len(nodes)  # row trong ma trận RAPTOR mới (liên tục từ 0)

        nodes.append(
            RaptorNode(
                node_id=f"raptor_L0_{new_row:05d}",
                level=0,
                parent_id=None,
                child_ids=[],
                summary="",  # leaf giữ text gốc; summary để trống, parent mới có summary
                source_chunk_ids=[chunk_id],
                embedding_row=new_row,
                token_count=_count_tokens(text),
                doc_id=str(record.get("doc_id") or chunk.get("doc_id", "")),
                doc_title=str(record.get("doc_title") or chunk.get("doc_title", "")),
                section_title=str(record.get("section_title") or chunk.get("section_title", "")),
            )
        )
        leaf_vectors.append(chunk_matrix[int(src_row)])

    if not nodes:
        raise RuntimeError("Không dựng được leaf node nào — kiểm tra chunk_store và embedding_index.")

    leaf_matrix = np.asarray(leaf_vectors, dtype=np.float32)

    # 3. Ghi artifact theo đúng layout storage (raptor/)
    node_records = [node.to_dict() for node in nodes]
    embedding_records = [
        {
            "row": node.embedding_row,
            "node_id": node.node_id,
            "level": node.level,
            "source_chunk_ids": node.source_chunk_ids,
            "doc_id": node.doc_id,
        }
        for node in nodes
    ]

    save_json(store_path("raptor_nodes", storage_dir), node_records)
    save_json(store_path("raptor_embedding_index", storage_dir), embedding_records)
    np.save(store_path("raptor_embeddings", storage_dir), leaf_matrix)

    return {
        "leaf_count": len(nodes),
        "skipped": skipped,
        "embedding_dim": int(leaf_matrix.shape[1]) if leaf_matrix.size else 0,
        "node_store_path": str(store_path("raptor_nodes", storage_dir)),
        "embeddings_path": str(store_path("raptor_embeddings", storage_dir)),
        "embedding_index_path": str(store_path("raptor_embedding_index", storage_dir)),
    }
