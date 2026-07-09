from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import KMeans

from ..common.storage_paths import ensure_storage_layout, store_path, trace_path
from ..common.utils import append_jsonl, load_json, save_json, shorten_text
from ..common.llm_service import create_with_fallback
from ..metadata_enrichment.llm_client import load_llm_config, resolve_batch_size, resolve_llm_runtime
from .leaf_builder import RaptorNode, _count_tokens


DEFAULT_MAX_LEVELS = 3
DEFAULT_MAX_CHILDREN = 8


def _choose_runtime(config_path: str | Path | None = None) -> tuple[Any, str, str, int, int, float]:
    config = load_llm_config(config_path)
    backends = config.get("backends")
    models = config.get("models")
    if isinstance(backends, list) and backends:
        config["backend"] = str(backends[0]).strip()
    if isinstance(models, list) and models:
        config["model"] = str(models[0]).strip()
    runtime = resolve_llm_runtime(config)
    backend = str(runtime.get("backend") or config.get("backend") or "mock")
    model = str(runtime.get("model") or config.get("model") or "")
    batch_size = resolve_batch_size(backend, config)
    max_output_tokens = int(config.get("max_output_tokens") or 700)
    temperature = float(config.get("temperature") or 0)
    return runtime.get("client"), backend, model, batch_size, max_output_tokens, temperature


def _chunk_lookup(storage_dir: str | Path | None) -> dict[str, dict[str, Any]]:
    chunks = load_json(store_path("chunks", storage_dir), default=[]) or []
    return {
        str(chunk.get("chunk_id") or ""): chunk
        for chunk in chunks
        if isinstance(chunk, dict) and chunk.get("chunk_id")
    }


def _node_lookup(nodes: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(node.get("node_id") or ""): node for node in nodes if str(node.get("node_id") or "")}


def _source_text(node: dict[str, Any], chunk_by_id: dict[str, dict[str, Any]], limit: int = 900) -> str:
    if node.get("summary"):
        return shorten_text(str(node.get("summary") or ""), limit)
    parts = []
    for chunk_id in node.get("source_chunk_ids", []) or []:
        text = str(chunk_by_id.get(str(chunk_id), {}).get("text") or "")
        if text:
            parts.append(shorten_text(text, 450))
        if len(parts) >= 2:
            break
    return shorten_text(" ".join(parts), limit)


def _extractive_cluster_summary(child_nodes: list[dict[str, Any]], chunk_by_id: dict[str, dict[str, Any]]) -> str:
    snippets = [_source_text(node, chunk_by_id, 350) for node in child_nodes[:5]]
    return shorten_text(" ".join(snippet for snippet in snippets if snippet), 1200)


def _cluster_payload(cluster_id: str, child_nodes: list[dict[str, Any]], chunk_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        "cluster_id": cluster_id,
        "children": [
            {
                "node_id": node.get("node_id", ""),
                "level": node.get("level", 0),
                "doc_title": node.get("doc_title", ""),
                "section_title": node.get("section_title", ""),
                "text": _source_text(node, chunk_by_id),
            }
            for node in child_nodes[:DEFAULT_MAX_CHILDREN]
        ],
    }


def _batch_prompt(payloads: list[dict[str, Any]]) -> str:
    return json.dumps({"results": payloads}, ensure_ascii=False, indent=2)


def _batch_instructions() -> str:
    return (
        "You summarize RAPTOR clusters for a retrieval index.\n"
        "Use only the provided child node texts.\n"
        "Return JSON with a results array. Each item must contain cluster_id and summary.\n"
        "Each summary must be 3-5 concise sentences and preserve important entities, obligations, risks, products, and relationships.\n"
    )


def _parse_batch_summary(raw_text: str) -> dict[str, str]:
    text = raw_text.strip()
    if text.startswith("```json"):
        text = text[7:]
    if text.endswith("```"):
        text = text[:-3]
    parsed = json.loads(text.strip())
    items = parsed.get("results", []) if isinstance(parsed, dict) else []
    results: dict[str, str] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        cluster_id = str(item.get("cluster_id") or "").strip()
        summary = str(item.get("summary") or "").strip()
        if cluster_id and summary:
            results[cluster_id] = summary
    return results


def _summarize_clusters(
    clusters: list[tuple[str, list[dict[str, Any]]]],
    chunk_by_id: dict[str, dict[str, Any]],
    client: Any,
    model: str,
    batch_size: int,
    max_output_tokens: int,
    temperature: float,
) -> dict[str, str]:
    summaries: dict[str, str] = {}
    if client is None or not hasattr(client, "responses"):
        for cluster_id, child_nodes in clusters:
            summaries[cluster_id] = _extractive_cluster_summary(child_nodes, chunk_by_id)
        return summaries

    for index in range(0, len(clusters), max(1, batch_size)):
        batch = clusters[index : index + max(1, batch_size)]
        payloads = [_cluster_payload(cluster_id, child_nodes, chunk_by_id) for cluster_id, child_nodes in batch]
        try:
            raw_text, _mu, _err = create_with_fallback(
                client,
                primary_model=model,
                label="RAPTOR-summary",
                require_nonempty=False,
                instructions=_batch_instructions(),
                input=_batch_prompt(payloads),
                max_output_tokens=max(max_output_tokens, 320 * len(batch)),
                temperature=temperature,
            )
            parsed = _parse_batch_summary(str(raw_text or ""))
        except Exception:
            parsed = {}
        for cluster_id, child_nodes in batch:
            summaries[cluster_id] = parsed.get(cluster_id) or _extractive_cluster_summary(child_nodes, chunk_by_id)
    return summaries


def _reduce_dim_umap(matrix: np.ndarray) -> np.ndarray:
    """Giảm chiều bằng UMAP trước khi gom cụm (RAPTOR paper). Optional — nếu umap-learn
    không cài hoặc quá ít điểm thì trả nguyên ma trận."""
    n = matrix.shape[0]
    if n <= 3:
        return matrix
    try:
        import umap  # type: ignore
    except Exception:
        return matrix
    n_components = min(10, n - 2)
    n_neighbors = min(15, n - 1)
    try:
        reducer = umap.UMAP(n_components=n_components, n_neighbors=n_neighbors, metric="cosine", random_state=42)
        return reducer.fit_transform(matrix)
    except Exception:
        return matrix


def _gmm_optimal_components(matrix: np.ndarray, max_components: int) -> int:
    """Chọn số cluster tối ưu bằng BIC (RAPTOR paper) thay vì cố định."""
    from sklearn.mixture import GaussianMixture

    max_k = max(1, min(max_components, matrix.shape[0]))
    if max_k == 1:
        return 1
    best_k, best_bic = 1, float("inf")
    for k in range(1, max_k + 1):
        try:
            gmm = GaussianMixture(n_components=k, random_state=42, covariance_type="full", reg_covar=1e-5)
            gmm.fit(matrix)
            bic = gmm.bic(matrix)
        except Exception:
            continue
        if bic < best_bic:
            best_bic, best_k = bic, k
    return best_k


def _cluster_indices(matrix: np.ndarray, max_children: int) -> list[list[int]]:
    """Gom cụm theo RAPTOR paper: UMAP giảm chiều → GMM soft-clustering (BIC chọn số cụm).

    Soft-clustering: một node có thể thuộc NHIỀU cụm (prob >= threshold) — đúng tinh thần
    paper (một đoạn liên quan nhiều chủ đề). Fallback KMeans nếu GMM lỗi.
    """
    n_items = matrix.shape[0]
    if n_items <= max_children:
        return [list(range(n_items))]

    target_clusters = max(2, math.ceil(n_items / max_children))
    reduced = _reduce_dim_umap(matrix)

    try:
        from sklearn.mixture import GaussianMixture

        n_components = _gmm_optimal_components(reduced, max_components=min(target_clusters * 2, n_items - 1))
        n_components = max(target_clusters, n_components)
        gmm = GaussianMixture(n_components=n_components, random_state=42, covariance_type="full", reg_covar=1e-5)
        gmm.fit(reduced)
        probs = gmm.predict_proba(reduced)
        # Soft-assign: node vào mọi cụm có prob >= threshold; tối thiểu vào cụm prob cao nhất.
        threshold = max(0.10, 1.0 / (n_components * 2))
        groups: list[list[int]] = [[] for _ in range(n_components)]
        for idx in range(n_items):
            row = probs[idx]
            assigned = [c for c in range(n_components) if row[c] >= threshold]
            if not assigned:
                assigned = [int(np.argmax(row))]
            for c in assigned:
                groups[c].append(idx)
        groups = [g for g in groups if g]
        if groups:
            return groups
    except Exception:
        pass

    # Fallback: KMeans hard-clustering (như cũ) nếu GMM/UMAP không khả dụng.
    n_clusters = max(1, math.ceil(n_items / max_children))
    if n_clusters >= n_items:
        return [[index] for index in range(n_items)]
    labels = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit_predict(matrix)
    groups = []
    for label in sorted(set(int(value) for value in labels)):
        groups.append([index for index, value in enumerate(labels) if int(value) == label])
    return [group for group in groups if group]


def build_raptor_tree(
    storage_dir: str | Path | None = None,
    config_path: str | Path | None = None,
    max_levels: int = DEFAULT_MAX_LEVELS,
    max_children: int = DEFAULT_MAX_CHILDREN,
) -> dict[str, Any]:
    ensure_storage_layout(storage_dir)
    node_path = store_path("raptor_nodes", storage_dir)
    embedding_path = store_path("raptor_embeddings", storage_dir)
    if not node_path.exists() or not embedding_path.exists():
        raise FileNotFoundError("Thiếu RAPTOR leaf artifacts. Chạy build_raptor_leaves.py trước.")

    nodes = load_json(node_path, default=[]) or []
    if not isinstance(nodes, list) or not nodes:
        raise RuntimeError("raptor_node_store.json không có node hợp lệ.")
    matrix = np.load(embedding_path)
    if matrix.ndim != 2:
        raise ValueError(f"raptor_embeddings.npy phải là ma trận 2D, hiện shape={matrix.shape}.")

    client, backend, model, batch_size, max_output_tokens, temperature = _choose_runtime(config_path)
    chunk_by_id = _chunk_lookup(storage_dir)
    all_nodes = [dict(node) for node in nodes if isinstance(node, dict)]
    all_vectors = [np.asarray(row, dtype=np.float32) for row in matrix]
    current_node_ids = [str(node.get("node_id") or "") for node in all_nodes if str(node.get("node_id") or "")]
    current_matrix = matrix.copy()
    created_by_level: dict[int, int] = {0: len(current_node_ids)}
    trace = trace_path("raptor_tree_trace.jsonl", storage_dir)

    for level in range(1, max_levels + 1):
        if len(current_node_ids) <= 1:
            break
        groups = _cluster_indices(current_matrix, max_children=max_children)
        if len(groups) <= 1 and len(current_node_ids) <= max_children:
            break

        lookup = _node_lookup(all_nodes)
        cluster_specs: list[tuple[str, list[dict[str, Any]]]] = []
        for cluster_pos, group in enumerate(groups, start=1):
            child_ids = [current_node_ids[index] for index in group]
            child_nodes = [lookup[child_id] for child_id in child_ids if child_id in lookup]
            if not child_nodes:
                continue
            cluster_specs.append((f"raptor_L{level}_{cluster_pos:05d}", child_nodes))

        summaries = _summarize_clusters(
            cluster_specs,
            chunk_by_id=chunk_by_id,
            client=client,
            model=model,
            batch_size=batch_size,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
        )

        next_ids: list[str] = []
        next_vectors: list[np.ndarray] = []
        for node_id, child_nodes in cluster_specs:
            child_ids = [str(node.get("node_id") or "") for node in child_nodes]
            child_vectors = [all_vectors[int(node.get("embedding_row", 0))] for node in child_nodes]
            parent_vector = np.mean(np.vstack(child_vectors), axis=0).astype(np.float32)
            embedding_row = len(all_vectors)
            summary = summaries.get(node_id) or _extractive_cluster_summary(child_nodes, chunk_by_id)
            source_chunk_ids = sorted(
                {
                    str(chunk_id)
                    for child in child_nodes
                    for chunk_id in child.get("source_chunk_ids", []) or []
                    if str(chunk_id)
                }
            )
            parent = RaptorNode(
                node_id=node_id,
                level=level,
                parent_id=None,
                child_ids=child_ids,
                summary=summary,
                source_chunk_ids=source_chunk_ids,
                embedding_row=embedding_row,
                token_count=_count_tokens(summary),
            ).to_dict()
            for child in child_nodes:
                child["parent_id"] = node_id
            all_nodes.append(parent)
            all_vectors.append(parent_vector)
            next_ids.append(node_id)
            next_vectors.append(parent_vector)

        created_by_level[level] = len(next_ids)
        append_jsonl(
            trace,
            {
                "event": "raptor_level_built",
                "level": level,
                "parent_count": len(next_ids),
                "source_node_count": len(current_node_ids),
                "backend": backend,
                "model": model,
                "batch_size": batch_size,
            },
        )
        if not next_ids:
            break
        current_node_ids = next_ids
        current_matrix = np.vstack(next_vectors).astype(np.float32)

    final_matrix = np.vstack(all_vectors).astype(np.float32)
    index_records = [
        {
            "row": int(node.get("embedding_row", index)),
            "node_id": node.get("node_id", ""),
            "level": int(node.get("level", 0)),
            "source_chunk_ids": node.get("source_chunk_ids", []),
            "parent_id": node.get("parent_id"),
        }
        for index, node in enumerate(all_nodes)
    ]
    save_json(store_path("raptor_nodes", storage_dir), all_nodes)
    save_json(store_path("raptor_embedding_index", storage_dir), index_records)
    np.save(store_path("raptor_embeddings", storage_dir), final_matrix)
    tree = {
        "root_node_ids": current_node_ids,
        "levels": created_by_level,
        "node_count": len(all_nodes),
        "embedding_shape": list(final_matrix.shape),
        "backend": backend,
        "model": model,
        "batch_size": batch_size,
    }
    save_json(store_path("raptor_tree", storage_dir), tree)
    return tree
