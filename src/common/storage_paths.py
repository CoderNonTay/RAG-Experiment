from __future__ import annotations

from pathlib import Path

from .utils import ensure_dir, project_root


STORE_FILENAMES = {
    # Dữ liệu gốc / Dùng chung
    "documents": "documents/document_store.json",
    "paragraphs": "documents/paragraph_store.json",
    "chunks": "documents/chunk_store.json",
    "metadata": "metadata/llm_metadata_store.json",
    
    # Naive RAG
    "embeddings": "naive_rag/embeddings.npy",
    "embedding_index": "naive_rag/embedding_index.json",
    "embedding_preview": "naive_rag/embedding_store_preview.json",
    
    # GraphRAG / Graph nói chung
    "entities": "graph/entity_index.json",
    "graph": "graph/graph_store.json",
    "communities": "graph/community_store.json",
    "community_summaries": "graph/community_summary_store.json",
    "relation_embeddings": "graph/relation_embeddings.npy",
    "relation_embedding_index": "graph/relation_embedding_index.json",
    "community_embeddings": "graph/community_embeddings.npy",
    "community_embedding_index": "graph/community_embedding_index.json",

    
    # LightRAG chuẩn (Key-Value profiles và Vector Index của Keys)
    "lightrag_entities": "light_rag/lightrag_entities.json",
    "lightrag_relations": "light_rag/lightrag_relations.json",
    "lightrag_entity_embeddings": "light_rag/lightrag_entity_embeddings.npy",
    "lightrag_entity_embedding_index": "light_rag/lightrag_entity_embedding_index.json",
    "lightrag_relation_embeddings": "light_rag/lightrag_relation_embeddings.npy",
    "lightrag_relation_embedding_index": "light_rag/lightrag_relation_embedding_index.json",

    # RAPTOR / tree retrieval (leaf -> cluster -> summary tree)
    "raptor_nodes": "raptor/raptor_node_store.json",
    "raptor_tree": "raptor/raptor_tree.json",
    "raptor_embeddings": "raptor/raptor_embeddings.npy",
    "raptor_embedding_index": "raptor/raptor_embedding_index.json",
}


def storage_root(storage_dir: str | Path | None = None) -> Path:
    root = Path(storage_dir) if storage_dir is not None else project_root() / "storage"
    if root.name in {"stores", "traces", "reports"}:
        return root.parent
    return root


def stores_dir(storage_dir: str | Path | None = None) -> Path:
    return storage_root(storage_dir) / "stores"


def traces_dir(storage_dir: str | Path | None = None) -> Path:
    return storage_root(storage_dir) / "traces"


def reports_dir(storage_dir: str | Path | None = None) -> Path:
    return storage_root(storage_dir) / "reports"


def store_path(name: str, storage_dir: str | Path | None = None) -> Path:
    try:
        filename = STORE_FILENAMES[name]
    except KeyError as exc:
        raise KeyError(f"Unknown store name: {name}") from exc
    return stores_dir(storage_dir) / filename


def trace_path(filename: str, storage_dir: str | Path | None = None) -> Path:
    return traces_dir(storage_dir) / filename


def report_path(filename: str, storage_dir: str | Path | None = None) -> Path:
    return reports_dir(storage_dir) / filename


def ensure_storage_layout(storage_dir: str | Path | None = None) -> dict[str, Path]:
    root = ensure_dir(storage_root(storage_dir))
    return {
        "root": root,
        "stores": ensure_dir(root / "stores"),
        "traces": ensure_dir(root / "traces"),
        "reports": ensure_dir(root / "reports"),
    }
