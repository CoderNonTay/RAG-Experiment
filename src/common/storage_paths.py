from __future__ import annotations

from pathlib import Path

from .utils import ensure_dir, project_root


STORE_FILENAMES = {
    "documents": "document_store.json",
    "paragraphs": "paragraph_store.json",
    "chunks": "chunk_store.json",
    "embeddings": "embeddings.npy",
    "embedding_index": "embedding_index.json",
    "embedding_preview": "embedding_store_preview.json",
    "metadata": "llm_metadata_store.json",
    "entities": "entity_index.json",
    "graph": "graph_store.json",
    "relation_embeddings": "relation_embeddings.npy",
    "relation_embedding_index": "relation_embedding_index.json",
    "communities": "community_store.json",
    "community_summaries": "community_summary_store.json",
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
