from __future__ import annotations

from pathlib import Path
from typing import Any

from ..common.storage_paths import store_path, storage_root, trace_path
from ..common.utils import load_json


def naive_storage_paths(storage_dir: str | Path | None = None) -> dict[str, Path]:
    root = storage_root(storage_dir)
    return {
        "storage_dir": root,
        "chunks": store_path("chunks", root),
        "retrieval_trace": trace_path("retrieval_trace.jsonl", root),
    }


def chunk_store_path(storage_dir: str | Path | None = None) -> Path:
    return store_path("chunks", storage_dir)


def retrieval_trace_path(storage_dir: str | Path | None = None) -> Path:
    return trace_path("retrieval_trace.jsonl", storage_dir)


def load_chunk_store(storage_dir: str | Path | None = None) -> list[dict[str, Any]]:
    rows = load_json(chunk_store_path(storage_dir), default=[]) or []
    if not isinstance(rows, list):
        return []
    return rows
