from __future__ import annotations

from pathlib import Path
from typing import Any

from ..common.tracing import Tracer
from ..common.storage_paths import storage_root, trace_path
from ..common.utils import append_jsonl, ensure_dir, save_json
from .indexer import chunk_store_path, load_chunk_store, naive_storage_paths, retrieval_trace_path
from .retriever import retrieve_naive


def ensure_naive_storage(storage_dir: str | Path | None = None) -> dict[str, Any]:
    paths = naive_storage_paths(storage_dir)
    chunks = load_chunk_store(storage_dir)
    if not chunks:
        raise FileNotFoundError(
            f"No chunk store found at {chunk_store_path(storage_dir)}. Run scripts/chunk_md.py first."
        )
    return {
        "chunks": chunks,
        "index": {
            "backend": "tfidf",
            "source": "chunk_store",
            "chunk_count": len(chunks),
        },
        "paths": paths,
    }


def run_naive_query(
    query: str,
    top_k: int = 3,
    storage_dir: str | Path | None = None,
    tracer: Tracer | None = None,
) -> dict[str, Any]:
    storage_info = ensure_naive_storage(storage_dir)
    result = retrieve_naive(query=query, top_k=top_k, storage_dir=storage_dir, tracer=tracer)
    traces_root = storage_root(storage_dir)
    traces_dir = trace_path("naive_last_trace.json", traces_root).parent
    ensure_dir(traces_dir)
    save_json(trace_path("naive_last_trace.json", traces_root), result["trace"])
    append_jsonl(
        retrieval_trace_path(storage_dir),
        {
            "query": query,
            "mode": "naive",
            "top_k": top_k,
            "storage_dir": str(traces_root),
            "backend": storage_info["index"]["backend"],
            "chunk_count": storage_info["index"]["chunk_count"],
            "selected_chunks": [
                {
                    "rank": row["rank"],
                    "chunk_id": row["chunk_id"],
                    "doc_id": row["doc_id"],
                    "section_title": row["section_title"],
                    "score": row["score"],
                    "preview": row["preview"],
                }
                for row in result["retrieved_chunks"]
            ],
            "scores": [row["score"] for row in result["retrieved_chunks"]],
            "retrieved_chunks": [
                {
                    "rank": row["rank"],
                    "score": row["score"],
                    "chunk_id": row["chunk_id"],
                    "doc_id": row["doc_id"],
                    "doc_title": row["doc_title"],
                    "section_title": row["section_title"],
                    "text_preview": row["text_preview"],
                }
                for row in result["retrieved_chunks"]
            ],
        },
    )
    return result
