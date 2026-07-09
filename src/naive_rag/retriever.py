from __future__ import annotations

from pathlib import Path
from typing import Any

from ..common.tracing import Tracer
from ..common.utils import shorten_text
from ..common.vectorizer import build_tfidf_matrix, score_query
from .indexer import load_chunk_store


def _chunk_search_text(chunk: dict[str, Any]) -> str:
    title = str(chunk.get("doc_title") or chunk.get("title") or "").strip()
    section_title = str(chunk.get("section_title") or "").strip()
    text = str(chunk.get("text") or "").strip()
    return " ".join(part for part in [title, section_title, text] if part).strip()


# Cache TF-IDF matrix để tránh rebuild mỗi query (build O(N) tốn kém trên corpus lớn).
# Key = (storage_dir, số chunk). Nếu số chunk đổi (rebuild index) thì cache tự vô hiệu.
_TFIDF_CACHE: dict[tuple[str, int], tuple[Any, Any]] = {}
_TFIDF_CACHE_MAX = 3


def _get_tfidf(corpus: list[str], cache_key: tuple[str, int]) -> tuple[Any, Any]:
    cached = _TFIDF_CACHE.get(cache_key)
    if cached is not None:
        return cached
    vectorizer, matrix = build_tfidf_matrix(corpus, ngram_range=(1, 2))
    if len(_TFIDF_CACHE) >= _TFIDF_CACHE_MAX:
        _TFIDF_CACHE.pop(next(iter(_TFIDF_CACHE)))
    _TFIDF_CACHE[cache_key] = (vectorizer, matrix)
    return vectorizer, matrix


def retrieve_naive(
    query: str,
    top_k: int = 3,
    storage_dir: str | Path | None = None,
    tracer: Tracer | None = None,
) -> dict[str, Any]:
    tracer = tracer or Tracer(name="naive")
    chunks = load_chunk_store(storage_dir)

    tracer.add(
        step="query_received",
        message="Received user query",
        input_data={"query": query, "top_k": top_k},
    )
    tracer.add(
        step="chunk_store_loaded",
        message="Loaded chunk_store.json as the retrieval corpus",
        input_data={"storage_dir": str(Path(storage_dir) if storage_dir else "")},
        output_data={"chunk_count": len(chunks)},
    )

    if not chunks:
        tracer.add(
            step="no_chunks_available",
            message="No chunks were found in storage/stores/documents/chunk_store.json",
            output_data={"chunk_count": 0},
        )
        return {
            "rag_type": "NaiveRAG",
            "query": query,
            "backend": "tfidf",
            "retrieved_chunks": [],
            "context": "",
            "trace": tracer.to_list(),
        }

    corpus = [_chunk_search_text(chunk) for chunk in chunks]
    cache_key = (str(storage_dir or "__default__"), len(chunks))
    vectorizer, matrix = _get_tfidf(corpus, cache_key)
    query_scores = score_query(vectorizer, matrix, query)

    tracer.add(
        step="query_vectorized",
        message="Vectorized query with TF-IDF against the chunk corpus",
        input_data={"query": query},
        output_data={"vocabulary_size": len(vectorizer.vocabulary_)},
    )

    scored = sorted(enumerate(query_scores), key=lambda item: item[1], reverse=True)
    tracer.add(
        step="similarity_computed",
        message="Computed similarity against all chunks",
        input_data={"candidate_count": len(chunks)},
        output_data={"scored_count": len(scored)},
    )

    top_rows: list[dict[str, Any]] = []
    for rank, (chunk_idx, score) in enumerate(scored[:top_k], start=1):
        chunk = chunks[chunk_idx]
        text_preview = shorten_text(str(chunk.get("text") or ""), 160)
        row = {
            "rank": rank,
            "score": round(float(score), 6),
            "chunk_id": chunk.get("chunk_id", ""),
            "doc_id": chunk.get("doc_id", ""),
            "doc_title": chunk.get("doc_title") or chunk.get("title", ""),
            "title": chunk.get("doc_title") or chunk.get("title", ""),
            "section_title": chunk.get("section_title", ""),
            "text": chunk.get("text", ""),
            "text_preview": text_preview,
            "preview": text_preview,
            "word_count": chunk.get("word_count", 0),
            "source_file": chunk.get("source_file", ""),
        }
        top_rows.append(row)

    tracer.add(
        step="top_k_selected",
        message="Selected top-k chunks",
        input_data={"top_k": top_k},
        output_data={"chunk_ids": [row["chunk_id"] for row in top_rows]},
    )

    context = "\n\n".join(
        f"[{row['chunk_id']}] {row['doc_title']} :: {row['section_title']}\n{row['text']}" for row in top_rows
    )
    tracer.add(
        step="context_assembled",
        message="Final context assembled",
        input_data={"retrieved_chunk_ids": [row["chunk_id"] for row in top_rows]},
        output_data={"context_length": len(context)},
    )

    return {
        "rag_type": "NaiveRAG",
        "query": query,
        "backend": "tfidf",
        "retrieved_chunks": top_rows,
        "context": context,
        "trace": tracer.to_list(),
    }
