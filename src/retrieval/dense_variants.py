"""Ba biến thể nâng cấp Naive Dense để so sánh:
- dense_rerank:        dense top-N → cross-encoder (bge-reranker) rerank → top_k
- dense_qopt:          LLM rewrite query → dense top_k
- dense_rerank_qopt:   LLM rewrite query → dense top-N → cross-encoder rerank → top_k

Mục tiêu: đo xem các kỹ thuật "rẻ" bồi lên dense thuần có vượt được graph/paper mode không.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ..common.env import get_env
from ..common.llm_service import openai_client, vilao_model
from ..embedding.embedding_model import run_naive_dense_query

# Số candidate dense lấy ra trước khi rerank (rerank chỉ sắp lại, không mở rộng pool).
RERANK_CANDIDATE_K = 30
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"

_RERANKER_CACHE: dict[str, Any] = {}


def _get_reranker(model_name: str, device: str):
    key = f"{model_name}::{device}"
    if key not in _RERANKER_CACHE:
        from sentence_transformers import CrossEncoder

        _RERANKER_CACHE[key] = CrossEncoder(model_name, device=device, max_length=512)
    return _RERANKER_CACHE[key]


def _rerank_model_name() -> str:
    return get_env("RERANKER_MODEL", DEFAULT_RERANKER_MODEL)


def _rerank_device() -> str:
    # Reranker mặc định CPU: GPU 8GB đã bị Ollama (qwen3-embedding) chiếm gần hết VRAM,
    # load bge-reranker lên cuda gây CUDA OOM. CPU đủ nhanh vì chỉ rerank ~30 candidate/query.
    # Override bằng RERANKER_DEVICE=cuda nếu GPU rảnh.
    return get_env("RERANKER_DEVICE", "cpu")


def rerank_chunks(query: str, chunks: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    """Cross-encoder chấm lại (query, chunk_text), sắp giảm dần, trả top_k.

    Nếu reranker không load được (offline/thiếu model), giữ nguyên thứ tự dense.
    """
    if not chunks:
        return []
    chunks = [dict(ch) for ch in chunks]
    try:
        reranker = _get_reranker(_rerank_model_name(), _rerank_device())
    except Exception as exc:
        for ch in chunks:
            ch.setdefault("rerank_error", str(exc)[:160])
        return chunks[:top_k]

    pairs = [(query, str(ch.get("text") or "")) for ch in chunks]
    scores = reranker.predict(pairs)
    for ch, sc in zip(chunks, scores):
        ch["rerank_score"] = float(sc)
    ranked = sorted(chunks, key=lambda c: c.get("rerank_score", 0.0), reverse=True)
    for rank, ch in enumerate(ranked[:top_k], start=1):
        ch["rank"] = rank
    return ranked[:top_k]


def rewrite_query(query: str) -> str:
    """LLM viết lại câu hỏi cho rõ và giàu từ khóa pháp lý để embed truy hồi tốt hơn.

    Fail → trả query gốc (không chặn pipeline).
    """
    client = openai_client()
    if client is None:
        return query
    instructions = (
        "Bạn là trợ lý tối ưu truy vấn cho hệ thống tìm kiếm văn bản pháp luật giao thông Việt Nam. "
        "Viết lại câu hỏi của người dùng thành MỘT câu truy vấn rõ ràng, giàu từ khóa pháp lý "
        "(thuật ngữ, tên hành vi, loại phương tiện, chế tài) để khớp tốt với điều luật. "
        "Giữ nguyên ý định gốc, không thêm thông tin bịa. Chỉ trả về câu truy vấn đã viết lại, không giải thích."
    )
    try:
        response = client.responses.create(
            model=vilao_model(),
            instructions=instructions,
            input=query,
            max_output_tokens=200,
            temperature=0.0,
        )
        rewritten = (getattr(response, "output_text", "") or "").strip()
        return rewritten or query
    except Exception:
        return query


def _rebuild_result(base: dict[str, Any], chunks: list[dict[str, Any]], rag_type: str, extra_trace: dict[str, Any]) -> dict[str, Any]:
    context = "\n\n".join(
        f"[{ch.get('chunk_id')}] {ch.get('doc_title','')} :: {ch.get('section_title','')}\n{ch.get('text','')}"
        for ch in chunks
    )
    trace = list(base.get("trace") or [])
    trace.append(extra_trace)
    return {
        "rag_type": rag_type,
        "query": base.get("query"),
        "backend": base.get("backend"),
        "model_name": base.get("model_name"),
        "retrieved_chunks": chunks,
        "context": context,
        "trace": trace,
    }


def retrieve_dense_rerank(query: str, top_k: int = 15, storage_dir: str | Path | None = None) -> dict[str, Any]:
    base = run_naive_dense_query(query, top_k=RERANK_CANDIDATE_K, storage_dir=storage_dir)
    candidates = base.get("retrieved_chunks") or []
    reranked = rerank_chunks(query, candidates, top_k=top_k)
    return _rebuild_result(
        base, reranked, "NaiveDense+Rerank",
        {"step": "cross_encoder_rerank", "model": _rerank_model_name(), "candidates": len(candidates), "kept": len(reranked)},
    )


def retrieve_dense_qopt(query: str, top_k: int = 15, storage_dir: str | Path | None = None) -> dict[str, Any]:
    rewritten = rewrite_query(query)
    base = run_naive_dense_query(rewritten, top_k=top_k, storage_dir=storage_dir)
    base["query"] = query
    return _rebuild_result(
        base, base.get("retrieved_chunks") or [], "NaiveDense+QueryOpt",
        {"step": "llm_query_rewrite", "original": query, "rewritten": rewritten},
    )


def retrieve_dense_rerank_qopt(query: str, top_k: int = 15, storage_dir: str | Path | None = None) -> dict[str, Any]:
    rewritten = rewrite_query(query)
    base = run_naive_dense_query(rewritten, top_k=RERANK_CANDIDATE_K, storage_dir=storage_dir)
    base["query"] = query
    candidates = base.get("retrieved_chunks") or []
    # Rerank chấm theo câu GỐC (đánh giá độ liên quan với ý định thật của người dùng).
    reranked = rerank_chunks(query, candidates, top_k=top_k)
    return _rebuild_result(
        base, reranked, "NaiveDense+Rerank+QueryOpt",
        {"step": "rewrite_then_rerank", "original": query, "rewritten": rewritten,
         "model": _rerank_model_name(), "candidates": len(candidates), "kept": len(reranked)},
    )
