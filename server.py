"""FastAPI server cho giao diện web mới (thay Streamlit).

Chạy:  python server.py  →  mở http://127.0.0.1:8000

- Bọc nguyên pipeline retrieval trong src/ (11 mode như app.py, không sửa logic).
- POST /api/query stream tiến trình qua SSE: status → result (per mode) → done.
- Hỗ trợ compare 2 mode chạy song song (ThreadPoolExecutor, fan-in qua Queue).
- Serve static frontend từ thư mục web/ (HTML/CSS/JS thuần, không build step).
"""

from __future__ import annotations

import json
import queue
import threading
import time

# Console Windows (cp1252) không in được ký tự tiếng Việt trong các dòng print()
# trace của retriever/generator → UnicodeEncodeError làm chết cả pipeline.
# force_utf8_console() có 2 tầng: reconfigure UTF-8, nếu môi trường chạy (VS Code
# debugger, wrapper...) không hỗ trợ reconfigure thì bọc stream chống crash.
from src.common.console import force_utf8_console

force_utf8_console()
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.common.env import load_project_env
from src.common.llm_service import generate_vilao_answer, vilao_model
from src.common.storage_paths import store_path
from src.common.utils import load_json, project_root
from src.embedding.embedding_model import run_naive_dense_query
from src.naive_rag.pipeline import run_naive_query
from src.retrieval.artifact_retriever import retrieve_graphrag_paper, retrieve_graphrag_opt
from src.retrieval.lightrag_dual_retriever import retrieve_lightrag_paper, retrieve_lightrag_opt
from src.retrieval.dense_variants import retrieve_dense_rerank, retrieve_dense_qopt, retrieve_dense_rerank_qopt
from src.raptor import retrieve_raptor, retrieve_raptor_traversal

ROOT = project_root()
STORAGE_DIR = ROOT / "storage"
WEB_DIR = ROOT / "web"

# Các corpus có thể kiểm thử — giống app.py, chỉ hiện corpus có chunk_store.json.
CORPUS_OPTIONS = {
    "Luật giao thông VN (mặc định)": ROOT / "storage",
    "HotpotQA (nhiễu cao, EN)": ROOT / "storage_hotpotqa",
    "UltraDomain (legal+fin, EN)": ROOT / ".." / "backup_en_2026-06-25" / "storage",
    "2wiki (multi-hop, EN)": ROOT / "storage" / "archive" / "2wiki",
}

# label → (family, group hiển thị trên UI)
MODE_OPTIONS = {
    "LightRAG Paper": ("lightrag_paper", "Graph RAG"),
    "LightRAG Optimized": ("lightrag_opt", "Graph RAG"),
    "GraphRAG Paper": ("graphrag_paper", "Graph RAG"),
    "GraphRAG Optimized": ("graphrag_opt", "Graph RAG"),
    "RAPTOR Collapsed": ("raptor", "RAPTOR"),
    "RAPTOR Traversal": ("raptor_traversal", "RAPTOR"),
    "Naive Dense": ("naive_dense", "Dense"),
    "Dense + Rerank": ("dense_rerank", "Dense"),
    "Dense + QueryOpt": ("dense_qopt", "Dense"),
    "Dense + Rerank + QueryOpt": ("dense_rerank_qopt", "Dense"),
    "Naive TF-IDF": ("naive", "Lexical"),
}

MODE_GUIDES = {
    "LightRAG Paper": {
        "summary": "Dual-level retrieval theo paper LightRAG thuần.",
        "flow": "Trích entity + relation bằng keyword LLM → rank evidence chunk → ưu tiên raw text.",
        "best_for": "Câu hỏi cần tra cứu chính xác kèm liên kết khái niệm.",
        "note": "Paper-first: không dense backbone, không downweight profile.",
    },
    "LightRAG Optimized": {
        "summary": "LightRAG với dense backbone mạnh hơn.",
        "flow": "Entity/relation filter → evidence chunks + top-k dense bổ sung → merge score.",
        "best_for": "Đa dạng câu hỏi, cần recall cao.",
        "note": "Hybrid: dense backbone đảm bảo không miss gold chunk.",
    },
    "GraphRAG Paper": {
        "summary": "GraphRAG paper-first: local-search hoặc global map-reduce tùy câu hỏi.",
        "flow": "Local → entity neighborhood + text units. Global → community map-reduce (Leiden L1).",
        "best_for": "Local: factoid/tra cứu; Global: tổng hợp toàn cục.",
        "note": "Bám sát paper Microsoft GraphRAG: không dense supplement.",
    },
    "GraphRAG Optimized": {
        "summary": "GraphRAG hybrid toàn bộ tín hiệu.",
        "flow": "Dense + entity + graph + community → merge score → chọn evidence.",
        "best_for": "Câu hỏi phức tạp khi chưa biết local hay global phù hợp hơn.",
        "note": "Nhiều tín hiệu hơn nhưng score khó diễn giải hơn mode chuyên biệt.",
    },
    "RAPTOR Collapsed": {
        "summary": "Truy xuất trên cây tóm tắt phân cấp (collapsed tree).",
        "flow": "Embed query → cosine với toàn bộ node mọi tầng (leaf + summary) → top-k.",
        "best_for": "Câu hỏi cần gộp thông tin nhiều đoạn, vừa chi tiết vừa khái quát.",
        "note": "Leaf trả text gốc, node trên trả tóm tắt cụm do LLM sinh.",
    },
    "RAPTOR Traversal": {
        "summary": "Duyệt cây tham lam từ root xuống leaf.",
        "flow": "Từ root → chọn top-n node mỗi tầng → đi xuống con → lặp đến leaf.",
        "best_for": "Cây lớn; tiết kiệm cosine khi chỉ cần khoanh vùng nhanh.",
        "note": "Leaf được bonus điểm để ưu tiên chi tiết hơn summary.",
    },
    "Naive Dense": {
        "summary": "Semantic retrieval trực tiếp trên chunk embeddings.",
        "flow": "Embed query → cosine similarity với embeddings.npy → top-k chunks.",
        "best_for": "Câu hỏi diễn đạt khác từ ngữ nhưng gần nghĩa với tài liệu.",
        "note": "Không dùng entity, graph hoặc community.",
    },
    "Dense + Rerank": {
        "summary": "Naive Dense + cross-encoder rerank.",
        "flow": "Dense top-N → bge-reranker chấm lại → top-k.",
        "best_for": "Câu cần xếp hạng chính xác giữa các chunk gần nghĩa.",
        "note": "Cross-encoder chạy CPU (BAAI/bge-reranker-v2-m3).",
    },
    "Dense + QueryOpt": {
        "summary": "LLM viết lại câu hỏi → dense.",
        "flow": "LLM rewrite query giàu từ khóa → embed → dense retrieval.",
        "best_for": "Câu hẹp/multihop — tối ưu query giúp tăng trúng gold chunk.",
        "note": "Có thể phản tác dụng với câu rộng/sensemaking.",
    },
    "Dense + Rerank + QueryOpt": {
        "summary": "Kết hợp cả query optimization và rerank.",
        "flow": "LLM rewrite → dense top-N → cross-encoder rerank → top-k.",
        "best_for": "Câu phức tạp cần cả recall (query-opt) và precision (rerank).",
        "note": "Tốn 1 LLM call rewrite + rerank CPU.",
    },
    "Naive TF-IDF": {
        "summary": "Lexical retrieval đơn giản và dễ kiểm tra.",
        "flow": "TF-IDF query/chunks → cosine similarity → top-k chunks.",
        "best_for": "Keyword rõ ràng, baseline và debug chất lượng chunking.",
        "note": "Có thể bỏ lỡ nội dung đồng nghĩa nhưng khác từ vựng.",
    },
}

PROMPT_SUGGESTIONS = [
    "Người điều khiển ô tô vượt đèn đỏ bị phạt bao nhiêu tiền và trừ bao nhiêu điểm?",
    "So sánh mức phạt nồng độ cồn với ô tô và xe máy khác nhau thế nào?",
    "Trẻ em dưới 10 tuổi ngồi trên ô tô phải tuân thủ quy định gì?",
    "Tổng quan các hành vi bị nghiêm cấm trong luật giao thông đường bộ.",
]

_COUNTS_CACHE: dict[str, dict[str, int]] = {}
_COUNTS_LOCK = threading.Lock()


def _available_corpora() -> dict[str, Path]:
    avail: dict[str, Path] = {}
    for label, sdir in CORPUS_OPTIONS.items():
        if (Path(sdir) / "stores" / "documents" / "chunk_store.json").exists():
            avail[label] = Path(sdir)
    return avail or {"Luật giao thông VN (mặc định)": STORAGE_DIR}


def _storage_counts(storage_dir: Path) -> dict[str, int]:
    """Đếm artifact của corpus — cache theo process vì chunk_store lớn (load 1 lần)."""
    key = str(storage_dir)
    with _COUNTS_LOCK:
        if key in _COUNTS_CACHE:
            return _COUNTS_CACHE[key]
    chunks = load_json(store_path("chunks", storage_dir), default=[]) or []
    entities = load_json(store_path("entities", storage_dir), default=[]) or []
    graph = load_json(store_path("graph", storage_dir), default={}) or {}
    communities = load_json(store_path("communities", storage_dir), default=[]) or []
    counts = {
        "chunks": len(chunks) if isinstance(chunks, list) else 0,
        "entities": len(entities) if isinstance(entities, list) else 0,
        "relations": len(graph.get("edges", [])) if isinstance(graph, dict) else 0,
        "communities": len(communities) if isinstance(communities, list) else 0,
    }
    with _COUNTS_LOCK:
        _COUNTS_CACHE[key] = counts
    return counts


def _run_retrieval(query: str, mode_label: str, top_k: int, storage_dir: Path) -> dict[str, Any]:
    family, _group = MODE_OPTIONS[mode_label]
    if family == "lightrag_paper":
        return retrieve_lightrag_paper(query, top_k=top_k, storage_dir=storage_dir)
    if family == "lightrag_opt":
        return retrieve_lightrag_opt(query, top_k=top_k, storage_dir=storage_dir)
    if family == "graphrag_paper":
        return retrieve_graphrag_paper(query, top_k=top_k, storage_dir=storage_dir)
    if family == "graphrag_opt":
        return retrieve_graphrag_opt(query, top_k=top_k, storage_dir=storage_dir)
    if family == "naive_dense":
        return run_naive_dense_query(query, top_k=top_k, storage_dir=storage_dir)
    if family == "dense_rerank":
        return retrieve_dense_rerank(query, top_k=top_k, storage_dir=storage_dir)
    if family == "dense_qopt":
        return retrieve_dense_qopt(query, top_k=top_k, storage_dir=storage_dir)
    if family == "dense_rerank_qopt":
        return retrieve_dense_rerank_qopt(query, top_k=top_k, storage_dir=storage_dir)
    if family == "raptor":
        return retrieve_raptor(query, top_k=top_k, storage_dir=storage_dir)
    if family == "raptor_traversal":
        return retrieve_raptor_traversal(query, top_k=top_k, storage_dir=storage_dir)
    return run_naive_query(query, top_k=top_k, storage_dir=storage_dir)


def _jsonable(obj: Any) -> Any:
    """Fallback encoder cho numpy scalar/array, Path... trong trace/result."""
    try:
        import numpy as np

        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except ImportError:
        pass
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, set):
        return sorted(obj)
    return str(obj)


def _sse(payload: dict[str, Any]) -> str:
    return "data: " + json.dumps(payload, ensure_ascii=False, default=_jsonable) + "\n\n"


class QueryRequest(BaseModel):
    query: str
    corpus: str = ""
    modes: list[str] = Field(default_factory=list)
    top_k: int = 5
    generate: bool = True


app = FastAPI(title="RAG Lab", docs_url=None, redoc_url=None)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/meta")
def meta() -> dict[str, Any]:
    corpora = _available_corpora()
    return {
        "corpora": list(corpora.keys()),
        "modes": [
            {"label": label, "group": group, "guide": MODE_GUIDES.get(label, {})}
            for label, (_family, group) in MODE_OPTIONS.items()
        ],
        "suggestions": PROMPT_SUGGESTIONS,
        "answer_model": vilao_model(),
    }


@app.get("/api/stats")
def stats(corpus: str = "") -> dict[str, Any]:
    corpora = _available_corpora()
    if corpus not in corpora:
        corpus = next(iter(corpora))
    return {"corpus": corpus, "counts": _storage_counts(corpora[corpus])}


@app.post("/api/query")
def query(req: QueryRequest) -> StreamingResponse:
    cleaned = req.query.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Câu hỏi trống.")

    corpora = _available_corpora()
    corpus = req.corpus if req.corpus in corpora else next(iter(corpora))
    storage_dir = corpora[corpus]

    modes = [m for m in req.modes if m in MODE_OPTIONS][:2]
    if not modes:
        modes = [next(iter(MODE_OPTIONS))]
    top_k = max(1, min(int(req.top_k or 5), 10))
    generate = bool(req.generate)

    events: queue.Queue[dict[str, Any] | None] = queue.Queue()

    def pipeline_one(mode_label: str) -> None:
        started = time.perf_counter()
        events.put({
            "type": "status", "mode": mode_label, "stage": "retrieval",
            "message": "Đang truy hồi tài liệu…",
        })
        try:
            result = _run_retrieval(cleaned, mode_label, top_k, storage_dir)
            n = len(result.get("retrieved_chunks", []) or [])
            if generate:
                events.put({
                    "type": "status", "mode": mode_label, "stage": "generate",
                    "message": f"Đã tìm {n} đoạn — đang sinh câu trả lời…",
                })
                result = dict(result)
                result["generated_answer"] = generate_vilao_answer(cleaned, result, backend="vilao")
            result["elapsed_seconds"] = round(time.perf_counter() - started, 2)
            events.put({"type": "result", "mode": mode_label, "result": result})
        except Exception as exc:  # noqa: BLE001 — trả lỗi per-mode cho UI, không sập stream
            events.put({
                "type": "result", "mode": mode_label,
                "result": {
                    "backend": "error",
                    "retrieved_chunks": [],
                    "trace": [{"event": "query_failed", "error": str(exc)}],
                    "generated_answer": {"answer": "", "error": str(exc)},
                    "elapsed_seconds": round(time.perf_counter() - started, 2),
                },
            })

    def work() -> None:
        try:
            with ThreadPoolExecutor(max_workers=len(modes)) as pool:
                futures = [pool.submit(pipeline_one, m) for m in modes]
                for future in futures:
                    future.result()
        except Exception as exc:  # noqa: BLE001
            events.put({"type": "error", "message": str(exc)})
        finally:
            events.put(None)

    threading.Thread(target=work, daemon=True).start()

    def stream():
        yield _sse({"type": "start", "modes": modes, "corpus": corpus, "top_k": top_k})
        while True:
            item = events.get()
            if item is None:
                break
            yield _sse(item)
        yield _sse({"type": "done"})

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# Mount static SAU các route /api để /api được match trước.
app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")


def main() -> None:
    import uvicorn

    load_project_env()
    print("RAG Lab UI  ->  http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")


if __name__ == "__main__":
    main()
