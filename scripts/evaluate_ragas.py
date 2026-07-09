from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

# Resolve duplicate OpenMP runtime error on Windows
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

os.environ["HF_HUB_DISABLE_SSL_VERIFY"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["EMBEDDING_DEVICE"] = "cpu"


# Disable SSL verification globally in requests to bypass local proxy/antivirus certificate issues
try:
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    import requests
    _orig_request = requests.Session.request
    def _patched_request(self, *args, **kwargs):
        kwargs.setdefault('verify', False)
        return _orig_request(self, *args, **kwargs)
    requests.Session.request = _patched_request
except ImportError:
    pass

# Reconfigure stdout/stderr to UTF-8 for Vietnamese console printing on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))



from src.common.env import load_project_env
from src.common.llm_service import (
    generate_vilao_answer,
    judge_answer_quality,
    vilao_api_key,
    vilao_model,
    openai_embedding_model,
)
from src.common.storage_paths import reports_dir
from src.common.utils import ensure_dir, load_json, save_json
from src.embedding.embedding_model import run_naive_dense_query
from src.naive_rag.pipeline import run_naive_query
from src.retrieval.artifact_retriever import retrieve_artifact_rag, retrieve_graphrag_paper, retrieve_graphrag_opt
from src.retrieval.lightrag_dual_retriever import retrieve_lightrag_dual, retrieve_lightrag_paper, retrieve_lightrag_opt
from src.retrieval.dense_variants import retrieve_dense_rerank, retrieve_dense_qopt, retrieve_dense_rerank_qopt
from src.raptor import retrieve_raptor, retrieve_raptor_traversal


def _compute_chunk_utilization(contexts: list[str], answer: str) -> float | None:
    """Tỷ lệ chunk truy hồi mà câu trả lời THỰC SỰ dùng (overlap n-gram).

    Đo "generator có dùng ngữ cảnh đã lấy không" — công bằng hơn context_precision vì
    KHÔNG phạt retriever kéo rộng, chỉ phạt over-fetch vô ích (lấy nhiều mà không dùng).
    Trả None nếu không đủ dữ liệu.
    """
    ans = str(answer or "").strip().lower()
    valid = [str(c or "").strip() for c in (contexts or []) if str(c or "").strip() and c != "No context retrieved."]
    if not ans or not valid:
        return None

    def _word_ngrams(text: str, n: int = 4) -> set[str]:
        words = re.findall(r"\w+", text.lower())
        n = min(n, max(2, len(words) - 1))
        return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)} if len(words) >= n else set()

    ans_grams = _word_ngrams(ans)
    if not ans_grams:
        return None
    used = 0
    for chunk in valid:
        chunk_grams = _word_ngrams(chunk)
        if chunk_grams and (chunk_grams & ans_grams):
            used += 1
    return round(used / len(valid), 4)


def run_retrieval_mode(mode: str, query: str, storage_dir: Path, q_type: str = "local") -> dict[str, Any]:
    if mode == "lightrag_opt":
        return retrieve_lightrag_opt(query, top_k=15, storage_dir=storage_dir)
    elif mode == "lightrag_paper":
        return retrieve_lightrag_paper(query, top_k=15, storage_dir=storage_dir)
    elif mode == "graphrag_opt":
        return retrieve_graphrag_opt(query, rag_type="GraphRAG Optimized", mode="hybrid", top_k=15, community_top_k=12, storage_dir=storage_dir)
    elif mode == "graphrag_paper":
        # Paper GraphRAG dùng 2 method theo loại câu (đúng paper Microsoft):
        #  - global/sensemaking → community map-reduce (câu tổng hợp toàn cục)
        #  - local/multihop/factoid → entity neighborhood + text units (raw chunk cụ thể)
        gmode = "global" if q_type in {"global", "sensemaking"} else "local"
        gk = 5 if gmode == "global" else 15
        return retrieve_graphrag_paper(query, rag_type="GraphRAG Paper", mode=gmode, top_k=gk, community_top_k=12, storage_dir=storage_dir)
    elif mode == "raptor":
        return retrieve_raptor(query, top_k=15, storage_dir=storage_dir)
    elif mode == "raptor_traversal":
        return retrieve_raptor_traversal(query, top_k=15, storage_dir=storage_dir)
    elif mode == "naive_dense":
        return run_naive_dense_query(query, top_k=15, storage_dir=storage_dir)
    elif mode == "dense_rerank":
        return retrieve_dense_rerank(query, top_k=15, storage_dir=storage_dir)
    elif mode == "dense_qopt":
        return retrieve_dense_qopt(query, top_k=15, storage_dir=storage_dir)
    elif mode == "dense_rerank_qopt":
        return retrieve_dense_rerank_qopt(query, top_k=15, storage_dir=storage_dir)
    elif mode == "naive":
        return run_naive_query(query, top_k=15, storage_dir=storage_dir)
    else:
        raise ValueError(f"Unknown mode: {mode}")


def _retrieval_code_version() -> str:
    """Tính hash nội dung các file retrieval + generator liên quan đến Phase 1.

    Mục đích: tạo mã phiên bản cho cache key. Khi bất kỳ file retrieval nào thay đổi
    (fix bug, tuning weight...), hash đổi -> cache key đổi -> cache cũ (context/answer
    sinh bằng code pre-fix) không bị reuse. Tránh bug điểm giả: sửa retriever nhưng
    eval vẫn dùng cache cũ nên tưởng không cải thiện.

    Bao gồm cả generator (llm_service) vì câu trả lời phụ thuộc prompt/generator.
    Trả về 8 ký tự hex ngắn để cache key gọn.
    """
    import hashlib

    files = [
        "src/retrieval/artifact_retriever.py",
        "src/retrieval/lightrag_dual_retriever.py",
        "src/retrieval/__init__.py",
        "src/naive_rag/retriever.py",
        "src/naive_rag/pipeline.py",
        "src/naive_rag/indexer.py",
        "src/raptor/retriever.py",
        "src/raptor/tree_builder.py",
        "src/raptor/leaf_builder.py",
        "src/embedding/embedding_model.py",
        "src/common/llm_service.py",
        "scripts/evaluate_ragas.py",
    ]
    h = hashlib.sha256()
    for rel in files:
        p = ROOT / rel
        try:
            data = p.read_bytes()
        except OSError:
            data = b"<missing>"
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(data)
        h.update(b"\x00")
    return h.hexdigest()[:8]


def _render_radar_charts(scores_by_mode, modes, mode_labels, out_dir) -> str:
    """Vẽ 1 radar chồng tất cả mode (6 trục metric overall), lưu PNG, trả path tương đối để nhúng md.

    Trả "" nếu matplotlib không có hoặc không đủ dữ liệu.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as exc:
        print(f"[Radar] matplotlib không khả dụng ({exc}); bỏ qua radar.", flush=True)
        return ""

    axes = [
        ("answer_correctness", "Correctness"),
        ("completeness", "Completeness"),
        ("answer_relevance", "Answer Rel"),
        ("faithfulness", "Faithfulness"),
        ("context_recall", "Recall"),
        ("chunk_utilization", "ChunkUtil"),
    ]
    labels = [a[1] for a in axes]
    n = len(axes)
    angles = [i / n * 2 * 3.141592653589793 for i in range(n)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(9, 8), subplot_kw=dict(polar=True))
    cmap = plt.get_cmap("tab10")
    plotted = 0
    for idx, mode in enumerate(modes):
        m = scores_by_mode.get(mode, {})
        ov = m.get("overall") if isinstance(m, dict) else None
        if not ov or "error" in ov:
            continue
        vals = []
        for key, _ in axes:
            v = ov.get(key)
            vals.append(float(v) if v is not None else 0.0)
        vals += vals[:1]
        color = cmap(idx % 10)
        ax.plot(angles, vals, linewidth=1.6, label=mode_labels.get(mode, mode), color=color)
        ax.fill(angles, vals, alpha=0.07, color=color)
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        return ""

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_title("So sánh các chiến lược RAG (overall)", fontsize=13, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=7)
    fig.tight_layout()

    png_path = Path(out_dir) / "rag_radar_comparison.png"
    fig.savefig(png_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return png_path.name


def _build_usecase_recommendations(scores_by_mode, all_types, modes, mode_labels) -> list[str]:
    """Tự sinh khuyến nghị use-case: với mỗi loại câu, tìm mode mạnh nhất theo generation_health
    (correctness + completeness) và theo retrieval_health (recall + utilization)."""
    lines: list[str] = []

    def _gen_health(s):
        vals = [s.get(k) for k in ("answer_correctness", "completeness")]
        vals = [float(v) for v in vals if v is not None]
        return sum(vals) / len(vals) if vals else None

    def _ret_health(s):
        vals = [s.get(k) for k in ("context_recall", "chunk_utilization")]
        vals = [float(v) for v in vals if v is not None]
        return sum(vals) / len(vals) if vals else None

    type_desc = {
        "local": "câu factoid / tra cứu cụ thể",
        "global": "câu tổng hợp / bao quát toàn cục",
        "multihop": "câu suy luận nhiều bước, nối nhiều nguồn",
    }

    lines.append("| Loại câu | Tốt nhất (chất lượng trả lời) | Tốt nhất (truy hồi) | Gợi ý dùng |\n")
    lines.append("| :--- | :--- | :--- | :--- |\n")
    for t in all_types:
        best_gen, best_gen_v = None, -1.0
        best_ret, best_ret_v = None, -1.0
        for mode in modes:
            s = (scores_by_mode.get(mode) or {}).get(t)
            if not s or "error" in s:
                continue
            g = _gen_health(s)
            if g is not None and g > best_gen_v:
                best_gen_v, best_gen = g, mode
            r = _ret_health(s)
            if r is not None and r > best_ret_v:
                best_ret_v, best_ret = r, mode
        gen_name = mode_labels.get(best_gen, "—") if best_gen else "—"
        ret_name = mode_labels.get(best_ret, "—") if best_ret else "—"
        desc = type_desc.get(t, t)
        hint = f"Với {desc}: ưu tiên **{gen_name}** cho chất lượng câu trả lời" + (
            f" (truy hồi gọn nhất: {ret_name})." if ret_name != gen_name else "."
        )
        lines.append(
            f"| `{t}` | **{gen_name}** ({best_gen_v:.3f}) | {ret_name} ({best_ret_v:.3f}) | {hint} |\n"
        )
    lines.append(
        "\n*Chất lượng trả lời = trung bình(Correctness, Completeness); Truy hồi = trung bình(Recall, ChunkUtil). "
        "Đây là gợi ý tự động từ dữ liệu — nên đối chiếu với bảng chi tiết và đặc thù use-case thực tế.*\n"
    )
    return lines


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Run Ragas evaluation on a dataset.")
    parser.add_argument("--dataset", default="config/eval_ultradomain_10q.json", help="Path to evaluation dataset JSON file.")
    parser.add_argument("--judge-model", dest="judge_model", default="", help="Model ID for Ragas judge (default: from .env OPENAI_MODEL).")
    parser.add_argument("--output-json", dest="output_json", default="ragas_evaluation_report.json", help="Output JSON report filename or full path.")
    parser.add_argument("--output-md", dest="output_md", default="ragas_evaluation_report.md", help="Output MD report filename or full path.")
    parser.add_argument("--modes", default="", help="Danh sách mode cách nhau bởi dấu phẩy để chỉ chạy một tập con (vd: lightrag_opt,graphrag_opt,naive_dense). Rỗng = chạy hết các mode.")
    parser.add_argument("--eval-workers", dest="eval_workers", type=int, default=int(os.getenv("EVAL_MAX_WORKERS", "4")), help="Số thread song song cho Phase 1 (retrieval + generation). Mặc định env EVAL_MAX_WORKERS hoặc 4. Đặt 1 để chạy tuần tự.")
    parser.add_argument("--ragas-workers", dest="ragas_workers", type=int, default=int(os.getenv("RAGAS_MAX_WORKERS", "16")), help="Số worker song song cho RAGAS scoring. Mặc định env RAGAS_MAX_WORKERS hoặc 16.")
    parser.add_argument("--cache-json", dest="cache_json", default="", help="Đường dẫn file cache raw_results + ragas_datasets (vd: storage/reports/eval_cache.json). Nếu có --reuse-cache, load lại thay vì generate lại Phase 1.")
    parser.add_argument("--reuse-cache", dest="reuse_cache", action="store_true", help="Nếu set, load cache từ --cache-json và bỏ qua Phase 1 (chỉ chạy RAGAS scoring).")
    parser.add_argument("--storage-dir", dest="storage_dir", default="", help="Đường dẫn storage (artifact build sẵn). Mặc định = <project>/storage. Dùng để eval trên backup corpus khác mà không rebuild.")
    args = parser.parse_args()

    load_project_env()
    # Generator/judge đều dùng Vilao theo config/llm_config.json


    if args.storage_dir:
        storage_dir = Path(args.storage_dir)
        if not storage_dir.is_absolute():
            storage_dir = ROOT / storage_dir
    else:
        storage_dir = ROOT / "storage"
    eval_dataset_path = Path(args.dataset)
    if not eval_dataset_path.is_absolute():
        eval_dataset_path = ROOT / eval_dataset_path
    
    if not eval_dataset_path.exists():
        print(f"Error: Evaluation dataset not found at {eval_dataset_path}")
        sys.exit(1)
        
    dataset = load_json(eval_dataset_path, default=[]) or []
    if not dataset:
        print("Error: Evaluation dataset is empty.")
        sys.exit(1)

    # Thu thập danh sách loại câu hỏi (type) động: local / global / multihop / ...
    # Để chấm điểm CÔNG BẰNG: mỗi mode được tách điểm theo từng loại câu nó nhắm tới,
    # thay vì gộp chung (factoid lấn át, vùi dập global/multihop).
    from collections import Counter
    type_counts = Counter(str(item.get("type", "local")) for item in dataset)
    all_types = sorted(type_counts.keys())
    print(f"Phân bố loại câu hỏi: {dict(type_counts)}")

    modes = ["lightrag_opt", "lightrag_paper", "graphrag_opt", "graphrag_paper", "raptor", "raptor_traversal", "naive_dense", "dense_rerank", "dense_qopt", "dense_rerank_qopt", "naive"]
    # Hỗ trợ --modes để chỉ chạy tập con (tiết kiệm API khi test phase).
    if args.modes.strip():
        requested = [m.strip() for m in args.modes.split(",") if m.strip()]
        invalid = [m for m in requested if m not in modes]
        if invalid:
            print(f"Error: Unknown mode(s) in --modes: {invalid}. Valid: {modes}")
            sys.exit(1)
        modes = requested
    mode_labels = {
        "lightrag_opt": "LightRAG Optimized",
        "lightrag_paper": "LightRAG Paper",
        "graphrag_opt": "GraphRAG Optimized",
        "graphrag_paper": "GraphRAG Paper",
        "raptor": "RAPTOR Collapsed",
        "raptor_traversal": "RAPTOR Traversal",
        "naive_dense": "Naive Dense",
        "dense_rerank": "Dense + Rerank",
        "dense_qopt": "Dense + QueryOpt",
        "dense_rerank_qopt": "Dense + Rerank + QueryOpt",
        "naive": "Naive TF-IDF"
    }

    print(f"Starting RAG evaluation on {len(dataset)} questions across {len(modes)} retrieval modes...")
    print(f"Phase 1 workers: {args.eval_workers} (song song) | RAGAS workers: {args.ragas_workers}")

    # Phase 1: Generate RAG outputs for each question and mode.
    # Cache key = (dataset_filename, question, mode) để resume an toàn.
    cache_path: Path | None = None
    if args.cache_json:
        cache_path = Path(args.cache_json)
        if not cache_path.is_absolute():
            cache_path = ROOT / cache_path

    cache_by_key: dict[str, dict[str, Any]] = {}
    # Phiên bản code retrieval: hash nội dung các file retrieval liên quan. Khi sửa retriever
    # (GraphRAG/LightRAG/Naive/RAPTOR), hash đổi -> cache key đổi -> cache cũ (context/answer
    # pre-fix) KHÔNG bị reuse. Tránh bug điểm giả sau khi fix retriever nhưng eval vẫn dùng cache cũ.
    code_version = _retrieval_code_version()
    print(f"[Cache] retrieval code version: {code_version}")
    if args.reuse_cache and cache_path and cache_path.exists():
        cached = load_json(cache_path, default={}) or {}
        cache_by_key = cached.get("entries", {}) if isinstance(cached, dict) else {}
        cached_version = cached.get("retrieval_code_version") if isinstance(cached, dict) else None
        if cached_version != code_version:
            print(f"[Cache][CẢNH BÁO] Code retrieval đã đổi (cache={cached_version}, hiện tại={code_version}).")
            print(f"[Cache][CẢNH BÁO] Cache key giờ có suffix version mới → mọi entry cũ sẽ KHÔNG hit → Phase 1 generate lại toàn bộ.")
            print(f"[Cache][CẢNH BÁO] Nếu CHẮC CHẮN muốn ép dùng cache cũ (bỏ qua sửa code), xóa suffix version trong _cache_key. Khuyến nghị KHÔNG nên.")
        print(f"[Cache] Load {len(cache_by_key)} entries từ {cache_path} — bỏ qua Phase 1 generate.")
    elif cache_path and cache_path.exists() and not args.reuse_cache:
        cached = load_json(cache_path, default={}) or {}
        cache_by_key = cached.get("entries", {}) if isinstance(cached, dict) else {}
        cached_version = cached.get("retrieval_code_version") if isinstance(cached, dict) else None
        if cached_version != code_version:
            print(f"[Cache][CẢNH BÁO] Code retrieval đã đổi (cache={cached_version}, hiện tại={code_version}) → cache cũ tự vô hiệu, generate lại toàn bộ.")
        print(f"[Cache] Load {len(cache_by_key)} entries cũ từ {cache_path} — reuse những entry khớp, regenerate phần còn lại.")

    raw_results: list[dict[str, Any]] = []
    ragas_datasets: dict[str, list[dict[str, Any]]] = {mode: [] for mode in modes}

    import time as _time

    def _cache_key(dataset_name: str, question: str, mode: str) -> str:
        # Bao gồm code_version để cache tự vô hiệu khi code retrieval thay đổi.
        return f"{dataset_name}::{question}::{mode}::{code_version}"

    dataset_name = eval_dataset_path.name

    def _run_one(idx: int, item: dict[str, Any], mode: str) -> dict[str, Any]:
        """Chạy retrieval + generation cho 1 cặp (question, mode). Thread-safe."""
        question = item["question"]
        ground_truth = item["ground_truth"]
        q_type = item.get("type", "local")
        key = _cache_key(dataset_name, question, mode)
        if key in cache_by_key:
            entry = cache_by_key[key]
            print(f"  [Cache hit] q{idx} {mode_labels[mode]}", flush=True)
            return {"idx": idx, "mode": mode, "q_type": q_type, "item": item, "entry": entry, "cached": True}

        print(f"  [q{idx}/{len(dataset)}] {mode_labels[mode]} — retrieval...", flush=True)
        t_retrieval_start = _time.perf_counter()
        retrieved = run_retrieval_mode(mode, question, storage_dir, q_type=q_type)
        t_retrieval = _time.perf_counter() - t_retrieval_start

        t_gen_start = _time.perf_counter()
        answered = generate_vilao_answer(question, retrieved, language="Vietnamese")
        t_generation = _time.perf_counter() - t_gen_start
        t_total = t_retrieval + t_generation

        answer = str(answered.get("answer") or "").strip()
        generation_available = bool(answered.get("available")) and bool(answer)
        generation_error = str(answered.get("error") or "").strip()
        generation_model = str(answered.get("model") or vilao_model())
        if not generation_available and not generation_error:
            generation_error = "Generator returned an empty answer without an explicit error."

        chunks = retrieved.get("retrieved_chunks") or []
        contexts = [str(chunk.get("text") or "") for chunk in chunks if chunk.get("text")]
        if not contexts:
            contexts = ["No context retrieved."]

        # Metric công bằng (độc lập số chunk): correctness/completeness (LLM judge) + chunk_utilization (free).
        chunk_util = _compute_chunk_utilization(contexts, answer)
        if generation_available:
            judged = judge_answer_quality(question, answer, ground_truth)
        else:
            judged = {"answer_correctness": None, "completeness": None}

        entry = {
            "question": question,
            "contexts": contexts,
            "answer": answer,
            "ground_truth": ground_truth,
            "type": q_type,
            "answer_correctness": judged.get("answer_correctness"),
            "completeness": judged.get("completeness"),
            "chunk_utilization": chunk_util,
            "generation_available": generation_available,
            "generation_error": generation_error,
            "generation_model": generation_model,
            "retrieval_time_s": round(t_retrieval, 4),
            "generation_time_s": round(t_generation, 4),
            "total_time_s": round(t_total, 4),
        }
        print(f"    [Done] q{idx} {mode_labels[mode]}: ret={t_retrieval:.2f}s gen={t_generation:.2f}s ({len(answer)} chars)", flush=True)
        return {"idx": idx, "mode": mode, "q_type": q_type, "item": item, "entry": entry, "cached": False}

    # Danh sách task: (idx, item, mode) — giữ thứ tự ổn định.
    tasks = [(idx, item, mode) for idx, item in enumerate(dataset, start=1) for mode in modes]
    total_tasks = len(tasks)

    if args.eval_workers <= 1:
        # Tuần tự (debug hoặc tránh rate limit).
        for idx, item, mode in tasks:
            try:
                res = _run_one(idx, item, mode)
                res["entry"]["_cached"] = res["cached"]
                cache_by_key[_cache_key(dataset_name, item["question"], mode)] = {k: v for k, v in res["entry"].items() if k != "_cached"}
                ragas_datasets[mode].append(res["entry"])
                raw_results.append({
                    "question_idx": idx,
                    "question": res["entry"]["question"],
                    "mode": mode,
                    "mode_label": mode_labels[mode],
                    **{k: v for k, v in res["entry"].items()},
                })
            except Exception as e:
                print(f"  [Failed] q{idx} {mode_labels[mode]}: {e}", flush=True)
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        done_count = 0
        with ThreadPoolExecutor(max_workers=args.eval_workers) as executor:
            future_to_task = {executor.submit(_run_one, idx, item, mode): (idx, item, mode) for idx, item, mode in tasks}
            results_by_future = {}
            for future in as_completed(future_to_task):
                idx, item, mode = future_to_task[future]
                try:
                    res = future.result()
                    res["entry"]["_cached"] = res["cached"]
                    cache_by_key[_cache_key(dataset_name, item["question"], mode)] = {k: v for k, v in res["entry"].items() if k != "_cached"}
                    results_by_future[(idx, mode)] = res
                except Exception as e:
                    print(f"  [Failed] q{idx} {mode_labels[mode]}: {e}", flush=True)
                done_count += 1
                print(f"  [Progress] {done_count}/{total_tasks} tasks done", flush=True)
        # Sắp xếp lại theo thứ tự (idx, mode) để output ổn định.
        for idx, item, mode in tasks:
            res = results_by_future.get((idx, mode))
            if not res:
                continue
            ragas_datasets[mode].append(res["entry"])
            raw_results.append({
                "question_idx": idx,
                "question": res["entry"]["question"],
                "mode": mode,
                "mode_label": mode_labels[mode],
                **{k: v for k, v in res["entry"].items()},
            })

    # Lưu cache sau Phase 1 (cho lần resume sau).
    if cache_path:
        ensure_dir(cache_path.parent)
        save_json(cache_path, {"dataset": dataset_name, "modes": modes, "retrieval_code_version": code_version, "entries": cache_by_key})
        print(f"[Cache] Đã lưu {len(cache_by_key)} entries → {cache_path}")

    # Phase 2: Run RAGAS Evaluation
    print("\nPhase 2: Running RAGAS scoring (requires 'ragas' and 'datasets' libraries)...")
    
    # Monkey patch VertexAI modules to prevent langchain-community dependency issues on import
    from types import ModuleType
    
    if "langchain_community.chat_models.vertexai" not in sys.modules:
        mock_chat_vertex = ModuleType("langchain_community.chat_models.vertexai")
        mock_chat_vertex.ChatVertexAI = object
        sys.modules["langchain_community.chat_models.vertexai"] = mock_chat_vertex
        
    if "langchain_community.llms.vertexai" not in sys.modules:
        mock_llm_vertex = ModuleType("langchain_community.llms.vertexai")
        mock_llm_vertex.VertexAI = object
        sys.modules["langchain_community.llms.vertexai"] = mock_llm_vertex

    # Try importing Ragas
    ragas_installed = False
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        
        ragas_installed = True
    except ImportError as e:
        print(f"\n[WARNING] Import failed with error: {e}")
        print("Please run: pip install ragas datasets langchain-openai")
        print("Skipping Ragas metric scoring. Generating baseline answers report instead.")

    scores_by_mode = {}
    detailed_evaluation = []

    if ragas_installed:
        metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
        
        for mode in modes:
            print(f"\nEvaluating mode: {mode_labels[mode]} with Ragas...")
            mode_data = ragas_datasets[mode]
            if not mode_data:
                print(f"No data generated for mode {mode_labels[mode]}. Skipping.")
                continue

            # Convert to HuggingFace Dataset
            try:
                # Format columns
                hf_data = {
                    "question": [item["question"] for item in mode_data],
                    "contexts": [item["contexts"] for item in mode_data],
                    "answer": [item["answer"] for item in mode_data],
                    "ground_truth": [item["ground_truth"] for item in mode_data]
                }
                dataset_obj = Dataset.from_dict(hf_data)
                
                # Judge RAGAS dùng model KHÁC HỌ với generator (deepseek-v4-pro) để tránh
                # self-preference bias. Mặc định ah/sonnet-4-6; override qua --judge-model.
                llm_model = args.judge_model if args.judge_model else "ah/sonnet-4-6"
                emb_model = openai_embedding_model()
                
                from src.common.llm_service import vilao_api_key
                effective_backend = os.getenv("LLM_BACKEND", "vilao").strip().lower()
                if effective_backend == "vilao":
                    r_base_url = os.getenv("VILAO_BASE_URL", "https://api.vilao.ai/v1")
                elif effective_backend == "deepseek":
                    r_base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
                elif effective_backend == "gemini":
                    r_base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
                elif effective_backend == "openrouter":
                    r_base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
                else:
                    r_base_url = os.getenv("OPENAI_BASE_URL")

                llm = ChatOpenAI(
                    model=llm_model,
                    api_key=vilao_api_key() if effective_backend == "vilao" else os.getenv("VILAO_API_KEY", ""),
                    base_url=r_base_url
                )
                from langchain_core.embeddings import Embeddings
                
                class LocalNomicEmbeddings(Embeddings):
                    def embed_documents(self, texts: list[str]) -> list[list[float]]:
                        from src.embedding.embedding_model import encode_texts
                        # Dùng backend/model theo env (không hardcode nomic) để RAGAS chấm
                        # bằng cùng embedding với retrieval → công bằng. Đổi model embedding
                        # (.env) tự động áp dụng cho cả RAGAS.
                        return encode_texts(texts)

                    def embed_query(self, text: str) -> list[float]:
                        from src.embedding.embedding_model import encode_texts
                        return encode_texts([text])[0]
                        
                embeddings = LocalNomicEmbeddings()

                # Chấm song song để tăng tốc: Ragas gọi LLM judge cho mỗi metric x câu;
                # mặc định khá tuần tự. RunConfig.max_workers cho phép chạy đồng thời.
                eval_kwargs: dict[str, Any] = dict(
                    dataset=dataset_obj,
                    metrics=metrics,
                    llm=llm,
                    embeddings=embeddings,
                )
                try:
                    from ragas.run_config import RunConfig
                    eval_kwargs["run_config"] = RunConfig(
                        max_workers=args.ragas_workers,
                        timeout=300,
                    )
                except Exception as rc_err:
                    print(f"    [Trace] Không dùng được RunConfig song song ({rc_err}); chấm tuần tự.", flush=True)

                eval_result = evaluate(**eval_kwargs)
                
                # Convert results to DataFrame to extract scores safely
                df = eval_result.to_pandas()
                df['type'] = [item["type"] for item in mode_data]
                # Gắn metric công bằng (judge + chunk_util) từ entry vào df để tổng hợp chung.
                # None giữ nguyên (NaN trong pandas) → _metric_mean tự loại, không ép 0.
                df['answer_correctness'] = [item.get("answer_correctness") for item in mode_data]
                df['completeness'] = [item.get("completeness") for item in mode_data]
                df['chunk_utilization'] = [item.get("chunk_utilization") for item in mode_data]

                def _metric_mean(sub_df, *columns: str):
                    # Trả None nếu TOÀN BỘ câu của metric này là NaN (judge lỗi/timeout) —
                    # phân biệt với 0.0 thật. Tránh 1 mode bị lỗi đo bị ép về 0 rồi tưởng kém.
                    for col in columns:
                        if col in sub_df.columns:
                            valid = sub_df[col].dropna()
                            if len(valid) == 0:
                                return None
                            return float(valid.mean())
                    return None

                def get_metrics_summary(sub_df):
                    if sub_df.empty:
                        return None
                    return {
                        "faithfulness": _metric_mean(sub_df, "faithfulness"),
                        "answer_relevance": _metric_mean(sub_df, "answer_relevancy", "answer_relevance"),
                        "context_precision": _metric_mean(sub_df, "context_precision"),
                        "context_recall": _metric_mean(sub_df, "context_recall"),
                        "answer_correctness": _metric_mean(sub_df, "answer_correctness"),
                        "completeness": _metric_mean(sub_df, "completeness"),
                        "chunk_utilization": _metric_mean(sub_df, "chunk_utilization"),
                    }
                
                # Store split scores: overall + từng loại câu hỏi động (local/global/multihop/...)
                split_scores = {"overall": get_metrics_summary(df)}
                for t in all_types:
                    split_scores[t] = get_metrics_summary(df[df['type'] == t])
                scores_by_mode[mode] = split_scores
                
                # Store individual detailed scores
                import pandas as pd
                
                f_col = "faithfulness" if "faithfulness" in df.columns else ""
                a_col = "answer_relevancy" if "answer_relevancy" in df.columns else ("answer_relevance" if "answer_relevance" in df.columns else "")
                p_col = "context_precision" if "context_precision" in df.columns else ""
                r_col = "context_recall" if "context_recall" in df.columns else ""
                
                for i, row_data in df.iterrows():
                    q_val = row_data.get("user_input") or row_data.get("question") or ""
                    a_val = row_data.get("response") or row_data.get("answer") or ""
                    gt_val = row_data.get("reference") or row_data.get("ground_truth") or ""
                    q_type = mode_data[i]["type"]
                    
                    def get_score(col_name):
                        if not col_name:
                            return None
                        val = row_data.get(col_name)
                        if val is None or pd.isna(val):
                            return None
                        return float(val)
                        
                    detailed_evaluation.append({
                        "question": q_val,
                        "mode": mode,
                        "mode_label": mode_labels[mode],
                        "type": q_type,
                        "faithfulness": get_score(f_col),
                        "answer_relevance": get_score(a_col),
                        "context_precision": get_score(p_col),
                        "context_recall": get_score(r_col),
                        "answer_correctness": mode_data[i].get("answer_correctness"),
                        "completeness": mode_data[i].get("completeness"),
                        "chunk_utilization": mode_data[i].get("chunk_utilization"),
                        "answer": a_val,
                        "ground_truth": gt_val,
                        "generation_available": bool(mode_data[i].get("generation_available")),
                        "generation_error": str(mode_data[i].get("generation_error") or ""),
                        "generation_model": str(mode_data[i].get("generation_model") or ""),
                        "retrieval_time_s": float(mode_data[i].get("retrieval_time_s") or 0.0),
                        "generation_time_s": float(mode_data[i].get("generation_time_s") or 0.0),
                        "total_time_s": float(mode_data[i].get("total_time_s") or 0.0)
                    })
                
                print(f"Ragas scores for {mode_labels[mode]}: {scores_by_mode[mode]['overall']}")
            except Exception as e:
                print(f"Ragas evaluation failed for {mode_labels[mode]}: {e}")
                scores_by_mode[mode] = {"error": str(e)}

    # Phase 3: Generate and Export Reports
    out_dir = reports_dir(storage_dir)
    ensure_dir(out_dir)

    json_report_path = Path(args.output_json)
    if not json_report_path.is_absolute():
        json_report_path = out_dir / json_report_path.name

    md_report_path = Path(args.output_md)
    if not md_report_path.is_absolute():
        md_report_path = out_dir / md_report_path.name

    # Save detailed JSON
    report_payload = {
        "timestamp": os.getenv("CURRENT_TIME", ""),
        "ragas_installed": ragas_installed,
        "modes_evaluated": mode_labels,
        "overall_scores": scores_by_mode,
        "detailed_results": detailed_evaluation if ragas_installed else raw_results
    }
    save_json(json_report_path, report_payload)

    # Helper function to build markdown score table
    def _cell(v):
        return "N/A" if v is None else f"{float(v):.4f}"

    def build_generation_table(scores_dict, split_key=None):
        """Trục GENERATION: chất lượng câu trả lời — KHÔNG phụ thuộc số chunk truy hồi.
        answer_correctness + completeness là 2 cột chủ đạo để xếp hạng công bằng."""
        lines = [
            "| Chế độ RAG | Answer Correctness | Completeness | Answer Relevance | Faithfulness |\n",
            "| :--- | :---: | :---: | :---: | :---: |\n",
        ]
        for mode in modes:
            m_data = scores_dict.get(mode, {})
            m_scores = (m_data.get(split_key) if split_key else m_data) if (m_data and "error" not in m_data) else None
            if not m_scores or "error" in m_scores:
                lines.append(f"| **{mode_labels[mode]}** | *Không có dữ liệu* | - | - | - |\n")
                continue
            lines.append(
                f"| **{mode_labels[mode]}** | {_cell(m_scores.get('answer_correctness'))} | "
                f"{_cell(m_scores.get('completeness'))} | {_cell(m_scores.get('answer_relevance'))} | "
                f"{_cell(m_scores.get('faithfulness'))} |\n"
            )
        return lines

    def build_retrieval_table(scores_dict, split_key=None):
        """Trục RETRIEVAL: chất lượng truy hồi. context_recall + chunk_utilization là tín hiệu
        công bằng; context_precision CHỈ để tham khảo (thiên vị retriever kéo hẹp)."""
        lines = [
            "| Chế độ RAG | Context Recall | Chunk Utilization | Context Precision* |\n",
            "| :--- | :---: | :---: | :---: |\n",
        ]
        for mode in modes:
            m_data = scores_dict.get(mode, {})
            m_scores = (m_data.get(split_key) if split_key else m_data) if (m_data and "error" not in m_data) else None
            if not m_scores or "error" in m_scores:
                lines.append(f"| **{mode_labels[mode]}** | *Không có dữ liệu* | - | - |\n")
                continue
            lines.append(
                f"| **{mode_labels[mode]}** | {_cell(m_scores.get('context_recall'))} | "
                f"{_cell(m_scores.get('chunk_utilization'))} | {_cell(m_scores.get('context_precision'))} |\n"
            )
        return lines

    def build_split_tables(scores_dict, split_key=None):
        out = ["\n**Trục Generation (chất lượng câu trả lời — độc lập số chunk):**\n"]
        out.extend(build_generation_table(scores_dict, split_key))
        out.append("\n**Trục Retrieval (chất lượng truy hồi):**\n")
        out.extend(build_retrieval_table(scores_dict, split_key))
        return out

    # Generate Markdown Report
    md_lines = [
        "# Báo Cáo Đánh Giá RAG - So Sánh Công Bằng Theo 2 Trục\n",
        f"**Thời gian đánh giá:** {os.getenv('CURRENT_TIME', 'June 2026')}\n",
        f"Báo cáo đánh giá {len(modes)} chế độ RAG theo **2 trục tách biệt** (chuẩn 2026): "
        "trục Generation đo chất lượng câu trả lời (correctness/completeness, độc lập số chunk), "
        "trục Retrieval đo chất lượng truy hồi. **KHÔNG dùng điểm trung bình gộp** vì nó thiên vị "
        "retriever kéo hẹp.\n",
        f"**Phân bố loại câu hỏi:** {dict(type_counts)} (tổng {len(dataset)} câu)\n",
        "> [!IMPORTANT]\n"
        "> `Context Precision*` chỉ để THAM KHẢO — nó phạt retriever kéo rộng ngữ cảnh "
        "(LightRAG/RAPTOR/GraphRAG) kể cả khi câu trả lời tốt hơn. Hãy xếp hạng theo "
        "**Answer Correctness + Completeness** (trục Generation) và **Context Recall + Chunk Utilization** "
        "(trục Retrieval), KHÔNG theo precision.\n",
        "## 1. Bảng Điểm Số (2 trục)\n"
    ]

    if ragas_installed and scores_by_mode:
        md_lines.append(f"### 1.1. Tổng hợp {len(dataset)} câu\n")
        md_lines.extend(build_split_tables(scores_by_mode, split_key="overall"))

        section_idx = 2
        for t in all_types:
            md_lines.append(f"\n### 1.{section_idx}. Loại câu hỏi `{t}` ({type_counts[t]} câu)\n")
            md_lines.extend(build_split_tables(scores_by_mode, split_key=t))
            section_idx += 1

        md_lines.append("\n*Chú thích: Điểm số nằm trong khoảng [0, 1]. Điểm càng cao hiệu năng càng tốt.*\n")
        md_lines.append(
            "\n> [!NOTE]\n"
            "> **Đọc bảng cho đúng:** so sánh các mode **trong cùng một loại câu hỏi** (cùng bảng con), "
            "KHÔNG so chéo loại. Xếp hạng theo trục Generation (correctness/completeness) cho \"chất lượng "
            "trả lời\", trục Retrieval (recall/utilization) cho \"chất lượng truy hồi\".\n"
        )

        # Radar chart + Use-case map (tự sinh) — chèn ngay sau bảng điểm.
        radar_rel = _render_radar_charts(scores_by_mode, modes, mode_labels, out_dir)
        if radar_rel:
            md_lines.append("\n## 1b. Biểu Đồ Radar (hình dạng mạnh/yếu mỗi chiến lược)\n")
            md_lines.append(f"![Radar so sánh tất cả chế độ]({radar_rel})\n")
            md_lines.append(
                "\n*Mỗi trục là một metric [0,1]. Diện tích lớn = mạnh toàn diện; hình dạng lệch cho thấy "
                "thế mạnh chuyên biệt (vd nhọn về Completeness = giỏi câu cần tổng hợp).*\n"
            )

        md_lines.append("\n## 1c. Khuyến Nghị Use-case (tự sinh từ dữ liệu)\n")
        md_lines.extend(_build_usecase_recommendations(scores_by_mode, all_types, modes, mode_labels))
        md_lines.append(
            "\n> Tiêu chí **Diversity / Empowerment** (cho câu sensemaking) được đo riêng bằng pairwise "
            "win-rate — xem `winrate_report.md`.\n"
        )
    else:
        md_lines.append("> [!WARNING]\n")
        md_lines.append("> Thư viện `ragas` chưa được cài đặt hoặc quá trình chấm điểm bị lỗi. Dưới đây là danh sách các câu trả lời thô được sinh ra bởi các chế độ để đối chiếu.\n\n")

    md_lines.append("## 2. Thời Gian Xử Lý (retrieval + generation)\n")
    md_lines.append("| Chế độ RAG | Thời gian retrieval (s) | Thời gian generation (s) | Tổng thời gian (s) |\n")
    md_lines.append("| :--- | :---: | :---: | :---: |\n")
    # Tính thời gian trung bình mỗi mode từ detailed_evaluation
    time_by_mode: dict[str, dict[str, list[float]]] = {}
    source_rows = detailed_evaluation if detailed_evaluation else raw_results
    for row in source_rows:
        m = row.get("mode") or ""
        time_by_mode.setdefault(m, {"retrieval": [], "generation": [], "total": []})
        time_by_mode[m]["retrieval"].append(float(row.get("retrieval_time_s") or 0.0))
        time_by_mode[m]["generation"].append(float(row.get("generation_time_s") or 0.0))
        time_by_mode[m]["total"].append(float(row.get("total_time_s") or 0.0))
    for mode in modes:
        tm = time_by_mode.get(mode, {"retrieval": [], "generation": [], "total": []})
        def _avg(values: list[float]) -> float:
            return sum(values) / len(values) if values else 0.0
        md_lines.append(
            f"| **{mode_labels[mode]}** | {_avg(tm['retrieval']):.2f} | {_avg(tm['generation']):.2f} | {_avg(tm['total']):.2f} |\n"
        )
    md_lines.append("\n*Thời gian trung bình trên mỗi câu hỏi (giây).*\n\n")

    md_lines.append("## 3. Chi Tiết Câu Trả Lời Từng Câu Hỏi\n")
    
    for q_idx, item in enumerate(dataset, start=1):
        question = item["question"]
        ground_truth = item["ground_truth"]
        q_type = item.get("type", "local").upper()
        
        md_lines.append(f"### Câu hỏi {q_idx} [{q_type}]: {question}\n")
        md_lines.append(f"**Câu trả lời mẫu (Ground Truth):**\n> {ground_truth}\n\n")
        
        # Display answers for each mode
        for mode in modes:
            # Find matching answer
            match = next((res for res in raw_results if res["question_idx"] == q_idx and res["mode"] == mode), None)
            if match:
                md_lines.append(f"#### ❖ {mode_labels[mode]}\n")
                if ragas_installed:
                    det = next((d for d in detailed_evaluation if d["question"] == question and d["mode"] == mode), None)
                    if det:
                        def _f(v, d=det):
                            return "N/A" if d.get(v) is None else f"{float(d[v]):.2f}"
                        md_lines.append(
                            f"*Generation: Correctness={_f('answer_correctness')} | Completeness={_f('completeness')} | "
                            f"AnswerRel={_f('answer_relevance')} | Faithfulness={_f('faithfulness')}*  \n"
                            f"*Retrieval: Recall={_f('context_recall')} | ChunkUtil={_f('chunk_utilization')} | "
                            f"Precision*={_f('context_precision')}*\n\n"
                        )
                answer_text = str(match.get('answer') or '').strip()
                generation_error = str(match.get('generation_error') or '').strip()
                generation_model = str(match.get('generation_model') or '').strip()
                if answer_text:
                    md_lines.append(f"**Câu trả lời:**\n\n{answer_text}\n\n")
                else:
                    md_lines.append("> [!WARNING]\n")
                    md_lines.append("> Generator không sinh được câu trả lời.\n")
                    if generation_model:
                        md_lines.append(f"> Model: `{generation_model}`\n")
                    if generation_error:
                        md_lines.append(f"> Lỗi: `{generation_error}`\n")
                    md_lines.append("\n")
        md_lines.append("---\n")

    with open(md_report_path, "w", encoding="utf-8") as f:
        f.writelines(md_lines)

    print("\nEvaluation completed successfully!")
    print(f"- Detailed JSON report: {json_report_path}")
    print(f"- Summary Markdown report: {md_report_path}")


if __name__ == "__main__":
    main()
