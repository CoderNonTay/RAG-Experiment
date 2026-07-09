from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from src.common.env import load_project_env
from src.common.llm_service import openai_client, generate_vilao_answer
from src.common.utils import ensure_dir, load_json, save_json

# Prompt mẫu cho LLM Judge chấm điểm các câu trả lời
JUDGE_PROMPT = """Bạn là một chuyên gia đánh giá độc lập hệ thống RAG (Retrieval-Augmented Generation).
Hãy so sánh Câu trả lời của RAG dưới đây với Câu trả lời mẫu (Ground Truth) và chấm điểm trên thang điểm từ 1 đến 5 cho 3 tiêu chí sau:

1. **Độ chính xác (Accuracy)**: Câu trả lời của RAG có chứa thông tin sai lệch so với Ground Truth không?
   - 5: Hoàn toàn chính xác, không sai lệch.
   - 1: Sai hoàn toàn hoặc bịa đặt thông tin trái ngược với Ground Truth.
   (Lưu ý: Nếu RAG trả lời "Không đủ thông tin để xác định" và điều này phù hợp với việc dữ liệu bị thiếu/thiếu trong nguồn thì nên cho điểm trung bình hoặc cao nếu RAG trung thực, tránh phạt nặng nếu RAG nói không biết thay vì nói bừa).

2. **Độ đầy đủ (Completeness)**: Câu trả lời của RAG có cung cấp đầy đủ thông tin cốt lõi để giải quyết câu hỏi như trong Ground Truth không?
   - 5: Đầy đủ tất cả các ý chính.
   - 1: Không cung cấp bất kỳ thông tin hữu ích nào hoặc trả lời sai lệch hoàn toàn.

3. **Độ mạch lạc (Coherence)**: Câu trả lời của RAG có rõ ràng, mạch lạc, dễ hiểu và viết bằng tiếng Việt tự nhiên không?
   - 5: Rất mạch lạc, hành văn trôi chảy, phân nhóm rõ ràng.
   - 1: Rất lủng củng, khó hiểu, hoặc không đọc được.

Dưới đây là thông tin chi tiết:
[Câu hỏi]: {question}
[Câu trả lời mẫu - Ground Truth]: {ground_truth}
[Câu trả lời của RAG]: {answer}

Bạn PHẢI trả về kết quả ở định dạng JSON chính xác như sau:
{{
  "accuracy": 5,
  "accuracy_reason": "Lý do ngắn gọn bằng tiếng Việt...",
  "completeness": 4,
  "completeness_reason": "Lý do ngắn gọn bằng tiếng Việt...",
  "coherence": 5,
  "coherence_reason": "Lý do ngắn gọn bằng tiếng Việt..."
}}
Chú ý: Chỉ trả về chuỗi JSON thô, không kèm bất cứ định dạng markdown hay ký tự bao bọc khác.
"""


def _repair_truncated_json(text: str) -> str:
    """Thử đóng JSON object bị cắt ở cuối output."""
    raw = text.strip()
    if not raw or raw.endswith("}"):
        return text

    candidates = [raw + '"}']
    last_comma = raw.rfind(",")
    if last_comma != -1:
        candidates.append(raw[:last_comma].rstrip() + "}")

    last_quote = raw.rfind('"')
    if last_quote != -1:
        candidates.append(raw[:last_quote + 1].rstrip() + "}")

    for candidate in candidates:
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            continue
    return text

def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate generated answers using LLM judge.")
    parser.add_argument("--input-json", dest="input_json", default="ragas_evaluation_report.json", help="Input JSON report name or full path.")
    parser.add_argument("--output-json", dest="output_json", default="llm_judge_evaluation_report.json", help="Output JSON report name or full path.")
    parser.add_argument("--output-md", dest="output_md", default="llm_judge_evaluation_report.md", help="Output MD report name or full path.")
    parser.add_argument("--judge-model", dest="judge_model", default="", help="Model ID for LLM judge (default: from .env OPENAI_MODEL).")
    parser.add_argument("--judge-workers", dest="judge_workers", type=int, default=int(os.getenv("JUDGE_MAX_WORKERS", "4")), help="Số thread song song cho LLM judge. Mặc định env JUDGE_MAX_WORKERS hoặc 4. Đặt 1 để tuần tự.")
    args = parser.parse_args()

    load_project_env()
    client = openai_client()
    # Judge dùng model KHÁC HỌ với generator (deepseek-v4-pro) để tránh self-preference
    # bias. Mặc định ah/sonnet-4-6; override qua --judge-model.
    model_name = args.judge_model if args.judge_model else "ah/sonnet-4-6"

    if not client:
        print("Error: Vilao client could not be initialized. Check config/llm_config.json and VILAO_API_KEY.")
        sys.exit(1)

    storage_dir = ROOT / "storage"
    out_dir = storage_dir / "reports"
    
    ragas_report_path = Path(args.input_json)
    if not ragas_report_path.is_absolute():
        ragas_report_path = out_dir / ragas_report_path.name
    
    if not ragas_report_path.exists():
        print(f"Error: Could not find Ragas evaluation report at {ragas_report_path}")
        print("Please run evaluate_ragas.py first to generate the raw answers.")
        sys.exit(1)

    print(f"Reading generated answers from {ragas_report_path}...")
    report_data = load_json(ragas_report_path, default={}) or {}
    detailed_results = report_data.get("detailed_results", [])
    
    if not detailed_results:
        print("Error: 'detailed_results' is empty in the report.")
        sys.exit(1)

    print(f"Loaded {len(detailed_results)} RAG outputs. Starting LLM-as-a-Judge evaluation...")
    
    evaluated_results = []
    scores_by_mode = {}
    
    modes = report_data.get("modes_evaluated", {
        "lightrag_opt": "LightRAG Optimized",
        "lightrag_paper": "LightRAG Paper",
        "graphrag_opt": "GraphRAG Optimized",
        "graphrag_paper": "GraphRAG Paper",
        "raptor": "RAPTOR Collapsed",
        "raptor_traversal": "RAPTOR Traversal",
        "naive_dense": "Naive Dense",
        "naive": "Naive TF-IDF"
    })

    # Thu thập danh sách loại câu hỏi (type) động để tách điểm công bằng.
    from collections import Counter
    type_counts = Counter(str(item.get("type", "local")) for item in detailed_results)
    all_types = sorted(type_counts.keys())
    print(f"Phân bố loại câu hỏi: {dict(type_counts)}")

    # Khởi tạo lưu trữ điểm số: overall + từng type động (local/global/multihop/relation/...).
    for mode_key in modes.keys():
        scores_by_mode[mode_key] = {
            s_type: {"accuracy": [], "completeness": [], "coherence": []}
            for s_type in ["overall"] + all_types
        }

    import time
    import random

    def _judge_one(idx: int, item: dict[str, Any]) -> dict[str, Any]:
        """Chấm 1 (question, mode) bằng LLM judge. Thread-safe (mỗi thread dùng prompt riêng)."""
        question = item["question"]
        ground_truth = item["ground_truth"]
        mode = item["mode"]
        mode_label = item.get("mode_label") or modes.get(mode, mode)
        answer = item["answer"]
        q_type = item.get("type", "local")
        generation_available = bool(item.get("generation_available", bool(str(answer).strip())))
        generation_error = str(item.get("generation_error") or "").strip()
        generation_model = str(item.get("generation_model") or "").strip()

        prompt = JUDGE_PROMPT.format(question=question, ground_truth=ground_truth, answer=answer)

        max_retries = 5
        backoff_factor = 2.0
        judge_time_start = time.perf_counter()

        for attempt in range(max_retries):
            try:
                response = client.responses.create(
                    model=model_name,
                    instructions="You evaluate RAG answers strictly based on instructions and return JSON.",
                    input=prompt,
                    max_output_tokens=900,
                    temperature=0.0
                )
                output_text = str(getattr(response, "output_text", "") or "").strip()

                # Làm sạch chuỗi JSON thô
                if output_text.startswith("```json"):
                    output_text = output_text[7:]
                if output_text.endswith("```"):
                    output_text = output_text[:-3]
                output_text = output_text.strip()

                try:
                    judge_data = json.loads(output_text)
                except json.JSONDecodeError as json_error:
                    repaired_text = _repair_truncated_json(output_text)
                    if repaired_text == output_text:
                        raise
                    try:
                        judge_data = json.loads(repaired_text)
                    except json.JSONDecodeError:
                        raise json_error

                acc = float(judge_data.get("accuracy", 3.0))
                comp = float(judge_data.get("completeness", 3.0))
                coh = float(judge_data.get("coherence", 3.0))
                judge_time = time.perf_counter() - judge_time_start

                result_item = {
                    "question": question,
                    "mode": mode,
                    "mode_label": mode_label,
                    "type": q_type,
                    "answer": answer,
                    "ground_truth": ground_truth,
                    "accuracy": acc,
                    "accuracy_reason": judge_data.get("accuracy_reason", ""),
                    "completeness": comp,
                    "completeness_reason": judge_data.get("completeness_reason", ""),
                    "coherence": coh,
                    "coherence_reason": judge_data.get("coherence_reason", ""),
                    "generation_available": generation_available,
                    "generation_error": generation_error,
                    "generation_model": generation_model,
                    "judge_time_s": round(judge_time, 4),
                    "_success": True,
                }
                print(f"  [Done {idx}/{len(detailed_results)}] {mode_label} q='{question[:35]}...' acc={acc} comp={comp} coh={coh} ({judge_time:.2f}s)", flush=True)
                return result_item

            except Exception as e:
                error_msg = str(e).lower()
                is_rate_limit = any(term in error_msg for term in ["rate_limit", "429", "too many requests", "overloaded", "resource_exhausted"])
                if is_rate_limit and attempt < max_retries - 1:
                    sleep_time = (backoff_factor ** attempt) + random.uniform(0.5, 1.5)
                    print(f"  [Rate Limit {idx}] {mode_label} chờ {sleep_time:.2f}s (lần {attempt + 1}/{max_retries})", flush=True)
                    time.sleep(sleep_time)
                else:
                    print(f"  [Error {idx}] {mode_label} thất bại (lần {attempt + 1}/{max_retries}): {e}", flush=True)
                    if attempt < max_retries - 1:
                        time.sleep(2.0)
                    else:
                        print(f"  [Warning {idx}] {mode_label} thử lại tối đa, bỏ qua.", flush=True)

        return {"question": question, "mode": mode, "mode_label": mode_label, "type": q_type,
                "answer": answer, "ground_truth": ground_truth,
                "accuracy": 0.0, "accuracy_reason": "Không chấm được do LLM judge thất bại.",
                "completeness": 0.0, "completeness_reason": "Không chấm được do LLM judge thất bại.",
                "coherence": 0.0, "coherence_reason": "Không chấm được do LLM judge thất bại.",
                "generation_available": generation_available, "generation_error": generation_error,
                "generation_model": generation_model, "judge_time_s": 0.0, "_success": False}

    print(f"Starting LLM-as-a-Judge on {len(detailed_results)} results with {args.judge_workers} workers...")

    if args.judge_workers <= 1:
        # Tuần tự (debug). Giữ delay giãn cách 1.5s như bản gốc.
        for idx, item in enumerate(detailed_results, start=1):
            print(f"[{idx}/{len(detailed_results)}] Evaluating [{item.get('mode_label') or modes.get(item.get('mode'), '')}] '{item['question'][:40]}...'")
            if idx > 1:
                time.sleep(1.5)
            evaluated_results.append(_judge_one(idx, item))
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=args.judge_workers) as executor:
            future_to_idx = {executor.submit(_judge_one, idx, item): idx for idx, item in enumerate(detailed_results, start=1)}
            done_count = 0
            for future in as_completed(future_to_idx):
                try:
                    evaluated_results.append(future.result())
                except Exception as e:
                    idx = future_to_idx[future]
                    print(f"  [Failed {idx}] {e}", flush=True)
                done_count += 1
                if done_count % 10 == 0 or done_count == len(detailed_results):
                    print(f"  [Progress] {done_count}/{len(detailed_results)} judged", flush=True)

    # Sắp xếp lại theo thứ tự gốc (idx) để output ổn định.
    evaluated_results.sort(key=lambda r: detailed_results.index(
        next(d for d in detailed_results if d["question"] == r["question"] and d["mode"] == r["mode"])
    ) if any(d["question"] == r["question"] and d["mode"] == r["mode"] for d in detailed_results) else 0)

    # Ghi nhận điểm số từ kết quả (chỉ entry thành công).
    for res in evaluated_results:
        if not res.get("_success"):
            continue
        mode = res["mode"]
        q_type = res["type"]
        if mode not in scores_by_mode:
            scores_by_mode[mode] = {s_type: {"accuracy": [], "completeness": [], "coherence": []}
                                    for s_type in ["overall"] + all_types}
        for score_type in ["overall"] + ([q_type] if q_type in scores_by_mode[mode] else []):
            scores_by_mode[mode][score_type]["accuracy"].append(res["accuracy"])
            scores_by_mode[mode][score_type]["completeness"].append(res["completeness"])
            scores_by_mode[mode][score_type]["coherence"].append(res["coherence"])
        res.pop("_success", None)

    # Tính toán điểm trung bình
    summarized_scores = {}
    for mode_key, name in modes.items():
        summarized_scores[mode_key] = {}
        for s_type in ["overall"] + all_types:
            mode_stats = scores_by_mode[mode_key].get(s_type, {"accuracy": [], "completeness": [], "coherence": []})
            acc_list = mode_stats["accuracy"]
            comp_list = mode_stats["completeness"]
            coh_list = mode_stats["coherence"]
            
            if acc_list:
                avg_acc = sum(acc_list) / len(acc_list)
                avg_comp = sum(comp_list) / len(comp_list)
                avg_coh = sum(coh_list) / len(coh_list)
                overall_avg = (avg_acc + avg_comp + avg_coh) / 3.0
                summarized_scores[mode_key][s_type] = {
                    "accuracy": avg_acc,
                    "completeness": avg_comp,
                    "coherence": avg_coh,
                    "average": overall_avg
                }
            else:
                summarized_scores[mode_key][s_type] = {
                    "accuracy": 0.0,
                    "completeness": 0.0,
                    "coherence": 0.0,
                    "average": 0.0
                }

    # Xuất báo cáo
    json_report_path = Path(args.output_json)
    if not json_report_path.is_absolute():
        json_report_path = out_dir / json_report_path.name

    md_report_path = Path(args.output_md)
    if not md_report_path.is_absolute():
        md_report_path = out_dir / md_report_path.name
    
    save_json(json_report_path, {
        "timestamp": report_data.get("timestamp", ""),
        "judge_model": model_name,
        "modes": modes,
        "scores": summarized_scores,
        "details": evaluated_results
    })

    # Hàm tạo bảng markdown
    def make_md_table(split_key: str) -> list[str]:
        lines = []
        lines.append("| Chế độ RAG | Độ chính xác (Accuracy) | Độ đầy đủ (Completeness) | Độ mạch lạc (Coherence) | Điểm trung bình (1-5) |\n")
        lines.append("| :--- | :---: | :---: | :---: | :---: |\n")
        for m_key, m_name in modes.items():
            stats = summarized_scores[m_key].get(split_key, {})
            lines.append(
                f"| **{m_name}** | {stats.get('accuracy', 0.0):.2f} / 5 | {stats.get('completeness', 0.0):.2f} / 5 | "
                f"{stats.get('coherence', 0.0):.2f} / 5 | **{stats.get('average', 0.0):.2f} / 5** |\n"
            )
        return lines

    md_content = [
        "# Báo Cáo Đánh Giá RAG - Sử dụng LLM-as-a-Judge\n",
        f"**Mô hình giám khảo:** `{model_name}`\n\n",
        "Báo cáo này chấm điểm chất lượng câu trả lời bằng cách dùng một mô hình ngôn ngữ lớn làm giám khảo (LLM Judge), ",
        "đối chiếu câu trả lời tiếng Việt được sinh ra bởi các chế độ RAG với câu trả lời mẫu chuẩn (Ground Truth) để chấm điểm từ 1 đến 5.\n\n",
        "## 1. Bảng Điểm Số Tổng Hợp\n",
        "### 1.1. Bảng Điểm Chung (Tất cả câu hỏi)\n"
    ]
    md_content.extend(make_md_table("overall"))

    # Bảng điểm tách theo từng loại câu hỏi (local/global/multihop/relation/...) động.
    type_titles = {
        "local": "Local (Chi tiết)",
        "global": "Global (Tổng hợp)",
        "multihop": "Multi-hop (Suy luận đa bước)",
        "relation": "Relation (Quan hệ)",
    }
    for i, t in enumerate(all_types, start=2):
        title = type_titles.get(t, t.capitalize())
        md_content.append(f"\n### 1.{i}. Bảng Điểm Cho Câu Hỏi {title}\n")
        md_content.extend(make_md_table(t))

    md_content.append("\n## 2. Thời Gian Chấm Điểm Của Judge (giây)\n")
    md_content.append("| Chế độ RAG | Thời gian chấm TB (s) |\n")
    md_content.append("| :--- | :---: |\n")
    judge_time_by_mode: dict[str, list[float]] = {}
    for res in evaluated_results:
        m = res.get("mode") or ""
        judge_time_by_mode.setdefault(m, []).append(float(res.get("judge_time_s") or 0.0))
    # Đảm bảo tất cả mode từ report gốc đều xuất hiện
    all_modes = list(dict.fromkeys([r.get("mode") for r in evaluated_results if r.get("mode")]))
    for m in all_modes:
        times = judge_time_by_mode.get(m, [])
        avg_t = sum(times) / len(times) if times else 0.0
        mode_label = next((r.get("mode_label") for r in evaluated_results if r.get("mode") == m), m)
        md_content.append(f"| **{mode_label}** | {avg_t:.2f} |\n")
    md_content.append("\n*Thời gian trung bình LLM Judge chấm mỗi câu trả lời (giây).*\n")

    md_content.append("\n## 3. Chi tiết Đánh giá Từng Câu Hỏi\n")
    
    # Gom nhóm kết quả theo câu hỏi để hiển thị so sánh trực tiếp
    questions_map = {}
    for res in evaluated_results:
        q = res["question"]
        if q not in questions_map:
            questions_map[q] = {
                "ground_truth": res["ground_truth"],
                "type": res["type"],
                "modes_results": []
            }
        questions_map[q]["modes_results"].append(res)

    for q_idx, (q_text, q_data) in enumerate(questions_map.items(), start=1):
        md_content.append(f"\n### Câu hỏi {q_idx} [{q_data['type'].upper()}]: {q_text}\n")
        md_content.append(f"**Ground Truth:** {q_data['ground_truth']}\n\n")
        
        for m_res in q_data["modes_results"]:
            md_content.append(f"#### ❖ {m_res['mode_label']}\n")
            md_content.append(
                f"*Điểm số: Accuracy={m_res['accuracy']:.0f} | Completeness={m_res['completeness']:.0f} | Coherence={m_res['coherence']:.0f}*\n\n"
            )
            if not str(m_res.get('answer') or '').strip():
                md_content.append("> [!WARNING]\n")
                md_content.append("> Generator không sinh được câu trả lời; điểm thấp ở mục này có thể do lỗi generator, không phản ánh riêng chất lượng retrieval.\n")
                if m_res.get("generation_model"):
                    md_content.append(f"> Model: `{m_res['generation_model']}`\n")
                if m_res.get("generation_error"):
                    md_content.append(f"> Lỗi: `{m_res['generation_error']}`\n")
                md_content.append("\n")
            md_content.append(f"**Trả lời:** {m_res['answer']}\n\n")
            md_content.append(f"**Nhận xét của Judge:**\n")
            md_content.append(f"- *Chính xác:* {m_res['accuracy_reason']}\n")
            md_content.append(f"- *Đầy đủ:* {m_res['completeness_reason']}\n")
            md_content.append(f"- *Mạch lạc:* {m_res['coherence_reason']}\n\n")
        md_content.append("---\n")

    with open(md_report_path, "w", encoding="utf-8") as f:
        f.writelines(md_content)

    print("\nLLM-as-a-Judge evaluation completed successfully!")
    print(f"- JSON Report: {json_report_path}")
    print(f"- Markdown Report: {md_report_path}")

if __name__ == "__main__":
    main()
