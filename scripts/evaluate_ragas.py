from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.env import load_project_env
from src.common.openai_service import (
    generate_openai_answer,
    openai_ready,
    openai_model,
    openai_embedding_model,
)
from src.common.storage_paths import reports_dir
from src.common.utils import ensure_dir, load_json, save_json
from src.embedding.embedding_model import run_naive_dense_query
from src.naive_rag.pipeline import run_naive_query
from src.retrieval.artifact_retriever import retrieve_artifact_rag
from src.retrieval.lightrag_dual_retriever import retrieve_lightrag_dual


def run_retrieval_mode(mode: str, query: str, storage_dir: Path) -> dict[str, Any]:
    if mode == "lightrag":
        return retrieve_lightrag_dual(query, top_k=5, storage_dir=storage_dir)
    elif mode == "graphrag_local":
        return retrieve_artifact_rag(query, rag_type="GraphRAG", mode="local", top_k=5, storage_dir=storage_dir)
    elif mode == "graphrag_global":
        return retrieve_artifact_rag(query, rag_type="GraphRAG", mode="global", top_k=3, storage_dir=storage_dir)
    elif mode == "graphrag_hybrid":
        return retrieve_artifact_rag(query, rag_type="GraphRAG", mode="hybrid", top_k=5, storage_dir=storage_dir)
    elif mode == "naive_dense":
        return run_naive_dense_query(query, top_k=5, storage_dir=storage_dir)
    elif mode == "naive":
        return run_naive_query(query, top_k=5, storage_dir=storage_dir)
    else:
        raise ValueError(f"Unknown mode: {mode}")


def main() -> None:
    load_project_env()
    if not openai_ready():
        print("Error: OPENAI_API_KEY is not set in your environment or .env file.")
        sys.exit(1)

    storage_dir = ROOT / "storage"
    eval_dataset_path = ROOT / "config" / "eval_dataset.json"
    
    if not eval_dataset_path.exists():
        print(f"Error: Evaluation dataset not found at {eval_dataset_path}")
        sys.exit(1)
        
    dataset = load_json(eval_dataset_path, default=[]) or []
    if not dataset:
        print("Error: Evaluation dataset is empty.")
        sys.exit(1)

    modes = ["lightrag", "graphrag_local", "graphrag_global", "graphrag_hybrid", "naive_dense", "naive"]
    mode_labels = {
        "lightrag": "LightRAG Dual",
        "graphrag_local": "GraphRAG Local",
        "graphrag_global": "GraphRAG Global",
        "graphrag_hybrid": "GraphRAG Hybrid",
        "naive_dense": "Naive Dense",
        "naive": "Naive TF-IDF"
    }

    print(f"Starting RAG evaluation on {len(dataset)} questions across {len(modes)} retrieval modes...")

    # Phase 1: Generate RAG outputs for each question and mode
    raw_results = []
    ragas_datasets = {mode: [] for mode in modes}

    for idx, item in enumerate(dataset, start=1):
        question = item["question"]
        ground_truth = item["ground_truth"]
        print(f"\n[{idx}/{len(dataset)}] Question: {question}")

        for mode in modes:
            print(f"  - Running mode: {mode_labels[mode]}... ", end="", flush=True)
            try:
                retrieved = run_retrieval_mode(mode, question, storage_dir)
                answered = generate_openai_answer(question, retrieved)
                
                answer = answered.get("answer") or ""
                # Extract text context from retrieved chunks
                chunks = retrieved.get("retrieved_chunks") or []
                contexts = [str(chunk.get("text") or "") for chunk in chunks if chunk.get("text")]
                if not contexts:
                    # Fallback for empty contexts
                    contexts = ["No context retrieved."]
                
                ragas_datasets[mode].append({
                    "question": question,
                    "contexts": contexts,
                    "answer": answer,
                    "ground_truth": ground_truth
                })
                
                raw_results.append({
                    "question_idx": idx,
                    "question": question,
                    "mode": mode,
                    "mode_label": mode_labels[mode],
                    "contexts": contexts,
                    "answer": answer,
                    "ground_truth": ground_truth
                })
                print("Done.")
            except Exception as e:
                print(f"Failed (Error: {e})")

    # Phase 2: Run RAGAS Evaluation
    print("\nPhase 2: Running RAGAS scoring (requires 'ragas' and 'datasets' libraries)...")
    
    # Monkey patch VertexAI modules to prevent langchain-community dependency issues on import
    import sys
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
                
                # Execute Ragas evaluate using model defined in .env
                llm_model = openai_model()
                emb_model = openai_embedding_model()
                
                llm = ChatOpenAI(model=llm_model, api_key=os.getenv("OPENAI_API_KEY"))
                embeddings = OpenAIEmbeddings(model=emb_model, api_key=os.getenv("OPENAI_API_KEY"))
                
                eval_result = evaluate(
                    dataset=dataset_obj,
                    metrics=metrics,
                    llm=llm,
                    embeddings=embeddings
                )
                
                # Convert results to DataFrame to extract scores safely
                df = eval_result.to_pandas()
                
                f_mean = float(df["faithfulness"].mean()) if "faithfulness" in df.columns else 0.0
                a_mean = float(df["answer_relevancy"].mean() if "answer_relevancy" in df.columns else (df["answer_relevance"].mean() if "answer_relevance" in df.columns else 0.0))
                p_mean = float(df["context_precision"].mean()) if "context_precision" in df.columns else 0.0
                r_mean = float(df["context_recall"].mean()) if "context_recall" in df.columns else 0.0
                
                # Store scores
                scores_by_mode[mode] = {
                    "faithfulness": f_mean,
                    "answer_relevance": a_mean,
                    "context_precision": p_mean,
                    "context_recall": r_mean
                }
                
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
                    
                    def get_score(col_name):
                        if not col_name:
                            return 0.0
                        val = row_data.get(col_name)
                        if val is None or pd.isna(val):
                            return 0.0
                        return float(val)
                        
                    detailed_evaluation.append({
                        "question": q_val,
                        "mode": mode,
                        "mode_label": mode_labels[mode],
                        "faithfulness": get_score(f_col),
                        "answer_relevance": get_score(a_col),
                        "context_precision": get_score(p_col),
                        "context_recall": get_score(r_col),
                        "answer": a_val,
                        "ground_truth": gt_val
                    })
                
                print(f"Ragas scores for {mode_labels[mode]}: {scores_by_mode[mode]}")
            except Exception as e:
                print(f"Ragas evaluation failed for {mode_labels[mode]}: {e}")
                scores_by_mode[mode] = {"error": str(e)}

    # Phase 3: Generate and Export Reports
    out_dir = reports_dir(storage_dir)
    ensure_dir(out_dir)

    json_report_path = out_dir / "ragas_evaluation_report.json"
    md_report_path = out_dir / "ragas_evaluation_report.md"

    # Save detailed JSON
    report_payload = {
        "timestamp": os.getenv("CURRENT_TIME", ""),
        "ragas_installed": ragas_installed,
        "modes_evaluated": mode_labels,
        "overall_scores": scores_by_mode,
        "detailed_results": detailed_evaluation if ragas_installed else raw_results
    }
    save_json(json_report_path, report_payload)

    # Generate Markdown Report
    md_lines = [
        "# Báo Cáo Đánh Giá RAGAS - So Sánh Hiệu Năng Các Chế Độ RAG\n",
        f"**Thời gian đánh giá:** {os.getenv('CURRENT_TIME', 'June 2026')}\n",
        "Báo cáo này đánh giá và so sánh chất lượng trích xuất ngữ cảnh và tạo câu trả lời của 6 chế độ RAG khác nhau ",
        "bằng thư viện **Ragas** trên corpus paper nghiên cứu khoa học.\n",
        "## 1. Bảng Điểm Số Tổng Hợp\n"
    ]

    if ragas_installed and scores_by_mode:
        # Build Table
        md_lines.append("| Chế độ RAG | Faithfulness (Độ trung thực) | Answer Relevance (Độ liên quan) | Context Precision (Độ chính xác) | Context Recall (Độ phủ) | Điểm Trung Bình |\n")
        md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |\n")
        for mode in modes:
            m_scores = scores_by_mode.get(mode, {})
            if "error" in m_scores or not m_scores:
                md_lines.append(f"| **{mode_labels[mode]}** | *Lỗi đánh giá* | - | - | - | - |\n")
                continue
            
            f_score = m_scores.get("faithfulness", 0.0)
            a_score = m_scores.get("answer_relevance", 0.0)
            p_score = m_scores.get("context_precision", 0.0)
            r_score = m_scores.get("context_recall", 0.0)
            avg_score = (f_score + a_score + p_score + r_score) / 4
            
            md_lines.append(
                f"| **{mode_labels[mode]}** | {f_score:.4f} | {a_score:.4f} | {p_score:.4f} | {r_score:.4f} | **{avg_score:.4f}** |\n"
            )
        
        md_lines.append("\n*Chú thích: Điểm số nằm trong khoảng [0, 1]. Điểm càng cao hiệu năng càng tốt.*\n")
    else:
        md_lines.append("> [!WARNING]\n")
        md_lines.append("> Thư viện `ragas` chưa được cài đặt hoặc quá trình chấm điểm bị lỗi. Dưới đây là danh sách các câu trả lời thô được sinh ra bởi các chế độ để đối chiếu.\n\n")

    md_lines.append("## 2. Chi Tiết Câu Trả Lời Từng Câu Hỏi\n")
    
    questions_list = [item["question"] for item in dataset]
    for q_idx, question in enumerate(questions_list, start=1):
        md_lines.append(f"### Câu hỏi {q_idx}: {question}\n")
        md_lines.append(f"**Câu trả lời mẫu (Ground Truth):**\n> {dataset[q_idx-1]['ground_truth']}\n\n")
        
        # Display answers for each mode
        for mode in modes:
            # Find matching answer
            match = next((res for res in raw_results if res["question_idx"] == q_idx and res["mode"] == mode), None)
            if match:
                md_lines.append(f"#### ❖ {mode_labels[mode]}\n")
                if ragas_installed:
                    det = next((d for d in detailed_evaluation if d["question"] == question and d["mode"] == mode), None)
                    if det:
                        md_lines.append(
                            f"*Ragas Metrics: Faithfulness={det['faithfulness']:.2f} | Answer Relevance={det['answer_relevance']:.2f} | "
                            f"Context Precision={det['context_precision']:.2f} | Context Recall={det['context_recall']:.2f}*\n\n"
                        )
                md_lines.append(f"{match['answer']}\n\n")
        md_lines.append("---\n")

    with open(md_report_path, "w", encoding="utf-8") as f:
        f.writelines(md_lines)

    print("\nEvaluation completed successfully!")
    print(f"- Detailed JSON report: {json_report_path}")
    print(f"- Summary Markdown report: {md_report_path}")


if __name__ == "__main__":
    main()
