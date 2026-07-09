from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

# Console Windows (cp1252) không in được ký tự tiếng Việt trong các dòng print()
# trace của retriever (vd "[Trace LightRAG] Đang trích xuất...") → UnicodeEncodeError
# làm chết cả retrieval. force_utf8_console() ép UTF-8, có tầng dự phòng bọc stream
# chống crash khi môi trường chạy không hỗ trợ reconfigure (VS Code debugger...).
from src.common.console import force_utf8_console

force_utf8_console()

from src.common.env import load_project_env
from src.common.llm_service import generate_vilao_answer, vilao_model
from src.common.storage_paths import store_path
from src.common.utils import load_json, project_root
from src.embedding.embedding_model import run_naive_dense_query
from src.naive_rag.pipeline import run_naive_query
from src.retrieval.artifact_retriever import retrieve_graphrag_paper, retrieve_graphrag_opt
from src.retrieval.lightrag_dual_retriever import retrieve_lightrag_dual, retrieve_lightrag_paper, retrieve_lightrag_opt
from src.retrieval.dense_variants import retrieve_dense_rerank, retrieve_dense_qopt, retrieve_dense_rerank_qopt
from src.raptor import retrieve_raptor, retrieve_raptor_traversal


ROOT = project_root()
STORAGE_DIR = ROOT / "storage"

# Các corpus có thể kiểm thử. Chỉ corpus nào có chunk_store.json mới hiện trong UI.
CORPUS_OPTIONS = {
    "Luật giao thông VN (mặc định)": ROOT / "storage",
    "HotpotQA (nhiễu cao, EN)": ROOT / "storage_hotpotqa",
    "UltraDomain (legal+fin, EN)": ROOT / ".." / "backup_en_2026-06-25" / "storage",
    "2wiki (multi-hop, EN)": ROOT / "storage" / "archive" / "2wiki",
}


def _available_corpora() -> dict[str, "Path"]:
    from pathlib import Path as _P
    avail = {}
    for label, sdir in CORPUS_OPTIONS.items():
        if (_P(sdir) / "stores" / "documents" / "chunk_store.json").exists():
            avail[label] = _P(sdir)
    return avail or {"Luật giao thông VN (mặc định)": STORAGE_DIR}


MODE_OPTIONS = {
    "LightRAG Paper": ("lightrag_paper", ""),
    "LightRAG Optimized": ("lightrag_opt", ""),
    "GraphRAG Paper": ("graphrag_paper", ""),
    "GraphRAG Optimized": ("graphrag_opt", ""),
    "RAPTOR Collapsed": ("raptor", "collapsed_tree"),
    "RAPTOR Traversal": ("raptor_traversal", "tree_traversal"),
    "Naive Dense": ("naive_dense", ""),
    "Dense + Rerank": ("dense_rerank", ""),
    "Dense + QueryOpt": ("dense_qopt", ""),
    "Dense + Rerank + QueryOpt": ("dense_rerank_qopt", ""),
    "Naive TF-IDF": ("naive", ""),
}

MODE_GUIDES = {
    "LightRAG Paper": {
        "summary": "Dual-level retrieval theo paper LightRAG thuần.",
        "flow": "Trích entity + relation bằng keyword LLM → rank evidence chunk → ưu tiên raw text.",
        "best_for": "Câu hỏi cần tra cứu chính xác kèm liên kết khái niệm.",
        "note": "Paper-first: không dense backbone, không downweight profile; entity/relation là kênh truy hồi chính.",
    },
    "LightRAG Optimized": {
        "summary": "LightRAG với dense backbone mạnh hơn.",
        "flow": "Entity/relation filter → evidence chunks + top-k dense bổ sung → merge score.",
        "best_for": "Đa dạng câu hỏi, cần recall cao.",
        "note": "Hybrid: dense backbone đảm bảo không miss gold chunk.",
    },
    "GraphRAG Paper": {
        "summary": "GraphRAG paper-first: local-search hoặc global map-reduce tùy câu hỏi.",
        "flow": "Local → entity neighborhood + text units. Global → community map-reduce (Level 1 Leiden).",
        "best_for": "Local: factoid/tra cứu; Global: tổng hợp toàn cục.",
        "note": "Bám sát paper Microsoft GraphRAG: không dense supplement, không rerank lai.",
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
        "best_for": "Câu hỏi cần gộp thông tin nhiều đoạn; vừa chi tiết (leaf) vừa khái quát (summary).",
        "note": "Gộp mọi tầng cây; leaf trả text gốc, node trên trả tóm tắt cụm do LLM sinh.",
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
        "note": "Cross-encoder chạy CPU; reranker= BAAI/bge-reranker-v2-m3.",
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


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        /* ── Solarized palette ── */
        :root {
          --sol-base03: #002b36;
          --sol-base02: #073642;
          --sol-base01: #586e75;
          --sol-base00: #657b83;
          --sol-base0:  #839496;
          --sol-base1:  #93a1a1;
          --sol-base2:  #eee8d5;
          --sol-base3:  #fdf6e3;
          --sol-yellow: #b58900;
          --sol-orange: #cb4b16;
          --sol-red:    #dc322f;
          --sol-magenta:#d33682;
          --sol-violet: #6c71c4;
          --sol-blue:   #268bd2;
          --sol-cyan:   #2aa198;
          --sol-green:  #859900;

          /* semantic tokens */
          --bg:         var(--sol-base3);
          --bg-alt:     #f7f0dc;
          --bg-raised:  #ffffff;
          --border:     #ddd5bb;
          --border-faint:#e8e0c8;
          --text:       var(--sol-base03);
          --text-muted: var(--sol-base01);
          --text-faint: var(--sol-base0);
          --accent:     var(--sol-blue);
          --accent-dim: #1a6fa8;
          --success:    var(--sol-green);
          --warn:       var(--sol-yellow);

          /* spacing & shape */
          --radius-sm: 6px;
          --radius-md: 10px;
          --radius-lg: 14px;
          --shadow-xs: 0 1px 2px rgba(0,43,54,.06);
          --shadow-sm: 0 2px 6px rgba(0,43,54,.09), 0 1px 2px rgba(0,43,54,.06);
          --shadow-md: 0 4px 14px rgba(0,43,54,.11), 0 2px 4px rgba(0,43,54,.07);
        }

        /* ── Global reset ── */
        html, body, [class*="css"] { font-family: "Inter", system-ui, sans-serif; }

        .stApp {
          background: var(--bg);
          color: var(--text);
        }

        /* ── Header ── */
        [data-testid="stHeader"] {
          background: rgba(253, 246, 227, 0.9);
          backdrop-filter: blur(8px);
          border-bottom: 1px solid var(--border-faint);
        }

        /* ── Sidebar ── */
        [data-testid="stSidebar"] {
          background: var(--bg-alt);
          border-right: 1px solid var(--border);
        }
        [data-testid="stSidebar"] * { color: var(--text); }

        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
          font-size: 0.75rem;
          font-weight: 700;
          letter-spacing: 0.07em;
          text-transform: uppercase;
          color: var(--text-muted);
          margin: 1.4rem 0 0.6rem;
        }

        /* ── Main container ── */
        .block-container {
          max-width: 960px;
          padding: 2rem 2rem 7rem;
        }

        /* ── App title ── */
        .rag-title {
          font-family: Georgia, "Times New Roman", serif;
          font-size: 2rem;
          font-weight: 700;
          line-height: 1.15;
          color: var(--text);
          letter-spacing: -0.01em;
          margin: 0 0 0.3rem;
        }

        .rag-subtitle {
          color: var(--text-muted);
          font-size: 0.95rem;
          margin: 0 0 1.4rem;
        }

        /* ── Status chips (data bar) ── */
        .status-line {
          display: flex;
          flex-wrap: wrap;
          gap: 0.45rem;
          margin: 0 0 1.6rem;
        }

        .status-item {
          display: inline-flex;
          align-items: center;
          gap: 0.3rem;
          border: 1px solid var(--border);
          border-radius: 99px;
          padding: 0.28rem 0.75rem;
          color: var(--text-muted);
          background: var(--bg-raised);
          font-size: 0.78rem;
          font-weight: 500;
          box-shadow: var(--shadow-xs);
          white-space: nowrap;
        }

        .status-item.active {
          background: #ddeef8;
          border-color: #a8cde8;
          color: var(--accent-dim);
          font-weight: 600;
        }

        /* ── Ẩn status widget mặc định của Streamlit (icon xe đạp + Stop góc phải) ── */
        [data-testid="stStatusWidget"] { display: none !important; }

        /* ── Stat chips (diagnostics) ── */
        .stat-row {
          display: flex;
          flex-wrap: wrap;
          gap: 0.5rem;
          margin: 0.4rem 0 0.8rem;
        }
        .stat-chip {
          display: flex;
          flex-direction: column;
          gap: 0.15rem;
          padding: 0.5rem 0.8rem;
          background: var(--bg-alt);
          border: 1px solid var(--border-faint);
          border-radius: var(--radius-md);
          min-width: 4.5rem;
        }
        .stat-label {
          font-size: 0.7rem;
          font-weight: 600;
          letter-spacing: 0.03em;
          text-transform: uppercase;
          color: var(--text-muted);
        }
        .stat-value {
          font-size: 1.05rem;
          font-weight: 700;
          color: var(--text);
        }

        /* ── Selectbox ── */
        [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
          background: var(--bg-raised) !important;
          border-color: var(--border) !important;
          border-radius: var(--radius-md) !important;
          box-shadow: var(--shadow-xs) !important;
        }
        [data-testid="stSelectbox"] div[data-baseweb="select"] > div:focus-within {
          border-color: var(--accent) !important;
          box-shadow: 0 0 0 3px rgba(38,139,210,.15) !important;
        }
        [data-testid="stSelectbox"] div[data-baseweb="select"] span,
        [data-testid="stSelectbox"] div[data-baseweb="select"] input,
        [data-testid="stSelectbox"] div[data-baseweb="select"]
          [data-testid="stMarkdownContainer"],
        [data-testid="stSelectbox"] svg {
          color: var(--text) !important;
          fill: var(--text) !important;
          -webkit-text-fill-color: var(--text) !important;
        }
        div[data-baseweb="popover"],
        div[data-baseweb="menu"],
        div[role="listbox"],
        ul[role="listbox"] {
          background: var(--bg-raised) !important;
          border: 1px solid var(--border) !important;
          border-radius: var(--radius-md) !important;
          box-shadow: var(--shadow-md) !important;
          min-width: max-content !important;
        }
        li[role="option"], div[role="option"] {
          background: transparent !important;
          color: var(--text) !important;
          -webkit-text-fill-color: var(--text) !important;
          border-radius: var(--radius-sm) !important;
          white-space: normal !important;
          overflow: visible !important;
          text-overflow: clip !important;
        }
        /* Giá trị đang chọn trong selectbox: hiện đầy đủ, không cắt ellipsis */
        [data-testid="stSelectbox"] div[data-baseweb="select"] div[value],
        [data-testid="stSelectbox"] div[data-baseweb="select"] span {
          white-space: normal !important;
          overflow: visible !important;
          text-overflow: clip !important;
        }
        li[role="option"]:hover,
        li[role="option"][aria-selected="true"],
        div[role="option"]:hover,
        div[role="option"][aria-selected="true"] {
          background: #ddeef8 !important;
          color: var(--accent-dim) !important;
          -webkit-text-fill-color: var(--accent-dim) !important;
        }

        /* ── Slider ── */
        [data-testid="stSlider"] [role="slider"] {
          background: var(--accent) !important;
        }

        /* ── Chat messages ── */
        [data-testid="stChatMessage"] {
          border: 1px solid var(--border);
          border-radius: var(--radius-lg);
          background: var(--bg-raised);
          padding: 0.6rem 0.8rem;
          margin-bottom: 0.75rem;
          box-shadow: var(--shadow-xs);
          transition: box-shadow 0.15s ease;
        }
        [data-testid="stChatMessage"]:hover {
          box-shadow: var(--shadow-sm);
        }
        /* user bubble */
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
          background: #e6f2f0;
          border-color: #b9dad5;
        }

        /* ── Chat input ── */
        [data-testid="stChatInput"] {
          border: 1px solid var(--border);
          border-radius: var(--radius-lg) !important;
          background: var(--bg-raised);
          box-shadow: var(--shadow-sm);
          transition: box-shadow 0.15s ease, border-color 0.15s ease;
        }
        [data-testid="stChatInput"]:focus-within {
          border-color: var(--accent) !important;
          box-shadow: 0 0 0 3px rgba(38,139,210,.12), var(--shadow-sm) !important;
        }
        [data-testid="stChatInput"] textarea {
          color: var(--text);
          caret-color: var(--accent);
        }

        /* ── Bottom bar (input container) ── */
        [data-testid="stBottomBlockContainer"] {
          background: linear-gradient(
            to top, var(--bg) 75%, transparent
          ) !important;
          border-top: none;
          padding-bottom: 1rem;
        }
        [data-testid="stBottomBlockContainer"] > div,
        [data-testid="stBottomBlockContainer"] section,
        [data-testid="stBottomBlockContainer"] form {
          background: transparent !important;
        }

        /* ── Buttons ── */
        .stButton > button {
          border-radius: var(--radius-md);
          border: 1px solid var(--border);
          background: var(--bg-raised);
          color: var(--text);
          font-size: 0.875rem;
          font-weight: 500;
          min-height: 2.4rem;
          box-shadow: var(--shadow-xs);
          transition: background 0.15s, border-color 0.15s, box-shadow 0.15s, color 0.15s;
        }
        .stButton > button:hover {
          border-color: var(--accent);
          color: var(--accent);
          background: #ddeef8;
          box-shadow: var(--shadow-sm);
        }
        .stButton > button:active {
          background: #c8e3f4;
          box-shadow: none;
        }

        /* Suggestion buttons — card style */
        [data-testid="stHorizontalBlock"] .stButton > button {
          text-align: left;
          padding: 0.65rem 1rem;
          line-height: 1.4;
          height: auto;
          white-space: normal;
          border-radius: var(--radius-md);
        }

        /* ── Tabs ── */
        .stTabs [data-baseweb="tab-list"] {
          gap: 0.2rem;
          border-bottom: 2px solid var(--border);
          padding-bottom: 0;
          background: transparent;
        }
        .stTabs [data-baseweb="tab"] {
          border-radius: var(--radius-sm) var(--radius-sm) 0 0;
          color: var(--text-muted);
          font-size: 0.875rem;
          font-weight: 500;
          padding: 0.55rem 1rem;
          border: none;
          background: transparent;
          transition: color 0.15s, background 0.15s;
        }
        .stTabs [data-baseweb="tab"]:hover {
          color: var(--text);
          background: var(--bg-alt);
        }
        .stTabs [aria-selected="true"] {
          color: var(--accent) !important;
          background: var(--bg) !important;
          border-bottom: 2px solid var(--accent) !important;
          margin-bottom: -2px;
        }

        /* ── DataFrames ── */
        [data-testid="stDataFrame"] {
          border: 1px solid var(--border);
          border-radius: var(--radius-md);
          overflow: hidden;
          box-shadow: var(--shadow-xs);
        }

        /* ── Expanders ── */
        [data-testid="stExpander"] {
          border: 1px solid var(--border) !important;
          border-radius: var(--radius-md) !important;
          background: var(--bg-raised) !important;
          box-shadow: var(--shadow-xs);
          margin-bottom: 0.5rem;
          overflow: hidden;
        }
        [data-testid="stExpander"] summary {
          padding: 0.6rem 0.85rem;
          font-weight: 500;
          font-size: 0.875rem;
          color: var(--text);
          background: var(--bg-raised);
        }
        [data-testid="stExpander"] summary:hover {
          background: var(--bg-alt);
        }

        /* ── Mode guide card ── */
        .mode-note {
          border-left: 3px solid var(--accent);
          padding: 0.5rem 0 0.5rem 0.85rem;
          margin: 0.5rem 0 1.2rem;
          color: var(--text-muted);
          font-size: 0.82rem;
          line-height: 1.55;
          background: rgba(38,139,210,.05);
          border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
        }
        .mode-note strong { color: var(--text); }

        /* ── Evidence references ── */
        .evidence-ref {
          color: var(--text-faint);
          font-size: 0.84rem;
          margin-bottom: 0.4rem;
          padding: 0.3rem 0.6rem;
          background: var(--bg-alt);
          border-radius: var(--radius-sm);
          border-left: 2px solid var(--border);
        }

        /* ── Metrics ── */
        [data-testid="stMetric"] {
          background: var(--bg-raised);
          border: 1px solid var(--border);
          border-radius: var(--radius-md);
          padding: 0.7rem 0.9rem;
          box-shadow: var(--shadow-xs);
        }
        [data-testid="stMetricLabel"] { color: var(--text-muted) !important; font-size: 0.75rem; }
        [data-testid="stMetricValue"] { color: var(--text) !important; }

        /* ── Spinner / progress ── */
        [data-testid="stSpinner"] > div { border-top-color: var(--accent) !important; }

        /* ── Info / warning boxes ── */
        [data-testid="stAlert"] {
          border-radius: var(--radius-md) !important;
          border: 1px solid var(--border) !important;
        }

        /* ── Captions ── */
        .stCaption, [data-testid="stCaptionContainer"] {
          color: var(--text-faint) !important;
          font-size: 0.78rem;
        }

        /* ── Headings ── */
        h1, h2, h3 { color: var(--text); letter-spacing: -0.01em; }
        p, label, .stMarkdown { color: var(--text); }

        /* ── Responsive ── */
        @media (max-width: 720px) {
          .block-container { padding: 1rem 0.75rem 6rem; }
          .rag-title { font-size: 1.6rem; }
          .status-item { font-size: 0.73rem; padding: 0.22rem 0.6rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def _storage_counts(storage_dir_str: str) -> dict[str, int]:
    from pathlib import Path as _P
    sdir = _P(storage_dir_str)
    chunks = load_json(store_path("chunks", sdir), default=[]) or []
    entities = load_json(store_path("entities", sdir), default=[]) or []
    graph = load_json(store_path("graph", sdir), default={}) or {}
    communities = load_json(store_path("communities", sdir), default=[]) or []
    return {
        "chunks": len(chunks) if isinstance(chunks, list) else 0,
        "entities": len(entities) if isinstance(entities, list) else 0,
        "relations": len(graph.get("edges", [])) if isinstance(graph, dict) else 0,
        "communities": len(communities) if isinstance(communities, list) else 0,
    }




def _run_retrieval(query: str, mode_label: str, top_k: int, storage_dir=STORAGE_DIR) -> dict[str, Any]:
    family, sub_mode = MODE_OPTIONS[mode_label]
    if family == "lightrag_paper":
        return retrieve_lightrag_paper(query, top_k=top_k, storage_dir=storage_dir)
    if family == "lightrag_opt":
        return retrieve_lightrag_opt(query, top_k=top_k, storage_dir=storage_dir)
    if family == "lightrag":
        return retrieve_lightrag_dual(query, top_k=top_k, storage_dir=storage_dir)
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


def _attach_answer(query: str, result: dict[str, Any], enabled: bool, backend: str = "vilao") -> dict[str, Any]:
    if not enabled:
        return result
    updated = dict(result)
    updated["generated_answer"] = generate_vilao_answer(query, result, backend=backend)
    return updated



def _answer_text(result: dict[str, Any]) -> str:
    generated = result.get("generated_answer") or {}
    answer = str(generated.get("answer") or "").strip()
    if answer:
        return answer
    count = len(result.get("retrieved_chunks", []) or [])
    mode = result.get("mode") or result.get("backend") or "retrieval"
    return f"Đã tìm thấy {count} đoạn bằng chế độ `{mode}`. Evidence và điểm số nằm ở các tab bên cạnh."


def _evidence_frame(result: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for item in result.get("retrieved_chunks", []) or []:
        breakdown = item.get("score_breakdown") or {}
        row = {
            "rank": item.get("rank", ""),
            "score": item.get("score", 0.0),
            "chunk_id": item.get("chunk_id", ""),
            "document": item.get("doc_title") or item.get("doc_id", ""),
            "section": item.get("section_title", ""),
        }
        for key, value in breakdown.items():
            row[f"score_{key}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


def _render_answer(result: dict[str, Any]) -> None:
    st.markdown(_answer_text(result))
    generated = result.get("generated_answer") or {}
    if generated.get("error"):
        st.warning(f"Không thể tạo câu trả lời bằng LLM: {generated['error']}")
    assessment = generated.get("retrieval_assessment") or {}
    if assessment:
        top_score = float(assessment.get("top_score", 0.0) or 0.0)
        confidence_score = float(assessment.get("confidence_score", 0.0) or 0.0)
        reasons = "; ".join(assessment.get("reasons", []) or [])
        if assessment.get("uncertain"):
            st.warning(
                f"Độ chắc chắn {assessment.get('confidence_label', 'low')}: "
                f"{confidence_score:.3f}. {reasons}"
            )
        else:
            st.caption(
                f"Retrieval confidence: {assessment.get('confidence_label', 'unknown')} · "
                f"calibrated {confidence_score:.3f} · top score {top_score:.3f}"
            )

    citations = generated.get("evidence") or []
    if citations:
        st.markdown("**Dẫn chứng được dùng trong câu trả lời**")
        for citation in citations:
            st.markdown(
                f"<div class='evidence-ref'><b>[{citation.get('chunk_id', '')}]</b> "
                f"{citation.get('title', '')}: {citation.get('snippet', '')}</div>",
                unsafe_allow_html=True,
            )


def _render_evidence(result: dict[str, Any]) -> None:
    frame = _evidence_frame(result)
    if frame.empty:
        st.info("Không có evidence phù hợp.")
        return
    st.dataframe(frame, width="stretch", hide_index=True)
    for item in result.get("retrieved_chunks", []) or []:
        title = (
            f"#{item.get('rank', '')} · {item.get('doc_title') or item.get('doc_id', '')} · "
            f"{item.get('section_title', '')}"
        )
        with st.expander(title):
            st.caption(
                f"chunk_id: {item.get('chunk_id', '')} · score: {float(item.get('score', 0.0) or 0.0):.6f}"
            )
            st.write(item.get("text") or item.get("preview") or item.get("text_preview") or "")


def _render_diagnostics(result: dict[str, Any]) -> None:
    rows = result.get("retrieved_chunks", []) or []
    top_score = float(rows[0].get("score", 0.0) or 0.0) if rows else 0.0
    quality = result.get("retrieval_quality") or {}
    stats = [
        ("Candidates", str(len(result.get("candidate_chunks", []) or rows))),
        ("Selected", str(len(rows))),
        ("Top score", f"{top_score:.4f}"),
        ("Scope", str(quality.get("query_scope") or "local")),
        ("Coverage", f"{float(quality.get('coverage_score', 0.0) or 0.0):.0%}"),
    ]
    chips = "".join(
        f"<div class='stat-chip'><span class='stat-label'>{lbl}</span>"
        f"<span class='stat-value'>{val}</span></div>"
        for lbl, val in stats
    )
    st.markdown(f"<div class='stat-row'>{chips}</div>", unsafe_allow_html=True)

    entities = result.get("detected_entities") or []
    query_analysis = result.get("query_analysis") or {}
    relations = result.get("selected_relations") or []
    communities = result.get("selected_communities") or []
    if query_analysis:
        st.markdown("**Query decomposition**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "level": "low-level",
                        "purpose": "Specific entities/details",
                        "keywords": ", ".join(query_analysis.get("low_level_keywords", []) or []),
                    },
                    {
                        "level": "high-level",
                        "purpose": "Broad themes and relation intent",
                        "keywords": ", ".join(query_analysis.get("high_level_keywords", []) or []),
                    },
                    {
                        "level": "scope",
                        "purpose": query_analysis.get("intent", ""),
                        "keywords": query_analysis.get("scope", ""),
                    },
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    if quality:
        st.markdown("**Coverage assessment**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "target": quality.get("coverage_target", 1),
                        "methods": quality.get("method_count", 0),
                        "documents": quality.get("document_count", 0),
                        "coverage_score": quality.get("coverage_score", 0.0),
                        "sufficient": quality.get("sufficient_coverage", False),
                        "covered_methods": ", ".join(quality.get("covered_methods", []) or []),
                    }
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    if entities:
        st.markdown("**Detected entities**")
        st.dataframe(pd.DataFrame(entities), width="stretch", hide_index=True)
    if relations:
        st.markdown("**Selected semantic relations**")
        st.dataframe(pd.DataFrame(relations), width="stretch", hide_index=True)
    if communities:
        st.markdown("**Selected communities**")
        st.dataframe(pd.DataFrame(communities), width="stretch", hide_index=True)

    score_rows = []
    for item in rows:
        score_rows.append(
            {
                "chunk_id": item.get("chunk_id", ""),
                "final": item.get("score", 0.0),
                **(item.get("score_breakdown") or {}),
            }
        )
    if score_rows:
        st.markdown("**Score breakdown**")
        st.dataframe(pd.DataFrame(score_rows), width="stretch", hide_index=True)


def _render_trace(result: dict[str, Any]) -> None:
    trace = result.get("trace") or []
    if not trace:
        st.info("Không có trace.")
        return
    for index, event in enumerate(trace, start=1):
        title = event.get("step") or event.get("mode") or event.get("event") or f"Trace {index}"
        with st.expander(str(title), expanded=index == 1):
            st.json(event)


def _render_assistant_message(result: dict[str, Any], mode_label: str) -> None:
    st.caption(f"{mode_label} · backend: {result.get('backend', '')}")
    answer_tab, evidence_tab, diagnostics_tab, trace_tab = st.tabs(
        ["Answer", "Evidence", "Diagnostics", "Trace"]
    )
    with answer_tab:
        _render_answer(result)
    with evidence_tab:
        _render_evidence(result)
    with diagnostics_tab:
        _render_diagnostics(result)
    with trace_tab:
        _render_trace(result)


def _render_history() -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(message["content"])
            elif message.get("compare"):
                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown(f"**{message.get('mode_label_a', '')}**")
                    _render_assistant_message(message["result_a"], message.get("mode_label_a", ""))
                with col_b:
                    st.markdown(f"**{message.get('mode_label_b', '')}**")
                    _render_assistant_message(message["result_b"], message.get("mode_label_b", ""))
            else:
                _render_assistant_message(message["result"], message["mode_label"])


def _submit(query: str, mode_label: str, top_k: int, generate_answer: bool, storage_dir=STORAGE_DIR) -> None:
    cleaned = query.strip()
    if not cleaned:
        return
    st.session_state.messages.append({"role": "user", "content": cleaned})
    with st.chat_message("assistant"):
        with st.status(f"Đang xử lý với **{mode_label}**...", expanded=True) as status:
            try:
                status.update(label=f"🔍 Đang truy hồi tài liệu ({mode_label})...")
                result = _run_retrieval(cleaned, mode_label, top_k, storage_dir=storage_dir)
                n = len(result.get("retrieved_chunks", []) or [])
                if generate_answer:
                    status.update(label=f"✍️ Đã tìm {n} đoạn · đang sinh câu trả lời...")
                result = _attach_answer(cleaned, result, generate_answer)
                status.update(label=f"✓ Hoàn tất · {mode_label} ({n} đoạn)", state="complete", expanded=False)
            except Exception as exc:
                result = {
                    "backend": "error",
                    "retrieved_chunks": [],
                    "trace": [{"event": "query_failed", "error": str(exc)}],
                    "generated_answer": {"answer": f"Không thể chạy query: {exc}"},
                }
                status.update(label=f"✗ Lỗi: {exc}", state="error")
    st.session_state.messages.append(
        {
            "role": "assistant",
            "mode_label": mode_label,
            "result": result,
        }
    )



def main() -> None:
    st.set_page_config(page_title="Mini RAG Lab", page_icon="R", layout="wide")
    load_project_env()
    _inject_styles()
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("compare_mode", False)

    corpora = _available_corpora()

    with st.sidebar:
        st.markdown("### Corpus")
        corpus_label = st.selectbox(
            "Kho tài liệu kiểm thử",
            list(corpora),
            index=0,
            help="Chọn corpus đã build artifact để chạy thử. Đổi corpus sẽ xóa lịch sử chat hiện tại.",
        )
        active_storage = corpora[corpus_label]
        # Đổi corpus → reset chat (vì chunk/graph khác nhau).
        if st.session_state.get("active_corpus") != corpus_label:
            st.session_state.active_corpus = corpus_label
            st.session_state.messages = []

        counts = _storage_counts(str(active_storage))

        st.markdown("### Retrieval")

        compare_mode = st.toggle(
            "So sánh 2 chế độ",
            value=st.session_state.compare_mode,
            help="Chạy đồng thời 2 chiến lược RAG trên cùng một câu hỏi và so sánh trực tiếp."
        )
        st.session_state.compare_mode = compare_mode

        if compare_mode:
            mode_label_a = st.selectbox("Chế độ A", list(MODE_OPTIONS), index=0, key="mode_a")
            mode_label_b = st.selectbox("Chế độ B", list(MODE_OPTIONS), index=6, key="mode_b")
        else:
            mode_label = st.selectbox("Mode", list(MODE_OPTIONS), index=0)
            guide = MODE_GUIDES[mode_label]
            st.markdown(
                "<div class='mode-note'>"
                f"<strong>{guide['summary']}</strong><br>"
                f"{guide['flow']}<br>"
                f"<strong>Phù hợp:</strong> {guide['best_for']}<br>"
                f"<strong>Lưu ý:</strong> {guide['note']}"
                "</div>",
                unsafe_allow_html=True,
            )

        top_k = st.slider("Top-k evidence", 1, 10, 5)
        can_generate = True
        generate_answer = st.toggle(
            "Generate answer",
            value=can_generate,
            disabled=False,
            help="Dùng LLM (Vilao AI) để tổng hợp câu trả lời từ evidence.",
        )
        if generate_answer:
            st.caption(f"Answer model: {vilao_model()}")

        if st.button("Clear chat", width="stretch"):
            st.session_state.messages = []
            st.rerun()

        st.markdown("### Data")
        st.caption(
            f"{counts['chunks']} chunks · {counts['entities']} entities · "
            f"{counts['relations']} semantic edges · {counts['communities']} communities"
        )

    st.markdown("<h1 class='rag-title'>Mini RAG Lab</h1>", unsafe_allow_html=True)
    st.markdown(
        "<p class='rag-subtitle'>Tra cứu & so sánh các chiến lược RAG trên văn bản pháp luật giao thông đường bộ Việt Nam.</p>",
        unsafe_allow_html=True,
    )

    if compare_mode:
        mode_label = mode_label_a
    else:
        mode_label = mode_label

    st.markdown(
        "<div class='status-line'>"
        f"<span class='status-item'>{counts['chunks']} chunks</span>"
        f"<span class='status-item'>{counts['entities']} entities</span>"
        f"<span class='status-item'>{counts['relations']} relations</span>"
        f"<span class='status-item active'>{mode_label}</span>"
        "</div>",
        unsafe_allow_html=True,
    )

    # ---- Single-mode view (default) ----
    if not compare_mode:
        if not st.session_state.messages:
            st.markdown("**Gợi ý để bắt đầu**")
            columns = st.columns(2)
            selected_prompt = ""
            for index, suggestion in enumerate(PROMPT_SUGGESTIONS):
                if columns[index % 2].button(suggestion, key=f"suggestion_{index}", width="stretch"):
                    selected_prompt = suggestion
            if selected_prompt:
                _submit(selected_prompt, mode_label, top_k, generate_answer, storage_dir=active_storage)
                st.rerun()

        _render_history()
        prompt = st.chat_input("Hỏi về luật giao thông đường bộ...")
        if prompt:
            _submit(prompt, mode_label, top_k, generate_answer, storage_dir=active_storage)
            st.rerun()

    # ---- Compare mode: 2 chiến lược cạnh nhau ----
    else:
        st.markdown("### So sánh trực tiếp")
        st.markdown(
            f"**{mode_label_a}** vs **{mode_label_b}** — cùng câu hỏi, split‑panel trực quan."
        )

        # Prompt suggestions
        if not st.session_state.messages:
            st.markdown("**Gợi ý để bắt đầu**")
            columns = st.columns(2)
            selected_prompt_cmp = ""
            for index, suggestion in enumerate(PROMPT_SUGGESTIONS):
                if columns[index % 2].button(suggestion, key=f"cmp_{index}", width="stretch"):
                    selected_prompt_cmp = suggestion
            if selected_prompt_cmp:
                _submit_compare(selected_prompt_cmp, mode_label_a, mode_label_b, top_k, generate_answer, storage_dir=active_storage)
                st.rerun()

        _render_compare_history()
        prompt_cmp = st.chat_input("Hỏi về luật giao thông đường bộ...")
        if prompt_cmp:
            _submit_compare(prompt_cmp, mode_label_a, mode_label_b, top_k, generate_answer, storage_dir=active_storage)
            st.rerun()


def _submit_compare(query: str, mode_a: str, mode_b: str, top_k: int, generate_answer: bool, storage_dir=STORAGE_DIR) -> None:
    cleaned = query.strip()
    if not cleaned:
        return
    st.session_state.messages.append({"role": "user", "content": cleaned})

    results = {}
    with st.chat_message("assistant"):
        with st.status(f"Đang so sánh **{mode_a}** ↔ **{mode_b}**...", expanded=True) as status:
            for mode in [mode_a, mode_b]:
                try:
                    status.update(label=f"🔍 Truy hồi tài liệu ({mode})...")
                    r = _run_retrieval(cleaned, mode, top_k, storage_dir=storage_dir)
                    n = len(r.get("retrieved_chunks", []) or [])
                    if generate_answer:
                        status.update(label=f"✍️ {mode}: đã tìm {n} đoạn · đang sinh câu trả lời...")
                    r = _attach_answer(cleaned, r, generate_answer)
                except Exception as exc:
                    r = {
                        "backend": "error",
                        "retrieved_chunks": [],
                        "trace": [{"event": "query_failed", "error": str(exc)}],
                        "generated_answer": {"answer": f"Không thể chạy: {exc}"},
                    }
                results[mode] = r
            status.update(label=f"✓ Hoàn tất so sánh · {mode_a} ↔ {mode_b}", state="complete", expanded=False)

    st.session_state.messages.append({
        "role": "assistant",
        "compare": True,
        "mode_a": mode_a,
        "mode_b": mode_b,
        "result_a": results[mode_a],
        "result_b": results[mode_b],
    })


def _render_compare_history() -> None:
    for message in st.session_state.messages:
        if message["role"] == "user":
            st.chat_message("user").markdown(message["content"])
        elif message.get("compare"):
            mode_a = message["mode_a"]
            mode_b = message["mode_b"]
            col_a, col_b = st.columns(2)

            with col_a:
                st.markdown(
                    f"<div style='background:var(--bg-alt);border:1px solid var(--border);"
                    f"border-radius:var(--radius-md);padding:0.6rem 1rem;margin-bottom:0.5rem;"
                    f"text-align:center;font-weight:700;color:var(--accent);'>{mode_a}</div>",
                    unsafe_allow_html=True,
                )
                _render_assistant_message(message["result_a"], mode_a)

            with col_b:
                st.markdown(
                    f"<div style='background:var(--bg-alt);border:1px solid var(--border);"
                    f"border-radius:var(--radius-md);padding:0.6rem 1rem;margin-bottom:0.5rem;"
                    f"text-align:center;font-weight:700;color:var(--accent);'>{mode_b}</div>",
                    unsafe_allow_html=True,
                )
                _render_assistant_message(message["result_b"], mode_b)
        else:
            _render_assistant_message(message["result"], message["mode_label"])


if __name__ == "__main__":
    main()
