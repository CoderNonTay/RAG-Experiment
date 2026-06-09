from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.common.env import load_project_env
from src.common.openai_service import generate_openai_answer, openai_model, openai_ready
from src.common.storage_paths import store_path
from src.common.utils import load_json, project_root, shorten_text
from src.embedding.embedding_model import run_naive_dense_query
from src.naive_rag.pipeline import run_naive_query
from src.retrieval.artifact_retriever import retrieve_artifact_rag
from src.retrieval.lightrag_dual_retriever import retrieve_lightrag_dual


ROOT = project_root()
STORAGE_DIR = ROOT / "storage"

MODE_OPTIONS = {
    "LightRAG Dual": ("lightrag", "dual"),
    "GraphRAG Local": ("graphrag", "local"),
    "GraphRAG Global": ("graphrag", "global"),
    "GraphRAG Hybrid": ("graphrag", "hybrid"),
    "Naive Dense": ("naive_dense", ""),
    "Naive TF-IDF": ("naive", ""),
}

MODE_GUIDES = {
    "LightRAG Dual": {
        "summary": "Dual-level retrieval đúng hướng LightRAG.",
        "flow": "Entity cụ thể (low-level) + quan hệ/chủ đề rộng (high-level) → evidence chunks.",
        "best_for": "Câu hỏi so sánh, cơ chế và quan hệ giữa nhiều khái niệm.",
        "note": "Không dùng community summary; high-level được biểu diễn bằng keyword và semantic relations.",
    },
    "GraphRAG Local": {
        "summary": "Tìm thông tin quanh entity trong knowledge graph.",
        "flow": "Detect entity → mở rộng semantic neighbors → lấy evidence → dense rerank.",
        "best_for": "Câu hỏi cụ thể về một phương pháp, module hoặc quan hệ.",
        "note": "Chỉ sử dụng LLM-extracted edges, không dùng co-occurrence.",
    },
    "GraphRAG Global": {
        "summary": "Tìm bức tranh tổng quan qua community summaries.",
        "flow": "Score community summaries → chọn community → lấy representative chunks.",
        "best_for": "Tổng quan corpus, xu hướng, nhóm phương pháp và câu hỏi global.",
        "note": "Topic/community layer thuộc GraphRAG, không phải kênh thứ ba của LightRAG.",
    },
    "GraphRAG Hybrid": {
        "summary": "Kết hợp toàn bộ tín hiệu retrieval hiện có.",
        "flow": "Dense + entity + graph + community → merge score → chọn evidence.",
        "best_for": "Câu hỏi phức tạp khi chưa biết local hay global phù hợp hơn.",
        "note": "Nhiều tín hiệu hơn nhưng score khó diễn giải hơn mode chuyên biệt.",
    },
    "Naive Dense": {
        "summary": "Semantic retrieval trực tiếp trên chunk embeddings.",
        "flow": "Embed query → cosine similarity với embeddings.npy → top-k chunks.",
        "best_for": "Câu hỏi diễn đạt khác từ ngữ nhưng gần nghĩa với tài liệu.",
        "note": "Không dùng entity, graph hoặc community.",
    },
    "Naive TF-IDF": {
        "summary": "Lexical retrieval đơn giản và dễ kiểm tra.",
        "flow": "TF-IDF query/chunks → cosine similarity → top-k chunks.",
        "best_for": "Keyword rõ ràng, baseline và debug chất lượng chunking.",
        "note": "Có thể bỏ lỡ nội dung đồng nghĩa nhưng khác từ vựng.",
    },
}

PROMPT_SUGGESTIONS = [
    "LightRAG khác GraphRAG như thế nào?",
    "Vì sao GraphRAG phù hợp với câu hỏi global?",
    "LightRAG thực hiện dual-level retrieval ra sao?",
    "So sánh Self-RAG, CRAG và Adaptive-RAG.",
]


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
          --base03: #002b36;
          --base02: #073642;
          --base01: #586e75;
          --base00: #657b83;
          --base1: #93a1a1;
          --base2: #eee8d5;
          --base3: #fdf6e3;
          --blue: #268bd2;
          --cyan: #2aa198;
          --green: #859900;
          --yellow: #b58900;
          --orange: #cb4b16;
          --red: #dc322f;
        }

        .stApp {
          background: var(--base3);
          color: var(--base03);
        }

        [data-testid="stHeader"] {
          background: rgba(253, 246, 227, 0.94);
        }

        [data-testid="stSidebar"] {
          background: var(--base2);
          border-right: 1px solid #d7cfba;
        }

        [data-testid="stSidebar"] * {
          color: var(--base03);
        }

        [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
        [data-testid="stSelectbox"] div[data-baseweb="select"] > div:hover,
        [data-testid="stSelectbox"] div[data-baseweb="select"] > div:focus-within {
          background: #fffaf0 !important;
          border-color: #c9bfa6 !important;
          color: var(--base03) !important;
          box-shadow: none !important;
        }

        [data-testid="stSelectbox"] div[data-baseweb="select"] > div > div,
        [data-testid="stSelectbox"] div[data-baseweb="select"] [data-testid="stMarkdownContainer"],
        [data-testid="stSelectbox"] div[data-baseweb="select"] span,
        [data-testid="stSelectbox"] div[data-baseweb="select"] input,
        [data-testid="stSelectbox"] svg {
          color: var(--base03) !important;
          fill: var(--base03) !important;
          -webkit-text-fill-color: var(--base03) !important;
          opacity: 1 !important;
        }

        div[data-baseweb="popover"],
        div[data-baseweb="menu"],
        div[role="listbox"],
        ul[role="listbox"] {
          background: #fffaf0 !important;
          color: var(--base03) !important;
        }

        li[role="option"],
        div[role="option"] {
          background: #fffaf0 !important;
          color: var(--base03) !important;
          -webkit-text-fill-color: var(--base03) !important;
        }

        li[role="option"]:hover,
        li[role="option"][aria-selected="true"],
        div[role="option"]:hover,
        div[role="option"][aria-selected="true"] {
          background: var(--base2) !important;
          color: var(--blue) !important;
          -webkit-text-fill-color: var(--blue) !important;
        }

        .block-container {
          max-width: 980px;
          padding-top: 2rem;
          padding-bottom: 7rem;
        }

        h1, h2, h3, p, label, .stMarkdown {
          color: var(--base03);
          letter-spacing: 0;
        }

        .rag-title {
          font-family: Georgia, "Times New Roman", serif;
          font-size: 2.25rem;
          line-height: 1.15;
          color: var(--base03);
          margin: 0;
        }

        .rag-subtitle {
          color: var(--base00);
          margin-top: 0.4rem;
          margin-bottom: 1.5rem;
        }

        .status-line {
          display: flex;
          flex-wrap: wrap;
          gap: 0.5rem;
          margin: 0.8rem 0 1.4rem;
        }

        .status-item {
          border: 1px solid #d7cfba;
          border-radius: 6px;
          padding: 0.35rem 0.6rem;
          color: var(--base01);
          background: #f8f1df;
          font-size: 0.82rem;
        }

        [data-testid="stChatMessage"] {
          border: 1px solid #d7cfba;
          border-radius: 8px;
          background: #fffaf0;
          padding: 0.35rem 0.55rem;
          margin-bottom: 0.8rem;
        }

        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
          background: #e7f2ef;
          border-color: #bfdad4;
        }

        [data-testid="stChatInput"] {
          border-color: #c9bfa6;
          border-radius: 8px;
          background: #fffaf0;
        }

        [data-testid="stChatInput"] textarea {
          color: var(--base03);
          caret-color: var(--blue);
        }

        [data-testid="stBottomBlockContainer"] {
          background: var(--base3) !important;
          border-top: 1px solid #d7cfba;
        }

        [data-testid="stBottomBlockContainer"] > div,
        [data-testid="stBottomBlockContainer"] section,
        [data-testid="stBottomBlockContainer"] form {
          background: var(--base3) !important;
        }

        .stButton > button {
          border-radius: 6px;
          border: 1px solid #c9bfa6;
          background: #fffaf0;
          color: var(--base02);
          min-height: 2.35rem;
        }

        .stButton > button:hover {
          border-color: var(--blue);
          color: var(--blue);
          background: #f5eedc;
        }

        .stTabs [data-baseweb="tab-list"] {
          gap: 0.25rem;
          border-bottom: 1px solid #d7cfba;
        }

        .stTabs [data-baseweb="tab"] {
          border-radius: 6px 6px 0 0;
          color: var(--base01);
        }

        .stTabs [aria-selected="true"] {
          color: var(--blue);
          background: var(--base2);
        }

        [data-testid="stDataFrame"] {
          border: 1px solid #d7cfba;
          border-radius: 6px;
          overflow: hidden;
        }

        .evidence-ref {
          color: var(--base00);
          font-size: 0.86rem;
          margin-bottom: 0.35rem;
        }

        .mode-note {
          border-left: 3px solid var(--blue);
          padding: 0.15rem 0 0.15rem 0.75rem;
          margin: 0.25rem 0 1.1rem;
          color: var(--base01);
          font-size: 0.85rem;
          line-height: 1.45;
        }

        .mode-note strong {
          color: var(--base02);
        }

        @media (max-width: 720px) {
          .block-container {
            padding: 1rem 0.75rem 6rem;
          }
          .rag-title {
            font-size: 1.75rem;
          }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def _storage_counts() -> dict[str, int]:
    chunks = load_json(store_path("chunks", STORAGE_DIR), default=[]) or []
    entities = load_json(store_path("entities", STORAGE_DIR), default=[]) or []
    graph = load_json(store_path("graph", STORAGE_DIR), default={}) or {}
    communities = load_json(store_path("communities", STORAGE_DIR), default=[]) or []
    return {
        "chunks": len(chunks) if isinstance(chunks, list) else 0,
        "entities": len(entities) if isinstance(entities, list) else 0,
        "relations": len(graph.get("edges", [])) if isinstance(graph, dict) else 0,
        "communities": len(communities) if isinstance(communities, list) else 0,
    }


def _run_retrieval(query: str, mode_label: str, top_k: int) -> dict[str, Any]:
    family, sub_mode = MODE_OPTIONS[mode_label]
    if family == "lightrag":
        return retrieve_lightrag_dual(query, top_k=top_k, storage_dir=STORAGE_DIR)
    if family == "graphrag":
        return retrieve_artifact_rag(
            query,
            rag_type="GraphRAG",
            mode=sub_mode,
            top_k=top_k,
            storage_dir=STORAGE_DIR,
        )
    if family == "naive_dense":
        return run_naive_dense_query(query, top_k=top_k, storage_dir=STORAGE_DIR)
    return run_naive_query(query, top_k=top_k, storage_dir=STORAGE_DIR)


def _attach_answer(query: str, result: dict[str, Any], enabled: bool) -> dict[str, Any]:
    if not enabled:
        return result
    updated = dict(result)
    updated["generated_answer"] = generate_openai_answer(query, result)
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
    left, middle, right, scope_col, coverage_col = st.columns(5)
    rows = result.get("retrieved_chunks", []) or []
    top_score = float(rows[0].get("score", 0.0) or 0.0) if rows else 0.0
    quality = result.get("retrieval_quality") or {}
    left.metric("Candidates", len(result.get("candidate_chunks", []) or rows))
    middle.metric("Selected", len(rows))
    right.metric("Top score", f"{top_score:.4f}")
    scope_col.metric("Scope", str(quality.get("query_scope") or "local"))
    coverage_col.metric("Coverage", f"{float(quality.get('coverage_score', 0.0) or 0.0):.0%}")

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
            else:
                _render_assistant_message(message["result"], message["mode_label"])


def _submit(query: str, mode_label: str, top_k: int, generate_answer: bool) -> None:
    cleaned = query.strip()
    if not cleaned:
        return
    st.session_state.messages.append({"role": "user", "content": cleaned})
    try:
        result = _run_retrieval(cleaned, mode_label, top_k)
        result = _attach_answer(cleaned, result, generate_answer)
    except Exception as exc:
        result = {
            "backend": "error",
            "retrieved_chunks": [],
            "trace": [{"event": "query_failed", "error": str(exc)}],
            "generated_answer": {"answer": f"Không thể chạy query: {exc}"},
        }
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

    with st.sidebar:
        st.markdown("### Retrieval")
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
        can_generate = openai_ready()
        generate_answer = st.toggle(
            "Generate answer",
            value=can_generate,
            disabled=not can_generate,
            help="Dùng model trong .env để tổng hợp câu trả lời từ evidence đã retrieve.",
        )
        st.caption(f"Answer model: {openai_model()}")
        if st.button("Clear chat", width="stretch"):
            st.session_state.messages = []
            st.rerun()

        counts = _storage_counts()
        st.markdown("### Data")
        st.caption(
            f"{counts['chunks']} chunks · {counts['entities']} entities · "
            f"{counts['relations']} semantic edges · {counts['communities']} communities"
        )

    st.markdown("<h1 class='rag-title'>Mini RAG Lab</h1>", unsafe_allow_html=True)
    st.markdown(
        "<p class='rag-subtitle'>Chat với corpus RAG paper và kiểm tra evidence, score, graph signal trong cùng một lượt.</p>",
        unsafe_allow_html=True,
    )
    counts = _storage_counts()
    st.markdown(
        "<div class='status-line'>"
        f"<span class='status-item'>{counts['chunks']} chunks</span>"
        f"<span class='status-item'>{counts['entities']} entities</span>"
        f"<span class='status-item'>{counts['relations']} relations</span>"
        f"<span class='status-item'>{mode_label}</span>"
        "</div>",
        unsafe_allow_html=True,
    )

    tab_chat, tab_graph = st.tabs(["💬 Chat & Retrieval", "🕸️ Knowledge Graph Explorer"])

    with tab_chat:
        if not st.session_state.messages:
            st.markdown("**Gợi ý để bắt đầu**")
            columns = st.columns(2)
            selected_prompt = ""
            for index, suggestion in enumerate(PROMPT_SUGGESTIONS):
                if columns[index % 2].button(suggestion, key=f"suggestion_{index}", width="stretch"):
                    selected_prompt = suggestion
            if selected_prompt:
                with st.spinner("Retrieving evidence..."):
                    _submit(selected_prompt, mode_label, top_k, generate_answer)
                st.rerun()

        _render_history()
        prompt = st.chat_input("Hỏi về LightRAG, GraphRAG, Self-RAG, CRAG...")
        if prompt:
            with st.spinner("Retrieving evidence..."):
                _submit(prompt, mode_label, top_k, generate_answer)
            st.rerun()

    with tab_graph:
        st.markdown("### Khám phá Đồ thị Tri thức (Knowledge Graph)")
        st.markdown("Đồ thị tri thức tương tác được trích xuất bằng LLM từ corpus tài liệu RAG. Bạn có thể kéo thả node, zoom in/out và xem mối quan hệ.")

        graph_type = st.radio(
            "Chọn chế độ hiển thị đồ thị:",
            ["Filtered Graph (Trùng lặp >= 2 lần, ít nhiễu)", "Full LLM Graph (Toàn bộ 470 cạnh)"],
            horizontal=True
        )

        file_name = "graph_filtered.html" if "Filtered" in graph_type else "graph_llm_edges.html"
        graph_file_path = ROOT / "visualizations" / file_name

        if graph_file_path.exists():
            try:
                with open(graph_file_path, "r", encoding="utf-8") as f:
                    html_content = f.read()
                components.html(html_content, height=700, scrolling=True)
            except Exception as e:
                st.error(f"Không thể đọc file đồ thị: {e}")
        else:
            st.warning(
                f"Không tìm thấy file đồ thị `{file_name}` tại thư mục `visualizations/`.\n"
                "Vui lòng chạy script sau để sinh đồ thị trước:\n"
                "`python scripts/visualize_graph.py`"
            )


if __name__ == "__main__":
    main()
