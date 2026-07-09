# Mini RAG Lab - Framework Thực Nghiệm RAG Toàn Diện

**Mini RAG Lab** là một dự án thực nghiệm khoa học dữ liệu để triển khai, so sánh và đánh giá nhiều phương pháp Retrieval-Augmented Generation (RAG) trên cùng một corpus.

Hệ thống hỗ trợ từ RAG cơ bản (Lexical TF-IDF, Dense) đến các cấu trúc nâng cao: **GraphRAG** (đồ thị tri thức + cộng đồng), **LightRAG** (truy xuất kép entity/relation) và **RAPTOR** (cây tóm tắt phân cấp).

> **Corpus & cấu hình thực tế:** Kho dữ liệu hiện tại là **UltraDomain** (đa lĩnh vực: agriculture, art, biography, **fin**, **legal**, history...) và tập **2WikiMultiHop** (lưu trong `storage/archive/2wiki`). Backend sinh câu trả lời/trích xuất tri thức cấu hình trong `config/llm_config.json` (mặc định `vilao`). Embedding cấu hình qua `.env` (`EMBEDDING_BACKEND`), mặc định hiện tại là `sentence-transformers` model `nomic-ai/nomic-embed-text-v1.5` (768 chiều), chạy local.

---

## Lộ trình đọc hiểu (Core Retrievers)

1. **[src/retrieval/lightrag_dual_retriever.py](src/retrieval/lightrag_dual_retriever.py):** **LightRAG Dual** — tách query thành low/high-level keyword (mặc định dùng LLM), truy xuất song song Entity & Relation bằng vector, mở rộng 1-hop trên đồ thị. Context trả về gồm **hồ sơ tóm tắt + evidence chunk gốc**.
2. **[src/retrieval/artifact_retriever.py](src/retrieval/artifact_retriever.py):** **GraphRAG** với 3 chế độ Local, Global (map-reduce có xếp hạng báo cáo), Hybrid.
3. **[src/raptor/retriever.py](src/raptor/retriever.py):** **RAPTOR** với 2 cơ chế truy xuất — Collapsed Tree (gộp mọi tầng) và Tree Traversal (duyệt tham lam root→leaf).
4. **[scripts/evaluate_ragas.py](scripts/evaluate_ragas.py):** Chấm điểm Ragas (Faithfulness, Answer Relevancy, Context Precision, Context Recall) qua tất cả các mode, **tách điểm theo từng loại câu hỏi** (`type`) để so sánh công bằng.

---

## 📂 Cấu Trúc Dự Án (Codebase Map)

### 1. Mã nguồn chính (`src/`)

* **`src/common/` (Tiện ích dùng chung):**
  * **[env.py](src/common/env.py):** Nạp biến môi trường từ `.env`.
  * **[openai_service.py](src/common/openai_service.py):** Đóng gói client LLM **đa backend** (OpenAI, Vilao, DeepSeek, Gemini, OpenRouter, Vertex AI) cho sinh câu trả lời/embedding, có retry.
  * **[storage_paths.py](src/common/storage_paths.py):** Định nghĩa đường dẫn các store JSON/`.npy`.
  * **[tokenizer.py](src/common/tokenizer.py):** Chuẩn hóa văn bản (`normalize_text`), tách token và sinh khóa khớp thực thể dùng chung (`entity_keys`).
  * **[vectorizer.py](src/common/vectorizer.py):** Vector hóa TF-IDF cho tìm kiếm lexical.
  * **[tracing.py](src/common/tracing.py):** Lưu vết hoạt động RAG để debug.
  * **[logging_utils.py](src/common/logging_utils.py):** Logger dùng chung (cấu hình qua `RAG_LOG_LEVEL`).
  * **[local_t5_client.py](src/common/local_t5_client.py):** Client model T5 local (tùy chọn) cho sinh câu trả lời/keyword.
  * **[utils.py](src/common/utils.py):** Đọc/ghi JSON nguyên tử, tiện ích thư mục.
* **`src/data/` (Xử lý tài liệu):**
  * **[markdown_chunker.py](src/data/markdown_chunker.py):** Phân đoạn Markdown theo tiêu đề/đoạn văn, chunk **100–300 từ** (gộp đuôi <50 từ).
  * **[adaptive_chunking.py](src/data/adaptive_chunking.py):** Chọn chiến lược chunk tối ưu theo metric (bật mặc định).
  * **[markdown_cleaner.py](src/data/markdown_cleaner.py):** Làm sạch ký tự rác, thẻ HTML thừa.
* **`src/embedding/` (Biểu diễn vector):**
  * **[embedding_model.py](src/embedding/embedding_model.py):** Sinh dense embedding (đa backend), Naive Dense retrieval, **cache model** SentenceTransformer.
* **`src/metadata_enrichment/` (Làm giàu metadata & Đồ thị):**
  * **[llm_client.py](src/metadata_enrichment/llm_client.py):** Client trích xuất metadata (summary/entities/relations) đa backend, có batch + circuit breaker.
  * **[pipeline.py](src/metadata_enrichment/pipeline.py):** Điều phối làm giàu metadata đa luồng + xây entity_index/graph.
  * **[graph_store_builder.py](src/metadata_enrichment/graph_store_builder.py):** Dựng đồ thị tri thức (canonicalize alias, lọc citation/blacklist, sinh relation embeddings).
  * **[community_builder.py](src/metadata_enrichment/community_builder.py):** Phân cụm cộng đồng phân cấp bằng **Leiden** (fallback **Louvain**).
  * **[community_summary_builder.py](src/metadata_enrichment/community_summary_builder.py):** Tóm tắt cộng đồng (Extractive hoặc LLM).
  * **[lightrag_profiler.py](src/metadata_enrichment/lightrag_profiler.py):** Sinh hồ sơ Key-Value entity/relation + vector index cho LightRAG.
  * **[entity_extractor.py](src/metadata_enrichment/entity_extractor.py):** Trích xuất thực thể trong **query** bằng cách khớp **động** với `entity_index.json` (fallback danh sách mặc định).
  * **[relation_utils.py](src/metadata_enrichment/relation_utils.py):** Chuẩn hóa/phân loại predicate quan hệ.
  * **[audit.py](src/metadata_enrichment/audit.py):** Đối soát thực thể/quan hệ để lọc nhiễu.
* **`src/naive_rag/` (RAG truyền thống):**
  * **[retriever.py](src/naive_rag/retriever.py):** Truy xuất TF-IDF (có **cache ma trận TF-IDF**).
  * **[indexer.py](src/naive_rag/indexer.py):** Nạp chunk store.
  * **[pipeline.py](src/naive_rag/pipeline.py):** Điều phối truy xuất + trace Naive.
* **`src/retrieval/` (RAG nâng cao):** `artifact_retriever.py` (GraphRAG), `lightrag_dual_retriever.py` (LightRAG).
* **`src/raptor/` (Cây tóm tắt phân cấp):**
  * **[leaf_builder.py](src/raptor/leaf_builder.py):** Dựng leaf layer (level 0) từ chunk + embedding sẵn có.
  * **[tree_builder.py](src/raptor/tree_builder.py):** Cluster đệ quy (KMeans) + tóm tắt LLM theo tầng.
  * **[retriever.py](src/raptor/retriever.py):** Truy xuất Collapsed Tree + Tree Traversal.

### 2. Script điều phối (`scripts/`)

* **Build artifact (1 lệnh):** **[build_all_artifacts.py](scripts/build_all_artifacts.py)** — chạy toàn bộ pipeline (xem bên dưới).
* **Build từng bước:** `chunk_md.py`, `build_embeddings.py`, `enrich_metadata_llm.py`, `build_graph_store.py`, `build_communities.py`, `build_community_summaries.py`, `build_community_embeddings.py`, `build_lightrag_index.py`, `build_raptor_leaves.py`, `build_raptor_tree.py`, `build_indexes.py`.
* **Chuẩn bị dữ liệu:** `clean_markdown.py`, `convert_ultradomain_to_md.py`, `convert_2wiki_to_md.py`, `convert_fin_legal_to_processed.py`, `download_ultradomain.py`, `preprocess_new_dataset.py`.
* **Vận hành & đánh giá:** `query.py` (CLI truy vấn), `evaluate_ragas.py`, `evaluate_llm_judge.py`, `generate_eval_dataset.py`, `validate_pipeline.py`, `inspect_storage.py`.
* **Audit & trực quan:** `analyze_graph.py`, `audit_llm_metadata.py`, `audit_graph_relation_compatibility.py`, `visualize_graph.py`.

### 3. Dữ liệu & Lưu trữ

* **`processed/` ➔ `cleaned/`:** Markdown thô → Markdown sạch.
* **`storage/stores/`:** Các store JSON + `.npy` theo phân hệ: `documents/`, `naive_rag/`, `graph/`, `light_rag/`, `raptor/`.
* **`storage/traces/`** (log truy vấn), **`storage/reports/`** (báo cáo Ragas), **`storage/archive/`** (dữ liệu cũ, vd 2wiki).

---

## 🛠️ Pipeline Chuẩn Bị & Build Artifact

Nguồn dữ liệu (UltraDomain/2WikiMultiHop `.jsonl`) được chuyển thành Markdown trong `processed/` qua các script `convert_*`/`download_*`, sau đó build toàn bộ bằng một lệnh:

```mermaid
graph LR
    SRC[dataset .jsonl] -->|convert_*| MD[processed/ - MD]
    MD -->|clean| CL[cleaned/ - MD sạch]
    CL -->|chunk adaptive| CH[chunk_store]
    CH -->|metadata LLM| META[entity_index + graph]
    CH -->|embed| EMB[embeddings.npy]
    META -->|community + summary| COMM[community stores]
    META -->|lightrag profiler| LR[lightrag stores]
    EMB -->|raptor leaf + tree| RAP[raptor stores]
```

`scripts/build_all_artifacts.py` chạy 10 bước theo thứ tự: **(1)** làm sạch → **(2)** chunk → **(3)** metadata LLM → **(4)** Naive Dense embeddings → **(5)** graph store → **(6)** community detection phân cấp → **(7)** community summaries → **(8)** LightRAG profiles + vector index → **(9)** RAPTOR leaf + tree → **(10)** validate.

```powershell
# Build toàn bộ từ đầu
python scripts/build_all_artifacts.py --clear-storage --summary-mode llm --workers 5

# Dùng lại chunk store có sẵn (bỏ qua clean/chunk)
python scripts/build_all_artifacts.py --skip-clean-chunk --summary-mode llm --workers 5
```

---

## 🚀 Cài Đặt & Cấu Hình

### 1. Môi trường

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Cấu hình `.env`

Tạo tệp `.env` ở thư mục gốc. Các biến chính:

```env
# Backend embedding (mặc định chạy local, không cần API)
EMBEDDING_BACKEND=sentence-transformers
SENTENCE_TRANSFORMERS_MODEL=nomic-ai/nomic-embed-text-v1.5
EMBEDDING_DEVICE=cuda            # hoặc cpu

# Backend sinh câu trả lời / trích xuất (1 trong: vilao, deepseek, gemini, openrouter, openai)
LLM_BACKEND=vilao
VILAO_API_KEY=...
# (hoặc OPENAI_API_KEY / DEEPSEEK_API_KEY / GEMINI_API_KEY ... tùy backend)

# Tùy chọn
LIGHTRAG_LLM_KEYWORD=true        # LightRAG dùng LLM tách keyword (mặc định true)
GRAPH_COMMUNITY_SCORING=embedding
RAGAS_MAX_WORKERS=16             # số luồng chấm Ragas song song
```

> ⚠️ **Bảo mật:** Không commit `.env` lên git (kiểm tra `.gitignore`). Nếu API key từng bị lộ, hãy **xoay vòng (rotate) ngay**.

Backend LLM cho bước build (metadata/summary) lấy từ `config/llm_config.json`.

### 3. Khởi chạy giao diện Chat UI

```powershell
streamlit run app.py
```

Truy cập `http://localhost:8501`.

---

## 📊 Các Chế Độ Truy Xuất (8 mode)

| Nhóm | Mode | Mô tả |
| :--- | :--- | :--- |
| **LightRAG** | LightRAG Dual | Truy xuất kép Entity + Relation (`0.55·entity + 0.45·relation`), context = profile + chunk gốc |
| **GraphRAG** | Local | Khớp thực thể → mở rộng lân cận → evidence → dense rerank |
| | Global | Map-reduce qua tóm tắt cộng đồng, có xếp hạng báo cáo |
| | Hybrid | Kết hợp dense + entity + graph + community |
| **RAPTOR** | Collapsed Tree | Gộp mọi tầng node → cosine → top-k |
| | Tree Traversal | Duyệt tham lam từ root xuống leaf |
| **Naive** | Naive Dense | Cosine trên chunk embeddings |
| | Naive TF-IDF | Tìm kiếm từ vựng (có cache) |

### Truy vấn nhanh bằng CLI

```powershell
python scripts/query.py --mode raptor --query "Câu hỏi của bạn"
python scripts/query.py --mode raptor_traversal --query "..."
python scripts/query.py --mode lightrag --query "..."
python scripts/query.py --mode graphrag --sub-mode global --query "..."
```

---

## ✅ Đánh Giá & Kiểm Thử

```powershell
# Chấm Ragas (tách điểm theo loại câu hỏi để công bằng giữa các mode)
python scripts/evaluate_ragas.py --dataset config/eval_dataset_advanced.json

# Chạy unit test
python -m unittest discover -s tests -v
```

Báo cáo Ragas tách bảng theo từng `type` (local / global / multihop...). **Lưu ý đọc bảng:** Context Precision/Recall thiên về câu factoid; với câu global/multihop trả về tóm tắt, hai chỉ số này có thể thấp tự nhiên — hãy so sánh các mode **trong cùng một loại câu hỏi**.

---

## 🌐 Trực Quan Hóa Đồ Thị

Chạy `python scripts/visualize_graph.py` để sinh trang HTML tương tác (PyVis) của đồ thị tri thức trong thư mục `visualizations/`.
