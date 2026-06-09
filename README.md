# Mini RAG Lab - Framework Thực Nghiệm RAG Toàn Diện

**Mini RAG Lab** là một dự án thực nghiệm khoa học dữ liệu, được thiết kế để triển khai, so sánh và đánh giá các phương pháp Retrieval-Augmented Generation (RAG) khác nhau trên tập corpus bài báo khoa học thực tế. 

Hệ thống hỗ trợ từ các kỹ thuật RAG cơ bản (Lexical, Dense) cho đến các cấu trúc nâng cao dựa trên đồ thị tri thức (GraphRAG, LightRAG).

---

## Lộ trình đọc hiểu

Dưới đây là những điểm nhấn quan trọng nhất trong mã nguồn để kiểm tra:

1. **Thuật toán nâng cao (Core Retrievers):**
   * **[src/retrieval/lightrag_dual_retriever.py](src/retrieval/lightrag_dual_retriever.py):** Triển khai logic **LightRAG Dual Retrieval** (phân tách truy vấn thành từ khóa mức thấp/cao để truy xuất Thực thể & Mối quan hệ song song).
   * **[src/retrieval/artifact_retriever.py](src/retrieval/artifact_retriever.py):** Triển khai logic cốt lõi của **GraphRAG** gồm cả 3 chế độ Local, Global và Hybrid.
2. **Kịch bản & Kết quả Đánh Giá (Evaluation):**
   * **[scripts/evaluate_ragas.py](scripts/evaluate_ragas.py):** Script tự động chạy qua 6 chế độ RAG khác nhau, gọi API Ragas v0.4 để đánh giá 4 khía cạnh (`Faithfulness`, `Answer Relevancy`, `Context Precision`, `Context Recall`) và lưu báo cáo.
   * **[storage/reports/ragas_evaluation_report.md](storage/reports/ragas_evaluation_report.md):** Báo cáo điểm số chi tiết thực tế của cả 6 chế độ trên tập câu hỏi thực nghiệm.
   * **[storage/reports/evaluation_analysis.md](storage/reports/evaluation_analysis.md):** Báo cáo phân tích chuyên sâu lý do tại sao GraphRAG bị giảm hiệu năng so với Naive Dense và LightRAG Dual trên tập dữ liệu câu hỏi cục bộ.
3. **Giao diện người dùng & Đồ thị trực quan:**
   * **[app.py](app.py):** Ứng dụng giao diện Streamlit Chat UI hiển thị evidence, score breakdown và tracing chi tiết.
   * **[visualizations/graph_filtered.html](visualizations/graph_filtered.html):** Đồ thị tri thức (Knowledge Graph) tương tác dạng HTML được trích xuất từ tài liệu.

---

## 📂 Giải Thích Chi Tiết Cấu Trúc Dự Án (Codebase Map)

### 1. Thư mục mã nguồn chính (`src/`)

Thư mục `src/` chứa toàn bộ logic xử lý chính của dự án, chia thành các phân hệ chuyên biệt:

* **`src/common/` (Tiện ích dùng chung):**
  * **[env.py](src/common/env.py):** Nạp các biến môi trường cấu hình từ tệp `.env` hoặc `.env.local`.
  * **[openai_service.py](src/common/openai_service.py):** Đóng gói dịch vụ gọi API của OpenAI để tạo câu trả lời hoặc sinh embedding (có xử lý retry tự động).
  * **[storage_paths.py](src/common/storage_paths.py):** Định nghĩa các đường dẫn tuyệt đối của thư mục lưu trữ và file store JSON.
  * **[tokenizer.py](src/common/tokenizer.py):** Đếm và mã hóa token bằng thư viện `tiktoken`.
  * **[tracing.py](src/common/tracing.py):** Hỗ trợ lưu vết (trace) hoạt động của hệ thống RAG phục vụ cho việc debug.
  * **[utils.py](src/common/utils.py):** Các hàm bổ trợ đọc/ghi file JSON và kiểm tra thư mục.
  * **[vectorizer.py](src/common/vectorizer.py):** Thực hiện vector hóa lexical thô phục vụ tìm kiếm TF-IDF.
* **`src/data/` (Xử lý tài liệu):**
  * **[markdown_chunker.py](src/data/markdown_chunker.py):** Đọc cấu trúc Markdown để phân đoạn thông tin thông minh (theo Tiêu đề H1/H2/H3, Đoạn văn, Bảng biểu).
  * **[markdown_cleaner.py](src/data/markdown_cleaner.py):** Lọc bỏ các ký tự rác, thẻ HTML thừa từ văn bản Markdown đã trích xuất.
* **`src/embedding/` (Biểu diễn vector):**
  * **[embedding_model.py](src/embedding/embedding_model.py):** Tạo vector nhúng (Dense Embedding) từ văn bản và quản lý Vector Index.
* **`src/metadata_enrichment/` (Làm giàu siêu dữ liệu & Đồ thị):**
  * **[audit.py](src/metadata_enrichment/audit.py):** Đối soát dữ liệu thực thể và quan hệ trên đồ thị để lọc bỏ thông tin nhiễu/lỗi.
  * **[community_builder.py](src/metadata_enrichment/community_builder.py):** Phân cụm đồ thị bằng thuật toán Leiden để nhóm các thực thể có liên kết chặt chẽ vào các phân cấp cộng đồng (Communities).
  * **[community_summary_builder.py](src/metadata_enrichment/community_summary_builder.py):** Tạo mô tả tóm tắt cho từng cộng đồng (chế độ Extractive hoặc LLM).
  * **[entity_extractor.py](src/metadata_enrichment/entity_extractor.py):** Gọi LLM trích xuất các Thực thể (Entities) từ văn bản.
  * **[graph_store_builder.py](src/metadata_enrichment/graph_store_builder.py):** Xây dựng đồ thị tri thức từ danh sách thực thể/quan hệ và quản lý liên kết.
  * **[llm_client.py](src/metadata_enrichment/llm_client.py):** Client chuyên biệt xử lý các prompt LLM phục vụ trích xuất tri thức.
  * **[pipeline.py](src/metadata_enrichment/pipeline.py):** Pipeline điều phối chính cho quá trình trích xuất và làm giàu siêu dữ liệu.
  * **[relation_utils.py](src/metadata_enrichment/relation_utils.py):** Công cụ chuẩn hóa và phân loại mối quan hệ ngữ nghĩa giữa các thực thể.
* **`src/naive_rag/` (RAG truyền thống):**
  * **[indexer.py](src/naive_rag/indexer.py):** Xây dựng chỉ mục từ khóa (TF-IDF Index).
  * **[pipeline.py](src/naive_rag/pipeline.py):** Phối hợp truy xuất và sinh câu trả lời bằng các phương pháp Naive.
  * **[retriever.py](src/naive_rag/retriever.py):** Thực hiện truy xuất văn bản bằng TF-IDF và Cosine Similarity của Dense Vector.
* **`src/retrieval/` (RAG nâng cao):**
  * **[artifact_retriever.py](src/retrieval/artifact_retriever.py):** Triển khai các thuật toán truy xuất GraphRAG (Local, Global, Hybrid).
  * **[lightrag_dual_retriever.py](src/retrieval/lightrag_dual_retriever.py):** Triển khai thuật toán truy xuất kép LightRAG.

---

### 2. Các file Script điều phối (`scripts/`)

Các tệp lệnh chạy trong thư mục `scripts/` giúp vận hành và kiểm tra hệ thống:

* **[chunk_md.py](scripts/chunk_md.py):** Phân đoạn các file markdown từ thư mục `cleaned/` và lưu trữ cấu trúc paragraph/chunk vào database.
* **[build_embeddings.py](scripts/build_embeddings.py):** Gọi OpenAI Embedding API sinh vector nhúng cho tất cả các chunk dữ liệu.
* **[enrich_metadata_llm.py](scripts/enrich_metadata_llm.py):** Điều phối LLM trích xuất các thực thể và quan hệ từ các chunk văn bản.
* **[build_graph_store.py](scripts/build_graph_store.py):** Xây dựng và lưu trữ đồ thị tri thức (Graph Store) kết nối các thực thể.
* **[build_communities.py](scripts/build_communities.py):** Chạy thuật toán Leiden để phát hiện các phân cấp cộng đồng trên đồ thị.
* **[build_community_summaries.py](scripts/build_community_summaries.py):** Tạo mô tả tóm tắt cho các cộng đồng để phục vụ cho GraphRAG Global.
* **[build_indexes.py](scripts/build_indexes.py):** Rebuild nhanh toàn bộ các chỉ mục đồ thị từ embeddings và metadata có sẵn.
* **[visualize_graph.py](scripts/visualize_graph.py):** Xuất dữ liệu đồ thị tri thức thành trang HTML tương tác trực quan (PyVis).
* **[query.py](scripts/query.py):** Giao diện dòng lệnh (CLI) để truy vấn nhanh các chế độ RAG khác nhau.
* **[evaluate_ragas.py](scripts/evaluate_ragas.py):** Tự động chấm điểm Ragas trên tập dữ liệu và kết xuất báo cáo so sánh.
* **[validate_pipeline.py](scripts/validate_pipeline.py):** Kiểm tra tính toàn vẹn và đầy đủ của các tệp tin cơ sở dữ liệu đã sinh.
* **[inspect_storage.py](scripts/inspect_storage.py):** Hiển thị thống kê nhanh số lượng tài liệu, chunk, thực thể, quan hệ hiện có.
* **[extract_html.py](scripts/extract_html.py):** Trích xuất văn bản Markdown (.md) thô từ file HTML raw ban đầu.
* **[clean_markdown.py](scripts/clean_markdown.py):** Làm sạch văn bản Markdown thô, loại bỏ ký tự lỗi, thẻ HTML rác.
* **[analyze_graph.py](scripts/analyze_graph.py):** Phân tích các thông số đồ thị như số lượng nút, cạnh, mật độ phân bố.
* **[audit_graph_relation_compatibility.py](scripts/audit_graph_relation_compatibility.py):** Kiểm tra sự tương thích ngữ nghĩa của các quan hệ đồ thị.
* **[audit_llm_metadata.py](scripts/audit_llm_metadata.py):** Đối soát chất lượng siêu dữ liệu do LLM trích xuất.
* **[test_imports.py](scripts/test_imports.py):** File kiểm tra việc nạp môi trường, import thư viện và khởi tạo Ragas.

---

### 3. Thư mục dữ liệu & Lưu trữ (`storage/` & Khác)

* **`raw/`**: Thư mục chứa các tệp HTML tài liệu nghiên cứu gốc chưa qua xử lý.
* **`processed/`**: Thư mục chứa tệp Markdown (.md) thô sau khi trích xuất thông tin từ HTML bằng `scripts/extract_html.py`.
* **`cleaned/`**: Thư mục chứa tệp Markdown (.md) sạch sau khi chạy `scripts/clean_markdown.py` để làm sạch ký tự rác và thẻ HTML lỗi.
* **`storage/`**:
  * **`stores/`**: Chứa các file CSDL dạng JSON (`graph_store.json`, `entity_index.json`, `community_store.json`...) và file numpy array `embeddings.npy` dùng trực tiếp khi hệ thống RAG chạy.
  * **`traces/`**: Lưu vết log các lượt truy vấn của người dùng.
  * **`reports/`**: Chứa các báo cáo đánh giá chất lượng (Ragas report và phân tích chuyên sâu).

---

## 🛠️ Quy Trình Chuẩn Bị Dữ Liệu (Data Preparation)

Quy trình chuẩn bị dữ liệu từ tệp tài liệu thô ban đầu diễn ra qua 3 bước như sau:

```mermaid
graph LR
    HTML[raw/ - HTML gốc] -->|extract_html.py| RawMD[processed/ - MD thô]
    RawMD -->|clean_markdown.py| CleanMD[cleaned/ - MD sạch]
    CleanMD -->|chunk_md.py| Storage[storage/stores/ - Chunks]
```

1. **Trích xuất văn bản thô (`raw/` ➔ `processed/`):**
   * Đọc các tệp HTML chứa tài liệu gốc đặt trong thư mục `raw/`.
   * Sử dụng [extract_html.py](scripts/extract_html.py) để lọc nội dung văn bản chính và lưu thành tệp Markdown thô trong `processed/`.
2. **Làm sạch văn bản (`processed/` ➔ `cleaned/`):**
   * Sử dụng [clean_markdown.py](scripts/clean_markdown.py) để duyệt các file Markdown trong `processed/`, tiến hành xóa bỏ các thẻ HTML rác, sửa các cấu trúc Markdown bị lỗi định dạng và lưu vào thư mục `cleaned/`.
3. **Phân đoạn dữ liệu (`cleaned/` ➔ `storage/stores/`):**
   * Chạy [chunk_md.py](scripts/chunk_md.py) để tiến hành đọc văn bản sạch từ `cleaned/`, chia nhỏ văn bản dựa trên các thẻ tiêu đề (H1, H2, H3) và phân chia đoạn văn khoa học để lưu vào tệp chỉ mục chunks phục vụ trực tiếp cho RAG.

---

## 🚀 Cài Đặt & Cấu Hình API Key

### 1. Tạo môi trường ảo và cài đặt thư viện

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Thiết lập cấu hình API Key

Dự án này yêu cầu một khóa OpenAI API để chạy nhúng (embedding), trích xuất đồ thị tri thức và tạo câu trả lời. Bạn hãy thực hiện cấu hình theo các bước sau:

1. **Sao chép file cấu hình mẫu:**
   Sao chép tệp tin mẫu [.env.example](.env.example) và đổi tên thành `.env`:
   ```powershell
   copy .env.example .env
   ```
2. **Cập nhật khóa API OpenAI:**
   Mở tệp `.env` vừa tạo và điền khóa API của bạn vào dòng `OPENAI_API_KEY`:
   ```env
   OPENAI_API_KEY=sk-proj-yourActualAPIKeyHere...
   ```
   *(Lưu ý: Tệp `.env` đã được cấu hình tự động bỏ qua trong `.gitignore` để tránh rò rỉ khóa bảo mật lên kho mã nguồn).*

### 3. Khởi chạy giao diện Chat UI (Streamlit)

```powershell
streamlit run app.py
```

Truy cập `http://localhost:8501` trên trình duyệt để sử dụng.

---

## 📊 Các Chế Độ Truy Xuất (Retrieval Modes)

Dự án hỗ trợ so sánh hiệu năng giữa các kiến trúc:
* **LightRAG Dual:** Truy xuất kép phân tầng, tổng hợp điểm số từ Entity-level (khớp thực thể cụ thể) và Relation-level (chấm điểm quan hệ ngữ nghĩa trên đồ thị).
* **GraphRAG:** Gồm **Local** (khớp thực thể và mở rộng lân cận), **Global** (truy xuất qua tóm tắt cộng đồng) và **Hybrid** (kết hợp đa nguồn lực).
* **Naive RAG:** Gồm tìm kiếm từ khóa tương đồng từ vựng **TF-IDF** và tương đồng vector **Naive Dense**.

---

## 🌐 Trực Quan Hóa Đồ Thị Tri Thức

Bạn có thể mở trực tiếp các file trong thư mục `visualizations/` bằng trình duyệt để tương tác:
* **[visualizations/graph_llm_edges.html](visualizations/graph_llm_edges.html):** Đồ thị chứa toàn bộ liên kết ngữ nghĩa được LLM trích xuất.
* **[visualizations/graph_filtered.html](visualizations/graph_filtered.html):** Đồ thị rút gọn chỉ giữ lại các mối quan hệ có độ tin cậy lặp lại `weight >= 2`.
