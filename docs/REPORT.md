# BÁO CÁO THỰC NGHIỆM VÀ ĐÁNH GIÁ CÁC KIẾN TRÚC RAG (MINI RAG LAB)

Dự án **Mini RAG Lab** được xây dựng nhằm nghiên cứu, triển khai và đánh giá chất lượng của các kiến trúc Retrieval-Augmented Generation (RAG) khác nhau trên tập corpus bài báo khoa học. Dưới đây là báo cáo tổng hợp về các công việc đã thực hiện, kết quả đo lường thực tế và hướng phát triển tối ưu.

---

## 1. Các Công Việc Đã Thực Hiện (What Has Been Done)

Dự án đã xây dựng thành công một phòng thí nghiệm thực nghiệm RAG hoàn chỉnh bao gồm các phân hệ chính sau:

### A. Quy Trình Tiền Xử Lý và Chuẩn Bị Dữ Liệu (Data Pipeline)
Dữ liệu đầu vào đi qua một đường ống xử lý tự động để đảm bảo độ sạch và cấu trúc ngữ nghĩa:
1. **Trích xuất tài liệu (`raw/` ➔ `processed/`):** Chuyển đổi các tài liệu dạng HTML thô thành tệp Markdown (.md) để dễ xử lý.
2. **Làm sạch tài liệu (`processed/` ➔ `cleaned/`):** Loại bỏ các mã HTML rác, ký tự lỗi và định dạng sai lệch.
3. **Phân đoạn cấu trúc (`cleaned/` ➔ `storage/stores/`):** Chia nhỏ văn bản Markdown dựa trên các thẻ tiêu đề (H1, H2, H3) và các đoạn văn logic, đảm bảo các bảng biểu và danh sách không bị cắt đôi một cách tùy ý.

### B. Triển Khai Các Kiến Trúc RAG
Dự án đã hiện thực hóa 6 chế độ truy xuất khác nhau thuộc 3 trường phái RAG chính:
1. **Naive RAG (Truy xuất truyền thống):**
   * **Naive TF-IDF:** Tìm kiếm từ vựng (lexical) dựa trên tần suất từ khóa.
   * **Naive Dense:** Tìm kiếm ngữ nghĩa (semantic) sử dụng OpenAI `text-embedding-3-small` và so khớp Cosine Similarity.
2. **GraphRAG (RAG dựa trên Đồ thị Tri thức phân cấp):**
   * Sử dụng LLM (`gpt-4o-mini`) để trích xuất danh sách Thực thể (Entities) và các Mối quan hệ (Relations) dạng bộ ba (Triples).
   * Áp dụng thuật toán phân cụm đồ thị **Leiden** để phân nhóm các thực thể có liên kết chặt chẽ vào các cấp độ cộng đồng (Communities).
   * Tạo tóm tắt cộng đồng (**Community Summaries**) ở nhiều tầng phân cấp khác nhau.
   * Triển khai 3 chế độ truy xuất: **Local** (hướng thực thể), **Global** (hướng cộng đồng), và **Hybrid** (phối hợp đa tín hiệu).
3. **LightRAG (RAG đồ thị truy xuất kép):**
   * Triển khai mô hình truy xuất kép (Dual-level retrieval): **Entity-level** (khớp từ khóa cụ thể) phối hợp song song với **Relation-level** (chấm điểm quan hệ ngữ nghĩa trên đồ thị).
   * Điểm truy xuất cuối cùng được tổng hợp: `final_score = 0.55 * entity_signal + 0.45 * relation_signal`.

### C. Xây Dựng Giao Diện Streamlit Chat UI và Hệ Thống Đối Soát
* Thiết kế giao diện trò chuyện cho phép người dùng tùy chọn chế độ truy xuất.
* Giao diện cung cấp đầy đủ thông tin chuẩn đoán (Diagnostic): hiển thị các chunk văn bản gốc (Evidence), danh sách thực thể/quan hệ được kích hoạt (Diagnostics), và log vết hoạt động chi tiết (Trace).
* Xây dựng các công cụ đối soát chất lượng đồ thị (`audit.py`, `analyze_graph.py`) để phát hiện nút cô lập hoặc quan hệ bất thường.

---

## 2. Kết Quả Đo Lường Thực Tế (Ragas Metrics)

Hệ thống đã được đánh giá bằng thư viện **Ragas v0.4** trên một tập gồm 5 câu hỏi thực tế hướng chi tiết (Local/Factoid) xoay quanh các khái niệm RAG chuyên sâu. Kết quả điểm số thu được như sau:

| Chế độ RAG | Faithfulness (Độ trung thực) | Answer Relevance (Độ liên quan) | Context Precision (Độ chính xác) | Context Recall (Độ phủ) | Điểm Trung Bình |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Naive Dense** | 0.8263 | 0.5328 | 0.9508 | **1.0000** | **0.8275** |
| **LightRAG Dual** | **0.9867** | 0.5244 | **0.9900** | 0.8000 | **0.8253** |
| **GraphRAG Hybrid** | 0.8503 | **0.6858** | 0.7678 | 0.8000 | **0.7760** |
| **GraphRAG Local** | 0.7568 | 0.5360 | 0.8217 | 0.9000 | **0.7536** |
| **Naive TF-IDF** | 0.6533 | 0.3195 | 0.5200 | **1.0000** | **0.6232** |
| **GraphRAG Global** | 0.9218 | 0.6789 | 0.6667 | 0.1000 | **0.5919** |

*Chú thích: Thang điểm từ 0 đến 1. Điểm càng cao hiệu năng càng tốt.*

---

## 3. Phân Tích Chuyên Sâu Kết Quả (Deep Analysis)

Dựa trên bảng điểm Ragas, chúng ta rút ra những nhận xét quan trọng:

### A. Tại Sao Naive Dense Đạt Điểm Trung Bình Cao Nhất (0.8275)?
* **Lý do:** Tập câu hỏi đánh giá hiện tại chứa rất nhiều từ khóa kỹ thuật chuyên sâu (ví dụ: *"Self-RAG là gì"*, *"cơ chế hoạt động của CRAG"*). Dense vector embedding (`text-embedding-3-small`) hoạt động cực tốt khi so khớp trực tiếp câu hỏi này với đoạn văn định nghĩa cụ thể trong bài báo.
* **Kết quả:** Đạt điểm phủ ngữ cảnh tuyệt đối **Context Recall = 1.0000**. Tuy nhiên, điểm trung thực câu trả lời (**Faithfulness = 0.8263**) thấp hơn đáng kể so với LightRAG do văn bản thô được truy xuất đôi khi chứa cả các thông tin nhiễu xung quanh.

### B. Ưu Thế Vượt Trội Của LightRAG Dual (0.8253)
* **Lý do:** LightRAG kết hợp song song cả tìm kiếm vector ngữ nghĩa và tìm kiếm đồ thị (nút/quan hệ). 
* **Kết quả:** Đạt điểm chính xác ngữ cảnh cao nhất hệ thống **Context Precision = 0.9900** và độ trung thực câu trả lời cao nhất **Faithfulness = 0.9867**. Nhờ cơ chế truy xuất kép, LightRAG loại bỏ gần như hoàn toàn hiện tượng ảo tưởng (hallucination) của LLM bằng cách chỉ cung cấp ngữ cảnh cực sạch và tập trung cho generator.

### C. Lý Giải Hiện Tượng GraphRAG Bị "Thọt" (Đặc biệt là Global - 0.5919)
* **GraphRAG Global:** Nhận điểm số cực thấp ở độ phủ ngữ cảnh **Context Recall = 0.1000**. Nguyên nhân do Global Mode hoạt động dựa trên các bản tóm tắt cộng đồng thực thể (Community Summaries). Các bản tóm tắt này đã bị khái quát hóa để trả lời câu hỏi vĩ mô, do đó khi gặp câu hỏi chi tiết về thuật toán cụ thể, nó bị mất đi các "fact" quan trọng.
* **GraphRAG Local & Hybrid:** Đạt kết quả khá ổn định (khoảng 0.75 - 0.77). Tuy nhiên, hiệu năng bị giới hạn do chất lượng của bước **Trích xuất Đồ thị (Graph Extraction)** bằng LLM. Nếu LLM bỏ sót thực thể hoặc không liên kết mối quan hệ giữa các thuật ngữ phức tạp trong quá trình indexing, đường dẫn truy xuất trên đồ thị sẽ bị đứt gãy, dẫn đến mất ngữ cảnh quan trọng.

---

## 4. Hướng Cải Thiện Trong Tương Lai (Future Improvements)

Để khắc phục các giới hạn hiện tại của GraphRAG và nâng cấp hiệu năng tổng thể của lab thực nghiệm này, các giải pháp sau được đề xuất:

### 1. Tối Ưu Hóa Khâu Trích Xuất Tri Thức (Knowledge Graph Extraction)
* **Cải tiến:** Tinh chỉnh hệ thống Prompt trích xuất thực thể/quan hệ của LLM. Cung cấp một danh sách từ vựng chuyên ngành AI/RAG (Domain Dictionary) để LLM không bỏ sót các thực thể quan trọng như `RAPTOR`, `Corrective Action`, `WikiEval`.
* **Tham số:** Giảm kích thước chunk size khi indexing đồ thị để các mối quan hệ được liên kết chặt chẽ hơn.

### 2. Triển Khai Chuẩn Hóa Thực Thể (Entity Resolution / Alias Merging)
* **Vấn đề:** Hiện tại đồ thị bị phân mảnh do LLM trích xuất các từ đồng nghĩa thành các thực thể khác nhau (ví dụ: `LLMs`, `Large Language Models`, `Mô hình ngôn ngữ lớn`).
* **Giải pháp:** Xây dựng module tự động gom cụm và hợp nhất các thực thể đồng nghĩa sau khi trích xuất để làm tăng mật độ liên kết đồ thị.

### 3. Nâng Cấp Bản Tóm Tắt Cộng Đồng (Community Summarization)
* **Cải tiến:** Chuyển từ chế độ tóm tắt trích xuất từ khóa thô (`extractive` summaries) sang tóm tắt tự nhiên bằng LLM sinh (`llm` summaries) khi chạy `build_community_summaries.py`. Việc này giúp bản tóm tắt cộng đồng chứa nhiều ngữ cảnh chất lượng hơn, giúp cải thiện điểm số của GraphRAG Global.

### 4. Tối Ưu Chi Phí API và Thời Gian Xử Lý
* **Cải tiến:** Sử dụng các mô hình ngôn ngữ lớn mã nguồn mở chạy local (như Llama-3-8B hoặc Qwen-2.5-Coder) để đảm nhận khâu trích xuất đồ thị (bước đắt đỏ nhất), chỉ sử dụng OpenAI GPT cho khâu sinh câu trả lời (generation).
