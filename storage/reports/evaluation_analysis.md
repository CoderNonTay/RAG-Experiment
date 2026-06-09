# Phân Tích Kết Quả Đánh Giá Ragas - Tại Sao GraphRAG Bị "Thọt"?

Báo cáo này phân tích chi tiết kết quả đánh giá Ragas trên 6 chế độ RAG khác nhau, lý giải tại sao các phương pháp dựa trên Đồ thị (GraphRAG Local/Global) lại có điểm số thấp hơn so với **Naive Dense** và **LightRAG Dual** trên tập dữ liệu hiện tại.

---

## 1. Bảng Điểm So Sánh (Ragas Scores)

| Chế độ RAG | Faithfulness (Độ trung thực) | Answer Relevance (Độ liên quan) | Context Precision (Độ chính xác) | Context Recall (Độ phủ) | Điểm Trung Bình |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LightRAG Dual** | **0.9867** | 0.5244 | **0.9900** | 0.8000 | **0.8253** |
| **Naive Dense** | 0.8263 | 0.5328 | 0.9508 | **1.0000** | **0.8275** |
| **GraphRAG Hybrid** | 0.8503 | **0.6858** | 0.7678 | 0.8000 | **0.7760** |
| **GraphRAG Local** | 0.7568 | 0.5360 | 0.8217 | 0.9000 | **0.7536** |
| **Naive TF-IDF** | 0.6533 | 0.3195 | 0.5200 | **1.0000** | **0.6232** |
| **GraphRAG Global** | 0.9218 | 0.6789 | 0.6667 | 0.1000 | **0.5919** |

---

## 2. Phân Tích Nguyên Nhân GraphRAG Bị "Thọt"

Sự giảm sút hiệu năng của GraphRAG (đặc biệt là chế độ **Global**) trên tập dữ liệu này xuất phát từ bản chất của câu hỏi kiểm tra và cách thức hoạt động của từng thuật toán:

### A. Bản chất của Tập Câu Hỏi (Local vs. Global Queries)
Tập câu hỏi đánh giá hiện tại là các câu hỏi **truy vấn cục bộ (Local/Factoid Queries)**, yêu cầu tìm kiếm các thông tin cực kỳ chi tiết, cụ thể nằm ở một đoạn văn nhất định (ví dụ: *"RAPTOR xây dựng cây phân cấp như thế nào?"*, *"Ragas đánh giá dựa trên khía cạnh nào?"*).

* **GraphRAG Global** được thiết kế riêng cho các câu hỏi **toàn cục (Global/Aggregative Queries)** (ví dụ: *"Các chủ đề chính trong tài liệu là gì?"*). Nó hoạt động bằng cách tóm tắt các cụm thực thể (Community Summaries). Khi gặp câu hỏi chi tiết, các bản tóm tắt cộng đồng này đã bị **trừu tượng hóa quá mức**, làm mất đi các chi tiết nhỏ dẫn đến điểm **Context Recall chỉ đạt 0.1000**.
* **GraphRAG Local** tuy hỗ trợ tìm kiếm chi tiết bằng cách truy vấn các Thực thể (Entities) liên quan trực tiếp đến câu hỏi, nhưng hiệu năng của nó phụ thuộc 100% vào bước **Trích xuất Tri thức (Knowledge Graph Extraction)** ở khâu Indexing.

### B. Lỗi Rò Rỉ Mối Quan Hệ Trong Khâu Trích Xuất Đồ Thị (Graph Extraction Bottleneck)
Khi xây dựng đồ thị cho GraphRAG:
1. Mô hình LLM phải tự trích xuất các Thực thể (Entities) và Mối quan hệ (Relations). 
2. Nếu LLM bỏ sót không nhận diện các thuật ngữ chuyên môn sâu (như `RAPTOR`, `Corrective Action`, `WikiEval`) làm thực thể, hoặc không liên kết chúng với các định nghĩa tương ứng, cấu trúc đồ thị tại khu vực đó sẽ bị đứt gãy.
3. Khi người dùng hỏi về thực thể đó, GraphRAG Local/Hybrid sẽ không tìm thấy các nút liên kết tương thích, dẫn đến việc lấy thông tin bị lệch hướng (ví dụ: GraphRAG Local trả lời *"Chưa có thông tin cụ thể về Ragas..."* trong khi tài liệu gốc có bài báo về Ragas).

---

## 3. Tại Sao Naive Dense và LightRAG Dual Lại Đạt Điểm Cao?

### A. Naive Dense (Điểm TB: 0.8275)
* **Lợi thế:** Sử dụng mô hình nhúng (`text-embedding-3-small`) để tính toán độ tương đồng ngữ nghĩa trên toàn bộ các chunk văn bản thô.
* **Tại sao thắng thế:** Các câu hỏi đánh giá sử dụng rất nhiều từ khóa kỹ thuật trùng khớp với các bài báo khoa học. Mô hình Vector Embedding dễ dàng tính điểm tương đồng cao nhất cho chính xác đoạn văn định nghĩa thuật ngữ đó, đem lại **Context Recall = 1.0000** (không bị thất thoát qua các bộ lọc đồ thị).

### B. LightRAG Dual (Điểm TB: 0.8253)
* **Lợi thế:** LightRAG kết hợp cả **Vector Retrieval** truyền thống và **Graph Retrieval** (Entity & Relation).
* **Tại sao thắng thế:** Nhờ cơ chế truy xuất kép (Dual-level), khi cấu trúc đồ thị bị thiếu hụt thực thể hoặc quan hệ, cơ chế tìm kiếm vector thô sẽ hoạt động như một lớp dự phòng (fallback) để kéo lại các đoạn văn bản chứa thông tin cần tìm. Nhờ đó, LightRAG vừa giữ được độ chính xác truy xuất cao nhất (**Context Precision = 0.9900**), vừa duy trì độ trung thực câu trả lời (**Faithfulness = 0.9867**).

---

## 4. Đề Xuất Cải Tiến Cho Hệ Thống

1. **Tinh chỉnh Entity Extraction Prompt:** Cung cấp danh sách các từ khóa chuyên ngành RAG/AI vào Prompt trích xuất thực thể để LLM không bỏ sót.
2. **Giảm Chunk Size khi Indexing:** Chia nhỏ tài liệu hơn nữa để GraphRAG Local có thể liên kết các mối quan hệ chặt chẽ hơn.
3. **Ưu tiên sử dụng Hybrid/Dual Mode:** Trong môi trường thực tế, luôn kết hợp tìm kiếm Vector ngữ nghĩa và Đồ thị (như LightRAG Dual hoặc GraphRAG Hybrid) để bù đắp điểm yếu của nhau.
