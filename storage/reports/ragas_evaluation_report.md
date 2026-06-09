# Báo Cáo Đánh Giá RAGAS - So Sánh Hiệu Năng Các Chế Độ RAG
**Thời gian đánh giá:** June 2026
Báo cáo này đánh giá và so sánh chất lượng trích xuất ngữ cảnh và tạo câu trả lời của 6 chế độ RAG khác nhau bằng thư viện **Ragas** trên corpus paper nghiên cứu khoa học.
## 1. Bảng Điểm Số Tổng Hợp
| Chế độ RAG | Faithfulness (Độ trung thực) | Answer Relevance (Độ liên quan) | Context Precision (Độ chính xác) | Context Recall (Độ phủ) | Điểm Trung Bình |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LightRAG Dual** | 0.9867 | 0.5244 | 0.9900 | 0.8000 | **0.8253** |
| **GraphRAG Local** | 0.7568 | 0.5360 | 0.8217 | 0.9000 | **0.7536** |
| **GraphRAG Global** | 0.9218 | 0.6789 | 0.6667 | 0.1000 | **0.5919** |
| **GraphRAG Hybrid** | 0.8503 | 0.6858 | 0.7678 | 0.8000 | **0.7760** |
| **Naive Dense** | 0.8263 | 0.5328 | 0.9508 | 1.0000 | **0.8275** |
| **Naive TF-IDF** | 0.6533 | 0.3195 | 0.5200 | 1.0000 | **0.6232** |

*Chú thích: Điểm số nằm trong khoảng [0, 1]. Điểm càng cao hiệu năng càng tốt.*
## 2. Chi Tiết Câu Trả Lời Từng Câu Hỏi
### Câu hỏi 1: LightRAG so với GraphRAG có điểm gì khác biệt chính?
**Câu trả lời mẫu (Ground Truth):**
> LightRAG kết hợp dual-level retrieval (entity và relation) giúp giảm chi phí tính toán và cập nhật đồ thị động dễ dàng hơn. Trong khi đó, GraphRAG của Microsoft dựa trên phân cấp cộng đồng (community summaries) bằng các thuật toán modularity như Leiden, phù hợp cho các câu hỏi global mang tính khái quát cao nhưng chi phí indexing và truy vấn lớn hơn.

#### ❖ LightRAG Dual
*Ragas Metrics: Faithfulness=1.00 | Answer Relevance=0.00 | Context Precision=0.95 | Context Recall=0.50*

So với GraphRAG, LightRAG không được đề cập trong các đoạn thông tin đã cung cấp. Tuy nhiên, dựa trên chứng cứ từ GraphRAG so với phương pháp RAG vector, có thể phân tích rằng GraphRAG có các ưu điểm sau:

- **Khả năng tổng hợp toàn cục**: GraphRAG có khả năng thực hiện "sensemaking" toàn cục, cho phép nó trả lời các câu hỏi yêu cầu hiểu biết sâu rộng về toàn bộ tập dữ liệu, trong khi RAG vector thường chỉ tìm kiếm các thông tin cụ thể và giới hạn hơn [graph_rag_c005].
- **Tính hiệu quả khi sử dụng LLM**: GraphRAG đã được chứng minh là vượt trội hơn RAG vector trong việc tạo ra phản hồi đa dạng và phong phú khi sử dụng GPT-4, cho thấy nó có thể tạo ra những câu trả lời toàn diện hơn cho số lượng câu hỏi đa dạng [graph_rag_c004].

Chứng cứ này cho thấy rằng GraphRAG là một cải tiến đáng kể so với RAG vector trong các ứng dụng yêu cầu cách tiếp cận tổng thể hơn. Tuy nhiên, thông tin về LightRAG không có làm hạn chế khả năng so sánh hoàn chỉnh giữa nó với GraphRAG.

### Bằng chứng
- GraphRAG mạnh mẽ hơn RAG vector khi sử dụng GPT-4 trong việc tạo ra câu trả lời cho các câu

#### ❖ GraphRAG Local
*Ragas Metrics: Faithfulness=0.91 | Answer Relevance=0.78 | Context Precision=1.00 | Context Recall=1.00*

LightRAG và GraphRAG có những khác biệt chính sau đây:

1. **Phương pháp thu thập thông tin**: LightRAG sử dụng một hệ thống thu thập thông tin hai cấp độ kết hợp với lập chỉ mục văn bản dựa trên đồ thị, cho phép nắm bắt cả thông tin cấp thấp và cấp cao để tối ưu hóa quy trình thu thập. Ngược lại, GraphRAG tập trung vào khả năng tạo ý nghĩa toàn cầu từ toàn bộ tập hợp dữ liệu, điều này rất hiệu quả trong việc xử lý các câu hỏi lớn mà không có câu trả lời đúng duy nhất [light_rag_c005][graph_rag_c004].

2. **Hiệu suất với các tập dữ liệu lớn**: Trong các thử nghiệm, LightRAG đã chứng minh sự vượt trội trong việc tạo ra sự đa dạng trong phản hồi, đặc biệt với các tập dữ liệu lớn như Luật, trong khi GraphRAG hiệu quả hơn trong việc tạo ra các phản hồi chính xác cho các câu hỏi phức tạp và rộng [light_rag_c026][light_rag_c005].

3. **Quá trình cập nhật dữ liệu**: LightRAG tỏ ra hiệu quả hơn trong việc cập nhật dữ liệu mà không cần làm lại toàn bộ chỉ mục, giúp tiết kiệm chi phí tính toán. Trong khi đó, GraphRAG cần phải tái cấu trúc cộng đồng tồn tại để thêm dữ

#### ❖ GraphRAG Global
*Ragas Metrics: Faithfulness=0.90 | Answer Relevance=0.78 | Context Precision=1.00 | Context Recall=0.00*

LightRAG và GraphRAG có một số điểm khác biệt chính:

1. **Tính toàn diện và sự đa dạng**: LightRAG được đánh giá là vượt trội hơn GraphRAG ở nhiều khía cạnh, bao gồm tính toàn diện và sự đa dạng trong phản hồi [community_111_map_report].

2. **Phương pháp lập chỉ mục**: LightRAG tích hợp phương pháp lập chỉ mục dựa trên đồ thị để cải thiện khả năng hiểu biết và hiệu quả trong việc truy xuất thông tin, trong khi GraphRAG có thể không tập trung vào khía cạnh này [community_153_map_report].

3. **Cập nhật gia tăng**: LightRAG nhấn mạnh khả năng cập nhật gia tăng và truy xuất hai cấp độ, mà GraphRAG có thể thiếu [community_153_map_report].

Bằng chứng:
- LightRAG vượt trội hơn GraphRAG ở tính toàn diện và sự đa dạng [chunk_111].
- LightRAG sử dụng phương pháp lập chỉ mục dựa trên đồ thị để cải thiện hiệu quả truy xuất thông tin [chunk_153].
- LightRAG hỗ trợ cập nhật gia tăng và truy xuất hai cấp độ [chunk_153].

#### ❖ GraphRAG Hybrid
*Ragas Metrics: Faithfulness=0.77 | Answer Relevance=0.78 | Context Precision=1.00 | Context Recall=1.00*

LightRAG và GraphRAG có vài khác biệt chính:

1. **Phương pháp thu hồi**: LightRAG tích hợp một phương pháp thu hồi cấp độ đôi, cho phép tiếp cận thông tin từ cả khía cạnh thấp và cao, trong khi GraphRAG tập trung vào việc thực hiện hiểu biết toàn cầu trên toàn bộ tập dữ liệu. Điều này giúp LightRAG duy trì chi phí tính toán thấp và thích ứng nhanh hơn với dữ liệu mới mà không cần xây dựng lại toàn bộ chỉ mục [light_rag_c005][light_rag_c032].

2. **Hiệu suất**: Kết quả cho thấy cả LightRAG và GraphRAG đều vượt trội hơn các phương pháp thu hồi thuần túy, nhưng LightRAG đặc biệt nổi bật trong việc tạo ra sự đa dạng trong phản hồi, đặc biệt với tập dữ liệu lớn. Ngược lại, GraphRAG có thể gặp khó khăn trong việc quản lý dữ liệu mới, có thể mất thời gian và tốn chi phí tính toán lớn trong quá trình bổ sung thông tin [light_rag_c026][graph_rag_c004].

3. **Dễ dàng sử dụng và phát hành**: GraphRAG có sẵn như một phần mềm mã nguồn mở và có thể được tích hợp vào nhiều thư viện mã nguồn mở khác nhau, trong khi LightRAG dường như chưa có nhiều thông tin tương tự [graph_rag_c004].

#### ❖ Naive Dense
*Ragas Metrics: Faithfulness=0.91 | Answer Relevance=0.78 | Context Precision=0.95 | Context Recall=1.00*

LightRAG và GraphRAG có một số điểm khác biệt chính:

1. **Hiệu suất trong dữ liệu lớn**: LightRAG vượt trội hơn GraphRAG khi xử lý các tập dữ liệu lớn và phức tạp. Nó cho thấy lợi thế rõ ràng, đặc biệt trong các ngữ cảnh ngôn ngữ phong phú, trong khi GraphRAG chỉ đạt khoảng 20% tỷ lệ thắng so với LightRAG [light_rag_c027].

2. **Đa dạng phản hồi**: LightRAG cải thiện sự đa dạng của phản hồi bằng cách tích hợp việc truy xuất chi tiết và tổng quát. Cách tiếp cận này cho phép nó trả lời các câu hỏi phức tạp với nhiều góc nhìn khác nhau, điều mà GraphRAG không thể làm tốt như vậy [light_rag_c027], [light_rag_c026].

3. **Cách tiếp cận truy xuất**: LightRAG sử dụng một mô hình truy xuất đa cấp, cho phép khai thác thông tin từ cả các thực thể cụ thể lẫn các chủ đề rộng lớn, trong khi GraphRAG tập trung vào việc tạo ra tóm tắt từ các phần lớn của nguồn dữ liệu [graph_rag_c006].

### Bằng chứng
- LightRAG liên tục vượt trội GraphRAG trong các bài kiểm tra hiệu suất với dữ liệu lớn [light_rag_c027].
-

#### ❖ Naive TF-IDF
*Ragas Metrics: Faithfulness=1.00 | Answer Relevance=0.78 | Context Precision=1.00 | Context Recall=1.00*

Điểm khác biệt chính giữa LightRAG và GraphRAG nằm ở khả năng xử lý và hiệu suất khi làm việc với các tập dữ liệu lớn và ngữ cảnh ngôn ngữ phức tạp. LightRAG vượt trội hơn GraphRAG trong nhiều khía cạnh:

1. **Hiệu suất cao hơn**: LightRAG cho thấy sự ưu việt rõ rệt so với GraphRAG, đặc biệt là trong các tập dữ liệu lớn, như dữ liệu pháp lý, nơi LightRAG vượt trội về tỷ lệ chiến thắng so với GraphRAG [light_rag_c027].

2. **Độ đa dạng trong phản hồi**: LightRAG sử dụng cơ chế truy xuất hai cấp, kết hợp truy xuất thông tin chi tiết và tổng quan, giúp tạo ra nhiều loại phản hồi khác nhau, đáp ứng cả các truy vấn cụ thể và tổng quát [light_rag_c026].

3. **Khả năng xử lý truy vấn phức tạp**: LightRAG có khả năng xử lý hiệu quả các truy vấn yêu cầu nhiều quan điểm liên quan đến nhiều chủ đề, cho phép cung cấp các câu trả lời chính xác và phù hợp hơn trong các tình huống phức tạp [light_rag_c027].

Bằng chứng:
- LightRAG vượt trội hơn trong dữ liệu lớn với ngữ cảnh phức tạp [light_rag_c027].
- LightRAG nâng

---
### Câu hỏi 2: Mô tả cơ chế hoạt động của Corrective Retrieval-Augmented Generation (CRAG).
**Câu trả lời mẫu (Ground Truth):**
> CRAG (Corrective RAG) thiết kế một bộ đánh giá chất lượng tài liệu (retrieval evaluator) để đánh giá độ liên quan của tài liệu được trích xuất. Dựa trên kết quả đánh giá (Correct, Incorrect, Ambiguous), CRAG sẽ quyết định thực hiện các hành động sửa lỗi: sử dụng tài liệu nếu đúng, loại bỏ và tìm kiếm trên web nếu sai, hoặc kết hợp cả hai nguồn nếu không chắc chắn.

#### ❖ LightRAG Dual
*Ragas Metrics: Faithfulness=1.00 | Answer Relevance=0.73 | Context Precision=1.00 | Context Recall=1.00*

Corrective Retrieval-Augmented Generation (CRAG) hoạt động bằng cách cải thiện độ tin cậy của quá trình tạo ra văn bản trong các mô hình ngôn ngữ lớn (LLMs). Cơ chế hoạt động của CRAG bao gồm các bước chính sau:

1. **Đánh giá tài liệu lấy được**: Một bộ đánh giá nhẹ được thiết kế để đánh giá chất lượng tổng thể của các tài liệu lấy được cho một truy vấn. Bộ đánh giá này sẽ trả về mức độ tự tin, từ đó kích hoạt các hành động hồi phục tri thức khác nhau, ví dụ như "Đúng," "Sai," hoặc "Mơ hồ" [crag_c001].

2. **Tìm kiếm web mở rộng**: Trong trường hợp các tài liệu lấy được từ cơ sở dữ liệu tĩnh không đạt yêu cầu, CRAG tích hợp tìm kiếm trên web quy mô lớn để mở rộng và phong phú hóa kết quả lấy được. Điều này giúp cải thiện độ đa dạng và phạm vi thông tin thu thập được [crag_c004].

3. **Giải mã và tái cấu trúc**: CRAG sử dụng một thuật toán "giải mã rồi tái cấu trúc" để chọn lọc thông tin quan trọng và loại bỏ nội dung không liên quan trong các tài liệu đã lấy được. Điều này cải thiện khả năng sử dụng của dữ liệu muốn tạo ra [crag_c026].

Tổng thể, CR

#### ❖ GraphRAG Local
*Ragas Metrics: Faithfulness=1.00 | Answer Relevance=0.76 | Context Precision=1.00 | Context Recall=1.00*

Corrective Retrieval-Augmented Generation (CRAG) là một phương pháp cải tiến nhằm tăng cường khả năng tìm kiếm và sinh nội dung của các mô hình RAG thông qua các chiến lược sửa chữa. CRAG hoạt động bằng cách cải thiện chất lượng kết quả tìm kiếm mà hệ thống đánh giá là không chính xác, từ đó nâng cao độ chính xác trong các nhiệm vụ sinh ngắn và dài hạn.

CRAG được kiểm tra dựa trên bốn tập dữ liệu khác nhau: PopQA (sinh ngắn), Biography (sinh dài), PubHealth (câu hỏi đúng-sai) và Arc-Challenge (câu hỏi trắc nghiệm). Phương pháp này chứng minh được tính linh hoạt và khả năng áp dụng toàn diện trong nhiều tình huống khác nhau, từ sinh ngắn hạn đến sinh dài hạn và các nhiệm vụ đóng. Kết quả thực nghiệm cho thấy CRAG không chỉ cải thiện hiệu suất của RAG mà còn vượt trội hơn các phương pháp tiên tiến khác như Self-RAG, với các mức độ cải thiện đáng kể về độ chính xác trên nhiều tác vụ khác nhau [crag_c017][crag_c005][crag_c019].

### Bằng chứng
- CRAG được thiết kế nhằm cải thiện chất lượng tìm kiếm bằng cách sửa chữa các kết quả bị đánh giá sai [crag_c017].
- Kết quả cho thấy CRAG có thể vượt trội hơn RAG đến 36

#### ❖ GraphRAG Global
*Ragas Metrics: Faithfulness=1.00 | Answer Relevance=0.76 | Context Precision=0.83 | Context Recall=0.50*

Corrective Retrieval-Augmented Generation (CRAG) hoạt động bằng cách cải thiện chất lượng tài liệu được truy xuất thông qua một bộ đánh giá nhẹ, tự động điều chỉnh các kết quả không chính xác. CRAG sử dụng phương pháp phân tích và tái cấu trúc thông tin (decompose-then-recompose), áp dụng các chỉ số độ tin cậy và độ liên quan để nâng cao hiệu suất. Điều này giúp giảm thiểu thông tin không chính xác trong quá trình sinh văn bản và cải thiện độ chính xác của các câu trả lời qua các tác vụ hỏi đáp, đặc biệt trong các tình huống phức tạp [community_008_map_report][community_002_map_report].

Bằng chứng:
- CRAG cải thiện chất lượng tài liệu thông qua đánh giá nhẹ và tự động điều chỉnh kết quả không chính xác [community_008_map_report].
- CRAG sử dụng phương pháp decompose-then-recompose và các chỉ số độ tin cậy, độ liên quan [community_008_map_report].
- CRAG giúp giảm hiện tượng 'hallucination' trong các mô hình ngôn ngữ lớn [community_002_map_report].

#### ❖ GraphRAG Hybrid
*Ragas Metrics: Faithfulness=0.82 | Answer Relevance=0.77 | Context Precision=1.00 | Context Recall=1.00*

Corrective Retrieval-Augmented Generation (CRAG) là một phương pháp được thiết kế để cải thiện hiệu suất của các mô hình sinh ngôn ngữ tự động bằng cách khắc phục các kết quả được truy xuất không chính xác. CRAG hoạt động như sau:

1. **Đánh giá Kết quả Truy xuất**: Một bộ đánh giá nhẹ được xây dựng để ước lượng điểm độ liên quan của các tài liệu đã được truy xuất so với truy vấn đầu vào. Điểm độ liên quan này được phân loại thành ba mức độ tự tin: Đúng, Sai, và Mơ hồ.

2. **Chiến lược Khắc phục**:
   - Nếu kết quả được đánh giá là "Đúng", các tài liệu sẽ được tinh chỉnh thành những đoạn kiến thức chính xác hơn thông qua quá trình phân tách, lọc, và tái cấu trúc.
   - Nếu đánh giá là "Sai", các tài liệu sẽ bị loại bỏ và tìm kiếm từ web sẽ được sử dụng như một nguồn thông tin bổ sung.
   - Nếu kết quả không rõ ràng, một hành động cân bằng sẽ được thực hiện để kết hợp cả hai chiến lược trên.

3. **Áp dụng vào Mô hình Sinh**: Cuối cùng, sau khi tối ưu hóa kết quả truy xuất, bất kỳ mô hình sinh ngôn ngữ nào cũng có thể được sử dụng để tạo văn bản [crag_c001][cr

#### ❖ Naive Dense
*Ragas Metrics: Faithfulness=1.00 | Answer Relevance=0.72 | Context Precision=1.00 | Context Recall=1.00*

Corrective Retrieval-Augmented Generation (CRAG) hoạt động bằng cách cải thiện độ tin cậy trong quá trình sinh nội dung của mô hình ngôn ngữ lớn (LLMs) thông qua các công cụ đánh giá và điều chỉnh thu thập kiến thức. Hệ thống này sử dụng một bộ đánh giá thu thập nhẹ có khả năng đánh giá chất lượng tài liệu đã thu thập cho một truy vấn. Dựa trên những đánh giá này, CRAG có thể kích hoạt các hành động thu thập khác nhau (ví dụ: "Đúng", "Sai", "Không rõ") nhằm tối ưu hóa thông tin thu thập được.

CRAG tích hợp tìm kiếm trên web để mở rộng kết quả thu thập, giúp giảm thiểu việc sử dụng tài liệu không chính xác từ các nguồn cố định. Bằng cách áp dụng thuật toán phân tích rồi tái tổ chức, CRAG có thể tập trung vào thông tin chính và loại bỏ những dữ liệu không cần thiết, từ đó nâng cao hiệu quả của tài liệu thu thập được trong quá trình sinh nội dung [crag_c026][crag_c001][crag_c004].

### Bằng chứng
- CRAG cải thiện độ tin cậy của việc sinh nội dung bằng cách sử dụng bộ đánh giá nhẹ để phân tích tài liệu thu thập [crag_c026].
- Khả năng tự điều chỉnh và tối ưu hóa tài liệu tạo ra tính thích ứng với nhiều

#### ❖ Naive TF-IDF
*Ragas Metrics: Faithfulness=1.00 | Answer Relevance=0.82 | Context Precision=0.20 | Context Recall=1.00*

Cơ chế hoạt động của Corrective Retrieval-Augmented Generation (CRAG) là một quy trình được thiết kế để cải thiện độ chính xác của các mô hình tạo sinh bằng cách khắc phục những rủi ro liên quan đến việc truy xuất thông tin sai lệch. CRAG sử dụng một bộ đánh giá truy xuất nhẹ để thực hiện ba hành động phân biệt liên quan đến việc lấy kiến thức. Nó tận dụng tìm kiếm trên web và tối ưu hóa việc sử dụng kiến thức để tăng cường khả năng tự điều chỉnh và sử dụng hiệu quả các tài liệu đã truy xuất. 

CRAG cũng cho thấy khả năng thích ứng với các phương pháp dựa trên RAG và có thể áp dụng cho cả các nhiệm vụ sinh ngắn và dài. Đặc điểm nổi bật của CRAG là nó có thể được tích hợp dễ dàng với nhiều phương pháp RAG khác nhau, mặc dù việc tinh chỉnh một bộ đánh giá truy xuất bên ngoài là điều không thể tránh khỏi [crag_c016][crag_c026].

Bằng chứng:
- CRAG cải thiện tính linh hoạt của các phương pháp RAG và khả năng tự điều chỉnh thông qua việc đánh giá truy xuất [crag_c016].
- Nó xử lý những yếu điểm do các truy xuất không chính xác dẫn đến thông tin sai lệch cho các mô hình sinh [crag_c026].

---
### Câu hỏi 3: Self-RAG là gì và nó tự cải thiện chất lượng câu trả lời như thế nào?
**Câu trả lời mẫu (Ground Truth):**
> Self-RAG là kiến trúc RAG tự phản hồi (Self-Reflective RAG) huấn luyện mô hình ngôn ngữ lớn (LLM) để sinh ra các mã phản hồi (reflection tokens) đặc biệt nhằm kiểm soát quá trình retrieval và generation. Mô hình tự đánh giá xem có cần retrieve hay không, độ hữu ích của ngữ cảnh, độ trung thực của câu trả lời và chất lượng tổng hợp cuối cùng.

#### ❖ LightRAG Dual
*Ragas Metrics: Faithfulness=0.93 | Answer Relevance=0.70 | Context Precision=1.00 | Context Recall=1.00*

Self-RAG là một phương pháp trong hệ thống RAG (Retrieval-Augmented Generation) được đề xuất để cải thiện độ chính xác của các câu trả lời bằng cách chọn lọc thông tin cần thiết và sử dụng một mô hình phê bình để quyết định xem có cần thực hiện truy xuất hay không. Phương pháp này tập trung vào việc giảm thiểu các sai sót do truy xuất không chính xác có thể gây ra bằng cách chỉ thực hiện truy xuất khi thật sự cần thiết, từ đó nâng cao hiệu quả và độ liên quan của thông tin.

Cụ thể, Self-RAG cho phép các mô hình ngôn ngữ lớn (LLMs) chủ động xác định thời điểm và nội dung tối ưu để truy xuất, giúp cải thiện sự hiệu quả và độ chính xác của thông tin [gao_survey_rag_c032]. Self-RAG cũng được thiết kế để xử lý những tình huống mà kết quả truy xuất không chính xác và làm cho việc sinh ra câu trả lời trở nên mạnh mẽ hơn [crag_c007].

### Bằng chứng
- Self-RAG cho phép truy xuất chọn lọc và sử dụng mô hình phê bình để quyết định xem có thực hiện truy xuất hay không [crag_c007].
- Phương pháp này giúp LLMs chủ động trong việc xác định thời điểm và nội dung truy xuất, nâng cao hiệu quả và liên quan của thông tin [gao_survey_rag_c032].

#### ❖ GraphRAG Local
*Ragas Metrics: Faithfulness=0.50 | Answer Relevance=0.65 | Context Precision=0.89 | Context Recall=1.00*

Self-RAG là phương pháp cải tiến của Retrieval-Augmented Generation (RAG), được đề xuất bởi Asai và cộng sự vào năm 2024. Trong phương pháp này, LLaMA2 được tinh chỉnh trên dữ liệu huấn luyện hướng dẫn, bao gồm nhiều tập hợp token phản chiếu được gán nhãn bởi GPT-4. Self-RAG nhằm mục đích cải thiện chất lượng câu trả lời bằng cách sử dụng những thông tin thu được thông qua việc kết hợp các token này, giúp nâng cao sự chính xác và tính đầy đủ của thông tin được sinh ra.

Bằng chứng:
- Self-RAG tinh chỉnh LLaMA2 với dữ liệu hướng dẫn chứa các token phản chiếu được gán nhãn bởi GPT-4 [crag_c018].

#### ❖ GraphRAG Global
*Ragas Metrics: Faithfulness=1.00 | Answer Relevance=0.75 | Context Precision=1.00 | Context Recall=0.00*

Self-RAG là một phương pháp trong hệ thống RAG nhằm tự động cải thiện chất lượng câu trả lời. Nó hoạt động thông qua cơ chế tự sửa lỗi, nơi mà các câu trả lời được điều chỉnh và tối ưu hóa dựa trên phản hồi từ người dùng và thông tin từ các câu trả lời trước đó. Quá trình này không chỉ nâng cao độ chính xác và độ tin cậy của thông tin mà còn cải thiện tính liên quan của các phản hồi sau.

### Bằng chứng
- Self-RAG cải thiện chất lượng câu trả lời bằng cách sử dụng cơ chế tự sửa lỗi và thông tin bổ sung khác [community_215_map_report].
- Nó điều chỉnh và tối ưu hóa phản hồi dựa trên các thông tin từ câu trả lời trước đó [community_122_map_report].
- Hệ thống học hỏi từ các tương tác trước đó để cải thiện độ chính xác và tính liên quan của thông tin [community_120_map_report].

#### ❖ GraphRAG Hybrid
*Ragas Metrics: Faithfulness=1.00 | Answer Relevance=0.75 | Context Precision=1.00 | Context Recall=0.50*

Self-RAG là một phương pháp trong hệ thống RAG (Retrieval-Augmented Generation) cải thiện chất lượng câu trả lời bằng cách tinh chỉnh mô hình LLaMA2 trên dữ liệu huấn luyện hướng dẫn, bao gồm các bộ token phản ánh được gán nhãn bởi GPT-4. Điều này cho phép mô hình cải thiện tính chính xác và độ thực tiễn của các câu trả lời mà nó sản xuất [crag_c018].

Bằng chứng:
- Self-RAG tinh chỉnh LLaMA2 trên dữ liệu huấn luyện hướng dẫn với token phản ánh từ GPT-4 [crag_c018].
- Nó thuộc về nhóm RAG nâng cao, cho thấy sự phát triển mới nhất trong lĩnh vực này [crag_c018].

#### ❖ Naive Dense
*Ragas Metrics: Faithfulness=0.22 | Answer Relevance=0.00 | Context Precision=1.00 | Context Recall=1.00*

Self-RAG là một phương pháp trong mô hình RAG (Retrieval-Augmented Generation) nhằm cải thiện chất lượng câu trả lời bằng cách tự động cải thiện khả năng tự sửa lỗi dựa trên thông tin được truy xuất. Mặc dù thông tin chi tiết về Self-RAG không được cung cấp rõ ràng, nhưng nó đã được thử nghiệm trong các phương pháp RAG khác và cho thấy khả năng thích ứng tốt với các phương thức này [crag_c005]. 

Các chiến lược sửa lỗi trong Self-RAG cho phép mô hình tự động phát hiện và sửa chữa những thông tin không chính xác trong quá trình tạo câu trả lời, từ đó nâng cao tính chính xác và độ tin cậy của các phản hồi [gao_survey_rag_c037].

**Bằng chứng:**
- Self-RAG đã được thực nghiệm trong các nghiên cứu về RAG cho thấy khả năng thích ứng cao [crag_c005].
- Các phương pháp trong RAG, bao gồm Self-RAG, phải đối mặt với các thách thức như khả năng chịu noise và độ chính xác của thông tin [gao_survey_rag_c037].

#### ❖ Naive TF-IDF
*Ragas Metrics: Faithfulness=0.60 | Answer Relevance=0.00 | Context Precision=1.00 | Context Recall=1.00*

Bằng chứng về Self-RAG và cách nó cải thiện chất lượng câu trả lời không được cung cấp trong các tài liệu đã lấy. Do đó, thông tin tôi có để trả lời câu hỏi này là không đủ. Để hiểu rõ hơn về Self-RAG, cần có tài liệu chi tiết hơn về thuật toán và cách thức hoạt động của nó.

### Bằng chứng
- Không có thông tin cụ thể nào về Self-RAG hoặc cách thức nó nâng cao chất lượng câu trả lời trong tài liệu đã được lấy. 
- Các phương pháp như LightRAG và RAPTOR chỉ đề cập đến khái niệm chung mà không đi sâu vào Self-RAG.

---
### Câu hỏi 4: RAPTOR xây dựng cấu trúc cây phân cấp như thế nào để phục vụ retrieval?
**Câu trả lời mẫu (Ground Truth):**
> RAPTOR (Recursive Abstractive Processing for Tree-Organized Retrieval) xây dựng cấu trúc cây phân cấp từ dưới lên bằng cách gom cụm các chunk văn bản (clustering) bằng thuật toán Gaussian Mixture Models và viết tóm tắt (abstractive summarization) cho các cụm này đệ quy cho đến khi tạo thành một cây phân cấp. Quá trình retrieval sẽ truy vấn trên toàn bộ các cấp độ của cây để lấy cả thông tin chi tiết và thông tin tóm tắt vĩ mô.

#### ❖ LightRAG Dual
*Ragas Metrics: Faithfulness=1.00 | Answer Relevance=0.54 | Context Precision=1.00 | Context Recall=1.00*

RAPTOR xây dựng cấu trúc cây phân cấp bằng cách áp dụng hai chiến lược truy vấn chính: "tree traversal" (duyệt cây) và "collapsed tree" (cây thu gọn). Cụ thể:

1. **Duyệt cây**: Phương pháp này tiến hành duyệt cây theo từng lớp, chọn lựa các nút liên quan nhất ở mỗi tầng. Tại mỗi lớp, RAPTOR tính toán độ tương đồng cosine giữa embedding của truy vấn và các nút, sau đó chọn ra top-k nút có độ tương đồng cao nhất. Quá trình này được lặp lại cho đến khi đến các nút lá, và mọi văn bản từ các nút đã chọn được gộp lại để tạo thành ngữ cảnh truy xuất [raptor_c012].

2. **Cây thu gọn**: Phương pháp này đơn giản hóa quá trình truy vấn bằng cách xem xét tất cả các nút trong cây cùng một lúc, tạo ra một lớp duy nhất từ tất cả các lớp trong cây nguyên bản. Điều này cho phép tính toán độ tương đồng cosine cho từng nút trong toàn bộ cây mà không cần duyệt từng lớp [raptor_c014].

RAPTOR sử dụng thuật toán clustering dựa trên Mô hình Phân phối Gaussian hỗn hợp (GMM) để tổ chức các đoạn văn bản thành các nhóm liên quan [raptor_c009].

### Bằng chứng
- RAP

#### ❖ GraphRAG Local
*Ragas Metrics: Faithfulness=1.00 | Answer Relevance=0.48 | Context Precision=0.42 | Context Recall=1.00*

RAPTOR xây dựng cấu trúc cây phân cấp để phục vụ việc truy xuất thông tin thông qua các mô hình ngôn ngữ kết hợp với chiến lược trích xuất và tóm tắt. Cấu trúc này cho phép RAPTOR lưu trữ và tổng hợp thông tin ở nhiều cấp độ khác nhau, từ các chủ đề tổng quát đến chi tiết cụ thể. Điều này đã giúp RAPTOR đạt được hiệu suất vượt trội so với các phương pháp truyền thống như BM25 và DPR trong các bài kiểm tra đánh giá [raptor_c019].

Bằng chứng:
- RAPTOR sử dụng tóm tắt văn bản để tăng cường việc truy xuất bối cảnh từ các tài liệu dài [raptor_c004].
- Cấu trúc cây của RAPTOR cho phép nắm bắt dải thông tin rộng hơn so với các mô hình chỉ sử dụng nút gốc [raptor_c019].
- RAPTOR đã đạt kết quả tốt nhất mới trong một số bài kiểm tra QA dựa trên các bộ dữ liệu như QASPER và QuALITY [raptor_c004].

#### ❖ GraphRAG Global
*Ragas Metrics: Faithfulness=0.80 | Answer Relevance=0.52 | Context Precision=0.50 | Context Recall=0.00*

RAPTOR xây dựng cấu trúc cây phân cấp qua các phương pháp sau:

1. **Phân đoạn văn bản**: Văn bản được chia thành các khối nhỏ và sau đó được nhúng bằng SBERT để tạo ra các đại diện ngữ nghĩa, giúp tổ chức thông tin theo chiều sâu ngữ nghĩa [community_187_map_report].

2. **Tóm tắt văn bản**: Sử dụng tóm tắt văn bản để gia tăng khả năng truy xuất thông tin. Cấu trúc cây này hỗ trợ việc phân loại các tài liệu dài, cải thiện hiệu suất trong các tác vụ hỏi đáp [community_186_map_report].

3. **Collapsed tree và tree traversal**: Các phương pháp này cho phép tổ chức và truy xuất thông tin hiệu quả hơn, hỗ trợ trong việc áp dụng các mô hình thích ứng [community_003_map_report].

Bằng chứng:
- RAPTOR sử dụng SBERT để xây dựng đại diện ngữ nghĩa từ văn bản phân đoạn [community_187_map_report].
- Tóm tắt văn bản giúp nâng cao khả năng truy xuất thông tin trong RAPTOR [community_186_map_report].
- Các phương pháp collapsed tree và tree traversal cải thiện quá trình truy xuất [community_003_map_report].

#### ❖ GraphRAG Hybrid
*Ragas Metrics: Faithfulness=0.82 | Answer Relevance=0.47 | Context Precision=0.25 | Context Recall=1.00*

RAPTOR xây dựng cấu trúc cây phân cấp để phục vụ cho retrieval thông qua việc sử dụng kỹ thuật tóm tắt văn bản, cho phép tăng cường ngữ cảnh ở nhiều quy mô khác nhau. Điều này giúp mô hình hiểu và xử lý các tài liệu dài một cách hiệu quả hơn, từ đó cải thiện khả năng trả lời câu hỏi [raptor_c004].

Cấu trúc cây trong RAPTOR cho phép khai thác thông tin từ nhiều lớp trung gian khác nhau, giúp lấy được cả các chủ đề tổng quát lẫn những chi tiết cụ thể. So với các mô hình khác, RAPTOR đạt hiệu suất cao hơn trong nhiều bộ dữ liệu câu hỏi-đáp [raptor_c019].

Bằng chứng:
- RAPTOR sử dụng tóm tắt văn bản để tăng cường ngữ cảnh cho retrieval ở nhiều quy mô khác nhau [raptor_c004].
- Cấu trúc cây giúp RAPTOR đạt hiệu suất tốt hơn trong việc xử lý các tài liệu dài [raptor_c019].
- RAPTOR vượt trội hơn các mô hình khác như BM25 và DPR trong các thí nghiệm kiểm tra [raptor_c018].

#### ❖ Naive Dense
*Ragas Metrics: Faithfulness=1.00 | Answer Relevance=0.54 | Context Precision=1.00 | Context Recall=1.00*

RAPTOR xây dựng cấu trúc cây phân cấp thông qua quy trình phân đoạn và nhóm các đoạn văn trong cơ sở dữ liệu tìm kiếm. Đầu tiên, nó phân tách cơ sở dữ liệu thành các đoạn văn ngắn, dài 100 từ, đảm bảo tính nhất quán ngữ nghĩa. Sau đó, các đoạn này được nhúng bằng mô hình SBERT để tạo thành các nút lá của cây. Tiếp theo, RAPTOR sử dụng thuật toán phân cụm để nhóm các đoạn văn tương tự và tóm tắt chúng bằng một mô hình Ngôn ngữ, tạo ra một cấu trúc cây đa tầng từ dưới lên. Cấu trúc này cho phép truy vấn thông tin ở các mức độ khác nhau, từ chi tiết đến khái quát, giúp nâng cao hiệu quả trong việc tìm kiếm thông tin cho các câu hỏi phức tạp [raptor_c008][raptor_c021].

Bằng chứng:
- RAPTOR xây dựng cây phân cấp bằng cách nhóm và tóm tắt các đoạn văn [raptor_c008].
- Cấu trúc cây cho phép truy xuất thông tin hiệu quả hơn trong quá trình truy vấn [raptor_c021].
- Phương pháp này giúp cải thiện khả năng trả lời cho các câu hỏi cần nhiều bậc lý luận [raptor_c001].

#### ❖ Naive TF-IDF
*Ragas Metrics: Faithfulness=0.67 | Answer Relevance=0.00 | Context Precision=0.20 | Context Recall=1.00*

Thông tin về cách xây dựng cấu trúc cây phân cấp của RAPTOR (Retrieval-Augmented Transformer) không được cung cấp trong các đoạn văn đã truy xuất. Hệ thống NaiveRAG và các mô hình liên quan chủ yếu tập trung vào cơ chế của các phương pháp như RAG-Sequence và RAG-Token, nhưng không đề cập đến chi tiết về cấu trúc cây phân cấp trong RAPTOR.

Do đó, bằng chứng hiện có không đủ để giải thích cụ thể về cách RAPTOR xây dựng cấu trúc cây phân cấp để phục vụ cho retrieval.

### Bằng chứng
- Không có thông tin về cây phân cấp trong RAPTOR.
- Mô hình NaiveRAG chỉ đề cập đến RAG-Sequence và RAG-Token mà không cụ thể về RAPTOR.

---
### Câu hỏi 5: Ragas đánh giá chất lượng hệ thống RAG dựa trên những khía cạnh chính nào?
**Câu trả lời mẫu (Ground Truth):**
> Ragas đánh giá RAG dựa trên hai thành phần chính: Generation (đánh giá qua Faithfulness và Answer Relevance) và Retrieval (đánh giá qua Context Recall và Context Precision). Nó sử dụng LLM làm giám khảo (LLM-as-a-judge) để tự động chấm điểm các khía cạnh này mà không cần nhiều nhãn thủ công.

#### ❖ LightRAG Dual
*Ragas Metrics: Faithfulness=1.00 | Answer Relevance=0.66 | Context Precision=1.00 | Context Recall=0.50*

Ragas đánh giá chất lượng hệ thống RAG dựa trên ba khía cạnh chính:

1. **Faithfulness (Độ chính xác)**: Đánh giá xem câu trả lời có được kết nối đúng với ngữ cảnh đã được truy hồi hay không.
2. **Answer Relevance (Tính liên quan của câu trả lời)**: Kiểm tra mức độ câu trả lời phù hợp và trực tiếp đáp ứng câu hỏi.
3. **Context Relevance (Tính liên quan của ngữ cảnh)**: Đánh giá mức độ phù hợp của ngữ cảnh đã được truy hồi với câu hỏi.

Ragas cũng đã phát triển một bộ dữ liệu gọi là WikiEval để hỗ trợ đánh giá các khía cạnh này, cho thấy rằng dự đoán của Ragas có sự tương đồng cao với sự đánh giá của con người, đặc biệt là ở khía cạnh faithfulness và answer relevance [ragas_c021][ragas_c020].

### Bằng chứng
- Ragas đánh giá dựa trên độ chính xác, tính liên quan của câu trả lời và tính liên quan của ngữ cảnh [ragas_c021].
- Ragas sử dụng bộ dữ liệu WikiEval để xác minh các khía cạnh đánh giá [ragas_c021].
- Dự đoán của Ragas gần gũi với sự đánh giá của con người, đặc biệt cho phần faithfulness [ragas_c020].

#### ❖ GraphRAG Local
*Ragas Metrics: Faithfulness=0.38 | Answer Relevance=0.00 | Context Precision=0.80 | Context Recall=0.50*

Chưa có thông tin cụ thể về các khía cạnh mà Ragas dùng để đánh giá chất lượng hệ thống RAG. Các đoạn trích được tìm thấy không đề cập đến quy trình đánh giá của Ragas mà chỉ tập trung vào các kỹ thuật và mô hình khác nhau trong hệ thống RAG, chẳng hạn như CRAG, Self-RAG, và SAIL, nhưng không đưa ra các tiêu chí cụ thể để đánh giá chất lượng.

Bằng chứng:
- Các đoạn trích nêu rõ một số mô hình RAG như CRAG và Self-RAG nhưng không cung cấp tiêu chí đánh giá chất lượng hệ thống [crag_c018].
- Có nhắc đến các thách thức kỹ thuật trong việc cải thiện hiệu suất truy xuất và tính bảo mật dữ liệu nhưng không cụ thể về đánh giá chất lượng [gao_survey_rag_c045].

#### ❖ GraphRAG Global
*Ragas Metrics: Faithfulness=0.91 | Answer Relevance=0.59 | Context Precision=0.00 | Context Recall=0.00*

Ragas đánh giá chất lượng hệ thống RAG dựa trên hai khía cạnh chính:

1. **Chất lượng truy xuất (retrieval quality)**
2. **Chất lượng sinh (generation quality)**

Ngoài ra, các chỉ số đánh giá cụ thể bao gồm EM, F1, Accuracy, BLEU, ROUGE, Hit Rate, MRR và NDCG [community_114_map_report][community_116_map_report][community_115_map_report].

### Bằng chứng
- RAG đánh giá dựa trên hai khía cạnh: chất lượng truy xuất và chất lượng sinh.
- Các chỉ số đánh giá gồm EM, F1, Accuracy, BLEU, ROUGE, Hit Rate, MRR, NDCG.

#### ❖ GraphRAG Hybrid
*Ragas Metrics: Faithfulness=0.85 | Answer Relevance=0.66 | Context Precision=0.59 | Context Recall=0.50*

Ragas đánh giá chất lượng hệ thống RAG dựa trên các khía cạnh chính như:

1. **Hiệu quả truy xuất**: Cần cải thiện khả năng truy xuất thông tin từ các cơ sở dữ liệu lớn để đảm bảo độ chính xác và khả năng thu hồi tài liệu.
2. **An ninh dữ liệu**: Đảm bảo không có tiết lộ không mong muốn về thông tin nguồn tài liệu hoặc siêu dữ liệu.
3. **Đánh giá hệ thống**: Các phương pháp đánh giá hiện tại phủ 26 nhiệm vụ và gần 50 bộ dữ liệu, với mục tiêu và chỉ số đánh giá cụ thể được xây dựng [gao_survey_rag_c004].

Bằng chứng:
- Nâng cao hiệu quả truy xuất và cải thiện khả năng thu hồi tài liệu là thách thức kỹ thuật quan trọng [gao_survey_rag_c045].
- Các phương pháp đánh giá hiện tại bao gồm nhiều nhiệm vụ và bộ dữ liệu khác nhau [gao_survey_rag_c004].

#### ❖ Naive Dense
*Ragas Metrics: Faithfulness=1.00 | Answer Relevance=0.62 | Context Precision=0.80 | Context Recall=1.00*

Ragas đánh giá chất lượng hệ thống RAG dựa trên ba tiêu chí chính và bốn khả năng cần thiết. Ba tiêu chí chất lượng bao gồm:

1. **Sự liên quan của ngữ cảnh**: Đánh giá tính chính xác và cụ thể của ngữ cảnh được truy vấn.
2. **Độ trung thành của câu trả lời**: Đảm bảo rằng các câu trả lời được hình thành vẫn giữ nguyên tính đúng đắn so với ngữ cảnh đã truy xuất.
3. **Sự liên quan của câu trả lời**: Yêu cầu câu trả lời phải trực tiếp phù hợp với câu hỏi được đưa ra.

Bốn khả năng cần thiết là:

1. **Khả năng chống nhiễu**: Đánh giá khả năng quản lý các tài liệu nhiễu liên quan đến câu hỏi.
2. **Từ chối tiêu cực**: Đánh giá khả năng của mô hình trong việc từ chối trả lời khi tài liệu không chứa thông tin cần thiết.
3. **Tích hợp thông tin**: Đánh giá khả năng tổng hợp thông tin từ nhiều tài liệu khác nhau.
4. **Khả năng chống đối chứng**: Đánh giá khả năng nhận biết và bỏ qua những thông tin sai lệch.

Các tiêu chí và khả năng này rất quan trọng trong việc xác định hiệu suất của mô hình RAG trong các tình huống khác nhau và ảnh hưởng đến điểm chất lượng tổng thể

#### ❖ Naive TF-IDF
*Ragas Metrics: Faithfulness=0.00 | Answer Relevance=0.00 | Context Precision=0.20 | Context Recall=1.00*

Thông tin truy xuất hiện tại không cung cấp đủ số liệu và phương pháp để đánh giá chất lượng hệ thống RAG. Trong bối cảnh đã trích dẫn, không có phương pháp cụ thể nào được đề cập liên quan đến việc đánh giá RAG. Điều này làm cho các khía cạnh chính để đánh giá khó xác định.

### Bằng chứng
- Không có phương pháp cụ thể nào được đề cập về việc đánh giá chất lượng hệ thống RAG trong các đoạn đã trích [raptor_c010], [graph_rag_c016], [crag_c008].

---
