# Code Trace: Luồng xử lý thực tế của 11 RAG modes

Tài liệu này mô tả **chính xác** code chạy qua đâu khi user hỏi một câu hỏi.
Đọc xong bạn sẽ biết: mỗi mode khác nhau ở bước nào, file nào, hàm nào.

---

## Luồng chung (mọi mode đều đi qua)

```
User nhập câu hỏi
    │
    ▼
app.py:_submit() hoặc _submit_compare()
    │
    ├─► _run_retrieval(query, mode_label, top_k)   ← dispatch theo mode
    │       │
    │       ▼  (11 nhánh khác nhau — xem bên dưới)
    │       ... retrieval logic ...
    │       │
    │       ▼  Trả về: {retrieved_chunks, context, trace, ...}
    │
    ├─► _attach_answer(query, result, enabled)
    │       │
    │       ▼  src/common/llm_service.py:generate_openai_answer()
    │           │
    │           ├── build_answer_prompt(query, chunks, assessment)
    │           ├── create_with_fallback(client, input=prompt, ...)
    │           │       ├── Thử model chính (ts/gpt-5.4-mini)
    │           │       ├── Fail → thử dd/glm-5.2
    │           │       └── Fail → thử op/deepseek/deepseek-v4-pro
    │           └── Trả về: {available, answer, model, error}
    │
    ▼
UI hiển thị: Answer tab + Evidence tab + Diagnostics + Trace
```

---

## 1. Naive Dense

**File:** `src/embedding/embedding_model.py` → `run_naive_dense_query()`

```
Query "vượt đèn đỏ bị phạt bao nhiêu?"
    │
    ▼ encode_texts([query])           ← Ollama qwen3-embedding:4b, ra vector 2560-dim
    │
    ▼ cosine_similarity(query_vec, embeddings.npy)  ← so 1 vector vs 1027 chunks
    │
    ▼ argsort → top_k chunks có cosine cao nhất
    │
    ▼ Trả về chunks + scores
```

**Ưu điểm:** nhanh (~1s), đơn giản.
**Nhược điểm:** không bắc cầu thuật ngữ ("vượt đèn đỏ" ≠ "đèn tín hiệu").

---

## 2. Dense + Rerank

**File:** `src/retrieval/dense_variants.py` → `retrieve_dense_rerank()`

```
Query
    │
    ▼ run_naive_dense_query(top_k=30)     ← lấy 30 candidate (rộng)
    │
    ▼ rerank_chunks(query, candidates, top_k=15)
    │       │
    │       ▼ CrossEncoder("BAAI/bge-reranker-v2-m3", device=CPU)
    │       ▼ predict([(query, chunk_text) × 30])
    │       ▼ sort theo rerank_score giảm dần → top_k
    │
    ▼ Trả về chunks đã rerank
```

**Ưu điểm:** cross-encoder hiểu ngữ nghĩa sâu hơn cosine.
**Nhược điểm:** chậm hơn (~100s do CPU); vẫn bị term-gap.

---

## 3. Dense + QueryOpt

**File:** `src/retrieval/dense_variants.py` → `retrieve_dense_qopt()`

```
Query "vượt đèn đỏ bị phạt bao nhiêu?"
    │
    ▼ rewrite_query(query)            ← LLM viết lại sang thuật ngữ luật
    │     Prompt: "Viết lại câu hỏi thành truy vấn giàu từ khóa pháp lý..."
    │     → "không chấp hành hiệu lệnh đèn tín hiệu giao thông mức phạt tiền"
    │
    ▼ run_naive_dense_query(rewritten_query, top_k=15)
    │
    ▼ Trả về (query gốc hiển thị, chunks từ rewritten)
```

**Ưu điểm:** bắc cầu thuật ngữ (đèn đỏ → đèn tín hiệu).
**Nhược điểm:** tốn 1 LLM call; rewrite có thể drift khỏi ý định gốc.

---

## 4. Dense + Rerank + QueryOpt

**File:** `src/retrieval/dense_variants.py` → `retrieve_dense_rerank_qopt()`

```
Query
    │
    ▼ rewrite_query(query)              ← LLM rewrite
    │
    ▼ run_naive_dense_query(rewritten, top_k=30)  ← dense rộng
    │
    ▼ rerank_chunks(QUERY GỐC, candidates, top_k=15)  ← rerank bằng câu GỐC
    │                                                     (precision theo ý định thật)
    ▼ Trả về
```

**Thiết kế:** Rewrite mở rộng recall, rerank thu hẹp theo ý gốc.

---

## 5. Naive TF-IDF

**File:** `src/naive_rag/pipeline.py` → `run_naive_query()`

```
Query
    │
    ▼ build_tfidf_matrix(all_chunk_texts)  ← TfidfVectorizer, cache tại memory
    │
    ▼ score_query(vectorizer, matrix, query) ← cosine trên sparse vectors
    │
    ▼ top_k theo score
```

**Ưu điểm:** cực nhanh (<1s), không cần GPU/model.
**Nhược điểm:** lexical match thuần — miss đồng nghĩa hoàn toàn.

---

## 6. GraphRAG Paper (local + global)

**File:** `src/retrieval/artifact_retriever.py` → `retrieve_graphrag_paper()`

```
Query
    │
    ▼ Xác định mode: local / global / hybrid (default hybrid)
    │
    ├── LOCAL PATH:
    │   ▼ encode_texts([query]) → query vector
    │   ▼ cosine_similarity vs entity embeddings (entity_index.json)
    │   ▼ Top entity → lấy chunk_ids từ entity → candidate pool
    │   ▼ Score = entity_match × weight + dense_cosine × weight
    │   ▼ Sort → top_k
    │
    ├── GLOBAL PATH (map-reduce):
    │   ▼ Lấy community_summary_store.json (level 1, ~397 cụm Leiden)
    │   ▼ Batch 50 summaries/call → LLM chấm relevance (0-10)
    │   ▼ Top community → lấy representative chunks
    │   ▼ Trả chunks từ top communities
    │
    └── HYBRID: chạy cả local + global, merge, dedup, sort
```

**Ưu điểm (global):** trả lời câu tổng quát ("so sánh các loại phạt").
**Nhược điểm:** chậm (global cần nhiều LLM call); local bị pool hẹp.

---

## 7. GraphRAG Optimized

**File:** `src/retrieval/artifact_retriever.py` → `retrieve_graphrag_opt()`

```
Query
    │
    ▼ Dense cosine top-N (backbone — giống Naive Dense)
    │
    ▼ Entity matching (cosine vs entity embeddings)
    │
    ▼ Community scoring (cosine vs community embeddings)
    │
    ▼ Hybrid score = dense × 1.5 + graph × 0.4
    │   (dense dominant, graph chỉ boost)
    │
    ▼ Sort → top_k
```

**Khác Paper:** Opt dùng dense làm backbone + pre-computed community embeddings
(không map-reduce runtime). Nhanh hơn nhiều, nhưng global reasoning yếu hơn.

---

## 8. LightRAG Paper

**File:** `src/retrieval/lightrag_dual_retriever.py` → `retrieve_lightrag_paper()`

```
Query "vượt đèn đỏ bị phạt?"
    │
    ▼ _extract_keywords_with_llm(query)
    │     LLM trích: local=["đèn đỏ"], global=["mức phạt","vi phạm giao thông"]
    │
    ▼ _match_entities_vector(local_keywords)
    │     encode "đèn đỏ" → cosine vs lightrag_entity_embeddings.npy (5442 entities)
    │     → matched entities (threshold > 0.55)
    │
    ▼ _match_relations_vector(global_keywords)
    │     encode "mức phạt" → cosine vs lightrag_relation_embeddings.npy
    │     → matched relations
    │
    ▼ _expand_1_hop_neighborhood(entities, relations)
    │     Duyệt graph: mỗi entity → lấy relation liền kề + entity kế
    │
    ▼ Build context: entity profiles + relation profiles + evidence chunks
    │     Evidence chunks được RANK theo cosine chunk↔query (kg_chunk_pick_method=VECTOR)
    │
    ▼ Paper mode: ưu tiên raw chunks lên trước profiles → top_k
    │
    ▼ KHÔNG có dense backbone (Paper thuần theo bài báo)
```

**Ưu điểm:** bắc cầu qua graph (đèn đỏ → entity "đèn tín hiệu" nếu entity tồn tại).
**Nhược điểm:** keyword extraction bất ổn; pool phủ ~2% corpus → miss nhiều.

---

## 9. LightRAG Optimized

**File:** `src/retrieval/lightrag_dual_retriever.py` → `retrieve_lightrag_opt()`

```
(Giống LightRAG Paper ở trên, THÊM 2 điểm khác:)

    ▼ Entity/relation scores × 0.4 (downweight profile, ưu tiên evidence)
    │
    ▼ Dense backbone (dòng 849-878):
    │     run_naive_dense_query(query, top_k=top_k*2)
    │     Thêm dense chunks vào pool (score = cosine thuần)
    │     → Đảm bảo KHÔNG thua Naive Dense (luôn có dense fallback)
    │
    ▼ Quota: 60% raw chunks + 40% profiles → top_k
    │
    ▼ _select_diverse_chunks() nếu broad query
```

**Khác Paper:** Opt thêm dense backbone nên KHÔNG bao giờ miss hoàn toàn.
Đổi lại, kết quả gần Naive Dense hơn (graph chỉ boost, không thay thế).

---

## 10. RAPTOR Collapsed Tree

**File:** `src/raptor/retriever.py` → `retrieve_raptor()`

```
Query
    │
    ▼ encode_texts([query]) → query vector
    │
    ▼ Load raptor_embeddings.npy (1176 nodes: 1027 leaf + 149 summary)
    │
    ▼ cosine_similarity(query_vec, ALL node embeddings)
    │     Tìm trên TẤT CẢ levels (leaf + summary)
    │
    ▼ top_k nodes (bất kể level)
    │
    ▼ Map node → text (leaf = chunk text, summary = LLM-generated summary)
```

**Ưu điểm:** câu tổng quát có thể match summary node (khái quát hơn chunk thô).
**Nhược điểm:** summary nodes nếu LLM tóm kém thì mất thông tin chi tiết.

---

## 11. RAPTOR Tree Traversal

**File:** `src/raptor/retriever.py` → `retrieve_raptor_traversal()`

```
Query
    │
    ▼ Bắt đầu từ root nodes (level cao nhất)
    │
    ▼ LOOP: ở mỗi level, chọn node có cosine cao nhất
    │     │
    │     ▼ Đi xuống children của node đó
    │     │
    │     ▼ Tiếp tục cho đến leaf level
    │
    ▼ Leaf bonus: leaf nodes được ưu tiên score
    │
    ▼ Trả top_k (mix leaf + summary nodes dọc đường đi)
```

**Ưu điểm:** traversal "zoom in" từ chủ đề rộng → chi tiết.
**Nhược điểm:** greedy — nếu chọn sai nhánh ở level cao thì miss hết.

---

## So sánh tốc độ (trung bình trên 5 câu fanout)

| Mode | Retrieval (s) | Ghi chú |
|---|---|---|
| Naive TF-IDF | 0.3 | Nhanh nhất |
| Naive Dense | 0.9 | Chỉ cosine |
| RAPTOR Collapsed/Traversal | 1-2 | Cosine trên tree |
| GraphRAG Opt | 17 | Dense + entity + community |
| Dense + QueryOpt | 23 | 1 LLM call + dense |
| LightRAG Paper | 50 | LLM keyword + entity/relation match |
| LightRAG Opt | 58 | Như Paper + dense backbone |
| Dense + Rerank | 112 | Cross-encoder 30 pairs CPU |
| GraphRAG Paper | 322 | Map-reduce global cần batch LLM |

---

## Luồng đánh giá (eval)

```
scripts/evaluate_ragas.py --dataset config/eval_legal_12q.json
    │
    ▼ Load dataset (question + ground_truth + type)
    │
    ▼ Với mỗi mode × mỗi câu:
    │     ├── _run_retrieval(query, mode) → chunks
    │     ├── generate_answer(query, chunks) → answer
    │     ├── RAGAS evaluate(faithfulness, relevancy, precision, recall)
    │     ├── judge_answer_quality(question, answer, ground_truth)
    │     │       → {answer_correctness, completeness} (model: ah/sonnet-4-6)
    │     └── _compute_chunk_utilization(chunks, answer)
    │
    ▼ Tổng hợp: bảng 2 trục (Generation health + Retrieval health)
    ▼ Radar chart + use-case recommendations
    ▼ Output: storage/reports/ragas_*.json + .md
```

---

## Config ảnh hưởng gì

| Config key | Ảnh hưởng tới |
|---|---|
| `models[0]` | Generator + build pipeline (metadata, community summary, RAPTOR, LightRAG) |
| `fallback_models` | Chuỗi model dự phòng khi model chính fail |
| `batch_sizes.vilao` | Số chunk/batch gửi LLM (metadata enrichment) |
| `gleaning_rounds` | Số vòng LLM bổ sung entity/relation bị sót |
| `max_output_tokens` | Token tối đa cho mỗi LLM response |
| `.env EMBEDDING_BACKEND` | Chọn engine embedding (ollama/openai/sentence-transformers) |
| `.env RAG_QUERY_EXPANSION` | Bật/tắt query expansion cho retrieval |
| `.env LIGHTRAG_LLM_KEYWORD` | Bật/tắt LLM keyword extraction (LightRAG) |
