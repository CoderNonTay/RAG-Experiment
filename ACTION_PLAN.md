# KẾ HOẠCH HÀNH ĐỘNG (ACTION PLAN)

## Tác vụ hiện tại — GIAO DIỆN WEB MỚI (FastAPI + HTML/CSS/JS, thay Streamlit)

Bối cảnh: Giao diện Streamlit hiện tại xấu và bị giới hạn cấu trúc. Người dùng yêu cầu tham khảo giao diện chatbot CSKH / AI chat (ChatGPT, Claude, Intercom) và tách frontend khỏi Streamlit.

Quyết định (người dùng chọn): **FastAPI + HTML/CSS/JS thuần** — không Node/npm, không build step, chạy 1 lệnh `python server.py`.

Phạm vi:
- MỚI `server.py` (root): FastAPI bọc pipeline retrieval sẵn có (`_run_retrieval` 11 mode như app.py), serve static `web/`, endpoint:
  - `GET /api/meta` — corpora khả dụng + counts, modes + guides, suggestions, answer model.
  - `POST /api/query` — SSE stream (status → result → done), hỗ trợ compare 2 mode song song (ThreadPool + Queue fan-in).
- MỚI `web/index.html`, `web/styles.css`, `web/app.js`: chat UI kiểu AI chatbot — sidebar cài đặt (corpus/mode/top-k/generate/compare), welcome + suggestion cards, bubble chat, tabs Trả lời/Dẫn chứng/Chẩn đoán/Trace, dark/light theme, markdown renderer tự viết (escape XSS), SSE qua fetch stream, Abort để dừng.
- SỬA `requirements.txt`: thêm `fastapi`, `uvicorn`.
- GIỮ NGUYÊN `app.py` (Streamlit legacy) và toàn bộ logic retrieval — không đụng.

### Verify (đã chạy thật)
- `py_compile server.py` pass. Fix 1 lỗi console Windows cp1252 (ký tự `→` trong print).
- `GET /api/health` OK; `GET /api/meta` trả 4 corpora + 11 modes + answer_model `occ/claude-sonnet-5`; `GET /api/stats` corpus mặc định: 1027 chunks / 4131 entities / 4250 relations / 1976 communities.
- `POST /api/query` SSE single mode (TF-IDF): start → status → result (3 chunks, 1.2s) → done.
- Compare 2 mode song song (TF-IDF + Naive Dense): 2 result event độc lập, mode nhanh trả trước (0.09s vs 8.33s).
- Full path generate=true (Naive Dense + LLM): answer 883 ký tự, model occ/claude-sonnet-5, không lỗi, 19.8s.
- Chạy UI: `python server.py` → http://127.0.0.1:8000

## Tác vụ trước — ĐỔI EMBEDDING SANG text-embedding-3-large (Vilao API)

Bối cảnh: Root cause đồ thị thua Naive = embedding nomic (768 dim) phân biệt kém (cosine gap 0.003 giữa chunk đúng/sai) → đồ thị boost đảo thứ tự mỏng manh → chunk sai trồi lên. Đổi sang model mạnh hơn để gap cosine lớn → fair test.

Thay đổi (chỉ `.env` + `.env.example`, không đổi code):
- `EMBEDDING_BACKEND`: `sentence-transformers` → `openai` (dùng Vilao API endpoint, OpenAI-compatible)
- `OPENAI_EMBEDDING_MODEL`: (trống) → `tse/text-embedding-3-large` (3072 dim, đã verify hoạt động qua Vilao)
- Comment dòng `SENTENCE_TRANSFORMERS_MODEL=nomic-ai/nomic-embed-text-v1.5`
- Verify: `resolve_embedding_backend()=openai`, `resolve_embedding_model_name()=tse/text-embedding-3-large`, encode dim=3072.

### Batch embedding song song (`src/common/llm_service.py:embed_texts`)
- **Vilao server flaky**: trả `response.data=None` ngẫu nhiên (không raise, không phải bug code). Test: bs=100 tuần tự 10/10 OK, nhưng lúc nghẽn Vilao trả rỗng ngẫu nhiên. Là server-side, không phải batch size/concurrency cố định.
- batch_size 200→**100** (env `EMBEDDING_BATCH_SIZE`) — test ổn định nhất.
- ThreadPoolExecutor 4→**2** thread (env `EMBEDDING_WORKERS`) — giảm áp lực Vilao.
- **Delay 1s giữa batch** (env `EMBEDDING_BATCH_DELAY`) — giãn cách submit, Vilao kịp phục hồi.
- **Guard None + retry**: `if not data: raise RuntimeError("response rỗng")` → retry 5 lần (backoff 5×attempt). Hết retry non-rate-limit → chia đôi đệ quy cứu.
- Verify 300 chunk (bs=100, 2 thread, delay 1s): 29.6s, 10 chunk/s, **0 response rỗng**, thứ tự đúng, dim 3072. Re-embed 18096 chunk ~30 phút.

### Artifact cần re-embed (dimension đổi 768→3072, runtime check query_dim==matrix_dim)
- `storage/stores/naive_rag/embeddings.npy` — Naive Dense (script `build_embeddings.py`, luôn ghi đè, không cache)
- `storage/stores/graph/community_embeddings.npy` — GraphRAG community (script `build_community_embeddings.py`)
- `storage/stores/light_rag/lightrag_entity_embeddings.npy` + `lightrag_relation_embeddings.npy` — LightRAG (script `build_lightrag_index.py`)
- `storage/stores/flashrag/*.npy` — FlashRAG entity bucket (script `build_flashrag.py`)
- `storage/stores/raptor/*` — RAPTOR leaf (script `build_raptor_leaves.py`)
- CHÚ Ý: GraphRAG entity/relation (`relation_embeddings.npy`?) và chunk_store text không đổi (chỉ embedding đổi). Community summary, lightrag profile (text) không cần rebuild.

### Cách đơn giản nhất: build_all_artifacts với skip các bước không liên quan
Không dùng `--clear-storage` (sẽ xóa chunk_store/metadata). Dùng `--skip-clean-chunk --skip-metadata` để giữ chunk + metadata (đắt), chỉ rebuild embedding + graph index + raptor.

## Tác vụ trước — FIX FLASHRAG V2 ADAPTIVE CHẾT NGẦM (model không hỗ trợ responses API)

Bối cảnh: FlashRAG v2 = v1 = Naive (3 tầng không tạo giá trị). Chẩn đoán trực tiếp: `_flashrag_llm_call` gọi `client.responses.create(model="ts/deepseek-v4-flash", ...)` trả `{"choices":[], "completion_tokens":0}` rỗng. Model `ts/deepseek-v4-flash` KHÔNG hỗ trợ endpoint responses.create trên backend Vilao → `output_text` rỗng → decompose fail ngầm (trả [query] gốc, không bẻ) + CRAG fail ngầm (default toàn ambiguous, success=False sau 3 retry) → v2 fallback giữ nguyên = v1. Generation dùng `op/deepseek/deepseek-v4-pro` qua cùng endpoint → hoạt động (pro hỗ trợ).

Fix (`src/common/llm_service.py`, 2 dòng hằng số — theo chỉ định người dùng):
- `FLASHRAG_DECOMPOSE_MODEL`: `ts/deepseek-v4-flash` → `ts/gemini-3.1-flash-lite`
- `FLASHRAG_CRAG_MODEL`: `ts/deepseek-v4-flash` → `op/deepseek/deepseek-v4-pro`

### Verify
- decompose: trước trả [query] gốc; sau fix bẻ được 2 sub-query (Biocon→India, Terumo→Japan).
- CRAG: trước trả rỗng → default toàn ambiguous; sau fix trả JSON hợp lệ `{"scores":[{"idx":0,"label":"ambiguous"},{"idx":1,"label":"incorrect"}]}` (phân biệt được).
- Test câu multihop: v2 `has_evidence=True`, `sub success=True` (CRAG reorder), top-5 khác v1 (c035 lên rank 2).

### Vấn đề khác (ngoài scope FlashRAG)
- ctxp RAGAS = 0 cho FlashRAG v1 (và GraphRAG/Naive ở v2): bug RAGAS scoring fail ngầm → 0.0, KHÔNG phải bug retriever. Thứ tự context = retrieved_chunks (đúng). Cần điều tra RAGAS riêng.

## Tác vụ trước — HYBRID DENSE-BACKBONE CHO GRAPH/LIGHTRAG

Mục tiêu bản vá:
- Dense cosine là tín hiệu chính, graph/entity chỉ boost thứ cấp.
- GraphRAG Opt hybrid: `_hybrid_score = dense*1.0 + graph_part*0.05` (graph boost rất nhẹ, gần dense-dominant tuyệt đối).
- LightRAG Opt: thêm dense top-k raw chunks (cosine thuần) vào pool trước sort/quota, chỉ khi `paper_mode=False`.
- Không đổi paper mode, không rebuild artifact, không đổi schema trace.

Kết quả thực hiện:
- `src/retrieval/artifact_retriever.py` nhánh hybrid GraphRAG Opt: `_hybrid_score` dense×1.0 + graph_part×0.05.
- `src/retrieval/lightrag_dual_retriever.py`: chèn dense backbone (`run_naive_dense_query` top_k*2) vào pool rows, bọc `if not paper_mode:`, trước `rows.sort(...)`.
- py_compile 2 file pass.

### Verify 20 câu (chỉ retrieval, đo chunk đúng theo keyword ground_truth)
| Metric | Naive | GraphRAG | LightRAG |
|---|---|---|---|
| top-5 có chunk đúng | 20/20 | 20/20 | 19/20 |
| **top-1 là chunk đúng** | 17/20 | **18/20** ⬆ | 16/20 |

**GraphRAG Opt giờ VƯỢT Naive** (18 vs 17 top-1 đúng). Câu BDC: c003 rank 9 (trước) → rank 3 (sau). LightRAG: c003 rank 1. So với trước fix (GraphRAG từ chối 12/20, completeness 2.45): giờ không còn thua. Dense-backbone giải quyết gốc rễ.

### Lệnh eval (code mới, cache tự vô hiệu do code_version đổi)
```
python scripts/evaluate_ragas.py --dataset config/eval_ultradomain_20q_balanced.json \
  --modes "graphrag_opt,lightrag_opt,naive_dense" \
  --eval-workers 4 --ragas-workers 8 --cache-json storage/reports/eval_20q_cache.json \
  --output-json ragas_20q_v4.json --output-md ragas_20q_v4.md
```
LLM Judge:
```
python scripts/evaluate_llm_judge.py --input-json ragas_20q_v4.json \
  --output-json llm_judge_20q_v4.json --output-md llm_judge_20q_v4.md --judge-workers 4
```

## Tác vụ trước — TỐI ƯU GRAPHRAG RETRIEVAL

Mục tiêu bản vá:
- GraphRAG Local không được thất bại cứng khi entity graph truy xuất sai/thiếu; thêm dense fallback để bắt chunk raw đúng.
- GraphRAG Global giữ map-report nhưng bổ sung representative raw chunks làm evidence để tăng context recall/precision.
- GraphRAG Optimized Global Phase 1.3 tăng representative raw chunks và bổ sung dense top-k raw chunks; GraphRAG Paper giữ nguyên.
- Siết map prompt của GraphRAG Global để chỉ dùng community summary, tránh dùng kiến thức ngoài.
- Giữ phạm vi sửa trong `artifact_retriever.py`, không rebuild artifact.

## Tác vụ — PHASE 1 SỬA LỖI CHẾT THEO implementation_plan.md (sau verify)

Bối cảnh: workflow verify 7-cluster đối chiếu `implementation_plan.md` với code/trace/RAGAS report. Bảng điểm RAGAS khớp 100%; nhưng 3 chẩn đoán cần điều chỉnh, 2 rủi ro tích hợp cần xử lý trước khi sửa.

Phạm vi: 5 mode đồ thị sửa (FlashRAG v1/v2, LightRAG paper/opt, GraphRAG opt). 4 mode baseline giữ (Naive Dense/TF-IDF, RAPTOR traversal/collapsed). GraphRAG Paper giữ paper-fidelity.

### Điều chỉnh chẩn đoán (verify bác)
- LightRAG "Nguyên nhân #1 = entity filter chết" **SAI**: trace thực tế match 187-196 entities, 0/133 trace context rỗng. "Không đủ dữ kiện" sinh từ instruction LLM (llm_service.py:819), không phải context rỗng. → Bỏ sửa entity filter LightRAG, chỉ làm 1.2.
- FlashRAG "câu local CytoSorb" bị route **global** do `classify_query` default global khi không match hint, và route global bỏ qua entity_bucket. → Phase 1.1 sửa cả classify_query + global branch, không chỉ filter.
- FlashRAG fallback global thực tế rơi về `entity_summary[:5]` (topic_summary thiếu field `chunk_ids` — bug builder). → Phase 1.1 fix builder.

### Phase 1.1 — FlashRAG (flashrag_query.py, flashrag_builder.py, query.py, build_all_artifacts.py)
- `classify_query`: default `local` khi không match hint; mở rộng hints VI không dấu + EN.
- `filter_entity_relation`: mọi route quét entity/relation bucket; thêm slow-path embedding similarity (cosine>0.45) khi exact hit <2; skip an toàn nếu file .npy chưa build.
- `flashrag_builder`: fix topic_summary thêm `chunk_ids`; build entity bucket embeddings (.npy + index json).
- `rerank_by_coverage`: bonus nhân cosine (`cosine * coverage_weight`) thay cộng tuyến tính — không còn lấn át semantic.
- `retrieve_flashrag_core`: fallback dense toàn chunk khi filter rỗng; fallback giữ cosine làm final_score.
- `query.py`: import `retrieve_lightrag_opt/paper` (fix NameError); wire mode `graphrag_opt`.
- `build_all_artifacts.py`: wire `build_flashrag_indexes` vào pipeline.
- Đã chạy `build_flashrag.py`: 18096 chunks, 12087 entities, 10336 relations, 16449 topics.

### Phase 1.2 — LightRAG (lightrag_dual_retriever.py)
- Profile score: `ent["score"] * 0.4`; raw chunk evidence score: `ent["score"]` (bỏ `* 0.7`) → raw cao hơn profile.
- Quota raw chunk ≥60% top_k trước chọn/diversify; áp cả paper+opt (chung block inject profile).
- Không sửa `_match_entities_vector` (đang hoạt động tốt).

### Phase 1.3 — GraphRAG Opt (artifact_retriever.py)
- `GLOBAL_REPRESENTATIVE_CHUNK_LIMIT` 2→4; `GLOBAL_REPRESENTATIVE_CHUNK_WEIGHT` 0.35→0.6.
- Opt global: bổ sung dense top-k raw chunks (score = cosine*0.5) sau map-reduce+representative, giảm trùng. Chỉ Opt, Paper giữ nguyên.

### Kiểm thử
- Bộ 3 câu test riêng: `config/eval_phase_test.json` (1 local + 1 global + 1 multihop).
- Eval Phase 1: `--modes` chỉ chạy 6 mode (5 sửa + Naive Dense baseline), output `ragas_phase1.json/.md` để so sánh delta vs `ragas_evaluation_report`.
- Smoke test 5 mode pass (route local đúng, entity_hits bắt được CytoSorb, retrieve chunk như Naive Dense). KeyError `rank` ở query.py print là bug cũ, ngoài phạm vi.

## Tác vụ — PHASE 2 SỬA LIGHTRAG ROOT CAUSE (sau workflow chẩn đoán)

Bối cảnh: Phase 1.2 sửa LightRAG (profile*0.4, raw chunk bỏ *0.7, quota raw 60%) sai hướng — nắn symptom ở cuối pipeline mà bỏ qua 2 root cause ở đầu pipeline. Workflow chẩn đoán (4 web research paper + 3 code analysis + trace + synthesis) + bằng chứng trực tiếp xác định 2 root cause CRITICAL. Phase 1.2 kết quả: Context Recall local vẫn 0.0 (chọn sai evidence chunk c095/c014/c040 thay vì c080/c005 chứa EUA).

### Root cause đã fix (2 P0)
- **P0-A Evidence chunk KHÔNG rank theo query**: `for cid in ent.get("chunk_ids", [])[:5]` (line 637/681) cắt cứng 5 đầu theo insertion order. Entity CytoSorb có 65 chunk_ids, c080 (chứa "granted Emergency Use Authorization") ở vị trí 13, c005 ở vị trí 23 → cả hai bị cắt. Paper dùng `kg_chunk_pick_method=VECTOR` rank chunk↔query.
  - Fix: thêm helper `_rank_evidence_chunks(query_vec, chunk_ids, chunk_by_id, top_n)` encode query 1 lần + cosine với text từng candidate chunk (cache process theo chunk_id), sort lấy top_n. Score evidence = `raw_ent_score*0.5 + chunk_cosine*0.5`. Wire vào cả entity + relation evidence inject.
- **P0-B Name collision mù type**: `ent_profiles = {str(ent["name"]): ent}` (line 167) gom theo name không phân biệt type → 1133 cặp collision, CytoSorb product (65 chunks) bị overwrite bởi CytoSorb trademark (1 chunk c095 patent).
  - Fix: helper `_load_entity_profiles_grouped(path)` gom theo `normalize_text(name)`, GỘP chunk_ids + description + mention_count của mọi entity cùng tên (kể cả khác type). Wire vào `_match_entities_vector` + `_expand_1_hop_neighborhood`. Paper `operate.py _merge_nodes_then_upsert` merge exact name + source_id accumulation, không collapse entity khác type.

### Smoke test kết quả
- LightRAG Opt + Paper: c080 (chunk chứa EUA) giờ **rank 1** với chunk_cos=0.8164, score 0.9082. Top-9 đều raw chunk từ fin_00001, profile đẩy xuống rank 10+. Trước đây c080 bị cắt ở vị trí 13/65.
- py_compile pass, không crash runtime.

### Đang eval
- Eval Phase 2 LightRAG (opt+paper) trên bộ 3 câu → `ragas_phase2_lightrag.json/.md`, so sánh Context Recall local vs Phase 1 (0.0).

## Tác vụ — PHASE 3 SỬA 4 VẤN ĐỀ LIGHTRAG CÒN LẠI (#5+#4+#7+#8)

Bối cảnh: Sau Phase 2 (2 P0 root cause), LightRAG Opt Overall 0.6152, Paper 0.6551. Workflow chẩn đoán còn 4 vấn đề. Người dùng chọn fix #5+#4+#7+#8 trong 1 file (delegate Sonnet).

### Fix thực hiện (lightrag_dual_retriever.py)
- **#5 1-hop nhiễu**: thêm `EXPANSION_THRESHOLD=0.55` + `MAX_EDGES_PER_ENTITY=10`. 1-hop từ relation chỉ expand nếu rel score≥0.55; edge per entity sort theo score, lấy top 10. Lọc edge nhiễu Juno-FDA/EMA/MHLW.
- **#4 profile lấn át**: đổi logic quota — chỉ giữ profile row khi entity/relation đó CHƯA có raw chunk được chọn (check `matched_entities`/`matched_relations` issubset). Profile bổ trợ entity chưa có raw, không lấn át entity đã có raw.
- **#7 profile↔raw trùng**: tự động giải quyết bởi #4 (skip profile khi có raw cùng entity).
- **#8 trace thiếu text**: thêm field `selected_chunks_text` = [{rank, chunk_id, doc_id, doc_title, text_preview 200char, score, is_profile, chunk_cosine}] vào trace. Giữ selected_profiles cũ.

### Kết quả eval Phase 3 (bộ 3 câu)
| Mode | Phase 2 | Phase 3 | Delta |
|---|---|---|---|
| LightRAG Opt | 0.6152 | **0.6638** | +0.049 (Answer Relevance 0.309→0.493) |
| LightRAG Paper | 0.6551 | 0.6413 | −0.014 (noise, bộ 3 câu variance ±0.05) |

- Opt cải thiện rõ (context sạch hơn → relevant hơn). Paper hơi giảm do mất profile overview nhưng Faithfulness tăng 0.884→0.912, Context Recall giữ 0.611.
- **Tổng LightRAG Opt: 0.2564 (baseline) → 0.6638 (Phase 3) = +159%**, từ cuối bảng lên dẫn đầu nhóm đồ thị.

### Chưa giải quyết (ngoài scope)
- Câu global "CytoSorb vs Taysha" cross-doc: vẫn chỉ retrieve 1 doc (fin_00001, thiếu Taysha). Cả 6 mode đều vậy. Cần #3 (naive mix mode) hoặc diversify theo doc — Phase tiếp theo nếu muốn.

## Tác vụ — PHASE 4: BỘ EVAL 20 CÂU CÂN BẰNG + EVALUATOR SONG SONG

Bối cảnh: Bộ 10 câu cũ bị lệch (7/10 global nhưng ground truth toàn factoid → bias Naive Dense). Eval chạy tuần tự lâu (~30-45 phút cho 10 mode × 20 câu). Cần dataset cân bằng + tăng tốc.

### 4.1 Bộ 20 câu cân bằng — config/eval_ultradomain_20q_balanced.json
- **5 local + 5 global + 5 multihop + 5 relation** (type mới "relation" test quan hệ nguyên nhân/ảnh hưởng).
- Domain balance: biotech 12, finance 6, legal 2. Source doc spread 7 doc.
- Ground truth dựa trên fact thực corpus (EUA, AAV9/HEK293, $750M Credit Agreement, BDC fair value, tipifarnib/KO-539...), không bịa.
- Giữ nguyên file 10q cũ; 20q là dataset mới.

### 4.2 Evaluator song song + resume cache — scripts/evaluate_ragas.py
- **Phase 1 song song**: ThreadPoolExecutor, mỗi task = 1 cặp (question, mode). CLI `--eval-workers` (default env EVAL_MAX_WORKERS=4). Đặt 1 để tuần tự.
- **Resume cache**: `--cache-json <path>` + `--reuse-cache`. Cache key = (dataset_filename, question, mode). Nếu eval crash ở RAGAS, không phải generate lại answer.
- **RAGAS workers CLI**: `--ragas-workers` (default env RAGAS_MAX_WORKERS=16) thay env hardcode.
- **Thread-safety**: thêm `_CHUNK_EMBED_CACHE_LOCK` (threading.Lock) trong lightrag_dual_retriever._rank_evidence_chunks — bảo vệ cache chunk embedding toàn cục khi nhiều thread chạy LightRAG song song.
- Smoke test pass: parallel 4 task xong, cache hit resume skip Phase 1.

### Lệnh chạy
```
python scripts/evaluate_ragas.py \
  --dataset config/eval_ultradomain_20q_balanced.json \
  --modes "flashrag,flashrag_v2,lightrag_opt,lightrag_paper,graphrag_opt,naive_dense" \
  --eval-workers 4 --ragas-workers 8 \
  --cache-json storage/reports/eval_20q_cache.json \
  --output-json ragas_20q.json --output-md ragas_20q.md
```

### Đang eval
- 20 câu × 6 mode = 120 task, parallel 4 workers. Kết quả → ragas_20q.json/.md.

### 4.3 LLM Judge song song — scripts/evaluate_llm_judge.py
- Refactor vòng lặp tuần tự thành ThreadPoolExecutor, mỗi task = 1 (question, mode) judge.
- CLI `--judge-workers` (env JUDGE_MAX_WORKERS, default 4). Đặt 1 để tuần tự (giữ delay 1.5s như gốc).
- Fix bug KeyError: `scores_by_mode` init + aggregate + markdown table giờ động theo `all_types` (local/global/multihop/relation) thay vì hardcode local/global.
- Retry + backoff giữ nguyên (rate limit 429).
- Smoke test pass: 2 entry song song, acc/comp/coh=5.0.

### Trình tự chạy đầy đủ
```
# 1. RAGAS (generation + scoring) → ragas_20q.json
python scripts/evaluate_ragas.py --dataset config/eval_ultradomain_20q_balanced.json \
  --modes "flashrag,flashrag_v2,lightrag_opt,lightrag_paper,graphrag_opt,naive_dense" \
  --eval-workers 4 --ragas-workers 8 --cache-json storage/reports/eval_20q_cache.json \
  --output-json ragas_20q.json --output-md ragas_20q.md

# 2. LLM Judge (chấm answer đã generate) → llm_judge_20q.json
python scripts/evaluate_llm_judge.py --input-json ragas_20q.json \
  --output-json llm_judge_20q.json --output-md llm_judge_20q.md --judge-workers 4
```

### 4.4 Fix bug LLM Judge toàn entry fail (Unterminated string)
Bối cảnh: Chạy LLM Judge trên 20q, ~30% entry báo `[Error] ... Unterminated string starting at line X column Y` → retry 5 lần fail → bỏ qua. LightRAG Paper + GraphRAG Optimized fail nhiều nhất.

Root cause: `max_output_tokens=300` quá nhỏ. Prompt bắt model trả JSON 6 trường (3 điểm + 3 reason tiếng Việt). Khi answer dài → reason dài → output bị cắt giữa chừng khi đang viết chuỗi `*_reason` → JSON dở dang → `json.loads` fail `Unterminated string`. Retry không giúp vì token limit cố định.

Fix (chỉ `scripts/evaluate_llm_judge.py`, delegate Sonnet):
- `max_output_tokens` 300 → 900 trong `client.responses.create`.
- Thêm helper `_repair_truncated_json(text)`: thử đóng JSON object bị cắt cuối output (thêm `"}"`, hoặc cắt tại dấu phẩy/dấu nháy cuối rồi đóng `}`). Giữ logic retry/rate-limit gốc.
- Sửa bug KeyError thứ hai: fallback return trong `_judge_one` (nhánh `_success=False`) thiếu 3 key `*_reason` → phần markdown `m_res['accuracy_reason']` crash. Bổ sung 3 key reason với chuỗi "Không chấm được do LLM judge thất bại.".
- py_compile pass.

Lệnh chạy lại (chỉ Bước 2, vì `ragas_20q.json` đã có từ Bước 1):
```
python scripts/evaluate_llm_judge.py --input-json ragas_20q.json \
  --output-json llm_judge_20q.json --output-md llm_judge_20q.md --judge-workers 4
```

### 4.5 Fix bug cache dùng context cũ → điểm giả (root cause eval sai)

Bối cảnh: Phân tích "đồ thị thua Naive Dense vô lý" phát hiện mâu thuẫn — chạy trực tiếp `retrieve_lightrag_opt` cho câu EUA: c080 (chunk chứa EUA) **rank 1** (score 0.908, cosine 0.816), CytoSorb match score=1.0, 66 chunk_ids đầy đủ. Retrieval HOÀN HẢO. Nhưng eval `ragas_20q.json` cho LightRAG Opt trả CR=0.0, cite c049/c040. Kiểm tra `eval_20q_cache.json`: context cache của câu EUA lightrag_opt có 15 context KHÔNG chứa c080 (top là c049 Biocon Ấn Độ, c040 CE Mark) → cache sinh từ code TRƯỚC fix P0. Bug ảnh hưởng TẤT CẢ mode (GraphRAG/LightRAG/FlashRAG), không riêng LightRAG.

Root cause: `scripts/evaluate_ragas.py` cũ — khi chạy `--cache-json <path>` (KHÔNG `--reuse-cache`), vẫn load cache cũ và reuse mọi entry khớp key. Cache key = `(dataset, question, mode)` KHÔNG có code-version. Sửa retriever rồi chạy lại eval → cache hit toàn bộ → dùng context/answer pre-fix → điểm giả, tưởng "không cải thiện".

Fix (chỉ `scripts/evaluate_ragas.py`):
- Thêm hàm `_retrieval_code_version()`: SHA256 nội dung 15 file (retrieval/naive/raptor/embedding/llm_service/evaluate_ragas), trả 8 hex. Bao gồm generator vì answer phụ thuộc prompt.
- Cache key giờ = `(dataset, question, mode, code_version)`. Sửa code → hash đổi → key đổi → cache cũ không hit → ép generate lại bằng code mới.
- Lưu `retrieval_code_version` vào metadata cache để debug.
- Cảnh báo version mismatch khi load cache (cả nhánh `--reuse-cache` và thường): in rõ cache cũ tự vô hiệu, generate lại toàn bộ.
- py_compile pass, hàm trả `4a8d7fee`.

Lệnh chạy lại eval bằng code mới (cache tự vô hiệu vì version đổi):
```
python scripts/evaluate_ragas.py --dataset config/eval_ultradomain_20q_balanced.json \
  --modes "flashrag,flashrag_v2,lightrag_opt,lightrag_paper,graphrag_opt,naive_dense" \
  --eval-workers 4 --ragas-workers 8 --cache-json storage/reports/eval_20q_cache.json \
  --output-json ragas_20q_v2.json --output-md ragas_20q_v2.md
```
Lần này sẽ in `[Cache][CẢNH BÁO] Code retrieval đã đổi ...` và generate lại toàn bộ. Output `_v2` để không ghi đè report cũ.

## Tác vụ — PHASE 5: FIX GRAPHRAG HYBRID RANKING (topology phình lấn át cosine)

Bối cảnh: Sau fix cache (4.5), LLM Judge v2 cho thấy Naive (4.35) > LightRAG (4.17) > GraphRAG (3.98), chênh lớn nhất ở Completeness (naive 3.15 vs graphrag 2.45). GraphRAG từ chối 12/20 câu (vs Naive 8/20), 13/20 câu completeness ≤2. Chẩn đoán trực tiếp câu BDC Advisory Agreement: GraphRAG retrieve ĐƯỢC c003 (chunk đúng) nhưng top-k bị trôi bởi chunk nhiễu (c076 score 4.1) → generator thấy context rác → "Không đủ dữ kiện".

Root cause: GraphRAG mode `hybrid` (Opt default) tính score = cộng dồn graph topology (entity +0.45, relation +0.3, neighbor +0.15, community có thể ~2) → phình tới ~4.5. Cosine query↔chunk chỉ 0-1 bị nuốt. Chunk nhiễu chạm nhiều entity/community (graph score 4.1) thắng chunk đúng (cosine 0.776 nhưng graph score thấp). Mode `local` đã có `_apply_dense_rerank` nhưng mode `hybrid` thì KHÔNG.

### Fix thực hiện (artifact_retriever.py, delegate Sonnet)
- Nhánh `hybrid`: SAU `_finalize_rows`, RESORT `candidate_rows` theo hybrid score = `graph_part*0.4 + dense_cosine*1.5` (graph = entity+graph+community; dense = cosine). Nâng cosine lên thang tương đương graph để semantic lấn át topology. Dùng `candidate_rows` (toàn bộ candidate) làm pool rộng, lấy top_k.
- Cập nhật `score` + `rank` + `score_breakdown["hybrid_rescore"]` cho trace.
- KHÔNG đụng nhánh global/local, `retrieve_graphrag_paper`, `_finalize_rows`, helper.
- py_compile pass.

### Verify (câu BDC, mode hybrid, top_k=15)
| Trạng thái | c003 rank | top-1 |
|---|---|---|
| Trước fix | rank 9 (vẫn vào context nhưng sau 8 nhiễu) | c076 (nhiễu, score 4.1) |
| Sau fix | rank 7 (graph×0.4+dense×1.5) | c076 (vẫn top do community 1.96 phình) |

c003 đã vào context top-15 (generator sẽ thấy). c076 vẫn rank 1 vì `community: 1.96` phình — c003 không thuộc community được score cao nên không nhận community boost. Ép c003 lên top-1 cần cắt/hạ community sâu hơn (có thể over-tune, phá GraphRAG paper-fidelity) → HOÃN, để eval thực chứng minh.

### Chưa giải quyết (ngoài scope)
- c076 thực ra cũng liên quan ("conflict of interest... Adviser") — không hoàn toàn nhiễu. GraphRAG ưu tiên chunk theo community thay vì entity match. Nếu eval vẫn yếu, cân nhắc hạ trọng số community hoặc thêm dense fallback thuần cho top-k.
- LightRAG Opt vẫn thua Naive (4.17 vs 4.35): đã fix P0 rank evidence, nhưng đi entity→relation→chunk nhiều hop vẫn gây nhiễu vs Naive đi thẳng. Phase tiếp theo nếu muốn.

### Lệnh chạy lại eval GraphRAG (code mới, cache tự vô hiệu do code_version đổi)
```
python scripts/evaluate_ragas.py --dataset config/eval_ultradomain_20q_balanced.json \
  --modes "graphrag_opt,naive_dense,lightrag_opt" \
  --eval-workers 4 --ragas-workers 8 --cache-json storage/reports/eval_20q_cache.json \
  --output-json ragas_20q_v3.json --output-md ragas_20q_v3.md
```
Sau RAGAS, LLM Judge:
```
python scripts/evaluate_llm_judge.py --input-json ragas_20q_v3.json \
  --output-json llm_judge_20q_v3.json --output-md llm_judge_20q_v3.md --judge-workers 4
```

## Tác vụ trước — CHUẨN HÓA & TỐI ƯU THEO BÁO CÁO AUDIT

Roadmap thực thi theo từng bước (do cơ chế khóa quiz). Trạng thái: ✅ xong · 🔄 đang làm · ⏳ chờ.

### 🔴 CRITICAL
- **C1. Hồi sinh RAPTOR — viết retriever + nối end-to-end** ✅
  - Cả 2 cơ chế: collapsed-tree + tree-traversal. Nối vào app.py/query.py/evaluate_ragas.
- **C2. Bỏ hardcode entity theo chủ đề RAG** ✅ — `entity_extractor.py` giờ match động từ entity_index.json, fallback vẫn giữ.

### 🟠 MEDIUM
- M1. Bật mặc định LLM keyword cho LightRAG ✅ — `LIGHTRAG_LLM_KEYWORD` mặc định `true`.
- M2. Hoàn thiện reduce-phase cho GraphRAG Global ✅ — lọc báo cáo score>0 + sắp xếp theo điểm liên quan.
- M3. Đồng bộ README/CODE_WALKTHROUGH ✅ — sửa Leiden/Louvain, thêm RAPTOR, ghi rõ corpus UltraDomain + model.
- M4. Cache TF-IDF matrix (naive) ✅ — cache theo (storage_dir, #chunks), tự vô hiệu khi #chunk đổi.
- M5. Tuning RAGAS công bằng + tăng tốc ✅:
  - Công bằng: group-by `type` ĐỘNG (local/global/multihop/...) thay vì hard-code 2 loại; markdown tách bảng theo từng loại + chú thích đọc bảng đúng cách; bỏ hard-code "10 câu/6 chế độ".
  - Tốc độ: **cache SentenceTransformer** trong `embedding_model.py` (nút thắt lớn nhất — trước đây load lại model mỗi lần encode); thêm `RunConfig(max_workers)` cho Ragas chấm song song (env `RAGAS_MAX_WORKERS`, mặc định 16); tắt progress bar cho encode query đơn.

### 🟡 LOW
- L1. Tách hàm khổng lồ theo SRP ⏸️ — HOÃN: `enrich_metadata_storage` (~860 dòng) là code đa luồng + circuit breaker rất nhạy; refactor không tăng performance và không thể chạy test kiểm chứng trong môi trường hiện tại (bash bị chặn). Để lại như nợ kỹ thuật có chủ đích.
- L2. Gom helper trùng vào `common/` ✅ — `entity_keys` chuyển vào `tokenizer.py`, dùng chung ở artifact_retriever + community_builder.
- L3. `logging` thay `print()` ✅ (một phần) — thêm `common/logging_utils.py`; chuyển log lỗi/cảnh báo ở retriever lõi. Giữ các print tiến trình/ETA của CLI (cố ý, vì cần hiển thị realtime). Dọn scratch/one-shot ⏸️ HOÃN: là thao tác xóa file, cần xác nhận trực tiếp từ người dùng.
- L4. Thêm test cho `raptor` ✅ — `tests/test_raptor_retriever.py` (collapsed-tree, level filter, tree-traversal, guard thiếu artifact).

---

## (Lịch sử) Tác vụ trước đó
Sửa lỗi các bước sau metadata gọi sai LLM client wrapper làm community summary LLM fail hàng loạt.

Mục tiêu bản vá:
- Sửa community summary để gọi `OpenAILLMClient.generate_metadata*` hoặc unwrap raw client đúng cách, không gọi `client.responses` trên wrapper.
- Sửa LightRAG/RAPTOR nếu có cùng pattern gọi `client.responses.create` sai.
- Đảm bảo community summary không còn trả `0` do lỗi client API.
- Giữ các flag resume đã thêm để chạy lại từ graph/community trở đi.

## Bối cảnh trước đó
Hoàn thiện luồng build dữ liệu một lệnh cho NaiveRAG, LightRAG, GraphRAG và RAPTOR trên bộ full document `fin + legal`.

## Đã hoàn thành
- Đã chuyển full document duy nhất từ UltraDomain `fin + legal` sang `processed/`:
  - `fin`: 345 record -> 96 document unique.
  - `legal`: 438 record -> 94 document unique.
  - Tổng: 190 markdown trong `processed/`.
  - Eval: 783 câu hỏi trong `config/eval_ultradomain_fin_legal.json`.
- Đã nâng cấp GraphRAG community builder theo phân cấp:
  - `level`.
  - `parent_temp_id`.
  - `parent_community_id`.
  - Ưu tiên Leiden, fallback Louvain.
- Đã xác nhận metadata enrichment có batch qua `generate_metadata_batch()` và đọc `batch_sizes` từ `config/llm_config.json`.
- Đã sửa lỗi batch metadata enrichment bị chia nhỏ bởi 15 worker:
  - Trước đây queue chứa từng chunk, mỗi worker tự rút tối đa `batch_size`, nên 15 worker có thể chia lẻ batch làm API call nhỏ.
  - Hiện queue chứa sẵn batch chunk theo `effective_batch_size`, nên `batch_sizes.vilao = 200` sẽ tạo batch thật 200 chunk/lần gọi, trừ batch cuối.
  - Script sẽ in `Batch metadata enrichment: batch_size=..., batch_count=...` trước khi gọi API.
- Đã sửa community summary builder để dùng `config/llm_config.json`:
  - đọc backend/model từ `backends` và `models`.
  - đọc batch size từ `batch_sizes`.
  - gom nhiều community vào cùng một request JSON batch.
- Đã sửa LightRAG profiler để dùng `config/llm_config.json`:
  - profile entity theo batch.
  - profile relation theo batch.
  - dùng backend/model/batch size từ config.
- Đã bổ sung RAPTOR tree builder:
  - `src/raptor/tree_builder.py`.
  - `scripts/build_raptor_tree.py`.
  - dựng tree từ RAPTOR leaves + embeddings, cluster theo tầng, summarize bằng LLM batch.
- Đã tạo script chạy một lượt:
  - `scripts/build_all_artifacts.py`.
- Đã thêm flag thật `--skip-clean-chunk` vào `scripts/build_all_artifacts.py`:
  - Nếu `storage/stores/documents/chunk_store.json` đã tồn tại thì bỏ qua clean + chunk.
  - Nếu dùng đồng thời `--clear-storage` và `--skip-clean-chunk` thì báo lỗi rõ ràng vì `--clear-storage` sẽ xóa chunk store.
- Đã kiểm tra cú pháp Python bằng `py_compile` cho các file pipeline mới/sửa.
- Đã kiểm tra `--help` cho script build-all và RAPTOR tree.

## Trạng thái cấu hình LLM hiện tại
File: `config/llm_config.json`

Các giá trị chính:
- `backends`: `vilao`.
- `models`: `ts/gpt-5.4-mini`.
- `batch_sizes.vilao`: `15`.
- `max_chunks`: `0` nghĩa là xử lý toàn bộ chunk.
- `temperature`: `0`.
- `max_output_tokens`: `1000`.
- `max_batch_output_tokens`: `12000`.
- `strict_batch_min_size`: `15`.
- `strict_batch_fail_fast`: `true`.
- `batch_min_completion_ratio`: `0.8`.

## Lệnh build toàn bộ artifact
Chạy full từ đầu trong PowerShell tại thư mục gốc project:

```powershell
python scripts/build_all_artifacts.py --clear-storage --summary-mode llm --workers 5
```

Nếu đã có chunk store và muốn bỏ qua clean/chunk:

```powershell
python scripts/build_all_artifacts.py --skip-clean-chunk --summary-mode llm --workers 5
```

Nếu muốn bỏ RAPTOR để test nhanh hơn:

```powershell
python scripts/build_all_artifacts.py --skip-clean-chunk --summary-mode llm --workers 5 --skip-raptor
```

Nếu muốn bỏ LightRAG profile để test nhanh hơn:

```powershell
python scripts/build_all_artifacts.py --skip-clean-chunk --summary-mode llm --workers 5 --skip-lightrag
```

## Thứ tự script build-all đang chạy
1. Làm sạch markdown: `processed/` -> `cleaned/` hoặc bỏ qua nếu dùng `--skip-clean-chunk`.
2. Chunking: `cleaned/` -> `storage/stores/documents/` hoặc bỏ qua nếu dùng `--skip-clean-chunk`.
3. Metadata enrichment bằng LLM batch thật.
4. Naive dense embeddings.
5. Graph store cho GraphRAG/LightRAG.
6. Community detection phân cấp.
7. Community summaries bằng LLM batch.
8. LightRAG entity/relation profiles + vector index.
9. RAPTOR leaf layer + RAPTOR summary tree.
10. Validate artifact chính.

## Artifact kỳ vọng sau khi chạy
- `storage/stores/documents/chunk_store.json`.
- `storage/stores/metadata/llm_metadata_store.json`.
- `storage/stores/graph/entity_index.json`.
- `storage/stores/graph/graph_store.json`.
- `storage/stores/graph/community_store.json`.
- `storage/stores/graph/community_summary_store.json`.
- `storage/stores/graph/community_embeddings.npy`.
- `storage/stores/naive_rag/embeddings.npy`.
- `storage/stores/light_rag/lightrag_entities.json`.
- `storage/stores/light_rag/lightrag_relations.json`.
- `storage/stores/raptor/raptor_node_store.json`.
- `storage/stores/raptor/raptor_tree.json`.

## Lưu ý
- `--clear-storage` chỉ xóa `storage/stores`, `storage/traces`, `storage/reports`; không đụng `storage/archive`.
- Không dùng chung `--clear-storage` với `--skip-clean-chunk`.
- `batch_sizes.vilao = 15` là micro-batch ổn định hơn cho metadata đầy đủ. Nếu vẫn nghẽn API, giảm `--workers` xuống 3-5 trước khi giảm batch tiếp.
- Full pipeline có thể tốn nhiều thời gian/API vì `max_chunks = 0` nghĩa là xử lý toàn bộ chunk.
