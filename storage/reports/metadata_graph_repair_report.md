# Metadata and Graph Repair Report

## Kết luận

Relation extraction trước đây có hoạt động, nhưng quá thưa và endpoint thường không tồn tại trong `entity_index.json`. Vì vậy semantic edges bị co-occurrence edges áp đảo khi visualize.

Pipeline đã được sửa và chạy lại có chọn lọc bằng `gpt-4o-mini`. Graph hiện có semantic relations thực sự:

- `470` unique `llm_extracted` edges
- `1645` `co_occurrence` edges
- `501/709` raw relations usable cho graph (`70.66%`)

## Trước và sau

| Metric | Trước | Sau |
| --- | ---: | ---: |
| Metadata records | 238 | 238 |
| Chunks có entities | 93 | 236 |
| Chunks có relations | 45 | 232 |
| Tỷ lệ chunks có relations | 18.91% | 97.48% |
| Raw relations | 120 | 709 |
| Trung bình relations/chunk | 0.504 | 2.979 |
| Usable raw relations | 29 | 501 |
| Usable ratio | 24.17% | 70.66% |
| Dropped raw relations | 91 | 208 |
| Unique LLM edges | 25 | 470 |
| Co-occurrence edges | 569 | 1645 |

Số relation bị drop tuyệt đối tăng vì tổng raw relations tăng gần sáu lần. Tỷ lệ usable đã tăng mạnh.

## Nguyên nhân ban đầu

1. Prompt cũ cho phép source/target mang tính mô tả hoặc citation, không nhất thiết trùng với entity đã extract.
2. Chỉ 45/238 chunks có relations.
3. Graph builder chỉ parse `source/relation/target` và match endpoint gần exact.
4. Các endpoint như tên tác giả, cụm mô tả dài, hoặc generic phrase không có trong entity index nên bị drop.
5. Visualization mặc định trộn semantic edges với số lượng lớn co-occurrence edges.

## Những gì đã sửa

- Prompt yêu cầu 1-5 high-confidence relations khi có ít nhất hai entity liên quan.
- Relation endpoint ưu tiên khớp chính xác tên trong `entities`.
- Entity type, relation predicate và question type dùng enum rõ ràng.
- Validator nhận cả:
  - `source/relation/target`
  - `head/predicate/tail`
  - `subject/type/object`
- Graph builder hỗ trợ alias, bỏ suffix generic và lọc entity rác.
- Graph edges giữ `evidence_chunk_ids` và `evidence_texts`.
- Có chế độ `--only_missing_relations`, backup và trace riêng.
- Visualization hỗ trợ `--edge_type` và `--hide_isolated`.
- Community store và community summaries đã được rebuild sau khi entity IDs thay đổi.

## Drop reasons sau khi sửa

| Reason | Count |
| --- | ---: |
| Target endpoint not found | 173 |
| Source endpoint not found | 32 |
| Endpoint filtered/blacklisted | 3 |

Các relation này được log và bỏ qua; pipeline không crash.

## 20 semantic edges đầu tiên

1. `RAG --compares_with--> BART` | `naive_rag_c003, naive_rag_c014, naive_rag_c018, naive_rag_c021, naive_rag_c022, naive_rag_c025`
2. `Cardiologists --other--> Heart Disease` | `light_rag_c009, light_rag_c010`
3. `ChatGPT --generates--> answers` | `ragas_c014, ragas_c016`
4. `collapsed tree --uses--> cosine similarity` | `raptor_c012, raptor_c014`
5. `GraphRAG --addresses--> query-focused summarization` | `graph_rag_c001, graph_rag_c031`
6. `GraphRAG --uses--> LLM` | `graph_rag_c012, light_rag_c024`
7. `GraphRAG --uses--> LLMs` | `graph_rag_c003, graph_rag_c007`
8. `LightRAG --compares_with--> GraphRAG` | `light_rag_c027, light_rag_c030`
9. `LightRAG --contains--> dual-level retrieval` | `light_rag_c004, light_rag_c035`
10. `LightRAG --improves--> retrieval-augmented generation` | `light_rag_c001, light_rag_c035`
11. `LightRAG --uses--> Knowledge Graph` | `light_rag_c018, light_rag_c035`
12. `NeoChip --other--> NewTech Exchange` | `graph_rag_c011`
13. `RAG --addresses--> hallucinations` | `crag_c003, crag_c006`
14. `RAG --compares_with--> Fine-tuning` | `gao_survey_rag_c012, gao_survey_rag_c013`
15. `RAG --contains--> Advanced RAG` | `gao_survey_rag_c003, gao_survey_rag_c048`
16. `RAG --contains--> Modular RAG` | `gao_survey_rag_c003, gao_survey_rag_c048`
17. `RAG --contains--> Naive RAG` | `gao_survey_rag_c003, gao_survey_rag_c048`
18. `RAG --evaluates--> evaluation methods` | `gao_survey_rag_c003, gao_survey_rag_c004`
19. `RAG --improves--> LLMs` | `gao_survey_rag_c013, gao_survey_rag_c048`
20. `RAG --uses--> Wikipedia Dump` | `gao_survey_rag_c015, naive_rag_c011`

## Reports và visualizations

- `storage/metadata_audit_report.md`
- `storage/graph_relation_compatibility_report.md`
- `storage/graph_analysis_report.md`
- `visualizations/graph_llm_edges.html`
- `visualizations/graph_cooccurrence.html`
- `visualizations/graph_filtered.html`

## Lệnh chạy lại

```powershell
python scripts/audit_llm_metadata.py
python scripts/enrich_metadata_llm.py --only_missing_relations
python scripts/build_entity_index.py
python scripts/build_graph_store.py
python scripts/audit_graph_relation_compatibility.py
python scripts/analyze_graph.py
python scripts/build_communities.py
python scripts/build_community_summaries.py --mode mock
python scripts/visualize_graph.py --edge_type llm_extracted --output visualizations/graph_llm_edges.html
python scripts/visualize_graph.py --edge_type co_occurrence --output visualizations/graph_cooccurrence.html
python scripts/visualize_graph.py --hide_isolated --min_weight 2 --output visualizations/graph_filtered.html
```
