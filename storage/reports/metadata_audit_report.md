# Metadata Audit Report

## Kết luận

- Metadata đủ dùng cho graph cân bằng: **Có**
- Relation extraction đang hoạt động: **Có**
- Tỷ lệ chunk có relation: **97.48%**
- Nhận xét: Metadata is sufficiently populated for semantic graph construction.

## Tổng quan

| Metric | Value |
| --- | --- |
| num_chunks | 238 |
| num_metadata_records | 238 |
| num_missing_metadata_chunks | 0 |
| num_orphan_metadata_records | 0 |
| chunks_with_summary | 238 |
| chunks_with_main_topic | 238 |
| chunks_with_keywords | 238 |
| chunks_with_entities | 236 |
| chunks_with_relations | 232 |
| relation_chunk_ratio | 0.97479 |
| total_extracted_entities | 1028 |
| total_raw_relations | 709 |
| average_entities_per_chunk | 4.319328 |
| average_relations_per_chunk | 2.978992 |
| entity_index_records | 664 |
| graph_edge_type_counts | {'llm_extracted': 470} |

## Format relation

| Classification | Count |
| --- | --- |
| valid_relation_count | 709 |
| alternate_format_relation_count | 0 |
| invalid_relation_count | 0 |
| malformed_relation_count | 0 |
| empty_relation_chunk_count | 6 |

## Top 30 entities

| Entity | Frequency |
| --- | --- |
| RAG | 48 |
| LightRAG | 25 |
| GraphRAG | 22 |
| LLM | 18 |
| LLMs | 15 |
| RAPTOR | 13 |
| Adaptive-RAG | 12 |
| Self-RAG | 12 |
| ChatGPT | 12 |
| BART | 12 |
| Naive RAG | 10 |
| GPT-4 | 9 |
| retriever | 8 |
| retrieval-augmented generation | 8 |
| DPR | 7 |
| Knowledge Graph | 7 |
| RAGAS | 7 |
| RAG-Sequence | 7 |
| retrieval-augmented LLMs | 6 |
| Large Language Models | 6 |
| CRAG | 6 |
| T5 | 6 |
| Advanced RAG | 6 |
| Modular RAG | 6 |
| vector RAG | 6 |
| RAG-Token | 6 |
| NarrativeQA | 6 |
| classifier | 5 |
| datasets | 5 |
| Natural Questions | 5 |

## Top 30 relation predicates

| Relation | Frequency |
| --- | --- |
| uses | 110 |
| improves | 108 |
| contains | 105 |
| evaluates | 85 |
| other | 78 |
| addresses | 60 |
| compares_with | 55 |
| generates | 30 |
| builds | 24 |
| measures | 23 |
| depends_on | 20 |
| extracts | 5 |
| retrieves | 4 |
| routes_to | 1 |
| clusters | 1 |

## Chunks có nhiều entities nhưng không có relations

| Chunk | Entities | Entity names |
| --- | --- | --- |
| gao_survey_rag_c014 | 5 | RAG, embedding model, retrieval source, retrieval granularity, pre-processing |
| adaptive_rag_c017 | 4 | datasets, models, metrics, implementation details |
| gao_survey_rag_c034 | 4 | RAG, LLMs, datasets, downstream tasks |
| adaptive_rag_c010 | 3 | retrieval-augmented LLMs, query complexity, retrieval strategies |
| gao_survey_rag_c025 | 2 | LLM, retrieved content |
| gao_survey_rag_c040 | 1 | RAG |

## Relation bất thường

| Chunk | Classification | Reason | Relation |
| --- | --- | --- | --- |
