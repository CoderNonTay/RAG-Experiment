# Graph Relation Compatibility Report

## Kết luận

The graph contains usable semantic relations and they are represented as llm_extracted edges.

## Tổng quan

| Metric | Value |
| --- | --- |
| total_raw_relations | 709 |
| usable_for_graph_count | 501 |
| dropped_count | 208 |
| usable_ratio | 0.706629 |
| edge_type_counts | {'llm_extracted': 470} |

## Phân loại relation

| Status | Count |
| --- | --- |
| usable_for_graph | 501 |
| dropped_target_not_found | 173 |
| dropped_source_not_found | 32 |
| dropped_blacklisted_entity | 3 |

## Lý do bị drop

| Reason | Count |
| --- | --- |
| target endpoint not found | 173 |
| source endpoint not found | 32 |
| target endpoint was filtered | 1 |
| generic endpoint is blacklisted | 1 |
| source endpoint was filtered | 1 |

## 30 relation bị drop

| Chunk | Status | Source | Relation | Target | Reason |
| --- | --- | --- | --- | --- | --- |
| adaptive_rag_c005 | dropped_target_not_found | Adaptive Retrieval-Augmented Generation (Adaptive-RAG) | improves | overall efficiency and accuracy | target endpoint not found |
| adaptive_rag_c007 | dropped_target_not_found | reader | addresses | hallucination problem | target endpoint not found |
| adaptive_rag_c009 | dropped_target_not_found | Mallen et al. 2023 | other | query complexity based on entity frequency | target endpoint not found |
| adaptive_rag_c009 | dropped_source_not_found | Qi et al. 2021 | other | fixed operations for queries | source endpoint not found |
| adaptive_rag_c009 | dropped_target_not_found | Asai et al. 2024 | other | dynamic retrieval and generation | target endpoint not found |
| adaptive_rag_c012 | dropped_target_not_found | LLM | improves | concurrency | target endpoint not found |
| adaptive_rag_c015 | dropped_target_not_found | Classifier | generates | o | target endpoint not found |
| adaptive_rag_c018 | dropped_target_not_found | SQuAD v1.1 | contains | queries | target endpoint not found |
| adaptive_rag_c018 | dropped_target_not_found | Natural Questions | contains | queries | target endpoint not found |
| adaptive_rag_c018 | dropped_target_not_found | TriviaQA | contains | queries | target endpoint not found |
| adaptive_rag_c018 | dropped_target_not_found | MuSiQue | contains | queries | target endpoint not found |
| adaptive_rag_c018 | dropped_target_not_found | HotpotQA | contains | queries | target endpoint not found |
| adaptive_rag_c018 | dropped_target_not_found | 2WikiMultiHopQA | contains | queries | target endpoint not found |
| adaptive_rag_c019 | dropped_target_not_found | Adaptive-RAG | compares_with | retrieval-augmented LLM strategies | target endpoint not found |
| adaptive_rag_c019 | dropped_target_not_found | Adaptive-RAG | other | Adaptive approach | target endpoint not found |
| adaptive_rag_c019 | dropped_source_not_found | Simple approaches | other | No Retrieval and Single-step Approach | source endpoint not found |
| adaptive_rag_c019 | dropped_source_not_found | Adaptive approaches | other | Adaptive Retrieval Mallen et al. (2023) and Self-RAG Asai et al. (2024) | source endpoint not found |
| adaptive_rag_c019 | dropped_source_not_found | Complex approaches | other | Multi-step Approach | source endpoint not found |
| adaptive_rag_c020 | dropped_target_not_found | F1 | measures | effectiveness | target endpoint not found |
| adaptive_rag_c020 | dropped_target_not_found | EM | measures | effectiveness | target endpoint not found |
| adaptive_rag_c020 | dropped_target_not_found | Accuracy | measures | effectiveness | target endpoint not found |
| adaptive_rag_c020 | dropped_target_not_found | retrieval-and-generate steps | measures | efficiency | target endpoint not found |
| adaptive_rag_c020 | dropped_target_not_found | average time | measures | efficiency | target endpoint not found |
| adaptive_rag_c021 | dropped_target_not_found | Adaptive-RAG | other | FLAN-T5 series models | target endpoint not found |
| adaptive_rag_c021 | dropped_target_not_found | query-complexity classifier | uses | T5-Large model | target endpoint not found |
| adaptive_rag_c023 | dropped_target_not_found | Adaptive-RAG | compares_with | multi-step strategy | target endpoint not found |
| adaptive_rag_c024 | dropped_target_not_found | Adaptive-RAG | improves | QA performance | target endpoint not found |
| adaptive_rag_c024 | dropped_target_not_found | query-complexity classifier | contains | misclassification trends | target endpoint not found |
| adaptive_rag_c025 | dropped_source_not_found | training strategy | uses | silver data | source endpoint not found |
| adaptive_rag_c025 | dropped_source_not_found | training strategy | uses | inductive bias | source endpoint not found |
