# RAG Experiment

> A research-oriented framework for implementing, comparing, and evaluating Retrieval-Augmented Generation (RAG) strategies on shared corpora.

This project explores how retrieval architecture changes answer quality, context recall, latency, and system complexity. It provides a common pipeline for document preparation, indexing, retrieval, tracing, evaluation, and interactive inspection.

The repository includes lexical and dense baselines alongside GraphRAG, LightRAG, RAPTOR, query optimization, and reranking variants.

## Why this project

RAG quality depends on more than the language model. Chunking, metadata, retrieval strategy, ranking, and query type can materially change which evidence reaches the model.

RAG Experiment was built to make those trade-offs visible:

- Run multiple retrieval strategies on the same corpus.
- Separate paper-oriented implementations from practical optimized variants.
- Inspect the evidence returned by each retriever.
- Evaluate results by question type rather than relying on one aggregate score.
- Trace pipeline behavior to diagnose retrieval failures.

## At a glance

| Area | Implemented capabilities |
| --- | --- |
| Data preparation | Markdown cleaning, adaptive chunking, metadata enrichment |
| Baselines | TF-IDF and dense vector retrieval |
| Advanced retrieval | GraphRAG, LightRAG, and RAPTOR |
| Retrieval optimization | Query rewriting, dense supplementation, cross-encoder reranking |
| Knowledge organization | Entity index, relation graph, hierarchical communities, summaries |
| Evaluation | Ragas, LLM judge, validation scripts, query-type segmentation |
| Observability | Retrieval traces, reports, graph audits, interactive visualizations |
| Interfaces | Streamlit chat UI, CLI tools, FastAPI-ready project structure |

## Supported retrieval modes

The Streamlit application exposes eleven modes:

| Family | Mode | Purpose |
| --- | --- | --- |
| LightRAG | Paper | Entity/relation retrieval without a dense safety net |
| LightRAG | Optimized | Entity/relation retrieval with dense evidence supplementation |
| GraphRAG | Paper | Local entity search or global community map-reduce |
| GraphRAG | Optimized | Hybrid scoring across dense, entity, graph, and community signals |
| RAPTOR | Collapsed Tree | Rank nodes from all hierarchy levels together |
| RAPTOR | Tree Traversal | Traverse from root summaries toward relevant leaves |
| Dense | Naive Dense | Semantic retrieval directly over chunk embeddings |
| Dense | Dense + Rerank | Dense candidate retrieval followed by cross-encoder reranking |
| Dense | Dense + QueryOpt | LLM query rewriting before dense retrieval |
| Dense | Dense + Rerank + QueryOpt | Query rewriting plus cross-encoder reranking |
| Lexical | Naive TF-IDF | Interpretable keyword baseline for comparison and debugging |

## System architecture

```mermaid
flowchart TD
    A[Documents and datasets] --> B[Clean and chunk]
    B --> C[Metadata and embeddings]
    C --> D[Vector and graph stores]
    D --> E[Retrieval strategies]
    E --> F[Evidence and answer generation]
    F --> G[Tracing and evaluation]
```

The artifact build pipeline performs ten main stages:

1. Clean source documents.
2. Apply adaptive chunking.
3. Enrich chunks with summaries, entities, and relations.
4. Build dense embeddings.
5. Build the graph store.
6. Detect hierarchical communities.
7. Generate community summaries.
8. Build LightRAG entity/relation profiles.
9. Build RAPTOR leaves and summary tree.
10. Validate the generated stores.

## Available corpora

The UI discovers corpora whose artifacts are available locally. Current configurations include:

- Vietnamese traffic-law documents.
- HotpotQA for noisy English retrieval experiments.
- UltraDomain legal and finance subsets.
- 2WikiMultiHop for multi-hop questions.

Large datasets and generated stores may not be committed to the repository. Build them locally with the scripts below.

## Quick start

### 1. Create an environment

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS or Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Configure model backends

Copy the example environment file and add only the credentials required by your selected providers.

```bash
cp .env.example .env
```

Example local embedding configuration:

```env
EMBEDDING_BACKEND=sentence-transformers
SENTENCE_TRANSFORMERS_MODEL=nomic-ai/nomic-embed-text-v1.5
EMBEDDING_DEVICE=cpu
```

LLM generation and metadata enrichment can be configured for supported backends such as OpenAI, Gemini, DeepSeek, OpenRouter, Vertex AI, or Vilao. Never commit API keys.

### 3. Build retrieval artifacts

Build all stores from scratch:

```bash
python scripts/build_all_artifacts.py --clear-storage --summary-mode llm --workers 5
```

Reuse an existing chunk store:

```bash
python scripts/build_all_artifacts.py --skip-clean-chunk --summary-mode llm --workers 5
```

### 4. Launch the application

```bash
streamlit run app.py
```

The interface lets you select an available corpus and compare retrieval modes with the same question.

## Query from the CLI

```bash
python scripts/query.py --mode raptor --query "Your question"
python scripts/query.py --mode raptor_traversal --query "Your question"
python scripts/query.py --mode lightrag --query "Your question"
python scripts/query.py --mode graphrag --sub-mode global --query "Your question"
```

## Evaluation and validation

Run the automated test suite:

```bash
python -m unittest discover -s tests -v
```

Evaluate retrieval and answer quality with Ragas:

```bash
python scripts/evaluate_ragas.py --dataset config/eval_dataset_advanced.json
```

Evaluation reports separate question types such as local, global, and multi-hop. This matters because context precision and recall are easier to interpret for factoid questions than for broad synthesis tasks.

Useful audit utilities include:

- `scripts/validate_pipeline.py` for store and pipeline checks.
- `scripts/analyze_graph.py` for graph statistics.
- `scripts/audit_llm_metadata.py` for metadata quality.
- `scripts/audit_graph_relation_compatibility.py` for relation consistency.
- `scripts/visualize_graph.py` for interactive PyVis output.

## Project structure

```text
RAG-Experiment/
|-- app.py                    # Streamlit comparison UI
|-- config/                   # Evaluation and model configuration
|-- docs/                     # Supporting documentation
|-- scripts/                  # Build, query, evaluation, and audit commands
|-- src/
|   |-- common/               # Configuration, tracing, logging, utilities
|   |-- data/                 # Cleaning and adaptive chunking
|   |-- embedding/            # Dense embedding and retrieval
|   |-- metadata_enrichment/  # Entities, relations, graph, communities
|   |-- naive_rag/            # TF-IDF baseline
|   |-- retrieval/            # GraphRAG, LightRAG, dense variants
|   `-- raptor/               # Hierarchical tree construction and retrieval
|-- visualizations/           # Generated graph visualizations
`-- requirements.txt
```

## Engineering principles

- **Comparable experiments:** use shared corpora and evaluation sets where possible.
- **Paper vs. optimization:** keep reference-oriented behavior distinct from practical hybrid improvements.
- **Evidence first:** inspect retrieved chunks before judging answer quality.
- **Query-aware evaluation:** compare retrieval modes within the same question category.
- **Failure visibility:** retain traces and audit tools instead of hiding retrieval errors.
- **Provider flexibility:** support local embeddings and multiple hosted LLM backends.

## Limitations

- This is an experimental framework, not a managed production service.
- Some modes require hosted LLM calls and may incur cost or latency.
- Generated artifacts can be large and depend on corpus-specific preprocessing.
- Retrieval thresholds and score combinations require calibration for each domain.
- Implementations are engineering interpretations of published architectures and are not official releases from the original paper authors.

## Author

**Đào Danh Đăng Phụng**  
AI Engineer focused on RAG, GenAI applications, retrieval evaluation, and Vietnamese knowledge systems.

- [GitHub](https://github.com/CoderNonTay)
- [LinkedIn](https://www.linkedin.com/in/%C4%91%C3%A0o-danh-%C4%91%C4%83ng-ph%E1%BB%A5ng-3453b933a/)

