from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from scripts.validate_pipeline import validate_pipeline
from src.common.storage_paths import ensure_storage_layout, storage_root, store_path
from src.common.utils import project_root
from src.data.markdown_cleaner import clean_markdown_directory
from src.data.markdown_chunker import run_markdown_chunking
from src.embedding.embedding_model import build_embedding_artifacts
from src.metadata_enrichment.community_builder import build_community_artifacts
from src.metadata_enrichment.community_summary_builder import build_community_summary_artifacts
from src.metadata_enrichment.graph_store_builder import build_graph_artifact
from src.metadata_enrichment.lightrag_profiler import build_lightrag_profiles
from src.metadata_enrichment.llm_client import load_llm_config, resolve_batch_size
from src.metadata_enrichment.pipeline import enrich_metadata_storage
from src.raptor import build_raptor_leaf_layer, build_raptor_tree


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chạy toàn bộ pipeline artifact cho NaiveRAG, LightRAG, GraphRAG và RAPTOR.")
    parser.add_argument("--processed", default="processed", help="Thư mục markdown nguồn.")
    parser.add_argument("--cleaned", default="cleaned", help="Thư mục markdown sau làm sạch.")
    parser.add_argument("--storage", default="storage", help="Thư mục storage artifact.")
    parser.add_argument("--config", default="config/llm_config.json", help="File cấu hình LLM.")
    parser.add_argument("--workers", type=int, default=5, help="Số worker cho các bước song song.")
    parser.add_argument("--summary-mode", choices=["extractive", "llm"], default="llm", help="Cách tạo community summary.")
    parser.add_argument("--clear-storage", action="store_true", help="Xóa stores/traces/reports cũ trước khi build.")
    parser.add_argument("--skip-clean-chunk", action="store_true", help="Bỏ qua clean/chunk nếu chunk_store.json đã tồn tại.")
    parser.add_argument("--skip-metadata", action="store_true", help="Bỏ qua metadata enrichment nếu llm_metadata_store.json đã tồn tại.")
    parser.add_argument("--skip-embedding", action="store_true", help="Bỏ qua Naive Dense Embeddings nếu embeddings.npy đã tồn tại.")
    parser.add_argument("--skip-graph", action="store_true", help="Bỏ qua build graph store nếu graph_store.json đã tồn tại.")
    parser.add_argument("--skip-community", action="store_true", help="Bỏ qua community detection nếu community_store.json đã tồn tại.")
    parser.add_argument("--skip-community-summaries", action="store_true", help="Bỏ qua community summaries nếu community_summary_store.json đã tồn tại.")
    parser.add_argument("--skip-lightrag", action="store_true", help="Bỏ qua LightRAG profile/index.")
    parser.add_argument("--skip-raptor", action="store_true", help="Bỏ qua RAPTOR leaf/tree.")
    parser.add_argument("--skip-validate", action="store_true", help="Bỏ qua validate cuối pipeline.")
    parser.add_argument("--raptor-max-levels", type=int, default=3, help="Số tầng RAPTOR tối đa.")
    parser.add_argument("--raptor-max-children", type=int, default=8, help="Số node con tối đa mỗi cụm RAPTOR.")
    return parser.parse_args()


def _resolve_path(path: str) -> Path:
    target = Path(path)
    if not target.is_absolute():
        target = project_root() / target
    return target


def _clear_generated_storage(storage_dir: Path) -> None:
    root = storage_root(storage_dir)
    for name in ("stores", "traces", "reports"):
        target = root / name
        if target.exists():
            shutil.rmtree(target)
    ensure_storage_layout(root)


def _clear_markdown_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for item in path.glob("*.md"):
        item.unlink()
    log_file = path / "cleaning_log.jsonl"
    if log_file.exists():
        log_file.unlink()


def _print_config(config_path: Path) -> dict[str, Any]:
    config = load_llm_config(config_path)
    backends = config.get("backends") if isinstance(config.get("backends"), list) else [config.get("backend", "mock")]
    models = config.get("models") if isinstance(config.get("models"), list) else [config.get("model", "")]
    backend = str(backends[0]) if backends else "mock"
    model = str(models[0]) if models else ""
    batch_size = resolve_batch_size(backend, config)
    print("=== CẤU HÌNH LLM ===")
    print(f"- config: {config_path}")
    print(f"- backend: {backend}")
    print(f"- model: {model}")
    print(f"- batch_size: {batch_size}")
    print(f"- max_chunks: {config.get('max_chunks')}")
    return config


def main() -> None:
    args = parse_args()
    processed_dir = _resolve_path(args.processed)
    cleaned_dir = _resolve_path(args.cleaned)
    storage_dir = _resolve_path(args.storage)
    config_path = _resolve_path(args.config)

    _print_config(config_path)

    if args.clear_storage and args.skip_clean_chunk:
        raise ValueError("Không thể dùng đồng thời --clear-storage và --skip-clean-chunk vì clear-storage sẽ xóa chunk_store.json.")

    if args.clear_storage:
        print("\n=== XÓA ARTIFACT CŨ TRONG STORAGE ===")
        _clear_generated_storage(storage_dir)
        print(f"- Đã xóa stores/traces/reports trong {storage_dir}")

    chunk_store_path = store_path("chunks", storage_dir)
    if args.skip_clean_chunk:
        print("\n=== 1-2. BỎ QUA CLEAN + CHUNK ===")
        if not chunk_store_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy chunk_store.json tại {chunk_store_path}. "
                "Hãy chạy lại không dùng --skip-clean-chunk."
            )
        print(f"- Dùng lại chunk store: {chunk_store_path}")
    else:
        print("\n=== 1. LÀM SẠCH MARKDOWN ===")
        _clear_markdown_dir(cleaned_dir)
        clean_result = clean_markdown_directory(processed_dir, cleaned_dir)
        print(f"- File markdown sạch: {len(clean_result['file_summaries'])}")
        print(f"- Dòng được làm sạch: {clean_result['cleaned_line_count']}")

        print("\n=== 2. CHUNKING ===")
        chunk_summary = run_markdown_chunking(cleaned_dir, storage_dir, adaptive=True)
        chunk_store_path = Path(chunk_summary["chunk_store_path"])
        print(f"- Documents: {chunk_summary['document_count']}")
        print(f"- Chunks: {chunk_summary['chunk_count']}")

    print("\n=== 3. LÀM GIÀU METADATA BẰNG LLM BATCH ===")
    metadata_store_path = store_path("metadata", storage_dir)
    if args.skip_metadata:
        if not metadata_store_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy llm_metadata_store.json tại {metadata_store_path}. "
                "Hãy chạy lại không dùng --skip-metadata."
            )
        print(f"- Bỏ qua metadata enrichment, dùng lại metadata store: {metadata_store_path}")
    else:
        metadata_summary = enrich_metadata_storage(
            input_path=chunk_store_path,
            output_dir=storage_dir,
            config_path=config_path,
            workers=args.workers,
        )
        print(f"- Chunks processed: {metadata_summary['chunk_count_processed']}")
        print(f"- Entities: {metadata_summary['entity_count']}")
        print(f"- LLM relation edges: {metadata_summary['relation_count']}")

    print("\n=== 4. NAIVE DENSE EMBEDDINGS ===")
    embeddings_path = store_path("embeddings", storage_dir)
    if args.skip_embedding:
        if not embeddings_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy embeddings.npy tại {embeddings_path}. "
                "Hãy chạy lại không dùng --skip-embedding."
            )
        print(f"- Bỏ qua Naive Dense Embeddings, dùng lại: {embeddings_path}")
    else:
        embedding_summary = build_embedding_artifacts(output_dir=storage_dir)
        print(f"- Embedding shape: {embedding_summary['embedding_dim']} dim x {embedding_summary['chunk_count']} chunks")

    print("\n=== 5. GRAPH STORE CHO GRAPHRAG/LIGHTRAG ===")
    graph_store_path = store_path("graph", storage_dir)
    if args.skip_graph:
        if not graph_store_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy graph_store.json tại {graph_store_path}. "
                "Hãy chạy lại không dùng --skip-graph."
            )
        print(f"- Bỏ qua build graph store, dùng lại: {graph_store_path}")
    else:
        graph_summary = build_graph_artifact(storage_dir)
        print(f"- Nodes: {graph_summary['num_nodes']}")
        print(f"- Edges: {graph_summary['num_edges']}")

    print("\n=== 6. COMMUNITY DETECTION PHÂN CẤP ===")
    community_store_path = store_path("communities", storage_dir)
    if args.skip_community:
        if not community_store_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy community_store.json tại {community_store_path}. "
                "Hãy chạy lại không dùng --skip-community."
            )
        print(f"- Bỏ qua community detection, dùng lại: {community_store_path}")
    else:
        community_summary = build_community_artifacts(storage_dir)
        print(f"- Communities: {community_summary['num_communities']}")
        print(f"- Method: {community_summary['method']}")

    print("\n=== 7. COMMUNITY SUMMARIES ===")
    summary_store_path = store_path("community_summaries", storage_dir)
    if args.skip_community_summaries:
        if not summary_store_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy community_summary_store.json tại {summary_store_path}. "
                "Hãy chạy lại không dùng --skip-community-summaries."
            )
        print(f"- Bỏ qua community summaries, dùng lại: {summary_store_path}")
    else:
        summaries = build_community_summary_artifacts(
            storage_dir=storage_dir,
            mode=args.summary_mode,
            workers=args.workers,
            min_llm_entities=1,
            resume=False,
        )
        print(f"- Community summaries: {summaries['community_count']}")
        if summaries.get("backend"):
            print(f"- Backend: {summaries['backend']}")
            print(f"- Model: {summaries['model']}")
            print(f"- Batch size: {summaries['batch_size']}")

    if not args.skip_lightrag:
        print("\n=== 8. LIGHTRAG PROFILES + VECTOR INDEX ===")
        light_summary = build_lightrag_profiles(
            storage_dir=storage_dir,
            workers=args.workers,
            resume=False,
            min_llm_citations=1,
            min_llm_relation_citations=1,
        )
        print(f"- LightRAG entities: {light_summary['num_entities']}")
        print(f"- LightRAG relations: {light_summary['num_relations']}")

    if not args.skip_raptor:
        print("\n=== 9. RAPTOR LEAF + TREE ===")
        leaf_summary = build_raptor_leaf_layer(storage_dir)
        tree_summary = build_raptor_tree(
            storage_dir=storage_dir,
            config_path=config_path,
            max_levels=args.raptor_max_levels,
            max_children=args.raptor_max_children,
        )
        print(f"- RAPTOR leaves: {leaf_summary['leaf_count']}")
        print(f"- RAPTOR nodes: {tree_summary['node_count']}")
        print(f"- RAPTOR levels: {tree_summary['levels']}")

    if not args.skip_validate:
        print("\n=== 10. VALIDATE PIPELINE ===")
        validation, issues = validate_pipeline(storage_dir)
        print(f"- Chunks: {validation['num_chunks']}")
        print(f"- Metadata records: {validation['num_metadata_records']}")
        print(f"- Embedding shape: {validation['embedding_shape']}")
        print(f"- Errors: {validation['num_errors']}")
        if issues:
            for issue in issues[:20]:
                print(issue.format())
            raise SystemExit(1)

    print("\n=== HOÀN TẤT TOÀN BỘ ARTIFACT ===")
    print(f"- Storage: {storage_dir}")


if __name__ == "__main__":
    main()
