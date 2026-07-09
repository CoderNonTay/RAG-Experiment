from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from scripts.validate_pipeline import validate_pipeline
from src.common.storage_paths import store_path
from src.common.utils import project_root, load_json
from src.embedding.embedding_model import ensure_embedding_storage
from src.metadata_enrichment.community_builder import build_community_artifacts
from src.metadata_enrichment.community_summary_builder import build_community_summary_artifacts
from src.metadata_enrichment.graph_store_builder import build_graph_artifact


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild production retrieval artifacts from real stores.")
    parser.add_argument("--storage", default="storage", help="Storage root.")
    parser.add_argument(
        "--summary-mode",
        choices=["extractive", "llm"],
        default="extractive",
        help="Community summary strategy.",
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Force rebuild graph and communities from scratch.",
    )
    parser.add_argument(
        "--no-rebuild-graph",
        action="store_true",
        help="Do not rebuild graph if it already exists.",
    )
    parser.add_argument(
        "--no-rebuild-communities",
        action="store_true",
        help="Do not rebuild communities if they already exist.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    storage = Path(args.storage)
    if not storage.is_absolute():
        storage = project_root() / storage

    # File paths (theo layout storage mới: stores/graph/...)
    graph_store_path = store_path("graph", storage)
    community_store_path = store_path("communities", storage)
    relation_embeddings_path = store_path("relation_embeddings", storage)

    print("[Index] Đang kiểm tra lưu trữ embedding...", flush=True)
    embeddings = ensure_embedding_storage(storage)

    # Đồ thị (Graph)
    if not args.no_rebuild_graph and (args.force_rebuild or not graph_store_path.exists() or not relation_embeddings_path.exists()):
        print("[Index] Đang xây dựng lại đồ thị và tạo relation embeddings...", flush=True)
        graph = build_graph_artifact(storage)
    else:
        print("[Index] Đã có sẵn đồ thị. Bỏ qua bước xây dựng đồ thị.", flush=True)
        try:
            graph_data = load_json(graph_store_path, default={})
            edges = graph_data.get("edges", [])
            num_llm = sum(edge.get("edge_type") == "llm_extracted" for edge in edges)
            num_co = sum(edge.get("edge_type") == "co_occurrence" for edge in edges)
            graph = {
                "num_llm_edges": num_llm,
                "num_cooccurrence_edges": num_co,
            }
        except Exception:
            graph = {"num_llm_edges": 0, "num_cooccurrence_edges": 0}

    # Cộng đồng (Communities)
    if not args.no_rebuild_communities and (args.force_rebuild or not community_store_path.exists()):
        print("[Index] Đang chạy lại thuật toán phân cụm Leiden/Louvain...", flush=True)
        communities = build_community_artifacts(storage)
    else:
        print("[Index] Đã có sẵn phân cụm cộng đồng. Bỏ qua bước phân cụm.", flush=True)
        try:
            comm_data = load_json(community_store_path, default=[])
            communities = {
                "num_communities": len(comm_data) if isinstance(comm_data, list) else 0
            }
        except Exception:
            communities = {"num_communities": 0}

    summaries = build_community_summary_artifacts(storage, mode=args.summary_mode)
    validation, issues = validate_pipeline(storage)
    if issues:
        for issue in issues:
            print(issue.format())
        raise SystemExit(1)

    print("Production indexes are ready.")
    print(f"- chunks: {validation['num_chunks']}")
    print(f"- embeddings: {embeddings['validation']['embedding_shape']}")
    print(f"- semantic graph edges: {graph['num_llm_edges']}")
    print(f"- co-occurrence edges: {graph['num_cooccurrence_edges']}")
    print(f"- communities: {communities['num_communities']}")


if __name__ == "__main__":
    main()
