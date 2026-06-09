from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from scripts.validate_pipeline import validate_pipeline
from src.common.utils import project_root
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    storage = Path(args.storage)
    if not storage.is_absolute():
        storage = project_root() / storage

    embeddings = ensure_embedding_storage(storage)
    graph = build_graph_artifact(storage)
    communities = build_community_artifacts(storage)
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
    print(f"- community summaries: {summaries['community_count']}")


if __name__ == "__main__":
    main()
