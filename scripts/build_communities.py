from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


from src.common.utils import project_root
from src.metadata_enrichment.community_builder import build_community_artifacts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build community_store.json from graph_store.json and metadata artifacts."
    )
    parser.add_argument("--storage", default="storage", help="Storage directory containing graph artifacts.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    storage_dir = Path(args.storage)
    if not storage_dir.is_absolute():
        storage_dir = project_root() / storage_dir

    summary = build_community_artifacts(storage_dir)

    print("Communities built successfully.")
    print(f"- num_communities: {summary['num_communities']}")
    print(f"- method: {summary['method']}")
    print(f"- graph_nodes: {summary['num_graph_nodes']}")
    print(f"- graph_edges: {summary['num_graph_edges']}")
    print(f"- community_store: {summary['paths']['community_store']}")
    print(f"- trace: {summary['paths']['trace']}")
    print("- communities:")
    for community in summary["communities"]:
        top_entities = ", ".join(community["top_entities"])
        print(
            f"  - {community['community_id']} | level={community.get('level', 0)} | "
            f"parent={community.get('parent_community_id') or '-'} | label={community['label']} | "
            f"entities={community['num_entities']} | chunks={community['num_chunks']} | "
            f"edges={community['edge_count']} | top_entities={top_entities}"
        )


if __name__ == "__main__":
    main()
