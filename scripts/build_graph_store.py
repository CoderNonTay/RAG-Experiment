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
from src.metadata_enrichment.graph_store_builder import build_graph_artifact


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build graph_store.json from LLM metadata and the canonical entity index."
    )
    parser.add_argument("--storage", default="storage", help="Storage directory containing graph inputs.")
    parser.add_argument(
        "--config",
        default="config/graph_config.json",
        help="Graph filtering configuration.",
    )
    return parser.parse_args()


def _print_ranked_rows(rows: list[dict[str, object]], fields: list[str]) -> None:
    if not rows:
        print("  (none)")
        return
    for rank, row in enumerate(rows, start=1):
        values = " | ".join(f"{field}={row.get(field, '')}" for field in fields)
        print(f"  {rank:>2}. {values}")


def main() -> None:
    args = parse_args()
    storage_dir = Path(args.storage)
    if not storage_dir.is_absolute():
        storage_dir = project_root() / storage_dir
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = project_root() / config_path

    summary = build_graph_artifact(storage_dir, config_path=config_path)

    print("Graph store built successfully.")
    print(f"- num_nodes: {summary['num_nodes']}")
    print(f"- num_edges: {summary['num_edges']}")
    print(f"- num_llm_edges: {summary['num_llm_edges']}")
    print(f"- num_cooccurrence_edges: {summary['num_cooccurrence_edges']}")
    print(f"- filtered_entities: {summary['filtered_entity_count']}")
    print(f"- warnings: {len(summary['warnings'])}")
    print(f"- graph_store: {summary['paths']['graph_store']}")
    print(f"- trace: {summary['paths']['trace']}")

    print("- top_20_nodes_by_degree:")
    _print_ranked_rows(summary["top_nodes_by_degree"], ["label", "degree", "frequency"])
    print("- top_20_edges_by_weight:")
    _print_ranked_rows(
        summary["top_edges_by_weight"],
        ["source", "relation", "target", "edge_type", "weight"],
    )


if __name__ == "__main__":
    main()
