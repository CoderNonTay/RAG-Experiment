from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


from src.common.utils import project_root
from src.metadata_enrichment.audit import audit_graph_relation_compatibility


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit whether LLM relations can be materialized in graph_store.json.")
    parser.add_argument("--storage", default="storage", help="Storage directory containing metadata and graph artifacts.")
    parser.add_argument("--config", default="config/graph_config.json", help="Graph filtering configuration.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    storage = Path(args.storage)
    if not storage.is_absolute():
        storage = project_root() / storage
    config = Path(args.config)
    if not config.is_absolute():
        config = project_root() / config

    report = audit_graph_relation_compatibility(storage, graph_config_path=config)
    summary = report["summary"]
    print("Graph relation compatibility audit completed.")
    print(f"- total_raw_relations: {summary['total_raw_relations']}")
    print(f"- usable_for_graph: {summary['usable_for_graph_count']}")
    print(f"- dropped: {summary['dropped_count']}")
    print(f"- usable_ratio: {summary['usable_ratio']:.2%}")
    print(f"- current_edge_types: {summary['edge_type_counts']}")
    print(f"- conclusion: {report['conclusion']}")
    print(f"- json_report: {report['outputs']['json']}")
    print(f"- markdown_report: {report['outputs']['markdown']}")


if __name__ == "__main__":
    main()
