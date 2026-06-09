from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


from src.common.storage_paths import report_path, store_path, storage_root
from src.common.utils import load_json, project_root, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze graph_store.json edge composition.")
    parser.add_argument("--storage", default="storage", help="Storage directory containing graph_store.json.")
    return parser.parse_args()


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value).replace("|", "\\|") for value in row) + " |")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    storage = Path(args.storage)
    if not storage.is_absolute():
        storage = project_root() / storage
    storage = storage_root(storage)
    graph_path = store_path("graph", storage)
    graph = load_json(graph_path, default=None)
    if not isinstance(graph, dict):
        raise SystemExit(f"Expected a graph object: {graph_path}")

    nodes = [row for row in graph.get("nodes", []) if isinstance(row, dict)]
    edges = [row for row in graph.get("edges", []) if isinstance(row, dict)]
    edge_type_counts = Counter(str(edge.get("edge_type") or "unknown") for edge in edges)
    relation_counts = Counter(str(edge.get("relation") or "unknown") for edge in edges)
    llm_edges = [edge for edge in edges if edge.get("edge_type") == "llm_extracted"]
    first_llm_edges = [
        {
            "source": edge.get("source", ""),
            "relation": edge.get("relation", ""),
            "target": edge.get("target", ""),
            "weight": edge.get("weight", 0),
            "evidence_chunk_ids": edge.get("evidence_chunk_ids") or edge.get("chunk_ids") or [],
            "evidence_texts": edge.get("evidence_texts") or ([edge.get("evidence")] if edge.get("evidence") else []),
        }
        for edge in llm_edges[:20]
    ]
    report = {
        "num_nodes": len(nodes),
        "num_edges": len(edges),
        "edge_type_counts": dict(edge_type_counts),
        "top_relation_predicates": [
            {"relation": relation, "frequency": count}
            for relation, count in relation_counts.most_common(30)
        ],
        "first_20_llm_extracted_edges": first_llm_edges,
    }
    json_path = report_path("graph_analysis_report.json", storage)
    markdown_path = report_path("graph_analysis_report.md", storage)
    save_json(json_path, report)
    markdown = [
        "# Graph Analysis Report",
        "",
        f"- Nodes: **{len(nodes)}**",
        f"- Edges: **{len(edges)}**",
        f"- LLM extracted: **{edge_type_counts.get('llm_extracted', 0)}**",
        f"- Co-occurrence: **{edge_type_counts.get('co_occurrence', 0)}**",
        "",
        "## First 20 semantic edges",
        "",
        _markdown_table(
            ["Source", "Relation", "Target", "Weight", "Evidence chunk IDs"],
            [
                [
                    row["source"],
                    row["relation"],
                    row["target"],
                    row["weight"],
                    ", ".join(row["evidence_chunk_ids"]),
                ]
                for row in first_llm_edges
            ],
        ),
    ]
    markdown_path.write_text("\n".join(markdown) + "\n", encoding="utf-8")

    print("Graph analysis completed.")
    print(f"- num_nodes: {len(nodes)}")
    print(f"- num_edges: {len(edges)}")
    print(f"- edge_type_counts: {dict(edge_type_counts)}")
    print(f"- json_report: {json_path}")
    print(f"- markdown_report: {markdown_path}")
    if not llm_edges:
        print("WARNING: graph_store.json has no llm_extracted edges.")
    else:
        print("- first_llm_extracted_edges:")
        for edge in first_llm_edges:
            print(
                f"  {edge['source']} --{edge['relation']}--> {edge['target']} "
                f"| evidence_chunk_ids={edge['evidence_chunk_ids']}"
            )


if __name__ == "__main__":
    main()
