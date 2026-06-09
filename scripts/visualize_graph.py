from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path
from typing import Any

import networkx as nx


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


from src.common.storage_paths import store_path, storage_root
from src.common.utils import ensure_dir, load_json, project_root


DEFAULT_OUTPUT = "visualizations/graph.html"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize storage/stores/graph_store.json as an interactive HTML graph."
    )
    parser.add_argument("--storage", default="storage", help="Storage directory containing graph artifacts.")
    parser.add_argument("--graph", default="", help="Path to graph_store.json. Defaults to <storage>/graph_store.json.")
    parser.add_argument("--entities", default="", help="Path to entity_index.json. Defaults to <storage>/entity_index.json.")
    parser.add_argument(
        "--communities",
        default="",
        help="Path to community_store.json. Defaults to <storage>/community_store.json if it exists.",
    )
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output HTML path.")
    parser.add_argument("--min_weight", type=float, default=1.0, help="Only show edges with weight >= this value.")
    parser.add_argument(
        "--edge_type",
        choices=["llm_extracted", "co_occurrence"],
        default="",
        help="Only show one edge type.",
    )
    parser.add_argument(
        "--hide_isolated",
        action="store_true",
        help="Hide nodes that have no visible edges after filtering.",
    )
    return parser.parse_args()


def _resolve_path(raw_path: str, default_path: Path) -> Path:
    if not raw_path:
        return default_path
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return project_root() / path


def _load_list(path: Path) -> list[dict[str, Any]]:
    rows = load_json(path, default=[]) or []
    return rows if isinstance(rows, list) else []


def _load_graph_store(path: Path) -> dict[str, list[dict[str, Any]]]:
    graph = load_json(path, default={}) or {}
    if not isinstance(graph, dict):
        return {"nodes": [], "edges": []}
    nodes = graph.get("nodes", [])
    edges = graph.get("edges", [])
    return {
        "nodes": nodes if isinstance(nodes, list) else [],
        "edges": edges if isinstance(edges, list) else [],
    }


def _safe_text(value: Any) -> str:
    return html.escape(str(value or ""), quote=True)


def _format_list(values: list[Any], limit: int = 12) -> str:
    cleaned = [str(value) for value in values if str(value).strip()]
    if not cleaned:
        return ""
    shown = cleaned[:limit]
    suffix = f" ... (+{len(cleaned) - limit} more)" if len(cleaned) > limit else ""
    return ", ".join(shown) + suffix


def _entity_lookup(entity_index: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for entity in entity_index:
        entity_id = str(entity.get("entity_id") or entity.get("id") or "").strip()
        if entity_id:
            lookup[entity_id] = entity
    return lookup


def _community_lookup(communities: list[dict[str, Any]]) -> dict[str, list[dict[str, str]]]:
    lookup: dict[str, list[dict[str, str]]] = {}
    for community in communities:
        community_id = str(community.get("community_id") or "").strip()
        label = str(community.get("label") or "").strip()
        if not community_id:
            continue
        for entity_id in community.get("entity_ids", []) or []:
            key = str(entity_id).strip()
            if not key:
                continue
            lookup.setdefault(key, []).append({"community_id": community_id, "label": label})
    return lookup


def _edge_chunk_ids(edge: dict[str, Any]) -> list[str]:
    chunk_ids = edge.get("chunk_ids")
    if isinstance(chunk_ids, list):
        return [str(chunk_id) for chunk_id in chunk_ids if str(chunk_id).strip()]
    chunk_id = str(edge.get("chunk_id") or "").strip()
    return [chunk_id] if chunk_id else []


def _build_networkx_graph(
    graph_store: dict[str, list[dict[str, Any]]],
    min_weight: float,
    edge_type: str = "",
    hide_isolated: bool = False,
) -> nx.MultiGraph:
    graph = nx.MultiGraph()

    for node in graph_store["nodes"]:
        node_id = str(node.get("id") or "").strip()
        if not node_id:
            continue
        graph.add_node(node_id, **node)

    for edge in graph_store["edges"]:
        if edge_type and str(edge.get("edge_type") or "") != edge_type:
            continue
        try:
            weight = float(edge.get("weight", 1) or 1)
        except (TypeError, ValueError):
            weight = 1.0
        if weight < min_weight:
            continue

        source_id = str(edge.get("source_id") or edge.get("source") or "").strip()
        target_id = str(edge.get("target_id") or edge.get("target") or "").strip()
        if not source_id or not target_id or source_id == target_id:
            continue

        if source_id not in graph:
            graph.add_node(source_id, id=source_id, label=str(edge.get("source") or source_id), type="", frequency=0)
        if target_id not in graph:
            graph.add_node(target_id, id=target_id, label=str(edge.get("target") or target_id), type="", frequency=0)

        edge_attrs = dict(edge)
        edge_attrs["weight"] = weight
        graph.add_edge(source_id, target_id, **edge_attrs)

    if hide_isolated:
        graph.remove_nodes_from(list(nx.isolates(graph)))
    return graph


def _node_tooltip(
    node_id: str,
    node_data: dict[str, Any],
    entity_records: dict[str, dict[str, Any]],
    communities_by_entity: dict[str, list[dict[str, str]]],
) -> str:
    entity = entity_records.get(node_id, {})
    label = node_data.get("label") or entity.get("name") or node_id
    entity_type = node_data.get("type") or entity.get("type") or ""
    frequency = node_data.get("frequency") or entity.get("mention_count") or 0
    chunk_count = len(entity.get("chunk_ids", []) or [])
    communities = communities_by_entity.get(node_id, [])
    community_lines = [
        f"{_safe_text(row['community_id'])}: {_safe_text(row.get('label', ''))}"
        for row in communities
    ]

    lines = [
        f"<b>{_safe_text(label)}</b>",
        f"type: {_safe_text(entity_type)}",
        f"frequency: {_safe_text(frequency)}",
        f"chunk count: {_safe_text(chunk_count)}",
    ]
    if community_lines:
        lines.append("community: " + "<br>".join(community_lines))
    return "<br>".join(lines)


def _edge_tooltip(edge_data: dict[str, Any]) -> str:
    chunk_ids = _edge_chunk_ids(edge_data)
    lines = [
        f"<b>{_safe_text(edge_data.get('relation') or 'relation')}</b>",
        f"edge_type: {_safe_text(edge_data.get('edge_type'))}",
        f"weight: {_safe_text(edge_data.get('weight', 1))}",
        f"evidence_chunk_ids: {_safe_text(_format_list(chunk_ids))}",
    ]
    return "<br>".join(lines)


def _node_size(node_id: str, graph: nx.MultiGraph, node_data: dict[str, Any]) -> float:
    try:
        frequency = float(node_data.get("frequency") or 0)
    except (TypeError, ValueError):
        frequency = 0.0
    degree = float(graph.degree(node_id))
    base = frequency if frequency > 0 else degree
    return max(12.0, min(50.0, 12.0 + base * 4.0))


def build_visualization(
    graph_path: Path,
    entity_path: Path,
    community_path: Path,
    output_path: Path,
    min_weight: float,
    edge_type: str = "",
    hide_isolated: bool = False,
) -> dict[str, Any]:
    try:
        from pyvis.network import Network
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency: pyvis. Install dependencies with `pip install -r requirements.txt` first."
        ) from exc

    graph_store = _load_graph_store(graph_path)
    entity_records = _entity_lookup(_load_list(entity_path))
    communities = _load_list(community_path) if community_path.exists() else []
    communities_by_entity = _community_lookup(communities)
    nx_graph = _build_networkx_graph(
        graph_store,
        min_weight=min_weight,
        edge_type=edge_type,
        hide_isolated=hide_isolated,
    )

    network = Network(
        height="900px",
        width="100%",
        bgcolor="#ffffff",
        font_color="#1f2937",
        notebook=False,
        directed=True,
    )
    network.barnes_hut(gravity=-30000, central_gravity=0.25, spring_length=140, spring_strength=0.02, damping=0.15)
    network.toggle_physics(True)
    network.show_buttons(filter_=["physics"])

    for node_id, node_data in nx_graph.nodes(data=True):
        communities_for_node = communities_by_entity.get(str(node_id), [])
        group = communities_for_node[0]["community_id"] if communities_for_node else str(node_data.get("type") or "unknown")
        network.add_node(
            node_id,
            label=str(node_data.get("label") or entity_records.get(node_id, {}).get("name") or node_id),
            title=_node_tooltip(str(node_id), dict(node_data), entity_records, communities_by_entity),
            size=_node_size(str(node_id), nx_graph, dict(node_data)),
            group=group,
        )

    for edge_index, (source_id, target_id, edge_data) in enumerate(nx_graph.edges(data=True), start=1):
        weight = float(edge_data.get("weight", 1) or 1)
        relation = str(edge_data.get("relation") or "")
        network.add_edge(
            source_id,
            target_id,
            id=str(edge_data.get("id") or f"edge_{edge_index:05d}"),
            label=relation,
            title=_edge_tooltip(dict(edge_data)),
            width=weight,
            value=weight,
        )

    ensure_dir(output_path.parent)
    network.write_html(str(output_path), notebook=False, open_browser=False)

    return {
        "num_nodes": nx_graph.number_of_nodes(),
        "num_edges": nx_graph.number_of_edges(),
        "output_path": output_path,
        "min_weight": min_weight,
        "edge_type": edge_type or "all",
        "hide_isolated": hide_isolated,
    }


def main() -> None:
    args = parse_args()
    root = project_root()
    storage_dir = Path(args.storage)
    if not storage_dir.is_absolute():
        storage_dir = root / storage_dir

    storage_dir = storage_root(storage_dir)
    graph_path = _resolve_path(args.graph, store_path("graph", storage_dir))
    entity_path = _resolve_path(args.entities, store_path("entities", storage_dir))
    community_path = _resolve_path(args.communities, store_path("communities", storage_dir))
    output_path = _resolve_path(args.output, root / DEFAULT_OUTPUT)

    try:
        result = build_visualization(
            graph_path=graph_path,
            entity_path=entity_path,
            community_path=community_path,
            output_path=output_path,
            min_weight=args.min_weight,
            edge_type=args.edge_type,
            hide_isolated=args.hide_isolated,
        )
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc

    print("Graph visualization built successfully.")
    print(f"- num_nodes: {result['num_nodes']}")
    print(f"- num_edges: {result['num_edges']}")
    print(f"- min_weight: {result['min_weight']}")
    print(f"- edge_type: {result['edge_type']}")
    print(f"- hide_isolated: {result['hide_isolated']}")
    print(f"- output: {result['output_path']}")


if __name__ == "__main__":
    main()
