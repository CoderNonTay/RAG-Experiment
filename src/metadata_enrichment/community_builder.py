from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import networkx as nx

from ..common.tokenizer import entity_keys as _entity_keys
from ..common.storage_paths import store_path, storage_root, trace_path
from ..common.utils import ensure_dir, load_json, save_json, shorten_text


def community_artifact_paths(storage_dir: str | Path) -> dict[str, Path]:
    root = storage_root(storage_dir)
    return {
        "storage_dir": root,
        "graph_store": store_path("graph", root),
        "entity_index": store_path("entities", root),
        "chunk_store": store_path("chunks", root),
        "metadata_store": store_path("metadata", root),
        "community_store": store_path("communities", root),
        "trace": trace_path("community_build_trace.jsonl", root),
    }


def _load_json_list(path: Path) -> list[dict[str, Any]]:
    data = load_json(path, default=None)
    if data is None:
        raise FileNotFoundError(f"Missing input file: {path}")
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array in {path}")
    return [record for record in data if isinstance(record, dict)]


def _load_graph_store(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    data = load_json(path, default=None)
    if data is None:
        raise FileNotFoundError(f"Missing input file: {path}")
    if not isinstance(data, dict):
        raise ValueError(f"Expected graph_store.json to be an object with nodes and edges: {path}")

    nodes = data.get("nodes", [])
    edges = data.get("edges", [])
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise ValueError("graph_store.json must contain array fields: nodes, edges.")
    return [node for node in nodes if isinstance(node, dict)], [edge for edge in edges if isinstance(edge, dict)]


def _dedupe_sorted(values: set[str]) -> list[str]:
    return sorted(value for value in values if value)


def _build_graph(nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> nx.Graph:
    graph = nx.Graph()
    for node in nodes:
        node_id = str(node.get("id") or "").strip()
        if not node_id:
            continue
        graph.add_node(
            node_id,
            label=str(node.get("label") or node_id).strip(),
            type=str(node.get("type") or "unknown").strip() or "unknown",
            frequency=int(node.get("frequency") or 0),
        )

    for edge in edges:
        source_id = str(edge.get("source_id") or "").strip()
        target_id = str(edge.get("target_id") or "").strip()
        if not source_id or not target_id or source_id == target_id:
            continue
        if source_id not in graph or target_id not in graph:
            continue
        weight = float(edge.get("weight") or 1.0)
        if graph.has_edge(source_id, target_id):
            graph[source_id][target_id]["weight"] += weight
            graph[source_id][target_id]["edge_records"] += 1
        else:
            graph.add_edge(source_id, target_id, weight=weight, edge_records=1)
    return graph


def _build_entity_lookup(entity_records: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    entity_by_id: dict[str, dict[str, Any]] = {}
    entity_name_to_id: dict[str, str] = {}
    for record in entity_records:
        entity_id = str(record.get("entity_id") or record.get("id") or "").strip()
        name = str(record.get("name") or record.get("label") or "").strip()
        if not entity_id:
            continue
        entity_by_id[entity_id] = record
        for key in _entity_keys(name):
            entity_name_to_id.setdefault(key, entity_id)
    return entity_by_id, entity_name_to_id


def _fallback_communities(
    graph: nx.Graph,
    metadata_records: list[dict[str, Any]],
    entity_name_to_id: dict[str, str],
) -> tuple[list[set[str]], str]:
    groups: dict[str, set[str]] = {}
    method = "fallback_main_topic"

    for record in metadata_records:
        metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
        main_topic = str(metadata.get("main_topic") or "").strip()
        doc_id = str(record.get("doc_id") or "").strip()
        group_key = main_topic or doc_id
        if not group_key:
            continue

        group = groups.setdefault(group_key, set())
        entities = metadata.get("entities", [])
        if not isinstance(entities, list):
            continue
        for entity in entities:
            if not isinstance(entity, dict):
                continue
            for key in _entity_keys(entity.get("name")):
                entity_id = entity_name_to_id.get(key)
                if entity_id and entity_id in graph:
                    group.add(entity_id)

    groups = {key: values for key, values in groups.items() if values}
    if not groups:
        method = "fallback_doc_id"
        for node_id in graph.nodes:
            doc_ids = graph.nodes[node_id].get("doc_ids", [])
            doc_id = str(doc_ids[0]) if doc_ids else "unknown"
            groups.setdefault(doc_id, set()).add(str(node_id))

    seen: set[str] = set()
    communities: list[set[str]] = []
    for entity_ids in groups.values():
        cleaned = {entity_id for entity_id in entity_ids if entity_id in graph and entity_id not in seen}
        if not cleaned:
            continue
        seen.update(cleaned)
        communities.append(cleaned)

    remaining = {str(node_id) for node_id in graph.nodes if str(node_id) not in seen}
    if remaining:
        communities.append(remaining)
    return communities, method


def _partition_graph(graph: nx.Graph) -> tuple[list[set[str]], str]:
    try:
        import igraph as ig
        import leidenalg as la

        node_list = list(graph.nodes())
        node_index = {node_id: idx for idx, node_id in enumerate(node_list)}
        ig_graph = ig.Graph(directed=False)
        ig_graph.add_vertices(len(node_list))

        ig_edges = []
        weights = []
        for source, target, data in graph.edges(data=True):
            ig_edges.append((node_index[source], node_index[target]))
            weights.append(float(data.get("weight", 1.0)))

        ig_graph.add_edges(ig_edges)
        ig_graph.es["weight"] = weights
        partition = la.find_partition(
            ig_graph,
            la.ModularityVertexPartition,
            weights=ig_graph.es["weight"],
            seed=42,
        )
        communities = [
            {str(node_list[vertex_idx]) for vertex_idx in cluster}
            for cluster in partition
            if cluster
        ]
        if not communities:
            raise RuntimeError("Leiden algorithm returned empty communities")
        return communities, "leiden"
    except ImportError:
        detected = nx.community.louvain_communities(graph, weight="weight", seed=42)
        communities = [set(str(entity_id) for entity_id in community) for community in detected if community]
        if not communities:
            raise RuntimeError("louvain_communities returned no communities")
        return communities, "louvain"


def _hierarchical_partitions(
    graph: nx.Graph,
    max_level: int = 2,
    min_entities_to_split: int = 12,
) -> tuple[list[dict[str, Any]], str, list[dict[str, Any]]]:
    events: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    method = ""
    counter = 0

    def next_temp_id() -> str:
        nonlocal counter
        counter += 1
        return f"community_tmp_{counter:04d}"

    def visit(entity_ids: set[str], level: int, parent_id: str | None) -> None:
        nonlocal method
        temp_id = next_temp_id()
        records.append(
            {
                "temp_id": temp_id,
                "parent_temp_id": parent_id,
                "level": level,
                "entity_ids": entity_ids,
            }
        )

        if level >= max_level or len(entity_ids) < min_entities_to_split:
            return

        subgraph = graph.subgraph(entity_ids).copy()
        if subgraph.number_of_edges() < 1:
            return

        try:
            child_partitions, partition_method = _partition_graph(subgraph)
        except Exception as exc:
            events.append(
                {
                    "event": "warning",
                    "reason": "hierarchical_partition_failed",
                    "level": level + 1,
                    "parent_temp_id": temp_id,
                    "error": str(exc),
                }
            )
            return

        method = method or partition_method
        meaningful_children = [child for child in child_partitions if child and child != entity_ids]
        if len(meaningful_children) <= 1:
            return

        for child in meaningful_children:
            visit(child, level + 1, temp_id)

    top_partitions, top_method = _partition_graph(graph)
    method = top_method
    for partition in top_partitions:
        if partition:
            visit(partition, 0, None)

    return records, f"hierarchical_{method}", events


def _detect_communities(
    graph: nx.Graph,
    metadata_records: list[dict[str, Any]],
    entity_name_to_id: dict[str, str],
) -> tuple[list[dict[str, Any]], str, list[dict[str, Any]]]:
    events: list[dict[str, Any]] = []
    if graph.number_of_nodes() < 2 or graph.number_of_edges() < 1:
        communities, method = _fallback_communities(graph, metadata_records, entity_name_to_id)
        events.append(
            {
                "event": "warning",
                "reason": "graph_too_small_for_modularity",
                "fallback_method": method,
                "num_nodes": graph.number_of_nodes(),
                "num_edges": graph.number_of_edges(),
            }
        )
        records = [
            {
                "temp_id": f"community_tmp_{index:04d}",
                "parent_temp_id": None,
                "level": 0,
                "entity_ids": entity_ids,
            }
            for index, entity_ids in enumerate(communities, start=1)
        ]
        return records, method, events

    try:
        print("[Tiến trình] Đang phân cụm cộng đồng phân cấp theo Leiden/Louvain...", flush=True)
        records, method, partition_events = _hierarchical_partitions(graph)
        events.extend(partition_events)
        if not records:
            raise RuntimeError("hierarchical partition returned no communities")
        return records, method, events
    except ImportError as exc:
        communities, method = _fallback_communities(graph, metadata_records, entity_name_to_id)
        events.append(
            {
                "event": "warning",
                "reason": "community_libraries_missing",
                "error": str(exc),
                "fallback_method": method,
            }
        )
    except Exception as exc:
        communities, method = _fallback_communities(graph, metadata_records, entity_name_to_id)
        events.append(
            {
                "event": "warning",
                "reason": "community_detection_failed",
                "error": str(exc),
                "fallback_method": method,
            }
        )

    records = [
        {
            "temp_id": f"community_tmp_{index:04d}",
            "parent_temp_id": None,
            "level": 0,
            "entity_ids": entity_ids,
        }
        for index, entity_ids in enumerate(communities, start=1)
    ]
    return records, method, events


def _community_chunk_doc_ids(
    entity_ids: set[str],
    entity_by_id: dict[str, dict[str, Any]],
    edge_records: list[dict[str, Any]],
    chunk_by_id: dict[str, dict[str, Any]],
) -> tuple[list[str], list[str]]:
    chunk_ids: set[str] = set()
    doc_ids: set[str] = set()
    for entity_id in entity_ids:
        entity = entity_by_id.get(entity_id, {})
        chunk_ids.update(str(chunk_id) for chunk_id in entity.get("chunk_ids", []) or [] if str(chunk_id))
        doc_ids.update(str(doc_id) for doc_id in entity.get("doc_ids", []) or [] if str(doc_id))

    for edge in edge_records:
        if str(edge.get("source_id")) in entity_ids and str(edge.get("target_id")) in entity_ids:
            chunk_ids.update(str(chunk_id) for chunk_id in edge.get("chunk_ids", []) or [] if str(chunk_id))
            if edge.get("chunk_id"):
                chunk_ids.add(str(edge["chunk_id"]))

    for chunk_id in chunk_ids:
        chunk = chunk_by_id.get(chunk_id)
        if chunk and chunk.get("doc_id"):
            doc_ids.add(str(chunk["doc_id"]))

    return _dedupe_sorted(chunk_ids), _dedupe_sorted(doc_ids)


def _top_entities(entity_ids: set[str], graph: nx.Graph, entity_by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    subgraph = graph.subgraph(entity_ids)
    rows: list[dict[str, Any]] = []
    for entity_id in entity_ids:
        node = graph.nodes[entity_id]
        entity = entity_by_id.get(entity_id, {})
        weighted_degree = float(subgraph.degree(entity_id, weight="weight"))
        frequency = int(node.get("frequency") or entity.get("mention_count") or 0)
        rows.append(
            {
                "id": entity_id,
                "label": str(node.get("label") or entity.get("name") or entity_id),
                "type": str(node.get("type") or entity.get("type") or "unknown"),
                "frequency": frequency,
                "degree": round(weighted_degree, 3),
            }
        )

    rows.sort(key=lambda row: (-float(row["degree"]), -int(row["frequency"]), str(row["label"]).casefold()))
    return rows[:10]


def _label_from_metadata(chunk_ids: list[str], metadata_by_chunk: dict[str, dict[str, Any]]) -> str:
    topic_counts: Counter[str] = Counter()
    for chunk_id in chunk_ids:
        record = metadata_by_chunk.get(chunk_id, {})
        metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
        main_topic = str(metadata.get("main_topic") or "").strip()
        if main_topic:
            topic_counts[main_topic] += 1
    if not topic_counts:
        return ""
    return shorten_text(topic_counts.most_common(1)[0][0], 90)


def _community_label(top_entities: list[dict[str, Any]], chunk_ids: list[str], metadata_by_chunk: dict[str, dict[str, Any]]) -> str:
    metadata_label = _label_from_metadata(chunk_ids, metadata_by_chunk)
    if metadata_label:
        return metadata_label
    labels = [str(entity.get("label") or "").strip() for entity in top_entities[:3] if entity.get("label")]
    return " / ".join(labels) if labels else "Untitled community"


def _community_record(
    community_number: int,
    entity_ids: set[str],
    method: str,
    graph: nx.Graph,
    entity_by_id: dict[str, dict[str, Any]],
    edge_records: list[dict[str, Any]],
    chunk_by_id: dict[str, dict[str, Any]],
    metadata_by_chunk: dict[str, dict[str, Any]],
    level: int = 0,
    parent_temp_id: str | None = None,
    temp_id: str | None = None,
) -> dict[str, Any]:
    chunk_ids, doc_ids = _community_chunk_doc_ids(entity_ids, entity_by_id, edge_records, chunk_by_id)
    top_entities = _top_entities(entity_ids, graph, entity_by_id)
    internal_edge_count = sum(
        1
        for edge in edge_records
        if str(edge.get("source_id")) in entity_ids and str(edge.get("target_id")) in entity_ids
    )
    return {
        "community_id": f"community_{community_number:03d}",
        "temp_id": temp_id or f"community_tmp_{community_number:04d}",
        "parent_temp_id": parent_temp_id,
        "parent_community_id": None,
        "level": level,
        "entity_ids": sorted(entity_ids),
        "doc_ids": doc_ids,
        "chunk_ids": chunk_ids,
        "top_entities": top_entities,
        "edge_count": internal_edge_count,
        "method": method,
        "label": _community_label(top_entities, chunk_ids, metadata_by_chunk),
    }


def _write_trace(path: Path, events: list[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as file:
        for event in events:
            file.write(json.dumps(event, ensure_ascii=False) + "\n")


def _summary(community_store: list[dict[str, Any]], method: str, graph: nx.Graph) -> dict[str, Any]:
    return {
        "num_communities": len(community_store),
        "method": method,
        "num_graph_nodes": graph.number_of_nodes(),
        "num_graph_edges": graph.number_of_edges(),
        "communities": [
            {
                "community_id": community["community_id"],
                "parent_community_id": community.get("parent_community_id"),
                "level": community.get("level", 0),
                "label": community["label"],
                "num_entities": len(community["entity_ids"]),
                "num_chunks": len(community["chunk_ids"]),
                "top_entities": [entity["label"] for entity in community["top_entities"][:5]],
                "edge_count": community["edge_count"],
            }
            for community in community_store
        ],
    }


def build_community_artifacts(storage_dir: str | Path | None = None) -> dict[str, Any]:
    root = storage_root(storage_dir)
    paths = community_artifact_paths(root)

    nodes, edges = _load_graph_store(paths["graph_store"])
    entity_records = _load_json_list(paths["entity_index"])
    chunk_records = _load_json_list(paths["chunk_store"])
    metadata_records = _load_json_list(paths["metadata_store"])

    entity_by_id, entity_name_to_id = _build_entity_lookup(entity_records)
    chunk_by_id = {
        str(chunk.get("chunk_id") or "").strip(): chunk
        for chunk in chunk_records
        if str(chunk.get("chunk_id") or "").strip()
    }
    metadata_by_chunk = {
        str(record.get("chunk_id") or "").strip(): record
        for record in metadata_records
        if str(record.get("chunk_id") or "").strip()
    }

    graph = _build_graph(nodes, edges)
    for entity_id in graph.nodes:
        entity = entity_by_id.get(str(entity_id), {})
        graph.nodes[entity_id]["doc_ids"] = list(entity.get("doc_ids", []) or [])

    communities, method, trace_events = _detect_communities(graph, metadata_records, entity_name_to_id)
    try:
        from tqdm import tqdm
        has_tqdm = True
    except ImportError:
        has_tqdm = False

    print(f"[Tiến trình] Bắt đầu xây dựng dữ liệu chi tiết cho {len(communities)} cộng đồng phân cấp...", flush=True)
    community_store = []

    if has_tqdm:
        for index, community_seed in tqdm(enumerate(communities, start=1), total=len(communities), desc="Xây dựng cộng đồng", unit="cụm"):
            record = _community_record(
                community_number=index,
                entity_ids=set(community_seed["entity_ids"]),
                method=method,
                graph=graph,
                entity_by_id=entity_by_id,
                edge_records=edges,
                chunk_by_id=chunk_by_id,
                metadata_by_chunk=metadata_by_chunk,
                level=int(community_seed.get("level", 0)),
                parent_temp_id=community_seed.get("parent_temp_id"),
                temp_id=community_seed.get("temp_id"),
            )
            community_store.append(record)
    else:
        import time
        start_time = time.time()
        total_comm = len(communities)
        for index, community_seed in enumerate(communities, start=1):
            record = _community_record(
                community_number=index,
                entity_ids=set(community_seed["entity_ids"]),
                method=method,
                graph=graph,
                entity_by_id=entity_by_id,
                edge_records=edges,
                chunk_by_id=chunk_by_id,
                metadata_by_chunk=metadata_by_chunk,
                level=int(community_seed.get("level", 0)),
                parent_temp_id=community_seed.get("parent_temp_id"),
                temp_id=community_seed.get("temp_id"),
            )
            community_store.append(record)
            if index % max(1, total_comm // 10) == 0 or index == total_comm:
                elapsed = time.time() - start_time
                avg_time = elapsed / index if index > 0 else 0
                eta = avg_time * (total_comm - index)
                print(f"-> Đã xây dựng {index}/{total_comm} cộng đồng ({index/total_comm*100:.1f}%) | ETA: {eta:.1f}s", flush=True)
    community_store.sort(
        key=lambda community: (
            int(community.get("level", 0)),
            -len(community["entity_ids"]),
            -int(community["edge_count"]),
            str(community["label"]).casefold(),
        )
    )
    temp_to_final_id: dict[str, str] = {}
    for index, community in enumerate(community_store, start=1):
        community["community_id"] = f"community_{index:03d}"
        temp_to_final_id[str(community.get("temp_id") or "")] = community["community_id"]
    for community in community_store:
        parent_temp_id = str(community.get("parent_temp_id") or "")
        community["parent_community_id"] = temp_to_final_id.get(parent_temp_id) if parent_temp_id else None

    save_json(paths["community_store"], community_store)

    summary = _summary(community_store, method, graph)
    trace_events = [
        {
            "event": "community_build_started",
            "input_graph_nodes": graph.number_of_nodes(),
            "input_graph_edges": graph.number_of_edges(),
        },
        *trace_events,
        *(
            {
                "event": "community_created",
                "community_id": community["community_id"],
                "parent_community_id": community.get("parent_community_id"),
                "level": community.get("level", 0),
                "label": community["label"],
                "entity_count": len(community["entity_ids"]),
                "chunk_count": len(community["chunk_ids"]),
                "edge_count": community["edge_count"],
                "method": community["method"],
            }
            for community in community_store
        ),
        {"event": "community_build_completed", **summary},
    ]
    _write_trace(paths["trace"], trace_events)

    return {
        "paths": paths,
        "community_store": community_store,
        **summary,
    }
