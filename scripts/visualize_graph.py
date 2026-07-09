from __future__ import annotations

import argparse
import hashlib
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
        description="Visualize the graph store (stores/graph/graph_store.json) as an interactive HTML graph."
    )
    parser.add_argument("--storage", default="storage", help="Storage directory containing graph artifacts.")
    parser.add_argument("--graph", default="", help="Path to graph_store.json. Defaults to the canonical graph store under the storage layout.")
    parser.add_argument("--entities", default="", help="Path to entity_index.json. Defaults to the canonical entity index under the storage layout.")
    parser.add_argument(
        "--communities",
        default="",
        help="Path to community_store.json. Defaults to the canonical community store under the storage layout if it exists.",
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
    parser.add_argument(
        "--layout",
        choices=["default", "community_clusters"],
        default="default",
        help="Layout algorithm for graph visualization (default or community_clusters).",
    )
    parser.add_argument(
        "--enable_physics",
        action="store_true",
        help="Enable physics simulation in the visualization (default: off for performance).",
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


def _generate_community_color(community_id: str) -> dict[str, str]:
    import hashlib
    h = hashlib.md5(str(community_id).encode("utf-8")).hexdigest()
    hue = int(h, 16) % 360
    return {
        "background": f"hsl({hue}, 85%, 82%)",
        "border": f"hsl({hue}, 80%, 45%)",
        "highlight_background": f"hsl({hue}, 90%, 70%)",
        "highlight_border": f"hsl({hue}, 95%, 35%)",
        "base_color": f"hsl({hue}, 80%, 45%)"
    }


def _inject_sidebar(output_path: Path) -> None:
    content = output_path.read_text(encoding="utf-8")
    
    css_style = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
body {
    font-family: 'Inter', sans-serif !important;
    margin: 0;
    padding: 0;
    overflow: hidden;
}
#mynetwork {
    width: 100% !important;
    height: 100vh !important;
    border: none !important;
    position: absolute;
    top: 0;
    left: 0;
}
.sidebar {
    position: absolute;
    top: 20px;
    left: 20px;
    width: 340px;
    max-height: calc(100% - 40px);
    background: rgba(255, 255, 255, 0.85);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(226, 232, 240, 0.8);
    border-radius: 16px;
    box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.1);
    z-index: 9999;
    overflow-y: auto;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    color: #1f2937;
    display: flex;
    flex-direction: column;
}
.sidebar.collapsed {
    transform: translateX(-380px);
    opacity: 0;
    pointer-events: none;
}
.open-sidebar-btn {
    position: absolute;
    top: 20px;
    left: 20px;
    padding: 10px 18px;
    background: #2563eb;
    color: white;
    border: none;
    border-radius: 10px;
    cursor: pointer;
    z-index: 9998;
    font-weight: 500;
    box-shadow: 0 4px 14px rgba(37, 99, 235, 0.3);
    font-family: 'Inter', sans-serif;
    transition: all 0.2s;
    font-size: 0.9rem;
    display: flex;
    align-items: center;
    gap: 8px;
}
.open-sidebar-btn:hover {
    background: #1d4ed8;
    transform: translateY(-1px);
    box-shadow: 0 6px 18px rgba(37, 99, 235, 0.4);
}
.sidebar-header {
    padding: 20px;
    border-bottom: 1px solid rgba(241, 245, 249, 1);
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.sidebar-header h2 {
    margin: 0;
    font-size: 1.1rem;
    font-weight: 700;
    color: #0f172a;
}
.close-btn {
    font-size: 1.5rem;
    cursor: pointer;
    color: #94a3b8;
    transition: color 0.15s;
    line-height: 1;
}
.close-btn:hover {
    color: #0f172a;
}
.sidebar-section {
    padding: 18px 20px;
    border-bottom: 1px solid rgba(241, 245, 249, 1);
}
.sidebar-section h3 {
    margin: 0 0 12px 0;
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #64748b;
    font-weight: 600;
}
.stats-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
}
.stat-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 10px 4px;
    text-align: center;
    display: flex;
    flex-direction: column;
}
.stat-val {
    font-size: 1.15rem;
    font-weight: 700;
    color: #2563eb;
}
.stat-lbl {
    font-size: 0.65rem;
    color: #64748b;
    margin-top: 2px;
}
select, input[type="text"] {
    width: 100%;
    padding: 10px 12px;
    border: 1px solid #cbd5e1;
    border-radius: 10px;
    background: white;
    font-size: 0.9rem;
    outline: none;
    transition: all 0.2s;
    box-sizing: border-box;
    color: #334155;
    font-family: 'Inter', sans-serif;
}
select:focus, input[type="text"]:focus {
    border-color: #2563eb;
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.1);
}
.checkbox-row {
    display: flex;
    align-items: center;
    margin-top: 10px;
    gap: 8px;
}
.checkbox-row input[type="checkbox"] {
    width: 16px;
    height: 16px;
    cursor: pointer;
}
.checkbox-row label {
    font-size: 0.85rem;
    color: #475569;
    cursor: pointer;
    user-select: none;
}
.search-box {
    position: relative;
}
.suggestions-list {
    position: absolute;
    top: 100%;
    left: 0;
    right: 0;
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    max-height: 200px;
    overflow-y: auto;
    z-index: 10000;
    box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.05);
    margin-top: 4px;
    display: none;
}
.suggestion-item {
    padding: 10px 14px;
    cursor: pointer;
    font-size: 0.85rem;
    transition: background 0.15s;
    border-bottom: 1px solid #f1f5f9;
    color: #334155;
}
.suggestion-item:last-child {
    border-bottom: none;
}
.suggestion-item:hover {
    background: #f1f5f9;
    color: #0f172a;
}
.filter-group {
    display: flex;
    flex-direction: column;
    gap: 8px;
    max-height: 120px;
    overflow-y: auto;
    padding-right: 4px;
}
.filter-item {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 0.85rem;
    color: #475569;
}
.filter-item input[type="checkbox"] {
    width: 15px;
    height: 15px;
    cursor: pointer;
}
.slider-row {
    display: flex;
    align-items: center;
    gap: 12px;
}
.slider-row input[type="range"] {
    flex: 1;
    cursor: pointer;
}
.slider-row span {
    font-size: 0.9rem;
    font-weight: 600;
    color: #0f172a;
    min-width: 32px;
    text-align: right;
}
.btn {
    display: block;
    width: 100%;
    padding: 10px 14px;
    background: #2563eb;
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.2s;
    margin-bottom: 8px;
    font-size: 0.9rem;
    font-family: 'Inter', sans-serif;
    text-align: center;
}
.btn:hover {
    background: #1d4ed8;
}
.btn-secondary {
    background: transparent;
    color: #475569;
    border: 1px solid #cbd5e1;
}
.btn-secondary:hover {
    background: #f8fafc;
    color: #0f172a;
    border-color: #94a3b8;
}
center h1 {
    display: none !important;
}
"""

    sidebar_html = """
<div class="sidebar collapsed" id="controlSidebar">
  <div class="sidebar-header">
    <h2>Trực quan hóa Đồ thị RAG</h2>
    <span class="close-btn" onclick="toggleSidebar()">×</span>
  </div>
  
  <div class="sidebar-section">
    <h3>Thống kê</h3>
    <div class="stats-grid">
      <div class="stat-card"><span class="stat-val" id="nodeCount">0</span><span class="stat-lbl">Nodes</span></div>
      <div class="stat-card"><span class="stat-val" id="edgeCount">0</span><span class="stat-lbl">Edges</span></div>
      <div class="stat-card"><span class="stat-val" id="commCount">0</span><span class="stat-lbl">Cụm</span></div>
    </div>
  </div>

  <div class="sidebar-section">
    <h3>Bộ lọc Cộng đồng</h3>
    <select id="communitySelect" onchange="filterCommunity()">
      <option value="all">-- Hiển thị tất cả --</option>
    </select>
    <div class="checkbox-row">
      <input type="checkbox" id="showNeighbors" checked onchange="filterCommunity()" />
      <label for="showNeighbors">Hiển thị các node liên kết 1-hop</label>
    </div>
  </div>

  <div class="sidebar-section">
    <h3>Tìm kiếm Node</h3>
    <div class="search-box">
      <input type="text" id="nodeSearchInput" placeholder="Nhập tên thực thể..." oninput="searchNode()" />
      <div id="searchSuggestions" class="suggestions-list"></div>
    </div>
  </div>

  <div class="sidebar-section">
    <h3>Bộ lọc Loại thực thể</h3>
    <div id="entityTypeFilters" class="filter-group">
      <!-- Sinh động bằng JS -->
    </div>
  </div>

  <div class="sidebar-section">
    <h3>Ngưỡng trọng số cạnh</h3>
    <div class="slider-row">
      <input type="range" id="weightSlider" min="1" max="10" step="0.5" value="1" oninput="updateWeightThreshold(this.value)" />
      <span id="weightValue">1.0</span>
    </div>
  </div>

  <div class="sidebar-section">
    <h3>Cấu hình Đồ thị</h3>
    <button class="btn" id="physicsToggleBtn" onclick="togglePhysics()">Tắt Physics</button>
    <button class="btn btn-secondary" onclick="resetView()">Reset Khung nhìn</button>
  </div>
</div>
<button class="open-sidebar-btn" id="openSidebarBtn" onclick="toggleSidebar()">☰ Điều khiển</button>
"""

    js_code = """
var originalNodesData = null;
var originalEdgesData = null;
var physicsEnabled = true;

function initCustomControls() {
    if (typeof network === 'undefined' || typeof nodes === 'undefined' || typeof edges === 'undefined') {
        setTimeout(initCustomControls, 100);
        return;
    }
    
    originalNodesData = nodes.get();
    originalEdgesData = edges.get();
    
    document.getElementById('nodeCount').innerText = originalNodesData.length;
    document.getElementById('edgeCount').innerText = originalEdgesData.length;
    
    const communities = new Set();
    const entityTypes = new Set();
    
    originalNodesData.forEach(node => {
        if (node.group !== undefined && node.group !== null && node.group !== 'unknown') {
            communities.add(node.group);
        }
        if (node.type) {
            entityTypes.add(node.type);
        }
    });
    
    const commSelect = document.getElementById('communitySelect');
    const sortedComms = Array.from(communities).sort((a, b) => {
        const countA = originalNodesData.filter(n => n.group == a).length;
        const countB = originalNodesData.filter(n => n.group == b).length;
        return countB - countA;
    });
    
    document.getElementById('commCount').innerText = sortedComms.length;
    
    sortedComms.forEach(comm => {
        const count = originalNodesData.filter(n => n.group == comm).length;
        const opt = document.createElement('option');
        opt.value = comm;
        opt.innerText = `Cộng đồng ${comm} (${count} thực thể)`;
        commSelect.appendChild(opt);
    });
    
    const typeContainer = document.getElementById('entityTypeFilters');
    entityTypes.forEach(type => {
        const div = document.createElement('div');
        div.className = 'filter-item';
        
        const checkbox = document.createElement('input');
        checkbox.type = 'checkbox';
        checkbox.id = 'type_' + type;
        checkbox.value = type;
        checkbox.checked = true;
        checkbox.onchange = applyFilters;
        
        const label = document.createElement('label');
        label.htmlFor = 'type_' + type;
        label.innerText = type || 'Không rõ';
        
        div.appendChild(checkbox);
        div.appendChild(label);
        typeContainer.appendChild(div);
    });
    
    const weights = originalEdgesData.map(e => parseFloat(e.value || 1));
    const minW = weights.length > 0 ? Math.min(...weights) : 1;
    const maxW = weights.length > 0 ? Math.max(...weights) : 10;
    
    const slider = document.getElementById('weightSlider');
    slider.min = minW;
    slider.max = maxW;
    slider.value = minW;
    document.getElementById('weightValue').innerText = Number(minW).toFixed(1);
    
    const configEl = document.querySelector('.vis-configuration-wrapper');
    if (configEl) configEl.style.display = 'none';
    
    const sidebar = document.getElementById('controlSidebar');
    sidebar.classList.remove('collapsed');
}

function toggleSidebar() {
    const sidebar = document.getElementById('controlSidebar');
    sidebar.classList.toggle('collapsed');
}

function togglePhysics() {
    physicsEnabled = !physicsEnabled;
    network.setOptions({ physics: { enabled: physicsEnabled } });
    
    const btn = document.getElementById('physicsToggleBtn');
    if (physicsEnabled) {
        btn.innerText = 'Tắt Physics';
        btn.classList.remove('btn-secondary');
    } else {
        btn.innerText = 'Bật Physics';
        btn.classList.add('btn-secondary');
    }
}

function resetView() {
    network.fit({ animation: true });
}

function searchNode() {
    const input = document.getElementById('nodeSearchInput').value.toLowerCase();
    const suggestions = document.getElementById('searchSuggestions');
    suggestions.innerHTML = '';
    
    if (!input) {
        suggestions.style.display = 'none';
        return;
    }
    
    const matches = originalNodesData.filter(n => 
        (n.label && n.label.toLowerCase().includes(input)) || 
        (n.id && n.id.toLowerCase().includes(input))
    ).slice(0, 10);
    
    if (matches.length > 0) {
        suggestions.style.display = 'block';
        matches.forEach(node => {
            const div = document.createElement('div');
            div.className = 'suggestion-item';
            div.innerText = node.label || node.id;
            div.onclick = () => {
                document.getElementById('nodeSearchInput').value = node.label || node.id;
                suggestions.style.display = 'none';
                
                const commSelect = document.getElementById('communitySelect');
                if (commSelect.value !== 'all') {
                    commSelect.value = 'all';
                    applyFilters();
                }
                
                nodes.update({ id: node.id, hidden: false });
                
                network.focus(node.id, {
                    scale: 1.4,
                    animation: {
                        duration: 800,
                        easingFunction: 'easeInOutQuad'
                    }
                });
                network.selectNodes([node.id]);
            };
            suggestions.appendChild(div);
        });
    } else {
        suggestions.style.display = 'none';
    }
}

document.addEventListener('click', function(e) {
    if (e.target.id !== 'nodeSearchInput') {
        const sug = document.getElementById('searchSuggestions');
        if (sug) sug.style.display = 'none';
    }
});

function applyFilters() {
    const commVal = document.getElementById('communitySelect').value;
    const showNeighbors = document.getElementById('showNeighbors').checked;
    const minWeight = parseFloat(document.getElementById('weightSlider').value);
    
    const activeTypes = new Set();
    document.querySelectorAll('#entityTypeFilters input[type="checkbox"]').forEach(cb => {
        if (cb.checked) activeTypes.add(cb.value);
    });
    
    let visibleNodeIds = new Set();
    
    if (commVal === 'all') {
        originalNodesData.forEach(n => {
            if (!n.type || activeTypes.has(n.type)) {
                visibleNodeIds.add(n.id);
            }
        });
    } else {
        const commNodes = originalNodesData.filter(n => n.group == commVal && (!n.type || activeTypes.has(n.type)));
        commNodes.forEach(n => visibleNodeIds.add(n.id));
        
        if (showNeighbors) {
            originalEdgesData.forEach(e => {
                const sVisible = visibleNodeIds.has(e.from);
                const tVisible = visibleNodeIds.has(e.to);
                
                if (sVisible) {
                    const targetNode = originalNodesData.find(n => n.id == e.to);
                    if (targetNode && (!targetNode.type || activeTypes.has(targetNode.type))) {
                        visibleNodeIds.add(e.to);
                    }
                }
                if (tVisible) {
                    const sourceNode = originalNodesData.find(n => n.id == e.from);
                    if (sourceNode && (!sourceNode.type || activeTypes.has(sourceNode.type))) {
                        visibleNodeIds.add(e.from);
                    }
                }
            });
        }
    }
    
    const nodeUpdates = originalNodesData.map(n => {
        return {
            id: n.id,
            hidden: !visibleNodeIds.has(n.id)
        };
    });
    nodes.update(nodeUpdates);
    
    const edgeUpdates = originalEdgesData.map(e => {
        const weight = parseFloat(e.value || 1);
        const shouldShow = visibleNodeIds.has(e.from) && visibleNodeIds.has(e.to) && weight >= minWeight;
        return {
            id: e.id,
            hidden: !shouldShow
        };
    });
    edges.update(edgeUpdates);
}

function filterCommunity() {
    applyFilters();
    setTimeout(() => {
        network.fit({ animation: true });
    }, 200);
}

function updateWeightThreshold(val) {
    document.getElementById('weightValue').innerText = parseFloat(val).toFixed(1);
    applyFilters();
}

setTimeout(initCustomControls, 500);
"""

    content = content.replace("</head>", f"<style>{css_style}</style></head>")
    content = content.replace("<body>", f"<body>{sidebar_html}")
    content = content.replace("</body>", f"<script type=\"text/javascript\">{js_code}</script></body>")
    output_path.write_text(content, encoding="utf-8")


def build_visualization(
    graph_path: Path,
    entity_path: Path,
    community_path: Path,
    output_path: Path,
    min_weight: float,
    edge_type: str = "",
    hide_isolated: bool = False,
    layout: str = "default",
    enable_physics: bool = False,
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
    
    node_to_community = {}
    for community in communities:
        comm_id = str(community.get("community_id") or "").strip()
        if not comm_id:
            continue
        for entity_id in community.get("entity_ids", []) or []:
            key = str(entity_id).strip()
            if key and key not in node_to_community:
                node_to_community[key] = comm_id

    nx_graph = _build_networkx_graph(
        graph_store,
        min_weight=min_weight,
        edge_type=edge_type,
        hide_isolated=hide_isolated,
    )

    network = Network(
        height="100vh",
        width="100%",
        bgcolor="#ffffff",
        font_color="#0f172a",
        notebook=False,
        directed=True,
    )
    
    network.barnes_hut(
        gravity=-3000,
        central_gravity=0.12,
        spring_length=150,
        spring_strength=0.03,
        damping=0.15
    )
    network.toggle_physics(enable_physics)

    from collections import defaultdict
    
    use_cluster_layout = (layout == "community_clusters")
    community_centers = {}
    community_counts = defaultdict(int)
    
    if use_cluster_layout:
        import math
        node_groups = []
        for node_id in nx_graph.nodes():
            group = node_to_community.get(str(node_id)) or str(nx_graph.nodes[node_id].get("type") or "unknown")
            node_groups.append(group)
            
        unique_groups = list(set(node_groups))
        num_groups = len(unique_groups)
        
        large_radius = 800 + num_groups * 50
        for idx, g in enumerate(unique_groups):
            angle = (2 * math.pi * idx) / num_groups
            community_centers[g] = (
                large_radius * math.cos(angle),
                large_radius * math.sin(angle)
            )

    for node_id, node_data in nx_graph.nodes(data=True):
        group = node_to_community.get(str(node_id)) or str(node_data.get("type") or "unknown")
        comm_colors = _generate_community_color(group)
        
        node_kwargs = {
            "label": str(node_data.get("label") or entity_records.get(node_id, {}).get("name") or node_id),
            "title": _node_tooltip(str(node_id), dict(node_data), entity_records, communities_by_entity),
            "size": _node_size(str(node_id), nx_graph, dict(node_data)),
            "group": group,
            "color": {
                "background": comm_colors["background"],
                "border": comm_colors["border"],
                "highlight": {
                    "background": comm_colors["highlight_background"],
                    "border": comm_colors["highlight_border"]
                },
                "hover": {
                    "background": comm_colors["highlight_background"],
                    "border": comm_colors["highlight_border"]
                }
            }
        }
        
        if use_cluster_layout:
            center_x, center_y = community_centers.get(group, (0, 0))
            count = community_counts[group]
            community_counts[group] += 1
            
            small_radius = 220
            small_angle = count * 0.5
            radius_offset = (count // 6) * 55
            
            node_kwargs["x"] = center_x + (small_radius + radius_offset) * math.cos(small_angle)
            node_kwargs["y"] = center_y + (small_radius + radius_offset) * math.sin(small_angle)
            
        node_kwargs["physics"] = True
        network.add_node(node_id, **node_kwargs)

    for edge_index, (source_id, target_id, edge_data) in enumerate(nx_graph.edges(data=True), start=1):
        weight = float(edge_data.get("weight", 1) or 1)
        relation = str(edge_data.get("relation") or "")
        
        source_comm = node_to_community.get(str(source_id))
        target_comm = node_to_community.get(str(target_id))
        
        edge_kwargs = {
            "id": str(edge_data.get("id") or f"edge_{edge_index:05d}"),
            "label": relation,
            "title": _edge_tooltip(dict(edge_data)),
            "width": max(1.0, weight * 0.6),
            "value": weight,
        }
        
        if source_comm and target_comm and source_comm == target_comm:
            comm_colors = _generate_community_color(source_comm)
            edge_kwargs["color"] = {
                "color": comm_colors["base_color"],
                "opacity": 0.65,
                "highlight": comm_colors["highlight_border"],
                "hover": comm_colors["highlight_border"],
                "inherit": False
            }
            edge_kwargs["length"] = 80
        else:
            edge_kwargs["color"] = {
                "color": "#cbd5e1",
                "opacity": 0.25,
                "highlight": "#475569",
                "hover": "#475569",
                "inherit": False
            }
            edge_kwargs["dashes"] = True
            edge_kwargs["width"] = min(1.0, weight * 0.3)
            edge_kwargs["length"] = 450
            
        network.add_edge(source_id, target_id, **edge_kwargs)

    ensure_dir(output_path.parent)
    network.write_html(str(output_path), notebook=False, open_browser=False)
    
    try:
        _inject_sidebar(output_path)
    except Exception as e:
        print(f"[Warning] Failed to inject sidebar: {e}")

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
            layout=args.layout,
            enable_physics=args.enable_physics,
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
