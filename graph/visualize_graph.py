from __future__ import annotations

import argparse
import sys
from pathlib import Path

import networkx as nx
from pyvis.network import Network

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from graph.graph_builder import DEFAULT_GRAPH_PATH, load_threat_graph

TYPE_COLORS = {
    "cve": "#ef4444",        # red
    "weakness": "#f59e0b",   # amber
    "product": "#3b82f6",    # blue
    "vendor": "#6366f1",     # indigo
    "technique": "#10b981",  # emerald
    "tactic": "#8b5cf6",     # violet
}


def build_subgraph_html(
    start_node: str = "CVE-2021-44228",
    hops: int = 2,
    max_nodes: int = 60,
    graph_path: Path = DEFAULT_GRAPH_PATH,
    output_html: Path = Path("data/processed/graph_preview.html"),
) -> Path:
    full_graph = load_threat_graph(graph_path)
    if start_node not in full_graph:
        raise ValueError(f"Node '{start_node}' not found in graph.")

    # BFS over undirected view so we see both outgoing and incoming connections
    undirected = full_graph.to_undirected(as_view=True)
    visited = {start_node}
    frontier = [(0, start_node)]

    while frontier and len(visited) < max_nodes:
        depth, node = frontier.pop(0)
        if depth >= hops:
            continue
        for nbr in undirected.neighbors(node):
            if nbr not in visited:
                visited.add(nbr)
                frontier.append((depth + 1, nbr))
                if len(visited) >= max_nodes:
                    break

    sub = full_graph.subgraph(visited)
    net = Network(height="750px", width="100%", directed=True, bgcolor="#0f172a", font_color="#e2e8f0")
    net.force_atlas_2based(gravity=-40, central_gravity=0.01, spring_length=120)

    for node_id, attrs in sub.nodes(data=True):
        ntype = attrs.get("type", "unknown")
        label = attrs.get("label") or node_id
        color = TYPE_COLORS.get(ntype, "#94a3b8")
        size = 28 if node_id == start_node else 18
        net.add_node(
            node_id,
            label=label if len(label) <= 32 else label[:29] + "...",
            title=f"{node_id} (type: {ntype})",
            color=color,
            size=size,
        )

    for src, dst, data in sub.edges(data=True):
        rel = data.get("relation", "RELATED")
        net.add_edge(src, dst, label=rel, title=rel, color="#64748b", arrows="to")

    output_html.parent.mkdir(parents=True, exist_ok=True)
    net.save_graph(str(output_html))
    return output_html


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize a SentinelGraph subgraph as interactive HTML")
    parser.add_argument("-n", "--node", default="CVE-2021-44228", help="Center node ID")
    parser.add_argument("--hops", type=int, default=2, help="Number of hops from center node")
    parser.add_argument("--max-nodes", type=int, default=60, help="Cap nodes to keep view readable")
    args = parser.parse_args()

    out = build_subgraph_html(start_node=args.node, hops=args.hops, max_nodes=args.max_nodes)
    print(f"Saved interactive graph to {out}")
