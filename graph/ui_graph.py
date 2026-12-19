
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import networkx as nx

GRAPH_CANDIDATES = [
    Path("data/graph/threat_graph.pkl"),
    Path("data/processed/threat_graph.pkl"),
    Path("data/threat_graph.pkl"),
]


def load_threat_graph(project_root: Path) -> nx.MultiDiGraph | nx.Graph | None:
    for rel in GRAPH_CANDIDATES:
        path = project_root / rel
        if path.exists():
            with path.open("rb") as f:
                obj = pickle.load(f)
            if isinstance(obj, (nx.Graph, nx.MultiGraph)):
                return obj
            if isinstance(obj, dict) and "graph" in obj:
                return obj["graph"]
    return None


def _resolve_seeds(graph: nx.Graph, seed_nodes: list[str]) -> list[str]:
    resolved: list[str] = []
    node_map = {str(n).lower(): n for n in graph.nodes()}
    for s in seed_nodes:
        if s in graph:
            resolved.append(s)
        elif str(s).lower() in node_map:
            resolved.append(node_map[str(s).lower()])
        else:
            # Fuzzy fallback for prefixes like CVE-2021-44228 vs VULN:CVE-2021-44228
            matches = [n for n in graph.nodes() if str(s).lower() in str(n).lower()]
            resolved.extend(matches[:3])
    return list(dict.fromkeys(resolved))


def extract_neighborhood(
    graph: nx.Graph,
    seed_nodes: list[str],
    hops: int = 1,
    max_edges: int = 80,
) -> tuple[nx.MultiDiGraph | nx.Graph, list[dict[str, str]]]:
    seeds = _resolve_seeds(graph, seed_nodes)
    visited = set(seeds)
    frontier = set(seeds)

    for _ in range(max(1, hops)):
        next_frontier = set()
        for n in frontier:
            if n not in graph:
                continue
            next_frontier.update(graph.successors(n) if graph.is_directed() else graph.neighbors(n))
            if graph.is_directed():
                next_frontier.update(graph.predecessors(n))
        next_frontier -= visited
        visited |= next_frontier
        frontier = next_frontier

    sub = graph.subgraph(visited).copy()
    edges: list[dict[str, str]] = []

    if isinstance(sub, (nx.MultiDiGraph, nx.MultiGraph)):
        edge_iter = sub.edges(keys=True, data=True)
        for u, v, _, data in edge_iter:
            rel = str(data.get("relation") or data.get("label") or data.get("type") or "RELATED_TO")
            edges.append({"source": str(u), "relation": rel, "target": str(v)})
            if len(edges) >= max_edges:
                break
    else:
        for u, v, data in sub.edges(data=True):
            rel = str(data.get("relation") or data.get("label") or data.get("type") or "RELATED_TO")
            edges.append({"source": str(u), "relation": rel, "target": str(v)})
            if len(edges) >= max_edges:
                break

    return sub, edges


def render_subgraph_html(
    sub: nx.Graph,
    seed_nodes: list[str],
    height_px: int = 460,
) -> str | None:
    try:
        from pyvis.network import Network
    except ImportError:
        return None

    if sub.number_of_nodes() == 0:
        return None

    net = Network(height=f"{height_px}px", width="100%", directed=sub.is_directed(), bgcolor="#111318", font_color="#E6EDF3")
    net.barnes_hut(gravity=-2500, central_gravity=0.25, spring_length=140)

    seed_set = set(_resolve_seeds(sub, seed_nodes))
    color_map = {
        "cve": "#EF4444",
        "vuln": "#EF4444",
        "cwe": "#F59E0B",
        "vendor": "#3B82F6",
        "product": "#38BDF8",
        "mitre": "#A855F7",
        "attack": "#A855F7",
    }

    for node, attrs in sub.nodes(data=True):
        label = str(node)
        prefix = label.split(":", 1)[0].lower()
        color = "#F97316" if node in seed_set else next((c for k, c in color_map.items() if k in prefix), "#22C55E")
        size = 26 if node in seed_set else 16
        title = "<br>".join(f"<b>{k}</b>: {v}" for k, v in attrs.items()) or label
        net.add_node(label, label=label, title=title, color=color, size=size)

    if isinstance(sub, (nx.MultiDiGraph, nx.MultiGraph)):
        for u, v, _, attrs in sub.edges(keys=True, data=True):
            rel = str(attrs.get("relation") or attrs.get("label") or attrs.get("type") or "RELATED_TO")
            net.add_edge(str(u), str(v), label=rel, title=rel, color="#64748B")
    else:
        for u, v, attrs in sub.edges(data=True):
            rel = str(attrs.get("relation") or attrs.get("label") or attrs.get("type") or "RELATED_TO")
            net.add_edge(str(u), str(v), label=rel, title=rel, color="#64748B")

    return net.generate_html(notebook=False)
