from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import networkx as nx

GRAPH_CANDIDATES = [
    Path("data/graph/threat_graph.pkl"),
    Path("data/processed/threat_graph.pkl"),
    Path("data/threat_graph.pkl"),
    Path("graph/threat_graph.pkl"),
]


def load_threat_graph(project_root: Path) -> tuple[nx.Graph | None, str | None]:
    for rel in GRAPH_CANDIDATES:
        path = project_root / rel
        if path.exists():
            with path.open("rb") as f:
                obj = pickle.load(f)
            if isinstance(obj, (nx.Graph, nx.MultiGraph)):
                return obj, str(path)
            if isinstance(obj, dict):
                for key in ("graph", "G", "threat_graph"):
                    if isinstance(obj.get(key), (nx.Graph, nx.MultiGraph)):
                        return obj[key], str(path)
    return None, None


def resolve_seeds(graph: nx.Graph, seed_nodes: list[str]) -> list[str]:
    resolved: list[str] = []
    node_map = {str(n).lower(): n for n in graph.nodes()}

    for raw in seed_nodes:
        s = str(raw).strip()
        if not s:
            continue
        if s in graph:
            resolved.append(s)
        elif s.lower() in node_map:
            resolved.append(node_map[s.lower()])
        else:
            suffix_matches = [
                n for n in graph.nodes()
                if str(n).lower().endswith(f":{s.lower()}") or s.lower() in str(n).lower()
            ]
            resolved.extend(suffix_matches[:5])

    return list(dict.fromkeys(resolved))


def get_neighbors(graph: nx.Graph, node: Any) -> list[str]:
    if node not in graph:
        return []
    nbrs: list[Any] = []
    if graph.is_directed():
        nbrs.extend(graph.successors(node))
        nbrs.extend(graph.predecessors(node))
    else:
        nbrs.extend(graph.neighbors(node))
    return sorted({str(n) for n in nbrs if n != node})


def extract_neighborhood(
    graph: nx.Graph,
    seed_nodes: list[str],
    hops: int = 1,
    max_edges: int = 100,
) -> tuple[nx.Graph, list[dict[str, str]], list[str]]:
    seeds = resolve_seeds(graph, seed_nodes)
    visited = set(seeds)
    frontier = set(seeds)

    for _ in range(max(1, hops)):
        next_frontier = set()
        for n in frontier:
            if n not in graph:
                continue
            if graph.is_directed():
                next_frontier.update(graph.successors(n))
                next_frontier.update(graph.predecessors(n))
            else:
                next_frontier.update(graph.neighbors(n))
        next_frontier -= visited
        visited |= next_frontier
        frontier = next_frontier

    sub = graph.subgraph(visited).copy()
    edges: list[dict[str, str]] = []

    if isinstance(sub, (nx.MultiDiGraph, nx.MultiGraph)):
        for u, v, _, data in sub.edges(keys=True, data=True):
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

    return sub, edges, [str(n) for n in seeds]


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

    net = Network(
        height=f"{height_px}px",
        width="100%",
        directed=sub.is_directed(),
        bgcolor="#111318",
        font_color="#E6EDF3",
    )
    net.barnes_hut(gravity=-2500, central_gravity=0.25, spring_length=140)

    seed_set = set(resolve_seeds(sub, seed_nodes))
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
        size = 28 if node in seed_set else 16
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