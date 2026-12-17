from __future__ import annotations
import pickle
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import networkx as nx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from graph.entity_extractor import extract_entities_and_relations, load_source_records

DEFAULT_GRAPH_PATH = Path("data/processed/threat_graph.pkl")


def build_threat_graph(
    records: list[dict[str, Any]] | None = None,
    output_path: Path = DEFAULT_GRAPH_PATH,
) -> nx.MultiDiGraph:
    if records is None:
        records = load_source_records()

    graph = nx.MultiDiGraph()
    seen_edges: set[tuple[str, str, str]] = set()

    for rec in records:
        nodes, edges = extract_entities_and_relations(rec)
        for node_id, attrs in nodes:
            if not graph.has_node(node_id):
                graph.add_node(node_id, **attrs)
            else:
                existing = graph.nodes[node_id]
                for k, v in attrs.items():
                    if k not in existing or existing[k] in (None, ""):
                        existing[k] = v

        for src, dst, rel, attrs in edges:
            dedup_key = (src, dst, rel)
            if dedup_key in seen_edges:
                continue
            seen_edges.add(dedup_key)
            graph.add_edge(src, dst, relation=rel, **attrs)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as f:
        pickle.dump(graph, f)

    return graph


def load_threat_graph(graph_path: Path = DEFAULT_GRAPH_PATH) -> nx.MultiDiGraph:
    with graph_path.open("rb") as f:
        return pickle.load(f)


def traverse_neighbors(
    graph: nx.MultiDiGraph,
    start_node: str,
    hops: int = 2,
) -> list[tuple[int, str, str, str]]:
    """Breadth-first traversal returning (depth, current_node, relation, next_node)."""
    if start_node not in graph:
        return []

    visited = {start_node}
    frontier = [(0, start_node)]
    paths: list[tuple[int, str, str, str]] = []

    while frontier:
        depth, node = frontier.pop(0)
        if depth >= hops:
            continue

        for _, nxt, data in graph.out_edges(node, data=True):
            rel = data.get("relation", "RELATED")
            paths.append((depth + 1, node, rel, nxt))
            if nxt not in visited:
                visited.add(nxt)
                frontier.append((depth + 1, nxt))

    return paths


if __name__ == "__main__":
    g = build_threat_graph()
    type_counts = Counter(attrs.get("type", "unknown") for _, attrs in g.nodes(data=True))
    rel_counts = Counter(data.get("relation", "unknown") for _, _, data in g.edges(data=True))

    print(f"Built graph -> Nodes: {g.number_of_nodes()} | Edges: {g.number_of_edges()}")
    print("Node types:", dict(type_counts))
    print("Edge relations:", dict(rel_counts))

    sample_start = "CVE-2021-44228" if g.has_node("CVE-2021-44228") else next(iter(g.nodes), None)
    if sample_start:
        print(f"\n2-hop traversal from {sample_start}:")
        for depth, src, rel, dst in traverse_neighbors(g, sample_start, hops=2):
            print(f"  Hop {depth}: {src} --[{rel}]--> {dst}")
