from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

import networkx as nx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from graph.graph_builder import DEFAULT_GRAPH_PATH, load_threat_graph

CVE_RE = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.IGNORECASE)
TECHNIQUE_RE = re.compile(r"\bT\d{4}(?:\.\d{3})?\b")
CWE_RE = re.compile(r"\bCWE-\d+\b", re.IGNORECASE)


def find_seed_nodes(
    graph: nx.MultiDiGraph,
    query: str,
    max_seeds: int = 5,
) -> list[str]:
    seeds: list[str] = []

    for m in CVE_RE.findall(query):
        node_id = m.upper()
        if node_id in graph and node_id not in seeds:
            seeds.append(node_id)

    for m in TECHNIQUE_RE.findall(query):
        node_id = m.strip()
        if node_id in graph and node_id not in seeds:
            seeds.append(node_id)

    for m in CWE_RE.findall(query):
        node_id = m.upper()
        if node_id in graph and node_id not in seeds:
            seeds.append(node_id)

    if len(seeds) < max_seeds:
        q_lower = query.lower()
        for node_id, attrs in graph.nodes(data=True):
            label = str(attrs.get("label") or "").strip()
            ntype = attrs.get("type")
            if ntype in {"product", "vendor", "tactic"} and len(label) >= 3:
                if label.lower() in q_lower and node_id not in seeds:
                    seeds.append(node_id)
                    if len(seeds) >= max_seeds:
                        break

    return seeds[:max_seeds]


def retrieve_graph_context(
    query: str,
    graph_path: Path = DEFAULT_GRAPH_PATH,
    max_hub_degree: int = 25,
    max_triples_per_seed: int = 12,
) -> dict[str, Any]:
    graph = load_threat_graph(graph_path)
    seeds = find_seed_nodes(graph, query)
    triples: list[dict[str, str]] = []
    seen_triples: set[tuple[str, str, str]] = set()
    related_nodes: set[str] = set(seeds)

    for seed in seeds:
        count_for_seed = 0

        # 1. Direct outgoing relationships from the seed node
        for _, dst, data in graph.out_edges(seed, data=True):
            rel = data.get("relation", "RELATED")
            key = (seed, rel, dst)
            if key not in seen_triples:
                seen_triples.add(key)
                triples.append({"src": seed, "relation": rel, "dst": dst})
                related_nodes.add(dst)
                count_for_seed += 1
            if count_for_seed >= max_triples_per_seed:
                break

        if count_for_seed >= max_triples_per_seed:
            continue

        # 2. Selective incoming relationships (skip generic high-degree hub nodes)
        for src, _, data in graph.in_edges(seed, data=True):
            rel = data.get("relation", "RELATED")
            if graph.degree(src) > max_hub_degree:
                continue
            key = (src, rel, seed)
            if key not in seen_triples:
                seen_triples.add(key)
                triples.append({"src": src, "relation": rel, "dst": seed})
                related_nodes.add(src)
                count_for_seed += 1
            if count_for_seed >= max_triples_per_seed:
                break

    lines = [
        f"- {t['src']} --[{t['relation']}]--> {t['dst']}" for t in triples
    ]
    summary = "\n".join(lines) if lines else "No direct graph relationships matched the query entities."

    return {
        "seed_nodes": seeds,
        "related_nodes": sorted(related_nodes),
        "triples": triples,
        "graph_context": summary,
    }


if __name__ == "__main__":
    test_queries = [
        "What product and weaknesses are linked to CVE-2021-44228?",
        "Which tactic does T1003 belong to?",
    ]
    for q in test_queries:
        res = retrieve_graph_context(q)
        print("=" * 60)
        print("Query:", q)
        print("Seed nodes:", res["seed_nodes"])
        print("Graph context:\n" + res["graph_context"])
