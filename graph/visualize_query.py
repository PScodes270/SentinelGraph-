from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pyvis.network import Network

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from graph.graph_builder import DEFAULT_GRAPH_PATH, load_threat_graph
from graph.graph_retriever import retrieve_graph_context

TYPE_COLORS = {
    "cve": "#ef4444",        # red
    "weakness": "#f59e0b",   # amber
    "product": "#3b82f6",    # blue
    "vendor": "#6366f1",     # indigo
    "technique": "#10b981",  # emerald
    "tactic": "#8b5cf6",     # violet
}


def visualize_query_graph(
    query: str,
    graph_path: Path = DEFAULT_GRAPH_PATH,
    output_html: Path = Path("data/processed/query_graph.html"),
) -> Path:
    res = retrieve_graph_context(query, graph_path=graph_path)
    full_graph = load_threat_graph(graph_path)
    seeds = set(res["seed_nodes"])
    triples = res["triples"]

    net = Network(
        height="700px",
        width="100%",
        directed=True,
        bgcolor="#0f172a",
        font_color="#e2e8f0",
    )
    net.force_atlas_2based(gravity=-50, central_gravity=0.015, spring_length=160)

    added_nodes: set[str] = set()
    for t in triples:
        for node_id in (t["src"], t["dst"]):
            if node_id in added_nodes:
                continue
            added_nodes.add(node_id)
            attrs = full_graph.nodes[node_id] if node_id in full_graph else {}
            ntype = attrs.get("type", "unknown")
            label = attrs.get("label") or node_id
            color = TYPE_COLORS.get(ntype, "#94a3b8")
            size = 30 if node_id in seeds else 20
            net.add_node(
                node_id,
                label=label if len(label) <= 32 else label[:29] + "...",
                title=f"{node_id} (type: {ntype})",
                color=color,
                size=size,
            )

    for t in triples:
        net.add_edge(
            t["src"],
            t["dst"],
            label=t["relation"],
            title=t["relation"],
            color="#94a3b8",
            arrows="to",
        )

    output_html.parent.mkdir(parents=True, exist_ok=True)
    net.save_graph(str(output_html))
    return output_html


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize graph context for a specific query")
    parser.add_argument("-q", "--query", required=True, help="Query to visualize")
    args = parser.parse_args()

    out = visualize_query_graph(args.query)
    print(f"Saved query graph visualization to {out}")
