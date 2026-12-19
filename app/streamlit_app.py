
from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st
from streamlit.components.v1 import html as st_html

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from graph.ui_graph import (
    extract_neighborhood,
    get_neighbors,
    load_threat_graph,
    render_subgraph_html,
    resolve_seeds,
)
from rag.workflow import build_workflow

RESULTS_PATH = PROJECT_ROOT / "evaluation" / "results.json"

st.set_page_config(
    page_title="SentinelGraph — CTI RAG",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource
def get_app():
    return build_workflow()


@st.cache_resource
def get_graph():
    return load_threat_graph(PROJECT_ROOT)


def _is_refusal(answer: str) -> bool:
    text = (answer or "").lower()
    markers = [
        "can't provide information",
        "cannot provide information",
        "do not contain any relevant information",
        "does not contain enough information",
        "couldn't verify sufficient evidence",
        "outside the provided context",
    ]
    return any(m in text for m in markers)


# --- Sidebar: Controls Only ---
with st.sidebar:
    st.header("Controls")
    example_queries = [
        "What product, weaknesses, and remediation are linked to CVE-2021-44228?",
        "Which MITRE ATT&CK techniques are associated with T1003 (OS Credential Dumping), and what mitigations or related CVEs show up in the retrieved context?",
        "What is the CEO salary of Acme Corp?",
    ]
    picked = st.selectbox("Sample queries", [""] + example_queries)
    st.caption("Pick a sample query or type your own question.")

# --- Main 2-Column Workspace ---
left_col, right_col = st.columns([1.0, 1.15], gap="large")

with left_col:
    st.title("🛡️ SentinelGraph")
    st.caption("Local CTI RAG • Qdrant + NetworkX + Ollama (llama3.2:3b) + LangGraph")

    query = st.text_input(
        "Ask a threat intelligence question",
        value=picked if picked else "",
        placeholder="e.g., What product, weaknesses, and remediation are linked to CVE-2021-44228?",
    )

    if st.button("Run Investigation", type="primary") and query.strip():
        app = get_app()
        with st.spinner("Retrieving chunks & graph context, generating, and verifying evidence..."):
            res = app.invoke({"question": query.strip()})
        st.session_state["result"] = res
        seeds = res.get("seed_nodes") or []
        st.session_state["hop_history"] = list(seeds[:1])
        st.session_state["active_node"] = seeds[0] if seeds else None

    result = st.session_state.get("result")

    if result:
        verified = bool(result.get("verified"))
        reason = result.get("verification_reason", "")
        seed_nodes = result.get("seed_nodes") or []
        answer_text = result.get("final_answer") or ""
        refused = _is_refusal(answer_text)

        st_col1, st_col2 = st.columns([2.3, 1])
        with st_col1:
            if refused:
                st.info(f"Out of Scope / Refused — {reason or 'No grounded evidence in KB.'}")
            elif verified:
                st.success(f"Verified: True — {reason}")
            else:
                st.warning(f"Verified: False (Fallback route) — {reason}")
        with st_col2:
            st.metric("Graph Seed Nodes", len(seed_nodes))
            if seed_nodes:
                st.caption(", ".join(seed_nodes))

        st.subheader("Answer")
        st.markdown(answer_text)

        st.divider()
        st.subheader("Retrieved Chunks")
        chunks = result.get("chunks") or []
        if not chunks:
            st.info("No vector chunks retrieved.")
        for idx, c in enumerate(chunks, start=1):
            with st.expander(f"{idx}. [{c.get('source')}] {c.get('chunk_id')} (score={c.get('score', 0):.4f})"):
                st.write(f"**Title:** {c.get('title')}")
                st.text(c.get("text", ""))
    else:
        st.info("Enter a question and click **Run Investigation**.")

with right_col:
    graph, graph_path = get_graph()
    result = st.session_state.get("result")
    seed_nodes = (result.get("seed_nodes") or []) if result else []
    raw_graph_ctx = (result.get("graph_context") or "No graph context.") if result else ""

    if graph is None:
        st.warning("No persisted NetworkX graph file found.")
        if raw_graph_ctx:
            st.text(raw_graph_ctx)
    elif not result:
        st.subheader("Knowledge Graph")
        st.caption(f"{graph.number_of_nodes()} nodes • {graph.number_of_edges()} edges")
        st.info("Run a query on the left to load the graph here.")
    else:
        resolved_seeds = resolve_seeds(graph, seed_nodes)
        if "hop_history" not in st.session_state:
            st.session_state["hop_history"] = [str(resolved_seeds[0])] if resolved_seeds else []
        if "active_node" not in st.session_state or st.session_state["active_node"] not in graph:
            st.session_state["active_node"] = resolved_seeds[0] if resolved_seeds else next(iter(graph.nodes()), None)

        with st.expander("Graph Controls & Legend", expanded=False):
            c1, c2, c3 = st.columns([1, 2, 1])
            with c1:
                hops = st.slider("Hops", min_value=1, max_value=2, value=1)
            with c2:
                candidates = list(
                    dict.fromkeys(
                        [str(n) for n in resolved_seeds]
                        + st.session_state["hop_history"]
                        + [str(n) for n in list(graph.nodes())[:30]]
                    )
                )
                current_node = st.selectbox(
                    "Focus node",
                    options=candidates,
                    index=candidates.index(str(st.session_state["active_node"]))
                    if str(st.session_state["active_node"]) in candidates
                    else 0,
                )
                st.session_state["active_node"] = current_node
            with c3:
                if st.button("Step Back", use_container_width=True) and len(st.session_state["hop_history"]) > 1:
                    st.session_state["hop_history"].pop()
                    st.session_state["active_node"] = st.session_state["hop_history"][-1]
                    st.rerun()

            neighbors = get_neighbors(graph, current_node)
            h1, h2 = st.columns([3, 1])
            with h1:
                next_hop = st.selectbox("Hop to connected node", options=[""] + neighbors)
            with h2:
                if st.button("Hop", use_container_width=True) and next_hop:
                    st.session_state["active_node"] = next_hop
                    st.session_state["hop_history"].append(next_hop)
                    st.rerun()

            st.caption(
                "Trail: " + (" -> ".join(st.session_state["hop_history"]) or "None")
                + "  |  Seed  CVE  CWE  Product/Vendor  MITRE"
            )

        hops = st.session_state.get("graph_hops", 1)
        current_node = st.session_state.get("active_node") or (str(resolved_seeds[0]) if resolved_seeds else next(iter(graph.nodes())))
        sub, edges, matched_seeds = extract_neighborhood(graph, [current_node], hops=hops)
        graph_html = render_subgraph_html(sub, matched_seeds, height_px=720)

        if graph_html:
            st_html(graph_html, height=740, scrolling=True)
        else:
            st.warning("PyVis is not installed in this Python env (`pip install pyvis`).")

        with st.expander(f"Connected Edges ({len(edges)}) & Raw Graph Context"):
            if edges:
                st.dataframe(edges, use_container_width=True, hide_index=True)
            st.text(raw_graph_ctx)

# --- Bottom Full-Width Section: Day 13 Benchmark ---
st.divider()
st.subheader("Day 13 Benchmark Snapshot")
if RESULTS_PATH.exists():
    summaries = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    st.dataframe(
        [
            {
                "Mode": s["mode"],
                "Recall@4": s["recall@k"],
                "Precision@4": s.get("precision@k"),
                "MRR": s["mrr"],
                "Grounding / Refusal": s["grounding_acc"],
                "Avg Latency (s)": s["avg_latency_s"],
            }
            for s in summaries
        ],
        use_container_width=True,
        hide_index=True,
    )
else:
    st.info("No `evaluation/results.json` found yet.")
