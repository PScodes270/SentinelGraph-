from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st
from streamlit.components.v1 import html as st_html

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from graph.ui_graph import extract_neighborhood, load_threat_graph, render_subgraph_html
from rag.workflow import build_workflow

RESULTS_PATH = PROJECT_ROOT / "evaluation" / "results.json"

st.set_page_config(
    page_title="SentinelGraph — CTI RAG",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ SentinelGraph")
st.caption("Local Cyber Threat Intelligence RAG • Qdrant + NetworkX + Ollama (llama3.2:3b) + LangGraph")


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


with st.sidebar:
    st.header("Controls")
    example_queries = [
        "What product, weaknesses, and remediation are linked to CVE-2021-44228?",
        "Which MITRE ATT&CK techniques relate to credential dumping?",
        "What is the CEO salary of Acme Corp?",
    ]
    picked = st.selectbox("Sample queries", [""] + example_queries)

    if RESULTS_PATH.exists():
        st.subheader("Day 13 Benchmark Snapshot")
        summaries = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        st.dataframe(
            [
                {
                    "mode": s["mode"],
                    "recall@4": s["recall@k"],
                    "mrr": s["mrr"],
                    "grounding": s["grounding_acc"],
                    "latency_s": s["avg_latency_s"],
                }
                for s in summaries
            ],
            use_container_width=True,
            hide_index=True,
        )

query = st.text_input(
    "Ask a threat intelligence question",
    value=picked if picked else "",
    placeholder="e.g., What product, weaknesses, and remediation are linked to CVE-2021-44228?",
)

if st.button("Run Investigation", type="primary") and query.strip():
    app = get_app()
    with st.spinner("Retrieving chunks & graph context, generating, and verifying evidence..."):
        st.session_state["result"] = app.invoke({"question": query.strip()})

result = st.session_state.get("result")
if result:
    verified = bool(result.get("verified"))
    reason = result.get("verification_reason", "")
    seed_nodes = result.get("seed_nodes") or []
    answer_text = result.get("final_answer") or ""
    refused = _is_refusal(answer_text)

    col_status, col_seeds = st.columns([2, 1])
    with col_status:
        if refused:
            st.info(f"Out of Scope / Refused — {reason or 'No grounded evidence in KB.'}")
        elif verified:
            st.success(f"Verified: True — {reason}")
        else:
            st.warning(f"Verified: False (Fallback route) — {reason}")
    with col_seeds:
        st.metric("Graph Seed Nodes", len(seed_nodes))
        if seed_nodes:
            st.caption(", ".join(seed_nodes))

    st.subheader("Answer")
    st.markdown(answer_text)

    tab_chunks, tab_graph = st.tabs(["Retrieved Chunks", "Knowledge Graph Context"])
    with tab_chunks:
        chunks = result.get("chunks") or []
        if not chunks:
            st.info("No vector chunks retrieved.")
        for idx, c in enumerate(chunks, start=1):
            with st.expander(f"{idx}. [{c.get('source')}] {c.get('chunk_id')} (score={c.get('score', 0):.4f})"):
                st.write(f"**Title:** {c.get('title')}")
                st.text(c.get("text", ""))

    with tab_graph:
        graph = get_graph()
        raw_graph_ctx = result.get("graph_context") or "No graph context."

        if graph is None:
            st.info("Persisted NetworkX graph file not found; showing raw graph context.")
            st.text(raw_graph_ctx)
        else:
            ctrl_col1, ctrl_col2 = st.columns([1, 2])
            with ctrl_col1:
                hops = st.slider("Traversal hops", min_value=1, max_value=2, value=1)
            with ctrl_col2:
                focus_options = seed_nodes if seed_nodes else list(graph.nodes())[:25]
                focus_node = st.selectbox("Traverse from node", options=focus_options) if focus_options else None

            active_seeds = [focus_node] if focus_node else seed_nodes
            sub, edges = extract_neighborhood(graph, active_seeds, hops=hops)
            graph_html = render_subgraph_html(sub, active_seeds, height_px=460)

            if graph_html:
                st_html(graph_html, height=480, scrolling=True)
            else:
                st.caption("Install `pyvis` in `sentinelgraph` for interactive canvas rendering; showing triples below.")

            if edges:
                st.dataframe(edges, use_container_width=True, hide_index=True)

            with st.expander("Raw graph context passed to LLM"):
                st.text(raw_graph_ctx)