
from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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
        result = app.invoke({"question": query.strip()})

    verified = bool(result.get("verified"))
    reason = result.get("verification_reason", "")
    seed_nodes = result.get("seed_nodes") or []

    col_status, col_seeds = st.columns([2, 1])
    with col_status:
        if verified:
            st.success(f"Verified: True — {reason}")
        else:
            st.warning(f"Verified: False (Fallback route) — {reason}")
    with col_seeds:
        st.metric("Graph Seed Nodes", len(seed_nodes))
        if seed_nodes:
            st.caption(", ".join(seed_nodes))

    st.subheader("Answer")
    st.markdown(result.get("final_answer") or "")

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
        st.text(result.get("graph_context") or "No graph context.")
