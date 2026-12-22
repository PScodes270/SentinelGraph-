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
from ingestion.log_loader import extract_log_seeds, parse_uploaded_logs
from rag.workflow import build_workflow

RESULTS_PATH = PROJECT_ROOT / "evaluation" / "results.json"

st.set_page_config(
    page_title="SentinelGraph v2.0 — CTI & Log RAG",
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


st.session_state.setdefault("hops", 1)
st.session_state.setdefault("hop_history", [])
st.session_state.setdefault("active_node", None)
st.session_state.setdefault("last_seeds", ())
st.session_state.setdefault("uploaded_logs_by_id", {})

with st.sidebar:
    st.header("Controls")
    example_queries = [
        "What product, weaknesses, and remediation are linked to CVE-2021-44228?",
        "Show suspicious login attempts and identify related MITRE ATT&CK techniques.",
        "Which source IP or host had repeated failed logins or short-lived process bursts?",
        "What is the CEO salary of Acme Corp?",
    ]
    picked = st.selectbox("Sample queries", [""] + example_queries)
    st.caption("v1.0 KB stays untouched; uploaded logs are scoped to this session.")

left_col, right_col = st.columns([1.0, 1.0], gap="large")

with left_col:
    st.title("🛡️ SentinelGraph v2.0")
    st.caption("CTI Knowledge Base (KEV/NVD/ATT&CK) + Session-Scoped Company Log Correlation")

    uploaded = st.file_uploader(
        "Upload company security logs",
        type=["jsonl", "json", "csv", "txt"],
        help="Parsed as events + time windows in memory; never added to Qdrant KB.",
    )

    active_log_chunks: list[dict] = []
    active_upload_id: str | None = None
    if uploaded is not None:
        upload_id, events, windows = parse_uploaded_logs(uploaded.name, uploaded.getvalue())
        st.session_state["uploaded_logs_by_id"][upload_id] = {
            "filename": uploaded.name,
            "events": events,
            "windows": windows,
        }
        active_upload_id = upload_id
        active_log_chunks = windows + events
        seeds_preview = extract_log_seeds(events)
        st.caption(
            f"Loaded `{uploaded.name}` (`{upload_id}`) — {len(events)} events, "
            f"{len(windows)} windows, IOC seeds: {', '.join(seeds_preview) or 'none'}"
        )

    scope_options = ["kb_only"] + (["correlated", "logs_only"] if active_log_chunks else [])
    scope = st.radio("Retrieval scope", scope_options, horizontal=True)
    if not active_log_chunks:
        st.caption("Upload a log file to unlock `correlated` and `logs_only` scopes.")

    query = st.text_input(
        "Ask a threat intelligence or log investigation question",
        value=picked if picked else "",
        placeholder="e.g., Show suspicious login attempts and identify related MITRE ATT&CK techniques.",
    )

    if st.button("Run Investigation", type="primary") and query.strip():
        app = get_app()
        with st.spinner("Retrieving evidence, correlating graph, generating, and verifying..."):
            res = app.invoke(
                {
                    "question": query.strip(),
                    "scope": scope,
                    "uploaded_chunks": active_log_chunks,
                }
            )
        st.session_state["result"] = res
        seeds = res.get("seed_nodes") or []
        st.session_state["hop_history"] = list(seeds[:1])
        st.session_state["active_node"] = seeds[0] if seeds else None
        st.session_state["last_seeds"] = tuple(str(s) for s in seeds)

    result = st.session_state.get("result")

    if result:
        verified = bool(result.get("verified"))
        reason = result.get("verification_reason", "")
        seed_nodes = result.get("seed_nodes") or []
        answer_text = result.get("final_answer") or ""
        refused = _is_refusal(answer_text)

        st_col1, st_col2 = st.columns([2.2, 1])
        with st_col1:
            if refused:
                st.info(f"Out of Scope / Refused — {reason or 'No grounded evidence.'}")
            elif verified:
                st.success(f"Verified ({result.get('scope', scope)}) — {reason}")
            else:
                st.warning(f"Unverified / Fallback — {reason}")
        with st_col2:
            st.metric("Graph Seed Nodes", len(seed_nodes))
            if seed_nodes:
                st.caption(", ".join(seed_nodes))

        st.subheader("Answer")
        st.markdown(answer_text)

        st.divider()
        st.subheader("Retrieved Chunks & Logs")
        chunks = result.get("chunks") or []
        if not chunks:
            st.info("No chunks or log windows retrieved.")
        for idx, c in enumerate(chunks, start=1):
            with st.expander(f"{idx}. [{c.get('source')}] {c.get('chunk_id')} (score={c.get('score', 0):.4f})"):
                st.write(f"**Title:** {c.get('title')}")
                st.text(c.get("text", ""))
    else:
        st.info("Upload optional logs or run a query to inspect grounded evidence and graph correlation.")

with right_col:
    st.subheader("Knowledge Graph Explorer")
    graph, _ = get_graph()
    result = st.session_state.get("result")
    seed_nodes = (result.get("seed_nodes") or []) if result else []
    raw_graph_ctx = (result.get("graph_context") or "") if result else ""

    if graph is None:
        st.warning("No persisted NetworkX graph file found.")
    elif not result:
        st.caption(f"Graph ready: {graph.number_of_nodes()} nodes • {graph.number_of_edges()} edges")
        st.info("Run an investigation on the left to visualize matched CTI/IOC entities.")
    else:
        resolved_seeds = resolve_seeds(graph, seed_nodes)
        current_seeds_sig = tuple(str(s) for s in seed_nodes)
        if st.session_state.get("last_seeds") != current_seeds_sig:
            st.session_state["last_seeds"] = current_seeds_sig
            st.session_state["hop_history"] = list(resolved_seeds[:1])
            st.session_state["active_node"] = resolved_seeds[0] if resolved_seeds else None

        if not resolved_seeds:
            st.info("No graph entities matched this query or uploaded log IOCs.")
            if raw_graph_ctx:
                st.text(raw_graph_ctx)
        else:
            if st.session_state["active_node"] not in graph:
                st.session_state["active_node"] = resolved_seeds[0]

            c1, c2, c3 = st.columns([1, 2, 1])
            with c1:
                st.session_state["hops"] = st.slider(
                    "Hops", min_value=1, max_value=2, value=int(st.session_state["hops"])
                )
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
                st.write("")
                st.write("")
                if st.button("Step Back", use_container_width=True) and len(st.session_state["hop_history"]) > 1:
                    st.session_state["hop_history"].pop()
                    st.session_state["active_node"] = st.session_state["hop_history"][-1]
                    st.rerun()

            neighbors = get_neighbors(graph, current_node)
            h1, h2 = st.columns([3, 1])
            with h1:
                next_hop = st.selectbox("Hop to connected node", options=[""] + neighbors)
            with h2:
                st.write("")
                st.write("")
                if st.button("Hop", use_container_width=True) and next_hop:
                    st.session_state["active_node"] = next_hop
                    st.session_state["hop_history"].append(next_hop)
                    st.rerun()

            sub, edges, matched_seeds = extract_neighborhood(
                graph, [current_node], hops=int(st.session_state["hops"])
            )
            graph_html = render_subgraph_html(sub, matched_seeds, height_px=540)
            if graph_html:
                st_html(graph_html, height=560, scrolling=True)
            else:
                st.warning("PyVis is not installed (`pip install pyvis`).")

            with st.expander(f"Connected Edges ({len(edges)}) & Raw Graph Context"):
                if edges:
                    st.dataframe(edges, use_container_width=True, hide_index=True)
                st.text(raw_graph_ctx)

st.divider()
st.subheader("v1.0 Benchmark Snapshot (Frozen Baseline)")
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