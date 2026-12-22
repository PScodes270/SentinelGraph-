
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from ollama import chat

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from graph.graph_retriever import retrieve_graph_context
from ingestion.log_loader import extract_log_seeds
from retrieval.hybrid_search import HybridRetriever
from retrieval.log_retriever import search_uploaded_logs
from retrieval.reranker import rerank_candidates

OLLAMA_MODEL = "llama3.2:3b"
ScopeType = Literal["kb_only", "logs_only", "correlated"]

SYSTEM_PROMPT = """You are SentinelGraph, a careful Cyber Threat Intelligence & Investigation Assistant.
Answer the user's question using ONLY the provided threat intelligence text chunks, uploaded log events/windows, and knowledge graph facts.
If the provided context does not contain enough evidence to answer accurately, state that clearly instead of guessing.
Include inline source tags like [chunk_id] or [upload:...] when citing text chunks or logs."""

_HYBRID_RETRIEVER: HybridRetriever | None = None
_CVE_SPACE_RE = re.compile(r"\bcve[\s_-]?(\d{4})[\s_-]?(\d{4,7})\b", re.IGNORECASE)


def normalize_query_ids(query: str) -> str:
    return _CVE_SPACE_RE.sub(lambda m: f"CVE-{m.group(1)}-{m.group(2)}", query)


def get_hybrid_retriever() -> HybridRetriever:
    global _HYBRID_RETRIEVER
    if _HYBRID_RETRIEVER is None:
        _HYBRID_RETRIEVER = HybridRetriever()
    return _HYBRID_RETRIEVER


class SentinelState(TypedDict, total=False):
    question: str
    scope: ScopeType
    uploaded_chunks: list[dict[str, Any]]
    chunks: list[dict[str, Any]]
    graph_context: str
    seed_nodes: list[str]
    draft_answer: str
    verified: bool
    verification_reason: str
    final_answer: str


def _retrieve_kb_chunks(question: str, top_k: int = 4) -> list[dict[str, Any]]:
    retriever = get_hybrid_retriever()
    candidates = retriever.hybrid_search(query=question, top_k=12)

    id_matches = re.findall(r"\b(?:CVE-\d{4}-\d{4,7}|T\d{4}(?:\.\d{3})?)\b", question, re.IGNORECASE)
    pinned: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    if id_matches:
        upper_ids = {m.upper() for m in id_matches}
        for c in candidates:
            cid = str(c.get("chunk_id") or "")
            if any(tok in cid.upper() for tok in upper_ids) and cid not in seen_ids:
                pinned.append(c)
                seen_ids.add(cid)

    reranked = rerank_candidates(question, candidates, top_k=top_k) if candidates else []
    merged = pinned + [c for c in reranked if str(c.get("chunk_id") or "") not in seen_ids]
    return merged[:top_k]


def _merge_graph_contexts(results: list[dict[str, Any]]) -> tuple[list[str], str]:
    seeds: list[str] = []
    seen_seeds: set[str] = set()
    blocks: list[str] = []
    seen_blocks: set[str] = set()

    for r in results:
        for s in r.get("seed_nodes") or []:
            if s not in seen_seeds:
                seen_seeds.add(s)
                seeds.append(s)
        ctx = (r.get("graph_context") or "").strip()
        if ctx and "No direct graph relationships" not in ctx and ctx not in seen_blocks:
            seen_blocks.add(ctx)
            blocks.append(ctx)

    return seeds, ("\n\n".join(blocks) if blocks else "No direct graph relationships found.")


def _dedupe_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for c in chunks:
        cid = str(c.get("chunk_id") or "")
        key = cid or repr(c.get("text", ""))
        if key not in seen:
            seen.add(key)
            deduped.append(c)
    return deduped


def retrieve_node(state: SentinelState) -> dict[str, Any]:
    """Retrieve KB chunks, uploaded log chunks, and graph context based on scope."""
    scope: ScopeType = state.get("scope") or "kb_only"
    uploaded_chunks = state.get("uploaded_chunks") or []
    question = normalize_query_ids(state["question"])

    if scope == "kb_only":
        chunks = _dedupe_chunks(_retrieve_kb_chunks(question, top_k=4))
        graph_res = retrieve_graph_context(question)
        return {
            "scope": scope,
            "chunks": chunks,
            "graph_context": graph_res["graph_context"],
            "seed_nodes": graph_res["seed_nodes"],
        }

    log_hits = _dedupe_chunks(search_uploaded_logs(question, uploaded_chunks, top_k=4)) if uploaded_chunks else []
    log_seeds = extract_log_seeds(log_hits)

    if scope == "logs_only":
        graph_inputs = [retrieve_graph_context(seed) for seed in log_seeds[:4]]
        seed_nodes, graph_context = _merge_graph_contexts(graph_inputs)
        return {
            "scope": scope,
            "chunks": log_hits,
            "graph_context": graph_context,
            "seed_nodes": seed_nodes,
        }

    # scope == "correlated"
    kb_hits = _retrieve_kb_chunks(question, top_k=3)
    chunks = _dedupe_chunks(log_hits[:3] + kb_hits)[:6]

    graph_inputs = [retrieve_graph_context(question)]
    for seed in log_seeds[:4]:
        if seed.lower() not in question.lower():
            graph_inputs.append(retrieve_graph_context(seed))

    seed_nodes, graph_context = _merge_graph_contexts(graph_inputs)
    return {
        "scope": scope,
        "chunks": chunks,
        "graph_context": graph_context,
        "seed_nodes": seed_nodes,
    }

def generate_node(state: SentinelState) -> dict[str, Any]:
    """Generate a grounded draft answer from chunks + graph facts."""
    chunk_blocks = [
        f"[Source {i}] chunk_id={c.get('chunk_id')} | source={c.get('source')} | title={c.get('title')}\n"
        f"{c.get('text', '')}"
        for i, c in enumerate(state.get("chunks") or [], start=1)
    ]
    chunks_text = "\n\n---\n\n".join(chunk_blocks) if chunk_blocks else "No text chunks retrieved."

    user_prompt = (
        f"Scope: {state.get('scope') or 'kb_only'}\n"
        f"Knowledge Graph Relationships:\n{state.get('graph_context', '')}\n\n"
        f"Retrieved Text Chunks & Logs:\n{chunks_text}\n\n"
        f"Question: {state['question']}\n\n"
        "Write a concise, evidence-grounded answer citing exact [chunk_id] or [upload:...] tags."
    )

    response = chat(
        model=OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    content = (
        response.message.content
        if hasattr(response, "message") and response.message is not None
        else response["message"]["content"]
    )
    return {"draft_answer": content}


def verify_evidence_node(state: SentinelState) -> dict[str, Any]:
    """Verify citations against KB chunks, uploaded log IDs, or graph context."""
    answer = (state.get("draft_answer") or "").strip()
    chunks = state.get("chunks") or []
    graph_context = state.get("graph_context") or ""

    has_chunks = len(chunks) > 0
    has_graph_facts = "No direct graph relationships" not in graph_context
    has_citation = any(
        (c.get("chunk_id") and str(c["chunk_id"]) in answer) for c in chunks
    ) or ("upload:" in answer)

    if not has_chunks and not has_graph_facts:
        return {
            "verified": False,
            "verification_reason": "No supporting text chunks, logs, or graph relationships were retrieved.",
        }
    if not answer:
        return {
            "verified": False,
            "verification_reason": "Model returned an empty answer.",
        }
    if has_citation or has_graph_facts:
        return {
            "verified": True,
            "verification_reason": "Supported by retrieved chunk/log citation and/or graph relationships.",
        }

    return {
        "verified": False,
        "verification_reason": "Draft answer did not include a verifiable [chunk_id] or [upload:...] citation.",
    }


def route_after_verification(state: SentinelState) -> str:
    return "finalize" if state.get("verified") else "fallback"


def finalize_node(state: SentinelState) -> dict[str, Any]:
    return {"final_answer": state["draft_answer"]}


def fallback_node(state: SentinelState) -> dict[str, Any]:
    reason = state.get("verification_reason", "Insufficient evidence.")
    safe_msg = (
        f"I couldn't verify sufficient evidence in the active scope "
        f"to answer this confidently.\nReason: {reason}\n\n"
        f"Draft response (unverified):\n{state.get('draft_answer', '')}"
    )
    return {"final_answer": safe_msg}


def build_workflow():
    graph = StateGraph(SentinelState)

    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_node("verify_evidence", verify_evidence_node)
    graph.add_node("finalize", finalize_node)
    graph.add_node("fallback", fallback_node)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "verify_evidence")
    graph.add_conditional_edges(
        "verify_evidence",
        route_after_verification,
        {"finalize": "finalize", "fallback": "fallback"},
    )
    graph.add_edge("finalize", END)
    graph.add_edge("fallback", END)

    return graph.compile()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run SentinelGraph LangGraph workflow")
    parser.add_argument(
        "-q",
        "--query",
        default="What product, weaknesses, and remediation are linked to CVE-2021-44228?",
        help="Question to run through the workflow",
    )
    parser.add_argument(
        "--scope",
        choices=["kb_only", "logs_only", "correlated"],
        default="kb_only",
        help="Retrieval scope (default: kb_only)",
    )
    args = parser.parse_args()

    app = build_workflow()
    result = app.invoke({"question": args.query, "scope": args.scope, "uploaded_chunks": []})

    print("Question:", result["question"])
    print("Scope:", result.get("scope", args.scope))
    print("Seed nodes:", result["seed_nodes"])
    print(f"Verified: {result['verified']} ({result['verification_reason']})")
    print("\nFinal Answer:\n" + result["final_answer"])
