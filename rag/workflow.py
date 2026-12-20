from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from ollama import chat

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from graph.graph_retriever import retrieve_graph_context
from retrieval.hybrid_search import HybridRetriever
from retrieval.reranker import rerank_candidates
from retrieval.vector_search import DEFAULT_COLLECTION, DEFAULT_QDRANT_PATH

OLLAMA_MODEL = "llama3.2:3b"

SYSTEM_PROMPT = """You are SentinelGraph, a careful Cyber Threat Intelligence & Investigation Assistant.
Answer the user's question using ONLY the provided threat intelligence text chunks and knowledge graph facts.
If the provided context does not contain enough evidence to answer accurately, state that clearly instead of guessing.
Include inline source tags like [chunk_id] (for example, [cisa_kev:CVE-2021-44228#chunk_0]) when citing text chunks."""

_CVE_SPACE_RE = re.compile(r"\bcve[\s_-]?(\d{4})[\s_-]?(\d{4,7})\b", re.IGNORECASE)
_CVE_EXACT_RE = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.IGNORECASE)
_TECH_EXACT_RE = re.compile(r"\bT\d{4}(?:\.\d{3})?\b", re.IGNORECASE)
_REFUSAL_MARKERS = (
    "most common",
    "across the entire dataset",
    "how many total",
    "count of all",
)
_HYBRID_RETRIEVER: HybridRetriever | None = None


class SentinelState(TypedDict):
    question: str
    chunks: list[dict[str, Any]]
    graph_context: str
    seed_nodes: list[str]
    draft_answer: str
    verified: bool
    verification_reason: str
    final_answer: str


def normalize_query_ids(query: str) -> str:
    return _CVE_SPACE_RE.sub(lambda m: f"CVE-{m.group(1)}-{m.group(2)}", query)


def get_hybrid_retriever() -> HybridRetriever:
    global _HYBRID_RETRIEVER
    if _HYBRID_RETRIEVER is None:
        _HYBRID_RETRIEVER = HybridRetriever(
            qdrant_path=DEFAULT_QDRANT_PATH,
            collection_name=DEFAULT_COLLECTION,
        )
    return _HYBRID_RETRIEVER


def _extract_query_ids(normalized_query: str) -> list[str]:
    ids = [m.upper() for m in _CVE_EXACT_RE.findall(normalized_query)]
    ids.extend(m.upper() for m in _TECH_EXACT_RE.findall(normalized_query))
    return list(dict.fromkeys(ids))


def _pin_exact_id_chunks(
    candidates: list[dict[str, Any]],
    query_ids: list[str],
    top_k: int,
) -> list[dict[str, Any]]:
    if not query_ids or not candidates:
        return candidates[:top_k]

    pinned: list[dict[str, Any]] = []
    remaining: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for chunk in candidates:
        cid = str(chunk.get("chunk_id") or "")
        text = str(chunk.get("text") or "")
        title = str(chunk.get("title") or "")
        haystack = f"{cid} {title} {text}".upper()
        if any(qid in haystack for qid in query_ids) and cid not in seen_ids:
            pinned.append(chunk)
            seen_ids.add(cid)
        else:
            remaining.append(chunk)

    for chunk in remaining:
        cid = str(chunk.get("chunk_id") or "")
        if cid not in seen_ids:
            pinned.append(chunk)
            seen_ids.add(cid)
        if len(pinned) >= top_k:
            break

    return pinned[:top_k]


def retrieve_node(state: SentinelState) -> dict[str, Any]:
    """Retrieve hybrid chunks (with exact-ID pinning + reranking) and graph relationships."""
    raw_question = state["question"]
    normalized_question = normalize_query_ids(raw_question)
    query_ids = _extract_query_ids(normalized_question)

    retriever = get_hybrid_retriever()
    candidates = retriever.hybrid_search(
        query=normalized_question,
        top_k=16,
        candidate_k=24,
    )

    reranked = rerank_candidates(query=normalized_question, candidates=candidates, top_k=8) if candidates else []
    chunks = _pin_exact_id_chunks(reranked, query_ids=query_ids, top_k=4)

    graph_res = retrieve_graph_context(normalized_question)
    return {
        "chunks": chunks,
        "graph_context": graph_res["graph_context"],
        "seed_nodes": graph_res["seed_nodes"],
    }


def generate_node(state: SentinelState) -> dict[str, Any]:
    """Generate a grounded draft answer from chunks + graph facts."""
    chunk_blocks = [
        f"[Source {i}] chunk_id={c.get('chunk_id')} | source={c.get('source')} | title={c.get('title')}\n"
        f"{c.get('text', '')}"
        for i, c in enumerate(state["chunks"], start=1)
    ]
    chunks_text = "\n\n---\n\n".join(chunk_blocks) if chunk_blocks else "No text chunks retrieved."

    user_prompt = (
        f"Knowledge Graph Relationships:\n{state['graph_context']}\n\n"
        f"Retrieved Text Chunks:\n{chunks_text}\n\n"
        f"Question: {state['question']}\n\n"
        "Write a concise, evidence-grounded answer citing exact [chunk_id] tags."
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
    """Evidence check before returning the answer."""
    question_lower = (state.get("question") or "").lower()
    answer = (state.get("draft_answer") or "").strip()
    chunks = state.get("chunks") or []
    graph_context = state.get("graph_context") or ""

    if any(marker in question_lower for marker in _REFUSAL_MARKERS):
        return {
            "verified": False,
            "verification_reason": "Dataset-wide aggregation is not supported by top-K retrieval.",
        }

    has_chunks = len(chunks) > 0
    has_graph_facts = "No direct graph relationships" not in graph_context
    has_citation = any(
        (c.get("chunk_id") and c["chunk_id"] in answer) for c in chunks
    )

    if not has_chunks and not has_graph_facts:
        return {
            "verified": False,
            "verification_reason": "No supporting text chunks or graph relationships were retrieved.",
        }
    if not answer:
        return {
            "verified": False,
            "verification_reason": "Model returned an empty answer.",
        }
    if has_citation:
        return {
            "verified": True,
            "verification_reason": "Supported by retrieved [chunk_id] citation.",
        }
    if has_graph_facts:
        return {
            "verified": True,
            "verification_reason": "Supported by graph relationships.",
        }

    return {
        "verified": False,
        "verification_reason": "Draft answer did not include a verifiable [chunk_id] citation.",
    }


def route_after_verification(state: SentinelState) -> str:
    """Conditional edge: route to final_answer or fallback based on verification."""
    return "finalize" if state.get("verified") else "fallback"


def finalize_node(state: SentinelState) -> dict[str, Any]:
    return {"final_answer": state["draft_answer"]}


def fallback_node(state: SentinelState) -> dict[str, Any]:
    reason = state.get("verification_reason", "Insufficient evidence.")
    safe_msg = (
        f"I couldn't verify sufficient evidence in the local threat intelligence dataset "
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
    args = parser.parse_args()

    app = build_workflow()
    result = app.invoke({"question": args.query})

    print("Question:", result["question"])
    print("Seed nodes:", result["seed_nodes"])
    print(f"Verified: {result['verified']} ({result['verification_reason']})")
    print("\nFinal Answer:\n" + result["final_answer"])