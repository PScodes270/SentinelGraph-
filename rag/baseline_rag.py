import argparse
import sys
from pathlib import Path
from typing import Any

from ollama import chat

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from retrieval.hybrid_search import HybridRetriever
from retrieval.reranker import rerank_candidates
from retrieval.vector_search import (
    DEFAULT_COLLECTION,
    DEFAULT_QDRANT_PATH,
    get_client,
    vector_search,
)

OLLAMA_MODEL = "llama3.2:3b"

SYSTEM_PROMPT = """You are SentinelGraph, a careful Cyber Threat Intelligence & Investigation Assistant.
Answer the user's question using ONLY the provided threat intelligence context chunks.
If the provided context does not contain enough information to answer accurately, say so clearly instead of guessing.
Cite facts inline using only [chunk_id] (for example, [cisa_kev:CVE-2021-44228#chunk_0])."""


def format_context(hits: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for idx, h in enumerate(hits, start=1):
        blocks.append(
            f"[Source {idx}] chunk_id={h.get('chunk_id')} | source={h.get('source')} | title={h.get('title')}\n"
            f"{h.get('text', '')}"
        )
    return "\n\n---\n\n".join(blocks)


def generate_rag_answer(
    question: str,
    top_k: int = 4,
    source_filter: str | None = None,
    mode: str = "hybrid",
    use_reranker: bool = True,
    candidate_pool: int = 15,
    model: str = OLLAMA_MODEL,
    qdrant_path: Path = DEFAULT_QDRANT_PATH,
    collection_name: str = DEFAULT_COLLECTION,
) -> dict[str, Any]:
    fetch_k = max(candidate_pool, top_k * 3) if use_reranker else top_k

    if mode == "dense":
        client = get_client(qdrant_path)
        try:
            hits = vector_search(
                query=question,
                top_k=fetch_k,
                source_filter=source_filter,
                collection_name=collection_name,
                qdrant_path=qdrant_path,
                client=client,
            )
        finally:
            client.close()
    elif mode == "hybrid":
        retriever = HybridRetriever(
            qdrant_path=qdrant_path,
            collection_name=collection_name,
        )
        hits = retriever.hybrid_search(
            query=question,
            top_k=fetch_k,
            candidate_k=max(20, fetch_k),
            source_filter=source_filter,
        )
    else:
        raise ValueError(f"Unsupported retrieval mode: {mode}")

    if use_reranker and hits:
        hits = rerank_candidates(query=question, candidates=hits, top_k=top_k)
    else:
        hits = hits[:top_k]

    context_text = format_context(hits)
    user_prompt = (
        f"Context:\n{context_text}\n\n"
        f"Question: {question}\n\n"
        "Provide a clear, concise, evidence-grounded answer."
    )

    response = chat(
        model=model,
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

    return {
        "question": question,
        "mode": mode,
        "reranked": use_reranker,
        "model": model,
        "answer": content,
        "sources": hits,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SentinelGraph RAG CLI")
    parser.add_argument(
        "-q",
        "--question",
        default="What remediation is recommended for CVE-2021-44228 and when are temporary mitigations acceptable?",
        help="Cybersecurity question to ask",
    )
    parser.add_argument("-k", "--top-k", type=int, default=4, help="Number of final chunks")
    parser.add_argument("-s", "--source", default=None, help="Optional source filter (cisa_kev, mitre_attack, nvd)")
    parser.add_argument("--mode", choices=["dense", "hybrid"], default="hybrid", help="Retrieval mode")
    parser.add_argument("--no-rerank", action="store_true", help="Disable cross-encoder reranking")
    args = parser.parse_args()

    result = generate_rag_answer(
        question=args.question,
        top_k=args.top_k,
        source_filter=args.source,
        mode=args.mode,
        use_reranker=not args.no_rerank,
    )

    print(f"Mode: {result['mode']} | Reranked: {result['reranked']}")
    print("Question:", result["question"])
    print("\nAnswer:\n" + result["answer"])
    print("\nRetrieved Chunks:")
    for s in result["sources"]:
        print(f"- [{s['source']}] {s['chunk_id']} ({s['title']}, score={s['score']:.4f})")


if __name__ == "__main__":
    main()
