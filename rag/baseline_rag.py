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
Include inline source tags like [chunk_id] when referencing facts from the context."""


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
    top_k: int = 5,
    source_filter: str | None = None,
    mode: str = "hybrid",
    use_reranker: bool = True,
    candidate_pool: int = 15,
    model: str = OLLAMA_MODEL,
    qdrant_path: Path = DEFAULT_QDRANT_PATH,
    collection_name: str = DEFAULT_COLLECTION,
    retriever: HybridRetriever | None = None,
) -> dict[str, Any]:
    fetch_k = max(candidate_pool, top_k * 3) if use_reranker else top_k

    if mode == "hybrid":
        active_retriever = retriever or HybridRetriever(
            qdrant_path=qdrant_path,
            collection_name=collection_name,
        )
        hits = active_retriever.hybrid_search(
            query=question,
            top_k=fetch_k,
            candidate_k=max(20, fetch_k),
            source_filter=source_filter,
        )
    else:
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run SentinelGraph RAG query")
    parser.add_argument("-q", "--query", type=str, help="Question to ask SentinelGraph")
    parser.add_argument("-k", "--top-k", type=int, default=4, help="Number of chunks to retrieve")
    parser.add_argument("-s", "--source", type=str, default=None, help="Optional source filter")
    parser.add_argument(
        "-m",
        "--mode",
        type=str,
        choices=["hybrid", "dense"],
        default="hybrid",
        help="Retrieval mode: hybrid (BM25 + dense + RRF) or dense",
    )
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="Disable cross-encoder reranking",
    )
    args = parser.parse_args()

    question = args.query or "What is CVE-2021-44228 and what remediation is recommended?"
    result = generate_rag_answer(
        question,
        top_k=args.top_k,
        source_filter=args.source,
        mode=args.mode,
        use_reranker=not args.no_rerank,
    )
    print(f"Mode: {result['mode']} | Reranked: {result['reranked']} | Question: {result['question']}")
    print("\nAnswer:\n" + result["answer"])
    print("\nRetrieved Chunks:")
    for s in result["sources"]:
        print(f"- [{s['source']}] {s['chunk_id']} ({s['title']}, score={s['score']:.6f})")