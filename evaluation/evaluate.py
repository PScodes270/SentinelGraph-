
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from graph.graph_retriever import retrieve_graph_context
from rag.baseline_rag import generate_rag_answer
from rag.workflow import build_workflow
from retrieval.hybrid_search import HybridRetriever
from retrieval.vector_search import DEFAULT_COLLECTION, DEFAULT_QDRANT_PATH, get_client, vector_search

DEFAULT_QUESTIONS_PATH = Path("evaluation/test_questions.json")
DEFAULT_RESULTS_PATH = Path("evaluation/results.json")


def _is_relevant(chunk_id: str | None, prefixes: list[str]) -> bool:
    if not chunk_id or not prefixes:
        return False
    return any(chunk_id.startswith(p) for p in prefixes)


def retrieval_metrics(chunk_ids: list[str], prefixes: list[str], k: int = 4) -> dict[str, float]:
    top_k = chunk_ids[:k]
    if not prefixes:
        return {"recall": 0.0, "precision": 0.0, "mrr": 0.0}

    hits = [i for i, cid in enumerate(top_k, start=1) if _is_relevant(cid, prefixes)]
    recall = 1.0 if hits else 0.0
    precision = len(hits) / max(1, len(top_k))
    mrr = (1.0 / hits[0]) if hits else 0.0
    return {"recall": recall, "precision": precision, "mrr": mrr}


def _looks_like_refusal(text: str) -> bool:
    low = (text or "").lower()
    markers = [
        "couldn't verify",
        "cannot provide",
        "does not contain",
        "not enough evidence",
        "not in the provided",
        "insufficient evidence",
    ]
    return any(m in low for m in markers)


def evaluate_mode(mode: str, questions: list[dict[str, Any]], k: int = 4) -> dict[str, Any]:
    hybrid = HybridRetriever() if mode == "hybrid" else None
    workflow_app = build_workflow() if mode == "graph_workflow" else None

    rows: list[dict[str, Any]] = []
    recalls, precisions, mrrs, latencies, grounding_scores = [], [], [], [], []

    for item in questions:
        q = item["question"]
        prefixes = item.get("expected_chunk_prefixes") or []
        source_filter = item.get("source_filter")
        expect_refusal = bool(item.get("expect_refusal", False))

        t0 = time.perf_counter()
        graph_hits = 0

        if mode == "vector":
            client = get_client(DEFAULT_QDRANT_PATH)
            try:
                chunks = vector_search(
                    query=q,
                    top_k=k,
                    source_filter=source_filter,
                    collection_name=DEFAULT_COLLECTION,
                    qdrant_path=DEFAULT_QDRANT_PATH,
                    client=client,
                )
            finally:
                client.close()
            rag_res = generate_rag_answer(q, top_k=k, source_filter=source_filter, mode="dense")
            answer = rag_res["answer"]
        elif mode == "hybrid":
            assert hybrid is not None
            chunks = hybrid.hybrid_search(q, top_k=k, source_filter=source_filter)
            rag_res = generate_rag_answer(q, top_k=k, source_filter=source_filter, mode="hybrid")
            answer = rag_res["answer"]
        elif mode == "graph_workflow":
            assert workflow_app is not None
            state = workflow_app.invoke({"question": q})
            chunks = state.get("chunks") or []
            graph_hits = len(state.get("triples") or [])
            answer = state.get("final_answer") or ""
        else:
            raise ValueError(f"Unknown mode: {mode}")

        elapsed = time.perf_counter() - t0
        chunk_ids = [c.get("chunk_id") for c in chunks]
        m = retrieval_metrics(chunk_ids, prefixes, k=k)

        refused = _looks_like_refusal(answer)
        if expect_refusal:
            grounded = 1.0 if refused else 0.0
        else:
            terms = item.get("expected_terms") or []
            term_hit = all(t.lower() in answer.lower() for t in terms) if terms else True
            grounded = 1.0 if (not refused and term_hit) else 0.0

        if prefixes:
            recalls.append(m["recall"])
            precisions.append(m["precision"])
            mrrs.append(m["mrr"])
        latencies.append(elapsed)
        grounding_scores.append(grounded)

        rows.append(
            {
                "id": item["id"],
                "recall@k": m["recall"],
                "precision@k": m["precision"],
                "mrr": m["mrr"],
                "graph_triples": graph_hits,
                "grounded_or_refusal_ok": grounded,
                "latency_s": round(elapsed, 2),
            }
        )

    def avg(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 3) if vals else 0.0

    return {
        "mode": mode,
        "recall@k": avg(recalls),
        "precision@k": avg(precisions),
        "mrr": avg(mrrs),
        "grounding_acc": avg(grounding_scores),
        "avg_latency_s": avg(latencies),
        "rows": rows,
    }


def main() -> None:
    questions = json.loads(DEFAULT_QUESTIONS_PATH.read_text(encoding="utf-8"))
    modes = ["vector", "hybrid", "graph_workflow"]
    summaries = [evaluate_mode(m, questions, k=4) for m in modes]

    DEFAULT_RESULTS_PATH.write_text(json.dumps(summaries, indent=2), encoding="utf-8")

    print("\n| Mode | Recall@4 | Precision@4 | MRR | Grounding/Refusal | Avg Latency (s) |")
    print("| --- | --- | --- | --- | --- | --- |")
    for s in summaries:
        print(
            f"| {s['mode']} | {s['recall@k']:.3f} | {s['precision@k']:.3f} | "
            f"{s['mrr']:.3f} | {s['grounding_acc']:.3f} | {s['avg_latency_s']:.2f} |"
        )
    print(f"\nSaved detailed results to {DEFAULT_RESULTS_PATH}")


if __name__ == "__main__":
    main()
