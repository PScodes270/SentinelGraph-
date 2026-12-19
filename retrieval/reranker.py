
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from sentence_transformers import CrossEncoder

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from retrieval.hybrid_search import HybridRetriever

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@lru_cache(maxsize=1)
def load_reranker(model_name: str = DEFAULT_RERANKER_MODEL) -> CrossEncoder:
    return CrossEncoder(model_name, device=_get_device())


def rerank_candidates(
    query: str,
    candidates: list[dict[str, Any]],
    top_k: int = 4,
    model_name: str = DEFAULT_RERANKER_MODEL,
) -> list[dict[str, Any]]:
    if not candidates:
        return []
    if top_k <= 0:
        return []

    model = load_reranker(model_name)
    pairs = [(query, c.get("text") or "") for c in candidates]
    raw_scores = model.predict(pairs, show_progress_bar=False)

    rescored: list[tuple[float, dict[str, Any]]] = []
    for cand, score in zip(candidates, raw_scores):
        item = dict(cand)
        item["rerank_score"] = round(float(score), 6)
        item["pre_rerank_score"] = item.get("score")
        item["score"] = item["rerank_score"]
        rescored.append((float(score), item))

    rescored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in rescored[:top_k]]


if __name__ == "__main__":
    retriever = HybridRetriever()
    test_query = "What remediation is recommended for CVE-2021-44228 and when are temporary mitigations acceptable?"
    candidates = retriever.hybrid_search(test_query, top_k=12, candidate_k=20)
    reranked = rerank_candidates(test_query, candidates, top_k=4)

    print(f"Query: {test_query}\n")
    print("Top 4 after Cross-Encoder Reranking:")
    for rank, h in enumerate(reranked, start=1):
        print(
            f"{rank}. [{h['source']}] {h['chunk_id']} | rerank={h['rerank_score']:.4f} "
            f"| pre={h.get('pre_rerank_score')} | {h['title']}"
        )
