import re
import sys
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from retrieval.vector_search import (
    DEFAULT_COLLECTION,
    DEFAULT_META_PATH,
    DEFAULT_QDRANT_PATH,
    get_client,
    load_cached_vectors_and_meta,
    vector_search,
)

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*")


def tokenize(text: str) -> list[str]:
    return [m.group(0).lower() for m in TOKEN_PATTERN.finditer(text or "")]


def _record_searchable_text(rec: dict[str, Any]) -> str:
    meta = rec.get("metadata") or {}
    parts = [
        str(rec.get("chunk_id") or ""),
        str(rec.get("doc_id") or ""),
        str(rec.get("source") or ""),
        str(rec.get("title") or ""),
        str(meta.get("cve_id") or ""),
        str(meta.get("attack_id") or ""),
        str(meta.get("vendor") or ""),
        str(meta.get("product") or ""),
        str(rec.get("text") or ""),
    ]
    return " ".join(parts)


class HybridRetriever:
    def __init__(
        self,
        meta_path: Path = DEFAULT_META_PATH,
        qdrant_path: Path = DEFAULT_QDRANT_PATH,
        collection_name: str = DEFAULT_COLLECTION,
        rrf_k: int = 60,
    ) -> None:
        self.meta_path = meta_path
        self.qdrant_path = qdrant_path
        self.collection_name = collection_name
        self.rrf_k = rrf_k

        _, self.records = load_cached_vectors_and_meta(
            meta_path=self.meta_path,
        )
        self.by_chunk_id: dict[str, dict[str, Any]] = {
            r["chunk_id"]: r for r in self.records
        }
        self._corpus_tokens = [tokenize(_record_searchable_text(r)) for r in self.records]
        self.bm25 = BM25Okapi(self._corpus_tokens)

    def bm25_search(
        self,
        query: str,
        top_k: int = 10,
        source_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        scores = self.bm25.get_scores(q_tokens)
        ranked_indices = sorted(
            range(len(self.records)),
            key=lambda i: float(scores[i]),
            reverse=True,
        )

        hits: list[dict[str, Any]] = []
        for idx in ranked_indices:
            rec = self.records[idx]
            if source_filter and rec.get("source") != source_filter:
                continue
            score = float(scores[idx])
            if score <= 0.0:
                break
            meta = rec.get("metadata") or {}
            payload = {
                "chunk_id": rec["chunk_id"],
                "doc_id": rec["doc_id"],
                "source": rec["source"],
                "title": rec["title"],
                "text": rec["text"],
                "cve_id": meta.get("cve_id"),
                "attack_id": meta.get("attack_id"),
                "vendor": meta.get("vendor"),
                "product": meta.get("product"),
            }
            hits.append(
                {
                    "id": idx,
                    "score": score,
                    "chunk_id": rec["chunk_id"],
                    "doc_id": rec["doc_id"],
                    "source": rec["source"],
                    "title": rec["title"],
                    "text": rec["text"],
                    "payload": payload,
                }
            )
            if len(hits) >= top_k:
                break
        return hits

    def hybrid_search(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20,
        source_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        client = get_client(self.qdrant_path)
        try:
            dense_hits = vector_search(
                query=query,
                top_k=candidate_k,
                source_filter=source_filter,
                collection_name=self.collection_name,
                qdrant_path=self.qdrant_path,
                client=client,
            )
        finally:
            client.close()

        sparse_hits = self.bm25_search(
            query=query,
            top_k=candidate_k,
            source_filter=source_filter,
        )

        rrf_scores: dict[str, float] = {}
        merged_items: dict[str, dict[str, Any]] = {}
        hit_sources: dict[str, list[str]] = {}

        for rank, h in enumerate(dense_hits, start=1):
            cid = h["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)
            merged_items[cid] = dict(h)
            hit_sources.setdefault(cid, []).append(f"dense#{rank}")

        for rank, h in enumerate(sparse_hits, start=1):
            cid = h["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)
            if cid not in merged_items:
                merged_items[cid] = dict(h)
            hit_sources.setdefault(cid, []).append(f"bm25#{rank}")

        ranked_cids = sorted(
            rrf_scores.keys(),
            key=lambda cid: rrf_scores[cid],
            reverse=True,
        )[:top_k]

        results: list[dict[str, Any]] = []
        for cid in ranked_cids:
            item = merged_items[cid]
            item["rrf_score"] = round(rrf_scores[cid], 6)
            item["score"] = item["rrf_score"]
            item["retrieval_signals"] = hit_sources.get(cid, [])
            results.append(item)
        return results


if __name__ == "__main__":
    retriever = HybridRetriever()
    test_q = "What is CVE-2021-44228 and what remediation is recommended?"
    hits = retriever.hybrid_search(test_q, top_k=4)
    print(f"Hybrid (BM25 + Dense + RRF) top results for:\n  {test_q}\n")
    for i, h in enumerate(hits, start=1):
        print(
            f"{i}. [{h['source']}] {h['chunk_id']} | rrf={h['rrf_score']:.6f} "
            f"| signals={','.join(h['retrieval_signals'])} | {h['title']}"
        )
