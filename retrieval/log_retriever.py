
from __future__ import annotations

import re
from typing import Any

try:
    from rank_bm25 import BM25Okapi
except ImportError:  # pragma: no cover
    BM25Okapi = None


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_.-]+", (text or "").lower())


def search_uploaded_logs(
    query: str,
    log_chunks: list[dict[str, Any]],
    top_k: int = 6,
) -> list[dict[str, Any]]:
    if not log_chunks:
        return []

    q_tokens = _tokenize(query)
    if not q_tokens:
        return [dict(c, score=0.1) for c in log_chunks[:top_k]]

    corpus = [_tokenize(f"{c.get('title', '')} {c.get('text', '')}") for c in log_chunks]
    scored: list[tuple[float, dict[str, Any]]] = []

    if BM25Okapi is not None and any(corpus):
        bm25 = BM25Okapi(corpus)
        scores = bm25.get_scores(q_tokens)
        for score, chunk in zip(scores, log_chunks):
            item = dict(chunk)
            item["score"] = float(score)
            scored.append((float(score), item))
    else:
        q_set = set(q_tokens)
        for tokens, chunk in zip(corpus, log_chunks):
            overlap = len(q_set.intersection(tokens)) / max(len(q_set), 1)
            item = dict(chunk)
            item["score"] = float(overlap)
            scored.append((float(overlap), item))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    top = [item for _, item in scored[:top_k]]
    if top and all(item["score"] == 0.0 for item in top):
        return [dict(c, score=0.05) for c in log_chunks[:top_k]]
    return top
