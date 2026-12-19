import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from embeddings.embedding_model import MODEL_NAME, load_model

DEFAULT_QDRANT_PATH = Path("data/qdrant_db")
DEFAULT_COLLECTION = "sentinelgraph_chunks"
DEFAULT_EMBEDDINGS_PATH = Path("data/processed/embeddings.npy")
DEFAULT_META_PATH = Path("data/processed/chunk_metadata.jsonl")


def get_client(qdrant_path: Path = DEFAULT_QDRANT_PATH) -> QdrantClient:
    qdrant_path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(qdrant_path))


def load_cached_vectors_and_meta(
    embeddings_path: Path = DEFAULT_EMBEDDINGS_PATH,
    meta_path: Path = DEFAULT_META_PATH,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    vectors = np.load(embeddings_path)
    records: list[dict[str, Any]] = []
    with meta_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if len(vectors) != len(records):
        raise ValueError(
            f"Mismatch: {len(vectors)} vectors vs {len(records)} metadata records"
        )
    return vectors, records


def index_chunks_in_qdrant(
    collection_name: str = DEFAULT_COLLECTION,
    qdrant_path: Path = DEFAULT_QDRANT_PATH,
    embeddings_path: Path = DEFAULT_EMBEDDINGS_PATH,
    meta_path: Path = DEFAULT_META_PATH,
    batch_size: int = 256,
    recreate: bool = True,
    client: QdrantClient | None = None,
) -> QdrantClient:
    vectors, records = load_cached_vectors_and_meta(embeddings_path, meta_path)
    vector_size = int(vectors.shape[1])
    active_client = client if client is not None else get_client(qdrant_path)

    if recreate and active_client.collection_exists(collection_name):
        active_client.delete_collection(collection_name)

    if not active_client.collection_exists(collection_name):
        active_client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )

    for start in range(0, len(records), batch_size):
        end = min(start + batch_size, len(records))
        points: list[PointStruct] = []
        for idx in range(start, end):
            rec = records[idx]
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
            points.append(
                PointStruct(
                    id=idx,
                    vector=vectors[idx].tolist(),
                    payload=payload,
                )
            )
        active_client.upsert(collection_name=collection_name, points=points)

    return active_client


def vector_search(
    query: str,
    top_k: int = 5,
    source_filter: str | None = None,
    collection_name: str = DEFAULT_COLLECTION,
    qdrant_path: Path = DEFAULT_QDRANT_PATH,
    client: QdrantClient | None = None,
) -> list[dict[str, Any]]:
    owns_client = client is None
    active_client = client if client is not None else get_client(qdrant_path)

    try:
        model = load_model(MODEL_NAME)
        query_vec = model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).tolist()

        q_filter = None
        if source_filter:
            q_filter = Filter(
                must=[FieldCondition(key="source", match=MatchValue(value=source_filter))]
            )

        response = active_client.query_points(
            collection_name=collection_name,
            query=query_vec,
            query_filter=q_filter,
            limit=top_k,
            with_payload=True,
        )

        results: list[dict[str, Any]] = []
        for pt in response.points:
            payload = pt.payload or {}
            results.append(
                {
                    "id": pt.id,
                    "score": float(pt.score),
                    "chunk_id": payload.get("chunk_id"),
                    "doc_id": payload.get("doc_id"),
                    "source": payload.get("source"),
                    "title": payload.get("title"),
                    "text": payload.get("text"),
                    "payload": payload,
                }
            )
        return results
    finally:
        if owns_client and active_client is not None:
            active_client.close()


if __name__ == "__main__":
    client = index_chunks_in_qdrant()
    try:
        info = client.get_collection(DEFAULT_COLLECTION)
        print(f"Collection '{DEFAULT_COLLECTION}' points count: {info.points_count}")

        sample_query = "Log4j2 remote code execution remediation"
        hits = vector_search(sample_query, top_k=3, client=client)
        print(f"\nTop {len(hits)} results for: '{sample_query}'")
        for rank, h in enumerate(hits, start=1):
            print(f"{rank}. [{h['source']}] {h['title']} (score={h['score']:.4f})")
    finally:
        client.close()