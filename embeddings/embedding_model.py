
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_CHUNKS_PATH = Path("data/processed/chunks.jsonl")
DEFAULT_EMBEDDINGS_PATH = Path("data/processed/embeddings.npy")
DEFAULT_META_PATH = Path("data/processed/chunk_metadata.jsonl")


def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(model_name: str = MODEL_NAME) -> SentenceTransformer:
    return SentenceTransformer(model_name, device=get_device())


def generate_and_cache_embeddings(
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    embeddings_path: Path = DEFAULT_EMBEDDINGS_PATH,
    meta_path: Path = DEFAULT_META_PATH,
    model_name: str = MODEL_NAME,
    batch_size: int = 64,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    chunks: list[dict[str, Any]] = []
    with chunks_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))

    texts = [c["text"] for c in chunks]
    model = load_model(model_name)

    vectors = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)

    embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(embeddings_path, vectors)

    with meta_path.open("w", encoding="utf-8") as out:
        for idx, c in enumerate(chunks):
            record = {
                "vector_index": idx,
                "chunk_id": c["chunk_id"],
                "doc_id": c["doc_id"],
                "source": c["source"],
                "title": c["title"],
                "text": c["text"],
                "metadata": c.get("metadata", {}),
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")

    return vectors, chunks


if __name__ == "__main__":
    print(f"Using device: {get_device()} | Model: {MODEL_NAME}")
    vecs, chunk_list = generate_and_cache_embeddings()
    print(f"Saved embeddings shape: {vecs.shape} -> {DEFAULT_EMBEDDINGS_PATH}")
    print(f"Saved chunk metadata count: {len(chunk_list)} -> {DEFAULT_META_PATH}")
