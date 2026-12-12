import json
from pathlib import Path
from typing import Any

DEFAULT_DOCS_PATH = Path("data/processed/documents.jsonl")
DEFAULT_CHUNKS_PATH = Path("data/processed/chunks.jsonl")


def chunk_text(text: str, chunk_size: int = 2000, overlap: int = 250) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - overlap)

    while start < len(text):
        end = min(len(text), start + chunk_size)
        if end < len(text):
            split_pos = max(
                text.rfind("\n", start + step // 2, end),
                text.rfind(" ", start + step // 2, end),
            )
            if split_pos > start:
                end = split_pos

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)

    return chunks


def build_chunks(
    docs_path: Path = DEFAULT_DOCS_PATH,
    output_path: Path = DEFAULT_CHUNKS_PATH,
    chunk_size: int = 2000,
    overlap: int = 250,
) -> list[dict[str, Any]]:
    all_chunks: list[dict[str, Any]] = []

    with docs_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            doc = json.loads(line)
            parts = chunk_text(doc.get("text", ""), chunk_size=chunk_size, overlap=overlap)
            total_chunks = len(parts)

            for idx, part in enumerate(parts):
                chunk_id = f"{doc['doc_id']}#chunk_{idx}"
                meta = dict(doc.get("metadata") or {})
                meta.update(
                    {
                        "parent_doc_id": doc["doc_id"],
                        "source": doc["source"],
                        "title": doc["title"],
                        "chunk_index": idx,
                        "total_chunks": total_chunks,
                    }
                )
                all_chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "doc_id": doc["doc_id"],
                        "source": doc["source"],
                        "title": doc["title"],
                        "text": part,
                        "metadata": meta,
                    }
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as out:
        for chunk in all_chunks:
            out.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    return all_chunks


if __name__ == "__main__":
    chunks = build_chunks()
    print(f"Created {len(chunks)} chunks -> {DEFAULT_CHUNKS_PATH}")
    if chunks:
        print("Sample chunk_id:", chunks[0]["chunk_id"])
        print("Sample length (chars):", len(chunks[0]["text"]))
