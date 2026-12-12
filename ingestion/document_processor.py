import html
import json
import re
from pathlib import Path
from typing import Any


def clean_text(text: str | None, max_chars: int = 3000) -> str:
    """Normalize whitespace, decode HTML entities, and bound overly long text."""
    if not text:
        return ""

    cleaned = html.unescape(text)
    cleaned = re.sub(r"\r\n?", "\n", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    if max_chars and len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip() + " ... [truncated]"

    return cleaned


def make_document(
    doc_id: str,
    source: str,
    title: str,
    text: str,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Build a standardized document dictionary; returns None if required fields are empty."""
    norm_id = (doc_id or "").strip()
    norm_source = (source or "").strip()
    norm_title = clean_text(title, max_chars=300)
    norm_text = clean_text(text)

    if not norm_id or not norm_source or not norm_text:
        return None

    return {
        "doc_id": norm_id,
        "source": norm_source,
        "title": norm_title or norm_id,
        "text": norm_text,
        "metadata": metadata or {},
    }


def deduplicate_documents(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove duplicate documents by doc_id while preserving first-seen order."""
    seen_ids: set[str] = set()
    unique_docs: list[dict[str, Any]] = []

    for doc in docs:
        doc_id = doc.get("doc_id")
        if not doc_id or doc_id in seen_ids:
            continue
        seen_ids.add(doc_id)
        unique_docs.append(doc)

    return unique_docs


def save_documents_jsonl(docs: list[dict[str, Any]], output_path: str | Path) -> Path:
    """Write normalized documents to a .jsonl file (one JSON object per line)."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    return path


def load_documents_jsonl(input_path: str | Path) -> list[dict[str, Any]]:
    """Read normalized documents back from a .jsonl file."""
    path = Path(input_path)
    docs: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                docs.append(json.loads(line))

    return docs