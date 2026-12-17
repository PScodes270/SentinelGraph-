from __future__ import annotations
import json
import re
from pathlib import Path
from typing import Any

DEFAULT_DOCS_PATH = Path("data/processed/documents.jsonl")
DEFAULT_CHUNKS_PATH = Path("data/processed/chunks.jsonl")

CVE_PATTERN = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.IGNORECASE)
CWE_PATTERN = re.compile(r"\bCWE-\d+\b", re.IGNORECASE)
TECHNIQUE_PATTERN = re.compile(r"\bT\d{4}(?:\.\d{3})?\b")


def load_source_records(
    docs_path: Path = DEFAULT_DOCS_PATH,
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
) -> list[dict[str, Any]]:
    if docs_path.exists():
        records: list[dict[str, Any]] = []
        with docs_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    if chunks_path.exists():
        by_doc: dict[str, dict[str, Any]] = {}
        with chunks_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                ch = json.loads(line)
                doc_id = ch.get("doc_id") or ch.get("chunk_id")
                if doc_id not in by_doc:
                    by_doc[doc_id] = {
                        "doc_id": doc_id,
                        "source": ch.get("source", "unknown"),
                        "title": ch.get("title", ""),
                        "text": ch.get("text", ""),
                        "metadata": ch.get("metadata") or {},
                    }
                else:
                    by_doc[doc_id]["text"] += "\n" + ch.get("text", "")
        return list(by_doc.values())

    return []


def extract_entities_and_relations(
    record: dict[str, Any],
) -> tuple[list[tuple[str, dict[str, Any]]], list[tuple[str, str, str, dict[str, Any]]]]:
    """Return (nodes, edges) where each node is (node_id, attrs) and edge is (src, dst, rel, attrs)."""
    nodes: list[tuple[str, dict[str, Any]]] = []
    edges: list[tuple[str, str, str, dict[str, Any]]] = []

    source = record.get("source", "unknown")
    doc_id = record.get("doc_id", "")
    title = record.get("title", "")
    text = record.get("text", "")
    meta = record.get("metadata") or {}

    cve_ids = {m.upper() for m in CVE_PATTERN.findall(f"{title} {text}")}
    if meta.get("cve_id"):
        cve_ids.add(str(meta["cve_id"]).upper())

    cwe_ids = {m.upper() for m in CWE_PATTERN.findall(f"{title} {text}")}
    for cwe in meta.get("cwes") or []:
        cwe_str = str(cwe).upper()
        if CWE_PATTERN.fullmatch(cwe_str):
            cwe_ids.add(cwe_str)

    tech_ids = set(TECHNIQUE_PATTERN.findall(f"{title} {text}"))
    if meta.get("attack_id"):
        attack_val = str(meta["attack_id"]).strip()
        if TECHNIQUE_PATTERN.fullmatch(attack_val):
            tech_ids.add(attack_val)

    for cve in sorted(cve_ids):
        nodes.append((cve, {"type": "cve", "label": cve, "source": source}))

    for cwe in sorted(cwe_ids):
        nodes.append((cwe, {"type": "weakness", "label": cwe, "source": source}))

    for tech in sorted(tech_ids):
        label = title if source == "mitre_attack" and str(meta.get("attack_id")) == tech else tech
        nodes.append((tech, {"type": "technique", "label": label, "source": source}))

    vendor = (meta.get("vendor") or "").strip()
    product = (meta.get("product") or "").strip()
    if vendor:
        v_id = f"VENDOR:{vendor}"
        nodes.append((v_id, {"type": "vendor", "label": vendor, "source": source}))
    else:
        v_id = None

    if product:
        p_id = f"PRODUCT:{product}"
        nodes.append((p_id, {"type": "product", "label": product, "source": source}))
    else:
        p_id = None

    if v_id and p_id:
        edges.append((v_id, p_id, "PRODUCES", {"doc_id": doc_id, "source": source}))

    for cve in sorted(cve_ids):
        if p_id:
            edges.append((cve, p_id, "AFFECTS_PRODUCT", {"doc_id": doc_id, "source": source}))
        elif v_id:
            edges.append((cve, v_id, "AFFECTS_VENDOR", {"doc_id": doc_id, "source": source}))
        for cwe in sorted(cwe_ids):
            edges.append((cve, cwe, "HAS_WEAKNESS", {"doc_id": doc_id, "source": source}))
        for tech in sorted(tech_ids):
            edges.append((cve, tech, "MENTIONS_TECHNIQUE", {"doc_id": doc_id, "source": source}))

    for tactic in meta.get("tactics") or []:
        tactic_name = str(tactic).strip()
        if not tactic_name:
            continue
        t_id = f"TACTIC:{tactic_name}"
        nodes.append((t_id, {"type": "tactic", "label": tactic_name, "source": source}))
        for tech in sorted(tech_ids):
            edges.append((tech, t_id, "BELONGS_TO_TACTIC", {"doc_id": doc_id, "source": source}))

    return nodes, edges
