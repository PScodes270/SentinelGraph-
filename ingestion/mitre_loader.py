import json
from pathlib import Path
from typing import Any

from ingestion.cisa_loader import load_cisa_documents
from ingestion.document_processor import deduplicate_documents, make_document, save_documents_jsonl
from ingestion.nvd_loader import load_nvd_documents

DEFAULT_MITRE_PATH = Path("data/raw/mitre/enterprise-attack.json")
DEFAULT_OUTPUT_PATH = Path("data/processed/documents.jsonl")


def _extract_mitre_id_and_url(ext_refs: list[dict[str, Any]]) -> tuple[str | None, str | None]:
    for ref in ext_refs or []:
        if ref.get("source_name") == "mitre-attack" and ref.get("external_id"):
            return ref["external_id"].strip(), ref.get("url")
    for ref in ext_refs or []:
        if ref.get("external_id"):
            return ref["external_id"].strip(), ref.get("url")
    return None, None


def _extract_tactics(phases: list[dict[str, Any]]) -> list[str]:
    tactics: list[str] = []
    for phase in phases or []:
        name = (phase.get("phase_name") or "").strip()
        if name and name not in tactics:
            tactics.append(name)
    return tactics


def load_mitre_documents(
    mitre_path: Path = DEFAULT_MITRE_PATH,
    include_types: tuple[str, ...] = ("attack-pattern", "course-of-action"),
) -> list[dict[str, Any]]:
    with mitre_path.open(encoding="utf-8") as f:
        bundle = json.load(f)

    objects = bundle.get("objects", [])
    docs: list[dict[str, Any]] = []

    for obj in objects:
        obj_type = obj.get("type")
        if obj_type not in include_types:
            continue
        if obj.get("revoked") is True or obj.get("x_mitre_deprecated") is True:
            continue

        stix_id = (obj.get("id") or "").strip()
        name = (obj.get("name") or "").strip()
        description = (obj.get("description") or "").strip()
        attack_id, url = _extract_mitre_id_and_url(obj.get("external_references") or [])
        tactics = _extract_tactics(obj.get("kill_chain_phases") or [])

        identifier = attack_id or stix_id
        if not identifier or not name:
            continue

        kind_label = "Technique" if obj_type == "attack-pattern" else "Mitigation"
        title = f"{identifier} — {name} ({kind_label})"

        text_parts = [
            f"MITRE ATT&CK {kind_label}: {identifier} ({name})",
            f"Tactics: {', '.join(tactics)}" if tactics else "",
            f"Description: {description}" if description else "",
        ]
        text = "\n".join(part for part in text_parts if part)

        metadata = {
            "attack_id": attack_id,
            "stix_id": stix_id,
            "object_type": obj_type,
            "name": name,
            "tactics": tactics,
            "url": url,
        }

        docs.append(
            make_document(
                doc_id=f"mitre_attack:{identifier}",
                source="mitre_attack",
                title=title,
                text=text,
                metadata=metadata,
            )
        )

    return docs


if __name__ == "__main__":
    cisa_docs = load_cisa_documents()
    nvd_docs = load_nvd_documents()
    mitre_docs = load_mitre_documents()

    combined = deduplicate_documents(cisa_docs + nvd_docs + mitre_docs)
    save_documents_jsonl(combined, DEFAULT_OUTPUT_PATH)

    print(f"CISA KEV docs: {len(cisa_docs)}")
    print(f"NVD docs:      {len(nvd_docs)}")
    print(f"MITRE docs:    {len(mitre_docs)}")
    print(f"Total unique docs saved to {DEFAULT_OUTPUT_PATH}: {len(combined)}")