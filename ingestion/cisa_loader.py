import json
from pathlib import Path
from typing import Any

from ingestion.document_processor import make_document

DEFAULT_KEV_PATH = Path("data/raw/cisa/kev_catalog.json")


def load_cisa_documents(kev_path: Path = DEFAULT_KEV_PATH) -> list[dict[str, Any]]:
    with kev_path.open(encoding="utf-8") as f:
        data = json.load(f)

    vulns = data.get("vulnerabilities", [])
    docs: list[dict[str, Any]] = []

    for item in vulns:
        cve_id = (item.get("cveID") or "").strip()
        if not cve_id:
            continue

        vuln_name = (item.get("vulnerabilityName") or "").strip()
        vendor = (item.get("vendorProject") or "").strip()
        product = (item.get("product") or "").strip()
        description = (item.get("shortDescription") or "").strip()
        required_action = (item.get("requiredAction") or "").strip()
        ransomware = (item.get("knownRansomwareCampaignUse") or "Unknown").strip()
        date_added = (item.get("dateAdded") or "").strip()
        due_date = (item.get("dueDate") or "").strip()
        cwes = item.get("cwes") or []

        title = f"{cve_id} — {vuln_name}" if vuln_name else cve_id

        text_parts = [
            f"CVE ID: {cve_id}",
            f"Vulnerability Name: {vuln_name}" if vuln_name else "",
            f"Vendor: {vendor}" if vendor else "",
            f"Product: {product}" if product else "",
            f"Known Ransomware Campaign Use: {ransomware}",
            f"Description: {description}" if description else "",
            f"Required Remediation Action: {required_action}" if required_action else "",
        ]
        text = "\n".join(part for part in text_parts if part)

        metadata = {
            "cve_id": cve_id,
            "vendor": vendor,
            "product": product,
            "ransomware_use": ransomware,
            "date_added": date_added,
            "due_date": due_date,
            "cwes": cwes,
        }

        docs.append(
            make_document(
                doc_id=f"cisa_kev:{cve_id}",
                source="cisa_kev",
                title=title,
                text=text,
                metadata=metadata,
            )
        )

    return docs


if __name__ == "__main__":
    cisa_docs = load_cisa_documents()
    print(f"Loaded {len(cisa_docs)} CISA KEV documents")
    if cisa_docs:
        print("Sample doc_id:", cisa_docs[0]["doc_id"])
        print("Sample title:", cisa_docs[0]["title"])
        print("Sample text preview:\n", cisa_docs[0]["text"][:350])