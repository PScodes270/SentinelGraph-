import json
from pathlib import Path
from typing import Any

from ingestion.document_processor import make_document

DEFAULT_NVD_PATH = Path("data/raw/nvd/nvd_sample.json")


def _extract_english_description(descriptions: list[dict[str, Any]]) -> str:
    for desc in descriptions or []:
        if desc.get("lang") == "en" and desc.get("value"):
            return desc["value"].strip()
    for desc in descriptions or []:
        if desc.get("value"):
            return desc["value"].strip()
    return ""


def _extract_cvss(metrics: dict[str, Any]) -> tuple[float | None, str | None]:
    if not isinstance(metrics, dict):
        return None, None

    metric_keys = [
        ("cvssMetricV40", "CVSS v4.0"),
        ("cvssMetricV31", "CVSS v3.1"),
        ("cvssMetricV30", "CVSS v3.0"),
    ]
    for key, label in metric_keys:
        entries = metrics.get(key) or []
        if entries:
            cvss_data = entries[0].get("cvssData") or {}
            score = cvss_data.get("baseScore")
            if score is not None:
                return float(score), label
    return None, None


def _extract_cwes(weaknesses: list[dict[str, Any]]) -> list[str]:
    cwes: list[str] = []
    for item in weaknesses or []:
        for desc in item.get("description") or []:
            val = (desc.get("value") or "").strip()
            if val and val not in cwes:
                cwes.append(val)
    return cwes


def load_nvd_documents(nvd_path: Path = DEFAULT_NVD_PATH) -> list[dict[str, Any]]:
    with nvd_path.open(encoding="utf-8") as f:
        data = json.load(f)

    records = data.get("vulnerabilities", [])
    docs: list[dict[str, Any]] = []

    for entry in records:
        cve = entry.get("cve") or {}
        cve_id = (cve.get("id") or "").strip()
        if not cve_id:
            continue

        description = _extract_english_description(cve.get("descriptions") or [])
        cvss_score, cvss_version = _extract_cvss(cve.get("metrics") or {})
        cwes = _extract_cwes(cve.get("weaknesses") or [])
        published = (cve.get("published") or "").strip()

        title = f"{cve_id} — NVD Vulnerability"

        text_parts = [
            f"CVE ID: {cve_id}",
            f"Published: {published}" if published else "",
            f"Severity ({cvss_version}): {cvss_score}" if cvss_score is not None else "",
            f"Weaknesses (CWE): {', '.join(cwes)}" if cwes else "",
            f"Description: {description}" if description else "",
        ]
        text = "\n".join(part for part in text_parts if part)

        metadata = {
            "cve_id": cve_id,
            "published": published,
            "cwes": cwes,
            "cvss_score": cvss_score,
            "cvss_version": cvss_version,
        }

        docs.append(
            make_document(
                doc_id=f"nvd:{cve_id}",
                source="nvd",
                title=title,
                text=text,
                metadata=metadata,
            )
        )

    return docs


if __name__ == "__main__":
    nvd_docs = load_nvd_documents()
    print(f"Loaded {len(nvd_docs)} NVD documents")
    if nvd_docs:
        print("Sample doc_id:", nvd_docs[0]["doc_id"])
        print("Sample title:", nvd_docs[0]["title"])
        print("Sample metadata:", nvd_docs[0]["metadata"])
        print("Sample text preview:\n", nvd_docs[0]["text"][:350])