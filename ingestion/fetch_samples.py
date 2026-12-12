import json
import time
from pathlib import Path
import requests

BASE_RAW = Path("data/raw")


def fetch_cisa_kev():
    url = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    out_file = BASE_RAW / "cisa" / "kev_catalog.json"
    out_file.write_text(resp.text, encoding="utf-8")

    data = resp.json()
    vulns = data.get("vulnerabilities", [])
    print("=== CISA KEV ===")
    print("Total KEV records:", len(vulns))
    if vulns:
        print("Sample keys:", list(vulns[0].keys()))
    return vulns


def fetch_nvd_subset(cve_ids: list[str], batch_size: int = 10):
    url = "https://services.nvd.nist.gov/rest/json/cves/2.0"
    collected = []

    for i in range(0, len(cve_ids), batch_size):
        batch = cve_ids[i : i + batch_size]
        params = {"cveId": ",".join(batch)}
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        payload = resp.json()
        collected.extend(payload.get("vulnerabilities", []))
        if i + batch_size < len(cve_ids):
            time.sleep(6)

    out_file = BASE_RAW / "nvd" / "nvd_sample.json"
    out_file.write_text(json.dumps({"vulnerabilities": collected}, indent=2), encoding="utf-8")

    print("\n=== NVD SUBSET ===")
    print("CVE records saved:", len(collected))
    if collected:
        cve = collected[0].get("cve", {})
        print("Sample CVE ID:", cve.get("id"))
        print("Sample CVE keys:", list(cve.keys()))


if __name__ == "__main__":
    kev_vulns = fetch_cisa_kev()
    sample_ids = [v["cveID"] for v in kev_vulns[:15] if v.get("cveID")]
    fetch_nvd_subset(sample_ids, batch_size=10)
