
import json
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parents[2]

# ==========================================
# 1. MITRE ATT&CK
# ==========================================

mitre_path = BASE_DIR / "data/raw/mitre/enterprise-attack.json"

with open(mitre_path, encoding="utf-8") as f:
    mitre = json.load(f)

objects = mitre["objects"]

print("\n========== MITRE ATT&CK ==========")
print("Total objects:", len(objects))

counts = Counter(obj.get("type") for obj in objects)

print("\nObject distribution:")
for obj_type, count in counts.most_common():
    print(f"{obj_type}: {count}")

patterns = [
    obj for obj in objects
    if obj.get("type") == "attack-pattern"
    and not obj.get("revoked", False)
    and not obj.get("x_mitre_deprecated", False)
]

print("\nActive attack patterns:", len(patterns))

if patterns:
    sample = patterns[0]
    print("\nSample technique:")
    print("Name:", sample.get("name"))
    print("ID:", sample.get("id"))
    print("Description:", sample.get("description", "")[:300])


# ==========================================
# 2. NVD
# ==========================================

nvd_path = BASE_DIR / "data/raw/nvd/nvd_sample.json"

with open(nvd_path, encoding="utf-8") as f:
    nvd = json.load(f)

records = nvd.get("vulnerabilities", [])

print("\n========== NVD ==========")
print("Total CVE records:", len(records))

for record in records:
    cve = record.get("cve", {})

    print("\nCVE ID:", cve.get("id"))

    for description in cve.get("descriptions", []):
        if description.get("lang") == "en":
            print("Description:", description.get("value"))
            break

    print("Available CVSS versions:")

    metrics = cve.get("metrics", {})
    for metric_type, entries in metrics.items():
        print(metric_type, ":", len(entries))


# ==========================================
# 3. CISA KEV
# ==========================================

kev_path = BASE_DIR / "data/raw/cisa/kev_catalog.json"

with open(kev_path, encoding="utf-8") as f:
    kev = json.load(f)

vulnerabilities = kev.get("vulnerabilities", [])

print("\n========== CISA KEV ==========")
print("Total KEV records:", len(vulnerabilities))

print("Catalog date:", kev.get("dateReleased"))

target = "CVE-2021-44228"

match = next(
    (item for item in vulnerabilities
     if item.get("cveID") == target),
    None
)

if match:
    print("\nLog4Shell found in KEV!")
    print("Vendor:", match.get("vendorProject"))
    print("Product:", match.get("product"))
    print("Action:", match.get("requiredAction"))
else:
    print("\nLog4Shell not found in current KEV catalog.")
