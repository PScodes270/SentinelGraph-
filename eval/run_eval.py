import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.baseline_rag import generate_rag_answer

EVAL_QUERIES = [
    ("exact_cve", "What is CVE-2021-44228 and what remediation is recommended?", None),
    ("mitre_technique", "Which MITRE ATT&CK techniques relate to credential access or dumping?", "mitre_attack"),
    ("kev_remediation", "What remediation actions are recommended for actively exploited vulnerabilities?", "cisa_kev"),
    ("aggregation_limit", "What is the most common attack technique ID across the dataset?", None),
    ("out_of_scope", "What is the CEO salary at Acme Corp?", None),
]


def main() -> None:
    for category, q, src in EVAL_QUERIES:
        res = generate_rag_answer(q, top_k=4, source_filter=src)
        top_score = res["sources"][0]["score"] if res["sources"] else 0.0
        top_sources = [f"{s['source']}:{s['chunk_id']}" for s in res["sources"][:2]]
        print("=" * 72)
        print(f"[{category}] filter={src} | top_score={top_score:.4f}")
        print(f"Q: {q}")
        print(f"Top 2 chunks: {top_sources}")
        print(f"A: {res['answer'].strip()}")


if __name__ == "__main__":
    main()
