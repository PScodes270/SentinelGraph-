
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_CVE_RE = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.IGNORECASE)
_MITRE_RE = re.compile(r"\bT\d{4}(?:\.\d{3})?\b", re.IGNORECASE)


def _parse_ts(raw: Any) -> datetime | None:
    if not raw:
        return None
    s = str(raw).strip().replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        return None


def _normalize_record(rec: dict[str, Any], idx: int, upload_id: str) -> dict[str, Any]:
    ts = str(rec.get("timestamp") or rec.get("@timestamp") or rec.get("time") or "")
    event_type = str(rec.get("event_type") or rec.get("event") or rec.get("action") or "log_event")
    src_ip = str(rec.get("source_ip") or rec.get("src_ip") or rec.get("ip") or "")
    dst_host = str(rec.get("destination_host") or rec.get("host") or rec.get("hostname") or "")
    user = str(rec.get("username") or rec.get("user") or "")
    severity = str(rec.get("severity") or rec.get("level") or "info").lower()
    raw_msg = str(rec.get("message") or rec.get("msg") or json.dumps(rec, ensure_ascii=False))

    blob = f"{ts} {event_type} {src_ip} {dst_host} {user} {severity} {raw_msg}"
    ips = sorted(set(_IPV4_RE.findall(blob)))
    cves = sorted({m.upper() for m in _CVE_RE.findall(blob)})
    techniques = sorted({m.upper() for m in _MITRE_RE.findall(blob)})

    summary = (
        f"[{ts or 'no-ts'}] type={event_type} severity={severity} "
        f"src_ip={src_ip or '-'} host={dst_host or '-'} user={user or '-'} "
        f"iocs={','.join(ips) or '-'} cves={','.join(cves) or '-'} mitre={','.join(techniques) or '-'} "
        f"| {raw_msg}"
    )

    return {
        "chunk_id": f"upload:{upload_id}#evt_{idx}",
        "source": "company_logs",
        "upload_id": upload_id,
        "title": f"{event_type} ({dst_host or src_ip or 'event'})",
        "text": summary,
        "score": 0.0,
        "metadata": {
            "timestamp": ts,
            "parsed_ts": _parse_ts(ts).isoformat() if _parse_ts(ts) else None,
            "event_type": event_type,
            "source_ip": src_ip,
            "destination_host": dst_host,
            "username": user,
            "severity": severity,
            "ips": ips,
            "cves": cves,
            "techniques": techniques,
        },
    }


def parse_uploaded_logs(
    filename: str,
    content: bytes,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (upload_id, event_chunks, window_chunks)."""
    upload_id = hashlib.sha256(content).hexdigest()[:10]
    ext = Path(filename).suffix.lower()
    text = content.decode("utf-8", errors="replace")

    records: list[dict[str, Any]] = []
    if ext == ".jsonl":
        for line in text.splitlines():
            line = line.strip()
            if line:
                obj = json.loads(line)
                records.append(obj if isinstance(obj, dict) else {"message": str(obj)})
    elif ext == ".json":
        obj = json.loads(text)
        if isinstance(obj, list):
            records = [r if isinstance(r, dict) else {"message": str(r)} for r in obj]
        elif isinstance(obj, dict):
            records = obj.get("events") if isinstance(obj.get("events"), list) else [obj]
    elif ext == ".csv":
        reader = csv.DictReader(io.StringIO(text))
        records = [dict(row) for row in reader]
    else:
        for i, line in enumerate(text.splitlines()):
            if line.strip():
                records.append({"event_type": "raw_log", "line": i + 1, "message": line.strip()})

    events = [_normalize_record(r, i, upload_id) for i, r in enumerate(records)]

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ev in events:
        meta = ev["metadata"]
        key_entity = meta["source_ip"] or meta["destination_host"] or "global"
        ts_iso = meta["parsed_ts"] or ""
        bucket = ts_iso[:16] if ts_iso else "no-window"
        buckets[f"{key_entity}|{bucket}"].append(ev)

    windows: list[dict[str, Any]] = []
    for w_idx, (key, grp) in enumerate(buckets.items()):
        if len(grp) < 2:
            continue
        all_cves = sorted({c for e in grp for c in e["metadata"]["cves"]})
        all_tech = sorted({t for e in grp for t in e["metadata"]["techniques"]})
        all_users = sorted({u for e in grp for u in [e["metadata"]["username"]] if u})
        lines = [e["text"] for e in grp[:12]]
        windows.append(
            {
                "chunk_id": f"upload:{upload_id}#win_{w_idx}",
                "source": "company_logs_window",
                "upload_id": upload_id,
                "title": f"Investigation Window ({key}, {len(grp)} events)",
                "text": (
                    f"Window {key} | users={','.join(all_users) or '-'} | "
                    f"cves={','.join(all_cves) or '-'} | mitre={','.join(all_tech) or '-'}\n"
                    + "\n".join(lines)
                ),
                "score": 0.0,
                "metadata": {
                    "window_key": key,
                    "event_count": len(grp),
                    "cves": all_cves,
                    "techniques": all_tech,
                },
            }
        )

    return upload_id, events, windows


def extract_log_seeds(events: list[dict[str, Any]]) -> list[str]:
    """Extract CVE/MITRE IDs from uploaded logs to seed the existing CTI graph."""
    seeds: list[str] = []
    seen: set[str] = set()
    for ev in events:
        meta = ev.get("metadata") or {}
        for tok in list(meta.get("cves") or []) + list(meta.get("techniques") or []):
            up = str(tok).upper()
            if up not in seen:
                seen.add(up)
                seeds.append(up)
    return seeds[:12]
