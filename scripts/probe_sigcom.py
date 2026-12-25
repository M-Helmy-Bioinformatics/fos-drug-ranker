"""Probe SigCom LINCS metadata API endpoints and save one sample record."""

from __future__ import annotations

import json
from pathlib import Path
import requests

BASE_URL = "https://maayanlab.cloud/sigcom-lincs/metadata-api"


def main() -> None:
    out_dir = Path("data/raw")
    out_dir.mkdir(parents=True, exist_ok=True)

    libs_resp = requests.get(f"{BASE_URL}/libraries", timeout=30)
    libs_resp.raise_for_status()
    libs_data = libs_resp.json()
    print(f"GET /libraries status={libs_resp.status_code}, type={type(libs_data).__name__}")

    l1000_lib = None
    items = libs_data if isinstance(libs_data, list) else libs_data.get("results", [])
    for item in items:
        text = json.dumps(item).lower()
        if "l1000" in text and ("cp" in text or "compound" in text or "chemical" in text):
            l1000_lib = item
            break

    query = {
        "filter": {
            "where": {"meta.pert_name": "rolipram"},
            "limit": 1000,
            "skip": 0,
        }
    }
    sig_resp = requests.post(f"{BASE_URL}/signatures/find", json=query, timeout=30)
    sig_resp.raise_for_status()
    sig_data = sig_resp.json()

    sample_record = {
        "libraries_sample": items[:3] if isinstance(items, list) else items,
        "matched_l1000_library": l1000_lib,
        "signature_find_sample": sig_data[:1] if isinstance(sig_data, list) else sig_data,
    }
    out_path = out_dir / "sigcom_probe_record.json"
    out_path.write_text(json.dumps(sample_record, indent=2), encoding="utf-8")
    print(f"Saved sample probe output to {out_path}")


if __name__ == "__main__":
    main()