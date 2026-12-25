"""Download one signature via meta.persistent_id, check sha256, and print columns."""

from __future__ import annotations

import gzip
import hashlib
import io
from pathlib import Path
import time
import pandas as pd
import requests

BASE_URL = "https://maayanlab.cloud/sigcom-lincs/metadata-api"


def post_with_retry(url: str, payload: dict, timeout: int = 90, retries: int = 4) -> requests.Response:
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.post(url, json=payload, timeout=timeout)
            resp.raise_for_status()
            return resp
        except Exception as exc:
            last_exc = exc
            print(f"POST attempt {attempt}/{retries} failed ({type(exc).__name__}): {exc}")
            if attempt < retries:
                time.sleep(2 * attempt)
    assert last_exc is not None
    raise last_exc


def get_with_retry(url: str, timeout: int = 90, retries: int = 4) -> requests.Response:
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            return resp
        except Exception as exc:
            last_exc = exc
            print(f"GET attempt {attempt}/{retries} failed ({type(exc).__name__}): {exc}")
            if attempt < retries:
                time.sleep(2 * attempt)
    assert last_exc is not None
    raise last_exc


def main() -> None:
    query = {
        "filter": {
            "where": {"meta.pert_name": "rolipram"},
            "limit": 1000,
            "skip": 0,
        }
    }
    resp = post_with_retry(f"{BASE_URL}/signatures/find", query, timeout=90, retries=4)
    sigs = resp.json()
    if not isinstance(sigs, list) or not sigs:
        raise RuntimeError("No signatures returned for probe perturbation.")

    chosen = None
    for s in sigs:
        meta = s.get("meta", {})
        if meta.get("persistent_id"):
            chosen = s
            break
    if chosen is None:
        raise RuntimeError("No signature with meta.persistent_id found.")

    meta = chosen["meta"]
    pid = meta["persistent_id"]
    expected_sha = meta.get("sha256")
    url = pid if str(pid).startswith("http") else f"{BASE_URL}/../{str(pid).lstrip('/')}"

    print("Requesting URL:", url)
    dl = get_with_retry(url, timeout=90, retries=4)
    raw_bytes = dl.content

    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    print(f"Expected SHA-256: {expected_sha}")
    print(f"Actual   SHA-256: {actual_sha}")
    if expected_sha and actual_sha.lower() != str(expected_sha).lower():
        print("WARNING: SHA-256 checksum did not match raw response bytes.")

    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_gz = raw_dir / "sample_signature.tsv.gz"
    out_gz.write_bytes(raw_bytes)

    if raw_bytes[:2] == b"\x1f\x8b":
        with gzip.GzipFile(fileobj=io.BytesIO(raw_bytes)) as gz:
            df = pd.read_csv(gz, sep="\t")
        print("Parsed DataFrame shape:", df.shape)
        print("Columns:", list(df.columns))
        print(df.head(5))
    else:
        print("Response is not gzipped; first 300 chars:")
        print(raw_bytes[:300].decode("utf-8", errors="replace"))


if __name__ == "__main__":
    main()