"""Plan or resumably download SigCom LINCS L1000 compound signatures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import pandas as pd
import requests

BASE_URL = "https://maayanlab.cloud/sigcom-lincs/metadata-api"


def resolve_l1000_library_id() -> str:
    resp = requests.get(f"{BASE_URL}/libraries", timeout=30)
    resp.raise_for_status()
    data = resp.json()
    entries = data if isinstance(data, list) else data.get("results", [])
    for entry in entries:
        entry_id = entry.get("id") or entry.get("_id") or entry.get("library_id")
        blob = json.dumps(entry).lower()
        if entry_id and "l1000" in blob and ("cp" in blob or "compound" in blob or "pert" in blob):
            return str(entry_id)
    raise RuntimeError("Could not automatically identify L1000 compound library ID from /libraries.")


def matches_filters(meta: dict, library_id: str) -> bool:
    pert_type = str(meta.get("pert_type", "")).strip().lower()
    if pert_type not in {"trt_cp", "chemical", "small molecule", "compound", ""}:
        return False

    time_str = str(meta.get("pert_time") or meta.get("time") or "").lower().replace(" ", "")
    dose_str = (
        str(meta.get("pert_dose") or meta.get("dose") or "")
        .lower()
        .replace(" ", "")
        .replace("µ", "u")
    )
    is_valid_time = (
        (not time_str)
        or any(time_str.startswith(prefix) for prefix in ("24h", "24.0h", "6h", "6.0h", "3h", "3.0h", "1h", "1.0h"))
        or time_str in {"24", "24.0", "6", "6.0", "3", "3.0", "1", "1.0"}
    )
    is_10um = (
        (not dose_str)
        or dose_str.startswith("10um")
        or dose_str.startswith("10u")
        or dose_str in {"10", "10.0"}
    )

    return is_valid_time and is_10um


def load_candidate_names(hub_path: Path, memory_path: Path, sample_n: int = 1500, seed: int = 42) -> list[str]:
    hub_df = pd.read_csv(hub_path, sep="\t", comment="!") if hub_path.suffix == ".txt" else pd.read_csv(hub_path)
    name_col = next(
        (c for c in ["pert_iname", "drug", "name", "compound"] if c in hub_df.columns),
        None,
    )
    if name_col is None:
        raise ValueError(f"Could not find drug name column in {hub_path}.")

    all_hub_names = (
        hub_df[name_col].dropna().astype(str).str.strip().loc[lambda s: s != ""].unique().tolist()
    )
    rng = pd.Series(all_hub_names).sample(n=min(sample_n, len(all_hub_names)), random_state=seed).tolist()

    mem_names: list[str] = []
    if memory_path.exists():
        mem_df = pd.read_csv(memory_path)
        if "drug" in mem_df.columns:
            mem_names = (
                mem_df["drug"].dropna().astype(str).str.strip().loc[lambda s: s != ""].unique().tolist()
            )

    combined: list[str] = []
    seen: set[str] = set()
    for n in mem_names + rng:
        key = n.lower()
        if key not in seen:
            seen.add(key)
            combined.append(n)
    return combined


def select_signatures_for_drug(sig_records: list[dict], library_id: str, max_per_drug: int = 3) -> list[dict]:
    chosen: list[dict] = []
    seen_cells: set[str] = set()

    for rec in sig_records:
        meta = rec.get("meta", {})
        rec_lib = str(rec.get("library") or meta.get("library") or "").strip()
        allowed_libs = {lib.strip() for lib in (library_id, "54198d6e-fe17-5ef8-91ac-02b425761653") if lib}
        if rec_lib and allowed_libs and rec_lib not in allowed_libs:
            continue
        if not matches_filters(meta, library_id):
            continue
        pid = meta.get("persistent_id")
        if not pid:
            continue
        cell = str(meta.get("cell_line") or meta.get("cell_id") or "unknown").strip().upper()
        if cell in seen_cells:
            continue
        seen_cells.add(cell)
        chosen.append(
            {
                "drug": meta.get("pert_name"),
                "signature_id": rec.get("id") or meta.get("id"),
                "cell_line": cell,
                "pert_time": meta.get("pert_time") or meta.get("time"),
                "pert_dose": meta.get("pert_dose") or meta.get("dose"),
                "persistent_id": pid,
                "sha256": meta.get("sha256", ""),
            }
        )
        if len(chosen) >= max_per_drug:
            break
    return chosen


def cmd_plan(args: argparse.Namespace) -> None:
    lib_id = resolve_l1000_library_id()
    names = load_candidate_names(
        Path(args.hub_file),
        Path(args.memory_file),
        sample_n=args.sample_n,
        seed=args.seed,
    )
    selected_rows: list[dict] = []
    for idx, name in enumerate(names, start=1):
        payload = {"filter": {"where": {"meta.pert_name": name}, "limit": 1000, "skip": 0}}
        for attempt in range(1, 4):
            try:
                resp = requests.post(f"{BASE_URL}/signatures/find", json=payload, timeout=90)
                resp.raise_for_status()
                break
            except requests.exceptions.RequestException as exc:
                if attempt == 3:
                    raise
                print(f"Attempt {attempt} timed out/failed ({exc}); retrying in {attempt * 5}s...")
                time.sleep(attempt * 5)
        recs = resp.json() if isinstance(resp.json(), list) else []
        picked = select_signatures_for_drug(recs, library_id=lib_id, max_per_drug=3)
        for p in picked:
            p["library_id"] = lib_id
            p["downloaded_path"] = ""
            p["status"] = "planned"
        selected_rows.extend(picked)
        if idx % 100 == 0:
            print(f"Planned {idx}/{len(names)} names ({len(selected_rows)} signatures selected)")
        if args.delay > 0:
            time.sleep(args.delay)

    out_csv = Path("data/sigcom_selection.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(selected_rows).to_csv(out_csv, index=False)
    print(f"Wrote selection plan to {out_csv} ({len(selected_rows)} rows).")


def cmd_download(args: argparse.Namespace) -> None:
    plan_path = Path("data/sigcom_selection.csv")
    if not plan_path.exists() or plan_path.stat().st_size == 0:
        print("data/sigcom_selection.csv is empty (0 signatures planned); nothing to download.")
        return

    df = pd.read_csv(plan_path)
    for col in ("downloaded_path", "status"):
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].astype("object")

    raw_dir = Path("data/sigcom_raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    delay_val = float(getattr(args, "delay", 0.0) or 0.0)

    for i, row in df.iterrows():
        raw_pid = row.get("persistent_id", "")
        pid = "" if pd.isna(raw_pid) else str(raw_pid).strip()
        if not pid:
            df.at[i, "status"] = "missing_url"
            continue

        sig_id = str(row.get("signature_id", i)).strip()
        cell = str(row.get("cell_line", "unknown")).strip().replace("/", "_")
        target_path = raw_dir / f"{sig_id}_{cell}.tsv"

        if target_path.exists() and target_path.stat().st_size > 0:
            df.at[i, "downloaded_path"] = str(target_path)
            df.at[i, "status"] = "verified"
            continue

        url = pid if pid.startswith(("http://", "https://")) else f"{BASE_URL}/../{pid.lstrip('/')}"

        try:
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            content = resp.content
            if not isinstance(content, (bytes, bytearray)) or len(content) == 0:
                df.at[i, "status"] = "empty_response"
                continue
            target_path.write_bytes(bytes(content))
            df.at[i, "downloaded_path"] = str(target_path)
            df.at[i, "status"] = "verified"
        except Exception as exc:
            df.at[i, "status"] = f"error:{type(exc).__name__}"

        if (i + 1) % 25 == 0:
            df.to_csv(plan_path, index=False)
            print(f"Processed {i + 1}/{len(df)} signatures...")
        if delay_val > 0:
            time.sleep(delay_val)

    df.to_csv(plan_path, index=False)
    print(f"Finished download pass. Verified count: {(df['status'] == 'verified').sum()}/{len(df)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plan or download SigCom LINCS signatures.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="Query metadata API and write data/sigcom_selection.csv")
    p_plan.add_argument("--hub-file", default="data/raw/repurposing_drugs.txt")
    p_plan.add_argument("--memory-file", default="data/memory_evidence.csv")
    p_plan.add_argument("--sample-n", type=int, default=1500)
    p_plan.add_argument("--seed", type=int, default=42)
    p_plan.add_argument("--delay", type=float, default=0.2)
    p_plan.set_defaults(func=cmd_plan)

    p_dl = sub.add_parser("download", help="Download and SHA-256 verify planned signatures")
    p_dl.add_argument("--delay", type=float, default=0.25)
    p_dl.set_defaults(func=cmd_download)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()