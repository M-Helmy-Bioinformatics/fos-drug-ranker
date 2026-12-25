"""Build data/lincs_subset.parquet and data/drug_meta.csv from selected signatures."""

from __future__ import annotations

import gzip
from pathlib import Path
import pandas as pd


def parse_signature_file(path: Path) -> pd.Series:
    """Parse a plain or gzipped LINCS signature TSV into a gene-indexed numeric Series."""
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            df = pd.read_csv(fh, sep="\t")
    else:
        df = pd.read_csv(path, sep="\t")

    if df.shape[1] < 2:
        raise ValueError(f"Unexpected signature format in {path}")
    gene_col = "symbol" if "symbol" in df.columns else df.columns[0]
    val_col = "CD-coefficient" if "CD-coefficient" in df.columns else df.columns[-1]
    s = df.set_index(gene_col)[val_col]
    s = pd.to_numeric(s, errors="coerce").dropna()
    s.index = s.index.astype(str).str.strip().str.upper()
    s = s[~s.index.duplicated(keep="first")]
    return s


def extract_moa_map(hub_path: Path) -> dict[str, str]:
    """Map drug name (lowercased) to first MOA entry before '|', else 'unknown'."""
    if not hub_path.exists():
        return {}
    df = pd.read_csv(hub_path, sep="\t", comment="!") if hub_path.suffix == ".txt" else pd.read_csv(hub_path)
    name_col = next((c for c in ["pert_iname", "drug", "name", "compound"] if c in df.columns), None)
    moa_col = next((c for c in ["moa", "mechanism_of_action", "drug_class"] if c in df.columns), None)
    if name_col is None:
        return {}

    moa_map: dict[str, str] = {}
    for _, row in df.iterrows():
        d_raw = str(row.get(name_col, "")).strip()
        if not d_raw:
            continue
        key = d_raw.lower()
        raw_moa = str(row.get(moa_col, "")).strip() if moa_col else ""
        if not raw_moa or raw_moa.lower() in {"nan", "none", ""}:
            moa_clean = "unknown"
        else:
            first_part = raw_moa.split("|", 1)[0].strip()
            moa_clean = first_part if first_part else "unknown"
        if key not in moa_map:
            moa_map[key] = moa_clean
    return moa_map


def main() -> None:
    sel_path = Path("data/sigcom_selection.csv")
    if not sel_path.exists():
        raise FileNotFoundError("Missing data/sigcom_selection.csv")

    sel_df = pd.read_csv(sel_path)
    verified = sel_df[sel_df["status"] == "verified"].copy()
    if verified.empty:
        raise RuntimeError("No verified signatures found in data/sigcom_selection.csv")

    per_drug_series: dict[str, list[pd.Series]] = {}
    for _, row in verified.iterrows():
        drug = str(row["drug"]).strip()
        fpath = Path(str(row["downloaded_path"]))
        if not drug or not fpath.exists():
            continue
        sig_s = parse_signature_file(fpath)
        per_drug_series.setdefault(drug, []).append(sig_s)

    drug_columns: dict[str, pd.Series] = {}
    for drug, s_list in per_drug_series.items():
        combined = pd.concat(s_list, axis=1)
        drug_columns[drug] = combined.mean(axis=1, skipna=True)

    matrix_df = pd.DataFrame(drug_columns)
    matrix_df.index.name = "gene"
    matrix_df = matrix_df.dropna(how="all")

    out_parquet = Path("data/lincs_subset.parquet")
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    matrix_df.to_parquet(out_parquet)

    hub_candidates = [Path("data/raw/repurposing_drugs.txt"), Path("data/raw/repurposing_drugs.csv")]
    hub_path = next((p for p in hub_candidates if p.exists()), Path("data/raw/repurposing_drugs.txt"))
    moa_map = extract_moa_map(hub_path)

    mem_drugs: set[str] = set()
    mem_path = Path("data/memory_evidence.csv")
    if mem_path.exists():
        mem_df = pd.read_csv(mem_path)
        if "drug" in mem_df.columns:
            mem_drugs = {str(x).strip().lower() for x in mem_df["drug"].dropna()}

    meta_rows = []
    for drug in matrix_df.columns:
        d_lower = str(drug).strip().lower()
        meta_rows.append(
            {
                "drug": drug,
                "drug_class": moa_map.get(d_lower, "unknown"),
                "memory": d_lower in mem_drugs,
            }
        )

    meta_df = pd.DataFrame(meta_rows)
    out_meta = Path("data/drug_meta.csv")
    meta_df.to_csv(out_meta, index=False)
    print(f"Saved {out_parquet} ({matrix_df.shape[0]} genes x {matrix_df.shape[1]} drugs)")
    print(f"Saved {out_meta} ({len(meta_df)} drugs)")


if __name__ == "__main__":
    main()