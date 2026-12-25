"""Compute FOS+ vs FOS- Welch t-statistic signature from GSE98679 dentate granule nuclei."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind


def _read_delimited(path: Path) -> pd.DataFrame:
    if path.suffix.endswith("tsv") or ".tsv" in path.name:
        sep = r"\s+"
    else:
        sep = ","

    for enc in ("utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(
                path,
                sep=sep,
                encoding=enc,
                engine="python",
                comment="#",
                skip_blank_lines=True,
                on_bad_lines="warn",
            )
        except UnicodeDecodeError:
            continue

    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return pd.read_csv(
            fh,
            sep=sep,
            engine="python",
            comment="#",
            skip_blank_lines=True,
            on_bad_lines="warn",
        )

def load_expression_and_labels(raw_dir: Path) -> tuple[pd.DataFrame, pd.Series]:
    """
    Load count/CPM matrix (genes x nuclei) and FOS+/FOS- dentate granule labels
    from local files placed under data/raw/GSE98679/.
    """
    counts_candidates = (
        list(raw_dir.glob("*count*.csv*"))
        + list(raw_dir.glob("*count*.tsv*"))
        + list(raw_dir.glob("*cpm*.csv*"))
        + list(raw_dir.glob("*.tsv*"))
    )
    meta_candidates = (
        list(raw_dir.glob("*meta*.csv*"))
        + list(raw_dir.glob("*sample*.csv*"))
        + list(raw_dir.glob("*pheno*.tsv*"))
        + list(raw_dir.glob("*.csv*"))
    )

    if not counts_candidates or not meta_candidates:
        raise FileNotFoundError(
            "Place GSE98679 expression matrix and sample metadata files in data/raw/GSE98679/."
        )

    expr = _read_delimited(counts_candidates[0])
    meta = _read_delimited(meta_candidates[0])

    gene_col = expr.columns[0]
    expr = expr.set_index(gene_col)
    expr.index = expr.index.astype(str).str.strip()
    expr = expr.apply(pd.to_numeric, errors="coerce").dropna(how="all")

    sample_col = next(
        (c for c in ["sample_id", "title", "geo_accession", "cell_id", "Sample", "sample"] if c in meta.columns),
        meta.columns[0],
    )
    status_col = next(
        (c for c in ["fos_status", "status", "group", "condition", "Fos", "FOS"] if c in meta.columns),
        None,
    )
    cell_col = next(
        (c for c in ["cell_type", "celltype", "region", "population", "Cell_type"] if c in meta.columns),
        None,
    )

    has_fos_meta = (
        status_col is not None
        and status_col in meta.columns
        and "meta_data column" not in meta.columns
    )

    if has_fos_meta:
        if cell_col is not None:
            dg_mask = meta[cell_col].astype(str).str.lower().str.contains("dentate|granule|dg", na=False)
            if dg_mask.any():
                meta = meta[dg_mask].copy()

        meta[sample_col] = meta[sample_col].astype(str).str.strip()
        shared_samples = [s for s in meta[sample_col] if s in expr.columns]
        meta = meta[meta[sample_col].isin(shared_samples)].drop_duplicates(subset=[sample_col])

        status_raw = meta.set_index(sample_col).loc[shared_samples, status_col].astype(str).str.strip().str.upper()
        is_pos = status_raw.isin(["F", "FOS+", "FOS_POS", "POS", "ACTIVE"]) | status_raw.str.contains(r"FOS\+", regex=True)
        is_neg = status_raw.isin(["N", "FOS-", "FOS_NEG", "NEG", "INACTIVE"]) | status_raw.str.contains(r"FOS-", regex=True)
        keep_mask = is_pos | is_neg

        labels = pd.Series(np.where(is_pos[keep_mask], "FOS+", "FOS-"), index=status_raw.index[keep_mask])
        expr_sub = expr[labels.index]
        return expr_sub, labels

    else:
        cols = [str(c).strip() for c in expr.columns]
        pos_idx: list[str] = []
        neg_idx: list[str] = []

        for col in cols:
            u = col.upper()
            tokens = [t for t in u.replace("-", "_").replace(".", "_").split("_") if t]
            if "FOS+" in u or "FOS_POS" in u or u.endswith("_F") or "F" in tokens:
                pos_idx.append(col)
            elif "FOS-" in u or "FOS_NEG" in u or u.endswith("_N") or "N" in tokens:
                neg_idx.append(col)

        if not pos_idx or not neg_idx:
            raise ValueError(
                f"Could not match FOS+ (F) and FOS- (N) samples. "
                f"Found {len(pos_idx)} pos and {len(neg_idx)} neg in first 15 cols: {cols[:15]}"
            )

        labels = pd.Series(
            ["FOS+"] * len(pos_idx) + ["FOS-"] * len(neg_idx),
            index=pos_idx + neg_idx,
        )
        expr_sub = expr[labels.index]
        return expr_sub, labels


def main() -> None:
    raw_dir = Path("data/raw/GSE98679")
    expr_counts, labels = load_expression_and_labels(raw_dir)

    # Remove duplicate gene rows so indexing never blows up memory
    expr_counts = expr_counts[~expr_counts.index.duplicated(keep="first")]
    labels = labels[~labels.index.duplicated(keep="first")]
    expr_counts = expr_counts[labels.index]

    lib_sizes = expr_counts.sum(axis=0).replace(0, np.nan)
    cpm = expr_counts.div(lib_sizes, axis=1) * 1e6
    log_cpm = np.log2(cpm.fillna(0.0) + 1.0)

    detected_frac = (expr_counts > 0).mean(axis=1)
    detected_genes = detected_frac[detected_frac >= 0.10].index.unique()
    log_cpm = log_cpm.loc[detected_genes]

    pos_cols = labels[labels == "FOS+"].index
    neg_cols = labels[labels == "FOS-"].index

    rows: list[dict[str, object]] = []
    for gene, row_vals in log_cpm.iterrows():
        v_pos = row_vals[pos_cols].to_numpy(dtype=np.float64)
        v_neg = row_vals[neg_cols].to_numpy(dtype=np.float64)
        stat, _ = ttest_ind(v_pos, v_neg, equal_var=False, nan_policy="omit")
        if np.isfinite(stat):
            rows.append({"gene": str(gene), "score": float(stat)})

    out_df = pd.DataFrame(rows)
    out_path = Path("data/fos_signature.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"Saved {out_path} with {len(out_df)} genes.")


if __name__ == "__main__":
    main()