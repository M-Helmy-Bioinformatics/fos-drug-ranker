"""Remove defining activity genes and immediate-early gene (IEG) modules."""

from __future__ import annotations

from typing import Iterable
import pandas as pd

DEFAULT_IEG_MODULE: list[str] = [
    "Fos",
    "Fosb",
    "Fosl1",
    "Fosl2",
    "Jun",
    "Junb",
    "Jund",
    "Egr1",
    "Egr2",
    "Egr3",
    "Egr4",
    "Arc",
    "Nr4a1",
    "Nr4a2",
    "Nr4a3",
    "Bdnf",
    "Homer1",
    "Npas4",
    "Dusp1",
    "Dusp5",
    "Dusp6",
    "Gadd45b",
    "Ier2",
    "Ier5",
    "Ptgs2",
]


def remove_circular_genes(
    sig_df: pd.DataFrame,
    defining_genes: Iterable[str] | None = None,
    remove_ieg: bool = True,
    ieg_module: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Filter out defining genes and (optionally) an IEG module case-insensitively.

    Expects `sig_df` to contain a `'gene'` column.
    Returns `(filtered_df, removed_genes_sorted)`.
    """
    if "gene" not in sig_df.columns:
        raise ValueError("Signature DataFrame must contain a 'gene' column.")

    targets: set[str] = set()
    if defining_genes is not None:
        for g in defining_genes:
            cleaned = str(g).strip()
            if cleaned:
                targets.add(cleaned.lower())

    if remove_ieg:
        module_list = DEFAULT_IEG_MODULE if ieg_module is None else ieg_module
        for g in module_list:
            cleaned = str(g).strip()
            if cleaned:
                targets.add(cleaned.lower())

    gene_series = sig_df["gene"].astype(str)
    mask_removed = gene_series.str.strip().str.lower().isin(targets)

    removed_genes = sorted(
        gene_series[mask_removed].astype(str).str.strip().unique().tolist(),
        key=str.lower,
    )
    filtered_df = sig_df.loc[~mask_removed].copy().reset_index(drop=True)
    return filtered_df, removed_genes