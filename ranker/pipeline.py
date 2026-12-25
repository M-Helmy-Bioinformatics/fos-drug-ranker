"""End-to-end orchestration for fos-drug-ranker."""

from __future__ import annotations

from typing import Any, Iterable
import pandas as pd

from ranker.circularity import DEFAULT_IEG_MODULE, remove_circular_genes
from ranker.enrichment import evaluate_memory_enrichment
from ranker.orthologs import map_orthologs
from ranker.scoring import score_drugs


def run_pipeline(
    sig: pd.DataFrame,
    drugs: pd.DataFrame,
    meta: pd.DataFrame,
    orth: pd.DataFrame,
    defining: Iterable[str] | None = ("Fos",),
    module: bool = True,
    n_perm: int = 200,
    keep_many: bool = False,
) -> dict[str, Any]:
    """
    Execute pipeline stages in order:
      1. Circularity filtering (defining genes + optional IEG module)
      2. Ortholog mapping (mouse -> human, optional one-to-many retention)
      3. Drug scoring (centered cosine similarity, query permutation p-value, BH FDR)
      4. Memory enrichment (AUROC, within-class permutation p-value, 95% bootstrap CI)
    """
    sig_filtered, removed_genes = remove_circular_genes(
        sig_df=sig,
        defining_genes=defining,
        remove_ieg=module,
        ieg_module=DEFAULT_IEG_MODULE,
    )

    mapped_sig, loss_counts, lost_genes = map_orthologs(
        sig_df=sig_filtered,
        orth_df=orth,
        keep_many=keep_many,
    )

    ranking_df = score_drugs(
        mapped_sig_df=mapped_sig,
        drugs_df=drugs,
        n_perm=n_perm,
    )

    if not ranking_df.empty and meta is not None and not meta.empty:
        ranking_df = ranking_df.merge(
            meta[["drug", "drug_class", "memory"]].drop_duplicates(subset=["drug"]),
            on="drug",
            how="left",
        )
        ranking_df["drug_class"] = ranking_df["drug_class"].fillna("unknown")
        ranking_df["memory"] = ranking_df["memory"].fillna(False).astype(bool)

    enrichment_result = evaluate_memory_enrichment(
        ranking_df=ranking_df,
        meta_df=meta,
        n_perm=5000,
        n_boot=1000,
        min_memory_drugs=3,
    )

    return {
        "ranking": ranking_df,
        "removed_genes": removed_genes,
        "loss_counts": loss_counts,
        "lost_genes": lost_genes,
        "enrichment": enrichment_result,
    }