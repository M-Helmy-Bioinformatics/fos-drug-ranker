"""AUROC enrichment of memory drugs with within-class permutations and bootstrap CI."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Compute AUROC for positive class (`labels == 1`) given continuous `scores`."""
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    res = mannwhitneyu(s[y == 1], s[y == 0], alternative="two-sided")
    return float(res.statistic / (n_pos * n_neg))


def evaluate_memory_enrichment(
    ranking_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    n_perm: int = 5000,
    n_boot: int = 1000,
    min_memory_drugs: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Evaluate AUROC of memory drugs vs non-memory drugs in `ranking_df`.
    Permutes memory labels within `drug_class` (`n_perm` permutations) for p-value,
    and computes a 95% bootstrap CI (`n_boot` resamples).
    Runs only if at least `min_memory_drugs` memory drugs are present.
    """
    merged = ranking_df.merge(
        meta_df[["drug", "drug_class", "memory"]].drop_duplicates(subset=["drug"]),
        on="drug",
        how="left",
    )
    if "drug_class" not in merged.columns:
        if "drug_class_y" in merged.columns:
            merged["drug_class"] = merged["drug_class_y"]
        elif "drug_class_x" in merged.columns:
            merged["drug_class"] = merged["drug_class_x"]
        else:
            merged["drug_class"] = "unknown"
    merged["drug_class"] = merged["drug_class"].fillna("unknown").astype(str)
    if "memory" not in merged.columns:
        if "memory_y" in merged.columns:
            merged["memory"] = merged["memory_y"]
        elif "memory_x" in merged.columns:
            merged["memory"] = merged["memory_x"]
        else:
            merged["memory"] = False
    merged["memory"] = merged["memory"].fillna(False).astype(bool)

    n_mem = int(merged["memory"].sum())
    n_non_mem = int((~merged["memory"]).sum())

    if n_mem < min_memory_drugs or n_non_mem < 1:
        return {
            "ran": False,
            "reason": (
                f"Requires at least {min_memory_drugs} memory drugs and >=1 non-memory drug "
                f"(found {n_mem} memory, {n_non_mem} non-memory)."
            ),
            "n_memory_drugs": n_mem,
            "n_total_evaluated": int(len(merged)),
            "auroc": None,
            "ci_95_low": None,
            "ci_95_high": None,
            "p_value": None,
            "n_permutations": int(n_perm),
            "n_bootstrap": int(n_boot),
        }

    scores = merged["cosine_similarity"].to_numpy(dtype=np.float64)
    labels = merged["memory"].to_numpy(dtype=int)
    classes = merged["drug_class"].to_numpy(dtype=object)

    obs_auroc = compute_auroc(scores, labels)

    rng = np.random.default_rng(seed)

    class_indices: dict[Any, np.ndarray] = {}
    for cls in np.unique(classes):
        class_indices[cls] = np.flatnonzero(classes == cls)

    ge_count = 0
    for _ in range(int(n_perm)):
        perm_labels = labels.copy()
        for idxs in class_indices.values():
            if idxs.size > 1:
                perm_labels[idxs] = rng.permutation(perm_labels[idxs])
        if int(perm_labels.sum()) < 1 or int(perm_labels.sum()) == perm_labels.size:
            continue
        perm_auc = compute_auroc(scores, perm_labels)
        if not np.isnan(perm_auc) and perm_auc >= obs_auroc:
            ge_count += 1

    p_val = float((ge_count + 1) / (int(n_perm) + 1))

    boot_aurocs: list[float] = []
    n_rows = len(merged)
    for _ in range(int(n_boot)):
        sample_idx = rng.integers(0, n_rows, size=n_rows)
        b_labels = labels[sample_idx]
        if int(b_labels.sum()) < 1 or int(b_labels.sum()) == n_rows:
            continue
        b_auc = compute_auroc(scores[sample_idx], b_labels)
        if not np.isnan(b_auc):
            boot_aurocs.append(b_auc)

    if boot_aurocs:
        ci_low, ci_high = np.percentile(boot_aurocs, [2.5, 97.5]).tolist()
    else:
        ci_low, ci_high = float("nan"), float("nan")

    return {
        "ran": True,
        "reason": None,
        "n_memory_drugs": n_mem,
        "n_total_evaluated": int(len(merged)),
        "auroc": obs_auroc,
        "ci_95_low": float(ci_low),
        "ci_95_high": float(ci_high),
        "p_value": p_val,
        "n_permutations": int(n_perm),
        "n_bootstrap": int(n_boot),
    }