"""Centered cosine similarity scoring, empirical permutation p-values, and BH FDR."""

from __future__ import annotations

import numpy as np
import pandas as pd


def cosine_similarity_centered(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D vectors after mean-centering each."""
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or a.size != b.size or a.size < 2:
        return float("nan")
    a_c = a - np.mean(a)
    b_c = b - np.mean(b)
    norm_a = float(np.linalg.norm(a_c))
    norm_b = float(np.linalg.norm(b_c))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a_c, b_c) / (norm_a * norm_b))


def benjamini_hochberg(pvalues: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg adjusted p-values (FDR) for a 1D array."""
    p = np.asarray(pvalues, dtype=np.float64)
    m = p.size
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p)
    sorted_p = p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    raw_q = sorted_p * m / ranks
    q_monotone = np.minimum.accumulate(raw_q[::-1])[::-1]
    q_clipped = np.clip(q_monotone, 0.0, 1.0)
    out = np.empty(m, dtype=np.float64)
    out[order] = q_clipped
    return out


def score_drugs(
    mapped_sig_df: pd.DataFrame,
    drugs_df: pd.DataFrame,
    n_perm: int = 200,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Score each drug column in `drugs_df` (genes as index) against `mapped_sig_df`
    ('human_gene', 'score') on shared genes using mean-centered cosine similarity.
    Computes empirical two-sided p-values from permuting the query signature with
    a pooled null across all drugs, followed by Benjamini-Hochberg FDR.
    """
    if mapped_sig_df.empty or drugs_df.empty:
        return pd.DataFrame(
            columns=[
                "rank",
                "drug",
                "cosine_similarity",
                "n_shared_genes",
                "empirical_p",
                "fdr",
            ]
        )

    sig_series = (
        mapped_sig_df.groupby("human_gene", as_index=True)["score"]
        .mean()
        .astype(np.float64)
    )

    drug_index_upper = {str(g).strip().upper(): g for g in drugs_df.index}
    shared_pairs: list[tuple[str, str]] = []
    for h_gene in sig_series.index:
        key = str(h_gene).strip().upper()
        if key in drug_index_upper:
            shared_pairs.append((h_gene, drug_index_upper[key]))

    if len(shared_pairs) < 2:
        raise ValueError("Fewer than 2 shared genes between signature and drug matrix.")

    q_vec = np.array([sig_series.loc[h] for h, _ in shared_pairs], dtype=np.float64)
    q_centered = q_vec - np.mean(q_vec)
    q_norm = float(np.linalg.norm(q_centered))

    drug_names = list(drugs_df.columns)
    sub_mat = np.column_stack(
        [
            drugs_df.loc[[d_g for _, d_g in shared_pairs], col].to_numpy(dtype=np.float64)
            for col in drug_names
        ]
    )
    d_centered = sub_mat - np.mean(sub_mat, axis=0, keepdims=True)
    d_norms = np.linalg.norm(d_centered, axis=0)

    valid_mask = (q_norm > 0.0) & (d_norms > 0.0)
    obs_cos = np.zeros(len(drug_names), dtype=np.float64)
    obs_cos[valid_mask] = (q_centered @ d_centered[:, valid_mask]) / (
        q_norm * d_norms[valid_mask]
    )

    rng = np.random.default_rng(seed)
    n_perm_eff = max(1, int(n_perm))
    null_vals: list[np.ndarray] = []
    for _ in range(n_perm_eff):
        perm_q = rng.permutation(q_centered)
        perm_norm = float(np.linalg.norm(perm_q))
        if perm_norm == 0.0:
            null_vals.append(np.zeros(len(drug_names), dtype=np.float64))
            continue
        sims = np.zeros(len(drug_names), dtype=np.float64)
        sims[d_norms > 0.0] = (perm_q @ d_centered[:, d_norms > 0.0]) / (
            perm_norm * d_norms[d_norms > 0.0]
        )
        null_vals.append(np.abs(sims))

    pooled_null = np.concatenate(null_vals) if null_vals else np.array([1.0])
    pooled_null_sorted = np.sort(pooled_null)
    n_null = float(pooled_null_sorted.size)

    abs_obs = np.abs(obs_cos)
    idx_gt = np.searchsorted(pooled_null_sorted, abs_obs, side="left")
    n_exceed = (pooled_null_sorted.size - idx_gt).astype(np.float64)
    emp_p = (n_exceed + 1.0) / (n_null + 1.0)
    fdr = benjamini_hochberg(emp_p)

    results = pd.DataFrame(
        {
            "drug": drug_names,
            "cosine_similarity": obs_cos,
            "n_shared_genes": len(shared_pairs),
            "empirical_p": emp_p,
            "fdr": fdr,
        }
    )
    results = results.sort_values(
        by=["cosine_similarity", "drug"], ascending=[False, True]
    ).reset_index(drop=True)
    results.insert(0, "rank", np.arange(1, len(results) + 1))
    return results