"""Synthetic unit tests for core fos-drug-ranker arithmetic and logic."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ranker.circularity import remove_circular_genes
from ranker.orthologs import map_orthologs
from ranker.scoring import benjamini_hochberg, cosine_similarity_centered


def test_cosine_identical_and_opposite_vectors() -> None:
    a = np.array([1.0, 2.0, 4.0, 7.0])
    b = np.array([1.0, 2.0, 4.0, 7.0])
    centered_a = a - np.mean(a)
    opposite_b = np.mean(a) - centered_a

    assert np.isclose(cosine_similarity_centered(a, b), 1.0, atol=1e-12)
    assert np.isclose(cosine_similarity_centered(a, opposite_b), -1.0, atol=1e-12)


def test_circular_genes_removed_case_insensitively() -> None:
    sig = pd.DataFrame(
        {
            "gene": ["fos", "EGR1", "Arc", "Sox2", "Npas4", "Actb"],
            "score": [5.0, 4.0, 3.5, 1.2, 2.8, 0.1],
        }
    )
    filtered, removed = remove_circular_genes(
        sig_df=sig,
        defining_genes=["FOS"],
        remove_ieg=True,
        ieg_module=["egr1", "arc", "npas4"],
    )
    assert set(filtered["gene"]) == {"Sox2", "Actb"}
    assert set(g.lower() for g in removed) == {"fos", "egr1", "arc", "npas4"}


def test_ortholog_accounting_identity() -> None:
    sig = pd.DataFrame(
        {
            "gene": ["GeneA", "GeneB", "GeneC", "GeneD", "GeneE"],
            "score": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    orth = pd.DataFrame(
        {
            "mouse": ["GeneA", "GeneB", "GeneB", "GeneC"],
            "human": ["GENEA", "GENEB1", "GENEB2", "GENEC"],
            "type": ["one2one", "one2many", "one2many", "one2one"],
        }
    )
    _, counts, lost = map_orthologs(sig, orth, keep_many=False)
    total_accounted = counts["no_ortholog"] + counts["one_to_many"] + counts["kept"]
    assert total_accounted == counts["input_genes"] == 5
    assert counts["no_ortholog"] == 2
    assert counts["one_to_many"] == 1
    assert counts["kept"] == 2
    assert set(lost) == {"GeneB", "GeneD", "GeneE"}


def test_benjamini_hochberg_known_example() -> None:
    raw_p = np.array([0.01, 0.04, 0.03, 0.20])
    adj = benjamini_hochberg(raw_p)
    expected = np.array([0.04, 4.0 * 0.04 / 3.0, 4.0 * 0.04 / 3.0, 0.20])
    assert np.allclose(adj, expected, atol=1e-12)