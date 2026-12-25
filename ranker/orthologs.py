"""Map mouse genes to human orthologs with explicit accounting."""

from __future__ import annotations

import pandas as pd


def map_orthologs(
    sig_df: pd.DataFrame,
    orth_df: pd.DataFrame,
    keep_many: bool = False,
) -> tuple[pd.DataFrame, dict[str, int], list[str]]:
    """
    Map mouse `'gene'` rows in `sig_df` to human gene symbols using `orth_df`
    with columns `['mouse', 'human', 'type']` where `type` is `'one2one'` or `'one2many'`.

    Returns:
      - mapped_df: DataFrame with columns ['human_gene', 'mouse_gene', 'score', 'ortholog_type']
      - counts: {'input_genes': int, 'no_ortholog': int, 'one_to_many': int, 'kept': int}
      - lost_genes: sorted list of input mouse genes not retained in mapped_df
    """
    required_sig = {"gene", "score"}
    if not required_sig.issubset(sig_df.columns):
        raise ValueError(f"Signature DataFrame must have columns {required_sig}.")

    required_orth = {"mouse", "human", "type"}
    if not required_orth.issubset(orth_df.columns):
        raise ValueError(f"Ortholog DataFrame must have columns {required_orth}.")

    work = sig_df[["gene", "score"]].copy()
    work["gene_clean"] = work["gene"].astype(str).str.strip()
    work = work[work["gene_clean"] != ""].copy()

    input_genes = work["gene_clean"].unique().tolist()
    n_input = len(input_genes)

    orth_clean = orth_df.copy()
    orth_clean["mouse_key"] = orth_clean["mouse"].astype(str).str.strip().str.upper()
    orth_clean["human_clean"] = orth_clean["human"].astype(str).str.strip()
    orth_clean["type_clean"] = orth_clean["type"].astype(str).str.strip().str.lower()
    orth_clean = orth_clean[
        (orth_clean["mouse_key"] != "") & (orth_clean["human_clean"] != "")
    ]

    grouped_orth = orth_clean.groupby("mouse_key", sort=False)

    no_orth_set: set[str] = set()
    one_to_many_set: set[str] = set()
    one_to_one_set: set[str] = set()

    for g in input_genes:
        g_key = g.upper()
        if g_key not in grouped_orth.groups:
            no_orth_set.add(g)
        else:
            sub = grouped_orth.get_group(g_key)
            types_present = set(sub["type_clean"].unique())
            n_humans = sub["human_clean"].nunique()
            if "one2many" in types_present or n_humans > 1:
                one_to_many_set.add(g)
            else:
                one_to_one_set.add(g)

    kept_input_genes: set[str] = set(one_to_one_set)
    if keep_many:
        kept_input_genes |= one_to_many_set

    lost_genes = sorted(
        [g for g in input_genes if g not in kept_input_genes],
        key=str.lower,
    )

    counts = {
        "input_genes": n_input,
        "no_ortholog": len(no_orth_set),
        "one_to_many": len(one_to_many_set),
        "kept": len(kept_input_genes),
    }
    assert (
        counts["no_ortholog"] + counts["one_to_many"] + len(one_to_one_set)
        == counts["input_genes"]
    )

    rows: list[dict[str, object]] = []
    mouse_to_score = (
        work.groupby("gene_clean", as_index=False)["score"]
        .mean()
        .set_index("gene_clean")["score"]
        .to_dict()
    )

    for g in input_genes:
        if g not in kept_input_genes:
            continue
        g_key = g.upper()
        sub = grouped_orth.get_group(g_key)
        score_val = float(mouse_to_score[g])
        orth_type = "one2many" if g in one_to_many_set else "one2one"

        for h_gene in sub["human_clean"].unique():
            rows.append(
                {
                    "human_gene": h_gene,
                    "mouse_gene": g,
                    "score": score_val,
                    "ortholog_type": orth_type,
                }
            )

    if not rows:
        mapped_df = pd.DataFrame(
            columns=["human_gene", "mouse_gene", "score", "ortholog_type"]
        )
        return mapped_df, counts, lost_genes

    raw_mapped = pd.DataFrame(rows)
    mapped_df = (
        raw_mapped.groupby("human_gene", as_index=False)
        .agg(
            score=("score", "mean"),
            mouse_gene=("mouse_gene", lambda s: ";".join(sorted(set(s)))),
            ortholog_type=(
                "ortholog_type",
                lambda s: "one2many" if "one2many" in set(s) else "one2one",
            ),
        )
        .sort_values("human_gene")
        .reset_index(drop=True)
    )
    return mapped_df, counts, lost_genes