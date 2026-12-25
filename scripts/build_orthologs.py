"""Parse MGI HOM_MouseHumanSequence.rpt into data/orthologs.csv."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


def main() -> None:
    rpt_path = Path("data/raw/HOM_MouseHumanSequence.rpt")
    if not rpt_path.exists():
        raise FileNotFoundError("Missing data/raw/HOM_MouseHumanSequence.rpt")

    df = pd.read_csv(rpt_path, sep="\t", dtype=str)
    df.columns = [c.strip() for c in df.columns]

    class_col = next(
        (c for c in ["DB Class Key", "HomoloGene ID"] if c in df.columns),
        None,
    )
    if class_col is None:
        raise ValueError("Expected 'DB Class Key' or 'HomoloGene ID' column in MGI report.")

    org_col = next(
        (c for c in ["Common Organism Name", "Organism"] if c in df.columns),
        None,
    )
    sym_col = next(
        (c for c in ["Symbol", "Gene Symbol"] if c in df.columns),
        None,
    )
    if org_col is None or sym_col is None:
        raise ValueError("Expected organism and symbol columns in MGI report.")

    df[class_col] = df[class_col].astype(str).str.strip()
    df[org_col] = df[org_col].astype(str).str.strip().str.lower()
    df[sym_col] = df[sym_col].astype(str).str.strip()

    mouse_df = df[df[org_col].str.contains("mouse", na=False) & (df[sym_col] != "")]
    human_df = df[df[org_col].str.contains("human", na=False) & (df[sym_col] != "")]

    mouse_by_cls = mouse_df.groupby(class_col)[sym_col].unique().to_dict()
    human_by_cls = human_df.groupby(class_col)[sym_col].unique().to_dict()

    records: list[dict[str, str]] = []
    for cls_id, m_genes in mouse_by_cls.items():
        h_genes = human_by_cls.get(cls_id)
        if h_genes is None or len(h_genes) == 0:
            continue
        orth_type = "one2one" if (len(m_genes) == 1 and len(h_genes) == 1) else "one2many"
        for m_gene in m_genes:
            for h_gene in h_genes:
                records.append(
                    {
                        "mouse": str(m_gene),
                        "human": str(h_gene),
                        "type": orth_type,
                    }
                )

    out_df = pd.DataFrame(records).drop_duplicates().reset_index(drop=True)
    out_path = Path("data/orthologs.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"Wrote {out_path} with {len(out_df)} mouse-human pairs.")


if __name__ == "__main__":
    main()