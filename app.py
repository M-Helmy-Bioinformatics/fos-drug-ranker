"""Streamlit web application for fos-drug-ranker."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from ranker.circularity import DEFAULT_IEG_MODULE, remove_circular_genes
from ranker.orthologs import map_orthologs
from ranker.pipeline import run_pipeline

REQUIRED_DATA_FILES = [
    Path("data/fos_signature.csv"),
    Path("data/lincs_subset.parquet"),
    Path("data/orthologs.csv"),
    Path("data/drug_meta.csv"),
]

st.set_page_config(
    page_title="fos-drug-ranker",
    layout="wide",
    initial_sidebar_state="expanded",
)


def apply_styles() -> None:
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 1.5rem;
                padding-bottom: 2.5rem;
                max-width: 1320px;
            }
            [data-testid="stMetric"] {
                background-color: rgba(148, 163, 184, 0.08);
                border: 1px solid rgba(148, 163, 184, 0.22);
                border-radius: 10px;
                padding: 0.75rem 1rem;
            }
            .gene-pill-box {
                background-color: rgba(148, 163, 184, 0.08);
                border: 1px solid rgba(148, 163, 184, 0.22);
                border-radius: 8px;
                padding: 0.75rem 1rem;
                font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
                font-size: 0.875rem;
                line-height: 1.5;
                word-wrap: break-word;
            }
            .section-caption {
                color: #64748b;
                font-size: 0.9rem;
                margin-top: -0.35rem;
                margin-bottom: 1rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def check_required_files() -> list[str]:
    return [str(p) for p in REQUIRED_DATA_FILES if not p.exists()]


def render_gene_list(title: str, genes: list[str]) -> None:
    st.markdown(f"**{title} ({len(genes)})**")
    content = ", ".join(genes) if genes else "(none)"
    st.markdown(f'<div class="gene-pill-box">{content}</div>', unsafe_allow_html=True)


def main() -> None:
    apply_styles()

    st.title("fos-drug-ranker")
    st.markdown(
        '<div class="section-caption">LINCS transcriptional signature ranking &amp; memory/plasticity enrichment</div>',
        unsafe_allow_html=True,
    )

    st.info(
        "**Candidate hypotheses only — not discoveries.** Most LINCS L1000 cell lines are "
        "non-neuronal, so transcriptional similarity may not transfer to dentate granule neurons "
        "or *in vivo* memory function."
    )

    missing = check_required_files()
    if missing:
        st.error("Cannot start: required data files are missing.")
        for m in missing:
            st.markdown(f"- `{m}`")
        st.stop()

    base_sig = pd.read_csv("data/fos_signature.csv")
    drugs_df = pd.read_parquet("data/lincs_subset.parquet")
    orth_df = pd.read_csv("data/orthologs.csv")
    meta_df = pd.read_csv("data/drug_meta.csv")

    n_genes, n_drugs = drugs_df.shape

    # Sidebar controls
    with st.sidebar:
        st.header("Pipeline Controls")
        st.caption(f"Library: **{n_drugs:,}** drugs × **{n_genes:,}** genes")

        defining_text = st.text_input(
            "Defining genes (comma-separated)",
            value="Fos",
            help="Genes used to define the focal module.",
        )
        uploaded_sig = st.file_uploader(
            "Custom signature CSV (`gene`, `score`)",
            type=["csv"],
        )

        with st.expander("Filtering & Permutation Settings", expanded=True):
            remove_ieg = st.checkbox("Remove IEG module", value=True)
            keep_many = st.checkbox("Keep one-to-many orthologs", value=False)
            n_perm = st.slider(
                "Permutations",
                min_value=50,
                max_value=1000,
                value=200,
                step=10,
            )

        run_clicked = st.button("Run Pipeline", type="primary", use_container_width=True)

    active_sig = base_sig
    sig_source = "Default FOS signature"
    if uploaded_sig is not None:
        up_df = pd.read_csv(uploaded_sig)
        if {"gene", "score"}.issubset(up_df.columns):
            active_sig = up_df
            sig_source = f"Custom: {uploaded_sig.name}"
        else:
            st.sidebar.error("Uploaded CSV must contain 'gene' and 'score' columns.")

    if "pipeline_output" not in st.session_state or run_clicked:
        defining_list = [x.strip() for x in defining_text.split(",") if x.strip()]
        with st.spinner("Running fos-drug-ranker pipeline..."):
            st.session_state["pipeline_output"] = run_pipeline(
                sig=active_sig,
                drugs=drugs_df,
                meta=meta_df,
                orth=orth_df,
                defining=defining_list,
                module=remove_ieg,
                n_perm=n_perm,
                keep_many=keep_many,
            )

    output = st.session_state["pipeline_output"]
    ranking_df: pd.DataFrame = output["ranking"]
    removed_genes: list[str] = output["removed_genes"]
    loss_counts: dict[str, int] = output["loss_counts"]
    lost_genes: list[str] = output["lost_genes"]
    enrichment: dict = output["enrichment"]

    # Top overview strip
    top_drug = (
        ranking_df.iloc[0]["drug"]
        if not ranking_df.empty and "drug" in ranking_df.columns
        else "—"
    )
    top_score = (
        f"{ranking_df.iloc[0]['cosine_similarity']:.4f}"
        if not ranking_df.empty and "cosine_similarity" in ranking_df.columns
        else "—"
    )
    auroc_display = f"{enrichment['auroc']:.4f}" if enrichment.get("ran", False) else "N/A"

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Top Candidate", top_drug)
    k2.metric("Top Cosine Similarity", top_score)
    k3.metric("Kept Ortholog Genes", loss_counts.get("kept", 0))
    k4.metric("Memory AUROC", auroc_display)

    st.caption(f"Active signature: **{sig_source}**")
    st.divider()

    tab_rank, tab_visuals, tab_3d, tab_orth, tab_circ, tab_mem = st.tabs(
        [
            "Ranking",
            "Visuals & ADMET",
            "3D Viewer & Waterfall",
            "Ortholog loss",
            "Circularity",
            "Memory evidence",
        ]
    )

    with tab_rank:
        left_hdr, right_btn = st.columns([3, 1])
        with left_hdr:
            st.subheader("Drug Ranking")
            st.caption("Ranked by transcriptional signature similarity; treat all entries as hypotheses.")
        with right_btn:
            csv_bytes = ranking_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download CSV",
                data=csv_bytes,
                file_name="fos_drug_ranking.csv",
                mime="text/csv",
                use_container_width=True,
            )

            fair_payload = {
                "metadata": {
                    "project": "fos-drug-ranker",
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "signature_source": sig_source,
                    "defining_genes": defining_text,
                    "remove_ieg": remove_ieg,
                    "keep_many_orthologs": keep_many,
                    "n_permutations": n_perm,
                    "ortholog_loss_counts": loss_counts,
                },
                "results": ranking_df.to_dict(orient="records"),
            }
            st.download_button(
                label="Download FAIR JSON",
                data=json.dumps(fair_payload, indent=2).encode("utf-8"),
                file_name="fos_drug_ranking_fair.json",
                mime="application/json",
                use_container_width=True,
            )

        st.dataframe(ranking_df, use_container_width=True, hide_index=True, height=430)

    with tab_visuals:
        st.subheader("Interactive Ranking Plot & ADMET Profile")
        if ranking_df.empty or "cosine_similarity" not in ranking_df.columns:
            st.info("No ranking data available to plot.")
        else:
            top_n = st.slider("Number of top drugs to display", 5, min(50, len(ranking_df)), 20)
            plot_df = ranking_df.head(top_n).copy()

            fig_scatter = px.scatter(
                plot_df,
                x=plot_df.index + 1,
                y="cosine_similarity",
                hover_name="drug" if "drug" in plot_df.columns else None,
                size=plot_df["cosine_similarity"].abs() + 0.05,
                color="cosine_similarity",
                color_continuous_scale="Tealgrn",
                labels={"x": "Rank", "cosine_similarity": "Cosine Similarity"},
                title=f"Top {top_n} Drug Candidates by Signature Similarity",
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

            st.divider()
            st.subheader("ADMET Druggability Radar (Preview)")
            st.caption(
                "Select a candidate to inspect its ADMET profile. "
                "(Replace placeholder scores with real RDKit/ADMETlab values when ready.)"
            )
            drug_names = plot_df["drug"].tolist() if "drug" in plot_df.columns else []
            if drug_names:
                selected_drug = st.selectbox("Select drug candidate", drug_names)
                categories = ["Absorption", "Distribution", "Metabolism", "Excretion", "Low Toxicity"]
                values = [0.78, 0.65, 0.72, 0.60, 0.85]
                fig_radar = go.Figure(
                    data=go.Scatterpolar(
                        r=values + [values[0]],
                        theta=categories + [categories[0]],
                        fill="toself",
                        name=selected_drug,
                    )
                )
                fig_radar.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                    showlegend=True,
                )
                st.plotly_chart(fig_radar, use_container_width=True)

    with tab_3d:
        st.subheader("3D Molecular Structure Viewer & Feature Attribution")
        if ranking_df.empty or "drug" not in ranking_df.columns:
            st.info("No drug ranking data available.")
        else:
            chosen_drug = st.selectbox(
                "Choose a ranked drug to inspect",
                ranking_df["drug"].tolist(),
                key="viewer_drug_select",
            )

            col_3d, col_wf = st.columns([1, 1])

            with col_3d:
                st.markdown(f"**3D Structure: `{chosen_drug}`** *(drag to rotate, scroll to zoom)*")
                safe_name = chosen_drug.replace("'", "").replace('"', "")
                viewer_html = f"""
                <div id="viewer_container" style="width: 100%; height: 400px; position: relative; border: 1px solid #cbd5e1; border-radius: 8px;"></div>
                <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
                <script>
                  (function() {{
                    let viewer = $3Dmol.createViewer("viewer_container", {{backgroundColor: "white"}});
                    fetch("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/" + encodeURIComponent("{safe_name}") + "/SDF?record_type=3d")
                      .then(r => {{
                        if (!r.ok) throw new Error("3D conformer not found on PubChem");
                        return r.text();
                      }})
                      .then(sdf => {{
                        viewer.addModel(sdf, "sdf");
                        viewer.setStyle({{}}, {{stick: {{radius: 0.18}}, sphere: {{scale: 0.25}}}});
                        viewer.zoomTo();
                        viewer.render();
                      }})
                      .catch(err => {{
                        document.getElementById("viewer_container").innerHTML =
                          "<div style='padding:1rem;color:#64748b;font-family:sans-serif;'>No 3D structure found on PubChem for <b>{safe_name}</b>. Try another drug name.</div>";
                      }});
                  }})();
                </script>
                """
                components.html(viewer_html, height=420)

            with col_wf:
                st.markdown(f"**Top Gene Contributions to `{chosen_drug}` Score**")
                st.caption(
                    "Shows the genes with the largest positive or negative contribution "
                    "to the centered cosine similarity."
                )
                defining_list = [x.strip() for x in defining_text.split(",") if x.strip()]
                sig_filt, _ = remove_circular_genes(
                    active_sig, defining_list, remove_ieg, DEFAULT_IEG_MODULE
                )
                mapped_sig, _, _ = map_orthologs(sig_filt, orth_df, keep_many=keep_many)

                if chosen_drug in drugs_df.columns and "gene" in mapped_sig.columns:
                    common = (
                        mapped_sig.set_index("gene")
                        .join(
                            drugs_df[[chosen_drug]].rename(columns={chosen_drug: "drug_val"}),
                            how="inner",
                        )
                        .dropna()
                    )
                    if not common.empty:
                        s_centered = common["score"] - common["score"].mean()
                        d_centered = common["drug_val"] - common["drug_val"].mean()
                        denom = ((s_centered**2).sum() ** 0.5) * ((d_centered**2).sum() ** 0.5)
                        contrib = (s_centered * d_centered) / denom if denom > 0 else s_centered * 0
                        top_contrib = contrib.reindex(
                            contrib.abs().sort_values(ascending=False).head(12).index
                        )

                        fig_wf = go.Figure(
                            go.Waterfall(
                                orientation="h",
                                y=top_contrib.index.tolist()[::-1],
                                x=top_contrib.values.tolist()[::-1],
                                measure=["relative"] * len(top_contrib),
                                increasing={"marker": {"color": "#10b981"}},
                                decreasing={"marker": {"color": "#ef4444"}},
                            )
                        )
                        fig_wf.update_layout(
                            height=400,
                            margin=dict(l=10, r=10, t=20, b=20),
                            xaxis_title="Contribution to Cosine Similarity",
                        )
                        st.plotly_chart(fig_wf, use_container_width=True)
                    else:
                        st.info("No overlapping genes found between signature and drug profile.")
                else:
                    st.info("Drug profile column not found in `lincs_subset.parquet` for direct gene breakdown.")

    with tab_orth:
        st.subheader("Mouse-to-Human Ortholog Accounting")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Input genes", loss_counts.get("input_genes", 0))
        c2.metric("No ortholog", loss_counts.get("no_ortholog", 0))
        c3.metric("One-to-many", loss_counts.get("one_to_many", 0))
        c4.metric("Kept", loss_counts.get("kept", 0))

        st.write("")
        render_gene_list("Lost genes", lost_genes)

    with tab_circ:
        st.subheader("Removed Circularity / IEG Genes")
        st.caption("Immediate-early or circular genes excluded prior to scoring.")
        render_gene_list("Total removed", removed_genes)

    with tab_mem:
        st.subheader("Memory Drug Enrichment")
        st.caption(
            "Pre-specified enrichment test evaluating whether annotated memory drugs rank above "
            "non-memory drugs under within-class permutations."
        )
        if not enrichment.get("ran", False):
            st.info(enrichment.get("reason", "Enrichment test did not run."))
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric("AUROC", f"{enrichment['auroc']:.4f}")
            m2.metric(
                "95% Bootstrap CI",
                f"[{enrichment['ci_95_low']:.4f}, {enrichment['ci_95_high']:.4f}]",
            )
            m3.metric("Permutation p-value", f"{enrichment['p_value']:.4g}")

            st.write("")
            st.markdown(
                f"Evaluated **{enrichment['n_memory_drugs']}** memory drugs out of "
                f"**{enrichment['n_total_evaluated']}** ranked drugs using "
                f"**{enrichment['n_permutations']}** within-class permutations and "
                f"**{enrichment['n_bootstrap']}** bootstrap resamples."
            )


if __name__ == "__main__":
    main()