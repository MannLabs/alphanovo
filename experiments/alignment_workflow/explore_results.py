import marimo

__generated_with = "0.21.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import re

    import marimo as mo
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns
    import yaml
    from pyprojroot import here
    from scipy import stats

    from alignment_analysis import (
        compute_fdr,
        extract_gene,
        get_source,
        load_alignment_data,
        load_reference_proteins,
    )

    return (
        compute_fdr,
        extract_gene,
        get_source,
        here,
        load_alignment_data,
        load_reference_proteins,
        mo,
        pd,
        plt,
        re,
        sns,
        stats,
        yaml,
    )


@app.cell
def _(here, load_alignment_data, load_reference_proteins):
    DATA_DIR = here() / "experiments" / "alignment_workflow" / "test_data"
    data = load_alignment_data(
        query_fasta=DATA_DIR / "alphanovo_peptides.fasta",
        results_tsv=DATA_DIR / "results.tsv",
        shuffled_results_tsv=DATA_DIR / "shuffled_results.tsv",
    )
    protein_seqs = load_reference_proteins(DATA_DIR / "reference.fasta")
    return data, protein_seqs


@app.cell
def _(data, mo):
    n_matched = data.n_exact + data.n_partial
    mo.md(
        f"""
        # Provenance of AlphaNovo de novo peptides

        **Question**: Where do AlphaNovo's de novo peptides come from? How many can be
        traced back to known proteins, and are the partial matches real or random?

        **Setup**: {data.n_total:,} unique de novo peptides (8-14 AA) from Plate 1
        immunopeptidome searched against a 626K-sequence human reference proteome using
        MMseqs2 (sensitivity 7.5, k=5, 80% query coverage threshold).

        **Results**:

        - {data.n_no_match:,} / {data.n_total:,} ({100 * data.n_no_match / data.n_total:.1f}%) — no match to any known protein
        - {n_matched:,} / {data.n_total:,} ({100 * n_matched / data.n_total:.1f}%) — matched a reference protein
          - {data.n_exact:,} exact matches (100% identity, removed from downstream analysis)
          - {data.n_partial:,} partial matches

        The vast majority of de novo peptides cannot be traced to the reference proteome.

        **Shuffle test** (are partial matches real?): Each peptide was shuffled 10x
        (preserving AA composition), giving 22,610 decoy queries. 1,730 decoys matched
        (7.7%). Comparing Levenshtein distances of partial matches: real peptides have
        significantly lower edit distances to their best reference hit (median 2 vs 3,
        Mann-Whitney U p < 1e-18).

        **Conclusion**: The ~10% of de novo peptides that do match known proteins show
        closer similarity than expected by chance. The remaining ~89% are genuinely novel
        — they cannot be explained by the reference proteome.
        """
    )
    return


@app.cell
def _(data, mo):
    mo.md(f"""
    ## Match breakdown

    | Category | Count | % |
    |---|---:|---:|
    | No match (below 80% query coverage) | {data.n_no_match:,} | {100 * data.n_no_match / data.n_total:.1f}% |
    | Exact match (100% identity) | {data.n_exact:,} | {100 * data.n_exact / data.n_total:.1f}% |
    | Partial match | {data.n_partial:,} | {100 * data.n_partial / data.n_total:.1f}% |
    | **Total** | **{data.n_total:,}** | |
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Exact matches
    """)
    return


@app.cell
def _(data, extract_gene, get_source, mo):
    exact_table = data.df_exact[["query", "qaln", "target", "theader"]].copy()
    exact_table["gene"] = exact_table["theader"].apply(extract_gene)
    exact_table["db_source"] = exact_table["theader"].apply(get_source)
    exact_display = (
        exact_table[["query", "qaln", "gene", "db_source", "target"]]
        .rename(columns={"qaln": "sequence", "target": "accession"})
        .sort_values("gene")
    )
    mo.ui.table(exact_display)
    return


@app.cell
def _(data, extract_gene, get_source, mo):
    source_summary = data.df_exact[["target", "theader"]].drop_duplicates(subset="target").copy()
    source_summary["db_source"] = source_summary["theader"].apply(get_source)
    source_summary["gene"] = source_summary["theader"].apply(extract_gene)
    counts = source_summary["db_source"].value_counts()
    table = "\n".join(f"| {src} | {n} |" for src, n in counts.items())
    unique_genes = sorted(source_summary["gene"].unique())

    mo.md(
        f"### Source databases\n\n"
        f"| Source | Unique proteins |\n"
        f"|---|---:|\n{table}\n\n"
        f"**Unique genes ({len(unique_genes)}):** {', '.join(unique_genes)}"
    )
    return


@app.cell
def _(data, mo, protein_seqs, re):
    def _render_protein_context(row):
        seq = protein_seqs.get(row["target"], "")
        if not seq:
            return None
        start = row["tstart"] - 1
        end = row["tend"]
        before = seq[:start]
        match = seq[start:end]
        after = seq[end:]
        gene_match = re.search(r"GN=(\S+)", row["theader"])
        gene = gene_match.group(1) if gene_match else row["target"]
        return mo.Html(
            f"<div style='margin-bottom:1em'>"
            f"<strong>{row['query']}</strong> in <strong>{gene}</strong> "
            f"(pos {row['tstart']}-{row['tend']} / {row['tlen']} AA)"
            f"<pre style='font-family:monospace;white-space:pre-wrap;word-break:break-all;margin-top:0.3em'>"
            f"{before}<span style='color:#e63946;font-weight:bold'>{match}</span>{after}"
            f"</pre></div>"
        )

    cards = [card for _, row in data.df_exact.iterrows() if (card := _render_protein_context(row)) is not None]
    mo.vstack(cards)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Partial matches
    """)
    return


@app.cell
def _(data, mo, plt, sns):
    fig, ax = plt.subplots()
    sns.histplot(
        data.df_combined,
        x="levenshtein_norm",
        hue="source",
        kde=True,
        kde_kws={"bw_adjust": 2},
        binwidth=0.05,
        stat="density",
        common_norm=False,
        alpha=0.2,
        ax=ax,
    )
    ax.set_title("Normalized Levenshtein Distance: Real vs Shuffled (null)")
    ax.set_xlabel("Normalized Levenshtein Distance (edit dist / query length)")
    plt.tight_layout()
    mo.mpl.interactive(fig)
    return


@app.cell
def _(data, mo, stats):
    real = data.df_combined.loc[data.df_combined["source"] == "real", "levenshtein_norm"]
    shuffled = data.df_combined.loc[data.df_combined["source"] == "shuffled", "levenshtein_norm"]

    mwu = stats.mannwhitneyu(real, shuffled, alternative="less")
    ks = stats.ks_2samp(real, shuffled)

    mo.md(
        f"""
        ### Statistical tests

        **H0**: Real and shuffled normalized Levenshtein distances come from the same distribution.

        | Test | Statistic | p-value |
        |---|---:|---:|
        | Mann-Whitney U (real < shuffled) | {mwu.statistic:,.0f} | {mwu.pvalue:.2e} |
        | Kolmogorov-Smirnov (two-sided) | {ks.statistic:.4f} | {ks.pvalue:.2e} |

        **Medians**: real = {real.median():.2f}, shuffled = {shuffled.median():.2f}
        """
    )
    return


@app.cell
def _(compute_fdr, data):
    fdr_result = compute_fdr(
        data.df_partial["levenshtein_norm"],
        data.df_shuffled["levenshtein_norm"],
    )
    return (fdr_result,)


@app.cell
def _(fdr_result, mo, plt):
    fig_fdr, ax_fdr = plt.subplots(figsize=(8, 4))
    fdr_df_plot = fdr_result.fdr_df.dropna(subset=["fdr"])
    ax_fdr.plot(fdr_df_plot["threshold"], fdr_df_plot["fdr"], color="#457b9d", alpha=0.7, linewidth=1.5)
    ax_fdr.axhline(
        fdr_result.fdr_target, color="#e63946", linestyle="--", linewidth=1.5, label=f"{fdr_result.fdr_target:.0%} FDR"
    )
    if fdr_result.threshold > 0:
        ax_fdr.axvline(
            fdr_result.threshold,
            color="#2a9d8f",
            linestyle=":",
            linewidth=1.5,
            label=f"threshold = {fdr_result.threshold:.2f}",
        )
    ax_fdr.set_xlabel("Normalized Levenshtein distance threshold")
    ax_fdr.set_ylabel("FDR")
    ax_fdr.set_title("FDR vs Normalized Edit Distance Threshold (target-decoy)")
    ax_fdr.legend()
    plt.tight_layout()
    mo.mpl.interactive(fig_fdr)
    return


@app.cell
def _(data, fdr_result, mo):
    fdr_table = "\n".join(
        f"| {r['threshold']:.2f} | {int(r['n_real'])} | {r['n_decoy_scaled']:.1f} | {r['fdr']:.3f} | {'**yes**' if r['fdr'] <= fdr_result.fdr_target else 'no'} |"
        for _, r in fdr_result.fdr_df.iterrows()
        if r["n_real"] > 0
    )
    mo.md(
        f"### FDR analysis\n\n"
        f"Decoy scaling: 10x shuffled per real peptide. Distances normalized by query length.\n\n"
        f"| d (norm) | Real hits (<=d) | Decoy hits (scaled) | FDR | Pass {fdr_result.fdr_target:.0%}? |\n"
        f"|---:|---:|---:|---:|---|\n"
        f"{fdr_table}\n\n"
        f"**Threshold**: Normalized Levenshtein distance <= **{fdr_result.threshold:.2f}** passes at {fdr_result.fdr_target:.0%} FDR.\n\n"
        f"**Result**: {fdr_result.n_confident} / {data.n_partial} partial matches ({100 * fdr_result.n_confident / data.n_partial:.1f}%) are confident (non-random)."
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## Chemoproteomics cross-reference
    """)
    return


@app.cell
def _(pd, yaml, here):
    with open(here() / "experiments" / "alignment_workflow" / "datasets.yaml") as _f:
        _cfg = yaml.safe_load(_f)
    chemo_df = pd.read_csv(_cfg["datasets"]["dark_elledge"]["query_path"])
    return (chemo_df,)


@app.cell
def _(chemo_df, mo):
    an_mask = chemo_df["Proteins"].str.contains("alphanovo", na=False)
    an_peptides_in_db = chemo_df[an_mask][["Stripped.Sequence", "Proteins", "Genes_x", "Precursor.Charge"]].copy()
    mo.md(f"**{an_mask.sum():,}** / {len(chemo_df):,} entries contain an AlphaNovo peptide")
    return (an_peptides_in_db,)


@app.cell
def _(an_peptides_in_db, mo):
    mo.ui.table(an_peptides_in_db)
    return


if __name__ == "__main__":
    app.run()
