import marimo

__generated_with = "0.21.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import re

    import Levenshtein
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    from biotite.sequence.io import fasta
    from pyprojroot import here
    from scipy import stats

    return Levenshtein, fasta, here, mo, np, pd, plt, re, sns, stats


@app.cell
def _(pd):
    chemo_df = pd.read_csv(
        "/fs/pool/pool-mann-projects/Maria_Wahle/Projects/DARK/elledge/Plate1/pan_ext_all_plate1/chemo_immunopeptidome.csv",
    )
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


@app.cell
def _(Levenshtein, fasta, here, pd):
    DATA_DIR = here() / "experiments" / "alignment_workflow" / "test_data"

    all_peptides = fasta.FastaFile.read(str(DATA_DIR / "alphanovo_peptides.fasta"))
    n_total = len(all_peptides)

    # Real peptide alignments
    df_all = pd.read_csv(DATA_DIR / "results.tsv", sep="\t")
    df_all["levenshtein"] = df_all.apply(
        lambda r: Levenshtein.distance(r["qaln"].replace("-", ""), r["taln"].replace("-", ""))
        + (r["qstart"] - 1)
        + (r["qlen"] - r["qend"]),
        axis=1,
    )
    exact_mask = df_all["levenshtein"] == 0
    exact_queries = df_all.loc[exact_mask, "query"].unique()
    partial_queries = df_all.loc[~exact_mask, "query"].unique()
    n_exact = len(exact_queries)
    n_partial = len(set(partial_queries) - set(exact_queries))
    n_no_match = n_total - df_all["query"].nunique()

    df = df_all[~exact_mask].copy()
    df["source"] = "real"

    # Shuffled (decoy) peptide alignments
    df_shuffled = pd.read_csv(DATA_DIR / "shuffled_results.tsv", sep="\t")
    df_shuffled["levenshtein"] = df_shuffled.apply(
        lambda r: Levenshtein.distance(r["qaln"].replace("-", ""), r["taln"].replace("-", ""))
        + (r["qstart"] - 1)
        + (r["qlen"] - r["qend"]),
        axis=1,
    )
    df_shuffled["source"] = "shuffled"

    df_exact = df_all[exact_mask].copy()

    df_combined = pd.concat([df, df_shuffled], ignore_index=True)
    return (
        df,
        df_combined,
        df_exact,
        df_shuffled,
        n_exact,
        n_no_match,
        n_partial,
        n_total,
    )


@app.cell
def _(mo, n_exact, n_no_match, n_partial, n_total):
    n_matched = n_exact + n_partial
    mo.md(
        f"""
        # Provenance of AlphaNovo de novo peptides

        **Question**: Where do AlphaNovo's de novo peptides come from? How many can be
        traced back to known proteins, and are the partial matches real or random?

        **Setup**: {n_total:,} unique de novo peptides (8-14 AA) from Plate 1
        immunopeptidome searched against a 626K-sequence human reference proteome using
        MMseqs2 (sensitivity 7.5, k=5, 80% query coverage threshold).

        **Results**:

        - {n_no_match:,} / {n_total:,} ({100 * n_no_match / n_total:.1f}%) — no match to any known protein
        - {n_matched:,} / {n_total:,} ({100 * n_matched / n_total:.1f}%) — matched a reference protein
          - {n_exact:,} exact matches (100% identity, removed from downstream analysis)
          - {n_partial:,} partial matches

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
def _(mo, n_exact, n_no_match, n_partial, n_total):
    mo.md(f"""
    ## Match breakdown

    | Category | Count | % |
    |---|---:|---:|
    | No match (below 80% query coverage) | {n_no_match:,} | {100 * n_no_match / n_total:.1f}% |
    | Exact match (100% identity) | {n_exact:,} | {100 * n_exact / n_total:.1f}% |
    | Partial match | {n_partial:,} | {100 * n_partial / n_total:.1f}% |
    | **Total** | **{n_total:,}** | |
    """)
    return


@app.cell
def _(df_exact, mo, re):
    def extract_gene(header):
        m = re.search(r"GN=(\S+)", header)
        if m:
            return m.group(1)
        m = re.search(r"\|(\w+)_HUMAN", header)
        if m:
            return m.group(1)
        return header.split("|")[0][:20]

    exact_table = df_exact[["query", "qaln", "target", "theader"]].copy()
    exact_table["gene"] = exact_table["theader"].apply(extract_gene)

    def get_source(header):
        if "nuORFdb" in header:
            return "nuORFdb"
        if header.startswith("sp|") or header.startswith("tr|"):
            return "UniProt"
        if "ENSP" in header or "ENST" in header:
            return "Ensembl"
        return "OpenProt"

    exact_table["db_source"] = exact_table["theader"].apply(get_source)
    exact_display = (
        exact_table[["query", "qaln", "gene", "db_source", "target"]]
        .rename(columns={"qaln": "sequence", "target": "accession"})
        .sort_values("gene")
    )
    mo.ui.table(exact_display)
    return


@app.cell
def _(fasta, here):
    ref_fasta = here() / "experiments" / "alignment_workflow" / "test_data" / "reference.fasta"
    fasta_file = fasta.FastaFile.read(str(ref_fasta))
    protein_seqs = {}
    for header, seq_str in fasta_file.items():
        target_id = header.split()[0]
        protein_seqs[target_id] = seq_str
    return (protein_seqs,)


@app.cell
def _(df_exact, mo, protein_seqs, re):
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

    cards = [card for _, row in df_exact.iterrows() if (card := _render_protein_context(row)) is not None]
    mo.vstack(cards)
    return


@app.cell
def _(df_exact):
    df_exact.qaln.str.len().value_counts()
    return


@app.cell
def _(df_exact, mo, re):
    def _get_source(header):
        if "nuORFdb" in header:
            return "nuORFdb"
        if header.startswith("sp|") or header.startswith("tr|"):
            return "UniProt"
        if "ENSP" in header or "ENST" in header:
            return "Ensembl"
        return "OpenProt"

    def _extract_gene(header):
        m = re.search(r"GN=(\S+)", header)
        if m:
            return m.group(1)
        m = re.search(r"\|(\w+)_HUMAN", header)
        if m:
            return m.group(1)
        return header.split("|")[0][:20]

    source_summary = df_exact[["target", "theader"]].drop_duplicates(subset="target").copy()
    source_summary["db_source"] = source_summary["theader"].apply(_get_source)
    source_summary["gene"] = source_summary["theader"].apply(_extract_gene)
    counts = source_summary["db_source"].value_counts()
    table = "\n".join(f"| {src} | {n} |" for src, n in counts.items())
    unique_genes = sorted(source_summary["gene"].unique())

    mo.md(
        f"## Source databases for exact matches\n\n"
        f"| Source | Unique proteins |\n"
        f"|---|---:|\n{table}\n\n"
        f"**Unique genes ({len(unique_genes)}):** {', '.join(unique_genes)}"
    )
    return


@app.cell
def _(df):
    df
    return


@app.cell
def _(df_combined, mo, plt, sns):
    fig, ax = plt.subplots()
    sns.histplot(
        df_combined,
        x="levenshtein",
        hue="source",
        kde=True,
        kde_kws={"bw_adjust": 2},
        discrete=True,
        stat="density",
        common_norm=False,
        alpha=0.2,
        ax=ax,
    )
    ax.set_title("Levenshtein Distance: Real vs Shuffled (null)")
    ax.set_xlabel("Levenshtein Distance")
    plt.tight_layout()
    mo.mpl.interactive(fig)    # plt.savefig("partial_mappings.pdf")
    return


@app.cell
def _(df_combined, mo, stats):
    real = df_combined.loc[df_combined["source"] == "real", "levenshtein"]
    shuffled = df_combined.loc[df_combined["source"] == "shuffled", "levenshtein"]

    mwu = stats.mannwhitneyu(real, shuffled, alternative="less")
    ks = stats.ks_2samp(real, shuffled)

    mo.md(
        f"""
        ## Statistical tests

        **H0**: Real and shuffled Levenshtein distances come from the same distribution.

        | Test | Statistic | p-value |
        |---|---:|---:|
        | Mann-Whitney U (real < shuffled) | {mwu.statistic:,.0f} | {mwu.pvalue:.2e} |
        | Kolmogorov-Smirnov (two-sided) | {ks.statistic:.4f} | {ks.pvalue:.2e} |

        **Medians**: real = {real.median():.0f}, shuffled = {shuffled.median():.0f}
        """
    )
    return


@app.cell
def _(df, df_shuffled, np, pd):
    DECOY_SCALE = 10
    FDR_TARGET = 0.05

    real_lev = df["levenshtein"]
    decoy_lev = df_shuffled["levenshtein"]
    max_d = int(max(real_lev.max(), decoy_lev.max()))
    thresholds = np.arange(1, max_d + 1)

    fdr_records = []
    for d in thresholds:
        n_real = int((real_lev <= d).sum())
        n_decoy = int((decoy_lev <= d).sum())
        n_decoy_scaled = n_decoy / DECOY_SCALE
        fdr = n_decoy_scaled / n_real if n_real > 0 else np.nan
        fdr_records.append({"threshold": d, "n_real": n_real, "n_decoy_scaled": n_decoy_scaled, "fdr": fdr})

    fdr_df = pd.DataFrame(fdr_records)
    passing = fdr_df.loc[fdr_df["fdr"] <= FDR_TARGET]
    fdr_threshold = int(passing["threshold"].max()) if len(passing) > 0 else 0
    n_confident = int((real_lev <= fdr_threshold).sum()) if fdr_threshold > 0 else 0
    return FDR_TARGET, fdr_df, fdr_threshold, n_confident


@app.cell
def _(FDR_TARGET, fdr_df, fdr_threshold, mo, plt):
    fig_fdr, ax_fdr = plt.subplots(figsize=(8, 4))
    ax_fdr.bar(fdr_df["threshold"], fdr_df["fdr"], color="#457b9d", alpha=0.7, width=0.8)
    ax_fdr.axhline(FDR_TARGET, color="#e63946", linestyle="--", linewidth=1.5, label=f"{FDR_TARGET:.0%} FDR")
    if fdr_threshold > 0:
        ax_fdr.axvline(
            fdr_threshold + 0.5, color="#2a9d8f", linestyle=":", linewidth=1.5, label=f"threshold = {fdr_threshold}"
        )
    ax_fdr.set_xlabel("Levenshtein distance threshold (d)")
    ax_fdr.set_ylabel("FDR")
    ax_fdr.set_title("FDR vs Edit Distance Threshold (target-decoy)")
    ax_fdr.legend()
    plt.tight_layout()
    mo.mpl.interactive(fig_fdr)
    return


@app.cell
def _(FDR_TARGET, fdr_df, fdr_threshold, mo, n_confident, n_partial):
    fdr_table = "\n".join(
        f"| {int(r['threshold'])} | {int(r['n_real'])} | {r['n_decoy_scaled']:.1f} | {r['fdr']:.3f} | {'**yes**' if r['fdr'] <= FDR_TARGET else 'no'} |"
        for _, r in fdr_df.iterrows()
        if r["n_real"] > 0
    )
    mo.md(
        f"## FDR analysis of partial matches\n\n"
        f"Decoy scaling: 10x shuffled per real peptide.\n\n"
        f"| d | Real hits (<=d) | Decoy hits (scaled) | FDR | Pass {FDR_TARGET:.0%}? |\n"
        f"|---:|---:|---:|---:|---|\n"
        f"{fdr_table}\n\n"
        f"**Threshold**: Levenshtein distance <= **{fdr_threshold}** passes at {FDR_TARGET:.0%} FDR.\n\n"
        f"**Result**: {n_confident} / {n_partial} partial matches ({100 * n_confident / n_partial:.1f}%) are confident (non-random)."
    )
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
