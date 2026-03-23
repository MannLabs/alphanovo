"""Analysis utilities for MMseqs2 peptide alignment results.

Functions for loading alignment data, computing Levenshtein distances,
parsing FASTA headers, and running target-decoy FDR estimation.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import Levenshtein
import numpy as np
import pandas as pd
from biotite.sequence.io import fasta


def extract_gene(header: str) -> str:
    """Extract gene name from a FASTA header.

    Tries GN= field first, then UniProt _HUMAN convention, then falls back
    to the first 20 characters of the accession.

    Parameters
    ----------
    header : str
        Full FASTA header string.

    Returns
    -------
    str
        Extracted gene name.
    """
    m = re.search(r"GN=(\S+)", header)
    if m:
        return m.group(1)
    m = re.search(r"\|(\w+)_HUMAN", header)
    if m:
        return m.group(1)
    return header.split("|")[0][:20]


def get_source(header: str) -> str:
    """Classify the database source from a FASTA header.

    Parameters
    ----------
    header : str
        Full FASTA header string.

    Returns
    -------
    str
        One of ``"nuORFdb"``, ``"UniProt"``, ``"Ensembl"``, or ``"OpenProt"``.
    """
    if "nuORFdb" in header:
        return "nuORFdb"
    if header.startswith("sp|") or header.startswith("tr|"):
        return "UniProt"
    if "ENSP" in header or "ENST" in header:
        return "Ensembl"
    return "OpenProt"


def compute_alignment_levenshtein(df: pd.DataFrame) -> pd.Series:
    """Compute end-to-end Levenshtein distance for each alignment row.

    The distance accounts for the aligned region plus any unaligned prefix
    and suffix of the query.

    Parameters
    ----------
    df : pd.DataFrame
        Alignment results with columns ``qaln``, ``taln``, ``qstart``,
        ``qlen``, and ``qend``.

    Returns
    -------
    pd.Series
        Levenshtein distance for each row.
    """
    return df.apply(  # type: ignore[return-value]
        lambda r: Levenshtein.distance(r["qaln"].replace("-", ""), r["taln"].replace("-", ""))
        + (r["qstart"] - 1)
        + (r["qlen"] - r["qend"]),
        axis=1,
    )


def load_reference_proteins(fasta_path: Path) -> dict[str, str]:
    """Load a reference FASTA file into a ``{accession: sequence}`` dict.

    Parameters
    ----------
    fasta_path : Path
        Path to the reference FASTA file.

    Returns
    -------
    dict[str, str]
        Mapping from accession (first whitespace-delimited token) to
        protein sequence.
    """
    fasta_file = fasta.FastaFile.read(str(fasta_path))
    return {header.split()[0]: seq_str for header, seq_str in fasta_file.items()}


@dataclass
class AlignmentData:
    """Container for processed alignment results."""

    df_partial: pd.DataFrame
    df_exact: pd.DataFrame
    df_shuffled: pd.DataFrame
    df_combined: pd.DataFrame
    n_total: int
    n_exact: int
    n_partial: int
    n_no_match: int


def load_alignment_data(
    query_fasta: Path,
    results_tsv: Path,
    shuffled_results_tsv: Path,
) -> AlignmentData:
    """Load and process real and shuffled alignment results.

    Parameters
    ----------
    query_fasta : Path
        FASTA file with query peptides (used to count total peptides).
    results_tsv : Path
        MMseqs2 alignment results for real peptides.
    shuffled_results_tsv : Path
        MMseqs2 alignment results for shuffled (decoy) peptides.

    Returns
    -------
    AlignmentData
        Processed alignment data with exact/partial/shuffled splits and
        summary counts.
    """
    all_peptides = fasta.FastaFile.read(str(query_fasta))
    n_total = len(all_peptides)

    df_all = pd.read_csv(results_tsv, sep="\t")
    df_all["levenshtein"] = compute_alignment_levenshtein(df_all)
    df_all["levenshtein_norm"] = df_all["levenshtein"] / df_all["qlen"]

    exact_mask = df_all["levenshtein"] == 0
    exact_queries = df_all.loc[exact_mask, "query"].unique()
    partial_queries = df_all.loc[~exact_mask, "query"].unique()

    df_partial = pd.DataFrame(df_all[~exact_mask])
    df_partial["source"] = "real"

    df_shuffled = pd.read_csv(shuffled_results_tsv, sep="\t")
    df_shuffled["levenshtein"] = compute_alignment_levenshtein(df_shuffled)
    df_shuffled["levenshtein_norm"] = df_shuffled["levenshtein"] / df_shuffled["qlen"]
    df_shuffled["source"] = "shuffled"

    df_exact = pd.DataFrame(df_all[exact_mask])
    df_combined = pd.concat([df_partial, df_shuffled], ignore_index=True)

    return AlignmentData(
        df_partial=df_partial,
        df_exact=df_exact,
        df_shuffled=df_shuffled,
        df_combined=df_combined,
        n_total=n_total,
        n_exact=len(exact_queries),
        n_partial=len(set(partial_queries) - set(exact_queries)),
        n_no_match=n_total - df_all["query"].nunique(),
    )


@dataclass
class FDRResult:
    """Container for FDR analysis results."""

    fdr_df: pd.DataFrame
    threshold: float
    n_confident: int
    fdr_target: float


def compute_fdr(
    real_distances: pd.Series,
    decoy_distances: pd.Series,
    decoy_scale: int = 10,
    fdr_target: float = 0.05,
    step: float = 0.01,
) -> FDRResult:
    """Estimate FDR at each distance threshold using target-decoy.

    Parameters
    ----------
    real_distances : pd.Series
        Distances for real (target) peptide alignments (raw or normalized).
    decoy_distances : pd.Series
        Distances for shuffled (decoy) peptide alignments (raw or normalized).
    decoy_scale : int
        Number of decoy shuffles per real peptide (default: 10).
    fdr_target : float
        FDR cutoff for determining the passing threshold (default: 0.05).
    step : float
        Bin width for distance thresholds (default: 0.01).

    Returns
    -------
    FDRResult
        FDR table, optimal threshold, and count of confident matches.
    """
    max_d = float(max(real_distances.max(), decoy_distances.max()))
    thresholds = np.arange(step, max_d + step, step)

    records = []
    for d in thresholds:
        n_real = int((real_distances <= d).sum())
        n_decoy = int((decoy_distances <= d).sum())
        n_decoy_scaled = n_decoy / decoy_scale
        fdr = n_decoy_scaled / n_real if n_real > 0 else np.nan
        records.append({"threshold": round(d, 4), "n_real": n_real, "n_decoy_scaled": n_decoy_scaled, "fdr": fdr})

    fdr_df = pd.DataFrame(records)
    passing = fdr_df.loc[fdr_df["fdr"] <= fdr_target]
    threshold = float(passing["threshold"].max()) if len(passing) > 0 else 0.0
    n_confident = int((real_distances <= threshold).sum()) if threshold > 0 else 0

    return FDRResult(fdr_df=fdr_df, threshold=threshold, n_confident=n_confident, fdr_target=fdr_target)
