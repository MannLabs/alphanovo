"""Identify an individual from a cohort using MMseqs2 approximate matching.

Extends the exact substring approach (personal_proteome_identification.py) by
using MMseqs2 sequence alignment, which captures near-miss peptides within a
configurable Levenshtein distance threshold.

For each individual's predictions, counts peptides that match a variant-only
protein (present in the hybrid FASTA but absent from the canonical FASTA) at
Levenshtein distance <= threshold, while having no equal-or-better match in
the canonical proteome.

Usage
-----
    python variant_exclusive_analysis.py \
        --predictions '/path/to/alphanovo/*_predictions.csv' \
        --canonical swissprot_canonical_only.fasta \
        --hybrid NBR66A34_hybrid_swissprot_personal.fasta \
        --output results.pdf
"""

import argparse
import subprocess
import sys
import tempfile
from glob import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from alignment_analysis import compute_alignment_levenshtein
from alphanovo.utils.anchor_bag_matcher import normalize_il
from alphanovo.utils.fasta_mapping import parse_fasta
from alphanovo.utils.figures.visual_config import (
    EDGE_COLORS,
    FONT_SIZES,
    apply_style,
    lighten_color,
)

SCRIPT_DIR = Path(__file__).resolve().parent
MMSEQS_SCRIPT = SCRIPT_DIR / "mmseqs_peptide_search.sh"

HIGHLIGHT_EDGE = EDGE_COLORS["AlphaNovo"]
OTHER_EDGE = "#9e9e9e"

WELL_PATTERN = __import__("re").compile(r"Ind\d+_[A-H]\d+")


def extract_sample_id(path: Path) -> str:
    """Extract sample ID (e.g. Ind9_A9) from prediction file name."""
    match = WELL_PATTERN.search(path.stem)
    return match.group(0) if match else path.stem


def build_variant_fasta(
    canonical_path: str,
    hybrid_path: str,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Build I/L-normalized canonical and variant-only FASTAs.

    Parameters
    ----------
    canonical_path : str
        Path to canonical SwissProt FASTA.
    hybrid_path : str
        Path to hybrid FASTA (canonical + personal variants).
    output_dir : Path
        Directory for output FASTAs.

    Returns
    -------
    tuple[Path, Path]
        Paths to the canonical and variant-only normalized FASTAs.
    """
    canonical = parse_fasta(canonical_path)
    hybrid = parse_fasta(hybrid_path)
    canonical_keys = set(canonical.keys())
    variant_only = {k: v for k, v in hybrid.items() if k not in canonical_keys}

    canonical_fasta = output_dir / "canonical_il.fasta"
    variant_fasta = output_dir / "variant_only_il.fasta"

    with open(canonical_fasta, "w") as f:
        for acc, seq in canonical.items():
            f.write(f">{acc}\n{normalize_il(seq)}\n")

    with open(variant_fasta, "w") as f:
        for acc, seq in variant_only.items():
            f.write(f">{acc}\n{normalize_il(seq)}\n")

    print(
        f"Canonical: {len(canonical)} proteins, "
        f"Variant-only: {len(variant_only)} proteins"
    )
    return canonical_fasta, variant_fasta


def load_predictions(
    pred_paths: list[Path],
) -> tuple[dict[str, dict[str, float]], list[str], dict[str, str]]:
    """Load per-individual peptides with scores and build pooled query FASTA.

    Parameters
    ----------
    pred_paths : list[Path]
        Paths to prediction CSV files.

    Returns
    -------
    tuple[dict[str, dict[str, float]], list[str], dict[str, str]]
        ``(ind_pep_scores, pep_list, pep_to_id)`` where ind_pep_scores maps
        sample_id -> {peptide: max_score}, pep_list is all unique peptides
        sorted, and pep_to_id maps peptide -> query ID.
    """
    ind_pep_scores: dict[str, dict[str, float]] = {}
    all_peptides: set[str] = set()

    for pred_path in pred_paths:
        sample_id = extract_sample_id(pred_path)
        df = pd.read_csv(
            pred_path,
            usecols=["peptide_prediction_detokenized_unmodified", "score"],
        ).dropna()
        df["pep"] = (
            df["peptide_prediction_detokenized_unmodified"]
            .str.strip()
            .str.upper()
            .apply(normalize_il)
        )
        ind_pep_scores[sample_id] = df.groupby("pep")["score"].max().to_dict()
        all_peptides |= set(ind_pep_scores[sample_id])
        print(f"  {sample_id}: {len(ind_pep_scores[sample_id])} unique peptides")

    pep_list = sorted(all_peptides)
    pep_to_id = {pep: f"PEP_{i}" for i, pep in enumerate(pep_list, 1)}
    print(f"Total pooled: {len(pep_list)} unique peptides")
    return ind_pep_scores, pep_list, pep_to_id


def run_mmseqs(
    query_fasta: Path,
    target_fasta: Path,
    output_tsv: Path,
    target_db_dir: Path,
) -> pd.DataFrame:
    """Run MMseqs2 search and return results with Levenshtein distances."""
    cmd = [
        str(MMSEQS_SCRIPT),
        str(query_fasta),
        str(target_fasta),
        str(output_tsv),
        "--target-db",
        str(target_db_dir),
        "--top-n",
        "1",
    ]
    subprocess.run(cmd, check=True)
    df = pd.read_csv(output_tsv, sep="\t")
    df["levenshtein"] = compute_alignment_levenshtein(df)
    return df


def compute_variant_exclusive(
    ind_pep_scores: dict[str, dict[str, float]],
    pep_to_id: dict[str, str],
    var_best: pd.DataFrame,
    can_best: pd.DataFrame,
    max_d: int,
    score_thresholds: np.ndarray,
) -> dict[str, list[int]]:
    """Count variant-exclusive peptides per individual across score thresholds.

    Parameters
    ----------
    ind_pep_scores : dict[str, dict[str, float]]
        Per-individual peptide scores.
    pep_to_id : dict[str, str]
        Peptide to query ID mapping.
    var_best : pd.DataFrame
        Best variant hit per query, indexed by query ID.
    can_best : pd.DataFrame
        Best canonical hit per query, indexed by query ID.
    max_d : int
        Maximum Levenshtein distance threshold.
    score_thresholds : np.ndarray
        Score thresholds to sweep.

    Returns
    -------
    dict[str, list[int]]
        Sample ID -> list of counts (one per threshold).
    """
    var_d_series = var_best["levenshtein"]
    can_d_series = can_best["levenshtein"]
    var_passing = set(var_d_series[var_d_series <= max_d].index)

    results: dict[str, list[int]] = {}
    for sample_id, pep_scores in ind_pep_scores.items():
        counts = []
        for thresh in score_thresholds:
            filtered = {p for p, s in pep_scores.items() if s >= thresh}
            an_ids = {pep_to_id[p] for p in filtered if p in pep_to_id}
            candidates = an_ids & var_passing
            n = 0
            for q in candidates:
                var_d = var_d_series[q]
                if q in can_d_series.index:
                    if can_d_series[q] > var_d:
                        n += 1
                else:
                    n += 1
            counts.append(n)
        results[sample_id] = counts
    return results


def plot_score_sweep(
    results: dict[str, list[int]],
    score_thresholds: np.ndarray,
    max_d: int,
    output_path: str,
    highlight_id: str | None = None,
) -> None:
    """Plot variant-exclusive peptide counts across score thresholds."""
    apply_style()

    fig, ax = plt.subplots(figsize=(7, 7))

    if highlight_id is None:
        no_filter = {sid: counts[0] for sid, counts in results.items()}
        highlight_id = max(no_filter, key=no_filter.get)

    def _sort_key(sid: str) -> int:
        m = WELL_PATTERN.search(sid)
        return int(m.group(0).split("_")[0].replace("Ind", "")) if m else 0

    for sample_id in sorted(results, key=_sort_key):
        is_highlight = sample_id == highlight_id
        label = sample_id.split("_")[0] if is_highlight else None
        ax.plot(
            score_thresholds,
            results[sample_id],
            color=HIGHLIGHT_EDGE if is_highlight else OTHER_EDGE,
            linewidth=2.5 if is_highlight else 0.8,
            alpha=1.0 if is_highlight else 0.4,
            label=label,
            zorder=10 if is_highlight else 1,
        )

    ax.set_xlabel("Minimum AlphaNovo score threshold", fontsize=FONT_SIZES["axes_label"])
    ax.set_ylabel("Variant-exclusive peptides", fontsize=FONT_SIZES["axes_label"])
    ax.set_title(
        f"Levenshtein distance \u2264 {max_d}",
        fontsize=FONT_SIZES["title"],
        fontweight="bold",
    )
    ax.legend(fontsize=FONT_SIZES["legend"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    print(f"Saved {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--predictions", nargs="+", required=True,
        help="Paths or glob patterns to prediction CSV files.",
    )
    parser.add_argument("--canonical", required=True, help="Canonical SwissProt FASTA.")
    parser.add_argument("--hybrid", required=True, help="Hybrid FASTA (canonical + personal variants).")
    parser.add_argument("--output", default="variant_exclusive_score_sweep.pdf", help="Output figure path.")
    parser.add_argument("--max-d", type=int, default=2, help="Maximum Levenshtein distance (default: 2).")
    parser.add_argument("--work-dir", type=Path, default=None, help="Working directory for intermediate files.")
    args = parser.parse_args()

    pred_paths = []
    for pattern in args.predictions:
        pred_paths.extend(Path(p) for p in sorted(glob(pattern)))
    if not pred_paths:
        print("No prediction files found.")
        sys.exit(1)

    work_dir = Path(args.work_dir) if args.work_dir else Path(tempfile.mkdtemp(prefix="variant_excl_"))
    work_dir.mkdir(parents=True, exist_ok=True)
    print(f"Working directory: {work_dir}")

    canonical_fasta, variant_fasta = build_variant_fasta(args.canonical, args.hybrid, work_dir)

    print("\nLoading predictions...")
    ind_pep_scores, pep_list, pep_to_id = load_predictions(pred_paths)

    query_fasta = work_dir / "all_peptides.fasta"
    with open(query_fasta, "w") as f:
        for pep in pep_list:
            f.write(f">{pep_to_id[pep]}\n{pep}\n")

    print("\nRunning MMseqs2 against variant-only proteins...")
    var_results = run_mmseqs(
        query_fasta, variant_fasta,
        work_dir / "variant_results.tsv",
        work_dir / "mmseqs_variant_db",
    )
    var_best = var_results.sort_values("levenshtein").drop_duplicates("query", keep="first").set_index("query")

    print("\nRunning MMseqs2 against canonical proteins...")
    can_results = run_mmseqs(
        query_fasta, canonical_fasta,
        work_dir / "canonical_results.tsv",
        work_dir / "mmseqs_canonical_db",
    )
    can_best = can_results.sort_values("levenshtein").drop_duplicates("query", keep="first").set_index("query")

    print("\nComputing variant-exclusive counts...")
    score_thresholds = np.arange(-1.0, 1.01, 0.05)
    results = compute_variant_exclusive(
        ind_pep_scores, pep_to_id, var_best, can_best,
        args.max_d, score_thresholds,
    )

    no_filter = {sid: counts[0] for sid, counts in results.items()}
    top_id = max(no_filter, key=no_filter.get)
    print(f"\nTop candidate (no score filter): {top_id} ({no_filter[top_id]} peptides)")
    for sid in sorted(results, key=lambda x: no_filter[x], reverse=True):
        print(f"  {sid}: {no_filter[sid]}")

    plot_score_sweep(results, score_thresholds, args.max_d, args.output, highlight_id=top_id)


if __name__ == "__main__":
    main()
