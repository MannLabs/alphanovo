"""Run the MMseqs2 peptide alignment workflow across multiple datasets.

For each dataset:
1. Extract unique query peptides → FASTA
2. Prepare reference (FASTA passthrough or extract from parquet)
3. Run MMseqs2 search
4. Generate shuffled decoys and search them
5. Run Levenshtein + FDR analysis
6. Save per-dataset results and a cross-dataset summary

Usage:
    python run_pipeline.py [--output-dir DIR] [--min-len N] [--max-len N]
    python run_pipeline.py --dry-run          # verify paths without running
    python run_pipeline.py --datasets peter_swissprot dark_elledge
"""

import argparse
import json
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import pandas as pd
from loguru import logger

from alignment_analysis import (
    AlignmentData,
    FDRResult,
    compute_alignment_levenshtein,
    compute_fdr,
    load_alignment_data,
)

SCRIPT_DIR = Path(__file__).resolve().parent
MMSEQS_SCRIPT = SCRIPT_DIR / "mmseqs_peptide_search.sh"
SHUFFLER_SCRIPT = SCRIPT_DIR / "generate_shuffled_peptides.py"


class QueryType(str, Enum):
    PREDICTIONS_DIR = "predictions_dir"
    PREDICTION_FILE = "prediction_file"
    CHEMO_CSV = "chemo_csv"


class ReferenceType(str, Enum):
    FASTA = "fasta"
    PARQUET = "parquet"


@dataclass
class DatasetConfig:
    """Configuration for a single dataset to process."""

    name: str
    query_path: Path
    reference_path: Path
    query_type: QueryType
    reference_type: ReferenceType


ENTRAPMENT_BASE = Path("/fs/pool/pool-mann-projects/Lebedev/entrapment")

DATASETS: list[DatasetConfig] = [
    # Peter dataset — personal plasma, 3 references
    DatasetConfig(
        name="peter_swissprot",
        query_path=Path(
            "/fs/gpfs41/lv12/fileset02/pool/pool-mann-projects/Kathrin/Projects"
            "/09_Alphanovo/20260302_Lab_cohort/02_raw_data/DDA/alphanovo"
        ),
        reference_path=Path(
            "/fs/pool/pool-mann-borgwardt/alphanovo/peter/personal_plasma"
            "/personal_proteome/swissprot_canonical_only.fasta"
        ),
        query_type=QueryType.PREDICTIONS_DIR,
        reference_type=ReferenceType.FASTA,
    ),
    DatasetConfig(
        name="peter_personal",
        query_path=Path(
            "/fs/gpfs41/lv12/fileset02/pool/pool-mann-projects/Kathrin/Projects"
            "/09_Alphanovo/20260302_Lab_cohort/02_raw_data/DDA/alphanovo"
        ),
        reference_path=Path(
            "/fs/pool/pool-mann-borgwardt/alphanovo/peter/personal_plasma"
            "/personal_proteome/NBR66A34_MINIMAL_personal.fasta"
        ),
        query_type=QueryType.PREDICTIONS_DIR,
        reference_type=ReferenceType.FASTA,
    ),
    DatasetConfig(
        name="peter_hybrid",
        query_path=Path(
            "/fs/gpfs41/lv12/fileset02/pool/pool-mann-projects/Kathrin/Projects"
            "/09_Alphanovo/20260302_Lab_cohort/02_raw_data/DDA/alphanovo"
        ),
        reference_path=Path(
            "/fs/pool/pool-mann-borgwardt/alphanovo/peter/personal_plasma"
            "/personal_proteome/NBR66A34_hybrid_swissprot_personal.fasta"
        ),
        query_type=QueryType.PREDICTIONS_DIR,
        reference_type=ReferenceType.FASTA,
    ),
    # Entrapment — pig on human
    DatasetConfig(
        name="pig_on_human",
        query_path=ENTRAPMENT_BASE / "human_vs_pig/predictions/human/lab_cohort_18individuals",
        reference_path=(
            ENTRAPMENT_BASE
            / "human_vs_pig/search/search_human_dia_neat_human_vs_pig"
            / "config/diann_human_entrapment/report.parquet"
        ),
        query_type=QueryType.PREDICTIONS_DIR,
        reference_type=ReferenceType.PARQUET,
    ),
    # Entrapment — human on pig
    DatasetConfig(
        name="human_on_pig",
        query_path=ENTRAPMENT_BASE / "human_vs_pig/predictions/pig",
        reference_path=(
            ENTRAPMENT_BASE
            / "human_vs_pig/search/search_pig_dia_human_vs_pig"
            / "config/diann_pig_entrapment/report.parquet"
        ),
        query_type=QueryType.PREDICTIONS_DIR,
        reference_type=ReferenceType.PARQUET,
    ),
    # Entrapment — mouse on human
    DatasetConfig(
        name="mouse_on_human",
        query_path=ENTRAPMENT_BASE / "human_vs_mouse/predictions/mouse/serum_B07-B09",
        reference_path=(
            ENTRAPMENT_BASE
            / "human_vs_mouse/search/search_human_dia_neat_human_vs_mouse"
            / "config/diann_human_mouse_entrapment/report.parquet"
        ),
        query_type=QueryType.PREDICTIONS_DIR,
        reference_type=ReferenceType.PARQUET,
    ),
    # Entrapment — human on mouse
    DatasetConfig(
        name="human_on_mouse",
        query_path=ENTRAPMENT_BASE / "human_vs_pig/predictions/human/lab_cohort_18individuals",
        reference_path=(
            ENTRAPMENT_BASE
            / "human_vs_mouse/search/search_mouse_dia_human_vs_mouse"
            / "config/diann_mouse_human_entrapment/report.parquet"
        ),
        query_type=QueryType.PREDICTIONS_DIR,
        reference_type=ReferenceType.PARQUET,
    ),
    # DARK / Elledge
    DatasetConfig(
        name="dark_elledge",
        query_path=Path(
            "/fs/pool/pool-mann-projects/Maria_Wahle/Projects/DARK/elledge"
            "/Plate1/pan_ext_all_plate1/chemo_immunopeptidome.csv"
        ),
        reference_path=Path(
            "/fs/pool/pool-mann-projects/Maria_Wahle/Projects/deNovo"
            "/New_FASTA/combined_human_reference.fasta"
        ),
        query_type=QueryType.CHEMO_CSV,
        reference_type=ReferenceType.FASTA,
    ),
]

PETER_QUERY_DIR = Path(
    "/fs/gpfs41/lv12/fileset02/pool/pool-mann-projects/Kathrin/Projects"
    "/09_Alphanovo/20260302_Lab_cohort/02_raw_data/DDA/alphanovo"
)
PETER_REFERENCES = {
    "swissprot": Path(
        "/fs/pool/pool-mann-borgwardt/alphanovo/peter/personal_plasma"
        "/personal_proteome/swissprot_canonical_only.fasta"
    ),
    "personal": Path(
        "/fs/pool/pool-mann-borgwardt/alphanovo/peter/personal_plasma"
        "/personal_proteome/NBR66A34_MINIMAL_personal.fasta"
    ),
    "hybrid": Path(
        "/fs/pool/pool-mann-borgwardt/alphanovo/peter/personal_plasma"
        "/personal_proteome/NBR66A34_hybrid_swissprot_personal.fasta"
    ),
}


def expand_peter_per_individual() -> list[DatasetConfig]:
    """Generate one DatasetConfig per (individual, reference) pair for Peter."""
    csv_files = sorted(PETER_QUERY_DIR.glob("*_predictions.csv"))
    configs = []
    for csv_path in csv_files:
        ind_id = csv_path.stem.split("Neat_")[1].replace("_predictions", "").lower()
        for ref_name, ref_path in PETER_REFERENCES.items():
            configs.append(
                DatasetConfig(
                    name=f"peter_{ref_name}_{ind_id}",
                    query_path=csv_path,
                    reference_path=ref_path,
                    query_type=QueryType.PREDICTION_FILE,
                    reference_type=ReferenceType.FASTA,
                )
            )
    return configs


def extract_peptides_from_predictions(
    query_dir: Path,
    min_len: int,
    max_len: int,
) -> list[str]:
    """Extract unique peptide sequences from AlphaNovo prediction CSVs.

    Parameters
    ----------
    query_dir : Path
        Directory (searched recursively) containing ``*_predictions.csv``.
    min_len : int
        Minimum peptide length to include.
    max_len : int
        Maximum peptide length to include.

    Returns
    -------
    list[str]
        Sorted list of unique peptide sequences.
    """
    csv_files = sorted(query_dir.rglob("*_predictions.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No *_predictions.csv files found in {query_dir}")

    peptides: set[str] = set()
    for csv_path in csv_files:
        df = pd.read_csv(csv_path, usecols=["peptide_prediction_detokenized_unmodified"])
        seqs = df["peptide_prediction_detokenized_unmodified"].dropna().unique()
        peptides.update(seqs)

    logger.info("Read {} prediction files, {} raw unique peptides", len(csv_files), len(peptides))
    filtered = sorted(p for p in peptides if min_len <= len(p) <= max_len)
    logger.info("After length filter [{}, {}]: {} peptides", min_len, max_len, len(filtered))
    return filtered


def extract_peptides_from_prediction_file(
    csv_path: Path,
    min_len: int,
    max_len: int,
) -> list[str]:
    """Extract unique peptide sequences from a single AlphaNovo prediction CSV.

    Parameters
    ----------
    csv_path : Path
        Path to a single ``*_predictions.csv`` file.
    min_len : int
        Minimum peptide length to include.
    max_len : int
        Maximum peptide length to include.

    Returns
    -------
    list[str]
        Sorted list of unique peptide sequences.
    """
    df = pd.read_csv(csv_path, usecols=["peptide_prediction_detokenized_unmodified"])
    peptides = df["peptide_prediction_detokenized_unmodified"].dropna().unique().tolist()
    logger.info("Read {}, {} raw unique peptides", csv_path.name, len(peptides))
    filtered = sorted(p for p in peptides if min_len <= len(p) <= max_len)
    logger.info("After length filter [{}, {}]: {} peptides", min_len, max_len, len(filtered))
    return filtered


def extract_peptides_from_chemo_csv(
    csv_path: Path,
    min_len: int,
    max_len: int,
) -> list[str]:
    """Extract unique AlphaNovo peptide sequences from a chemo-immunopeptidome CSV.

    Parameters
    ----------
    csv_path : Path
        Path to the merged chemo-immunopeptidome CSV.
    min_len : int
        Minimum peptide length to include.
    max_len : int
        Maximum peptide length to include.

    Returns
    -------
    list[str]
        Sorted list of unique AlphaNovo peptide sequences.
    """
    df = pd.read_csv(csv_path, usecols=["Stripped.Sequence", "Proteins"])
    an_mask = df["Proteins"].str.contains("alphanovo", na=False)
    peptides = df.loc[an_mask, "Stripped.Sequence"].dropna().unique()
    logger.info("{} AlphaNovo entries, {} unique sequences", an_mask.sum(), len(peptides))
    filtered = sorted(p for p in peptides if min_len <= len(p) <= max_len)
    logger.info("After length filter [{}, {}]: {} peptides", min_len, max_len, len(filtered))
    return filtered


def reference_fasta_from_parquet(parquet_path: Path, output_fasta: Path) -> None:
    """Extract unique peptide sequences from a DIA-NN report parquet and write as FASTA.

    Parameters
    ----------
    parquet_path : Path
        DIA-NN ``report.parquet`` file.
    output_fasta : Path
        Output FASTA path.
    """
    df = pd.read_parquet(parquet_path, columns=["Stripped.Sequence"])
    peptides = sorted(df["Stripped.Sequence"].dropna().unique())
    logger.info("Extracted {} unique reference peptides from parquet", len(peptides))
    write_peptide_fasta(peptides, output_fasta, prefix="REF")


def write_peptide_fasta(peptides: list[str], output_path: Path, prefix: str = "AN") -> None:
    """Write peptide sequences as a FASTA file.

    Parameters
    ----------
    peptides : list[str]
        List of peptide sequences.
    output_path : Path
        Output FASTA path.
    prefix : str
        Header prefix for each entry (default: ``"AN"``).
    """
    with open(output_path, "w") as f:
        for i, seq in enumerate(peptides, 1):
            f.write(f">{prefix}_{i}\n{seq}\n")
    logger.info("Wrote {} sequences to {}", len(peptides), output_path)


def run_mmseqs_search(
    query_fasta: Path,
    reference_fasta: Path,
    output_tsv: Path,
    target_db_dir: Path,
) -> None:
    """Run the MMseqs2 peptide search shell script.

    Parameters
    ----------
    query_fasta : Path
        Query peptide FASTA.
    reference_fasta : Path
        Reference FASTA (proteins or peptides).
    output_tsv : Path
        Output alignment TSV path.
    target_db_dir : Path
        Directory for the reusable MMseqs2 target database.
    """
    cmd = [
        str(MMSEQS_SCRIPT),
        str(query_fasta),
        str(reference_fasta),
        str(output_tsv),
        "--target-db",
        str(target_db_dir),
    ]
    logger.info("Running: {}", " ".join(cmd))
    subprocess.run(cmd, check=True)


def generate_shuffled_peptides(
    peptide_list: Path,
    output_path: Path,
    n_shuffles: int,
) -> None:
    """Generate shuffled decoy peptides using the shuffler script.

    Parameters
    ----------
    peptide_list : Path
        Input peptide list (one sequence per line).
    output_path : Path
        Output shuffled peptide list.
    n_shuffles : int
        Number of shuffles per peptide.
    """
    cmd = [
        sys.executable,
        str(SHUFFLER_SCRIPT),
        str(peptide_list),
        str(output_path),
        "--n-shuffles",
        str(n_shuffles),
    ]
    logger.info("Running: {}", " ".join(cmd))
    subprocess.run(cmd, check=True)


def peptide_list_to_fasta(peptide_list: Path, output_fasta: Path, prefix: str = "SHUF") -> None:
    """Convert a one-per-line peptide list to FASTA format.

    Parameters
    ----------
    peptide_list : Path
        Input file with one peptide sequence per line.
    output_fasta : Path
        Output FASTA path.
    prefix : str
        Header prefix for each entry.
    """
    peptides = peptide_list.read_text().strip().splitlines()
    write_peptide_fasta(peptides, output_fasta, prefix=prefix)


def summarize_results(data: AlignmentData, fdr: FDRResult, name: str) -> dict:
    """Create a JSON-serializable summary of alignment + FDR results.

    Parameters
    ----------
    data : AlignmentData
        Processed alignment data.
    fdr : FDRResult
        FDR analysis results.
    name : str
        Dataset name.

    Returns
    -------
    dict
        Summary dictionary.
    """
    return {
        "dataset": name,
        "n_total": data.n_total,
        "n_exact": data.n_exact,
        "n_partial": data.n_partial,
        "n_no_match": data.n_no_match,
        "pct_exact": round(100 * data.n_exact / data.n_total, 1) if data.n_total else 0,
        "pct_partial": round(100 * data.n_partial / data.n_total, 1) if data.n_total else 0,
        "pct_no_match": round(100 * data.n_no_match / data.n_total, 1) if data.n_total else 0,
        "fdr_threshold": round(fdr.threshold, 2),
        "fdr_target": fdr.fdr_target,
        "n_confident_partial": fdr.n_confident,
        "pct_confident_partial": (
            round(100 * fdr.n_confident / data.n_partial, 1) if data.n_partial else 0
        ),
    }


def process_dataset(
    config: DatasetConfig,
    output_dir: Path,
    min_len: int,
    max_len: int,
    n_shuffles: int,
) -> dict:
    """Run the full pipeline for a single dataset.

    Parameters
    ----------
    config : DatasetConfig
        Dataset configuration.
    output_dir : Path
        Root output directory. Results go into ``output_dir / config.name``.
    min_len : int
        Minimum peptide length.
    max_len : int
        Maximum peptide length.
    n_shuffles : int
        Number of decoy shuffles per peptide.

    Returns
    -------
    dict
        Summary dictionary for this dataset.
    """
    ds_dir = output_dir / config.name
    ds_dir.mkdir(parents=True, exist_ok=True)
    logger.info("=== Processing {} ===", config.name)

    query_fasta = ds_dir / "query_peptides.fasta"
    query_list = ds_dir / "query_peptides.txt"
    shuffled_list = ds_dir / "shuffled_peptides.txt"
    shuffled_fasta = ds_dir / "shuffled_peptides.fasta"
    results_tsv = ds_dir / "results.tsv"
    shuffled_results_tsv = ds_dir / "shuffled_results.tsv"
    target_db_dir = ds_dir / "mmseqs_targetdb"

    if config.query_type == QueryType.PREDICTIONS_DIR:
        peptides = extract_peptides_from_predictions(config.query_path, min_len, max_len)
    elif config.query_type == QueryType.PREDICTION_FILE:
        peptides = extract_peptides_from_prediction_file(config.query_path, min_len, max_len)
    else:
        peptides = extract_peptides_from_chemo_csv(config.query_path, min_len, max_len)

    write_peptide_fasta(peptides, query_fasta)
    query_list.write_text("\n".join(peptides) + "\n")

    if config.reference_type == ReferenceType.PARQUET:
        reference_fasta = ds_dir / "reference_peptides.fasta"
        reference_fasta_from_parquet(config.reference_path, reference_fasta)
    else:
        reference_fasta = config.reference_path

    logger.info("Running MMseqs2 search (real peptides)")
    run_mmseqs_search(query_fasta, reference_fasta, results_tsv, target_db_dir)

    logger.info("Generating {} shuffled decoys per peptide", n_shuffles)
    generate_shuffled_peptides(query_list, shuffled_list, n_shuffles)
    peptide_list_to_fasta(shuffled_list, shuffled_fasta)

    logger.info("Running MMseqs2 search (shuffled decoys)")
    run_mmseqs_search(shuffled_fasta, reference_fasta, shuffled_results_tsv, target_db_dir)

    logger.info("Running analysis")
    data = load_alignment_data(query_fasta, results_tsv, shuffled_results_tsv)
    fdr = compute_fdr(
        data.df_partial["levenshtein_norm"],
        data.df_shuffled["levenshtein_norm"],
        decoy_scale=n_shuffles,
    )

    summary = summarize_results(data, fdr, config.name)
    summary_path = ds_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("Summary: {}", summary)

    return summary


def verify_paths(datasets: list[DatasetConfig]) -> bool:
    """Check that all input paths exist.

    Parameters
    ----------
    datasets : list[DatasetConfig]
        Datasets to verify.

    Returns
    -------
    bool
        True if all paths exist, False otherwise.
    """
    all_ok = True
    for ds in datasets:
        q_ok = ds.query_path.exists()
        r_ok = ds.reference_path.exists()
        status_q = "OK" if q_ok else "MISSING"
        status_r = "OK" if r_ok else "MISSING"
        logger.info("[{}] query: {} [{}]", ds.name, ds.query_path, status_q)
        logger.info("[{}] reference: {} [{}]", ds.name, ds.reference_path, status_r)
        if not (q_ok and r_ok):
            all_ok = False
    return all_ok


def analyze_peter_individuals(
    output_dir: Path,
    min_len: int,
    max_len: int,
) -> None:
    """Produce per-individual match and sharing-analysis tables for Peter datasets.

    Cross-references the aggregate Peter MMseqs2 results with each individual's
    prediction CSV to produce:

    - ``peter_sharing_distribution.json`` — how many peptides appear in N individuals
    - ``peter_individual_analysis.tsv`` — per-(individual, reference) match counts
      split into unique-to-individual and shared peptides

    Requires that the aggregate peter runs (``peter_swissprot``, ``peter_personal``,
    ``peter_hybrid``) have already been completed.

    Parameters
    ----------
    output_dir : Path
        Root results directory containing ``peter_<ref>/`` subdirectories.
    min_len : int
        Minimum peptide length filter (must match the aggregate run).
    max_len : int
        Maximum peptide length filter (must match the aggregate run).
    """
    csv_files = sorted(PETER_QUERY_DIR.glob("*_predictions.csv"))
    if not csv_files:
        logger.warning("No Peter prediction CSVs found in {}", PETER_QUERY_DIR)
        return

    ind_peptides: dict[str, set[str]] = {}
    pep_counter: Counter[str] = Counter()

    for csv_path in csv_files:
        ind_id = csv_path.stem.split("Neat_")[1].replace("_predictions", "")
        peptides = set(extract_peptides_from_prediction_file(csv_path, min_len, max_len))
        ind_peptides[ind_id] = peptides
        pep_counter.update(peptides)

    unique_peps = {p for p, c in pep_counter.items() if c == 1}

    sharing_dist = Counter(pep_counter.values())
    sharing_path = output_dir / "peter_sharing_distribution.json"
    sharing_path.write_text(
        json.dumps(
            {
                "total_unique_peptides": len(pep_counter),
                "n_single_individual": len(unique_peps),
                "n_shared": len(pep_counter) - len(unique_peps),
                "distribution": [
                    {"n_individuals": n, "n_peptides": count}
                    for n, count in sorted(sharing_dist.items())
                ],
            },
            indent=2,
        )
        + "\n"
    )
    logger.info("Sharing distribution saved to {}", sharing_path)

    def _sort_key(ind_id: str) -> int:
        return int(ind_id.split("Ind")[1].split("_")[0])

    rows: list[dict] = []
    for ref_name in PETER_REFERENCES:
        ds_dir = output_dir / f"peter_{ref_name}"
        results_path = ds_dir / "results.tsv"
        query_list_path = ds_dir / "query_peptides.txt"

        if not results_path.exists() or not query_list_path.exists():
            logger.warning("Skipping {} — aggregate results not found", ref_name)
            continue

        peptide_list = query_list_path.read_text().strip().splitlines()
        pep_to_id = {pep: f"AN_{i + 1}" for i, pep in enumerate(peptide_list)}

        results = pd.read_csv(results_path, sep="\t")
        results["levenshtein"] = compute_alignment_levenshtein(results)
        exact_ids = set(results.loc[results["levenshtein"] == 0, "query"].unique())
        all_match_ids = set(results["query"].unique())

        for ind_id in sorted(ind_peptides, key=_sort_key):
            peps = ind_peptides[ind_id]
            u_peps = peps & unique_peps
            s_peps = peps - unique_peps

            all_an = {pep_to_id[p] for p in peps if p in pep_to_id}
            u_an = {pep_to_id[p] for p in u_peps if p in pep_to_id}
            s_an = {pep_to_id[p] for p in s_peps if p in pep_to_id}

            n_total = len(all_an)
            n_matched = len(all_an & all_match_ids)
            n_exact = len(all_an & exact_ids)
            u_matched = len(u_an & all_match_ids)
            u_exact = len(u_an & exact_ids)
            s_matched = len(s_an & all_match_ids)
            s_exact = len(s_an & exact_ids)

            rows.append(
                {
                    "reference": ref_name,
                    "subject": ind_id,
                    "n_total": n_total,
                    "n_unique": len(u_an),
                    "n_shared": len(s_an),
                    "n_matched": n_matched,
                    "n_exact": n_exact,
                    "n_partial": n_matched - n_exact,
                    "n_no_match": n_total - n_matched,
                    "pct_matched": round(100 * n_matched / n_total, 1) if n_total else 0,
                    "unique_matched": u_matched,
                    "unique_exact": u_exact,
                    "unique_pct_matched": round(100 * u_matched / len(u_an), 1) if u_an else 0,
                    "shared_matched": s_matched,
                    "shared_exact": s_exact,
                    "shared_pct_matched": round(100 * s_matched / len(s_an), 1) if s_an else 0,
                }
            )

    if rows:
        df = pd.DataFrame(rows)
        table_path = output_dir / "peter_individual_analysis.tsv"
        df.to_csv(table_path, sep="\t", index=False)
        logger.info("Per-individual analysis ({} rows) saved to {}", len(df), table_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR / "results")
    parser.add_argument("--min-len", type=int, default=8)
    parser.add_argument("--max-len", type=int, default=14)
    parser.add_argument("--n-shuffles", type=int, default=10)
    parser.add_argument("--datasets", nargs="*", help="Run only these datasets (by name)")
    parser.add_argument("--peter-per-individual", action="store_true", help="Expand Peter datasets per individual")
    parser.add_argument("--dry-run", action="store_true", help="Verify paths and exit")
    args = parser.parse_args()

    datasets = list(DATASETS)
    if args.peter_per_individual:
        peter_names = {"peter_swissprot", "peter_personal", "peter_hybrid"}
        datasets = [d for d in datasets if d.name not in peter_names]
        datasets.extend(expand_peter_per_individual())

    if args.datasets:
        names = set(args.datasets)
        datasets = [d for d in datasets if d.name in names]
        unknown = names - {d.name for d in datasets}
        if unknown:
            all_names = [d.name for d in DATASETS]
            if args.peter_per_individual:
                all_names.extend(d.name for d in expand_peter_per_individual())
            logger.error("Unknown datasets: {}. Available: {}", unknown, all_names)
            sys.exit(1)

    if args.dry_run or not verify_paths(datasets):
        if not args.dry_run:
            logger.error("Some paths are missing. Fix them or use --datasets to skip.")
            sys.exit(1)
        sys.exit(0)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for config in datasets:
        summary = process_dataset(config, args.output_dir, args.min_len, args.max_len, args.n_shuffles)
        summaries.append(summary)

    cross_summary_path = args.output_dir / "summary_all.json"
    cross_summary_path.write_text(json.dumps(summaries, indent=2) + "\n")
    logger.info("Cross-dataset summary: {}", cross_summary_path)

    peter_refs_present = any(
        (args.output_dir / f"peter_{ref}" / "results.tsv").exists()
        for ref in PETER_REFERENCES
    )
    if peter_refs_present:
        logger.info("Running per-individual sharing analysis for Peter datasets")
        analyze_peter_individuals(args.output_dir, args.min_len, args.max_len)

    logger.info("All done.")


if __name__ == "__main__":
    main()
