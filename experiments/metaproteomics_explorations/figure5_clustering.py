"""Explain additional peptides through UHGP protein clustering.

Accepted peptide-spectrum matches of both pooled searches are collected into
``population/``. Peptides credited only to appended AlphaNovo entries are
searched exactly in the baseline and UHGP-100 protein FASTAs (``mapping/``).
UHGP-100 proteins that carry a peptide absent from the baseline are linked to
their UHGP-90 representatives through the membership TSVs (``linkage/``), the
two proteins are aligned (``alignments/``) and the peptide's location is
classified as a substitution, an indel or a missing terminus (``summary/``).

A peptide counts as an AlphaNovo addition only when no accepted match of the
expanded search credits it to a reference protein.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.metaproteomics_explorations import uhgp_clustering_align as alignment
from experiments.metaproteomics_explorations import uhgp_clustering_links as linkage
from experiments.metaproteomics_explorations import uhgp_clustering_mapping as mapping
from experiments.metaproteomics_explorations import uhgp_clustering_report as report
from experiments.metaproteomics_explorations.figure5_inputs import read_json

SEARCH_LABELS = {"augmented": "AN+", "standard": "AN-"}
FLAGS = (
    "appended_assignment",
    "full_length_appended_literal",
    "full_length_appended_normalized",
    "appended_subsequence",
)
OBSERVATION_SCHEMA = pa.schema(
    [
        ("observation_id", pa.string()),
        ("search", pa.string()),
        ("run", pa.string()),
        ("scan", pa.int64()),
        ("charge", pa.int64()),
        ("spectrum", pa.string()),
        ("norm", pa.string()),
        ("sequence", pa.string()),
        ("modified_form", pa.string()),
        ("target", pa.bool_()),
        ("peptide_report_member", pa.bool_()),
        ("accepted", pa.bool_()),
        *[(name, pa.bool_()) for name in FLAGS],
        ("primary_protein", pa.string()),
        ("protein_ids", pa.list_(pa.string())),
        ("psm_report_row", pa.int64()),
        ("psm_raw", pa.string()),
    ]
)
PEPTIDE_SCHEMA = pa.schema(
    [
        ("norm", pa.string()),
        ("accepted_an_minus", pa.bool_()),
        ("accepted_an_plus", pa.bool_()),
        ("an_plus_exclusive", pa.bool_()),
        *[(name, pa.bool_()) for name in FLAGS],
        ("accepted_psms_an_minus", pa.int64()),
        ("accepted_psms_an_plus", pa.int64()),
        ("literal_sequences", pa.list_(pa.string())),
    ]
)


def pooled_population(source: Path, candidates: pd.DataFrame, output: Path) -> None:
    """Write the accepted pooled observations and their distinct peptides.

    Parameters
    ----------
    source : Path
        Accepted target PSMs of both pooled searches, from the search report tables.
    candidates : pandas.DataFrame
        Appended AlphaNovo entries with ``protein_id`` and ``sequence``.
    output : Path
        Directory receiving ``observations.parquet`` and ``peptides.parquet``.
        A PSM is a full-length recovery when an appended entry it maps to equals
        its literal or I/L-normalized sequence, and a subsequence otherwise.
    """
    columns = [name for name in OBSERVATION_SCHEMA.names if name not in (*FLAGS, "norm")]
    rows = pd.read_parquet(source, columns=[*columns, "normalized_sequence", "appended_assignment"])
    rows = rows.rename(columns={"normalized_sequence": "norm"})
    rows["search"] = rows["search"].map(SEARCH_LABELS)
    rows["protein_ids"] = rows["protein_ids"].map(json.loads)
    appended = rows.loc[rows["appended_assignment"], ["sequence", "norm", "protein_ids"]].explode("protein_ids")
    parents = candidates.set_index("protein_id")["sequence"].loc[appended["protein_ids"]].to_numpy()
    literal = pd.Series(parents == appended["sequence"].to_numpy(), index=appended.index)
    normalized = pd.Series(parents == appended["norm"].to_numpy(), index=appended.index)
    rows["full_length_appended_literal"] = literal.groupby(level=0).any().reindex(rows.index, fill_value=False)
    rows["full_length_appended_normalized"] = normalized.groupby(level=0).any().reindex(rows.index, fill_value=False)
    rows["appended_subsequence"] = rows["appended_assignment"] & ~rows["full_length_appended_normalized"]
    pq.write_table(
        pa.Table.from_pandas(rows[OBSERVATION_SCHEMA.names], schema=OBSERVATION_SCHEMA, preserve_index=False),
        output / "observations.parquet",
        compression="zstd",
    )
    plus = rows["search"].eq("AN+")
    grouped = rows.assign(
        plus=plus.astype(np.int64),
        minus=(~plus).astype(np.int64),
        plus_reference=plus & ~rows["appended_assignment"],
    ).groupby("norm", sort=True)
    peptides = grouped[list(FLAGS)].any()
    counts = grouped[["plus", "minus", "plus_reference"]].agg({"plus": "sum", "minus": "sum", "plus_reference": "any"})
    peptides["appended_assignment"] &= ~counts["plus_reference"]
    peptides["accepted_psms_an_minus"] = counts["minus"]
    peptides["accepted_psms_an_plus"] = counts["plus"]
    peptides["accepted_an_minus"] = counts["minus"] > 0
    peptides["accepted_an_plus"] = counts["plus"] > 0
    peptides["an_plus_exclusive"] = peptides["accepted_an_plus"] & ~peptides["accepted_an_minus"]
    peptides["literal_sequences"] = grouped["sequence"].agg(lambda values: sorted(set(values)))
    pq.write_table(
        pa.Table.from_pandas(peptides.reset_index()[PEPTIDE_SCHEMA.names], schema=PEPTIDE_SCHEMA, preserve_index=False),
        output / "peptides.parquet",
        compression="zstd",
    )


def run(config: dict, inputs: dict, output: Path | None = None) -> Path:
    """Locate peptide sequences absent from the searched UHGP90 proteins.

    Parameters
    ----------
    config : dict
        Input paths, UHGP membership TSVs, worker settings and the supplement's example.
    inputs : dict
        Acquisition records linking each sample to its mzML file.
    output : Path, optional
        Destination; ``validation/pooled`` under the analysis directory by default.

    Returns
    -------
    Path
        Directory containing peptide matches, clustering evidence and the example.
    """
    run_root = Path(config["output_root"])
    root = run_root / "validation/pooled" if output is None else output
    workers = config["resources"]["workers"]
    prepared = read_json(run_root / "PREPARED.json")
    summary = read_json(run_root / "reporting/summary/COMPLETE.json")
    candidates = pd.read_parquet(prepared["candidate_populations"]["pooled"]["retention"])
    (root / "population").mkdir(parents=True)
    pooled_population(Path(summary["outputs"]["pooled_observations"]), candidates, root / "population")
    baseline = Path(prepared["common_reference"])
    mapping.run(root=root, baseline=baseline, uhgp100=Path(config["references"]["uhgp100"]), workers=workers)
    linkage.extract_links(
        hits=root / "mapping/uhgp100_hits.parquet",
        eligible=root / "mapping/eligible.parquet",
        membership90=Path(config["linkage"]["uhgp90"]),
        membership100=Path(config["linkage"]["uhgp100"]),
        fasta90=Path(config["references"]["microbial"]),
        mapped_members=root / "mapping/members.fasta",
        output=root / "linkage/extracted",
    )
    alignment.run(root, workers=workers, max_alignment_cells=25_000_000)
    report.run(
        root,
        config["validation"]["example"],
        mzml={row["run"]: Path(row["mzml"]) for row in inputs["runs"]},
        fragger_params=run_root / "searches/pooled_augmented/fragger.params",
    )
    return root
