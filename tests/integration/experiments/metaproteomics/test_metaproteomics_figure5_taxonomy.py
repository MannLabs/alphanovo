"""Taxonomy owner census excludes baseline observations and preserves empty runs."""

import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from alphanovo.constants.search import MASS_UNITS_PER_DA
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import figure5_taxonomy as taxonomy
from experiments.metaproteomics_explorations import package_mapping_pooled as pooled


def _observation(
    run: str, scan: int, sequence: str, *, appended: bool, primary: str | None = None, mapped: str = ""
) -> dict:
    mass = (
        sum(
            taxonomy.evidence.RESIDUE_MASS_UNITS[aa]
            + (
                taxonomy.evidence.MODIFICATION_MASS_UNITS[taxonomy.evidence.CARBAMIDOMETHYL_MODIFICATION]
                if aa == "C"
                else 0
            )
            for aa in sequence
        )
        + taxonomy.evidence.WATER_MASS_UNITS
    ) / MASS_UNITS_PER_DA
    return {
        "search_name": "pooled_augmented",
        "spectrum": f"{run}.{scan}.{scan}.2",
        "run": run,
        "scan": scan,
        "charge": 2,
        "sequence": sequence,
        "normalized_sequence": normalize_peptide_sequence(sequence),
        "assigned_modifications": "",
        "calculated_mass": mass,
        "observed_mass": mass,
        "precursor_mz": mass / 2 + 1.007276,
        "retention": 90.0,
        "protein_start": "1",
        "primary_protein": primary or ("a|alphanovo|whole" if appended else "reference"),
        "accepted": True,
        "target": True,
        "appended_assignment": appended,
        "psm_raw": json.dumps({"Probability": "0.99", "Mapped Proteins": mapped}),
    }


@pytest.fixture
def cohort(tmp_path):
    rows = [
        _observation("runA", 1, "PEPTIDE", appended=True),
        _observation("runA", 2, "PEPTLDE", appended=False, primary="a|alphanovo|whole", mapped="reference"),
        _observation("runB", 1, "MACKRKR", appended=True),
        _observation("runB", 2, "ACDEFGK", appended=False),
        {**_observation("runA", 900, "YYYYYYY", appended=False), "search_name": "pooled_standard"},
    ]
    runs = ["runA", "runB", "empty_run"]
    mzml = {run: str(tmp_path / f"{run}.mzML") for run in runs}
    return rows, runs, mzml


@pytest.mark.parametrize("empty", [False, True])
def test_augmented_taxonomy_census_preserves_sources_and_empty_runs(tmp_path, cohort, empty):
    rows, runs, mzml = cohort
    table = pa.Table.from_pylist(rows)
    source = tmp_path / "observations.parquet"
    pq.write_table(table.slice(0, 0) if empty else table, source, row_group_size=1)
    output = tmp_path / "split"
    per_run, cohort = taxonomy._stream_observations(
        str(source),
        runs,
        mzml,
        output,
        "pooled_augmented",
        memory_bytes=1024**2,
    )
    assert {source: counts["accepted"] for source, counts in cohort.items()} == {
        "catalogue": 0 if empty else 2,
        "appended": 0 if empty else 2,
    }
    assert cohort["appended"]["members"] == (set() if empty else {"PEPTIDE", "MACKRKR"})
    assert cohort["catalogue"]["members"] == (set() if empty else {"PEPTIDE", "ACDEFGK"})
    assert all(counts["accepted"] == 0 for counts in per_run["empty_run"].values())
    for run in runs:
        psms = pd.read_csv(output / f"{run}.tsv", sep="\t")
        assert len(psms) == (0 if empty or run == "empty_run" else 2)
        assert all(".900." not in spectrum for spectrum in psms["Spectrum"])
        credited = [pooled._source(row) for row in psms.fillna("").astype(str).to_dict("records")]
        expected = [
            "appended" if row["appended_assignment"] else "catalogue"
            for row in rows
            if row["run"] == run and row["search_name"] == "pooled_augmented" and not empty
        ]
        assert credited == expected


def test_duplicate_accepted_spectrum_owners_never_publish_run_tables(tmp_path, cohort):
    rows, runs, mzml = cohort
    rows.append(dict(rows[0]))
    message = "duplicate accepted spectrum owners"
    source = tmp_path / "observations.parquet"
    pq.write_table(pa.Table.from_pylist(rows), source, row_group_size=1)
    output = tmp_path / "split"
    with pytest.raises(ValueError, match=message):
        taxonomy._stream_observations(str(source), runs, mzml, output, "pooled_augmented", memory_bytes=1024**2)
    assert not list(output.glob("*.tsv"))
