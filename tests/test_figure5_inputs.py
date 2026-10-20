"""Scientific candidate cuts and independent Figure 5 search populations."""

from pathlib import Path

import pandas as pd
import pytest
from omegaconf import OmegaConf

from experiments.metaproteomics_explorations import figure5_inputs as inputs


def test_exact_discovery_folds_and_eleven_independent_search_populations(tmp_path):
    cohort = [
        {"sample": f"{group}_{number}", "group": group, "injection": str(number) if group == "Technical" else ""}
        for group, count in (("Technical", 12), ("Workflow", 15), ("Intra", 11), ("Inter", 10))
        for number in range(1, count + 1)
    ]
    for row in cohort:
        for kind, suffix in (("prediction_csv", "csv"), ("mzml", "mzML")):
            path = tmp_path / f"{row['sample']}.{suffix}"
            path.write_text("input\n")
            row[kind] = str(path)
    manifest = tmp_path / "cohort.csv"
    pd.DataFrame(cohort).to_csv(manifest, index=False)
    cohort = inputs.read_cohort(manifest)
    folds = inputs.cohort_folds(cohort)
    assert folds == {
        fold: {
            "heldout": [f"Technical_{number}" for number in heldout],
            "discovery": [f"Technical_{number}" for number in range(1, 13) if number not in heldout],
        }
        for fold, heldout in {"A": (1, 4, 7, 10), "B": (2, 5, 8, 11), "C": (3, 6, 9, 12)}.items()
    }
    all_samples = [row["sample"] for row in cohort]
    expected = {"pooled_standard": (all_samples, None), "pooled_augmented": (all_samples, "pooled")}
    for fold, split in folds.items():
        expected.update(
            {
                f"crossfit_{fold}_standard": (split["heldout"], None),
                f"crossfit_{fold}_augmented": (split["heldout"], fold),
                f"all12_{fold}": (split["heldout"], "all12"),
            }
        )
    searches = inputs.search_populations(cohort)
    assert len(searches) == 11
    assert {row["name"]: (row["run_stems"], row["candidates"]) for row in searches} == expected


def test_eligibility_preserves_saved_owners_and_score_length_bag_boundaries(tmp_path: Path):
    original = {
        inputs.PREDICTION_COLUMN_PEPTIDE_UNMODIFIED: "PEPTIDELK",
        inputs.PREDICTION_COLUMN_PEPTIDE_MODIFIED: "PEPTIDELK",
        inputs.PREDICTION_COLUMN_BAGS: "PEPTIDELK",
        inputs.PREDICTION_COLUMN_SCORE: 0.9,
        "prec_mz": 500.123,
        "prec_charge": 2,
        "spec_idx": 10,
        "beam_rank": 9,
    }
    rows = [
        original,
        dict(original),
        {**original, inputs.PREDICTION_COLUMN_SCORE: 0.899},
        {**original, inputs.PREDICTION_COLUMN_PEPTIDE_UNMODIFIED: "PEPTIDEK"},
        {**original, inputs.PREDICTION_COLUMN_BAGS: "PEPTIDE[L]K"},
        {**original, inputs.PREDICTION_COLUMN_SCORE: 0.99, "beam_rank": 1},
        {**original, inputs.PREDICTION_COLUMN_PEPTIDE_UNMODIFIED: None},
        {**original, inputs.PREDICTION_COLUMN_BAGS: None},
        {
            **original,
            inputs.PREDICTION_COLUMN_PEPTIDE_UNMODIFIED: "PEPTIDELKK",
            inputs.PREDICTION_COLUMN_PEPTIDE_MODIFIED: "PEPTIDELKK",
            inputs.PREDICTION_COLUMN_BAGS: "PEPTIDE[L]KK",
        },
    ]
    path = tmp_path / "predictions.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    actual = inputs.extract_observations({"run": "sample", "prediction": str(path), "mzml": "sample.mzML"})
    assert actual.prediction_row.tolist() == [0, 1, 5, 8]
    assert actual.beam_rank.tolist() == [9, 9, 1, 9]
    assert actual.observation_id.tolist() == [f"physical:sample:{index}" for index in (0, 1, 5, 8)]
    assert actual.normalized_sequence.tolist() == ["PEPTIDEIK"] * 3 + ["PEPTIDEIKK"]
    assert actual.sequence.tolist() == ["PEPTIDELK"] * 3 + ["PEPTIDELKK"]
    assert actual.resolved_positions.tolist() == [9] * 4
    assert actual.precursor_mz.tolist() == [500.123] * 4
    assert actual.charge.tolist() == [2] * 4


@pytest.mark.parametrize("resource", ["memory_gb", "ram_gb", "inventory_workers"])
def test_prepared_search_rejects_allocation_drift(tmp_path, resource):
    config = {
        "output_root": str(tmp_path),
        "tools": {key: str(tmp_path / key) for key in ("fragpipe", "tools_folder", "msfragger", "java_home")},
        "resources": {
            "cpus": 4,
            "memory_gb": 16,
            "ram_gb": 8,
            "timeout_minutes": 60,
            "inventory_workers": 2,
            "inventory_heap_gb": 2,
            "native_threads": 1,
        },
    }
    name = "pooled_augmented"
    search = inputs._search_config(
        config, tmp_path / "database.fasta", tmp_path / "workflow", tmp_path / "manifest", name
    )
    path = tmp_path / "search.yaml"
    OmegaConf.save(search, path)
    inputs.write_json(
        tmp_path / "PREPARED.json",
        {"searches": [{"name": name, "config": str(path)}]},
    )
    config["resources"][resource] += 1
    with pytest.raises(ValueError, match="Prepared search resources differ"):
        inputs.validate_search_resources(config, name)
