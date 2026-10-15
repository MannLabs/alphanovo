"""Unlabelled paired diagnostics never rely on fabricated peptide references."""

import csv
import hashlib
import json
import shutil
from copy import deepcopy

import h5py
import numpy as np
import pytest
import torch
from alphabase.constants.atom import MASS_ISOTOPE
from omegaconf import OmegaConf
from typer.main import get_command

from alphanovo.tokenizers import Alphabet
from experiments.ablations.inference.run import compose_job, file_provenance
from experiments.ablations.isolation_window.application_reporting import aggregate_applications
from experiments.ablations.isolation_window.paired_emissions import (
    analyze_emissions,
    app,
    precursor_diagnostics,
    prediction_agreement,
)


@pytest.fixture
def unlabelled_manifest(tmp_path):
    alphabet = Alphabet()
    peptide = [alphabet.cls_idx, *alphabet.encode("PEPTIDE", "", ""), alphabet.eos_idx]
    other = [alphabet.cls_idx, *alphabet.encode("PEPTLDEK", "", ""), alphabet.eos_idx]
    mz = float(alphabet.calc_mass_batch_from_tokens(torch.tensor([peptide]), torch.tensor([2]))[0])
    source = tmp_path / "source/sample.hdf"
    source.parent.mkdir()
    with h5py.File(source, "w") as handle:
        for name, values in {
            "spec_idx": range(5),
            "charge": [2] * 5,
            "precursor_mz": [mz] * 5,
            "isolation_window_target_mz": [mz] * 5,
            "isolation_window_lower_offset": [0.7] * 5,
            "isolation_window_upper_offset": [0.7] * 5,
        }.items():
            handle.create_dataset(f"library/precursor_df/{name}", data=values)
    dataset = {
        "name": "sample",
        "application": "plasma",
        "smoke_group": "plasma",
        "regime": "tryptic",
        "path": str(source),
        "dataset_type": "in_memory",
        "is_preprocessed": False,
        "files": [file_provenance(source)],
        "audit_hdf": {"path": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()},
    }
    checkpoint = tmp_path / "final.ckpt"
    checkpoint.write_bytes(b"selected shared weights")
    identity = file_provenance(checkpoint)
    jobs = []
    for mode, predictions in (
        ("ppm", [peptide, peptide, peptide, [], []]),
        ("window", [peptide, other, [], peptide, []]),
    ):
        directory = tmp_path / mode
        (directory / "results").mkdir(parents=True)
        _overrides, text = compose_job("baseline", f"metadata_{mode}", dataset, str(checkpoint), directory)
        config = OmegaConf.create(text)
        config.inference.compute_metrics = False
        text = OmegaConf.to_yaml(config, resolve=True)
        (directory / "config.yaml").write_text(text)
        digest = hashlib.sha256(text.encode()).hexdigest()
        jobs.append(
            {
                "variant": "baseline",
                "profile": f"metadata_{mode}",
                "dataset": "sample",
                "destination": str(directory),
                "config_sha256": digest,
            }
        )
        (directory / "execution.json").write_text(
            json.dumps({"returncode": 0, "checkpoint": identity, "dataset": dataset, "config_sha256": digest})
        )
        rows = [
            {
                "spec_idx": index,
                "beam_rank": 0,
                "peptide_prediction": str(tokens),
                "score": (-0.2 if index == 1 and mode == "ppm" else 0.8) if tokens else "nan",
            }
            for index, tokens in enumerate(predictions)
        ]
        if mode == "window":
            rows.reverse()
        with (directory / "results/sample_predictions.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"jobs": jobs, "datasets": [dataset], "checkpoints": {"baseline": identity}}))
    audit = tmp_path / "acquisition_audit.json"
    audit.write_text(json.dumps({"files": [{"window_hdf": dataset["audit_hdf"]}]}))
    (tmp_path / "provenance.json").write_text(
        json.dumps(
            {
                "input_audits": {"plasma": str(audit)},
                "input_audit_identities": {
                    "plasma": {"path": str(audit), "sha256": hashlib.sha256(audit.read_bytes()).hexdigest()}
                },
            }
        )
    )
    return manifest


@pytest.fixture
def multiple_sample_manifest(unlabelled_manifest, tmp_path):
    record = json.loads(unlabelled_manifest.read_text())
    dataset = deepcopy(record["datasets"][0])
    source = tmp_path / "source/second.hdf"
    shutil.copy2(dataset["path"], source)
    dataset.update(name="second", path=str(source), files=[file_provenance(source)])
    dataset["audit_hdf"] = {"path": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    paired_jobs = []
    for original in record["jobs"]:
        job = deepcopy(original)
        old = tmp_path / original["profile"].removeprefix("metadata_")
        directory = tmp_path / f"second_{original['profile']}"
        (directory / "results").mkdir(parents=True)
        config = OmegaConf.load(old / "config.yaml")
        config.inference.peak_path = str(source)
        config.inference.output_path = str(directory / "results")
        text = OmegaConf.to_yaml(config, resolve=True)
        (directory / "config.yaml").write_text(text)
        digest = hashlib.sha256(text.encode()).hexdigest()
        job.update(dataset="second", destination=str(directory), config_sha256=digest)
        execution = json.loads((old / "execution.json").read_text())
        execution.update(dataset=dataset, config_sha256=digest)
        (directory / "execution.json").write_text(json.dumps(execution))
        shutil.copy2(old / "results/sample_predictions.csv", directory / "results/second_predictions.csv")
        paired_jobs.append(job)
    record["datasets"].append(dataset)
    record["jobs"].extend(paired_jobs)
    unlabelled_manifest.write_text(json.dumps(record))
    audit = tmp_path / "acquisition_audit.json"
    audit.write_text(json.dumps({"files": [{"window_hdf": item["audit_hdf"]} for item in record["datasets"]]}))
    provenance = tmp_path / "provenance.json"
    receipt = json.loads(provenance.read_text())
    receipt["input_audit_identities"]["plasma"]["sha256"] = hashlib.sha256(audit.read_bytes()).hexdigest()
    provenance.write_text(json.dumps(receipt))
    return unlabelled_manifest


def test_precursor_diagnostics_keep_production_isotope_direction_and_empty_exclusion():
    alphabet = Alphabet()
    tokens = torch.tensor([alphabet.cls_idx, *alphabet.encode("PEPTIDE", "", ""), alphabet.eos_idx])
    mz = float(alphabet.calc_mass_batch_from_tokens(tokens[None, :], torch.tensor([2]))[0])
    observed = mz + float(MASS_ISOTOPE) / 2
    source = {
        "charge": np.array([2, 2, 2]),
        "precursor_mz_observed": np.array([observed, mz + 0.3, mz]),
        "isolation_window_target_mz": np.array([observed, mz + 0.3, mz]),
        "isolation_window_lower_offset": np.array([0.7, 0.7, 0.7]),
        "isolation_window_upper_offset": np.array([0.7, 0.7, 0.7]),
    }
    result = precursor_diagnostics(
        [tokens, tokens, torch.tensor([], dtype=torch.long)],
        source,
        {"precursor_mass_tol": 50, "isotope_error_range": [0, 1]},
        alphabet,
    )
    assert result["ppm"].tolist() == [[False, True], [False, False], [False, False]]
    assert result["window"][0].all()
    assert result["window"][1].all()
    assert not result["window"][2].any()
    assert np.isnan(result["predicted_mz"][2])


def test_unlabelled_analysis_partitions_all_spectra_without_truth(unlabelled_manifest, tmp_path):
    output = tmp_path / "analysis"
    path = analyze_emissions(unlabelled_manifest, output)
    with (output / "prediction_changes.csv").open(newline="") as handle:
        changes = list(csv.DictReader(handle))
    all_emitted = [
        row
        for row in changes
        if row["operating_point"] == "all_emitted" and row["agreement_definition"] == "token_exact"
    ]
    assert [int(row["count"]) for row in all_emitted] == [1, 1, 1, 1, 1]
    score_zero = [
        row
        for row in changes
        if row["operating_point"] == "score_ge_zero" and row["agreement_definition"] == "token_exact"
    ]
    assert [int(row["count"]) for row in score_zero] == [1, 0, 1, 2, 1]
    with (output / "emission_summary.csv").open(newline="") as handle:
        points = list(csv.DictReader(handle))
    assert [int(row["n_retained"]) for row in points] == [3, 3, 2, 3]
    assert float(points[0]["coverage"]) == 0.6
    report = json.loads(path.read_text())
    assert report["interpretation"] == "paired_inference_outputs_without_correctness_ground_truth"
    assert report["datasets"][0]["dataset"]["application"] == "plasma"
    assert set(report["datasets"][0]["observed_precursor_source_columns"].values()) == {"precursor_mz"}
    assert "plasma" in report["input_provenance"]["acquisition_audits"]
    with (output / "application_coverage_differences.csv").open(newline="") as handle:
        differences = list(csv.DictReader(handle))
    assert [int(row["n_spectra"]) for row in differences] == [5, 5]
    assert [float(row["coverage_delta_pp"]) for row in differences] == pytest.approx([0, 20])
    with pytest.raises(FileExistsError):
        analyze_emissions(unlabelled_manifest, output)


def test_unlabelled_analysis_rejects_incomplete_coverage(unlabelled_manifest, tmp_path):
    path = tmp_path / "window/results/sample_predictions.csv"
    path.write_text("\n".join(path.read_text().splitlines()[:-1]) + "\n")
    with pytest.raises(ValueError, match="coverage"):
        analyze_emissions(unlabelled_manifest, tmp_path / "analysis")


def test_unlabelled_cli_parses_scheduled_options(unlabelled_manifest, tmp_path):
    context = get_command(app).make_context(
        "paired_emissions",
        [
            "--manifest",
            str(unlabelled_manifest),
            "--output",
            str(tmp_path / "analysis"),
            "--workers",
            "4",
            "--threads-per-worker",
            "4",
        ],
    )
    assert context.params["manifest"] == str(unlabelled_manifest)
    assert context.params["output"] == str(tmp_path / "analysis")
    assert context.params["workers"] == 4
    assert context.params["threads_per_worker"] == 4


def test_spawned_workers_preserve_serial_sample_and_application_reports(multiple_sample_manifest, tmp_path):
    serial, parallel = tmp_path / "serial", tmp_path / "parallel"
    analyze_emissions(multiple_sample_manifest, serial, workers=1, threads_per_worker=1)
    audit = analyze_emissions(multiple_sample_manifest, parallel, workers=2, threads_per_worker=1)
    filenames = sorted(path.name for path in serial.glob("*.csv"))
    assert filenames == sorted(path.name for path in parallel.glob("*.csv"))
    for name in filenames:
        assert (serial / name).read_bytes() == (parallel / name).read_bytes(), name
    report = json.loads(audit.read_text())
    assert report["execution"]["workers"] == 2
    assert report["execution"]["start_method"] == "spawn"
    assert {item["dataset"]["name"] for item in report["datasets"]} == {"sample", "second"}
    assert sum(item["n_spectra"] for item in report["datasets"]) == 10


def test_changed_pinned_acquisition_audit_is_rejected_before_output(unlabelled_manifest, tmp_path):
    audit = tmp_path / "acquisition_audit.json"
    audit.write_text(audit.read_text() + "\n")
    output = tmp_path / "analysis"
    with pytest.raises(ValueError, match="changed since application planning"):
        analyze_emissions(unlabelled_manifest, output)
    assert not output.exists()


def test_consumer_rejects_unrelated_pinned_acquisition_before_output(unlabelled_manifest, tmp_path):
    audit = tmp_path / "acquisition_audit.json"
    audit.write_text(json.dumps({"files": []}))
    provenance = tmp_path / "provenance.json"
    receipt = json.loads(provenance.read_text())
    receipt["input_audit_identities"]["plasma"]["sha256"] = hashlib.sha256(audit.read_bytes()).hexdigest()
    provenance.write_text(json.dumps(receipt))
    output = tmp_path / "analysis"
    with pytest.raises(ValueError, match="absent from the pinned acquisition audit"):
        analyze_emissions(unlabelled_manifest, output)
    assert not output.exists()


def test_mass_agreement_retains_full_production_matching_beyond_exact_or_il_tokens():
    alphabet = Alphabet()
    pairs = [("PEPTIDEK", "PEPTIDEQ"), ("PEPTIDEK", "PEPTIDEL"), ("", "")]
    predictions = {
        mode: {"tokens": [tuple(alphabet.encode(pair[index], "", "")) for pair in pairs]}
        for index, mode in enumerate(("ppm", "window"))
    }
    agreement = prediction_agreement(predictions, alphabet)
    assert agreement["token_exact"].tolist() == [False, False, True]
    assert agreement["mass_matched"].tolist() == [True, False, False]


def test_application_rates_weight_spectra_instead_of_averaging_samples():
    summary, changes = [], []
    for sample, size, ppm_count in (("small", 1, 1), ("large", 9, 0)):
        for mode, retained in (("ppm", ppm_count), ("window", size)):
            summary.append(
                {
                    "dataset": sample,
                    "application": "immunopeptidomics",
                    "mode": mode,
                    "operating_point": "all_emitted",
                    "n_spectra": size,
                    "n_emitted": retained,
                    "n_retained": retained,
                    "n_matches_ppm": retained,
                    "n_matches_window": retained,
                }
            )
        for agreement in ("token_exact", "mass_matched"):
            for state, count in (
                ("both_retained_unchanged", ppm_count),
                ("both_retained_changed", 0),
                ("ppm_only", 0),
                ("window_only", size - ppm_count),
                ("neither_retained", 0),
            ):
                changes.append(
                    {
                        "dataset": sample,
                        "application": "immunopeptidomics",
                        "operating_point": "all_emitted",
                        "agreement_definition": agreement,
                        "state": state,
                        "n_spectra": size,
                        "count": count,
                    }
                )
    result = aggregate_applications(summary, changes)
    difference = result["application_coverage_differences"][0]
    assert difference["n_spectra"] == 10
    assert difference["n_samples"] == 2
    assert difference["ppm_coverage"] == 0.1
    assert difference["window_coverage"] == 1
    assert difference["coverage_delta_pp"] == 90
    window_only = [row for row in result["application_prediction_changes"] if row["state"] == "window_only"]
    assert [row["fraction_of_all_spectra"] for row in window_only] == [0.9, 0.9]
