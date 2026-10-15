"""Native-score endpoints preserve source labels, pairing and bootstrap weights."""

import csv
import hashlib
import json

import h5py
import numpy as np
import pytest
from omegaconf import OmegaConf
from typer.main import get_command

from alphanovo.tokenizers import Alphabet
from experiments.ablations.inference.run import compose_job, file_provenance
from experiments.ablations.isolation_window.analysis import (
    PairedDataset,
    load_pairs,
    native_curves,
    operating_points,
    paired_differences,
    score_rows,
)
from experiments.ablations.isolation_window.run import _verified_acquisition, analyze, app


@pytest.fixture
def pair():
    return PairedDataset(
        "species",
        "tryptic",
        np.arange(4),
        np.asarray(["AAA", "AAA", "CCC", "DDD"]),
        np.asarray([[0.8, 0.8], [0.8, 0.8], [-0.3, -0.2], [0.2, np.nan]]),
        np.asarray([[True, True], [True, True], [True, True], [True, False]]),
        np.asarray([[True, True], [False, True], [True, True], [False, False]]),
        {},
    )


@pytest.fixture
def paired_manifest(tmp_path):
    alphabet = Alphabet()
    source = tmp_path / "source/species.hdf"
    source.parent.mkdir()
    sequences = ["PEPTIDE", "RNKELNNGRL", "MASS"]
    mods, sites = ["", "Deamidated@N", ""], ["", "6", ""]
    with h5py.File(source, "w") as handle:
        for name, values in {"spec_idx": [10, 11, 12], "sequence": sequences, "mods": mods, "mod_sites": sites}.items():
            handle.create_dataset(f"library/precursor_df/{name}", data=values)
    dataset = {
        "name": "species",
        "regime": "tryptic",
        "path": str(source),
        "dataset_type": "in_memory",
        "is_preprocessed": False,
        "files": [file_provenance(source)],
    }
    checkpoint = tmp_path / "checkpoint/final.ckpt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"same explicitly selected inference checkpoint")
    checkpoint_identity = file_provenance(checkpoint)
    jobs = []
    for mode in ("ppm", "window"):
        directory = tmp_path / mode
        (directory / "results").mkdir(parents=True)
        profile = f"metadata_{mode}"
        _overrides, text = compose_job("baseline", profile, dataset, str(checkpoint), directory)
        (directory / "config.yaml").write_text(text)
        digest = hashlib.sha256(text.encode()).hexdigest()
        jobs.append(
            {
                "variant": "baseline",
                "profile": profile,
                "dataset": "species",
                "destination": str(directory),
                "config_sha256": digest,
            }
        )
        (directory / "execution.json").write_text(
            json.dumps(
                {"returncode": 0, "checkpoint": checkpoint_identity, "dataset": dataset, "config_sha256": digest}
            )
        )
        rows = []
        for index, (sequence, mod, site) in enumerate(zip(sequences, mods, sites, strict=True)):
            truth = [alphabet.cls_idx, *alphabet.encode(sequence, mod, site), alphabet.eos_idx]
            rows.append(
                {
                    "spec_idx": 10 + index,
                    "beam_rank": 0,
                    "truth": str([*truth, alphabet.padding_idx]),
                    "peptide_prediction": str(truth if index != 2 else []),
                    "score": -0.2 if index == 1 else 0.9,
                }
            )
        if mode == "window":
            rows.reverse()
        with (directory / "results/species_predictions.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"jobs": jobs, "datasets": [dataset], "checkpoints": {"baseline": checkpoint_identity}})
    )
    return manifest


def test_native_curves_admit_ties_negatives_and_exclude_empty_predictions(pair):
    curves = native_curves(pair)
    ppm = [row for row in curves if row["mode"] == "ppm"]
    window = [row for row in curves if row["mode"] == "window"]
    assert [row["n_retained"] for row in ppm] == [0, 2, 3, 4]
    assert [row["threshold"] for row in ppm[1:]] == [0.8, 0.2, -0.3]
    assert np.isnan(ppm[0]["precision"])
    assert ppm[1]["precision"] == 0.5
    assert window[-1]["precision"] == 1
    assert window[-1]["coverage"] == 0.75
    assert window[-1]["recall"] == 0.75


def test_operating_points_include_negative_correct_predictions(pair):
    points = operating_points(pair)
    assert [row["n_correct"] for row in points] == [1, 2, 2, 3]
    assert [row["n_retained"] for row in points] == [3, 2, 4, 3]
    assert points[0]["precision"] == pytest.approx(1 / 3)
    assert points[0]["recall"] == 0.25
    assert points[2]["recall"] == 0.5


def test_bootstrap_uses_shared_full_backbone_multiplicities_and_spectrum_weights(pair):
    rows, draws = paired_differences(pair, replicates=2000, seed=42)
    weights = np.random.default_rng(42).multinomial(3, np.full(3, 1 / 3), size=2000)
    spectrum_weights = weights[:, [0, 0, 1, 2]]
    denominators = spectrum_weights.sum(axis=1)
    for point_index, threshold in enumerate((0, -np.inf)):
        for mode_index in range(2):
            retained = pair.emitted[:, mode_index] & (pair.scores[:, mode_index] >= threshold)
            correct = retained & pair.correct[:, mode_index]
            np.testing.assert_allclose(
                draws[:, point_index, mode_index, 1], (spectrum_weights @ correct) / denominators
            )
            np.testing.assert_allclose(
                draws[:, point_index, mode_index, 2], (spectrum_weights @ retained) / denominators
            )
    recall = next(row for row in rows if row["operating_point"] == "all_emitted" and row["metric"] == "recall")
    assert recall["delta_pp"] == 25
    assert recall["n_backbones"] == 3
    expected = np.quantile((draws[:, 1, 1, 1] - draws[:, 1, 0, 1]) * 100, [0.025, 0.975])
    assert [recall["lower_pp"], recall["upper_pp"]] == pytest.approx(expected)


def test_undefined_precision_replicates_are_counted_and_invalidate_interval(pair):
    rows, draws = paired_differences(pair, replicates=2000, seed=42)
    precision = next(row for row in rows if row["operating_point"] == "score_ge_zero" and row["metric"] == "precision")
    undefined = ~np.isfinite(draws[:, 0, :, 0]).all(axis=1)
    assert undefined.any()
    assert precision["undefined_replicates"] == int(undefined.sum())
    assert precision["status"] == "undefined_precision_replicates"
    assert np.isnan(precision["lower_pp"])
    assert draws.shape[0] == 2000


def test_hdf_pairing_uses_authoritative_unmodified_backbones_and_ungated_correctness(paired_manifest):
    pairs, audit = load_pairs(paired_manifest)
    pair = pairs[0]
    assert pair.spectrum_ids.tolist() == [10, 11, 12]
    assert pair.backbones.tolist() == ["PEPTLDE", "RNKELNNGRL", "MASS"]
    assert pair.correct.tolist() == [[True, True], [True, True], [False, False]]
    assert pair.emitted.tolist() == [[True, True], [True, True], [False, False]]
    assert pair.metadata["modes"]["ppm"]["correct_negative_score"] == 1
    assert audit["constructor"].endswith("Alphabet()")


def test_truth_validation_rejects_source_modification_disagreement():
    alphabet = Alphabet()
    true_tokens = [alphabet.cls_idx, *alphabet.encode("MASS", "Oxidation@M", "1"), alphabet.eos_idx]
    wrong_tokens = [alphabet.cls_idx, *alphabet.encode("MASS", "", ""), alphabet.eos_idx]
    rows = [{"spec_idx": 7, "truth": str(wrong_tokens), "peptide_prediction": str(true_tokens), "score": -0.1}]
    with pytest.raises(ValueError, match="encoded source reference"):
        score_rows(rows, alphabet, {7: tuple(true_tokens)})


@pytest.mark.parametrize("change", ["source", "configuration", "missing_mode", "different_setting", "missing_spectrum"])
def test_pairing_fails_on_changed_inputs_or_unpaired_settings(paired_manifest, change):
    record = json.loads(paired_manifest.read_text())
    job = record["jobs"][0]
    directory = paired_manifest.parent / "ppm"
    if change == "source":
        record["datasets"][0]["files"][0]["mtime_ns"] += 1
    elif change == "configuration":
        (directory / "config.yaml").write_text("changed: true\n")
    elif change == "missing_mode":
        record["jobs"].pop()
    elif change == "different_setting":
        config = OmegaConf.load(directory / "config.yaml")
        config.model.n_beams = 5
        text = OmegaConf.to_yaml(config, resolve=True)
        (directory / "config.yaml").write_text(text)
        digest = hashlib.sha256(text.encode()).hexdigest()
        job["config_sha256"] = digest
        execution = json.loads((directory / "execution.json").read_text())
        execution["config_sha256"] = digest
        (directory / "execution.json").write_text(json.dumps(execution))
    else:
        path = directory / "results/species_predictions.csv"
        path.write_text("\n".join(path.read_text().splitlines()[:-1]) + "\n")
    paired_manifest.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        load_pairs(paired_manifest)


def test_analysis_artifacts_retain_auditable_undefined_replicates(paired_manifest, tmp_path):
    output = tmp_path / "analysis"
    path = analyze(paired_manifest, output)
    report = json.loads(path.read_text())
    assert report["bootstrap"]["replicates"] == 2000
    assert report["datasets"][0]["exact_source_truth_pairing"] is True
    with (output / "operating_points.csv").open(newline="") as handle:
        points = list(csv.DictReader(handle))
    assert float(points[2]["recall"]) == pytest.approx(2 / 3)
    draws = np.load(output / "paired_replicates.npz")["species"]
    assert np.isnan(draws[:, 0, :, 0]).any()
    with pytest.raises(FileExistsError):
        analyze(paired_manifest, output)
    assert json.loads(path.read_text()) == report


def test_cli_accepts_documented_command_tokens(paired_manifest, tmp_path):
    context = get_command(app).make_context(
        "isolation_window.run", ["--manifest", str(paired_manifest), "--output", str(tmp_path / "analysis")]
    )
    assert context.params["manifest"] == str(paired_manifest)
    assert context.params["output"] == str(tmp_path / "analysis")


@pytest.mark.parametrize("failure", [None, "hash", "species", "coverage", "verified", "retention_time"])
def test_acquisition_evidence_is_bound_to_exact_inference_sources(paired_manifest, tmp_path, failure):
    record = json.loads(paired_manifest.read_text())
    source = record["datasets"][0]["files"][0]["path"]
    with open(source, "rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    audit = {
        "acquisition_verified": True,
        "join": {"coverage": 1.0},
        "species": {
            "species": {
                "window_hdf": {"path": source, "sha256": digest},
                "mirror_comparison": {"original_columns_and_spectral_arrays_exact": True},
                "raw_acquisition": {"all_window_values_exact": True, "all_retention_times_exact": True},
            }
        },
    }
    if failure == "hash":
        audit["species"]["species"]["window_hdf"]["sha256"] = "incorrect"
    elif failure == "species":
        audit["species"]["unrelated"] = audit["species"].pop("species")
    elif failure == "coverage":
        audit["join"]["coverage"] = 0.9
    elif failure == "verified":
        audit["acquisition_verified"] = False
    elif failure == "retention_time":
        audit["species"]["species"]["raw_acquisition"]["all_retention_times_exact"] = False
    path = tmp_path / "acquisition.json"
    path.write_text(json.dumps(audit))
    if failure is None:
        result = _verified_acquisition(path, record["datasets"])
        assert result["verified_against_inference_inputs"] is True
        assert result["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    else:
        with pytest.raises(ValueError):
            _verified_acquisition(path, record["datasets"])
