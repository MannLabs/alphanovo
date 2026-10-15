"""Native-score endpoints preserve source labels, pairing and bootstrap weights."""

import csv
import hashlib
import json

import h5py
import numpy as np
import pytest

from experiments.ablations.inference.run import compose_job, file_provenance
from experiments.ablations.isolation_window.analysis import (
    PairedDataset,
    load_pairs,
    native_curves,
    paired_differences,
)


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
def paired_manifest(tmp_path, alphabet):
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
