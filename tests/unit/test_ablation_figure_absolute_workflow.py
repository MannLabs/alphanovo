"""Absolute figure workflows retain frozen sources, full draws, and real baselines."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from experiments.ablations.figures import absolute, regimes, run
from experiments.ablations.figures.bootstrap import paired_bootstrap
from experiments.ablations.figures.data import PanelData


@pytest.fixture
def study_spec(tmp_path):
    models = {}
    for variant in run.variant_names():
        models[variant] = {}
        for split, datasets in (
            ("validation", ["Monodelphis_domestica"]),
            ("test", list(regimes.TEST_REGIMES)),
        ):
            path = tmp_path / "sources" / variant / f"{split}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            profiles = ["holdouts"]
            if variant == "baseline":
                profiles.extend(["direction_pooled", "direction_n_to_c", "direction_c_to_n"])
                if split == "validation":
                    profiles.append("no_beam_search")
            jobs = []
            for profile in profiles:
                selected = [*datasets, *regimes.TEST_REGIMES] if profile == "no_beam_search" else datasets
                for dataset in selected:
                    destination = path.parent / split / dataset / profile
                    destination.mkdir(parents=True)
                    (destination / "execution.json").write_text("{}")
                    jobs.append(
                        {"variant": variant, "profile": profile, "dataset": dataset, "destination": str(destination)}
                    )
            path.write_text(
                json.dumps(
                    {
                        "jobs": jobs,
                        "datasets": [{"name": name, "regime": regime} for name, regime in regimes.TEST_REGIMES.items()],
                    }
                )
            )
            models[variant][f"{split}_manifest"] = str(path)
    study = {
        "models": models,
        "validation_dataset": "Monodelphis_domestica",
        "test_datasets": list(regimes.TEST_REGIMES),
        "bootstrap": {"replicates": 2000, "seed": 42},
    }
    path = tmp_path / "study.json"
    path.write_text(json.dumps(study))
    return path, study, hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def aligned_inputs(monkeypatch):
    calls, panels = [], []
    population = {
        dataset: [("ALANLNE", False), ("MASS", True)] for dataset in ("Monodelphis_domestica", *regimes.TEST_REGIMES)
    }
    population["Chromera_Velia"] = [("PEPTLDE", False)]
    population["Oryzias_latipes"] = [("MASS", True), ("MASS", True), ("ALANLNE", True), ("PEPTLDE", True)]

    def load(selections, *, name, datasets, reference):
        calls.append((selections, name, datasets, reference))
        variants = (reference, *(alias for alias in selections if alias != reference))
        identities, backbones, successes, metadata = [], [], [], {}
        for dataset in datasets:
            records = population[dataset]
            for index, (backbone, correct) in enumerate(records):
                identities.append((dataset, index))
                backbones.append(backbone)
                successes.append([correct if alias == reference else not correct for alias in variants])
            metadata[dataset] = {
                alias: {
                    "training_seed": 3407,
                    "profile": selection.profile,
                    "manifest": str(selection.manifest),
                    "manifest_checkpoint": {
                        "path": f"/checkpoints/{selection.variant}.ckpt",
                        "exists": True,
                        "size_bytes": 100,
                        "mtime_ns": 123,
                    },
                }
                for alias, selection in selections.items()
            }
        panel = PanelData(
            name, variants, tuple(identities), np.asarray(backbones), np.asarray(successes), metadata, reference
        )
        panels.append(panel)
        return panel

    monkeypatch.setattr(absolute, "load_aligned_panel", load)
    return calls, panels


@pytest.fixture
def renderer(monkeypatch):
    calls = []

    def render(report, output_root, **kwargs):
        calls.append((report, output_root, kwargs))

    monkeypatch.setattr(absolute, "render_combined", render)
    return calls


def remove_execution(study, variant, split, dataset, profile="holdouts"):
    manifest = json.loads(Path(study["models"][variant][f"{split}_manifest"]).read_text())
    job = next(job for job in manifest["jobs"] if job["dataset"] == dataset and job["profile"] == profile)
    (Path(job["destination"]) / "execution.json").unlink()


def test_cli_writes_absolute_statistics_and_dispatches_only_species(study_spec, aligned_inputs, renderer, tmp_path):
    path, _study, digest = study_spec
    output = tmp_path / "absolute"
    result = CliRunner().invoke(
        absolute.app, ["--study", str(path), "--study-sha256", digest, "--output-root", str(output)]
    )
    assert result.exit_code == 0, result.exception
    report = json.loads((output / "statistics" / "analysis.json").read_text())
    assert report["study_sha256"] == digest
    assert report["study"] == str(path)
    assert report["measure"] == "spectrum_weighted_absolute_peptide_recall"
    assert report["complete"] is True
    assert report["pending"] == []
    assert report["bootstrap"] == {"replicates": 2000, "seed": 42}
    assert report["training_seed_uncertainty"] == "not_estimated_one_seed_per_checkpoint"
    assert len(report["sources"]) == len(aligned_inputs[0]) == 21
    assert all("delta_pp" not in row and "recall_percent" in row for row in report["rows"])
    with (output / "statistics" / "intervals.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(report["rows"])
    assert [(call[1].name, call[2]) for call in renderer] == [
        ("by_species", {"cohorts": regimes.SPECIES_COHORTS, "column_groups": regimes.SPECIES_GROUPS, "absolute": True}),
    ]
    assert all(json.dumps(call[0]) == json.dumps(report) for call in renderer)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


def test_nontryptic_pool_keeps_profile_sources_and_real_full_cluster_draws(study_spec, aligned_inputs, tmp_path):
    path, study, digest = study_spec
    output = tmp_path / "absolute"
    report = absolute.analyze_absolute(path, output, study_sha256=digest, allow_partial=False)
    calls, panels = aligned_inputs
    assert [call[2] for call in calls[-3:]] == [list(regimes.NONTRYPTIC)] * 3
    assert [call[3] for call in calls[-3:]] == ["baseline", "pooled", "baseline"]
    directions = calls[-2][0]
    assert {alias: selection.profile for alias, selection in directions.items()} == {
        "pooled": "direction_pooled",
        "direction_n_to_c": "direction_n_to_c",
        "direction_c_to_n": "direction_c_to_n",
    }
    search = calls[-1][0]
    assert search["baseline"].manifest == Path(study["models"]["baseline"]["test_manifest"])
    assert search["no_beam_search"].manifest == Path(study["models"]["baseline"]["validation_manifest"])
    assert search["no_beam_search"].profile == "no_beam_search"
    weights = np.random.default_rng(42).multinomial(3, np.full(3, 1 / 3), size=2000)
    expected = (weights @ np.asarray([1, 2, 1])) / (weights @ np.asarray([1, 2, 2])) * 100
    with np.load(output / "statistics" / "paired_replicates.npz") as draws:
        assert len(draws.files) == 21
        for source in report["sources"][-3:]:
            assert source["draw_size"] == 3
            assert source["estimand"] == report["measure"]
            assert set(source["source_settings"]) == set(regimes.NONTRYPTIC)
            samples = draws[source["replicates_key"]]
            assert samples.shape == (2000, len(source["variants"]))
            assert source["variants"][0] == source["reference"]
            np.testing.assert_array_equal(samples[:, 0], expected)
    pool = [row for row in report["rows"] if row["panel"] == "Test: nontryptic" and row["family"] == "training"]
    baseline, removed = pool[:2]
    assert baseline["recall_percent"] == 80
    assert removed["recall_percent"] == 20
    assert baseline["recall_percent"] != np.mean([0, 100])
    assert (baseline["n_spectra"], baseline["n_groups"]) == (5, 3)
    assert baseline["is_reference"]
    assert baseline["status"] == "estimable"
    assert baseline["lower_percent"] < baseline["upper_percent"]
    assert baseline["lower_percent"] > 0
    assert removed["lower_percent"] >= 0
    relative = paired_bootstrap(panels[-3], replicates=2000, seed=42)
    assert removed["lower_percent"] != baseline["recall_percent"] + relative.rows[1]["lower_pp"]
    pooled = next(row for row in report["rows"] if row["panel"] == "Test: nontryptic" and row["variant"] == "pooled")
    assert pooled["is_reference"]
    assert pooled["status"] == "estimable"
    assert pooled["lower_percent"] < pooled["upper_percent"]


def test_missing_ablation_is_explicit_only_in_preview(study_spec, aligned_inputs, renderer, tmp_path):
    path, study, digest = study_spec
    remove_execution(study, "rope_off_pseudo_none", "validation", study["validation_dataset"])
    with pytest.raises(RuntimeError, match="every evaluation"):
        absolute.analyze_absolute(path, tmp_path / "final", study_sha256=digest, allow_partial=False)
    assert not (tmp_path / "final" / "statistics").exists()
    assert not aligned_inputs[0]
    result = CliRunner().invoke(
        absolute.app,
        ["--study", str(path), "--study-sha256", digest, "--output-root", str(tmp_path / "preview"), "--allow-partial"],
    )
    assert result.exit_code == 0, result.exception
    report = renderer[0][0]
    assert report["complete"] is False
    assert report["pending"] == [
        {
            "family": "training",
            "panel": "Validation: Monodelphis domestica",
            "variants": ["rope_off_pseudo_none"],
        }
    ]
    assert not any(
        row["variant"] == "rope_off_pseudo_none" and row["panel"] == "Validation: Monodelphis domestica"
        for row in report["rows"]
    )


def test_preview_can_compute_a_genuine_reference_without_ready_ablations(study_spec, aligned_inputs, tmp_path):
    path, study, digest = study_spec
    for variant in set(study["models"]) - {"baseline"}:
        remove_execution(study, variant, "validation", study["validation_dataset"])
    report = absolute.analyze_absolute(path, tmp_path / "preview", study_sha256=digest, allow_partial=True)
    rows = [row for row in report["rows"] if row["family"] == "training" and row["panel"].startswith("Validation:")]
    assert len(rows) == 1
    assert rows[0]["variant"] == "baseline"
    assert rows[0]["recall_percent"] == 50
    assert rows[0]["status"] == "estimable"
    assert rows[0]["lower_percent"] < rows[0]["upper_percent"]
    assert len(report["pending"][0]["variants"]) == 6


def test_preview_requires_its_population_reference(study_spec, aligned_inputs, tmp_path):
    path, study, digest = study_spec
    remove_execution(study, "baseline", "validation", study["validation_dataset"])
    with pytest.raises(RuntimeError, match="completed reference"):
        absolute.analyze_absolute(path, tmp_path / "preview", study_sha256=digest, allow_partial=True)
    assert not aligned_inputs[0]
    assert not (tmp_path / "preview" / "statistics").exists()


def test_changed_digest_is_rejected_before_any_output(study_spec, aligned_inputs, tmp_path):
    path, _study, digest = study_spec
    path.write_text(path.read_text() + "\n")
    output = tmp_path / "absolute"
    with pytest.raises(ValueError, match="specification changed"):
        absolute.analyze_absolute(path, output, study_sha256=digest, allow_partial=False)
    assert not output.exists()
    assert not aligned_inputs[0]


def test_study_change_during_analysis_never_writes_statistics(
    study_spec, aligned_inputs, renderer, tmp_path, monkeypatch
):
    path, _study, digest = study_spec
    original = absolute.load_aligned_panel

    def change_study(*args, **kwargs):
        panel = original(*args, **kwargs)
        path.write_text(path.read_text() + "\n")
        return panel

    monkeypatch.setattr(absolute, "load_aligned_panel", change_study)
    output = tmp_path / "absolute"
    with pytest.raises(ValueError, match="specification changed"):
        absolute.analyze_absolute(path, output, study_sha256=digest, allow_partial=False)
    assert not (output / "statistics").exists()
    assert not renderer


@pytest.mark.parametrize("failure", ["regime", "species", "validation", "existing", "shared_source"])
def test_invalid_sources_and_outputs_are_rejected_before_measurement(study_spec, aligned_inputs, tmp_path, failure):
    path, study, digest = study_spec
    output = tmp_path / "absolute"
    if failure == "regime":
        manifest = Path(study["models"]["baseline"]["test_manifest"])
        record = json.loads(manifest.read_text())
        record["datasets"][0]["regime"] = "nontryptic"
        manifest.write_text(json.dumps(record))
        error, message = ValueError, "regimes differ"
    elif failure in {"species", "validation"}:
        if failure == "species":
            study["test_datasets"].pop()
            message = "four established test species"
        else:
            study["validation_dataset"] = "another_validation"
            message = "Monodelphis validation"
        path.write_text(json.dumps(study))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        error = ValueError
    elif failure == "existing":
        output.mkdir()
        error, message = FileExistsError, "File exists"
    else:
        output = Path("/dais/fs/scratch/mleb/absolute-forbidden")
        error, message = ValueError, "read-only"
    with pytest.raises(error, match=message):
        absolute.analyze_absolute(path, output, study_sha256=digest, allow_partial=False)
    assert not aligned_inputs[0]


def test_source_alignment_failure_cannot_produce_statistics(study_spec, tmp_path, monkeypatch):
    path, _study, digest = study_spec

    def fail_alignment(*args, **kwargs):
        raise ValueError("Prediction spectrum identities differ.")

    monkeypatch.setattr(absolute, "load_aligned_panel", fail_alignment)
    output = tmp_path / "absolute"
    with pytest.raises(ValueError, match="identities differ"):
        absolute.analyze_absolute(path, output, study_sha256=digest, allow_partial=False)
    assert not (output / "statistics").exists()


@pytest.mark.parametrize("alias", ["direction_n_to_c", "no_beam_search"])
def test_mixed_inference_checkpoints_cannot_produce_absolute_statistics(
    study_spec, aligned_inputs, renderer, tmp_path, monkeypatch, alias
):
    path, _study, digest = study_spec
    original = absolute.load_aligned_panel

    def load_mixed_checkpoint(*args, **kwargs):
        panel = original(*args, **kwargs)
        for settings in panel.metadata.values():
            if alias in settings:
                settings[alias]["manifest_checkpoint"]["path"] = "/checkpoints/other.ckpt"
        return panel

    monkeypatch.setattr(absolute, "load_aligned_panel", load_mixed_checkpoint)
    output = tmp_path / "absolute"
    with pytest.raises(ValueError, match="Inference checkpoint differs"):
        absolute.analyze_absolute(path, output, study_sha256=digest, allow_partial=False)
    assert not (output / "statistics").exists()
    assert not renderer
