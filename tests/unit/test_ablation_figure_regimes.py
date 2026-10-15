"""Regime pooling preserves paired spectra, global clusters and existing estimates."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from experiments.ablations.figures import regimes, run, separate_scale
from experiments.ablations.figures.data import PanelData


@pytest.fixture
def study(tmp_path):
    models = {
        variant: {
            "validation_manifest": str(tmp_path / variant / "validation.json"),
            "test_manifest": str(tmp_path / variant / "test.json"),
        }
        for variant in run.variant_names()
    }
    baseline = Path(models["baseline"]["test_manifest"])
    baseline.parent.mkdir()
    baseline.write_text(
        json.dumps({"datasets": [{"name": name, "regime": regime} for name, regime in regimes.TEST_REGIMES.items()]})
    )
    return {
        "models": models,
        "validation_dataset": "Monodelphis_domestica",
        "test_datasets": list(regimes.TEST_REGIMES),
        "bootstrap": {"replicates": 2000, "seed": 42},
    }


@pytest.fixture
def report(study):
    return {
        "bootstrap": deepcopy(study["bootstrap"]),
        "complete": True,
        "pending": [],
        "rows": [
            {
                "family": "training",
                "panel": "Validation: Monodelphis domestica",
                "variant": "rope_off",
                "delta_pp": -1.2,
            },
            {"family": "training", "panel": "Test: Chromera Velia", "variant": "rope_off", "delta_pp": 100.0},
        ],
        "sources": [{"panel": "Validation: Monodelphis domestica", "source_settings": {"original": ["retained"]}}],
    }


@pytest.fixture
def paired_inputs(monkeypatch):
    calls = []
    ready_variants = set(run.variant_names())

    def ready(selection, datasets):
        assert datasets == list(regimes.NONTRYPTIC)
        return selection.variant in ready_variants

    def load(selections, *, name, datasets, reference):
        calls.append((selections, name, datasets, reference))
        variants = tuple(selections)
        baseline = np.asarray([False, True, True, True, True])
        correctness = np.column_stack([baseline if alias == reference else ~baseline for alias in variants])
        metadata = {
            dataset: {
                alias: {
                    "training_seed": 3407,
                    "manifest_checkpoint": {
                        "path": f"/checkpoints/{selections[alias].variant}.ckpt",
                        "exists": True,
                        "size_bytes": 100,
                        "mtime_ns": 123,
                    },
                }
                for alias in variants
            }
            for dataset in regimes.NONTRYPTIC
        }
        return PanelData(
            name,
            variants,
            ((regimes.NONTRYPTIC[0], 1), *((regimes.NONTRYPTIC[1], i) for i in range(1, 5))),
            np.asarray(["PEPTLDE", "MASS", "MASS", "ALANLNE", "PEPTLDE"]),
            correctness,
            metadata,
            reference,
        )

    monkeypatch.setattr(regimes, "selection_ready", ready)
    monkeypatch.setattr(regimes, "load_aligned_panel", load)
    return calls, ready_variants


def test_pool_uses_real_paired_global_clusters_and_spectrum_weights(study, report, paired_inputs):
    original = deepcopy(report)
    result, draws = regimes.add_nontryptic(report, study, allow_partial=False)
    original_count = len(original["rows"])
    assert report == original
    assert result["rows"][:original_count] == original["rows"]
    assert result["sources"][: len(original["sources"])] == original["sources"]
    assert result["rows"][0] is not report["rows"][0]
    assert result["sources"][0]["source_settings"] is not report["sources"][0]["source_settings"]
    for row in result["rows"][original_count:]:
        assert row["panel"] == "Test: nontryptic"
        assert (row["n_spectra"], row["n_groups"]) == (5, 3)
        if row["status"] == "reference":
            assert (row["delta_pp"], row["lower_pp"], row["upper_pp"]) == (0, 0, 0)
        else:
            assert row["delta_pp"] == -60
            assert row["delta_pp"] != np.mean([100, -100])
            assert row["lower_pp"] < row["delta_pp"] < row["upper_pp"]
    assert set(draws) == {"training", "inference_directions", "inference_beam_search"}
    for samples in draws.values():
        assert samples.shape[0] == study["bootstrap"]["replicates"]
        assert np.all(samples[:, 0] == 0)
        assert np.all(samples[:, 1:] <= 0)
    for source in result["sources"][len(original["sources"]) :]:
        assert source["draw_size"] == 3
        assert source["resampling_unit"] == "unmodified_I_to_L_backbone"
        assert source["estimand"] == "spectrum_weighted_ablation_minus_baseline"
    assert result["complete"] is True


def test_routes_each_family_to_its_original_reference_and_profiles(study, report, paired_inputs):
    calls, _ready = paired_inputs
    regimes.add_nontryptic(report, study, allow_partial=False)
    training, directions, search = calls
    assert [call[3] for call in calls] == ["baseline", "pooled", "baseline"]
    assert all(call[1:3] == ("Test: nontryptic", list(regimes.NONTRYPTIC)) for call in calls)
    assert set(training[0]) == set(study["models"])
    assert all(selection.profile == "holdouts" for selection in training[0].values())
    assert {alias: selection.profile for alias, selection in directions[0].items()} == {
        "pooled": "direction_pooled",
        "direction_n_to_c": "direction_n_to_c",
        "direction_c_to_n": "direction_c_to_n",
    }
    assert all(selection.variant == "baseline" for selection in directions[0].values())
    assert search[0]["baseline"].manifest == Path(study["models"]["baseline"]["test_manifest"])
    assert search[0]["no_beam_search"].manifest == Path(study["models"]["baseline"]["validation_manifest"])
    assert search[0]["no_beam_search"].profile == "no_beam_search"


@pytest.mark.parametrize("alias", ["direction_n_to_c", "no_beam_search"])
def test_mixed_inference_checkpoints_cannot_produce_pooled_statistics(study, report, paired_inputs, monkeypatch, alias):
    original = deepcopy(report)
    load = regimes.load_aligned_panel

    def load_mixed_checkpoint(*args, **kwargs):
        panel = load(*args, **kwargs)
        for settings in panel.metadata.values():
            if alias in settings:
                settings[alias]["manifest_checkpoint"]["path"] = "/checkpoints/other.ckpt"
        return panel

    monkeypatch.setattr(regimes, "load_aligned_panel", load_mixed_checkpoint)
    with pytest.raises(ValueError, match="Inference checkpoint differs"):
        regimes.add_nontryptic(report, study, allow_partial=False)
    assert report == original


def test_missing_evaluation_is_explicit_in_preview_and_rejected_for_final(study, report, paired_inputs):
    calls, ready = paired_inputs
    ready.remove("rope_off_pseudo_none")
    original = deepcopy(report)
    with pytest.raises(RuntimeError, match="every evaluation"):
        regimes.add_nontryptic(report, study, allow_partial=False)
    assert not calls
    result, _draws = regimes.add_nontryptic(report, study, allow_partial=True)
    assert report == original
    assert result["complete"] is False
    assert result["pending"] == [
        {"family": "training", "panel": "Test: nontryptic", "variants": ["rope_off_pseudo_none"]}
    ]
    assert not any(row["variant"] == "rope_off_pseudo_none" for row in result["rows"])


def test_incomplete_source_report_cannot_be_presented_as_final(study, report, paired_inputs):
    report["complete"] = False
    report["pending"] = [{"family": "training", "panel": "Validation", "variants": ["rope_off_pseudo_none"]}]
    original = deepcopy(report)
    with pytest.raises(RuntimeError, match="complete source analysis"):
        regimes.add_nontryptic(report, study, allow_partial=False)
    assert report == original


def test_missing_reference_cannot_produce_a_partial_pooled_estimate(study, report, paired_inputs):
    calls, ready = paired_inputs
    ready.remove("baseline")
    original = deepcopy(report)
    with pytest.raises(RuntimeError, match="completed reference"):
        regimes.add_nontryptic(report, study, allow_partial=True)
    assert not calls
    assert report == original


@pytest.mark.parametrize("failure", ["regime", "species", "replicates", "seed", "already_pooled"])
def test_rejects_changed_cohorts_or_bootstrap_policy(study, report, paired_inputs, failure):
    calls, _ready = paired_inputs
    if failure == "regime":
        path = Path(study["models"]["baseline"]["test_manifest"])
        record = json.loads(path.read_text())
        record["datasets"][1]["regime"] = "tryptic"
        path.write_text(json.dumps(record))
        message = "regimes differ"
    elif failure == "species":
        study["test_datasets"].pop()
        message = "four established test species"
    elif failure == "already_pooled":
        report["rows"].append({"panel": "Test: nontryptic"})
        message = "existing nontryptic pool"
    else:
        report["bootstrap"][failure] += 1
        message = "bootstrap settings"
    original = deepcopy(report)
    with pytest.raises(ValueError, match=message):
        regimes.add_nontryptic(report, study, allow_partial=True)
    assert not calls
    assert report == original


def test_species_renderer_selects_individual_cohorts_without_changing_statistics(report, monkeypatch, tmp_path):
    original = deepcopy(report)
    calls = []

    def render(statistics, destination, **kwargs):
        calls.append((statistics, destination, kwargs))
        destination.mkdir()
        (destination / "caption.md").write_text("Completed relative estimates.\n")

    monkeypatch.setattr(regimes, "render_combined", render)
    regimes.render_views(report, tmp_path)
    assert calls == [
        (
            report,
            tmp_path / "by_species",
            {
                "cohorts": regimes.SPECIES_COHORTS,
                "column_groups": regimes.SPECIES_GROUPS,
            },
        )
    ]
    assert report == original
    assert not (tmp_path / "by_regime").exists()
    assert "Each species retains its own estimate and interval" in (tmp_path / "by_species" / "caption.md").read_text()


def test_massive_species_renderer_preserves_supplied_intervals(report, monkeypatch, tmp_path):
    analysis = tmp_path / "analysis.json"
    analysis.write_text(json.dumps(report))
    calls = []

    def render(statistics, destination, **kwargs):
        calls.append((statistics, destination, kwargs))

    monkeypatch.setattr(separate_scale, "render_separate_scale", render)
    output = tmp_path / "exports"
    separate_scale.render(analysis, output)
    assert calls == [
        (
            report,
            output / "by_species",
            {
                "cohorts": regimes.SPECIES_COHORTS,
                "column_groups": regimes.SPECIES_GROUPS,
            },
        )
    ]
