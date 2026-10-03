"""Check scientific panel routing and the final-evaluation callback."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.ablations.figures import run


@pytest.fixture
def study(tmp_path):
    models = {
        variant: {
            "validation_manifest": str(tmp_path / variant / "validation.json"),
            "test_manifest": str(tmp_path / variant / "test.json"),
        }
        for variant in run.variant_names()
    }
    value = {
        "models": models,
        "validation_dataset": "Monodelphis_domestica",
        "test_datasets": ["Phaeodactylum_tricornutum", "Chromera_Velia", "Oryzias_latipes", "N_crassa"],
        "bootstrap": {"replicates": 2000, "seed": 42},
    }
    path = tmp_path / "study.json"
    path.write_text(json.dumps(value))
    return path, value


def test_training_and_inference_use_explicit_comparison_profiles(study):
    _path, value = study
    groups = run.panel_groups(value)
    training = next(group for group in groups if group[0] == "training" and group[1].startswith("Validation"))
    assert training[2] == ["Monodelphis_domestica"]
    assert set(training[3]) == set(run.variant_names())
    assert all(selection.profile == "holdouts" for selection in training[3].values())
    directions = next(group for group in groups if group[0] == "inference/directions")
    assert directions[4] == "pooled"
    assert directions[3]["pooled"].profile == "direction_pooled"
    assert all(selection.variant == "baseline" for selection in directions[3].values())
    search = next(group for group in groups if group[0] == "inference/beam_search" and group[1].startswith("Test"))
    assert search[3]["baseline"].manifest == Path(value["models"]["baseline"]["test_manifest"])
    assert search[3]["no_beam_search"].manifest == Path(value["models"]["baseline"]["validation_manifest"])
    assert search[3]["no_beam_search"].profile == "no_beam_search"


def test_callback_waits_for_all_evaluations_and_requires_complete_results(study, tmp_path, monkeypatch):
    path, _value = study
    calls = []

    def execute(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout="999999\n", returncode=0)

    monkeypatch.setattr(run.subprocess, "run", execute)
    output = tmp_path / "final"
    run.submit_refresh(path, output, ["12345", "23456_0"], allow_partial=False)
    command = calls[0]
    assert "--dependency=afterok:12345:23456_0" in command
    assert "--partition=small" in command
    assert "--qos=cpu" in command
    assert not any(argument.startswith("--gres") for argument in command)
    assert "--allow-partial" not in command
    assert command[command.index("--study-sha256") + 1] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert calls[-1] == ["scontrol", "release", "999999"]
    assert json.loads((tmp_path / "final-trigger.json").read_text())["afterok"] == ["12345", "23456_0"]


def test_changed_scientific_specification_cannot_execute_queued_callback(study, tmp_path):
    path, _value = study
    with pytest.raises(ValueError, match="specification changed"):
        run.refresh(path, tmp_path / "output", "different-digest", allow_partial=False)
    assert not (tmp_path / "output").exists()


def test_existing_manifest_cannot_hide_missing_declared_panel_datasets(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"jobs": [{"variant": "baseline", "profile": "holdouts", "dataset": "first"}]}))
    selected = run.InferenceSelection(path, variant="baseline", profile="holdouts")
    with pytest.raises(ValueError, match="declared panel"):
        run.selection_ready(selected, ["first", "missing"])


def test_caption_states_resampling_settings_and_reports_pending_comparisons(tmp_path, monkeypatch):
    pending = [{"family": "training", "panel": "Validation", "variants": ["rope_off_pseudo_none"]}]
    report = {
        "complete": False,
        "pending": pending,
        "bootstrap": {"replicates": 2000, "seed": 42},
        "rows": [{"family": "training", "variant": "baseline"}],
    }
    source = tmp_path / "analysis.json"
    source.write_text(json.dumps(report))
    rendered = []
    monkeypatch.setattr(run, "render_panels", lambda records, output_root, **kwargs: rendered.extend(records))
    output = tmp_path / "panels"
    run.render_analysis(source, output)
    caption = (output / "caption.md").read_text()
    assert "2,000" in caption
    assert "RNG seed 42" in caption
    assert "training-seed variation is not estimated" in caption
    assert json.loads((output / "coverage.json").read_text()) == {"complete": False, "pending": pending}
    assert rendered == report["rows"]
