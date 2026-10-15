"""Check scientific panel routing and the final-evaluation callback."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import call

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


def test_massive_training_row_selects_baseline_prediction_identity(study):
    path, value = study
    value["models"]["massive_deleaked"] = {
        **value["models"]["baseline"],
        "prediction_variant": "baseline",
    }
    path.write_text(json.dumps(value))
    loaded = run.read_study(path)
    training = [group for group in run.panel_groups(loaded) if group[0] == "training"]
    for _, _, _, selections, reference in training:
        assert reference == "baseline"
        assert selections["massive_deleaked"].variant == "baseline"
        assert selections["massive_deleaked"].profile == "holdouts"
        assert selections["massive_deleaked"].manifest == selections["baseline"].manifest


@pytest.mark.parametrize("problem", ["unknown_model", "missing_standard", "unknown_prediction"])
def test_study_rejects_unsupported_training_comparisons(study, problem):
    path, value = study
    if problem == "unknown_model":
        value["models"]["unknown"] = value["models"]["baseline"]
    elif problem == "missing_standard":
        del value["models"]["rope_off"]
    else:
        value["models"]["baseline"]["prediction_variant"] = "unknown"
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        run.read_study(path)


def test_submitit_callback_preserves_dependencies_and_invokes_the_selected_study(study, tmp_path, monkeypatch):
    path, _value = study
    output = tmp_path / "final"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    config_dir = Path(__file__).resolve().parents[2] / "experiments/ablations"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        config = compose(
            config_name="launch",
            overrides=[
                "task=figure_refresh",
                "hydra/launcher=ablation_dais_cpu_small",
                f"task.study={path}",
                f"task.output_root={output}",
                f"task.study_sha256={digest}",
                "+hydra.launcher.additional_parameters.dependency=afterok:12345:23456_0",
            ],
            return_hydra_config=True,
        )
    launcher = config.hydra.launcher
    assert launcher._target_ == "hydra_plugins.hydra_submitit_launcher.submitit_launcher.SlurmLauncher"
    assert launcher.partition == "small"
    assert launcher.qos == "cpu"
    assert launcher.tasks_per_node == 1
    assert launcher.get("gpus_per_node") in (None, 0)
    assert launcher.array_parallelism == 1
    assert launcher.additional_parameters.dependency == "afterok:12345:23456_0"
    calls = []

    def analyze(selected_study, destination, *, allow_partial):
        calls.append((selected_study, destination, allow_partial))
        return destination / "analysis.json"

    monkeypatch.setattr(run, "analyze_study", analyze)
    monkeypatch.setattr(run, "render_analysis", lambda analysis, destination: calls.append((analysis, destination)))
    call(config.task)

    assert calls == [
        (path, output / "statistics", False),
        (output / "statistics/analysis.json", output / "panels"),
    ]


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


def test_common_baseline_routes_to_twenty_beam_direction_evaluations(study):
    path, value = study
    comparison = {
        "total_beams": 20,
        "validation_manifest": str(path.parent / "directions-validation.json"),
        "test_manifest": str(path.parent / "directions-test.json"),
    }
    value["direction_comparison"] = comparison
    path.write_text(json.dumps(value))
    loaded = run.read_study(path)
    for family, panel, _, selections, _ in run.panel_groups(loaded):
        if family != "inference/directions":
            continue
        split = "validation" if panel.startswith("Validation") else "test"
        assert selections["pooled"].manifest == Path(value["models"]["baseline"][f"{split}_manifest"])
        assert selections["pooled"].profile == "holdouts"
        for alias in ("direction_n_to_c", "direction_c_to_n"):
            assert selections[alias].manifest == Path(comparison[f"{split}_manifest"])
            assert selections[alias].profile == f"{alias}_20"
    assert run.study_labels(loaded)["pooled"] == "Pooled baseline (10 + 10 beams)"
    assert run.study_labels(loaded)["direction_n_to_c"] == "N-to-C only (20 beams)"


@pytest.mark.parametrize("problem", ["old_budget", "relative_path"])
def test_common_baseline_requires_explicit_new_direction_sources(study, problem):
    path, value = study
    value["direction_comparison"] = {
        "total_beams": 10 if problem == "old_budget" else 20,
        "validation_manifest": "relative.json" if problem == "relative_path" else str(path),
        "test_manifest": str(path),
    }
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        run.read_study(path)


@pytest.mark.parametrize("problem", ["old_beams", "wrong_direction", "none"])
def test_common_direction_budget_checks_actual_completed_job_settings(problem):
    settings = {
        "pooled": {"total_beams": 20, "decoder_directions": ["n_to_c", "c_to_n"]},
        "direction_n_to_c": {"total_beams": 20, "decoder_directions": ["n_to_c"]},
        "direction_c_to_n": {"total_beams": 20, "decoder_directions": ["c_to_n"]},
    }
    if problem == "old_beams":
        settings["direction_n_to_c"]["total_beams"] = 10
    elif problem == "wrong_direction":
        settings["direction_n_to_c"]["decoder_directions"] = ["c_to_n"]
    panel = SimpleNamespace(metadata={"species": settings})
    study = {"direction_comparison": {"total_beams": 20}}
    if problem == "none":
        run.validate_direction_budget(panel, "inference/directions", study)
    else:
        with pytest.raises(ValueError, match="Direction beam budget"):
            run.validate_direction_budget(panel, "inference/directions", study)


@pytest.fixture
def inference_panel():
    checkpoint = {"path": "/checkpoints/baseline.ckpt", "exists": True, "size_bytes": 100, "mtime_ns": 123}
    settings = {
        alias: {"manifest_checkpoint": dict(checkpoint)} for alias in ("pooled", "direction_n_to_c", "direction_c_to_n")
    }
    return SimpleNamespace(metadata={"species": settings}, reference="pooled")


@pytest.mark.parametrize("family", ["inference/directions", "inference/beam_search"])
@pytest.mark.parametrize("changed_field", ["path", "size_bytes", "mtime_ns"])
def test_inference_comparisons_reject_different_checkpoint_identities(inference_panel, family, changed_field):
    checkpoint = inference_panel.metadata["species"]["direction_n_to_c"]["manifest_checkpoint"]
    checkpoint[changed_field] = "/checkpoints/other.ckpt" if changed_field == "path" else checkpoint[changed_field] + 1
    with pytest.raises(ValueError, match="Inference checkpoint differs"):
        run.validate_inference_checkpoints(inference_panel, family)


@pytest.mark.parametrize("family", ["inference/directions", "inference/beam_search"])
def test_inference_comparisons_accept_the_same_completed_checkpoint(inference_panel, family):
    assert run.validate_inference_checkpoints(inference_panel, family) is None


def test_training_comparisons_can_use_different_checkpoints(inference_panel):
    inference_panel.metadata["species"]["direction_n_to_c"]["manifest_checkpoint"]["path"] = "/checkpoints/other.ckpt"
    assert run.validate_inference_checkpoints(inference_panel, "training") is None


def test_analysis_rejects_changed_inference_checkpoint_before_bootstrapping(
    study, tmp_path, monkeypatch, inference_panel
):
    path, value = study
    selections = {
        alias: run.InferenceSelection(Path(value["models"]["baseline"]["validation_manifest"]), "baseline")
        for alias in inference_panel.metadata["species"]
    }
    inference_panel.metadata["species"]["direction_n_to_c"]["manifest_checkpoint"]["path"] = "/checkpoints/other.ckpt"
    monkeypatch.setattr(
        run,
        "panel_groups",
        lambda study: [("inference/directions", "Validation", ["species"], selections, "pooled")],
    )
    monkeypatch.setattr(run, "selection_ready", lambda selection, datasets: True)
    monkeypatch.setattr(run, "load_aligned_panel", lambda *args, **kwargs: inference_panel)
    monkeypatch.setattr(run, "paired_bootstrap", lambda *args, **kwargs: pytest.fail("Wrong checkpoint was measured"))
    output = tmp_path / "analysis"
    with pytest.raises(ValueError, match="Inference checkpoint differs"):
        run.analyze_study(path, output, allow_partial=False)
    assert not (output / "analysis.json").exists()
