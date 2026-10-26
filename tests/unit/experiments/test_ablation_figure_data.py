"""Figure data preserves spectrum denominators and source peptide identities."""

import csv
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from omegaconf import OmegaConf
from pyarrow import ipc

from alphanovo.tokenizers import BatchConverter
from experiments.ablations.figures.beam_curve import select_sources, validate_sources
from experiments.ablations.figures.inference_results import (
    InferenceSelection,
    load_aligned_panel,
    validate_measurement_settings,
)
from experiments.ablations.figures.regimes import validate_regimes
from experiments.ablations.figures.study_inputs import panel_groups, read_study, validate_direction_budget
from experiments.ablations.inference.validation import training_variants
from experiments.ablations.prediction_inputs import load_inference_config


@pytest.fixture
def evaluation_factory(tmp_path, alphabet, hydra_config):
    source = tmp_path / "source/species"
    source.mkdir(parents=True)
    sequences = ["RNKELNNGRL", "QPEPTIDE", "PEPTIDE", "PEPTLDE", "ALANINE"]
    identifiers = [10, 11, 12, 13, 14]
    mods = ["Deamidated@N", "Deamidated@Q", "", "", ""]
    sites = ["6", "1", "", "", ""]
    arrow = source / "data-00000-of-00001.arrow"
    table = pa.table({"spec_idx": identifiers, "sequence": sequences, "mods": mods, "mod_sites": sites})
    with arrow.open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)
    metadata = source.parent / "dataset_info.json"
    metadata.write_text(json.dumps({"splits": {"species": {"num_examples": len(identifiers)}}}))
    dataset = {
        "name": "species",
        "regime": "tryptic",
        "path": str(source),
        "dataset_type": "streaming",
        "is_preprocessed": False,
        "files": [str(arrow), str(metadata)],
    }
    _sequences, targets = BatchConverter(alphabet, truncation_seq_length=None).process_batch(
        {"sequence": sequences, "mods": mods, "mod_sites": sites}
    )

    def build(variant="baseline", *, reverse=False, negative=False, output_name=None, n_peaks=None):
        destination = tmp_path / "outputs" / (output_name or variant) / "species"
        destination.mkdir(parents=True)
        checkpoint = destination.parent / "final.ckpt"
        config = hydra_config(
            "inference",
            overrides=[
                f"+ablations/training={variant}",
                "+ablations/inference=holdouts",
                f"inference.model.checkpoint={json.dumps(str(checkpoint))}",
                f"inference.peak_path={json.dumps(str(source))}",
                f"inference.output_path={json.dumps(str(destination / 'results'))}",
                "data.dataset_type=streaming",
                "loaders.is_preprocessed=false",
                f"logs.path={json.dumps(str(destination))}",
            ],
        )
        if n_peaks is not None:
            config.preprocessing.n_peaks = n_peaks
        OmegaConf.save(config, destination / "config.yaml", resolve=True)
        job = {
            "variant": variant,
            "profile": "holdouts",
            "dataset": "species",
            "destination": str(destination),
        }
        record = {"jobs": [job], "datasets": [dataset], "checkpoints": {variant: str(checkpoint)}}
        results = destination / "results"
        results.mkdir()
        rows = [
            {
                "spec_idx": identifier,
                "beam_rank": 0,
                "truth": str(tokens.tolist()),
                "peptide_prediction": str(tokens.tolist()),
                "score": -0.1 if negative and identifier == 14 else 0.8,
            }
            for identifier, tokens in zip(identifiers, targets, strict=True)
        ]
        if reverse:
            rows.reverse()
        with (results / "species_predictions.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        manifest = destination.parent / "manifest.json"
        manifest.write_text(json.dumps(record))
        return InferenceSelection(manifest, variant)

    return build


def test_panel_aligns_spectra_and_preserves_source_backbones(evaluation_factory, alphabet):
    baseline = evaluation_factory()
    removed = evaluation_factory("rope_off", reverse=True, negative=True)
    panel = load_aligned_panel({"baseline": baseline, "removed": removed}, name="test")
    assert panel.spectrum_ids == tuple(("species", identifier) for identifier in range(10, 15))
    assert len(np.unique(panel.backbone_ids)) == 4
    assert panel.correctness[:, 0].all()
    assert panel.correctness[:, 1].tolist() == [True, True, True, True, False]
    assert panel.backbone_ids[:2].tolist() == ["RNKELNNGRL", "QPEPTLDE"]
    assert alphabet.encode("RNKELNNGRL", "Deamidated@N", "6") == alphabet.encode("RNKELDNGRL", "", "")
    assert alphabet.encode("QPEPTIDE", "Deamidated@Q", "1") == alphabet.encode("EPEPTIDE", "", "")


def test_panel_reads_the_configured_outputs_and_checkpoint(evaluation_factory):
    selection = evaluation_factory()
    record = json.loads(selection.manifest.read_text())
    directory = Path(record["jobs"][0]["destination"])
    config = OmegaConf.load(directory / "config.yaml")
    results = directory.parent / "selected-results"
    (directory / "results").rename(results)
    config.inference.output_path = str(results)
    config.inference.model.checkpoint = str(directory / "selected.ckpt")
    config.ablation.name = "selected"
    config.inference_ablation.name = "selected"
    config.debug.enable = True
    config.inference.compute_metrics = False
    OmegaConf.save(config, directory / "config.yaml")
    panel = load_aligned_panel({"baseline": selection}, name="selected")
    assert panel.correctness.all()
    assert panel.metadata["species"]["baseline"]["checkpoint"] == config.inference.model.checkpoint


@pytest.mark.parametrize(
    ("directions", "alias", "beams"),
    [("both", "pooled", 10), ("n_to_c", "direction_n_to_c", 20), ("c_to_n", "direction_c_to_n", 20)],
)
def test_direction_analysis_counts_selected_decoders(evaluation_factory, directions, alias, beams):
    selection = evaluation_factory()
    record = json.loads(selection.manifest.read_text())
    path = Path(record["jobs"][0]["destination"]) / "config.yaml"
    config = OmegaConf.load(path)
    config.inference.decoder_directions = directions
    config.model.n_beams = beams
    OmegaConf.save(config, path)

    panel = load_aligned_panel({alias: selection}, name="directions", reference=alias)

    assert panel.metadata["species"][alias]["total_beams"] == 20
    assert panel.metadata["species"][alias]["decoder_directions"] == directions
    study = {"direction_comparison": {"total_beams": 20}}
    validate_direction_budget(panel, "decoder_direction", study)
    panel.metadata["species"][alias]["decoder_directions"] = "c_to_n" if directions != "c_to_n" else "n_to_c"
    with pytest.raises(ValueError, match="Direction beam budget differs"):
        validate_direction_budget(panel, "decoder_direction", study)


@pytest.mark.parametrize("failure", ["missing_spectrum", "extra_spectrum", "duplicate_spectrum", "wrong_modification"])
def test_invalid_references_cannot_change_the_comparison_population(evaluation_factory, alphabet, failure):
    baseline = evaluation_factory()
    removed = evaluation_factory("rope_off")
    selections = {"baseline": baseline, "removed": removed}
    record = json.loads(removed.manifest.read_text())
    path = Path(record["jobs"][0]["destination"]) / "results/species_predictions.csv"
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if failure == "missing_spectrum":
        rows.pop()
        expected = "spectrum coverage differs"
    elif failure == "extra_spectrum":
        rows.append({**rows[0], "spec_idx": 99})
        expected = "spectrum coverage differs"
    elif failure == "duplicate_spectrum":
        rows.append(rows[0])
        expected = "spectrum IDs must be unique"
    else:
        wrong = [alphabet.cls_idx, *alphabet.encode("RNKELNNGRL", "", ""), alphabet.eos_idx]
        rows[0]["truth"] = rows[0]["peptide_prediction"] = str(wrong)
        selections = {"baseline": removed}
        expected = "encoded source reference"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match=expected):
        load_aligned_panel(selections, name="invalid")


@pytest.fixture
def measurement_settings():
    return {
        "inference": {"isotope_error_range": [0, 1], "filters": {"precursor_ppm": 50}},
        "preprocessing": {"n_peaks": 800, "min_intensity": 0.01, "remove_precursor_tol": 2.0},
        "augmentation": {"enabled": False},
        "decode": {"prediction_method": "beam", "use_constraints": True},
        "is_preprocessed": False,
    }


def test_peak_budget_exception_preserves_actual_measurement_settings(measurement_settings):
    reference = deepcopy(measurement_settings)
    current = deepcopy(reference)
    current["preprocessing"]["n_peaks"] = 200
    validate_measurement_settings(reference, current, "peaks_200")
    assert reference == measurement_settings
    assert current == {
        **measurement_settings,
        "preprocessing": {**measurement_settings["preprocessing"], "n_peaks": 200},
    }


@pytest.mark.parametrize(("reference_peaks", "current_peaks"), [(800, 800), (800, 100), (200, 200), (200, 800)])
def test_peak_budget_exception_rejects_other_peak_counts(measurement_settings, reference_peaks, current_peaks):
    reference, current = deepcopy(measurement_settings), deepcopy(measurement_settings)
    reference["preprocessing"]["n_peaks"] = reference_peaks
    current["preprocessing"]["n_peaks"] = current_peaks
    with pytest.raises(ValueError):
        validate_measurement_settings(reference, current, "peaks_200")


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("preprocessing", "min_intensity", 0.02),
        ("preprocessing", "remove_precursor_tol", 1.0),
        ("inference", "isotope_error_range", [0, 2]),
        ("inference", "filters", {"precursor_ppm": 20}),
        ("augmentation", "enabled", True),
        ("decode", "prediction_method", "greedy"),
    ],
)
def test_peak_budget_exception_rejects_other_measurement_changes(measurement_settings, section, field, value):
    current = deepcopy(measurement_settings)
    current["preprocessing"]["n_peaks"] = 200
    current[section][field] = value
    with pytest.raises(ValueError):
        validate_measurement_settings(measurement_settings, current, "peaks_200")


def test_ordinary_variants_require_identical_measurement_settings(measurement_settings):
    current = deepcopy(measurement_settings)
    validate_measurement_settings(measurement_settings, current, "rope_off")
    current["preprocessing"]["n_peaks"] = 200
    with pytest.raises(ValueError):
        validate_measurement_settings(measurement_settings, current, "rope_off")


def test_peak_budget_alias_retains_its_actual_panel_metadata(evaluation_factory):
    baseline = evaluation_factory()
    peaks_200 = evaluation_factory(output_name="peaks_200", n_peaks=200)
    panel = load_aligned_panel({"baseline": baseline, "peaks_200": peaks_200}, name="peak_budget")
    assert panel.correctness.all()
    settings = panel.metadata["species"]
    assert settings["baseline"]["measurement"]["preprocessing"]["n_peaks"] == 800
    assert settings["peaks_200"]["measurement"]["preprocessing"]["n_peaks"] == 200


@pytest.mark.parametrize("include_peak_budget", [False, True])
@pytest.mark.parametrize("replicates", [2, 10001])
def test_peak_budget_study_alias_is_optional(tmp_path, include_peak_budget, replicates):
    model = {"validation_manifest": "/validation.json", "test_manifest": "/test.json"}
    study = {
        "models": {variant: dict(model) for variant in sorted(training_variants()) if variant != "peaks_200"},
        "bootstrap": {"replicates": replicates},
        "validation_dataset": "species",
        "test_datasets": ["species"],
    }
    if include_peak_budget:
        study["models"]["peaks_200"] = {**model, "prediction_variant": "baseline"}
    path = tmp_path / "study.json"
    path.write_text(json.dumps(study))
    assert read_study(path) == study


def test_greedy_comparisons_use_the_current_split_manifest():
    study = {
        "models": {"baseline": {"validation_manifest": "/validation.json", "test_manifest": "/test.json"}},
        "validation_dataset": "validation_species",
        "test_datasets": ["test_species"],
    }
    groups = [group for group in panel_groups(study) if group[0] == "beam_search"]
    assert len(groups) == 3
    assert [str(selections["no_beam_search"].manifest) for _, _, _, selections, _ in groups] == [
        "/validation.json",
        "/test.json",
        "/test.json",
    ]
    assert all(
        selections["baseline"].manifest == selections["no_beam_search"].manifest for _, _, _, selections, _ in groups
    )


@pytest.fixture
def beam_configs(evaluation_factory):
    selection = evaluation_factory()
    record = json.loads(selection.manifest.read_text())
    config = load_inference_config(record["jobs"][0])
    config["model"]["n_beams"] = 1
    larger = deepcopy(config)
    larger["model"]["n_beams"] = 10
    larger["inference"]["output_path"] = "/other/results"
    larger["inference"]["peak_path"] = "/other/inputs"
    return {"beams_1": {"species": config}, "beams_10": {"species": larger}}


def test_beam_comparison_allows_only_declared_width_and_selected_paths(beam_configs):
    checkpoint = beam_configs["beams_1"]["species"]["inference"]["model"]["checkpoint"]
    validate_sources(beam_configs, {"beams_1": 1, "beams_10": 10}, checkpoint)
    sources = [
        {"beams_per_decoder": width, "test_manifest": f"/test_{width}.json", "profile": f"width_{width}"}
        for width in (1, 10)
    ]
    selections, budgets = select_sources(sources, "test")
    assert {
        alias: (selection.manifest, selection.profile, budgets[alias]) for alias, selection in selections.items()
    } == {
        "beams_1": (Path("/test_1.json"), "width_1", 1),
        "beams_10": (Path("/test_10.json"), "width_10", 10),
    }


@pytest.mark.parametrize(
    ("section", "field", "value", "message"),
    [
        ("inference", "model", {"checkpoint": "/other.ckpt"}, "same baseline checkpoint"),
        ("inference", "isotope_error_range", [0, 2], "all other scientific settings"),
        ("inference", "decoder_directions", "n_to_c", "decoder directions or beam budget"),
        ("model", "n_beams", 5, "decoder directions or beam budget"),
        ("model", "use_constraints", False, "all other scientific settings"),
        ("preprocessing", "n_peaks", 200, "all other scientific settings"),
        ("augmentation", "mz_shift_range", 1.0, "all other scientific settings"),
        ("loaders", "is_preprocessed", True, "all other scientific settings"),
    ],
)
def test_beam_comparison_rejects_checkpoint_and_setting_mismatches(beam_configs, section, field, value, message):
    checkpoint = beam_configs["beams_1"]["species"]["inference"]["model"]["checkpoint"]
    beam_configs["beams_10"]["species"][section][field] = value
    with pytest.raises(ValueError, match=message):
        validate_sources(beam_configs, {"beams_1": 1, "beams_10": 10}, checkpoint)


def test_species_analysis_rejects_a_different_validation_cohort():
    with pytest.raises(ValueError, match="Monodelphis validation cohort"):
        validate_regimes({"validation_dataset": "other_species"})
