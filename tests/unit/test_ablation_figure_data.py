"""Figure data preserves the completed inference metric and paired references."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import torch
from omegaconf import OmegaConf
from pyarrow import ipc

from alphanovo.tokenizers import Alphabet, BatchConverter
from alphanovo.utils.metrics import MassPrecisionRecall
from experiments.ablations.figures.data import InferenceSelection, load_aligned_panel, score_predictions
from experiments.ablations.inference.run import compose_job, file_provenance


@pytest.fixture
def alphabet():
    return Alphabet()


@pytest.fixture
def evaluation_factory(tmp_path, alphabet):
    source = tmp_path / "source/species"
    source.mkdir(parents=True)
    sequences = ["PEPTIDE", "MASS", "PEPTIDE", "PEPTLDE", "ALANINE"]
    identifiers = [10, 11, 12, 13, 14]
    mods, sites = [""] * len(sequences), [""] * len(sequences)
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
        "files": [file_provenance(arrow), file_provenance(metadata)],
    }

    def build(variant="baseline", profile="holdouts", *, reverse=False, negative=False, modified=False):
        if modified:
            sequences[0:2] = ["RNKELNNGRL", "QPEPTIDE"]
            mods[0:2], sites[0:2] = ["Deamidated@N", "Deamidated@Q"], ["6", "1"]
            table = pa.table({"spec_idx": identifiers, "sequence": sequences, "mods": mods, "mod_sites": sites})
            with arrow.open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
                writer.write_table(table)
            dataset["files"][0] = file_provenance(arrow)
        destination = tmp_path / "outputs" / variant / profile / "species"
        destination.mkdir(parents=True)
        checkpoint = destination.parent / "final.ckpt"
        checkpoint.write_bytes(b"completed checkpoint identity")
        _overrides, config_text = compose_job(variant, profile, dataset, str(checkpoint), destination)
        digest = hashlib.sha256(config_text.encode()).hexdigest()
        (destination / "config.yaml").write_text(config_text)
        job = {
            "variant": variant,
            "profile": profile,
            "dataset": "species",
            "destination": str(destination),
            "config_sha256": digest,
        }
        checkpoint_record = file_provenance(checkpoint)
        record = {"jobs": [job], "datasets": [dataset], "checkpoints": {variant: checkpoint_record}}
        (destination / "execution.json").write_text(
            json.dumps(
                {
                    "returncode": 0,
                    "checkpoint": checkpoint_record,
                    "dataset": dataset,
                    "config_sha256": digest,
                }
            )
        )
        results = destination / "results"
        results.mkdir()
        _sequences, targets = BatchConverter(alphabet, truncation_seq_length=None).process_batch(
            {"sequence": sequences, "mods": mods, "mod_sites": sites}
        )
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
        prediction_path = results / "species_predictions.csv"
        with prediction_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        scores = torch.tensor([-0.1 if negative and identifier == 14 else 0.8 for identifier in identifiers])
        recall = MassPrecisionRecall(alphabet).compute_unbatched(targets, targets, conf=scores)["pep_recall"]
        (results / "species_metrics.csv").write_text(f",value\ntest/mass_precision_recall_pep_recall,{recall}\n")
        manifest = destination.parent / "manifest.json"
        manifest.write_text(json.dumps(record))
        return InferenceSelection(manifest, variant, profile)

    return build


def test_correctness_preserves_negative_confidence_gate(alphabet):
    tokens = str(alphabet.encode("PEPTIDE", "", ""))
    rows = [{"truth": tokens, "peptide_prediction": tokens, "score": score} for score in (0.5, -0.1)]
    correct, _references = score_predictions(rows, alphabet)
    assert correct.tolist() == [True, False]


def test_panel_reorders_ids_and_groups_repeated_backbones(evaluation_factory):
    baseline = evaluation_factory()
    removed = evaluation_factory("rope_off", reverse=True, negative=True)
    panel = load_aligned_panel({"baseline": baseline, "removed": removed}, name="test")
    assert panel.spectrum_ids == tuple(("species", identifier) for identifier in range(10, 15))
    assert len(np.unique(panel.backbone_ids)) == 3
    assert panel.correctness[:, 0].all()
    assert panel.correctness[:, 1].tolist() == [True, True, True, True, False]
    assert panel.metadata["species"]["removed"]["total_beams"] == 20


def test_aliases_select_profiles_from_one_baseline_checkpoint(evaluation_factory):
    pooled = evaluation_factory(profile="direction_pooled")
    directional = evaluation_factory(profile="direction_c_to_n")
    panel = load_aligned_panel({"pooled": pooled, "CN10": directional}, name="directions", reference="pooled")
    assert panel.reference == "pooled"
    assert panel.metadata["species"]["pooled"]["total_beams"] == 10
    assert panel.metadata["species"]["CN10"]["total_beams"] == 10


def test_source_alignment_preserves_raw_backbones_with_deamidation_aliases(evaluation_factory, alphabet):
    baseline = evaluation_factory(modified=True)
    removed = evaluation_factory("rope_off", reverse=True)
    panel = load_aligned_panel({"baseline": baseline, "removed": removed}, name="deamidated")
    assert panel.backbone_ids[:2].tolist() == ["RNKELNNGRL", "QPEPTLDE"]
    assert panel.correctness.all()
    assert alphabet.encode("RNKELNNGRL", "Deamidated@N", "6") == alphabet.encode("RNKELDNGRL", "", "")
    assert alphabet.encode("QPEPTIDE", "Deamidated@Q", "1") == alphabet.encode("EPEPTIDE", "", "")


def test_source_alignment_requires_exact_modification_tokens(evaluation_factory, alphabet):
    baseline = evaluation_factory(modified=True)
    record = json.loads(baseline.manifest.read_text())
    path = Path(record["jobs"][0]["destination"]) / "results/species_predictions.csv"
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    wrong = [alphabet.cls_idx, *alphabet.encode("RNKELNNGRL", "", ""), alphabet.eos_idx]
    rows[0]["truth"] = rows[0]["peptide_prediction"] = str(wrong)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="encoded source reference"):
        load_aligned_panel({"baseline": baseline}, name="wrong-modification")


@pytest.mark.parametrize("failure", ["metric", "source", "configuration", "execution", "missing_row", "truth"])
def test_rejects_mismatched_or_incomplete_comparisons(evaluation_factory, failure):
    baseline = evaluation_factory()
    removed = evaluation_factory("rope_off")
    record = json.loads(removed.manifest.read_text())
    directory = Path(record["jobs"][0]["destination"])
    if failure == "metric":
        (directory / "results/species_metrics.csv").write_text(",value\ntest/mass_precision_recall_pep_recall,0.5\n")
    elif failure == "source":
        record["datasets"][0]["files"][0]["mtime_ns"] += 1
        removed.manifest.write_text(json.dumps(record))
    elif failure == "configuration":
        with (directory / "config.yaml").open("a") as handle:
            handle.write("\nchanged: true\n")
    elif failure == "execution":
        execution = json.loads((directory / "execution.json").read_text())
        execution["returncode"] = 1
        (directory / "execution.json").write_text(json.dumps(execution))
    else:
        path = directory / "results/species_predictions.csv"
        with path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        if failure == "missing_row":
            rows.pop()
        else:
            rows[0]["truth"] = rows[0]["peptide_prediction"] = rows[1]["truth"]
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with pytest.raises(ValueError):
        load_aligned_panel({"baseline": baseline, "removed": removed}, name="test")


def test_rejects_measurement_setting_changes_even_with_valid_config_digest(evaluation_factory):
    baseline = evaluation_factory()
    removed = evaluation_factory("rope_off")
    record = json.loads(removed.manifest.read_text())
    directory = Path(record["jobs"][0]["destination"])
    config = OmegaConf.load(directory / "config.yaml")
    config.preprocessing.min_intensity = 0.02
    text = OmegaConf.to_yaml(config)
    digest = hashlib.sha256(text.encode()).hexdigest()
    (directory / "config.yaml").write_text(text)
    record["jobs"][0]["config_sha256"] = digest
    removed.manifest.write_text(json.dumps(record))
    execution = json.loads((directory / "execution.json").read_text())
    execution["config_sha256"] = digest
    (directory / "execution.json").write_text(json.dumps(execution))
    with pytest.raises(ValueError, match="Measurement settings differ"):
        load_aligned_panel({"baseline": baseline, "removed": removed}, name="test")
