"""Figure data preserves spectrum denominators and source peptide identities."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from pyarrow import ipc

from alphanovo.tokenizers import BatchConverter
from experiments.ablations.figures.data import InferenceSelection, load_aligned_panel
from experiments.ablations.inference.run import compose_job, file_provenance


@pytest.fixture
def evaluation_factory(tmp_path, alphabet):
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
        "files": [file_provenance(arrow), file_provenance(metadata)],
    }
    _sequences, targets = BatchConverter(alphabet, truncation_seq_length=None).process_batch(
        {"sequence": sequences, "mods": mods, "mod_sites": sites}
    )

    def build(variant="baseline", *, reverse=False, negative=False):
        destination = tmp_path / "outputs" / variant / "species"
        destination.mkdir(parents=True)
        checkpoint = destination.parent / "final.ckpt"
        checkpoint.write_bytes(b"completed checkpoint identity")
        _overrides, config_text = compose_job(variant, "holdouts", dataset, str(checkpoint), destination)
        digest = hashlib.sha256(config_text.encode()).hexdigest()
        (destination / "config.yaml").write_text(config_text)
        checkpoint_record = file_provenance(checkpoint)
        job = {
            "variant": variant,
            "profile": "holdouts",
            "dataset": "species",
            "destination": str(destination),
            "config_sha256": digest,
        }
        record = {"jobs": [job], "datasets": [dataset], "checkpoints": {variant: checkpoint_record}}
        (destination / "execution.json").write_text(
            json.dumps({"returncode": 0, "checkpoint": checkpoint_record, "dataset": dataset, "config_sha256": digest})
        )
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
        recall = 0.8 if negative else 1.0
        (results / "species_metrics.csv").write_text(f",value\ntest/mass_precision_recall_pep_recall,{recall}\n")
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


@pytest.mark.parametrize("failure", ["missing_spectrum", "wrong_modification"])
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
