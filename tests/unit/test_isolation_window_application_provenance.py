"""Require explicit acquisition membership and settings-derived application Methods."""

import hashlib
import json
from copy import deepcopy

import pytest

from experiments.ablations.isolation_window import applications
from experiments.ablations.isolation_window.application_provenance import AUDIT_SCHEMAS, acquisition_membership
from experiments.ablations.isolation_window.application_reporting import _settings_text, write_application_report


@pytest.fixture(params=tuple(AUDIT_SCHEMAS))
def audited_input(request, tmp_path):
    group = request.param
    application, rows_key, identity_key = AUDIT_SCHEMAS[group]
    source = tmp_path / "audited.hdf"
    source.write_bytes(b"audited content")
    hdf = {"path": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    dataset = {
        "name": "sample",
        "path": str(source),
        "audit_hdf": hdf,
        "application": application,
        "smoke_group": group,
    }
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({rows_key: [{identity_key: hdf}]}))
    identities = {group: {"path": str(audit), "sha256": hashlib.sha256(audit.read_bytes()).hexdigest()}}
    return dataset, {group: str(audit)}, identities


@pytest.fixture
def settings_report():
    settings = {
        "model": {"decoder_directions": ["n_to_c", "c_to_n"], "n_beams": 3, "varlen": False},
        "preprocessing": {"min_intensity": 0.03},
        "augmentation": {"enabled": False},
        "loaders": {"is_preprocessed": False},
        "data": {"dataset_type": "in_memory"},
        "inference": {
            "decoder_directions": None,
            "precursor_mass_tol": 17,
            "isotope_error_range": [-1, 2],
            "min_peptide_len": 8,
        },
        "training_seed": 42,
    }
    return {"datasets": [{"settings": settings}, {"settings": deepcopy(settings)}]}


def test_each_producer_schema_joins_only_its_audited_hdf(audited_input):
    dataset, audits, identities = audited_input
    (joined,) = acquisition_membership([dataset], audits, identities)
    assert joined["path"] == dataset["audit_hdf"]["path"]
    assert joined["sha256"] == dataset["audit_hdf"]["sha256"]
    assert joined["audit"] == dataset["smoke_group"]


def test_matching_path_without_matching_digest_is_rejected(audited_input):
    dataset, audits, identities = audited_input
    dataset["audit_hdf"]["sha256"] = "a" * 64
    with pytest.raises(ValueError, match="path and SHA-256 are absent"):
        acquisition_membership([dataset], audits, identities)


def test_matching_digest_cannot_authorize_an_unlisted_path(audited_input, tmp_path):
    dataset, audits, identities = audited_input
    dataset["path"] = str(tmp_path / "unaudited.hdf")
    dataset["audit_hdf"]["path"] = dataset["path"]
    with pytest.raises(ValueError, match="path and SHA-256 are absent"):
        acquisition_membership([dataset], audits, identities)


def test_planner_requires_membership_before_checkpoint_or_output(audited_input, tmp_path, monkeypatch):
    dataset, audits, _identities = audited_input
    dataset["audit_hdf"]["sha256"] = "a" * 64
    checkpoint = tmp_path / "selected.ckpt"
    inputs = {"datasets": [dataset], "checkpoints": {"baseline": str(checkpoint.resolve())}}
    monkeypatch.setattr(applications.inference_runner, "load_inputs", lambda *_args: inputs)
    output = tmp_path / "new_plan"
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps(
            {
                "inputs": str(tmp_path / "inputs.json"),
                "checkpoint": str(checkpoint),
                "input_audits": audits,
                "output_root": str(output),
            }
        )
    )
    with pytest.raises(ValueError, match="path and SHA-256 are absent"):
        applications.plan(spec)
    assert not output.exists()


def test_methods_text_reads_resolved_settings_and_decoder_override(settings_report):
    text = _settings_text(settings_report)
    for phrase in (
        '["n_to_c", "c_to_n"]',
        "3 beams",
        "varlen=false",
        "intensity 0.03",
        "[-1, 2]",
        "17 ppm",
        "length 8",
    ):
        assert phrase in text
    for dataset in settings_report["datasets"]:
        dataset["settings"]["inference"]["decoder_directions"] = ["c_to_n"]
    assert 'directions ["c_to_n"]' in _settings_text(settings_report)


def test_mixed_scientific_settings_fail_before_report_artifacts(settings_report, tmp_path):
    settings_report["datasets"][1]["settings"]["model"]["n_beams"] = 4
    with pytest.raises(ValueError, match="differ across datasets"):
        write_application_report(tmp_path, {}, settings_report)
    assert not list(tmp_path.iterdir())


def test_missing_scientific_settings_have_no_fallback(settings_report):
    del settings_report["datasets"][0]["settings"]["inference"]["isotope_error_range"]
    settings_report["datasets"] = settings_report["datasets"][:1]
    with pytest.raises(KeyError, match="isotope_error_range"):
        _settings_text(settings_report)
