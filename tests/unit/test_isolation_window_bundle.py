"""Portable bundles preserve source bytes and explicitly identify pending work."""

import json
import zipfile

import pytest

from experiments.ablations.isolation_window.bundle import assemble, digest, verify_directory


@pytest.fixture
def recipe(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "README.md").write_text("Measured results; applications pending.\n")
    payload = {
        "phase": "labelled_complete_applications_pending",
        "application_inference_job": "123",
        "application_analysis_job": "456",
        "entries": [{"source": str(source / "README.md"), "target": "README.md", "patterns": []}],
        "required_receipts": [],
        "external_manifest_sources": [],
        "external_inputs": [{"path": "/external/input.raw", "sha256": "f" * 64}],
    }
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(payload))
    return path


def test_bundle_is_verified_portable_and_fresh(recipe, tmp_path):
    original = digest(tmp_path / "source/README.md")
    output = tmp_path / "bundle"
    archive = assemble(recipe, output)
    check = verify_directory(output)
    assert check["application_status"]["status"] == "pending"
    assert digest(tmp_path / "source/README.md") == original
    with zipfile.ZipFile(archive) as handle:
        assert handle.read("bundle/README.md") == (output / "README.md").read_bytes()
        assert handle.testzip() is None
    external = json.loads((output / "EXTERNAL_INPUTS.json").read_text())
    assert external == [{"path": "/external/input.raw", "sha256": "f" * 64}]
    with pytest.raises(FileExistsError):
        assemble(recipe, output)
    (output / "README.md").write_text("changed")
    with pytest.raises(ValueError, match="content differs"):
        verify_directory(output)


def test_bundle_rejects_target_traversal_before_writing(recipe, tmp_path):
    payload = json.loads(recipe.read_text())
    payload["entries"][0]["target"] = "../escaped.md"
    recipe.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="relative paths"):
        assemble(recipe, tmp_path / "bundle")
    assert not (tmp_path / "escaped.md").exists()
    assert not (tmp_path / "bundle").exists()


def test_bundle_rejects_glob_traversal_and_symlink_ancestors(recipe, tmp_path):
    payload = json.loads(recipe.read_text())
    payload["entries"] = [{"source": str(tmp_path / "source"), "target": "code", "patterns": ["../recipe.json"]}]
    recipe.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="relative paths"):
        assemble(recipe, tmp_path / "bundle")
    (tmp_path / "source/link").symlink_to(tmp_path, target_is_directory=True)
    payload["entries"][0]["patterns"] = ["link/recipe.json"]
    recipe.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="escapes its declared directory"):
        assemble(recipe, tmp_path / "bundle")
    assert not (tmp_path / "bundle").exists()


def test_checksum_inventory_cannot_be_empty(recipe, tmp_path):
    output = tmp_path / "bundle"
    assemble(recipe, output)
    (output / "SHA256SUMS").write_text("")
    with pytest.raises(ValueError, match="every bundled file"):
        verify_directory(output)


def test_external_checkpoint_and_sha1_identities_are_retained(recipe, tmp_path):
    payload = json.loads(recipe.read_text())
    payload["external_inputs"] = [
        {"source": {"path": "/external/model.ckpt"}, "sha256": "a" * 64},
        {"path": "/external/input.raw", "sha1": "b" * 40},
    ]
    recipe.write_text(json.dumps(payload))
    output = tmp_path / "bundle"
    assemble(recipe, output)
    external = json.loads((output / "EXTERNAL_INPUTS.json").read_text())
    assert {row["path"] for row in external} == {"/external/model.ckpt", "/external/input.raw"}
    assert next(row for row in external if row["path"].endswith(".raw"))["sha1"] == "b" * 40


def test_final_bundle_requires_matching_completion_receipt(recipe, tmp_path):
    manifest_path = tmp_path / "applications.json"
    manifest_path.write_text(json.dumps({"datasets": [{"name": "sample", "n_spectra": 3}]}))
    stage_path = tmp_path / "stage.json"
    stage_path.write_text(
        json.dumps(
            {
                "manifest": str(manifest_path),
                "manifest_sha256": digest(manifest_path),
                "commands": [["analysis", ["--output", "data"]], ["figures", []]],
            }
        )
    )
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(
        json.dumps(
            {"manifest_sha256": digest(manifest_path), "datasets": [{"dataset": {"name": "sample"}, "n_spectra": 3}]}
        )
    )
    completion = tmp_path / "complete.json"
    payload = json.loads(recipe.read_text()) | {
        "phase": "all_applications_complete",
        "application_manifest": str(manifest_path),
        "application_audit": str(audit_path),
        "application_stage": str(stage_path),
        "application_stage_sha256": digest(stage_path),
        "application_completion_receipt": str(completion),
    }
    recipe.write_text(json.dumps(payload))
    with pytest.raises(FileNotFoundError):
        assemble(recipe, tmp_path / "bundle")
    completion.write_text(
        json.dumps({"job_id": "different", "commands": json.loads(stage_path.read_text())["commands"]})
    )
    with pytest.raises(ValueError, match="completion receipt"):
        assemble(recipe, tmp_path / "bundle")
