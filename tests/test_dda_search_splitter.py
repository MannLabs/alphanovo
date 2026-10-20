"""Keep native search proofs after the installed database splitter cleans up."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from lxml import etree

from scripts.dda_search import peptide_inputs
from tests import test_metaproteomics_intact_msfragger as native_tests

native_runtime = native_tests.native_runtime


@pytest.fixture(scope="module")
def native_splitter() -> Path:
    """Use the explicitly configured installed splitter without changing its code."""
    configured = os.environ.get("MSFRAGGER_SPLITTER")
    if configured is None:
        pytest.skip("Set MSFRAGGER_SPLITTER for the installed splitter integration test")
    splitter = Path(configured).resolve()
    assert splitter.is_file(), f"Missing explicitly configured MSFragger splitter: {splitter}"
    return splitter


def test_original_splitter_cleanup_preserves_both_native_index_proofs(tmp_path, native_runtime, native_splitter):
    stage = tmp_path / "stage"
    sequence = "MMPEPTIDERKAAAARAAAAK"
    decoy = sequence[0] + sequence[1:-1][::-1] + sequence[-1]
    parameters = native_tests._inputs(
        stage,
        [
            ("reference", "QLNLELGVPK"),
            (native_tests.AN_ID, sequence),
            ("rev_reference", "LGVPELNLQK"),
            (f"rev_{native_tests.AN_ID}", decoy),
        ],
        use_all_mods_in_first_search="0",
    )
    spectra = stage / "toy.mgf"
    native_tests._mgf(spectra, [sequence])
    inputs = {path: str((path).resolve()) for path in (native_splitter, parameters, stage / "database.fasta", spectra)}
    java, _, adapter = native_runtime
    archive = stage / "intact_indices"
    command = [
        sys.executable,
        str(native_splitter),
        "2",
        f"{java} -Xmx4G -jar",
        str(adapter),
        str(parameters),
        str(spectra),
    ]
    result = subprocess.run(  # noqa: S603
        command,
        cwd=stage,
        env=os.environ | {"ALPHANOVO_INTACT_PROOF_ROOT": str(archive), "ALPHANOVO_INTACT_MERGE_PENDING": "1"},
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    source_shards = stage / "split_peptide_index_tempdir"
    assert not source_shards.exists(), "The original splitter must finish its own temporary-directory cleanup"
    assert {path.name for path in archive.iterdir()} == {"part-0", "part-1"}
    proofs = [
        json.loads(Path(item).read_text())
        for item in peptide_inputs.collect_index_proofs(
            stage, parameters=parameters, database=inputs[stage / "database.fasta"], parts=2
        )
    ]
    assert len(proofs) == 2
    for proof in proofs:
        assert proof["status"] == "complete"
        assert proof["engine_index_reused"] is True
        assert proof["counts"]["eligible_parents"] == 1
        for artifact in ("parameters", "database", "cache"):
            durable = proof[artifact]
            assert Path(durable).is_relative_to(archive)
            if artifact != "cache":
                original = Path(proof[f"source_{artifact}"])
                assert original.is_relative_to(source_shards)
                assert not original.exists()
            assert Path(durable).is_file()
    for path, before in inputs.items():
        assert str((path).resolve()) == before
    hits = etree.parse(spectra.with_suffix(".pepXML")).findall(".//{*}search_hit")
    assert any(hit.attrib["peptide"] == sequence and hit.attrib["protein"] == native_tests.AN_ID for hit in hits)
    assert spectra.with_suffix(".pin").is_file()
