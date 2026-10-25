import hashlib
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pyarrow as pa
import pytest
from pyarrow import compute as pc
from pyarrow import ipc

from alphanovo.dataset.arrow_dataset import StreamingDataset
from alphanovo.dataset.collate import Collator
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.arrow_splits import finalize_dataset
from scripts.preprocessing.convert_hdf_arrow import hdf_to_arrow
from scripts.preprocessing.prepare_massive import ConversionTask, _convert_worker, training_target_reason


@pytest.fixture
def massive_hdf_factory(tmp_path: Path):
    def write(name: str, rows: list[tuple[str, str, str, float]], peaks: list[list[float]]) -> Path:
        path = tmp_path / name
        sizes = np.asarray([len(values) for values in peaks], dtype=np.int64)
        stops = sizes.cumsum()
        columns = {
            "sequence": [row[0] for row in rows],
            "mods": [row[1] for row in rows],
            "mod_sites": [row[2] for row in rows],
            "rt": [row[3] for row in rows],
            "charge": [2] * len(rows),
            "precursor_mz": [500.0] * len(rows),
            "nAA": [len(row[0]) for row in rows],
            "flat_frag_start_idx": stops - sizes,
            "flat_frag_stop_idx": stops,
        }
        with h5py.File(path, "w") as handle:
            precursor = handle.create_group("library/precursor_df")
            for key, values in columns.items():
                kwargs = {"dtype": h5py.string_dtype("utf-8")} if key in {"sequence", "mods", "mod_sites"} else {}
                precursor.create_dataset(key, data=values, **kwargs)
            fragments = handle.create_group("library/fragment_df")
            fragments.create_dataset("mz", data=np.concatenate(peaks).astype(np.float32))
            fragments.create_dataset("intensity", data=np.tile([10.0, 5.0, 1.0], len(rows)).astype(np.float32))
        return path

    return write


def _read_parts(paths: list[Path]) -> pa.Table:
    parts = []
    for path in paths:
        with path.open("rb") as handle:
            parts.append(ipc.open_stream(handle).read_all())
    return pa.concat_tables(parts)


@pytest.fixture
def converted_massive(tmp_path: Path, massive_hdf_factory) -> dict[str, Any]:
    first = massive_hdf_factory(
        "first.hdf",
        [
            ("PEPTLDEK", "Carbamyl@Any_N-term", "0", 200.0),
            ("MPEPTIDEK", "Oxidation@M", "1", 60.0),
            ("PEPTIDEK", "Acetyl@Any_N-term", "0", 100.0),
            ("PEPTIDE", "", "", 40.0),
            ("PEPTIDE", "Carbamyl@Any_N-term", "0", 30.0),
        ],
        [
            [98.060043, 147.112808, 9999.0],
            [148.042679, 147.112808, 9999.0],
            [98.060043, 147.112808, 9999.0],
            [98.060043, 148.060434, 9999.0],
            [141.065857, 148.060434, 9999.0],
        ],
    )
    second = massive_hdf_factory("second.hdf", [("PEPTIDE", "", "", 10.0)], [[98.060043, 148.060434, 9999.0]])
    sources = [(4, first), (7, second)]
    originals = {path: path.read_bytes() for _, path in sources}
    reference = tmp_path / "reference"
    hdf_to_arrow(first, reference, split_name="source", rows_per_shard=2, overwrite=False)
    baseline = _read_parts(sorted((reference / "source").glob("*.arrow")))
    output, scratch = tmp_path / "prepared", tmp_path / "scratch"
    output.mkdir()
    scratch.mkdir()
    task = ConversionTask(0, sources, output, scratch, frozenset({"PEPTIDEK"}), 1, 2, 20.0)
    result = _convert_worker(task)
    tables = {split: _read_parts(paths) for split, paths in result["paths"].items()}
    receipts = [json.loads(line) for line in (output / "sources-0000.jsonl").read_text().splitlines()]
    finalize_dataset(output, result["schema"], result["paths"], result["counts"])
    return {
        "result": result,
        "tables": tables,
        "receipts": receipts,
        "originals": originals,
        "output": output,
        "scratch": scratch,
        "baseline": baseline,
    }


def test_worker_excludes_il_equivalent_sequences_independent_of_modification(converted_massive) -> None:
    tables = converted_massive["tables"]
    assert tables["excluded"]["sequence"].to_pylist() == ["PEPTLDEK", "PEPTIDEK"]
    assert tables["excluded"]["mods"].to_pylist() == ["Carbamyl@Any_N-term", "Acetyl@Any_N-term"]
    assert tables["train"]["sequence"].to_pylist() == ["MPEPTIDEK", "PEPTIDE", "PEPTIDE"]
    assert tables["excluded"]["fragment_types"].to_pylist() == [[255, 255, 255]] * 2
    assert converted_massive["result"]["counts"] == {"train": 3, "excluded": 2, "unsupported": 1}


def test_worker_conserves_source_rows_hashes_and_unique_spectrum_identity(converted_massive) -> None:
    combined = pa.concat_tables(list(converted_massive["tables"].values()))
    identities = combined["spec_idx"].to_pylist()
    assert len(set(identities)) == 6
    assert set(identities) == {4 * (1 << 32) + row for row in range(5)} | {7 * (1 << 32)}
    first = combined.filter(pc.equal(combined["source_file"], converted_massive["receipts"][0]["path"]))
    first = first.sort_by("source_row_idx")
    assert first.select(converted_massive["baseline"].column_names).equals(converted_massive["baseline"])
    for receipt in converted_massive["receipts"]:
        path = Path(receipt["path"])
        assert sum(receipt["counts"].values()) == receipt["rows"]
        assert path.read_bytes() == converted_massive["originals"][path]
        assert receipt["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert not list(converted_massive["scratch"].iterdir())


def test_worker_preserves_unsupported_chemistry_and_peaks_outside_training(converted_massive) -> None:
    unsupported = converted_massive["tables"]["unsupported"]
    assert unsupported["sequence"].to_pylist() == ["PEPTIDE"]
    assert unsupported["mods"].to_pylist() == ["Carbamyl@Any_N-term"]
    assert unsupported["mod_sites"].to_pylist() == ["0"]
    np.testing.assert_allclose(unsupported["mzs"].to_pylist(), [[141.065857, 148.060434, 9999.0]])
    assert unsupported["intensities"].to_pylist() == [[10.0, 5.0, 1.0]]
    assert unsupported["fragment_types"].to_pylist() == [[255, 255, 255]]
    assert unsupported["fragment_charges"].to_pylist() == [[255, 255, 255]]
    assert unsupported["fragment_numbers"].to_pylist() == [[255, 255, 255]]
    reason = unsupported["training_rejection_reason"][0].as_py()
    assert reason.startswith("unsupported_modification")
    assert converted_massive["receipts"][0]["unsupported_reasons"] == {reason: 1}
    assert converted_massive["tables"]["train"]["training_rejection_reason"].to_pylist() == [""] * 3


def test_worker_training_output_loads_and_collates_with_genuine_fragments(converted_massive) -> None:
    train = converted_massive["tables"]["train"]
    assert train["fragment_types"].to_pylist() == [[98, 121, 255]] * 3
    assert train["fragment_charges"].to_pylist() == [[1, 1, 255]] * 3
    assert train["fragment_numbers"].to_pylist() == [[1, 1, 255]] * 3
    np.testing.assert_allclose(train["rt_norm"].to_numpy(), [0.3, 0.2, 1.0])
    dataset = StreamingDataset(
        root_dir=converted_massive["output"] / "train",
        is_preprocessed=True,
        shuffle_buffer_size=10,
        seed=42,
        peak_field_columns=("fragment_types", "fragment_charges", "fragment_numbers"),
        max_length=100,
    )
    batch = Collator(Alphabet(), include_rt=True, max_length=100)(list(dataset))
    np.testing.assert_array_equal(batch["fragment_types"].numpy(), [[98, 121, 255]] * 3)
    assert batch["spectra"].shape[:2] == batch["fragment_types"].shape


@pytest.mark.parametrize(
    ("length", "mods", "sites", "unsupported"),
    [
        (99, "", "", False),
        (100, "", "", True),
        (98, "Acetyl@Any_N-term", "0", False),
        (99, "Acetyl@Any_N-term", "0", True),
    ],
)
def test_target_eligibility_uses_encoded_length_including_terminal_modifications(
    length: int, mods: str, sites: str, *, unsupported: bool
) -> None:
    reason = training_target_reason("P" * length, mods, sites, 2, max_length=100, max_charge=10)
    if unsupported:
        assert reason.startswith("encoded_length")
    else:
        assert reason == ""


@pytest.mark.parametrize(("charge", "unsupported"), [(10, False), (11, True)])
def test_target_eligibility_respects_precursor_charge_capacity(charge: int, *, unsupported: bool) -> None:
    reason = training_target_reason("PEPTIDE", "", "", charge, max_length=100, max_charge=10)
    if unsupported:
        assert reason.startswith("charge")
    else:
        assert reason == ""


def test_target_eligibility_preserves_unsupported_residues_as_a_rejection() -> None:
    reason = training_target_reason("PEPTXDE", "", "", 2, max_length=100, max_charge=10)
    assert reason.startswith("unsupported_residue")
