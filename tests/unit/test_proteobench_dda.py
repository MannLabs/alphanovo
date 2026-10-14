"""Exercise spectrum provenance, denominator retention, and faithful prediction export."""

import gzip
import json
from pathlib import Path

import pandas as pd
import pytest
from alphabase.spectral_library.flat import SpecLibFlat

from experiments.proteobench.complete import collect_predictions
from experiments.proteobench.dda import adapt_predictions, pilot, prepare_dataset, spectrum_scan, tokens_to_proforma


@pytest.fixture
def official_inputs(tmp_path: Path) -> tuple[Path, Path]:
    scans = [0, 7, 19]
    blocks = [
        f"BEGIN IONS\nTITLE=controllerType=0 controllerNumber=1 scan={scan}\nSCANS={scan}\n"
        "PEPMASS=510.770538330078\nCHARGE=2+\nRTINSECONDS=760.08012\n"
        "SEQ=GATVHGHSVR\n101.0710831 8173.6918945313\n110.0714111 49779.62890625\nEND IONS\n"
        for scan in scans
    ]
    mgf_path = tmp_path / "official.mgf.gz"
    with gzip.open(mgf_path, "wt") as handle:
        handle.write("\n".join(blocks))
    ground_truth = tmp_path / "ground_truth.csv.gz"
    pd.DataFrame(
        {"spectrum_id": [19, 0, 7], "collection": ["human", "yeast", "yeast"], "peptidoform": ["GATVHGHSVR/2"] * 3}
    ).to_csv(ground_truth, index=False)
    return mgf_path, ground_truth


@pytest.fixture
def native_predictions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "spec_idx": [19, 19],
            "beam_rank": [0, 1],
            "score": [-0.3, 0.9],
            "peptide_prediction": ["[0, 1, 2, 3, 4, 5]", "[0, 1, 2, 3, 4, 5]"],
            "aa_scores": ["[0.0, 0.91, 0.82, 0.73, 0.64, 0.0]"] * 2,
            "peptide_prediction_detokenized": ["[Acetyl@Any_N-term]A[Carbamidomethyl@C]D"] * 2,
        }
    )


def test_preparation_preserves_every_scan_and_peak(official_inputs: tuple[Path, Path], tmp_path: Path) -> None:
    mgf_path, ground_truth = official_inputs
    output = tmp_path / "prepared"
    manifest = prepare_dataset(mgf_path, ground_truth, output, shard_size=2)
    assert manifest["spectra"] == 3
    assert [shard["species"] for shard in manifest["shards"]] == ["yeast", "human"]
    retained = []
    for shard in manifest["shards"]:
        library = SpecLibFlat()
        library.load_hdf(shard["path"])
        retained.extend(library.precursor_df["spec_idx"].tolist())
        assert set(library.precursor_df["sequence"]) == {""}
        assert set(library.precursor_df["nAA"]) == {0}
        assert library.precursor_df["precursor_mz"].tolist() == [510.770538330078] * shard["spectra"]
        assert library.fragment_df["mz"].tolist() == [101.0710831, 110.0714111] * shard["spectra"]
    assert retained == [0, 7, 19]
    identity = pd.read_csv(output / "spectrum_identity.csv")
    assert identity["spectrum_id"].tolist() == retained
    assert identity["source_sequence"].tolist() == ["GATVHGHSVR"] * 3


def test_missing_ground_truth_spectrum_fails(official_inputs: tuple[Path, Path], tmp_path: Path) -> None:
    mgf_path, ground_truth = official_inputs
    gt = pd.read_csv(ground_truth)
    gt.loc[len(gt)] = [99, "human", "PEPTIDE/2"]
    gt.to_csv(ground_truth, index=False)
    with pytest.raises(ValueError, match="Missing 1"):
        prepare_dataset(mgf_path, ground_truth, tmp_path / "prepared", shard_size=2)


def test_relative_preparation_can_complete_from_frozen_source(official_inputs, tmp_path, monkeypatch):
    mgf_path, ground_truth = official_inputs
    monkeypatch.chdir(tmp_path)
    output = Path("prepared/dda")
    prepare_dataset(mgf_path, ground_truth, output, shard_size=2)
    manifest = json.loads((output / "manifest.json").read_text())
    assert all(Path(shard["path"]).is_absolute() for shard in manifest["shards"])
    worker = tmp_path / "predictions/dda/group-0"
    worker.mkdir(parents=True)
    token_map = worker / "token-map.json"
    token_map.write_text(json.dumps({"0": "A"}))
    predictions, timings = [], []
    for shard in manifest["shards"]:
        source = Path(shard["path"])
        library = SpecLibFlat()
        library.load_hdf(str(source))
        destination = worker / source.stem
        destination.mkdir()
        prediction = destination / f"{source.stem}_predictions.csv"
        library.precursor_df[["spec_idx"]].assign(score=0.9).to_csv(prediction, index=False)
        predictions.append(prediction)
        timings.append({"input": str(source.resolve()), "spectra": len(library.precursor_df)})
    (worker / "timings.json").write_text(json.dumps(timings))
    snapshot = tmp_path / "source/producers"
    snapshot.mkdir(parents=True)
    monkeypatch.chdir(snapshot)
    assert collect_predictions(tmp_path, manifest["shards"]) == (predictions, token_map)
    assert sum(row["spectra"] for row in timings) == manifest["spectra"]


def test_pilot_preserves_prefix_identity(official_inputs: tuple[Path, Path], tmp_path: Path) -> None:
    mgf_path, ground_truth = official_inputs
    output = tmp_path / "pilot" / "dda"
    pilot(mgf_path=mgf_path, ground_truth=ground_truth, output=output, spectra=2)
    identity = pd.read_csv(output / "spectrum_identity.csv")
    assert identity["spectrum_id"].tolist() == [0, 7]
    assert identity["source_sequence"].tolist() == ["GATVHGHSVR"] * 2


@pytest.mark.parametrize(
    "params",
    [
        {"title": "unparseable", "scans": "0"},
        {"title": "scan=19", "scans": "0"},
        {"title": "scan=19 scan=20", "scans": "19"},
    ],
)
def test_scan_identity_must_be_unambiguous(params: dict) -> None:
    with pytest.raises(ValueError):
        spectrum_scan(params)


def test_adapter_preserves_native_score_and_modified_residues(native_predictions: pd.DataFrame) -> None:
    mapping = {0: "<cls>", 1: "[Acetyl@Any_N-term]", 2: "A", 3: "[Carbamidomethyl@C]", 4: "D", 5: "<eos>"}
    exported = adapt_predictions(native_predictions, mapping)
    assert exported.to_dict("records") == [
        {
            "spectrum_id": "scan=19",
            "sequence": "[UNIMOD:1]-AC[UNIMOD:4]D",
            "score": -0.3,
            "aa_scores": [0.91, 0.82, 0.73, 0.64],
        }
    ]


def test_adapter_keeps_c_terminal_chemistry_and_only_native_scored_confidences(native_predictions):
    frame = native_predictions.iloc[:1].copy()
    frame.loc[frame.index[0], "peptide_prediction"] = "[0, 1, 2, 3, 4, 6, 5]"
    frame.loc[frame.index[0], "aa_scores"] = "[0.0, 0.91, 0.82, 0.73, 0.64, 0.52, 0.0]"
    frame.loc[frame.index[0], "peptide_prediction_detokenized"] += "[Amidated@Any_C-term]"
    original = frame.copy(deep=True)
    mapping = {
        0: "<cls>",
        1: "[Acetyl@Any_N-term]",
        2: "A",
        3: "[Carbamidomethyl@C]",
        4: "D",
        5: "<eos>",
        6: "[Amidated@Any_C-term]",
    }
    exported = adapt_predictions(frame, mapping)
    assert exported["sequence"].tolist() == ["[UNIMOD:1]-AC[UNIMOD:4]D-[UNIMOD:2]"]
    assert exported["aa_scores"].tolist() == [[0.91, 0.82, 0.73, 0.64]]
    assert exported["score"].tolist() == [-0.3]
    assert exported["spectrum_id"].tolist() == ["scan=19"]
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("position", ["start", "end"])
def test_adapter_serializes_zero_mass_controls_without_dropping_predictions(native_predictions, position):
    frame = native_predictions.iloc[:1].copy()
    mapping = {
        0: "<cls>",
        1: "[Acetyl@Any_N-term]",
        2: "A",
        3: "[Carbamidomethyl@C]",
        4: "D",
        5: "<eos>",
        6: "<mask>",
    }
    ids = [0, 1, 2, 3, 4, 5]
    scores = [0.0, 0.91, 0.82, 0.73, 0.64, 0.0]
    index = 1 if position == "start" else 5
    ids.insert(index, 6)
    scores.insert(index, 0.5)
    frame.loc[frame.index[0], "peptide_prediction"] = str(ids)
    frame.loc[frame.index[0], "aa_scores"] = str(scores)
    decoded = frame.iloc[0]["peptide_prediction_detokenized"]
    frame.loc[frame.index[0], "peptide_prediction_detokenized"] = (
        "<mask>" + decoded if position == "start" else decoded + "<mask>"
    )
    exported = adapt_predictions(frame, mapping)
    assert exported["sequence"].tolist() == ["[UNIMOD:1]-AC[UNIMOD:4]D"]
    assert exported["aa_scores"].tolist() == [[0.91, 0.82, 0.73, 0.64]]
    assert exported["score"].tolist() == [-0.3]
    assert exported["spectrum_id"].tolist() == ["scan=19"]
    assert "<mask>" in frame.iloc[0]["peptide_prediction_detokenized"]


def test_adapter_uses_first_eos_for_native_display_and_serialization(native_predictions):
    frame = native_predictions.iloc[:1].copy()
    mapping = {0: "<cls>", 1: "[Acetyl@Any_N-term]", 2: "A", 3: "[Carbamidomethyl@C]", 4: "D", 5: "<eos>"}
    frame.loc[frame.index[0], "peptide_prediction"] = "[0, 1, 2, 3, 4, 5, 2]"
    frame.loc[frame.index[0], "aa_scores"] = "[0.0, 0.91, 0.82, 0.73, 0.64, 0.0, 0.5]"
    exported = adapt_predictions(frame, mapping)
    assert exported["sequence"].tolist() == ["[UNIMOD:1]-AC[UNIMOD:4]D"]
    assert exported["aa_scores"].tolist() == [[0.91, 0.82, 0.73, 0.64]]
    assert exported["score"].tolist() == [-0.3]


def test_pyroglutamate_token_includes_its_residue() -> None:
    assert tokens_to_proforma(["[Gln->pyro-Glu@Q^Any_N-term]", "A", "R"]) == "Q[UNIMOD:28]AR"


def test_glygly_alias_preserves_lysine() -> None:
    assert tokens_to_proforma(["A", "[GlyGly@K]"]) == "AK[UNIMOD:121]"


def test_custom_modification_preserves_numeric_mass() -> None:
    proforma = tokens_to_proforma(["[Pro->(2S,3aS,7aS)-Octahydro-1H-indole-2-carboxylic_acid@P]", "R"])
    assert proforma.startswith("P[+")
    assert proforma.endswith("]R")


def test_adapter_rejects_wrong_checkpoint_alphabet(native_predictions: pd.DataFrame) -> None:
    mapping = {0: "<cls>", 1: "[Acetyl@Any_N-term]", 2: "G", 3: "[Carbamidomethyl@C]", 4: "D", 5: "<eos>"}
    with pytest.raises(ValueError, match="Token map disagrees"):
        adapt_predictions(native_predictions, mapping)


def test_duplicate_beam_zero_predictions_fail(native_predictions: pd.DataFrame) -> None:
    duplicate = pd.concat([native_predictions.iloc[:1]] * 2, ignore_index=True)
    with pytest.raises(ValueError, match="Multiple beam-zero"):
        adapt_predictions(duplicate, {})
