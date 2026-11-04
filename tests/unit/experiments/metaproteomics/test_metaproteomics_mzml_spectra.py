"""Requested mzML spectra are read once each, unchanged, or the read fails."""

from base64 import b64encode
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest
from pyteomics.auxiliary.utils import BinaryDataArrayTransformer

from experiments.metaproteomics_explorations import mzml_spectra as spectra


def binary_record(values, dtype=np.float64):
    array = np.asarray(values, dtype=dtype)
    return BinaryDataArrayTransformer()._make_record(
        b64encode(array.tobytes()).decode("ascii"),
        "no compression",
        array.dtype,
    )


@pytest.fixture
def native_spectrum():
    return {
        "id": "controllerType=0 controllerNumber=1 scan=7",
        "ms level": 2,
        "scan start time": 1.0,
        "precursorList": {
            "precursor": [
                {
                    "selectedIonList": {"selectedIon": [{"selected ion m/z": 500.0, "charge state": 2}]},
                    "isolationWindow": {
                        "isolation window target m/z": 500.0,
                        "isolation window lower offset": 0.7,
                        "isolation window upper offset": 0.7,
                    },
                },
            ],
        },
        "m/z array": binary_record([100.0, 200.0]),
        "intensity array": binary_record([20.0, 0.0]),
    }


def test_reading_stops_after_last_requested_scan(monkeypatch, native_spectrum):
    def acquisition():
        yield native_spectrum
        raise AssertionError("read past the last requested scan")

    monkeypatch.setattr(spectra.mzml, "MzML", lambda *args, **kwargs: nullcontext(acquisition()))
    assert [row["scan"] for row in spectra.read_observations(Path("acquisition.mzML"), {7})] == [7]


def test_absent_requested_scan_prevents_completion(monkeypatch, native_spectrum):
    monkeypatch.setattr(spectra.mzml, "MzML", lambda *args, **kwargs: nullcontext([native_spectrum]))
    with pytest.raises(ValueError, match=r"Missing 1 requested scans.*8"):
        list(spectra.read_observations(Path("acquisition.mzML"), {7, 8}))


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("id", "unparseable", "native scan"),
        ("ms level", 1, "not MS2"),
        ("m/z array", np.array([100.0, np.nan]), "Invalid raw spectrum"),
        ("intensity array", np.array([20.0, -1.0]), "Invalid raw spectrum"),
        ("intensity array", np.array([20.0]), "Invalid raw spectrum"),
    ],
)
def test_invalid_observation_fails(monkeypatch, native_spectrum, field, value, message):
    native_spectrum[field] = binary_record(value) if field.endswith(" array") else value
    monkeypatch.setattr(spectra.mzml, "MzML", lambda *args, **kwargs: nullcontext([native_spectrum]))
    with pytest.raises(ValueError, match=message):
        list(spectra.read_observations(Path("acquisition.mzML"), {7}))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.dtype(">f4"), np.dtype(">f8")])
def test_requested_spectra_keep_their_peaks(monkeypatch, native_spectrum, dtype):
    native_spectrum["m/z array"] = binary_record([300.0, 100.0, 200.0], dtype)
    native_spectrum["intensity array"] = binary_record([5.0, 0.0, 7.0], dtype)
    other = {**native_spectrum, "id": "controllerType=0 controllerNumber=1 scan=9"}
    monkeypatch.setattr(spectra.mzml, "MzML", lambda *args, **kwargs: nullcontext([other, native_spectrum]))
    (row,) = spectra.read_observations(Path("acquisition.mzML"), {7})
    assert (row["scan"], row["ordinal"], row["precursor_mz"], row["charge"]) == (7, 1, 500.0, 2)
    assert row["peak_mz"].tolist() == [300.0, 100.0, 200.0]
    assert row["peak_intensity"].tolist() == [5.0, 0.0, 7.0]
