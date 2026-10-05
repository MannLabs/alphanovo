"""Verify pooled mass quantities, missing raw estimates, tails and figure geometry."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.ablations.figures.shared import panel_style
from experiments.ablations.isolation_window import mass_offset_plot as plot


@pytest.fixture
def supplied_offsets():
    frame = pd.DataFrame(
        {
            "dataset": ["repeated"] * 5,
            "spec_idx": [0, 0, 1, 2, 3],
            "observed_offset_th": [-5.68e-14, 0.0, 0.0, 0.0, 5.68e-14],
            "raw_monoisotopic_offset_th": [-0.9, -0.1, np.nan, 0.1, 1.2],
            "raw_monoisotopic_mz_valid": [True, True, False, True, True],
            "window_lower_half_width_ppm": [50.0, 50.0, 500.0, 1000.0, 2000.0],
            "window_upper_half_width_ppm": [100.0, 100.0, 600.0, 1200.0, 3000.0],
        }
    )
    for mode in plot.MODES:
        frame[f"{mode}_emitted"] = [True, True, True, True, mode == "window"]
        frame[f"{mode}_predicted_offset_th"] = [-100.0, -0.2, -0.2, 0.3, 1000.0]
        frame[f"{mode}_prediction_observed_error_ppm"] = [-1e4, -1.0, -1.0, 4.0, 1e5]
        frame[f"{mode}_prediction_raw_mono_error_ppm"] = [-2e4, -2.0, np.nan, 3.0, 2e5]
        excluded = ~frame[f"{mode}_emitted"]
        for quantity in ("predicted_offset_th", "prediction_observed_error_ppm", "prediction_raw_mono_error_ppm"):
            frame.loc[excluded, f"{mode}_{quantity}"] = np.nan
    return frame


@pytest.fixture
def synthetic_font(monkeypatch):
    monkeypatch.setattr(panel_style, "assert_manuscript_font", lambda: None)
    monkeypatch.setitem(panel_style.MANUSCRIPT_RCPARAMS, "font.sans-serif", ["DejaVu Sans"])


def test_pool_preserves_repeated_ids_and_uses_explicit_reference_denominators(supplied_offsets):
    panels = {panel.name: panel for panel in plot._panels(supplied_offsets)}
    assert len(panels["observed_offset_th"].curves[0].samples) == 5
    assert len(panels["raw_monoisotopic_offset_th"].curves[0].samples) == 4
    assert [len(curve.samples) for curve in panels["predicted_offset_th"].curves] == [5, 4]
    assert [len(curve.samples) for curve in panels["prediction_raw_mono_error_ppm"].curves] == [4, 3]
    assert "From 5 spectra" in panels["prediction_raw_mono_error_ppm"].subtitle
    x, y = plot._ecdf(panels["predicted_offset_th"].curves[0].samples)
    np.testing.assert_array_equal(x, [-100.0, -100.0, -0.2, 0.3, 1000.0])
    np.testing.assert_allclose(y, [0.0, 0.2, 0.6, 0.8, 1.0])


def test_missing_direct_raw_estimates_cannot_be_replaced_with_window_centre(supplied_offsets):
    supplied_offsets.loc[2, "raw_monoisotopic_offset_th"] = 0.0
    with pytest.raises(ValueError, match="without centre substitution"):
        plot._panels(supplied_offsets)


def test_undefined_and_nonfinite_prediction_quantities_fail_loudly(supplied_offsets):
    supplied_offsets.loc[0, "window_predicted_offset_th"] = np.nan
    with pytest.raises(ValueError, match="no rows may be dropped"):
        plot._panels(supplied_offsets)
    supplied_offsets.loc[0, "window_predicted_offset_th"] = -100.0
    supplied_offsets.loc[4, "ppm_prediction_raw_mono_error_ppm"] = 0.0
    with pytest.raises(ValueError, match="must remain missing"):
        plot._panels(supplied_offsets)


def test_existing_artifact_is_preserved_without_rendering(supplied_offsets, tmp_path):
    previous = tmp_path / "raw_monoisotopic_offset_th.svg"
    previous.write_text("existing scientific artifact")
    with pytest.raises(FileExistsError, match="fresh output"):
        plot.render_offsets(supplied_offsets, tmp_path)
    assert previous.read_text() == "existing scientific artifact"
    assert list(tmp_path.iterdir()) == [previous]


def test_panels_keep_tails_editable_text_and_measured_compactness(supplied_offsets, synthetic_font, tmp_path):
    report = plot.render_offsets(supplied_offsets, tmp_path)
    assert len(report["panels"]) == 6
    assert report["n_spectra"] == 5
    assert report["score_filter"] is report["isotope_correction"] is report["tail_trimming"] is None
    for artifact in [*report["panels"], report["mode_legend"], report["width_legend"]]:
        assert artifact["ink_fraction_x"] >= 0.92
        assert artifact["ink_fraction_y"] >= 0.92
        assert b"/FontFile2" in Path(artifact["files"]["pdf"]).read_bytes()
        root = ET.parse(artifact["files"]["svg"]).getroot()  # noqa: S314 - trusted renderer output
        text = ["".join(element.itertext()) for element in root.findall(".//{http://www.w3.org/2000/svg}text")]
        assert text
        assert not set("abcdefgh") & set(text)
        if artifact.get("quantity") == "observed_offset_th":
            assert any("e\N{MINUS SIGN}14" in label for label in text)
            assert "Model-input precursor offset" in text
        if "curves" in artifact:
            for curve in artifact["curves"]:
                samples = supplied_offsets[curve["column"]].dropna()
                assert curve["n_rows"] == len(samples)
                assert curve["minimum"] == samples.min()
                assert curve["maximum"] == samples.max()
