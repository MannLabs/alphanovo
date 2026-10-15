"""Ensure viewing limits do not alter pooled ECDF populations or probabilities."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from experiments.ablations.figures.shared import panel_style
from experiments.ablations.isolation_window import mass_offset_connected as connected
from experiments.ablations.isolation_window import mass_offset_zoom as zoom
from experiments.ablations.isolation_window.mass_offset_plot import OffsetCurve, OffsetPanel


@pytest.fixture
def pooled_frame():
    frame = pd.DataFrame(
        {
            "observed_offset_th": [-1e-14, 0, 0, 0, 1e-14],
            "raw_monoisotopic_mz_valid": [True, True, False, True, True],
            "raw_monoisotopic_offset_th": [-3.0, -0.1, np.nan, 0.1, 2.0],
            "window_lower_half_width_ppm": [100.0] * 5,
            "window_upper_half_width_ppm": [100.0] * 5,
        }
    )
    for mode in ("window", "ppm"):
        frame[f"{mode}_emitted"] = True
        frame[f"{mode}_predicted_offset_th"] = [-100, -0.2, -0.2, 0.3, 1000]
        frame[f"{mode}_prediction_observed_error_ppm"] = [-1000, -2, -2, 3, 10000]
        frame[f"{mode}_prediction_raw_mono_error_ppm"] = [-1000, -2, np.nan, 3, 10000]
    return frame


@pytest.fixture
def existing_legend(tmp_path):
    root = tmp_path / "existing_legend"
    root.mkdir()
    for extension in ("pdf", "png", "svg"):
        (root / f"mode_legend.{extension}").write_text(f"existing {extension} legend")
    return root


def test_zoom_keeps_tail_rows_in_denominator_and_full_line_data():
    samples = np.asarray([-100.0, -0.2, -0.2, 0.3, 1000.0])
    spec = OffsetPanel(
        "test",
        "Test",
        "Th",
        "Cumulative fraction",
        "",
        (OffsetCurve("test", "Test", samples, "black"),),
        zero_reference=True,
    )
    fig, ax = plt.subplots()
    try:
        (counts,) = zoom._draw_zoom(ax, spec)
        line = next(line for line in ax.lines if line.get_gid() == "ecdf-test")
        assert line.get_xdata().min() == -100.0
        assert line.get_xdata().max() == 1000.0
        assert counts["n_rows"] == 5
        assert counts["n_below_view"] == counts["n_above_view"] == 1
        assert counts["ecdf_at_left"] == 0.2
        assert counts["ecdf_at_right"] == 0.8
        np.testing.assert_array_equal(line.get_ydata(), [0, 0, 0.2, 0.6, 0.8, 1, 1])
        assert ax.get_xlim() == (-1.0, 1.0)
    finally:
        plt.close(fig)


def test_previous_companion_is_preserved(pooled_frame, existing_legend, tmp_path):
    output = tmp_path / "previous"
    output.mkdir()
    previous = output / "predicted_offset_th_zoom.svg"
    previous.write_text("existing scientific artifact")
    with pytest.raises(FileExistsError, match="fresh output"):
        zoom.render_zoom(pooled_frame, output, existing_legend)
    assert previous.read_text() == "existing scientific artifact"
    assert list(output.iterdir()) == [previous]


def test_companions_are_compact_editable_and_reuse_immutable_legend(
    pooled_frame, existing_legend, tmp_path, monkeypatch
):
    monkeypatch.setattr(panel_style, "assert_manuscript_font", lambda: None)
    monkeypatch.setitem(panel_style.MANUSCRIPT_RCPARAMS, "font.sans-serif", ["DejaVu Sans"])
    output = tmp_path / "fresh"
    report = zoom.render_zoom(pooled_frame, output, existing_legend)
    assert report["population_filter"] is report["renormalization"] is None
    assert not list(output.glob("*legend*"))
    for reference in report["mode_legend"].values():
        assert Path(reference["path"]).parent == existing_legend
    for panel in report["panels"]:
        assert panel["ink_fraction_x"] >= 0.92
        assert panel["ink_fraction_y"] >= 0.92
        assert b"/FontFile2" in Path(panel["files"]["pdf"]).read_bytes()
        assert "Context:" in panel["title"] or "Zoom:" in panel["title"]
        assert "Full-population ECDF" in panel["subtitle"]


def test_connected_views_have_editable_boxes_and_preserve_populations(
    pooled_frame, existing_legend, tmp_path, monkeypatch
):
    monkeypatch.setattr(panel_style, "assert_manuscript_font", lambda: None)
    monkeypatch.setitem(panel_style.MANUSCRIPT_RCPARAMS, "font.sans-serif", ["DejaVu Sans"])
    report = connected.render_connected(pooled_frame, tmp_path / "connected", existing_legend)
    assert len(report["panels"]) == 2
    for panel in report["panels"]:
        assert panel["ink_fraction_x"] >= 0.92
        assert panel["ink_fraction_y"] >= 0.92
        svg = Path(panel["files"]["svg"]).read_text()
        assert 'id="zoom-region-box"' in svg
        assert 'id="zoom-connector-0"' in svg
        assert 'id="zoom-connector-1"' in svg
        assert "ECDF denominator unchanged" in svg
        assert panel["curves"][0]["n_rows"] == (5 if panel["quantity"] == "predicted_offset_th" else 4)
