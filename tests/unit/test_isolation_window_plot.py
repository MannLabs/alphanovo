"""Check quantities, denominators and editable geometry of the window comparison."""

import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from alphanovo.utils.figures.defaults import plot_settings
from experiments.ablations.figures.shared import panel_style
from experiments.ablations.isolation_window import plot


@pytest.fixture
def supplied_analysis():
    curves, points = [], []
    for mode in plot.MODES:
        for retained, correct, threshold in [(0, 0, np.inf), (1, 1, 0.5), (2, 1, 0.0), (4, 2, -0.5)]:
            row = {
                "dataset": "Monodelphis_domestica",
                "regime": "nontryptic",
                "mode": mode,
                "threshold": threshold,
                "n_spectra": 5,
                "n_emitted": 4,
                "n_retained": retained,
                "n_correct": correct,
                "precision": correct / retained if retained else np.nan,
                "recall": correct / 5,
                "coverage": retained / 5,
            }
            curves.append(row)
            if threshold <= 0:
                points.append({**row, "operating_point": "score_ge_zero" if threshold == 0 else "all_emitted"})
    return pd.DataFrame(curves), pd.DataFrame(points)


@pytest.fixture
def synthetic_font(monkeypatch):
    monkeypatch.setattr(panel_style, "assert_manuscript_font", lambda: None)
    monkeypatch.setitem(panel_style.MANUSCRIPT_RCPARAMS, "font.sans-serif", ["DejaVu Sans"])


def test_ecdf_retains_signed_tails_and_all_tied_rows():
    x, y = plot._ecdf(np.asarray([-100.0, -0.2, -0.2, 0.0, 0.3, 1000.0]))
    np.testing.assert_array_equal(x, [-100.0, -100.0, -0.2, 0.0, 0.3, 1000.0])
    np.testing.assert_allclose(y, np.asarray([0, 1, 3, 4, 5, 6]) / 6)
    with pytest.raises(ValueError, match="every audited row"):
        plot._ecdf(np.asarray([0.0, np.nan]))


def test_native_curves_keep_negative_scores_and_exact_zero_score_marker(supplied_analysis, synthetic_font):
    curves, points = supplied_analysis
    with mpl.rc_context():
        panel_style.apply_panel_style()
        fig, ax = plot._new_axis("Recall", "Precision")
        try:
            assert plot._draw_pr(ax, curves, points) == []
            for mode in plot.MODES:
                curve = next(line for line in ax.lines if line.get_gid() == f"native-pr-{mode}")
                marker = next(line for line in ax.lines if line.get_gid() == f"score-ge-zero-{mode}")
                np.testing.assert_allclose(curve.get_xdata(), [0.2, 0.2, 0.4])
                np.testing.assert_allclose(curve.get_ydata(), [1, 0.5, 0.5])
                np.testing.assert_allclose(marker.get_xdata(), [0.2])
                np.testing.assert_allclose(marker.get_ydata(), [0.5])
                assert curve.get_color() == marker.get_color() == plot._color(mode)
            assert ax.get_legend() is None
        finally:
            plt.close(fig)


def test_curves_reject_changed_population_between_curves_and_points(supplied_analysis):
    curves, points = supplied_analysis
    points["n_spectra"] = 6
    with pytest.raises(ValueError, match="same positive spectrum denominator"):
        plot._validate_curves(curves, points)


def test_existing_artifacts_are_preserved_before_rendering(supplied_analysis, tmp_path):
    curves, points = supplied_analysis
    existing = tmp_path / "01_monodelphis_domestica_native_pr.svg"
    existing.write_text("prior experiment")
    with pytest.raises(FileExistsError, match="fresh output path"):
        plot.render_precision_recall(curves, points, tmp_path)
    assert existing.read_text() == "prior experiment"
    assert list(tmp_path.iterdir()) == [existing]


def test_undefined_precision_is_not_plotted_as_zero(supplied_analysis, synthetic_font):
    curves, points = supplied_analysis
    selected = (points["mode"] == "ppm") & (points["operating_point"] == "score_ge_zero")
    points.loc[selected, ["n_retained", "n_correct", "recall", "coverage"]] = 0
    points.loc[selected, "precision"] = np.nan
    plot._validate_curves(curves, points)
    with mpl.rc_context():
        panel_style.apply_panel_style()
        fig, ax = plot._new_axis("Recall", "Precision")
        try:
            assert plot._draw_pr(ax, curves, points) == ["50 ppm"]
            assert "score-ge-zero-ppm" not in {line.get_gid() for line in ax.lines}
        finally:
            plt.close(fig)
    points.loc[selected, "precision"] = 0
    with pytest.raises(ValueError, match="must remain undefined"):
        plot._validate_curves(curves, points)


def test_rendered_panels_meet_geometry_editability_and_denominator_requirements(
    supplied_analysis,
    synthetic_font,
    tmp_path,
):
    curves, points = supplied_analysis
    report = plot.render_precision_recall(curves, points, tmp_path)
    panel = report["panels"][0]
    for artifact in [panel, report["legend"]]:
        assert artifact["ink_fraction_x"] >= 0.92
        assert artifact["ink_fraction_y"] >= 0.92
        assert b"/FontFile2" in Path(artifact["files"]["pdf"]).read_bytes()
        root = ET.parse(artifact["files"]["svg"]).getroot()  # noqa: S314 - trusted renderer output
        text = ["".join(element.itertext()) for element in root.findall(".//{http://www.w3.org/2000/svg}text")]
        assert not set("abcdefgh") & set(text)
        assert text
    assert any(np.isclose(panel["width_mm"], width) for width in plot_settings.preset_sizes.values())
    root = ET.parse(panel["files"]["svg"]).getroot()  # noqa: S314 - trusted renderer output
    text = ["".join(element.itertext()) for element in root.findall(".//{http://www.w3.org/2000/svg}text")]
    assert "Precision (correct / retained)" in text
    assert "Recall (correct / all spectra)" in text
    assert "n = 5 spectra" in text
