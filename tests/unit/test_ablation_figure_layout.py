"""Synthetic interval fixtures test layout without choosing a scientific estimator."""

import copy
import xml.etree.ElementTree as ET

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest

from alphanovo.utils.figures.defaults import plot_settings
from experiments.ablations.figures import plot
from experiments.ablations.figures.shared import panel_style


@pytest.fixture
def rows():
    variants = [
        "baseline",
        "rope_off",
        "pseudo_none",
        "rope_off_pseudo_none",
        "loss_ce_only",
        "direction_c_to_n_train",
        "bootstrap_none",
    ]
    return [
        {
            "variant": variant,
            "panel": "Synthetic layout fixture",
            "delta_pp": 0.0 if index == 0 else -float(index),
            "lower_pp": 0.0 if index == 0 else -float(index) - 0.4,
            "upper_pp": 0.0 if index == 0 else -float(index) + 0.3,
            "status": "reference" if index == 0 else "estimable",
            "n_spectra": 9109,
            "n_groups": 7000,
        }
        for index, variant in enumerate(variants)
    ]


@pytest.fixture
def synthetic_font(monkeypatch):
    # Explicit test typography exercises the geometry; publication rendering still requires Arimo.
    monkeypatch.setattr(panel_style, "assert_manuscript_font", lambda: None)
    monkeypatch.setitem(panel_style.MANUSCRIPT_RCPARAMS, "font.sans-serif", ["DejaVu Sans"])


def test_layout_preserves_exact_interval_endpoints_and_one_point_per_model(rows, synthetic_font):
    source = copy.deepcopy(rows)
    rows[1]["delta_pp"] = 0.9
    parsed = plot._rows(rows)
    with mpl.rc_context():
        panel_style.apply_panel_style()
        fig = plt.figure()
        try:
            ticks, tick_labels = plot._ticks(parsed)
            layout = plot._layout(fig, parsed, tick_labels, ("Difference (pp)", "all evaluated spectra"))
            plot._draw(fig, parsed, ticks, tick_labels, layout)
            points = [line for line in fig.axes[0].lines if line.get_gid() and line.get_gid().startswith("point-")]
            assert len(points) == len(rows)
            assert [float(line.get_xdata()[0]) for line in points] == [row["delta_pp"] for row in rows]
            intervals = [line for line in fig.axes[0].lines if (line.get_gid() or "").startswith("interval-")]
            assert [tuple(line.get_xdata()) for line in intervals] == [
                (row["lower_pp"], row["upper_pp"]) for row in rows
            ]
            caps = [line for line in fig.axes[0].lines if (line.get_gid() or "").startswith("caps-")]
            assert [tuple(line.get_xdata()) for line in caps] == [(row["lower_pp"], row["upper_pp"]) for row in rows]
            assert all(line.get_marker() == "|" and line.get_linestyle() == "None" for line in caps)
            assert all(line.get_markersize() == np.sqrt(plot_settings.marker_sizes["medium"]) for line in caps)
            assert all(line.get_markeredgewidth() == plot_settings.linewidths["medium"] for line in caps)
            assert np.array_equal(fig.axes[0].lines[0].get_xdata(), [0, 0])
            assert fig.axes[0].get_legend() is None
        finally:
            plt.close(fig)
    rows[1]["delta_pp"] = source[1]["delta_pp"]
    assert rows == source


def test_emitted_panel_is_compact_unlettered_and_keeps_editable_text(rows, synthetic_font, tmp_path):
    report = plot.render_panels(
        rows,
        tmp_path,
        metric_label="Peptide recall difference vs baseline (pp)",
        denominator_label="all evaluated spectra",
    )
    panel = report["panels"][rows[0]["panel"]]
    assert panel["points"] == 7
    assert panel["ink_fraction_x"] >= 0.92
    assert panel["ink_fraction_y"] >= 0.92
    assert any(np.isclose(panel["width_mm"], width) for width in plot_settings.preset_sizes.values())
    assert panel["height_mm"] <= plot_settings.max_figure_height_mm
    root = ET.parse(panel["files"]["svg"]).getroot()  # noqa: S314 - trusted renderer output
    text = ["".join(element.itertext()) for element in root.findall(".//{http://www.w3.org/2000/svg}text")]
    assert "Baseline" in text
    assert "Denominator: all evaluated spectra" in text
    assert not set("abcdefgh") & set(text)
    assert len([element for element in root.iter() if element.get("id", "").startswith("point-")]) == 7
    with open(panel["files"]["pdf"], "rb") as stream:
        assert b"/FontFile2" in stream.read()


def test_counts_stay_explicit_when_rows_have_different_populations(rows, synthetic_font, tmp_path):
    rows[1]["n_spectra"] = 4000
    rows[1]["n_groups"] = 3000
    report = plot.render_panels(rows, tmp_path, metric_label="Difference (pp)", denominator_label="evaluated spectra")
    root = ET.parse(report["panels"][rows[0]["panel"]]["files"]["svg"]).getroot()  # noqa: S314 - trusted renderer output
    text = ["".join(element.itertext()) for element in root.findall(".//{http://www.w3.org/2000/svg}text")]
    assert "n = 4,000 spectra; g = 3,000 groups" in text
    assert "n = 9,109 spectra; g = 7,000 groups" in text


def test_panels_are_separate_and_no_pending_models_are_fabricated(rows, synthetic_font, tmp_path):
    second = [{**row, "panel": "Other synthetic evaluation"} for row in rows[:2]]
    report = plot.render_panels(
        [*rows, *second], tmp_path, metric_label="Difference (pp)", denominator_label="evaluated spectra"
    )
    assert len(report["panels"]) == 2
    assert report["panels"][second[0]["panel"]]["variants"] == ["baseline", "rope_off"]
    assert report["panels"][second[0]["panel"]]["points"] == 2
    assert report["panels"][second[0]["panel"]]["width_mm"] < report["panels"][rows[0]["panel"]]["width_mm"]


def test_publication_render_fails_loudly_when_required_font_is_missing(rows, tmp_path, monkeypatch):
    def missing_font():
        raise AssertionError("Arimo is not installed")

    monkeypatch.setattr(panel_style, "assert_manuscript_font", missing_font)
    with pytest.raises(AssertionError, match="Arimo"):
        plot.render_panels(rows, tmp_path / "absent", metric_label="Difference (pp)", denominator_label="all spectra")
    assert not (tmp_path / "absent").exists()


@pytest.mark.parametrize("status", ["degenerate", "insufficient_units", "incomplete_support"])
def test_unavailable_interval_has_one_observed_point_and_explicit_label(rows, synthetic_font, tmp_path, status):
    rows[1].update(status=status, lower_pp=float("nan"), upper_pp=float("nan"))
    report = plot.render_panels(rows, tmp_path, metric_label="Difference (pp)", denominator_label="evaluated spectra")
    root = ET.parse(report["panels"][rows[0]["panel"]]["files"]["svg"]).getroot()  # noqa: S314 - trusted renderer output
    identities = {element.get("id") for element in root.iter()}
    text = ["".join(element.itertext()) for element in root.findall(".//{http://www.w3.org/2000/svg}text")]
    assert "point-rope_off" in identities
    assert "interval-rope_off" not in identities
    assert "caps-rope_off" not in identities
    assert "CI unavailable" in text


def test_reference_alias_uses_model_colour_at_zero(rows, synthetic_font):
    rows[0].update(variant="pooled", label="Pooled reference")
    parsed = plot._rows(rows)
    with mpl.rc_context():
        panel_style.apply_panel_style()
        fig = plt.figure()
        try:
            ticks, tick_labels = plot._ticks(parsed)
            layout = plot._layout(fig, parsed, tick_labels, ("Difference (pp)", "evaluated spectra"))
            plot._draw(fig, parsed, ticks, tick_labels, layout)
            reference = next(line for line in fig.axes[0].lines if line.get_gid() == "point-pooled")
            assert reference.get_color() == panel_style.model_color("alphanovo")
            assert list(reference.get_xdata()) == [0.0]
        finally:
            plt.close(fig)


def test_long_component_and_greedy_labels_fit_at_manuscript_size(rows, synthetic_font, tmp_path):
    rows[3]["label"] = "No RoPE or precursor pseudo peaks"
    rows.append({**rows[1], "variant": "greedy", "label": "No beam search (constrained greedy)"})
    report = plot.render_panels(
        rows,
        tmp_path,
        metric_label="Peptide recall difference vs baseline (pp)",
        denominator_label="all evaluated spectra",
    )
    panel = report["panels"][rows[0]["panel"]]
    assert panel["points"] == 8
    assert min(panel["ink_fraction_x"], panel["ink_fraction_y"]) >= 0.92
    assert panel["width_mm"] <= max(plot_settings.preset_sizes.values())


@pytest.mark.parametrize("bad", ["duplicate", "reversed", "nan", "zero_count"])
def test_invalid_intervals_are_rejected_without_rendering(rows, bad):
    if bad == "duplicate":
        rows.append(copy.deepcopy(rows[0]))
    elif bad == "reversed":
        rows[0]["lower_pp"] = 1
    elif bad == "nan":
        rows[0]["delta_pp"] = float("nan")
    else:
        rows[0]["n_spectra"] = 0
    with pytest.raises(ValueError):
        plot._rows(rows)
