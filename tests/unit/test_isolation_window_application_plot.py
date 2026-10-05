"""Verify full-population application partitions and editable figure geometry."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.ablations.figures.shared import panel_style
from experiments.ablations.isolation_window import application_plot as plot


@pytest.fixture
def supplied_effects():
    summary, changes = [], []
    for application in plot.APPLICATIONS:
        for point in plot.OPERATING_POINTS:
            counts = dict(zip(plot.STATES, [65, 10, 5, 15, 5], strict=True))
            for mode in plot.MODES:
                retained = counts["both_retained_unchanged"] + counts["both_retained_changed"] + counts[f"{mode}_only"]
                summary.append(
                    {
                        "application": application,
                        "operating_point": point,
                        "mode": mode,
                        "n_spectra": 100,
                        "n_retained": retained,
                        "coverage": retained / 100,
                    }
                )
            for state, count in counts.items():
                changes.append(
                    {
                        "application": application,
                        "operating_point": point,
                        "agreement_definition": "mass_matched",
                        "state": state,
                        "n_spectra": 100,
                        "count": count,
                        "fraction_of_all_spectra": count / 100,
                    }
                )
    return pd.DataFrame(summary), pd.DataFrame(changes)


@pytest.fixture
def synthetic_font(monkeypatch):
    monkeypatch.setattr(panel_style, "assert_manuscript_font", lambda: None)
    monkeypatch.setitem(panel_style.MANUSCRIPT_RCPARAMS, "font.sans-serif", ["DejaVu Sans"])


def test_missing_nonemissions_cannot_silently_shrink_the_plot_population(supplied_effects):
    summary, changes = supplied_effects
    selected = changes.loc[changes["state"] != "neither_retained"]
    with pytest.raises(ValueError, match="all five"):
        plot._validate(summary, selected)


def test_paired_counts_must_agree_across_the_two_input_tables(supplied_effects):
    summary, changes = supplied_effects
    summary.loc[0, "n_retained"] -= 1
    summary.loc[0, "coverage"] -= 0.01
    with pytest.raises(ValueError, match="tables disagree"):
        plot._validate(summary, changes)


def test_denominator_and_existing_artifacts_are_protected(supplied_effects, tmp_path):
    summary, changes = supplied_effects
    changes.loc[0, "n_spectra"] = 99
    with pytest.raises(ValueError, match="spectrum denominator"):
        plot._validate(summary, changes)
    changes.loc[0, "n_spectra"] = 100
    previous = tmp_path / "prediction_changes_score_ge_zero.svg"
    previous.write_text("existing scientific artifact")
    with pytest.raises(FileExistsError, match="fresh output"):
        plot.render_effects(summary, changes, tmp_path)
    assert previous.read_text() == "existing scientific artifact"
    assert list(tmp_path.iterdir()) == [previous]


def test_mass_equivalence_is_selected_independently_of_token_spelling(supplied_effects):
    summary, changes = supplied_effects
    token_rows = changes.copy()
    token_rows["agreement_definition"] = "token_exact"
    token_rows["fraction_of_all_spectra"] = np.nan
    selected = plot._validate(summary, pd.concat([changes, token_rows], ignore_index=True))
    pd.testing.assert_frame_equal(selected.reset_index(drop=True), changes)


def test_figures_keep_five_states_denominators_and_editable_compact_artwork(
    supplied_effects,
    synthetic_font,
    tmp_path,
):
    summary, changes = supplied_effects
    report = plot.render_effects(summary, changes, tmp_path)
    for artifact in [*report["panels"], report["mode_legend"], report["change_legend"]]:
        assert artifact["ink_fraction_x"] >= 0.92
        assert artifact["ink_fraction_y"] >= 0.92
        assert b"/FontFile2" in Path(artifact["files"]["pdf"]).read_bytes()
        root = ET.parse(artifact["files"]["svg"]).getroot()  # noqa: S314 - trusted renderer output
        text = ["".join(element.itertext()) for element in root.findall(".//{http://www.w3.org/2000/svg}text")]
        assert text
        assert not set("abcdefgh") & set(text)
        if Path(artifact["files"]["svg"]).stem.startswith("prediction_changes"):
            assert "Fraction of all spectra (%)" in text
            assert text.count("n = 100 spectra") == len(plot.APPLICATIONS)
            ids = {element.get("id") for element in root.iter()}
            assert {
                f"paired-state-{application}-{state}" for application in plot.APPLICATIONS for state in plot.STATES
            } <= ids
