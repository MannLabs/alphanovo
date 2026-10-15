"""Paired effects preserve supplied intervals, exact states and manuscript artwork."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib import font_manager

from alphanovo.utils.figures.fonts import MANUSCRIPT_FONT_FAMILY
from experiments.ablations.isolation_window import effect_plot as plot


@pytest.fixture
def supplied_effects():
    spectra, differences = [], []
    for dataset, (_name, _role, regime) in plot.COHORTS.items():
        spectra.extend(
            {
                "dataset": dataset,
                "spec_idx": index,
                "ppm_score": [1.0, 0.5, -0.3, np.nan][index],
                "window_score": [1.0, 1.0, 1.0, np.nan][index],
                "ppm_emitted": index < 3,
                "window_emitted": index < 3,
                "ppm_correct": index in (0, 2),
                "window_correct": index in (0, 1),
            }
            for index in range(4)
        )
        for point in plot.POINTS:
            for metric in ("recall", "precision"):
                delta = 0 if point == "all_emitted" else 25 if metric == "recall" else 100 / 6
                differences.append(
                    {
                        "dataset": dataset,
                        "regime": regime,
                        "operating_point": point,
                        "metric": metric,
                        "delta_pp": delta,
                        "lower_pp": delta - 2,
                        "upper_pp": delta + 2,
                        "status": "estimable",
                        "undefined_replicates": 0,
                        "n_spectra": 4,
                    }
                )
    return pd.DataFrame(differences), pd.DataFrame(spectra)


def test_paired_correctness_retains_negatives_and_empty_rows(supplied_effects):
    differences, spectra = supplied_effects
    transitions = plot.correctness_transitions(spectra)
    all_rows = transitions.loc[transitions.operating_point == "all_emitted"]
    assert all_rows[["both_correct", "window_gain", "window_loss", "neither_correct"]].eq(1).all().all()
    zero_rows = transitions.loc[transitions.operating_point == "score_ge_zero"]
    assert zero_rows.window_gain.eq(1).all()
    assert zero_rows.window_loss.eq(0).all()
    assert zero_rows.neither_correct.eq(2).all()
    assert transitions.n_spectra.eq(4).all()
    pd.testing.assert_frame_equal(plot.validate_effects(differences, transitions), differences)


def test_source_coverage_and_supplied_effects_cannot_drift(supplied_effects):
    differences, spectra = supplied_effects
    with pytest.raises(ValueError, match="unique"):
        plot.correctness_transitions(pd.concat([spectra, spectra.iloc[:1]]))
    differences.loc[0, "delta_pp"] += 0.1
    transitions = plot.correctness_transitions(spectra)
    with pytest.raises(ValueError, match="gains/losses"):
        plot.validate_effects(differences, transitions)


def test_unavailable_intervals_are_not_fabricated(supplied_effects):
    differences, spectra = supplied_effects
    differences.loc[1, ["lower_pp", "upper_pp"]] = np.nan
    differences.loc[1, "status"] = "undefined_precision_replicates"
    differences.loc[1, "undefined_replicates"] = 12
    validated = plot.validate_effects(differences, plot.correctness_transitions(spectra))
    assert validated.loc[1, ["lower_pp", "upper_pp"]].isna().all()


def test_existing_effect_outputs_remain_byte_identical(supplied_effects, tmp_path):
    previous = tmp_path / "previous.svg"
    previous.write_text("immutable")
    with pytest.raises(FileExistsError):
        plot.render_effects(*supplied_effects, tmp_path)
    assert list(tmp_path.iterdir()) == [previous]
    assert previous.read_text() == "immutable"


@pytest.mark.skipif(
    not any(font.name == MANUSCRIPT_FONT_FAMILY for font in font_manager.fontManager.ttflist),
    reason="System-installed Arimo required for manuscript geometry",
)
def test_arimo_panels_keep_counts_editable_text_and_measured_geometry(supplied_effects, tmp_path):
    report = plot.render_effects(*supplied_effects, tmp_path / "effects")
    assert report["new_bootstrap"] is False
    assert len(report["panels"]) == 4
    for artifact in [*report["panels"], report["point_legend"], report["gain_loss_legend"]]:
        assert artifact["ink_fraction_x"] >= 0.92
        assert artifact["ink_fraction_y"] >= 0.92
        assert artifact["width_mm"] <= 183
        assert artifact["height_mm"] <= 170
        assert b"/FontFile2" in Path(artifact["files"]["pdf"]).read_bytes()
        root = ET.parse(artifact["files"]["svg"]).getroot()  # noqa: S314 - trusted renderer output
        labels = ["".join(element.itertext()) for element in root.findall(".//{http://www.w3.org/2000/svg}text")]
        assert labels
        assert not set("abcdefgh") & set(labels)
        if "metric" in artifact or "operating_point" in artifact:
            assert labels.count("n = 4 spectra") == len(plot.COHORTS)
        if "operating_point" in artifact:
            assert "n = 1" in labels
