"""Verify aligned comparisons and exact statistics in the combined figure."""

import copy

import matplotlib as mpl
import matplotlib.pyplot as plt
import pytest

from experiments.ablations.figures import combined
from experiments.ablations.figures.shared import panel_style


@pytest.fixture
def analysis():
    records, pending = [], []
    for family, _, _, variants in combined.BLOCKS:
        reference = "pooled" if family == "inference/directions" else "baseline"
        for cohort_index, (panel, _) in enumerate(combined.COHORTS):
            for index, variant in enumerate(dict.fromkeys((reference, *variants))):
                if variant == "rope_off_pseudo_none":
                    pending.append({"family": family, "panel": panel, "variants": [variant]})
                    continue
                delta = -(index + cohort_index / 10) if index else 0.0
                records.append(
                    {
                        "family": family,
                        "panel": panel,
                        "variant": variant,
                        "label": variant,
                        "delta_pp": delta,
                        "lower_pp": delta - 0.4 if index else 0.0,
                        "upper_pp": delta + 0.2 if index else 0.0,
                        "status": "estimable" if index else "reference",
                        "n_spectra": 1000 + cohort_index,
                        "n_groups": 900 + cohort_index,
                    }
                )
    return {"rows": records, "pending": pending}


@pytest.fixture
def synthetic_font(monkeypatch):
    monkeypatch.setattr(panel_style, "assert_manuscript_font", lambda: None)
    monkeypatch.setitem(panel_style.MANUSCRIPT_RCPARAMS, "font.sans-serif", ["DejaVu Sans"])


def test_rows_keep_each_family_and_cohort_interval_without_mutating_analysis(analysis):
    original = copy.deepcopy(analysis)
    rows = combined.select_rows(analysis)
    assert len(rows) == 10
    for row in rows:
        for index, interval in enumerate(row.intervals):
            if interval is None:
                assert row.variant == "rope_off_pseudo_none"
                continue
            source = next(
                record
                for record in analysis["rows"]
                if (record["family"], record["variant"], record["panel"])
                == (row.family, row.variant, combined.COHORTS[index][0])
            )
            assert (interval.delta_pp, interval.lower_pp, interval.upper_pp) == (
                source["delta_pp"],
                source["lower_pp"],
                source["upper_pp"],
            )
    assert analysis == original


def test_completed_last_ablation_replaces_pending_in_both_cohorts(analysis):
    for item in analysis["pending"]:
        source = next(
            row
            for row in analysis["rows"]
            if row["family"] == item["family"] and row["panel"] == item["panel"] and row["variant"] == "rope_off"
        )
        analysis["rows"].append({**source, "variant": "rope_off_pseudo_none", "label": "Combined component"})
    analysis["pending"] = []
    last = next(row for row in combined.select_rows(analysis) if row.variant == "rope_off_pseudo_none")
    assert all(interval is not None and interval.ci_available for interval in last.intervals)
    assert last.label == "Combined component"


def test_draw_preserves_effects_and_row_alignment_and_never_fabricates_pending_points(analysis, synthetic_font):
    rows = combined.select_rows(analysis)
    with mpl.rc_context():
        panel_style.apply_panel_style()
        fig = plt.figure()
        try:
            ticks, labels = combined._ticks([interval for row in rows for interval in row.intervals if interval])
            layout = combined._layout(fig, rows, labels)
            combined._draw(fig, rows, ticks, labels, layout)
            assert len(fig.axes) == 2
            for index, ax in enumerate(fig.axes):
                points = [line for line in ax.lines if (line.get_gid() or "").startswith("point-")]
                intervals = [line for line in ax.lines if (line.get_gid() or "").startswith("interval-")]
                expected = [
                    (row.intervals[index], y)
                    for row, y in zip(rows, layout.row_y, strict=True)
                    if row.intervals[index] is not None
                ]
                assert [tuple(line.get_xdata()) for line in intervals] == [
                    (interval.lower_pp, interval.upper_pp) for interval, _ in expected
                ]
                assert [tuple(line.get_xdata()) for line in points] == [
                    (interval.delta_pp,) for interval, _ in expected
                ]
                assert [tuple(line.get_ydata()) for line in points] == [(y,) for _, y in expected]
                assert not any("rope_off_pseudo_none" in line.get_gid() for line in points)
                assert [text.get_text() for text in ax.texts] == ["Pending"]
            captions = [text.get_text() for text in fig.texts]
            assert "Training ablations" in captions
            assert "Inference ablations" in captions
            assert "Decoder selection: reference pooled 5 + 5 beams" in captions
            assert "Beam search: reference joint 10 + 10 beams" in captions
            assert layout.blocks[0]["end"] < layout.blocks[1]["start"]
        finally:
            plt.close(fig)


@pytest.mark.parametrize("problem", ["undeclared", "duplicate", "pending_completed", "population", "reference"])
def test_malformed_or_changed_comparisons_are_rejected(analysis, problem):
    if problem == "undeclared":
        analysis["rows"] = [row for row in analysis["rows"] if row["variant"] != "direction_n_to_c"]
    elif problem == "duplicate":
        analysis["rows"].append(copy.deepcopy(analysis["rows"][0]))
    elif problem == "pending_completed":
        analysis["pending"].append({"family": "training", "panel": combined.COHORTS[0][0], "variants": ["rope_off"]})
    elif problem == "population":
        analysis["rows"][1]["n_spectra"] += 1
    else:
        analysis["rows"][0]["status"] = "estimable"
    with pytest.raises(ValueError):
        combined.select_rows(analysis)
