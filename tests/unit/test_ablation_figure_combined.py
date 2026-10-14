"""Verify aligned comparisons and exact statistics in the combined figure."""

import copy
from itertools import pairwise

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest

from alphanovo.utils.figures.defaults import plot_settings
from experiments.ablations.figures import combined, regimes
from experiments.ablations.figures.shared import panel_style


def _spec(report, cohorts=combined.COHORTS, groups=(), *, absolute=False):
    sources = []
    for panel, _ in cohorts:
        for family, _, _, _ in combined.BLOCKS:
            row = next(row for row in report["rows"] if (row["family"], row["panel"]) == (family, panel))
            sources.append(
                {
                    "panel": panel,
                    "family": family,
                    "draw_size": row["n_groups"],
                    "num_replicates": report["bootstrap"]["replicates"],
                }
            )
    return combined._figure_spec({**report, "sources": sources}, cohorts, groups, absolute=absolute)


def _assert_column_geometry(fig, layout):
    assert layout.width * 25.4 / 72 <= max(plot_settings.preset_sizes.values())
    assert layout.height * 25.4 / 72 <= plot_settings.max_figure_height_mm
    renderer = fig.canvas.get_renderer()
    for group in layout.column_groups:
        heading = next(text for text in fig.texts if text.get_text() == group.label)
        left = fig.axes[group.start].get_window_extent(renderer).x0
        right = fig.axes[group.stop - 1].get_window_extent(renderer).x1
        bounds = heading.get_window_extent(renderer)
        assert bounds.x0 >= left - 1e-10
        assert bounds.x1 <= right + 1e-10
    for ax in fig.axes:
        bounds = [tick.get_window_extent(renderer) for tick in ax.get_xticklabels()]
        assert all(left.x1 < right.x0 for left, right in pairwise(bounds))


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
    return {"rows": records, "pending": pending, "bootstrap": {"replicates": 2000, "seed": 42}}


@pytest.fixture
def synthetic_font(monkeypatch):
    monkeypatch.setattr(panel_style, "assert_manuscript_font", lambda: None)
    monkeypatch.setitem(panel_style.MANUSCRIPT_RCPARAMS, "font.sans-serif", ["DejaVu Sans"])


@pytest.fixture
def absolute_analysis(analysis):
    for record in analysis["rows"]:
        estimate = 60.0 + record.pop("delta_pp") + (1.5 if record["variant"] == "pooled" else 0.0)
        record.pop("lower_pp")
        record.pop("upper_pp")
        record.update(
            recall_percent=estimate,
            lower_percent=estimate - 0.6,
            upper_percent=estimate + 0.4,
            is_reference=record["status"] == "reference",
            status="estimable",
        )
    return analysis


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
            assert (interval.estimate, interval.lower, interval.upper) == (
                source["delta_pp"],
                source["lower_pp"],
                source["upper_pp"],
            )
    assert analysis == original


@pytest.mark.parametrize("pending", [False, True])
def test_massive_training_row_is_optional_and_requires_all_cohorts(analysis, pending):
    assert "massive_deleaked" not in {row.variant for row in combined.select_rows(analysis)}
    for panel, _ in combined.COHORTS:
        if pending:
            analysis["pending"].append({"family": "training", "panel": panel, "variants": ["massive_deleaked"]})
        else:
            source = next(
                row
                for row in analysis["rows"]
                if row["family"] == "training" and row["panel"] == panel and row["variant"] == "rope_off"
            )
            analysis["rows"].append({**source, "variant": "massive_deleaked", "label": "Massive data"})
    rows = combined.select_rows(analysis)
    training = [row for row in rows if row.family == "training"]
    assert training[-1].variant == "massive_deleaked"
    assert training[-1].label == "MassiveKB"
    assert all((interval is None) == pending for interval in training[-1].intervals)
    assert len(rows) == 11
    collection = analysis["pending"] if pending else analysis["rows"]
    collection.pop()
    with pytest.raises(ValueError, match="Unexpected or undeclared"):
        combined.select_rows(analysis)


@pytest.mark.parametrize("absolute", [False, True])
def test_massive_row_draws_with_shared_colour_and_measured_layout(request, synthetic_font, absolute):
    report = request.getfixturevalue("absolute_analysis" if absolute else "analysis")
    for panel, _ in combined.COHORTS:
        source = next(
            row
            for row in report["rows"]
            if row["family"] == "training" and row["panel"] == panel and row["variant"] == "rope_off"
        )
        report["rows"].append({**source, "variant": "massive_deleaked", "label": "Massive data"})
    rows = combined.select_rows(report, absolute=absolute)
    with mpl.rc_context():
        panel_style.apply_panel_style()
        fig = plt.figure()
        try:
            ticks, labels = combined._ticks([interval for row in rows for interval in row.intervals if interval])
            layout = combined._layout(fig, rows, labels, spec=_spec(report, absolute=absolute))
            combined._draw(fig, rows, ticks, labels, layout)
            assert len(layout.row_y) == len(rows)
            for ax in fig.axes:
                point = next(
                    line
                    for line in ax.lines
                    if (line.get_gid() or "").startswith("point-") and "massive_deleaked" in line.get_gid()
                )
                assert point.get_color() == panel_style.ABLATION_COLORS["massive_deleaked"]
        finally:
            plt.close(fig)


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
    assert last.label == "No RoPE or pseudopeaks"


def test_draw_preserves_effects_and_row_alignment_and_never_fabricates_pending_points(analysis, synthetic_font):
    rows = combined.select_rows(analysis)
    with mpl.rc_context():
        panel_style.apply_panel_style()
        fig = plt.figure()
        try:
            ticks, labels = combined._ticks([interval for row in rows for interval in row.intervals if interval])
            layout = combined._layout(fig, rows, labels, spec=_spec(analysis))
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
                    (interval.lower, interval.upper) for interval, _ in expected
                ]
                assert [tuple(line.get_xdata()) for line in points] == [
                    (interval.estimate,) for interval, _ in expected
                ]
                assert [tuple(line.get_ydata()) for line in points] == [(y,) for _, y in expected]
                colours = [panel_style.ablation_color(row.variant, reference=row.is_reference) for row, _ in expected]
                assert [line.get_color() for line in points] == colours
                assert [line.get_color() for line in intervals] == colours
                guides = [line for line in ax.lines if (line.get_gid() or "").startswith("baseline-")]
                assert len(guides) == 1
                assert tuple(guides[0].get_xdata()) == (0.0, 0.0)
                assert not any("rope_off_pseudo_none" in line.get_gid() for line in points)
                assert [text.get_text() for text in ax.texts] == ["Pending"]
            captions = [text.get_text() for text in fig.texts]
            assert "Training" in captions
            assert "Inference" in captions
            assert "Baseline: 5 + 5 beams" in captions
            assert "Baseline: 10 + 10 beams" in captions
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


@pytest.mark.parametrize(
    ("cohorts", "groups"),
    [(regimes.REGIME_COHORTS, regimes.REGIME_GROUPS), (regimes.SPECIES_COHORTS, regimes.SPECIES_GROUPS)],
)
def test_regime_and_species_columns_preserve_intervals_and_share_ordered_group_headings(
    analysis,
    synthetic_font,
    cohorts,
    groups,
):
    template = combined.COHORTS[1][0]
    for index, (panel, _) in enumerate(cohorts[1:], start=1):
        analysis["rows"].extend(
            {**row, "panel": panel, "n_spectra": 2000 + index, "n_groups": 1500 + index}
            for row in list(analysis["rows"])
            if row["panel"] == template
        )
        analysis["pending"].extend(
            {**item, "panel": panel} for item in list(analysis["pending"]) if item["panel"] == template
        )
    rows = combined.select_rows(analysis, cohorts=cohorts)
    with mpl.rc_context():
        panel_style.apply_panel_style()
        fig = plt.figure()
        try:
            ticks, labels = combined._ticks([interval for row in rows for interval in row.intervals if interval])
            layout = combined._layout(fig, rows, labels, spec=_spec(analysis, cohorts, groups))
            combined._draw(fig, rows, ticks, labels, layout)
            fig.canvas.draw()
            panel_style._validate_artists(fig)
            assert len(fig.axes) == len(cohorts)
            for index, ax in enumerate(fig.axes):
                intervals = [line for line in ax.lines if (line.get_gid() or "").startswith("interval-")]
                assert [tuple(line.get_xdata()) for line in intervals] == [
                    (row.intervals[index].lower, row.intervals[index].upper)
                    for row in rows
                    if row.intervals[index] is not None
                ]
                points = [line for line in ax.lines if (line.get_gid() or "").startswith("point-")]
                assert [tuple(line.get_ydata()) for line in points] == [
                    (y,) for row, y in zip(rows, layout.row_y, strict=True) if row.intervals[index] is not None
                ]
            for group in groups:
                heading = next(text for text in fig.texts if text.get_text().replace("\n", " ") == group.label)
                centres = [
                    fig.axes[index].get_position().x0 + fig.axes[index].get_position().width / 2
                    for index in range(group.start, group.stop)
                ]
                assert heading.get_position()[0] == pytest.approx(sum(centres) / len(centres))
            assert layout.width * 25.4 / 72 <= max(plot_settings.preset_sizes.values())
            assert layout.height * 25.4 / 72 <= plot_settings.max_figure_height_mm
        finally:
            plt.close(fig)


def test_column_groups_cannot_omit_or_overlap_species_columns(analysis, synthetic_font):
    rows = combined.select_rows(analysis)
    with mpl.rc_context():
        panel_style.apply_panel_style()
        fig = plt.figure()
        try:
            _, labels = combined._ticks([interval for row in rows for interval in row.intervals if interval])
            with pytest.raises(ValueError, match="partition"):
                combined._layout(
                    fig, rows, labels, spec=_spec(analysis, groups=(combined.ColumnGroup("Missing column", 0, 1),))
                )
        finally:
            plt.close(fig)


@pytest.mark.parametrize(
    ("cohorts", "groups"),
    [(regimes.REGIME_COHORTS, regimes.REGIME_GROUPS), (regimes.SPECIES_COHORTS, regimes.SPECIES_GROUPS)],
)
def test_absolute_views_keep_real_baseline_intervals_with_exact_vertical_caps(
    absolute_analysis, synthetic_font, cohorts, groups
):
    template = combined.COHORTS[1][0]
    for panel, _ in cohorts[1:]:
        absolute_analysis["rows"].extend(
            {**row, "panel": panel} for row in list(absolute_analysis["rows"]) if row["panel"] == template
        )
        absolute_analysis["pending"].extend(
            {**item, "panel": panel} for item in list(absolute_analysis["pending"]) if item["panel"] == template
        )
    source = copy.deepcopy(absolute_analysis)
    rows = combined.select_rows(absolute_analysis, cohorts=cohorts, absolute=True)
    assert len(rows) == 11
    pooled = next(row for row in rows if row.variant == "pooled")
    assert all(interval.is_reference and interval.lower < interval.upper for interval in pooled.intervals)
    with mpl.rc_context():
        panel_style.apply_panel_style()
        fig = plt.figure()
        try:
            ticks, labels = combined._ticks(
                [interval for row in rows for interval in row.intervals if interval], absolute=True
            )
            layout = combined._layout(fig, rows, labels, spec=_spec(absolute_analysis, cohorts, groups, absolute=True))
            combined._draw(fig, rows, ticks, labels, layout)
            fig.canvas.draw()
            panel_style._validate_artists(fig)
            _assert_column_geometry(fig, layout)
            assert "Peptide recall (% of all spectra)" in layout.xlabel
            assert "2,000 samples" in combined._caption(absolute_analysis, absolute=True)
            assert "with replacement" in combined._caption(absolute_analysis, absolute=True)
            assert ticks[0] > 0
            assert ticks[-1] <= 100
            for index, ax in enumerate(fig.axes):
                expected = [row.intervals[index] for row in rows if row.intervals[index] is not None]
                caps = [line for line in ax.lines if (line.get_gid() or "").startswith("caps-")]
                points = [line for line in ax.lines if (line.get_gid() or "").startswith("point-")]
                assert [tuple(line.get_xdata()) for line in caps] == [(row.lower, row.upper) for row in expected]
                assert all(line.get_marker() == "|" for line in caps)
                assert all(line.get_markersize() == np.sqrt(plot_settings.marker_sizes["medium"]) for line in caps)
                assert [tuple(line.get_xdata()) for line in points] == [(row.estimate,) for row in expected]
                guides = [line for line in ax.lines if (line.get_gid() or "").startswith("baseline-")]
                assert len(guides) == 2
                assert [tuple(line.get_xdata()) for line in guides] == [(60.0, 60.0), (61.5, 61.5)]
                assert tuple(guides[0].get_ydata()) == (0, 1)
                assert guides[0].get_linestyle() == "-"
                assert guides[0].get_linewidth() == plot_settings.linewidths["large"]
                assert guides[1].get_linestyle() == "--"
                assert all(line.get_zorder() < points[0].get_zorder() for line in guides)
                intervals = [line for line in ax.lines if (line.get_gid() or "").startswith("interval-")]
                colours = [panel_style.ablation_color(row.variant, reference=row.is_reference) for row in expected]
                assert [line.get_color() for line in points] == colours
                assert [line.get_color() for line in caps] == colours
                assert [line.get_color() for line in intervals] == colours
                assert "bootstrap" not in layout.headings[index].lower()
                assert layout.headings[index] == f"{cohorts[index][1]}\nn = {expected[0].n_spectra:,}"
            assert absolute_analysis == source
        finally:
            plt.close(fig)


@pytest.mark.parametrize("problem", ["structural_zero", "negative_recall", "above_100", "wrong_reference"])
def test_absolute_views_reject_invalid_rates_or_reference_membership(absolute_analysis, problem):
    row = absolute_analysis["rows"][0]
    if problem == "structural_zero":
        row.update(status="reference", recall_percent=0, lower_percent=0, upper_percent=0)
    elif problem == "negative_recall":
        row["recall_percent"] = -1
    elif problem == "above_100":
        row["upper_percent"] = 101
    else:
        row["is_reference"] = False
    with pytest.raises(ValueError):
        combined.select_rows(absolute_analysis, absolute=True)


def test_common_baseline_layout_and_caption_follow_actual_beam_budget(analysis, synthetic_font):
    analysis["direction_total_beams"] = 20
    rows = combined.select_rows(analysis)
    with mpl.rc_context():
        panel_style.apply_panel_style()
        fig = plt.figure()
        try:
            spec = _spec(analysis)
            _, labels = combined._ticks([interval for row in rows for interval in row.intervals if interval])
            layout = combined._layout(fig, rows, labels, spec=spec)
            assert [block["reference"] for block in layout.blocks] == [
                "Baseline: 10 + 10 beams",
                "Baseline: 10 + 10 beams",
                "",
            ]
            assert layout.blocks[-1]["reference_y"] is None
            assert "percentage points" in layout.xlabel
        finally:
            plt.close(fig)
    for absolute in (False, True):
        caption = combined._caption(analysis, absolute=absolute)
        assert "same joint baseline" in caption
        assert "Single-direction inference uses twenty beams" in caption
        assert "five-plus-five" not in caption


def test_common_baseline_absolute_rows_cannot_use_a_different_pooled_reference(absolute_analysis):
    absolute_analysis["direction_total_beams"] = 20
    with pytest.raises(ValueError, match="same joint reference"):
        _spec(absolute_analysis, absolute=True)
    for row in absolute_analysis["rows"]:
        if row["variant"] == "pooled":
            row["recall_percent"] = 60.0
    spec = _spec(absolute_analysis, absolute=True)
    assert spec.direction_total_beams == 20
    pooled = next(row for row in combined.select_rows(absolute_analysis, absolute=True) if row.variant == "pooled")
    assert pooled.label == "Baseline"
