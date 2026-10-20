"""Draw the canonical species forest panels from supplied ablation intervals."""

import json
from dataclasses import asdict, dataclass, replace
from itertools import pairwise
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.text import Text

from alphanovo.utils.figures.defaults import plot_settings
from experiments.ablations.figures.intervals import IntervalRow, _rows, _text_size, _ticks, _wrap
from experiments.ablations.figures.shared import panel_style
from experiments.ablations.run import validate_output_root

MASSIVE_VARIANT = "massive_deleaked"
BLOCKS = (
    (
        "training",
        "Training",
        "Baseline: 10 + 10 beams",
        (
            "baseline",
            "rope_off",
            "pseudo_none",
            "rope_off_pseudo_none",
            "loss_ce_only",
            "direction_c_to_n_train",
            "bootstrap_none",
        ),
    ),
    (
        "inference/directions",
        "Inference",
        "Baseline: 5 + 5 beams",
        ("direction_n_to_c", "direction_c_to_n"),
    ),
    (
        "inference/beam_search",
        "",
        "Baseline: 10 + 10 beams",
        ("no_beam_search",),
    ),
)
ABSOLUTE_BLOCKS = (
    (BLOCKS[0][0], BLOCKS[0][1], "10 beams/decoder", BLOCKS[0][3]),
    (
        BLOCKS[1][0],
        BLOCKS[1][1],
        "10 beams total",
        ("pooled", *BLOCKS[1][3]),
    ),
    (BLOCKS[2][0], BLOCKS[2][1], "Baseline: 20 beams", BLOCKS[2][3]),
)
COMPACT_LABELS = {
    "baseline": "Baseline",
    "rope_off": "No RoPE",
    "pseudo_none": "No pseudopeaks",
    "rope_off_pseudo_none": "No RoPE or pseudopeaks",
    "loss_ce_only": "CE only",
    "direction_c_to_n_train": "C→N only",
    "bootstrap_none": "No data expansion",
    "peaks_200": "200 peaks",
    "massive_deleaked": "MassiveKB",
    "direction_n_to_c": "N→C only",
    "direction_c_to_n": "C→N only",
    "pooled": "Pooled",
    "no_beam_search": "No beam search",
}


@dataclass(frozen=True)
class DisplayRow:
    """An aligned component row with its original cohort-specific estimates."""

    family: str
    variant: str
    label: str
    intervals: tuple[IntervalRow, ...]


@dataclass(frozen=True)
class ColumnGroup:
    """A shared heading spanning an ordered, half-open range of cohort columns."""

    label: str
    start: int
    stop: int


@dataclass(frozen=True)
class FigureSpec:
    """Column headings, sampling annotations, and supplied baseline estimates."""

    cohorts: tuple[tuple[str, str], ...]
    column_groups: tuple[ColumnGroup, ...]
    bootstrap_replicates: int
    bootstrap_sizes: tuple[int, ...]
    baselines: dict[str, tuple[float, ...]]
    direction_total_beams: int


@dataclass(frozen=True)
class ForestLayout:
    """Measured physical geometry in points for the selected result columns."""

    width: float
    height: float
    left: float
    column_width: float
    column_gap: float
    bottom: float
    plot_height: float
    row_y: tuple[float, ...]
    blocks: tuple[dict, ...]
    headings: tuple[str, ...]
    heading_height: float
    xlabel: str
    column_groups: tuple[ColumnGroup, ...]
    group_height: float
    absolute: bool


def _validate_family(parsed: dict, family: str, variants: tuple[str, ...], cohorts: tuple) -> None:
    reference_variant = "pooled" if family == "inference/directions" else "baseline"
    expected = set(variants) | {reference_variant}
    for panel, _ in cohorts:
        supplied = {key[2] for key in parsed if key[:2] == (family, panel)}
        if supplied != expected:
            raise ValueError(f"Unexpected or undeclared ablations for {family}, {panel}: {supplied ^ expected}.")
        if not parsed[(family, panel, reference_variant)].is_reference:
            raise ValueError("Each comparison family requires its declared reference.")
        if any(
            row.is_reference and variant != reference_variant
            for (row_family, row_panel, variant), row in parsed.items()
            if (row_family, row_panel) == (family, panel)
        ):
            raise ValueError("A comparison family must identify only its declared reference.")


def _display_label(intervals: tuple, variant: str) -> str:
    labels = {row.label for row in intervals}
    if len(labels) > 1:
        raise ValueError("A component must have the same label in every cohort.")
    return COMPACT_LABELS[variant]


def select_rows(report: dict, *, cohorts: tuple[tuple[str, str], ...], absolute: bool = False) -> list[DisplayRow]:
    """Align the completed effects for the declared cohort columns.

    Parameters
    ----------
    report : dict
        Completed analysis report with interval rows.
    cohorts : tuple of tuple of str
        Explicit source panel names and their ordered display titles.
    absolute : bool
        Select absolute percent recall and include the pooled decoder baseline.

    Returns
    -------
    list of DisplayRow
        All declared ablations in their canonical display order.
    """
    if not report["complete"] or report["pending"]:
        raise ValueError("Canonical figures require every declared comparison to be complete.")
    if not 2 <= len(cohorts) <= 5 or len({panel for panel, _ in cohorts}) != len(cohorts):
        raise ValueError("Declare between two and five unique cohort columns.")
    parsed = {}
    blocks = ABSOLUTE_BLOCKS if absolute else BLOCKS
    declared_training = {row["variant"] for row in report["rows"] if row["family"] == "training"}
    additions = tuple(variant for variant in ("peaks_200", "massive_deleaked") if variant in declared_training)
    family, heading, reference, variants = blocks[0]
    blocks = ((family, heading, reference, (*variants, *additions)), *blocks[1:])
    for family, _, _, _ in blocks:
        records = [row for row in report["rows"] if row["family"] == family]
        parsed.update({(family, row.panel, row.variant): row for row in _rows(records, absolute=absolute)})
    selected = []
    for family, _, _, variants in blocks:
        _validate_family(parsed, family, variants, cohorts)
        for variant in variants:
            intervals = tuple(parsed[(family, panel, variant)] for panel, _ in cohorts)
            label = _display_label(intervals, variant)
            if variant == "pooled" and report.get("direction_total_beams", 10) == 20:
                label = "Baseline"
            selected.append(DisplayRow(family, variant, label, intervals))
    for index, (panel, _) in enumerate(cohorts):
        counts = {(row.intervals[index].n_spectra, row.intervals[index].n_groups) for row in selected}
        if len(counts) != 1:
            raise ValueError(f"All comparisons in {panel} must use the same spectrum and backbone population.")
    return selected


def _figure_spec(report: dict, cohorts: tuple, groups: tuple, *, absolute: bool) -> FigureSpec:
    replicates = report["bootstrap"]["replicates"]
    if not isinstance(replicates, int) or isinstance(replicates, bool) or replicates < 2:
        raise ValueError("Supply the actual positive bootstrap replicate count.")
    sizes, baselines = [], {}
    families = {family for family, _, _, _ in BLOCKS}
    for panel, _ in cohorts:
        sources = [source for source in report["sources"] if source["panel"] == panel]
        if len(sources) != len(families) or {source["family"] for source in sources} != families:
            raise ValueError(f"Every comparison family needs bootstrap metadata in {panel}.")
        draw_sizes = {source["draw_size"] for source in sources}
        if len(draw_sizes) != 1 or any(source["num_replicates"] != replicates for source in sources):
            raise ValueError(f"Bootstrap sizes and replicate counts must agree across families in {panel}.")
        size = next(iter(draw_sizes))
        counts = {row["n_groups"] for row in report["rows"] if row["panel"] == panel}
        if counts != {size}:
            raise ValueError(f"Bootstrap draws must retain the full observed backbone count in {panel}.")
        sizes.append(size)
    key = "recall_percent" if absolute else "delta_pp"
    for family in families:
        reference = "pooled" if family == "inference/directions" else "baseline"
        baselines[family] = tuple(
            float(
                next(
                    row[key]
                    for row in report["rows"]
                    if (row["family"], row["panel"], row["variant"]) == (family, panel, reference)
                )
            )
            for panel, _ in cohorts
        )
    if baselines["training"] != baselines["inference/beam_search"]:
        raise ValueError("Training and beam-search rows require the same joint baseline for a shared guide.")
    direction_beams = report.get("direction_total_beams", 10)
    if direction_beams not in (10, 20):
        raise ValueError("Declare the measured direction beam budget.")
    if direction_beams == 20 and baselines["training"] != baselines["inference/directions"]:
        raise ValueError("Common-baseline direction rows require the same joint reference.")
    return FigureSpec(cohorts, groups, replicates, tuple(sizes), baselines, direction_beams)


def _headings(rows: list[DisplayRow], spec: FigureSpec) -> tuple[str, ...]:
    headings = []
    for index, (_, title) in enumerate(spec.cohorts):
        interval = rows[0].intervals[index]
        headings.append(f"{title}\nn = {interval.n_spectra:,}")
    return tuple(headings)


def _bands(
    fig: Figure, rows: list[DisplayRow], blocks_spec: tuple, baselines: dict
) -> tuple[float, tuple[float, ...], tuple[dict, ...]]:
    small, medium = plot_settings.font_sizes["small"], plot_settings.axes["tick_size"]
    gap = small / 2
    cursor, offsets, blocks = 0.0, [], []
    for family, heading, reference, _ in blocks_spec:
        if blocks:
            cursor += gap * 2
        heading_y = None
        if heading:
            height = _text_size(fig, heading, plot_settings.axes["title_size"])[1]
            heading_y = cursor + height / 2
            cursor += height + gap
        reference_y = None
        if reference:
            reference_height = _text_size(fig, reference, small)[1]
            reference_y = cursor + reference_height / 2
            cursor += reference_height + gap
        start = cursor
        for row in (row for row in rows if row.family == family):
            row_height = max(_text_size(fig, row.label, medium)[1], np.sqrt(plot_settings.marker_sizes["small"])) + gap
            if any(not interval.ci_available for interval in row.intervals):
                row_height += _text_size(fig, "CI unavailable", small)[1] + gap
            offsets.append(cursor + row_height / 2)
            cursor += row_height
        blocks.append(
            {
                "family": family,
                "heading": heading,
                "heading_y": heading_y,
                "reference": reference,
                "reference_y": reference_y,
                "start": start,
                "end": cursor,
                "baseline_estimates": baselines[family],
            }
        )
    return cursor, tuple(cursor - offset for offset in offsets), tuple(blocks)


def _group_minimum(fig: Figure, groups: tuple[ColumnGroup, ...], n_columns: int, gap: float) -> float:
    if not groups:
        return 0.0
    coverage = [index for group in groups for index in range(group.start, group.stop)]
    if coverage != list(range(n_columns)) or any(
        not group.label.strip() or not 0 <= group.start < group.stop <= n_columns for group in groups
    ):
        raise ValueError("Column headings must partition the ordered cohort columns exactly.")
    return max(
        (
            max(_text_size(fig, word, plot_settings.axes["title_size"])[0] for word in group.label.split())
            - (group.stop - group.start - 1) * gap
        )
        / (group.stop - group.start)
        for group in groups
    )


def _wrap_group_headings(
    fig: Figure, groups: tuple[ColumnGroup, ...], column_width: float, gap: float
) -> tuple[ColumnGroup, ...]:
    assert column_width > 0
    assert gap >= 0
    return tuple(
        ColumnGroup(
            _wrap(
                fig,
                group.label,
                plot_settings.axes["title_size"],
                (group.stop - group.start) * column_width + (group.stop - group.start - 1) * gap,
            ),
            group.start,
            group.stop,
        )
        for group in groups
    )


def _layout(
    fig: Figure,
    rows: list[DisplayRow],
    tick_labels: tuple[str, ...],
    *,
    spec: FigureSpec,
) -> ForestLayout:
    assert rows
    absolute = rows[0].intervals[0].absolute
    cohorts, column_groups = spec.cohorts, spec.column_groups
    small, medium = plot_settings.font_sizes["small"], plot_settings.axes["tick_size"]
    pad, gap = plot_settings.linewidths["large"], small / 2
    headings = _headings(rows, spec)
    label_sizes = [_text_size(fig, row.label, medium) for row in rows]
    tick_sizes = [_text_size(fig, text, medium) for text in tick_labels]
    tick_width = sum((left[0] + right[0]) / 2 + gap for left, right in pairwise(tick_sizes))
    heading_sizes = [_text_size(fig, text, small) for text in headings]
    column_gap = tick_sizes[0][0] / 2 + tick_sizes[-1][0] / 2 + gap
    left = pad + max(size[0] for size in label_sizes) + gap
    right = pad + tick_sizes[-1][0] / 2
    column_min = max(
        tick_width, *(size[0] for size in heading_sizes), _group_minimum(fig, column_groups, len(cohorts), column_gap)
    )
    required = (left + len(cohorts) * column_min + (len(cohorts) - 1) * column_gap + right) * 25.4 / 72
    widths = sorted(set(plot_settings.preset_sizes.values()))
    selected = next((width for width in widths if width >= required), None)
    if selected is None:
        raise ValueError("Combined ablation labels exceed the maximum manuscript width.")
    width = selected * 72 / 25.4
    column_width = (width - left - right - (len(cohorts) - 1) * column_gap) / len(cohorts)
    column_groups = _wrap_group_headings(fig, column_groups, column_width, column_gap)
    measure = (
        "Peptide recall (% of all spectra)"
        if absolute
        else "Peptide recall difference (percentage points; all spectra)"
    )
    xlabel = _wrap(fig, measure, plot_settings.axes["label_size"], width - 2 * pad)
    tick_band = mpl.rcParams["xtick.major.size"] + mpl.rcParams["xtick.major.pad"] + max(s[1] for s in tick_sizes)
    bottom = pad + _text_size(fig, xlabel, plot_settings.axes["label_size"])[1] + gap + tick_band
    block_spec = ABSOLUTE_BLOCKS if absolute else BLOCKS
    if spec.direction_total_beams == 20:
        block_spec = tuple(
            (family, heading, "" if family == "inference/beam_search" else "Baseline: 10 + 10 beams", variants)
            for family, heading, _, variants in block_spec
        )
    cursor, offsets, blocks = _bands(fig, rows, block_spec, spec.baselines)
    heading_height = max(size[1] for size in heading_sizes)
    group_height = max(
        (_text_size(fig, group.label, plot_settings.axes["title_size"])[1] for group in column_groups), default=0.0
    )
    height = bottom + cursor + gap + heading_height + pad + (group_height + gap if column_groups else 0)
    if height * 25.4 / 72 > plot_settings.max_figure_height_mm:
        raise ValueError("Combined ablations exceed the manuscript height limit.")
    return ForestLayout(
        width,
        height,
        left,
        column_width,
        column_gap,
        bottom,
        cursor,
        offsets,
        blocks,
        headings,
        heading_height,
        xlabel,
        column_groups,
        group_height,
        absolute,
    )


def _draw_interval(ax: Axes, row: DisplayRow, index: int, y: float, ticks: np.ndarray) -> None:
    interval = row.intervals[index]
    identity = f"{index}-{row.family.replace('/', '-')}-{row.variant}"
    color = panel_style.ablation_color(row.variant, reference=interval.is_reference)
    if interval.ci_available:
        panel_style.draw_interval(ax, (interval.lower, interval.upper), y, color=color, identity=identity)
    else:
        ax.text(
            (ticks[0] + ticks[-1]) / 2,
            y - plot_settings.font_sizes["small"] / 2,
            "CI unavailable",
            ha="center",
            va="top",
            fontsize=plot_settings.font_sizes["small"],
            color=panel_style.GT_COLOR,
        )
    (point,) = ax.plot(
        [interval.estimate],
        [y],
        linestyle="none",
        color=color,
        marker=panel_style.model_marker("alphanovo"),
        markersize=np.sqrt(plot_settings.marker_sizes["small"]),
        markeredgewidth=plot_settings.linewidths["small"],
    )
    point.set_gid(f"point-{identity}")


def _draw_baselines(ax: Axes, layout: ForestLayout, index: int) -> None:
    joint = layout.blocks[0]["baseline_estimates"][index]
    line = ax.axvline(
        joint,
        color=panel_style.BASELINE_GUIDE_COLOR,
        linestyle="-",
        linewidth=plot_settings.linewidths["large"],
        zorder=1,
    )
    line.set_gid(f"baseline-{index}-joint")
    block = layout.blocks[1]
    pooled = block["baseline_estimates"][index]
    if pooled != joint:
        (line,) = ax.plot(
            [pooled, pooled],
            [layout.plot_height - block["end"], layout.plot_height - block["start"]],
            color=panel_style.BASELINE_GUIDE_COLOR,
            linestyle="--",
            linewidth=plot_settings.linewidths["medium"],
            zorder=1,
        )
        line.set_gid(f"baseline-{index}-inference-directions")


def _inset_tick_labels(labels: list[Text]) -> None:
    labels[0].set_horizontalalignment("left")
    labels[-1].set_horizontalalignment("right")


def _draw_column(
    fig: Figure,
    rows: list[DisplayRow],
    axis_ticks: tuple[np.ndarray, tuple[str, ...]],
    layout: ForestLayout,
    index: int,
) -> None:
    ticks, tick_labels = axis_ticks
    left = layout.left + index * (layout.column_width + layout.column_gap)
    gap = plot_settings.font_sizes["small"] / 2
    ax = fig.add_axes(
        [
            left / layout.width,
            layout.bottom / layout.height,
            layout.column_width / layout.width,
            layout.plot_height / layout.height,
        ]
    )
    ax.set_xlim(ticks[0], ticks[-1])
    ax.set_ylim(0, layout.plot_height)
    ax.set_xticks(ticks, tick_labels, fontsize=plot_settings.axes["tick_size"])
    if layout.absolute:
        _inset_tick_labels(ax.get_xticklabels())
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    _draw_baselines(ax, layout, index)
    for row, y in zip(rows, layout.row_y, strict=True):
        _draw_interval(ax, row, index, y, ticks)
    fig.text(
        (left + layout.column_width / 2) / layout.width,
        (layout.bottom + layout.plot_height + gap + layout.heading_height) / layout.height,
        layout.headings[index],
        ha="center",
        va="top",
        fontsize=plot_settings.font_sizes["small"],
    )


def _draw_group_headings(fig: Figure, layout: ForestLayout) -> None:
    pad, gap = plot_settings.linewidths["large"], plot_settings.font_sizes["small"] / 2
    for group in layout.column_groups:
        left = layout.left + group.start * (layout.column_width + layout.column_gap)
        right = layout.left + group.stop * (layout.column_width + layout.column_gap) - layout.column_gap
        fig.text(
            (left + right) / 2 / layout.width,
            (layout.height - pad) / layout.height,
            group.label,
            ha="center",
            va="top",
            fontsize=plot_settings.axes["title_size"],
        )
        y = (layout.height - pad - layout.group_height - gap / 2) / layout.height
        fig.add_artist(
            Line2D(
                [left / layout.width, right / layout.width],
                [y] * 2,
                transform=fig.transFigure,
                color=panel_style.GT_COLOR,
                linewidth=plot_settings.linewidths["small"],
            )
        )


def _draw(
    fig: Figure, rows: list[DisplayRow], ticks: np.ndarray, tick_labels: tuple[str, ...], layout: ForestLayout
) -> None:
    fig.set_size_inches(layout.width / 72, layout.height / 72)
    pad, gap = plot_settings.linewidths["large"], plot_settings.font_sizes["small"] / 2
    for index in range(len(layout.headings)):
        _draw_column(fig, rows, (ticks, tick_labels), layout, index)
    _draw_group_headings(fig, layout)
    for row, y in zip(rows, layout.row_y, strict=True):
        fig.text(
            pad / layout.width,
            (layout.bottom + y) / layout.height,
            row.label,
            va="center",
            fontsize=plot_settings.axes["tick_size"],
        )
    for block in layout.blocks:
        if block["heading_y"] is not None:
            fig.text(
                pad / layout.width,
                (layout.bottom + layout.plot_height - block["heading_y"]) / layout.height,
                block["heading"],
                va="center",
                fontsize=plot_settings.axes["title_size"],
                fontweight="bold",
            )
        if block["reference_y"] is not None:
            fig.text(
                pad / layout.width,
                (layout.bottom + layout.plot_height - block["reference_y"]) / layout.height,
                block["reference"],
                va="center",
                fontsize=plot_settings.font_sizes["small"],
            )
    separation = layout.bottom + layout.plot_height - layout.blocks[1]["heading_y"] + gap
    separation += _text_size(fig, layout.blocks[1]["heading"], plot_settings.axes["title_size"])[1] / 2
    fig.add_artist(
        Line2D(
            [pad / layout.width, (layout.width - pad) / layout.width],
            [separation / layout.height] * 2,
            transform=fig.transFigure,
            color=panel_style.GT_COLOR,
            linewidth=plot_settings.linewidths["small"],
        )
    )
    columns_width = len(layout.headings) * layout.column_width + (len(layout.headings) - 1) * layout.column_gap
    fig.text(
        (layout.left + columns_width / 2) / layout.width,
        pad / layout.height,
        layout.xlabel,
        ha="center",
        va="bottom",
        fontsize=plot_settings.axes["label_size"],
    )


def _caption(report: dict, *, absolute: bool) -> str:
    measurement = (
        "Absolute peptide recall (%) on the displayed validation and test cohorts. Baselines have their own "
        "empirical sampling intervals. Training ablations use ten beams per available decoder; the joint baseline "
        "has twenty total and the C-to-N-only training model has ten total. Decoder selection uses ten total beams: "
        "five per direction for the pooled baseline or ten for either single direction. "
        if absolute
        else "Peptide recall differences (percentage points) on the displayed validation and test cohorts. "
        "Training ablations and no-beam inference are relative to the joint baseline with ten beams per decoder; "
        "the C-to-N-only training model has ten total beams. Decoder selection uses ten total beams relative to "
        "the pooled five-plus-five reference. "
    )
    guides = (
        "Solid vertical lines mark joint baseline recall; decoder-selection rows also show a dashed guide at "
        "the pooled baseline when it differs. "
        if absolute
        else "Vertical lines mark zero difference from each comparison family's reference. "
        "The baseline point is structurally zero because it is compared with itself. "
    )
    if report.get("direction_total_beams", 10) == 20:
        measurement = (
            "Absolute peptide recall (%) on the displayed validation and test cohorts. "
            "Baselines have their own empirical sampling intervals. "
            if absolute
            else "Peptide recall differences (percentage points) on the displayed validation and test cohorts. "
        ) + (
            "All comparisons use the same joint baseline with ten beams per decoder (twenty total). "
            "Single-direction inference uses twenty beams. Training ablations use ten beams per available "
            "decoder, so the C-to-N-only training model has ten total. "
        )
        if absolute:
            guides = "Solid vertical lines mark the common joint baseline recall. "
    peak_limit = (
        "The 200-peak model was trained and evaluated with at most 200 peaks per spectrum; "
        "the reference and other ablations retain 800 peaks. "
        if any(row["variant"] == "peaks_200" for row in report["rows"])
        else ""
    )
    return (
        measurement
        + peak_limit
        + "No-beam inference uses constrained greedy decoding in both directions. "
        + guides
        + "Baselines are black; colours identify ablations consistently across cohorts. "
        "Peptide matches retain the recorded score >= 0 rule, with all evaluated spectra in the denominator. "
        "Paired 95% confidence intervals resample the full observed number of "
        "unmodified, I/L-normalized peptide-backbone clusters with replacement and retain spectrum weighting. "
        "Vertical end caps mark the exact interval endpoints. "
        "Every bootstrap sample draws the full observed number of backbone clusters with replacement; "
        "the resulting spectrum count varies between samples. "
        f"The analysis uses {report['bootstrap']['replicates']:,} samples and seed {report['bootstrap']['seed']}. "
        "Intervals are conditional on fixed checkpoints and do not estimate training-seed variability. "
        "CE denotes cross-entropy, pseudopeaks are precursor pseudopeaks, and data expansion is training-data expansion. "
        "\n"
    )


def _strip_geometry(
    fig: Figure, layout: ForestLayout, rows: list[DisplayRow]
) -> tuple[ForestLayout, float, float, tuple[float, float]]:
    gap = plot_settings.font_sizes["small"] / 2
    row_height = _text_size(fig, COMPACT_LABELS[MASSIVE_VARIANT], plot_settings.axes["tick_size"])[1]
    row_height += gap
    tick_height = mpl.rcParams["xtick.major.size"] + mpl.rcParams["xtick.major.pad"]
    tick_height += _text_size(fig, "0", plot_settings.axes["tick_size"])[1]
    extra = row_height + 2 * tick_height + 2 * gap
    boundary = layout.plot_height - layout.blocks[0]["end"]
    blocks = []
    for block in layout.blocks:
        adjusted = dict(block)
        if block["family"] != "training":
            for key in ("start", "end", "reference_y", "heading_y"):
                if adjusted[key] is not None:
                    adjusted[key] += extra
        blocks.append(adjusted)
    offsets = tuple(y + extra if row.family == "training" else y for row, y in zip(rows, layout.row_y, strict=True))
    expanded = replace(
        layout,
        height=layout.height + extra,
        plot_height=layout.plot_height + extra,
        row_y=offsets,
        blocks=tuple(blocks),
    )
    assert expanded.height > layout.height
    assert expanded.height * 25.4 / 72 <= plot_settings.max_figure_height_mm
    bottom = layout.bottom + boundary + tick_height + gap
    return expanded, row_height, bottom, (boundary, boundary + extra)


def _separate_training_axis(
    fig: Figure, layout: ForestLayout, ticks: list, labels: tuple[str, ...], band: tuple[float, float]
) -> None:
    for ax in fig.axes:
        ax.axhspan(*band, color="white", zorder=2)
        training_axis = ax.secondary_xaxis(band[1] / layout.plot_height)
        training_axis.set_alignment("bottom")
        training_axis.set_zorder(4)
        training_axis.set_xticks(ticks, labels, fontsize=plot_settings.axes["tick_size"])
        training_axis.set_gid("training-component-scale")


def _draw_strip(fig: Figure, row: DisplayRow, layout: ForestLayout, bottom: float, height: float) -> list[float]:
    intervals = row.intervals
    if any(interval.estimate > 0 or (interval.ci_available and interval.upper > 0) for interval in intervals):
        raise ValueError("The negative-only massive-data axis cannot display positive effects.")
    ticks, labels = _ticks(intervals)
    labels = tuple(label for tick, label in zip(ticks, labels, strict=True) if tick <= 0)
    ticks = ticks[ticks <= 0]
    for index in range(len(row.intervals)):
        left = layout.left + index * (layout.column_width + layout.column_gap)
        ax = fig.add_axes(
            [left / layout.width, bottom / layout.height, layout.column_width / layout.width, height / layout.height]
        )
        ax.set_gid(f"separate-scale-{index}-{MASSIVE_VARIANT}")
        ax.set_xlim(ticks[0], ticks[-1])
        ax.set_ylim(0, height)
        ax.set_xticks(ticks, labels, fontsize=plot_settings.axes["tick_size"])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.axvline(0, color=panel_style.BASELINE_GUIDE_COLOR, linewidth=plot_settings.linewidths["large"])
        _draw_interval(ax, row, index, height / 2, ticks)
    fig.text(
        plot_settings.linewidths["large"] / layout.width,
        (bottom + height / 2) / layout.height,
        row.label,
        va="center",
        fontsize=plot_settings.axes["tick_size"],
    )
    return ticks.tolist()


def _draw_forest(
    fig: Figure, rows: list[DisplayRow], spec: FigureSpec, *, absolute: bool
) -> tuple[ForestLayout, dict[str, list[float]]]:
    separate = [row for row in rows if row.variant == MASSIVE_VARIANT and not absolute]
    main = [row for row in rows if absolute or row.variant != MASSIVE_VARIANT]
    ticks, labels = _ticks([interval for row in main for interval in row.intervals], absolute=absolute)
    layout = _layout(fig, main, labels, spec=spec)
    axis_ticks = {"main": ticks.tolist()}
    if separate:
        assert len(separate) == 1
        layout, row_height, strip_bottom, band = _strip_geometry(fig, layout, main)
        _draw(fig, main, ticks, labels, layout)
        _separate_training_axis(fig, layout, ticks.tolist(), labels, band)
        axis_ticks[MASSIVE_VARIANT] = _draw_strip(fig, separate[0], layout, strip_bottom, row_height)
    else:
        _draw(fig, main, ticks, labels, layout)
    return layout, axis_ticks


def render_forest(
    report: dict,
    output_root: Path,
    *,
    cohorts: tuple[tuple[str, str], ...],
    column_groups: tuple[ColumnGroup, ...],
    absolute: bool = False,
) -> dict:
    """Export the canonical forest panel from a completed interval table.

    Parameters
    ----------
    report : dict
        Completed relative or absolute ablation analysis.
    output_root : pathlib.Path
        Fresh destination for PDF, PNG, caption and layout metadata.
    cohorts : tuple of tuple of str
        Source panels and ordered display titles.
    column_groups : tuple of ColumnGroup
        Headings spanning adjacent cohort columns.
    absolute : bool, default=False
        Render absolute percent recall instead of paired differences. Relative
        MassiveKB comparisons use their own explicitly labelled scale.

    Returns
    -------
    dict
        Plotted intervals, axis scales, measured geometry and artifact paths.
    """
    rows = select_rows(report, cohorts=cohorts, absolute=absolute)
    spec = _figure_spec(report, cohorts, column_groups, absolute=absolute)
    output_root = validate_output_root(output_root)
    if output_root.exists():
        raise FileExistsError(f"Use a fresh output directory: {output_root}.")
    with mpl.rc_context():
        panel_style.apply_panel_style()
        fig = plt.figure()
        try:
            layout, axis_ticks = _draw_forest(fig, rows, spec, absolute=absolute)
            artifacts = panel_style.save_tile(fig, output_root, "all_ablations")
        finally:
            plt.close(fig)
    metadata = {
        "measure": "spectrum_weighted_absolute_peptide_recall" if absolute else "paired_peptide_recall_difference",
        "study_sha256": report["study_sha256"],
        "bootstrap": report["bootstrap"],
        "bootstrap_sample_sizes": dict(zip((panel for panel, _ in cohorts), spec.bootstrap_sizes, strict=True)),
        "ablation_colors": panel_style.ABLATION_COLORS,
        "reference_color": panel_style.REFERENCE_COLOR,
        "training_seed_uncertainty": report["training_seed_uncertainty"],
        "rows": [asdict(row) for row in rows],
        "cohorts": cohorts,
        "axis_ticks": axis_ticks,
        "layout": asdict(layout),
        **artifacts,
    }
    (output_root / "layout.json").write_text(json.dumps(metadata, indent=2) + "\n")
    caption = _caption(report, absolute=absolute)
    if MASSIVE_VARIANT in axis_ticks:
        caption += "The MassiveKB comparison uses the separate x-axis between the training and inference sections.\n"
    (output_root / "caption.md").write_text(caption)
    return metadata
