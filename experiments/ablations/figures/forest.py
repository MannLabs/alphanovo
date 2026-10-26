"""Draw absolute peptide-recall forest panels from supplied ablation intervals."""

import json
from dataclasses import asdict, dataclass
from itertools import groupby, pairwise
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.path import Path as MarkerPath
from matplotlib.text import Text

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.panels import apply_panel_style, save_tile, text_size, wrap_text
from experiments.ablations.figures.intervals import IntervalRow, _rows, _ticks
from experiments.ablations.figures.shared import panel_style
from experiments.ablations.inference.validation import validate_output_root
from experiments.ablations.labels import LABELS
from experiments.ablations.species import SPECIES

BREAK_MARKER = MarkerPath([(-1, -0.5), (1, 0.5)])

BLOCKS = (
    (
        "training",
        "Training",
        "10 beams/decoder",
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
        "decoder_direction",
        "Inference",
        "10 beams total",
        ("pooled", "direction_n_to_c", "direction_c_to_n"),
    ),
    (
        "beam_search",
        "",
        "Baseline: 20 beams",
        ("no_beam_search",),
    ),
)


@dataclass(frozen=True)
class DisplayRow:
    """An aligned component row with its original cohort-specific estimates."""

    comparison: str
    variant: str
    label: str
    intervals: tuple[IntervalRow, ...]


@dataclass(frozen=True)
class ColumnGroup:
    """A shared heading spanning an ordered, half-open range of cohort columns."""

    label: str
    start: int
    stop: int


def species_groups() -> tuple[ColumnGroup, ...]:
    """Build adjacent species headings from the recorded split and regime."""
    groups = []
    start = 0
    for (split, regime), species in groupby(SPECIES, key=lambda item: (item.split, item.regime)):
        stop = start + len(tuple(species))
        groups.append(ColumnGroup(f"{split.title()} ({regime})", start, stop))
        start = stop
    return tuple(groups)


@dataclass(frozen=True)
class AxisSegment:
    """An explicitly visible recall range and its unchanged tick positions."""

    limits: tuple[float, float]
    ticks: tuple[float, ...]
    labels: tuple[str, ...]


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
    break_gap: float
    bottom: float
    plot_height: float
    row_y: tuple[float, ...]
    blocks: tuple[dict, ...]
    headings: tuple[str, ...]
    heading_height: float
    xlabel: str
    column_groups: tuple[ColumnGroup, ...]
    group_height: float


def _validate_comparison(parsed: dict, comparison: str, variants: tuple[str, ...], cohorts: tuple) -> None:
    reference_variant = "pooled" if comparison == "decoder_direction" else "baseline"
    expected = set(variants) | {reference_variant}
    for panel, _ in cohorts:
        supplied = {key[2] for key in parsed if key[:2] == (comparison, panel)}
        if supplied != expected:
            raise ValueError(f"Unexpected or undeclared ablations for {comparison}, {panel}: {supplied ^ expected}.")
        if not parsed[(comparison, panel, reference_variant)].is_reference:
            raise ValueError("Each comparison requires its declared reference.")
        if any(
            row.is_reference and variant != reference_variant
            for (row_comparison, row_panel, variant), row in parsed.items()
            if (row_comparison, row_panel) == (comparison, panel)
        ):
            raise ValueError("A comparison must identify only its declared reference.")


def _display_label(intervals: tuple, variant: str) -> str:
    labels = {row.label for row in intervals}
    if len(labels) > 1:
        raise ValueError("A component must have the same label in every cohort.")
    return LABELS[variant]


def select_rows(report: dict, *, cohorts: tuple[tuple[str, str], ...]) -> list[DisplayRow]:
    """Align absolute peptide recall for the declared cohort columns.

    Parameters
    ----------
    report : dict
        Completed analysis report with interval rows.
    cohorts : tuple of tuple of str
        Explicit source panel names and their ordered display titles.

    Returns
    -------
    list of DisplayRow
        All declared ablations in their canonical display order.
    """
    if not cohorts or len({panel for panel, _ in cohorts}) != len(cohorts):
        raise ValueError("Declare unique, nonempty cohort columns.")
    parsed = {}
    blocks = BLOCKS
    if {row["comparison"] for row in report["rows"]} != {block[0] for block in blocks}:
        raise ValueError("Supply the declared training, decoder-direction and beam-search comparisons.")
    declared_training = {row["variant"] for row in report["rows"] if row["comparison"] == "training"}
    additions = tuple(variant for variant in ("peaks_200", "massive_deleaked") if variant in declared_training)
    comparison, heading, reference, variants = blocks[0]
    blocks = ((comparison, heading, reference, (*variants, *additions)), *blocks[1:])
    for comparison, _, _, _ in blocks:
        records = [row for row in report["rows"] if row["comparison"] == comparison]
        parsed.update({(comparison, row.panel, row.variant): row for row in _rows(records)})
    selected = []
    for comparison, _, _, variants in blocks:
        _validate_comparison(parsed, comparison, variants, cohorts)
        for variant in variants:
            intervals = tuple(parsed[(comparison, panel, variant)] for panel, _ in cohorts)
            label = _display_label(intervals, variant)
            if variant == "pooled" and report["direction_total_beams"] == 20:
                label = "Baseline"
            selected.append(DisplayRow(comparison, variant, label, intervals))
    for panel, _ in cohorts:
        counts = {(row.n_spectra, row.n_groups) for (_, row_panel, _), row in parsed.items() if row_panel == panel}
        if len(counts) != 1:
            raise ValueError(f"All comparisons in {panel} must use the same spectrum and backbone population.")
    return selected


def _figure_spec(report: dict, cohorts: tuple, groups: tuple) -> FigureSpec:
    replicates = report["bootstrap"]["replicates"]
    if not isinstance(replicates, int) or isinstance(replicates, bool) or replicates < 2:
        raise ValueError("Supply the actual positive bootstrap replicate count.")
    sizes, baselines = [], {}
    comparisons = {comparison for comparison, _, _, _ in BLOCKS}
    for panel, _ in cohorts:
        sources = [source for source in report["sources"] if source["panel"] == panel]
        if len(sources) != len(comparisons) or {source["comparison"] for source in sources} != comparisons:
            raise ValueError(f"Every comparison needs bootstrap metadata in {panel}.")
        draw_sizes = {source["draw_size"] for source in sources}
        if len(draw_sizes) != 1 or any(source["num_replicates"] != replicates for source in sources):
            raise ValueError(f"Bootstrap sizes and replicate counts must agree across comparisons in {panel}.")
        size = next(iter(draw_sizes))
        counts = {row["n_groups"] for row in report["rows"] if row["panel"] == panel}
        if counts != {size}:
            raise ValueError(f"Bootstrap draws must retain the full observed backbone count in {panel}.")
        sizes.append(size)
    for comparison in comparisons:
        reference = "pooled" if comparison == "decoder_direction" else "baseline"
        baselines[comparison] = tuple(
            float(
                next(
                    row["recall_percent"]
                    for row in report["rows"]
                    if (row["comparison"], row["panel"], row["variant"]) == (comparison, panel, reference)
                )
            )
            for panel, _ in cohorts
        )
    if baselines["training"] != baselines["beam_search"]:
        raise ValueError("Training and beam-search rows require the same joint baseline for a shared guide.")
    direction_beams = report["direction_total_beams"]
    if direction_beams not in (10, 20):
        raise ValueError("Declare the measured direction beam budget.")
    if direction_beams == 20 and baselines["training"] != baselines["decoder_direction"]:
        raise ValueError("Common-baseline direction rows require the same joint reference.")
    return FigureSpec(cohorts, groups, replicates, tuple(sizes), baselines, direction_beams)


def _headings(rows: list[DisplayRow], spec: FigureSpec) -> tuple[str, ...]:
    headings = []
    for index, (_, title) in enumerate(spec.cohorts):
        interval = rows[0].intervals[index]
        headings.append(f"{title}\nn = {interval.n_spectra:,}")
    return tuple(headings)


def _axis_segments(rows: list[DisplayRow], cohorts: tuple, x_ranges: dict | None) -> tuple:
    massive = any(row.variant == "massive_deleaked" for row in rows)
    if x_ranges is None:
        if massive:
            raise ValueError("MASSIVE comparisons require two explicit x_ranges for every displayed cohort.")
        ticks, labels = _ticks([interval for row in rows for interval in row.intervals])
        segment = AxisSegment((float(ticks[0]), float(ticks[-1])), tuple(ticks), labels)
        return tuple((segment,) for _ in cohorts)
    if set(x_ranges) != {panel for panel, _ in cohorts}:
        raise ValueError("x_ranges must identify exactly the displayed cohorts.")
    columns = []
    for index, (panel, _) in enumerate(cohorts):
        ranges = np.asarray(x_ranges[panel], dtype=float)
        if ranges.shape not in ((1, 2), (2, 2)) or (massive and ranges.shape != (2, 2)):
            raise ValueError(f"Declare {'two' if massive else 'one or two'} x ranges for {panel}.")
        if not np.isfinite(ranges).all() or not (ranges >= 0).all() or not (ranges <= 100).all():
            raise ValueError(f"Recall ranges must be finite percentages in {panel}.")
        if not (np.diff(ranges.ravel()) > 0).all():
            raise ValueError(f"Recall ranges must be increasing and separated in {panel}.")
        _validate_visible_intervals(rows, index, panel, ranges)
        columns.append(
            tuple(
                AxisSegment(
                    tuple(limits), tuple(limits), tuple(np.format_float_positional(value, trim="-") for value in limits)
                )
                for limits in ranges
            )
        )
    return tuple(columns)


def _validate_visible_intervals(rows: list[DisplayRow], index: int, panel: str, ranges: np.ndarray) -> None:
    for row in rows:
        interval = row.intervals[index]
        values = [interval.estimate]
        if interval.ci_available:
            values.extend((interval.lower, interval.upper))
        if not any(lower <= min(values) <= max(values) <= upper for lower, upper in ranges):
            raise ValueError(f"x_ranges hide an estimate or confidence interval: {panel}/{row.variant}.")


def _break_extent(fig: Figure) -> tuple[float, float]:
    marker = Line2D(
        [0],
        [0],
        linestyle="none",
        marker=BREAK_MARKER,
        markersize=np.sqrt(plot_settings.marker_sizes["large"]),
        markeredgewidth=plot_settings.linewidths["medium"],
    )
    fig.add_artist(marker)
    fig.canvas.draw()
    bounds = marker.get_window_extent(fig.canvas.get_renderer())
    marker.remove()
    return bounds.width * 72 / fig.dpi, bounds.height * 72 / fig.dpi


def _column_minimum(
    fig: Figure, segments: tuple[AxisSegment, ...], break_gap: float, intervals: list[IntervalRow]
) -> float:
    gap = plot_settings.font_sizes["small"] / 2
    total_span = sum(segment.limits[1] - segment.limits[0] for segment in segments)
    minimum = 0.0
    for segment in segments:
        widths = [text_size(fig, label, plot_settings.axes["tick_size"])[0] for label in segment.labels]
        required = sum((left + right) / 2 + gap for left, right in pairwise(widths))
        required += (widths[0] + widths[-1]) / 2
        if any(not row.ci_available and segment.limits[0] <= row.estimate <= segment.limits[1] for row in intervals):
            required = max(required, text_size(fig, "CI unavailable", plot_settings.font_sizes["small"])[0])
        fraction = (segment.limits[1] - segment.limits[0]) / total_span
        minimum = max(minimum, required / fraction)
    return minimum + (len(segments) - 1) * break_gap


def _bands(
    fig: Figure, rows: list[DisplayRow], blocks_spec: tuple, baselines: dict
) -> tuple[float, tuple[float, ...], tuple[dict, ...]]:
    small, medium = plot_settings.font_sizes["small"], plot_settings.axes["tick_size"]
    gap = small / 2
    cursor, offsets, blocks = 0.0, [], []
    for comparison, heading, reference, _ in blocks_spec:
        if blocks:
            cursor += gap * 2
        heading_y = None
        if heading:
            height = text_size(fig, heading, plot_settings.axes["title_size"])[1]
            heading_y = cursor + height / 2
            cursor += height + gap
        reference_y = None
        if reference:
            reference_height = text_size(fig, reference, small)[1]
            reference_y = cursor + reference_height / 2
            cursor += reference_height + gap
        start = cursor
        for row in (row for row in rows if row.comparison == comparison):
            row_height = max(text_size(fig, row.label, medium)[1], np.sqrt(plot_settings.marker_sizes["small"])) + gap
            if any(not interval.ci_available for interval in row.intervals):
                row_height += text_size(fig, "CI unavailable", small)[1] + gap
            offsets.append(cursor + row_height / 2)
            cursor += row_height
        blocks.append(
            {
                "comparison": comparison,
                "heading": heading,
                "heading_y": heading_y,
                "reference": reference,
                "reference_y": reference_y,
                "start": start,
                "end": cursor,
                "baseline_estimates": baselines[comparison],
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
            max(text_size(fig, word, plot_settings.axes["title_size"])[0] for word in group.label.split())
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
            wrap_text(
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
    axes: tuple[tuple[AxisSegment, ...], ...],
    *,
    spec: FigureSpec,
) -> ForestLayout:
    assert rows
    cohorts, column_groups = spec.cohorts, spec.column_groups
    small, medium = plot_settings.font_sizes["small"], plot_settings.axes["tick_size"]
    pad, gap = plot_settings.linewidths["large"], small / 2
    headings = _headings(rows, spec)
    label_sizes = [text_size(fig, row.label, medium) for row in rows]
    tick_sizes = [
        text_size(fig, label, medium) for segments in axes for segment in segments for label in segment.labels
    ]
    break_width, break_height = _break_extent(fig) if any(len(segments) == 2 for segments in axes) else (0, 0)
    break_gap = break_width + gap if break_width else 0
    heading_sizes = [text_size(fig, text, small) for text in headings]
    column_gap = max(break_width, gap)
    left = pad + max(size[0] for size in label_sizes) + gap
    right = pad + np.sqrt(plot_settings.marker_sizes["medium"]) / 2
    column_min = max(
        *(
            _column_minimum(fig, segments, break_gap, [row.intervals[index] for row in rows])
            for index, segments in enumerate(axes)
        ),
        *(size[0] for size in heading_sizes),
        _group_minimum(fig, column_groups, len(cohorts), column_gap),
    )
    required = (left + len(cohorts) * column_min + (len(cohorts) - 1) * column_gap + right) * 25.4 / 72
    widths = sorted(set(plot_settings.preset_sizes.values()))
    selected = next((width for width in widths if width >= required), None)
    if selected is None:
        raise ValueError("Combined ablation labels exceed the maximum manuscript width.")
    width = selected * 72 / 25.4
    column_width = (width - left - right - (len(cohorts) - 1) * column_gap) / len(cohorts)
    column_groups = _wrap_group_headings(fig, column_groups, column_width, column_gap)
    measure = "Peptide recall (% of all spectra)"
    xlabel = wrap_text(fig, measure, plot_settings.axes["label_size"], width - 2 * pad)
    tick_band = (
        max(mpl.rcParams["xtick.major.size"], break_height / 2)
        + mpl.rcParams["xtick.major.pad"]
        + max(s[1] for s in tick_sizes)
    )
    bottom = pad + text_size(fig, xlabel, plot_settings.axes["label_size"])[1] + gap + tick_band
    block_spec = BLOCKS
    if spec.direction_total_beams == 20:
        block_spec = tuple(
            (comparison, heading, "" if comparison == "beam_search" else "Baseline: 10 + 10 beams", variants)
            for comparison, heading, _, variants in block_spec
        )
    cursor, offsets, blocks = _bands(fig, rows, block_spec, spec.baselines)
    heading_height = max(size[1] for size in heading_sizes)
    group_height = max(
        (text_size(fig, group.label, plot_settings.axes["title_size"])[1] for group in column_groups), default=0.0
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
        break_gap,
        bottom,
        cursor,
        offsets,
        blocks,
        headings,
        heading_height,
        xlabel,
        column_groups,
        group_height,
    )


def _draw_interval(ax: Axes, row: DisplayRow, index: int, y: float, ticks: np.ndarray) -> None:
    interval = row.intervals[index]
    identity = f"{index}-{row.comparison.replace('/', '-')}-{row.variant}"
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
        clip_on=False,
    )
    point.set_gid(f"point-{identity}")


def _draw_baselines(ax: Axes, layout: ForestLayout, index: int) -> None:
    lower, upper = ax.get_xlim()
    joint = layout.blocks[0]["baseline_estimates"][index]
    if lower <= joint <= upper:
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
    if pooled != joint and lower <= pooled <= upper:
        (line,) = ax.plot(
            [pooled, pooled],
            [layout.plot_height - block["end"], layout.plot_height - block["start"]],
            color=panel_style.BASELINE_GUIDE_COLOR,
            linestyle="--",
            linewidth=plot_settings.linewidths["medium"],
            zorder=1,
        )
        line.set_gid(f"baseline-{index}-decoder-direction")


def _inset_tick_labels(labels: list[Text]) -> None:
    labels[0].set_horizontalalignment("left")
    labels[-1].set_horizontalalignment("right")


def _draw_column(
    fig: Figure,
    rows: list[DisplayRow],
    segments: tuple[AxisSegment, ...],
    layout: ForestLayout,
    index: int,
) -> None:
    left = layout.left + index * (layout.column_width + layout.column_gap)
    gap = plot_settings.font_sizes["small"] / 2
    total_span = sum(segment.limits[1] - segment.limits[0] for segment in segments)
    available_width = layout.column_width - (len(segments) - 1) * layout.break_gap
    cursor, first = left, None
    for segment_index, segment in enumerate(segments):
        lower, upper = segment.limits
        width = available_width * (upper - lower) / total_span
        ax = fig.add_axes(
            [
                cursor / layout.width,
                layout.bottom / layout.height,
                width / layout.width,
                layout.plot_height / layout.height,
            ],
            sharey=first,
        )
        if first is None:
            first = ax
        ax.set_xlim(lower, upper)
        ax.set_ylim(0, layout.plot_height)
        ax.set_xticks(segment.ticks, segment.labels, fontsize=plot_settings.axes["tick_size"])
        _inset_tick_labels(ax.get_xticklabels())
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        _draw_baselines(ax, layout, index)
        for row, y in zip(rows, layout.row_y, strict=True):
            if lower <= row.intervals[index].estimate <= upper:
                _draw_interval(ax, row, index, y, np.asarray(segment.limits))
        if len(segments) == 2:
            (marks,) = ax.plot(
                [1 - segment_index] * 2,
                [0, 1],
                transform=ax.transAxes,
                clip_on=False,
                linestyle="none",
                marker=BREAK_MARKER,
                markersize=np.sqrt(plot_settings.marker_sizes["large"]),
                markeredgewidth=plot_settings.linewidths["medium"],
                color=panel_style.GT_COLOR,
            )
            marks.set_gid(f"axis-break-{index}-{segment_index}")
        cursor += width + layout.break_gap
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


def _draw(fig: Figure, rows: list[DisplayRow], axes: tuple[tuple[AxisSegment, ...], ...], layout: ForestLayout) -> None:
    fig.set_size_inches(layout.width / 72, layout.height / 72)
    pad, gap = plot_settings.linewidths["large"], plot_settings.font_sizes["small"] / 2
    for index, segments in enumerate(axes):
        _draw_column(fig, rows, segments, layout, index)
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
    separation += text_size(fig, layout.blocks[1]["heading"], plot_settings.axes["title_size"])[1] / 2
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


def render_forest(
    report: dict,
    output_root: Path,
    *,
    cohorts: tuple[tuple[str, str], ...],
    column_groups: tuple[ColumnGroup, ...],
    x_ranges: dict[str, list[list[float]]] | None = None,
) -> dict:
    """Export the canonical forest panel from a completed interval table.

    Parameters
    ----------
    report : dict
        Completed absolute peptide-recall analysis.
    output_root : pathlib.Path
        Fresh destination for PDF, PNG and layout metadata.
    cohorts : tuple of tuple of str
        Source panels and ordered display titles.
    column_groups : tuple of ColumnGroup
        Headings spanning adjacent cohort columns.
    x_ranges : dict, optional
        Visible recall ranges keyed by cohort. MASSIVE requires two ranges per cohort.

    Returns
    -------
    dict
        Plotted intervals, axis scales, measured geometry and artifact paths.
    """
    rows = select_rows(report, cohorts=cohorts)
    spec = _figure_spec(report, cohorts, column_groups)
    axes = _axis_segments(rows, cohorts, x_ranges)
    output_root = validate_output_root(output_root, [])
    if output_root.exists():
        raise FileExistsError(f"Use a fresh output directory: {output_root}.")
    with mpl.rc_context():
        apply_panel_style()
        fig = plt.figure()
        try:
            layout = _layout(fig, rows, axes, spec=spec)
            _draw(fig, rows, axes, layout)
            artifacts = save_tile(fig, output_root, "all_ablations")
        finally:
            plt.close(fig)
    metadata = {
        "measure": "spectrum_weighted_absolute_peptide_recall",
        "bootstrap": report["bootstrap"],
        "bootstrap_sample_sizes": dict(zip((panel for panel, _ in cohorts), spec.bootstrap_sizes, strict=True)),
        "ablation_colors": panel_style.ABLATION_COLORS,
        "reference_color": panel_style.REFERENCE_COLOR,
        "training_seed_uncertainty": report["training_seed_uncertainty"],
        "rows": [asdict(row) for row in rows],
        "cohorts": cohorts,
        "x_ranges": {
            panel: [segment.limits for segment in segments] for (panel, _), segments in zip(cohorts, axes, strict=True)
        },
        "axis_ticks": {
            panel: [segment.ticks for segment in segments] for (panel, _), segments in zip(cohorts, axes, strict=True)
        },
        "direction_total_beams": spec.direction_total_beams,
        "layout": asdict(layout),
        **artifacts,
    }
    (output_root / "layout.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata
