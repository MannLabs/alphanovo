"""Combine supplied ablation estimates without changing their statistics."""

import json
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from typing import Annotated

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import typer
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.logging import configure_logging
from experiments.ablations.figures.plot import IntervalRow, _output_root, _rows, _text_size, _ticks, _wrap
from experiments.ablations.figures.shared import panel_style

app = typer.Typer()
COHORTS = (
    ("Validation: Monodelphis domestica", "Validation\nMonodelphis domestica"),
    ("Test: all four species", "Test\nAll four species"),
)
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
    intervals: tuple[IntervalRow | None, ...]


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
class CombinedLayout:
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


def _validate_family(parsed: dict, pending: set, family: str, variants: tuple[str, ...], cohorts: tuple) -> None:
    reference_variant = "pooled" if family == "inference/directions" else "baseline"
    expected = set(variants) | {reference_variant}
    for panel, _ in cohorts:
        supplied = {key[2] for key in parsed.keys() | pending if key[:2] == (family, panel)}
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
    labels = {row.label for row in intervals if row is not None}
    if len(labels) > 1:
        raise ValueError("A component must have the same label in every cohort.")
    return COMPACT_LABELS[variant]


def select_rows(
    report: dict, *, cohorts: tuple[tuple[str, str], ...] = COHORTS, absolute: bool = False
) -> list[DisplayRow]:
    """Align declared cohort effects, preserving pending rows.

    Parameters
    ----------
    report : dict
        Existing analysis report with interval rows and explicit pending models.
    cohorts : tuple of tuple of str
        Explicit source panel names and their ordered display titles.
    absolute : bool
        Select absolute percent recall and include the pooled decoder baseline.

    Returns
    -------
    list of DisplayRow
        All declared ablations, with no estimates fabricated for pending models.
    """
    if not 2 <= len(cohorts) <= 5 or len({panel for panel, _ in cohorts}) != len(cohorts):
        raise ValueError("Declare between two and five unique cohort columns.")
    parsed = {}
    blocks = ABSOLUTE_BLOCKS if absolute else BLOCKS
    declared_training = {row["variant"] for row in report["rows"] if row["family"] == "training"}
    declared_training.update(
        variant for item in report["pending"] if item["family"] == "training" for variant in item["variants"]
    )
    if "massive_deleaked" in declared_training:
        family, heading, reference, variants = blocks[0]
        blocks = ((family, heading, reference, (*variants, "massive_deleaked")), *blocks[1:])
    for family, _, _, _ in blocks:
        records = [row for row in report["rows"] if row["family"] == family]
        parsed.update({(family, row.panel, row.variant): row for row in _rows(records, absolute=absolute)})
    pending = {(item["family"], item["panel"], variant) for item in report["pending"] for variant in item["variants"]}
    if pending.intersection(parsed):
        raise ValueError("A comparison cannot be both completed and pending.")
    selected = []
    for family, _, _, variants in blocks:
        _validate_family(parsed, pending, family, variants, cohorts)
        for variant in variants:
            intervals = tuple(parsed.get((family, panel, variant)) for panel, _ in cohorts)
            label = _display_label(intervals, variant)
            if variant == "pooled" and report.get("direction_total_beams", 10) == 20:
                label = "Baseline"
            selected.append(DisplayRow(family, variant, label, intervals))
    for index, (panel, _) in enumerate(cohorts):
        counts = {
            (row.intervals[index].n_spectra, row.intervals[index].n_groups)
            for row in selected
            if row.intervals[index] is not None
        }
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
        interval = next(row.intervals[index] for row in rows if row.intervals[index] is not None)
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
            if any(interval is not None and not interval.ci_available for interval in row.intervals):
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
) -> CombinedLayout:
    assert rows[0].intervals[0] is not None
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
    measure = "Peptide recall (% of all spectra)" if absolute else "Peptide recall difference (percentage points)"
    xlabel = _wrap(
        fig,
        measure,
        plot_settings.axes["label_size"],
        width - 2 * pad,
    )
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
    return CombinedLayout(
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
    if interval is None:
        ax.text(
            (ticks[0] + ticks[-1]) / 2,
            y,
            "Pending",
            ha="center",
            va="center",
            fontsize=plot_settings.font_sizes["small"],
            color=panel_style.GT_COLOR,
        )
        return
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


def _draw_baselines(ax: Axes, layout: CombinedLayout, index: int) -> None:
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


def _draw_column(
    fig: Figure,
    rows: list[DisplayRow],
    axis_ticks: tuple[np.ndarray, tuple[str, ...]],
    layout: CombinedLayout,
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


def _draw_group_headings(fig: Figure, layout: CombinedLayout) -> None:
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
    fig: Figure, rows: list[DisplayRow], ticks: np.ndarray, tick_labels: tuple[str, ...], layout: CombinedLayout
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


def render_combined(
    report: dict,
    output_root: Path,
    *,
    cohorts: tuple[tuple[str, str], ...] = COHORTS,
    column_groups: tuple[ColumnGroup, ...] = (),
    absolute: bool = False,
) -> dict:
    """Export one combined figure from existing analysis statistics.

    Parameters
    ----------
    report : dict
        Completed or explicitly partial analysis; intervals remain unchanged.
    output_root : pathlib.Path
        Fresh ignored artifact directory for PNG, editable PDF/SVG, and metadata.
    cohorts : tuple of tuple of str
        Explicit analysis panel names and ordered display titles.
    column_groups : tuple of ColumnGroup
        Optional higher-level headings spanning adjacent columns.
    absolute : bool
        Render supplied percent recall with empirical reference intervals.

    Returns
    -------
    dict
        Exact plotted intervals, references, physical geometry, and ink coverage.
    """
    rows = select_rows(report, cohorts=cohorts, absolute=absolute)
    spec = _figure_spec(report, cohorts, column_groups, absolute=absolute)
    output_root = _output_root(output_root)
    if output_root.exists():
        raise FileExistsError(f"Use a fresh output directory: {output_root}.")
    intervals = [interval for row in rows for interval in row.intervals if interval is not None]
    ticks, tick_labels = _ticks(intervals, absolute=absolute)
    with mpl.rc_context():
        panel_style.apply_panel_style()
        fig = plt.figure()
        try:
            layout = _layout(fig, rows, tick_labels, spec=spec)
            _draw(fig, rows, ticks, tick_labels, layout)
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
        "layout": asdict(layout),
        **artifacts,
    }
    (output_root / "layout.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (output_root / "caption.md").write_text(_caption(report, absolute=absolute))
    return metadata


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
    return (
        measurement
        + "No-beam inference uses constrained greedy decoding in both directions. "
        + guides
        + "Baselines are black; colours identify ablations consistently across cohorts. "
        "Points use all evaluated spectra. Paired 95% confidence intervals resample the full observed number of "
        "unmodified, I/L-normalized peptide-backbone clusters with replacement and retain spectrum weighting. "
        "Vertical end caps mark the exact interval endpoints. "
        "Every bootstrap sample draws the full observed number of backbone clusters with replacement; "
        "the resulting spectrum count varies between samples. "
        f"The analysis uses {report['bootstrap']['replicates']:,} samples and seed {report['bootstrap']['seed']}. "
        "Intervals are conditional on fixed checkpoints and do not estimate training-seed variability. "
        "CE denotes cross-entropy, pseudopeaks are precursor pseudopeaks, and data expansion is training-data expansion. "
        "Pending comparisons have no plotted estimate or interval.\n"
    )


@app.command()
def render(
    analysis: Annotated[Path, typer.Option(help="Existing analysis.json; statistics are never recomputed.")],
    output_root: Annotated[Path, typer.Option()] = Path("logs/ablations/figures/combined"),
) -> None:
    """Render all training and inference ablations in one shared forest figure."""
    analysis, output_root = Path(analysis), Path(output_root)
    output_root = _output_root(output_root)
    configure_logging(output_root.parent / f"{output_root.name}-render.log")
    metadata = render_combined(json.loads(analysis.read_text()), output_root)
    logger.info("Rendered {} ablations to {}", len(metadata["rows"]), output_root)


if __name__ == "__main__":
    app()
