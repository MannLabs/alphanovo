"""Combine completed ablation effects without changing their comparisons."""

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
        "Training ablations",
        "Reference: joint baseline (10 + 10 beams)",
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
        "Inference ablations",
        "Decoder selection: reference pooled 5 + 5 beams",
        ("direction_n_to_c", "direction_c_to_n"),
    ),
    (
        "inference/beam_search",
        "",
        "Beam search: reference joint 10 + 10 beams",
        ("no_beam_search",),
    ),
)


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


def _validate_family(parsed: dict, pending: set, family: str, variants: tuple[str, ...], cohorts: tuple) -> None:
    reference_variant = "pooled" if family == "inference/directions" else "baseline"
    expected = set(variants) | {reference_variant}
    for panel, _ in cohorts:
        supplied = {key[2] for key in parsed.keys() | pending if key[:2] == (family, panel)}
        if supplied != expected:
            raise ValueError(f"Unexpected or undeclared ablations for {family}, {panel}: {supplied ^ expected}.")
        if parsed[(family, panel, reference_variant)].status != "reference":
            raise ValueError("Each comparison family requires its supplied zero-effect reference.")


def _display_label(intervals: tuple, variant: str) -> str:
    labels = {row.label for row in intervals if row is not None}
    if len(labels) > 1:
        raise ValueError("A component must have the same label in every cohort.")
    if labels:
        return next(iter(labels))
    if variant == "rope_off_pseudo_none":
        return "No RoPE or precursor pseudo peaks"
    raise ValueError(f"No display label supplied for pending component {variant}.")


def select_rows(report: dict, *, cohorts: tuple[tuple[str, str], ...] = COHORTS) -> list[DisplayRow]:
    """Align declared cohort effects, preserving pending rows.

    Parameters
    ----------
    report : dict
        Existing analysis report with interval rows and explicit pending models.
    cohorts : tuple of tuple of str
        Explicit source panel names and their ordered display titles.

    Returns
    -------
    list of DisplayRow
        All declared ablations, with no estimates fabricated for pending models.
    """
    if not 2 <= len(cohorts) <= 5 or len({panel for panel, _ in cohorts}) != len(cohorts):
        raise ValueError("Declare between two and five unique cohort columns.")
    parsed = {}
    for family, _, _, _ in BLOCKS:
        records = [row for row in report["rows"] if row["family"] == family]
        parsed.update({(family, row.panel, row.variant): row for row in _rows(records)})
    pending = {(item["family"], item["panel"], variant) for item in report["pending"] for variant in item["variants"]}
    if pending.intersection(parsed):
        raise ValueError("A comparison cannot be both completed and pending.")
    selected = []
    for family, _, _, variants in BLOCKS:
        _validate_family(parsed, pending, family, variants, cohorts)
        for variant in variants:
            intervals = tuple(parsed.get((family, panel, variant)) for panel, _ in cohorts)
            selected.append(DisplayRow(family, variant, _display_label(intervals, variant), intervals))
    for index, (panel, _) in enumerate(cohorts):
        counts = {
            (row.intervals[index].n_spectra, row.intervals[index].n_groups)
            for row in selected
            if row.intervals[index] is not None
        }
        if len(counts) != 1:
            raise ValueError(f"All comparisons in {panel} must use the same spectrum and backbone population.")
    return selected


def _headings(rows: list[DisplayRow], cohorts: tuple) -> tuple[str, ...]:
    headings = []
    for index, (_, title) in enumerate(cohorts):
        interval = next(row.intervals[index] for row in rows if row.intervals[index] is not None)
        headings.append(f"{title}\nn = {interval.n_spectra:,} spectra\ng = {interval.n_groups:,} backbones")
    return tuple(headings)


def _bands(fig: Figure, rows: list[DisplayRow]) -> tuple[float, tuple[float, ...], tuple[dict, ...]]:
    small, medium = plot_settings.font_sizes["small"], plot_settings.axes["tick_size"]
    gap = small / 2
    cursor, offsets, blocks = 0.0, [], []
    for family, heading, reference, _ in BLOCKS:
        if blocks:
            cursor += gap * 2
        heading_y = None
        if heading:
            height = _text_size(fig, heading, plot_settings.axes["title_size"])[1]
            heading_y = cursor + height / 2
            cursor += height + gap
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
            }
        )
    return cursor, tuple(cursor - offset for offset in offsets), tuple(blocks)


def _group_minimum(fig: Figure, groups: tuple[ColumnGroup, ...], n_columns: int, gap: float) -> float:
    if not groups:
        return 0.0
    coverage = [index for group in groups for index in range(group.start, group.stop)]
    if coverage != list(range(n_columns)) or any(
        not group.label or not 0 <= group.start < group.stop <= n_columns for group in groups
    ):
        raise ValueError("Column headings must partition the ordered cohort columns exactly.")
    return max(
        (_text_size(fig, group.label, plot_settings.axes["title_size"])[0] - (group.stop - group.start - 1) * gap)
        / (group.stop - group.start)
        for group in groups
    )


def _layout(
    fig: Figure,
    rows: list[DisplayRow],
    tick_labels: tuple[str, ...],
    *,
    cohorts: tuple[tuple[str, str], ...] = COHORTS,
    column_groups: tuple[ColumnGroup, ...] = (),
) -> CombinedLayout:
    small, medium = plot_settings.font_sizes["small"], plot_settings.axes["tick_size"]
    pad, gap = plot_settings.linewidths["large"], small / 2
    headings = _headings(rows, cohorts)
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
    xlabel = _wrap(
        fig,
        "Peptide recall difference (percentage points)\n95% paired bootstrap CI; denominator: all evaluated spectra",
        plot_settings.axes["label_size"],
        width - 2 * pad,
    )
    tick_band = mpl.rcParams["xtick.major.size"] + mpl.rcParams["xtick.major.pad"] + max(s[1] for s in tick_sizes)
    bottom = pad + _text_size(fig, xlabel, plot_settings.axes["label_size"])[1] + gap + tick_band
    cursor, offsets, blocks = _bands(fig, rows)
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
    color = panel_style.GT_COLOR if interval.status == "reference" else panel_style.model_color("alphanovo")
    if interval.ci_available:
        (line,) = ax.plot(
            [interval.lower_pp, interval.upper_pp], [y, y], color=color, linewidth=plot_settings.linewidths["large"]
        )
        line.set_gid(f"interval-{identity}")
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
        [interval.delta_pp],
        [y],
        linestyle="none",
        color=color,
        marker=panel_style.model_marker("alphanovo"),
        markersize=np.sqrt(plot_settings.marker_sizes["small"]),
        markeredgewidth=plot_settings.linewidths["small"],
    )
    point.set_gid(f"point-{identity}")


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
    for block in layout.blocks:
        ax.plot(
            [0, 0],
            [layout.plot_height - block["end"], layout.plot_height - block["start"]],
            color=panel_style.GT_COLOR,
            linestyle="--",
            linewidth=plot_settings.linewidths["small"],
        )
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


def _draw(
    fig: Figure, rows: list[DisplayRow], ticks: np.ndarray, tick_labels: tuple[str, ...], layout: CombinedLayout
) -> None:
    fig.set_size_inches(layout.width / 72, layout.height / 72)
    pad, gap = plot_settings.linewidths["large"], plot_settings.font_sizes["small"] / 2
    for index in range(len(layout.headings)):
        _draw_column(fig, rows, (ticks, tick_labels), layout, index)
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
    fig.text(
        0.5, pad / layout.height, layout.xlabel, ha="center", va="bottom", fontsize=plot_settings.axes["label_size"]
    )


def render_combined(
    report: dict,
    output_root: Path,
    *,
    cohorts: tuple[tuple[str, str], ...] = COHORTS,
    column_groups: tuple[ColumnGroup, ...] = (),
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

    Returns
    -------
    dict
        Exact plotted intervals, references, physical geometry, and ink coverage.
    """
    rows = select_rows(report, cohorts=cohorts)
    output_root = _output_root(output_root)
    if output_root.exists():
        raise FileExistsError(f"Use a fresh output directory: {output_root}.")
    intervals = [interval for row in rows for interval in row.intervals if interval is not None]
    ticks, tick_labels = _ticks(intervals)
    with mpl.rc_context():
        panel_style.apply_panel_style()
        fig = plt.figure()
        try:
            layout = _layout(fig, rows, tick_labels, cohorts=cohorts, column_groups=column_groups)
            _draw(fig, rows, ticks, tick_labels, layout)
            artifacts = panel_style.save_tile(fig, output_root, "all_ablations")
        finally:
            plt.close(fig)
    metadata = {
        "study_sha256": report["study_sha256"],
        "bootstrap": report["bootstrap"],
        "training_seed_uncertainty": report["training_seed_uncertainty"],
        "rows": [asdict(row) for row in rows],
        "cohorts": cohorts,
        "layout": asdict(layout),
        **artifacts,
    }
    (output_root / "layout.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (output_root / "caption.md").write_text(
        "Peptide recall differences on the displayed validation and test cohorts. "
        "Training ablations and no-beam inference are relative to the joint baseline with ten beams per decoder; "
        "the C-to-N-only training model has ten total beams. Decoder selection uses ten total beams relative to "
        "the pooled five-plus-five reference. No-beam inference uses constrained greedy decoding in both directions. "
        "Points use all evaluated spectra. Paired 95% confidence intervals resample the full observed number of "
        "unmodified, I/L-normalized peptide-backbone clusters with replacement and retain spectrum weighting. "
        f"The analysis uses {report['bootstrap']['replicates']:,} replicates and seed {report['bootstrap']['seed']}. "
        "Intervals are conditional on fixed checkpoints and do not estimate training-seed variability. "
        "Pending comparisons have no plotted estimate or interval.\n"
    )
    return metadata


@app.command()
def render(
    analysis: Annotated[Path, typer.Option(help="Existing analysis.json; statistics are never recomputed.")],
    output_root: Annotated[Path, typer.Option()] = Path("logs/ablations/figures/combined"),
) -> None:
    """Render all training and inference ablations in one shared forest figure."""
    output_root = _output_root(output_root)
    configure_logging(output_root.parent / f"{output_root.name}-render.log")
    metadata = render_combined(json.loads(analysis.read_text()), output_root)
    logger.info("Rendered {} ablations to {}", len(metadata["rows"]), output_root)


if __name__ == "__main__":
    app()
