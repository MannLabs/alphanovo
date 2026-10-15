"""Render the massive-data comparison on a separate, explicitly labelled scale."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Annotated

import matplotlib as mpl
import matplotlib.pyplot as plt
import typer
from matplotlib.figure import Figure

from alphanovo.utils.figures.defaults import plot_settings
from experiments.ablations.figures import combined, regimes
from experiments.ablations.figures.plot import _output_root, _text_size, _ticks, _wrap
from experiments.ablations.figures.shared import panel_style

app = typer.Typer()
VARIANT = "massive_deleaked"


def _strip_geometry(
    fig: Figure, layout: combined.CombinedLayout, rows: list[combined.DisplayRow]
) -> tuple[combined.CombinedLayout, float, float, tuple[float, float]]:
    gap = plot_settings.font_sizes["small"] / 2
    row_height = _text_size(fig, combined.COMPACT_LABELS[VARIANT], plot_settings.axes["tick_size"])[1]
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
    fig: Figure, layout: combined.CombinedLayout, ticks: list, labels: tuple[str, ...], band: tuple[float, float]
) -> None:
    for ax in fig.axes:
        ax.axhspan(*band, color="white", zorder=2)
        training_axis = ax.secondary_xaxis(band[1] / layout.plot_height)
        training_axis.set_alignment("bottom")
        training_axis.set_zorder(4)
        training_axis.set_xticks(ticks, labels, fontsize=plot_settings.axes["tick_size"])
        training_axis.set_gid("training-component-scale")


def _draw_strip(
    fig: Figure, row: combined.DisplayRow, layout: combined.CombinedLayout, bottom: float, height: float
) -> list[float]:
    intervals = [interval for interval in row.intervals if interval is not None]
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
        ax.set_gid(f"separate-scale-{index}-{VARIANT}")
        ax.set_xlim(ticks[0], ticks[-1])
        ax.set_ylim(0, height)
        ax.set_xticks(ticks, labels, fontsize=plot_settings.axes["tick_size"])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.axvline(0, color=panel_style.BASELINE_GUIDE_COLOR, linewidth=plot_settings.linewidths["large"])
        combined._draw_interval(ax, row, index, height / 2, ticks)
    fig.text(
        plot_settings.linewidths["large"] / layout.width,
        (bottom + height / 2) / layout.height,
        row.label,
        va="center",
        fontsize=plot_settings.axes["tick_size"],
    )
    return ticks.tolist()


def render_separate_scale(report: dict, output_root: Path, *, cohorts: tuple, column_groups: tuple) -> dict:
    """Export supplied relative intervals with a separate scale for massive data.

    Parameters
    ----------
    report : dict
        Completed relative analysis, including the massive-data comparison.
    output_root : pathlib.Path
        Fresh artifact directory.
    cohorts : tuple
        Ordered analysis panels and display headings.
    column_groups : tuple
        Measured headings spanning cohort columns.

    Returns
    -------
    dict
        Unchanged plotted intervals, both axis scales, and export geometry.
    """
    rows = combined.select_rows(report, cohorts=cohorts)
    separate = [row for row in rows if row.variant == VARIANT]
    if len(separate) != 1 or any(interval is None for interval in separate[0].intervals):
        raise ValueError("The separate scale requires a completed massive-data row in every cohort.")
    main = [row for row in rows if row.variant != VARIANT]
    ticks, labels = _ticks([interval for row in main for interval in row.intervals if interval is not None])
    spec = combined._figure_spec(report, cohorts, column_groups, absolute=False)
    output_root = _output_root(output_root)
    if output_root.exists():
        raise FileExistsError(output_root)
    with mpl.rc_context():
        panel_style.apply_panel_style()
        fig = plt.figure()
        try:
            original = combined._layout(fig, main, labels, spec=spec)
            original = replace(
                original,
                xlabel=_wrap(
                    fig,
                    "Peptide recall difference (percentage points; all spectra)",
                    plot_settings.axes["label_size"],
                    original.width - 2 * plot_settings.linewidths["large"],
                ),
            )
            layout, row_height, strip_bottom, band = _strip_geometry(fig, original, main)
            combined._draw(fig, main, ticks, labels, layout)
            _separate_training_axis(fig, layout, ticks.tolist(), labels, band)
            separate_ticks = _draw_strip(fig, separate[0], layout, strip_bottom, row_height)
            artifacts = panel_style.save_tile(fig, output_root, "all_ablations")
        finally:
            plt.close(fig)
    metadata = {
        "study_sha256": report["study_sha256"],
        "rows": [asdict(row) for row in rows],
        "axis_ticks": {"main": ticks.tolist(), VARIANT: separate_ticks},
        "layout": asdict(layout),
        **artifacts,
    }
    (output_root / "layout.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (output_root / "caption.md").write_text(
        combined._caption(report, absolute=False)
        + "The MassiveKB training-data comparison uses the separate x-axis between the other training rows and the inference section; "
        "the main plot retains its own common scale. Estimates and confidence intervals are unchanged.\n"
    )
    return metadata


@app.command()
def render(
    analysis: Annotated[Path, typer.Option(exists=True, dir_okay=False)], output_root: Annotated[Path, typer.Option()]
) -> None:
    """Render species figures from completed relative statistics.

    Parameters
    ----------
    analysis : pathlib.Path
        Existing relative regime analysis; no statistics are recomputed.
    output_root : pathlib.Path
        Fresh directory for species exports.
    """
    report = json.loads(analysis.read_text())
    render_separate_scale(
        report, output_root / "by_species", cohorts=regimes.SPECIES_COHORTS, column_groups=regimes.SPECIES_GROUPS
    )


if __name__ == "__main__":
    app()
