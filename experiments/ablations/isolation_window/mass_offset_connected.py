"""Connect full-range pooled ECDF overviews to their unchanged ±1 Th views."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import typer
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import ConnectionPatch, Rectangle
from matplotlib.ticker import MaxNLocator

from alphanovo.utils.figures.defaults import plot_settings
from experiments.ablations.figures.intervals import _text_size
from experiments.ablations.figures.shared import panel_style
from experiments.ablations.isolation_window.mass_offset_plot import OffsetPanel, _panels
from experiments.ablations.isolation_window.mass_offset_zoom import VIEW_TH, _draw_zoom, _identity
from experiments.ablations.isolation_window.plot import _configure_render_logging, _require_fresh_artifacts

app = typer.Typer(no_args_is_help=True)
QUANTITIES = ("predicted_offset_th", "raw_monoisotopic_offset_th")


def _fit_pair(fig: Figure, axes: Sequence[Axes], spec: OffsetPanel) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    factor = 72 / fig.dpi
    pad = plot_settings.linewidths["large"]
    gap = plot_settings.font_sizes["small"] / 2
    bounds = [ax.get_window_extent(renderer) for ax in axes]
    tight = [ax.get_tightbbox(renderer) for ax in axes]
    left = (bounds[0].x0 - tight[0].x0) * factor + pad
    right = (tight[1].x1 - bounds[1].x1) * factor + pad
    column_gap = (tight[0].x1 - bounds[0].x1 + bounds[1].x0 - tight[1].x0) * factor + 2 * gap
    tick_width = max(
        sum(t.get_window_extent(renderer).width * factor + gap for t in ax.get_xticklabels()) for ax in axes
    )
    title_size = _text_size(fig, spec.title, plot_settings.axes["title_size"])
    subtitle = f"{spec.subtitle}\nBox and connectors mark the ±1 Th view; ECDF denominator unchanged"
    subtitle_size = _text_size(fig, subtitle, plot_settings.font_sizes["small"])
    xlabel_size = _text_size(fig, spec.xlabel, plot_settings.axes["label_size"])
    required = max(
        left + right + column_gap + 2 * tick_width,
        title_size[0] + 2 * pad,
        subtitle_size[0] + 2 * pad,
        xlabel_size[0] + 2 * pad,
    )
    width_mm = next(
        value for value in sorted(set(plot_settings.preset_sizes.values())) if value * 72 / 25.4 >= required
    )
    width = width_mm * 72 / 25.4
    axes_width = (width - left - right - column_gap) / 2
    axes_height = max(axes_width, axes[0].yaxis.label.get_window_extent(renderer).height * factor + gap)
    bottom = (
        max((bound.y0 - outer.y0) * factor for bound, outer in zip(bounds, tight, strict=True))
        + xlabel_size[1]
        + gap
        + pad
    )
    axis_title_height = max((outer.y1 - bound.y1) * factor for bound, outer in zip(bounds, tight, strict=True))
    height = bottom + axes_height + axis_title_height + gap + title_size[1] + subtitle_size[1] + gap + pad
    fig.set_size_inches(width / 72, height / 72)
    for index, ax in enumerate(axes):
        ax.set_position(
            [
                (left + index * (axes_width + column_gap)) / width,
                bottom / height,
                axes_width / width,
                axes_height / height,
            ]
        )
    fig.text(pad / width, 1 - pad / height, spec.title, va="top", fontsize=plot_settings.axes["title_size"])
    fig.text(
        pad / width,
        1 - (pad + title_size[1] + gap) / height,
        subtitle,
        va="top",
        fontsize=plot_settings.font_sizes["small"],
    )
    fig.text(0.5, pad / height, spec.xlabel, ha="center", va="bottom", fontsize=plot_settings.axes["label_size"])


def _render_panel(spec: OffsetPanel, output: Path) -> dict:
    fig, axes = plt.subplots(1, 2, figsize=(4, 2))
    try:
        populations = None
        for ax in axes:
            populations = _draw_zoom(ax, spec)
            ax.set_ylim(0, 1)
            ax.set_yticks([0, 0.5, 1])
        overview, detail = axes
        overview.set_ylabel(spec.ylabel, fontsize=plot_settings.axes["label_size"])
        detail.tick_params(axis="y", labelleft=False)
        overview.set_title("Full range", fontsize=plot_settings.font_sizes["small"])
        detail.set_title("Zoom: ±1 Th", fontsize=plot_settings.font_sizes["small"])
        minimum = min(VIEW_TH[0], *(curve.samples.min() for curve in spec.curves))
        maximum = max(VIEW_TH[1], *(curve.samples.max() for curve in spec.curves))
        overview.set_xlim(minimum, maximum)
        ticks = MaxNLocator(nbins=3, min_n_ticks=2).tick_values(minimum, maximum)
        ticks = ticks[(ticks >= minimum) & (ticks <= maximum)]
        overview.set_xticks(ticks, [f"{tick:g}".replace("-", "\N{MINUS SIGN}") for tick in ticks])
        _fit_pair(fig, axes, spec)
        box = Rectangle(
            (VIEW_TH[0], 0),
            VIEW_TH[1] - VIEW_TH[0],
            1,
            fill=False,
            edgecolor=panel_style.GT_COLOR,
            linewidth=plot_settings.linewidths["small"],
            linestyle="--",
            zorder=5,
            clip_on=False,
        )
        box.set_gid("zoom-region-box")
        overview.add_patch(box)
        for height in (0, 1):
            connector = ConnectionPatch(
                xyA=(VIEW_TH[1], height),
                coordsA=overview.transData,
                xyB=(VIEW_TH[0], height),
                coordsB=detail.transData,
                color=panel_style.BASELINE_GUIDE_COLOR,
                linewidth=plot_settings.linewidths["small"],
                clip_on=False,
            )
            connector.set_gid(f"zoom-connector-{height}")
            fig.add_artist(connector)
        return {
            "quantity": spec.name,
            "view_limits_th": VIEW_TH,
            "overview_limits_th": [float(minimum), float(maximum)],
            "curves": populations,
            **panel_style.save_tile(fig, output, f"{spec.name}_connected"),
        }
    finally:
        plt.close(fig)


def render_connected(frame: pd.DataFrame, output: Path, legend_root: Path) -> dict:
    """Export linked overview/zoom panels with complete source ECDF populations.

    Parameters
    ----------
    frame : pandas.DataFrame
        Complete audited per-spectrum offsets and validity/emission flags.
    output : pathlib.Path
        Fresh directory for the paired-view figures.
    legend_root : pathlib.Path
        Existing directory holding the unchanged mode legend.

    Returns
    -------
    dict
        Shared legend references, population counts, limits and physical artwork checks.
    """
    specs = {spec.name: spec for spec in _panels(frame)}
    _require_fresh_artifacts(output, [f"{quantity}_connected" for quantity in QUANTITIES], "connected_layout.json")
    report = {
        "n_spectra": len(frame),
        "population_filter": None,
        "renormalization": None,
        "mode_legend": {
            extension: _identity(legend_root / f"mode_legend.{extension}") for extension in panel_style.EXPORT_FORMATS
        },
    }
    with mpl.rc_context():
        panel_style.apply_panel_style()
        report["panels"] = [_render_panel(specs[quantity], output) for quantity in QUANTITIES]
    with (output / "connected_layout.json").open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    return report


@app.command()
def render(
    source: Annotated[Path, typer.Option()],
    output_root: Annotated[Path, typer.Option()],
    legend_root: Annotated[Path, typer.Option()],
) -> None:
    """Add relational boxes and corner connectors to full-population zoom companions."""
    if (output_root / "source.json").exists():
        raise FileExistsError("Choose a fresh output path; source.json already exists.")
    _configure_render_logging(output_root, "render.log")
    identity = _identity(source)
    report = render_connected(pd.read_csv(source), output_root, legend_root)
    if _identity(source) != identity:
        raise RuntimeError("The audited source changed during rendering.")
    with (output_root / "source.json").open("x") as stream:
        json.dump(identity, stream, indent=2)
        stream.write("\n")
    logger.info("Rendered {} connected overview/zoom figures", len(report["panels"]))


if __name__ == "__main__":
    app()
