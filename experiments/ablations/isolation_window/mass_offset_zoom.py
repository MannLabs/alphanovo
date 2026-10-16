"""Render fixed-view companions without filtering or renormalizing pooled ECDFs."""

import hashlib
import json
from pathlib import Path
from typing import Annotated

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from loguru import logger
from matplotlib.axes import Axes

from alphanovo.utils.figures.defaults import plot_settings
from experiments.ablations.figures.shared import panel_style
from experiments.ablations.isolation_window.mass_offset_plot import OffsetPanel, _panels
from experiments.ablations.isolation_window.plot import (
    _configure_render_logging,
    _ecdf,
    _fit_panel,
    _new_axis,
    _require_fresh_artifacts,
)

app = typer.Typer(no_args_is_help=True)
VIEW_TH = (-1.0, 1.0)
QUANTITIES = ("predicted_offset_th", "observed_offset_th", "raw_monoisotopic_offset_th")


def _draw_zoom(ax: Axes, spec: OffsetPanel) -> list[dict]:
    populations = []
    for curve in spec.curves:
        x, y = _ecdf(curve.samples)
        x = np.r_[min(VIEW_TH[0], x[0]), x, max(VIEW_TH[1], x[-1])]
        y = np.r_[0.0, y, 1.0]
        (line,) = ax.step(x, y, where="post", color=curve.color, linestyle=curve.linestyle)
        line.set_gid(f"ecdf-{curve.column}")
        populations.append(
            {
                "column": curve.column,
                "label": curve.label,
                "n_rows": len(curve.samples),
                "minimum_th": float(curve.samples.min()),
                "maximum_th": float(curve.samples.max()),
                "n_below_view": int(np.count_nonzero(curve.samples < VIEW_TH[0])),
                "n_above_view": int(np.count_nonzero(curve.samples > VIEW_TH[1])),
                "ecdf_at_left": float(np.count_nonzero(curve.samples <= VIEW_TH[0]) / len(curve.samples)),
                "ecdf_at_right": float(np.count_nonzero(curve.samples <= VIEW_TH[1]) / len(curve.samples)),
            }
        )
    ax.axvline(0, color=panel_style.BASELINE_GUIDE_COLOR, linestyle=":", linewidth=plot_settings.linewidths["small"])
    ax.set_xlim(*VIEW_TH)
    ax.set_xticks([-1, 0, 1], ["\N{MINUS SIGN}1", "0", "1"])
    return populations


def _render_panel(spec: OffsetPanel, output: Path) -> dict:
    fig, ax = _new_axis(spec.xlabel, spec.ylabel)
    try:
        populations = _draw_zoom(ax, spec)
        view_label = "Context" if spec.name == "observed_offset_th" else "Zoom"
        title = f"{spec.title}\n{view_label}: \N{MINUS SIGN}1 to +1 Th"
        subtitle = f"{spec.subtitle}\nFull-population ECDF; view only"
        _fit_panel(fig, ax, (title, subtitle))
        return {
            "quantity": spec.name,
            "title": title,
            "subtitle": subtitle,
            "curves": populations,
            **panel_style.save_tile(fig, output, f"{spec.name}_zoom"),
        }
    finally:
        plt.close(fig)


def _identity(path: Path) -> dict:
    with path.open("rb") as stream:
        return {"path": str(path.resolve()), "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def render_zoom(frame: pd.DataFrame, output: Path, legend_root: Path) -> dict:
    """Export view-limited companions with the full source populations retained.

    Parameters
    ----------
    frame : pandas.DataFrame
        Complete audited per-spectrum quantities and explicit emission/validity flags.
    output : pathlib.Path
        Fresh directory for editable PDF and PNG panels.
    legend_root : pathlib.Path
        Existing full-range figure directory containing the shared mode legend.

    Returns
    -------
    dict
        Full denominators, outside-view counts, physical checks and legend references.
    """
    supplied = {spec.name: spec for spec in _panels(frame)}
    _require_fresh_artifacts(output, [f"{quantity}_zoom" for quantity in QUANTITIES], "zoom_layout.json")
    legends = {
        extension: _identity(legend_root / f"mode_legend.{extension}") for extension in panel_style.EXPORT_FORMATS
    }
    report = {
        "n_spectra": len(frame),
        "view_limits_th": VIEW_TH,
        "population_filter": None,
        "renormalization": None,
        "score_filter": None,
        "isotope_correction": None,
        "outside_view_counts": "Strictly below -1 Th and strictly above +1 Th; boundary values remain visible",
        "mode_legend": legends,
        "panels": [],
    }
    with mpl.rc_context():
        panel_style.apply_panel_style()
        report["panels"] = [_render_panel(supplied[quantity], output) for quantity in QUANTITIES]
    with (output / "zoom_layout.json").open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    return report


@app.command()
def render(
    source: Annotated[Path, typer.Option(help="Unchanged audited per_spectrum_offsets.csv.")],
    output_root: Annotated[Path, typer.Option(help="Fresh destination for zoom companions.")],
    legend_root: Annotated[Path, typer.Option(help="Existing full-range figures containing mode_legend artifacts.")],
) -> None:
    """Show the complete pooled ECDFs through the authorized -1 to +1 Th view."""
    if (output_root / "source.json").exists():
        raise FileExistsError("Choose a fresh output path; source.json already exists.")
    _configure_render_logging(output_root, "render.log")
    identity = _identity(source)
    report = render_zoom(pd.read_csv(source), output_root, legend_root)
    if _identity(source) != identity:
        raise RuntimeError("The audited source changed during rendering.")
    with (output_root / "source.json").open("x") as stream:
        json.dump(identity, stream, indent=2)
        stream.write("\n")
    logger.info("Rendered {} view-only companions from {} source rows", len(report["panels"]), report["n_spectra"])


if __name__ == "__main__":
    app()
