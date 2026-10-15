"""Render pooled raw precursor offsets, recorded widths and prediction errors."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from loguru import logger
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from alphanovo.utils.figures.defaults import plot_settings
from experiments.ablations.figures.shared import panel_style
from experiments.ablations.isolation_window.application_plot import _legend
from experiments.ablations.isolation_window.plot import (
    MODE_LABELS,
    MODES,
    _color,
    _configure_render_logging,
    _ecdf,
    _fit_panel,
    _new_axis,
    _require_fresh_artifacts,
)

app = typer.Typer(no_args_is_help=True)
PANEL_NAMES = (
    "observed_offset_th",
    "raw_monoisotopic_offset_th",
    "predicted_offset_th",
    "window_half_width_ppm",
    "prediction_observed_error_ppm",
    "prediction_raw_mono_error_ppm",
)


@dataclass(frozen=True)
class OffsetCurve:
    """A supplied pooled quantity and its shared visual encoding."""

    column: str
    label: str
    samples: np.ndarray
    color: str
    linestyle: str = "-"


@dataclass(frozen=True)
class OffsetPanel:
    """Complete axes labels and supplied curves for one physical panel."""

    name: str
    title: str
    xlabel: str
    ylabel: str
    subtitle: str
    curves: tuple[OffsetCurve, ...]
    zero_reference: bool


def _mode_curves(
    frame: pd.DataFrame, quantity: str, reference_valid: pd.Series | None = None
) -> tuple[OffsetCurve, ...]:
    curves = []
    for mode in MODES:
        emitted = frame[f"{mode}_emitted"]
        if not pd.api.types.is_bool_dtype(emitted.dtype) or emitted.isna().any():
            raise ValueError("Emission flags must be explicit booleans for every evaluated row.")
        defined = emitted if reference_valid is None else emitted & reference_valid
        column = f"{mode}_{quantity}"
        values = frame.loc[defined, column].to_numpy(dtype=float)
        if values.size == 0 or not np.isfinite(values).all():
            raise ValueError("Every included prediction requires a finite supplied offset; no rows may be dropped.")
        if frame.loc[~defined, column].notna().any():
            raise ValueError("Quantities outside their explicit reference and emission population must remain missing.")
        curves.append(OffsetCurve(column, MODE_LABELS[mode], values, _color(mode)))
    return tuple(curves)


def _prediction_count_label(curves: tuple[OffsetCurve, ...]) -> str:
    counts = {len(curve.samples) for curve in curves}
    if len(counts) == 1:
        return f"All emissions; n = {next(iter(counts)):,} per mode\nNo score filter or isotope correction"
    return "All emissions; no score filter\n" + "; ".join(
        f"{curve.label}: n = {len(curve.samples):,}" for curve in curves
    )


def _raw_panels(frame: pd.DataFrame) -> tuple[OffsetPanel, ...]:
    valid = frame["raw_monoisotopic_mz_valid"]
    if not pd.api.types.is_bool_dtype(valid.dtype) or valid.isna().any():
        raise ValueError("Direct raw-mono validity must be an explicit boolean for every spectrum.")
    offset = frame.loc[valid, "raw_monoisotopic_offset_th"].to_numpy(dtype=float)
    if offset.size == 0 or not np.isfinite(offset).all():
        raise ValueError("Valid direct raw-mono estimates require finite offsets and a nonempty population.")
    if frame.loc[~valid, "raw_monoisotopic_offset_th"].notna().any():
        raise ValueError("Missing direct raw-mono estimates must remain missing, without centre substitution.")
    errors = _mode_curves(frame, "prediction_raw_mono_error_ppm", valid)
    counts = {len(curve.samples) for curve in errors}
    denominator = (
        f"Valid raw + emitted: n = {next(iter(counts)):,} per mode"
        if len(counts) == 1
        else "; ".join(f"{curve.label}: n = {len(curve.samples):,}" for curve in errors)
    )
    return (
        OffsetPanel(
            "raw_monoisotopic_offset_th",
            "Raw monoisotopic precursor offset",
            "Raw monoisotopic m/z \N{MINUS SIGN} window centre\nSigned offset (Th)",
            "Cumulative fraction\nof valid raw estimates",
            f"Direct trailer estimates; n = {offset.size:,}\nFrom {len(frame):,} pooled spectra",
            (OffsetCurve("raw_monoisotopic_offset_th", "Raw monoisotopic precursor", offset, panel_style.GT_COLOR),),
            zero_reference=True,
        ),
        OffsetPanel(
            "prediction_raw_mono_error_ppm",
            "Prediction\N{EN DASH}raw precursor error",
            "Predicted m/z \N{MINUS SIGN} raw monoisotopic m/z\nError (ppm; raw m/z denominator)",
            "Cumulative fraction\nof emissions with valid raw m/z",
            f"{denominator}\nFrom {len(frame):,} spectra; no score filter",
            errors,
            zero_reference=True,
        ),
    )


def _panels(frame: pd.DataFrame) -> tuple[OffsetPanel, ...]:
    if frame.empty:
        raise ValueError("Pooled offset figures require the complete nonempty input population.")
    prediction_curves = _mode_curves(frame, "predicted_offset_th")
    error_curves = _mode_curves(frame, "prediction_observed_error_ppm")
    observed = OffsetCurve(
        "observed_offset_th",
        "Model-input precursor",
        frame["observed_offset_th"].to_numpy(dtype=float),
        panel_style.GT_COLOR,
    )
    widths = tuple(
        OffsetCurve(
            f"window_{side}_half_width_ppm",
            f"{side.capitalize()} half-width",
            frame[f"window_{side}_half_width_ppm"].to_numpy(dtype=float),
            color,
            linestyle,
        )
        for side, color, linestyle in (
            ("lower", panel_style.GT_COLOR, "-"),
            ("upper", panel_style.BASELINE_GUIDE_COLOR, "--"),
        )
    )
    for curve in (observed, *widths):
        if not np.isfinite(curve.samples).all():
            raise ValueError("Every evaluated spectrum requires finite observed offsets and window widths.")
    if any((curve.samples < 0).any() for curve in widths):
        raise ValueError("Recorded lower and upper half-widths must be nonnegative.")
    spectra_label = f"All pooled spectra; n = {len(frame):,}\nEvery row retained"
    return (
        OffsetPanel(
            "observed_offset_th",
            "Model-input precursor offset",
            "Model-input m/z \N{MINUS SIGN} window centre\nSigned offset (Th)",
            "Cumulative fraction\nof all spectra",
            spectra_label,
            (observed,),
            zero_reference=True,
        ),
        OffsetPanel(
            "predicted_offset_th",
            "Predicted peptide precursor offset",
            "Predicted m/z \N{MINUS SIGN} window centre\nSigned offset (Th)",
            "Cumulative fraction\nof emitted predictions",
            _prediction_count_label(prediction_curves),
            prediction_curves,
            zero_reference=True,
        ),
        OffsetPanel(
            "window_half_width_ppm",
            "Recorded isolation half-widths",
            "Recorded half-width (ppm)\nDenominator: window centre m/z",
            "Cumulative fraction\nof all spectra",
            spectra_label,
            widths,
            zero_reference=False,
        ),
        OffsetPanel(
            "prediction_observed_error_ppm",
            "Prediction\N{EN DASH}model-input error",
            "Predicted m/z \N{MINUS SIGN} model-input m/z\nError (ppm; model-input m/z denominator)",
            "Cumulative fraction\nof emitted predictions",
            _prediction_count_label(error_curves),
            error_curves,
            zero_reference=True,
        ),
        *_raw_panels(frame),
    )


def _render_panel(spec: OffsetPanel, output: Path) -> dict:
    fig, ax = _new_axis(spec.xlabel, spec.ylabel)
    try:
        for curve in spec.curves:
            x, y = _ecdf(curve.samples)
            (line,) = ax.step(x, y, where="post", color=curve.color, linestyle=curve.linestyle)
            line.set_gid(f"ecdf-{curve.column}")
        lower = min(float(curve.samples.min()) for curve in spec.curves)
        upper = max(float(curve.samples.max()) for curve in spec.curves)
        if spec.zero_reference:
            ax.axvline(
                0, color=panel_style.BASELINE_GUIDE_COLOR, linestyle=":", linewidth=plot_settings.linewidths["small"]
            )
            lower, upper = min(0.0, lower), max(0.0, upper)
        if lower != upper:
            ax.set_xlim(lower, upper)
        ticks = MaxNLocator(nbins=3, min_n_ticks=2).tick_values(*ax.get_xlim())
        ticks = ticks[(ticks >= ax.get_xlim()[0]) & (ticks <= ax.get_xlim()[1])]
        ax.set_xticks(ticks, [f"{tick:g}".replace("-", "\N{MINUS SIGN}") for tick in ticks])
        _fit_panel(fig, ax, (spec.title, spec.subtitle))
        return {
            "quantity": spec.name,
            "xlabel": spec.xlabel,
            "ylabel": spec.ylabel,
            "curves": [
                {
                    "column": curve.column,
                    "label": curve.label,
                    "n_rows": len(curve.samples),
                    "minimum": float(curve.samples.min()),
                    "maximum": float(curve.samples.max()),
                }
                for curve in spec.curves
            ],
            **panel_style.save_tile(fig, output, spec.name),
        }
    finally:
        plt.close(fig)


def render_offsets(frame: pd.DataFrame, output: Path) -> dict:
    """Export full-range pooled ECDFs, preserving every supplied repeated row.

    Parameters
    ----------
    frame : pandas.DataFrame
        Per-spectrum offsets, widths, raw prediction errors and boolean emission
        flags from the audited paired analysis. No confidence filter is applied.
    output : pathlib.Path
        Fresh local directory for separate editable PDF/SVG and PNG artifacts.

    Returns
    -------
    dict
        Curve populations, full extrema, physical artwork checks and interpretation.
    """
    specs = _panels(frame)
    _require_fresh_artifacts(output, [*PANEL_NAMES, "mode_legend", "width_legend"], "mass_offset_layout.json")
    report = {
        "n_spectra": len(frame),
        "duplicate_rows_preserved": True,
        "score_filter": None,
        "isotope_correction": None,
        "tail_trimming": None,
        "half_width_ppm": "1e6 * recorded offset / recorded isolation-window centre",
        "prediction_observed_error_ppm": "1e6 * (saved predicted m/z - audited observed m/z) / audited observed m/z",
        "prediction_mass": "supplied raw monoisotopic predicted m/z; no isotope shift",
        "observed_reference": "Model-input precursor m/z from historical alpharaw dda=False; sourced from isolation centre",
        "raw_reference": "Direct raw monoisotopic trailer estimate; no substitution for missing estimates",
        "prediction_raw_mono_error_ppm": "1e6 * (saved predicted m/z - direct raw monoisotopic m/z) / direct raw monoisotopic m/z",
        "panels": [],
    }
    with mpl.rc_context():
        panel_style.apply_panel_style()
        report["panels"] = [_render_panel(spec, output) for spec in specs]
        mode_handles = [Line2D([], [], color=_color(mode), label=MODE_LABELS[mode]) for mode in MODES]
        width_handles = [
            Line2D([], [], color=curve.color, linestyle=curve.linestyle, label=curve.label) for curve in specs[2].curves
        ]
        report["mode_legend"] = _legend(mode_handles, output, "mode_legend")
        report["width_legend"] = _legend(width_handles, output, "width_legend")
    (output / "mass_offset_layout.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


@app.command()
def render(
    source: Annotated[
        Path, typer.Option(help="Audited per_spectrum_offsets.csv from the paired inference comparison.")
    ],
    output_root: Annotated[Path, typer.Option()],
) -> None:
    """Render pooled signed offsets and both requested ppm quantities into fresh paths."""
    if (output_root / "source.json").exists():
        raise FileExistsError("Choose a fresh output path; source.json already exists.")
    _configure_render_logging(output_root, "render.log")
    report = render_offsets(pd.read_csv(source), output_root)
    with source.open("rb") as stream:
        identity = {"path": str(source.resolve()), "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
    with (output_root / "source.json").open("x") as stream:
        json.dump(identity, stream, indent=2)
        stream.write("\n")
    logger.info(
        "Rendered {} pooled panels from {} spectra to {}", len(report["panels"]), report["n_spectra"], output_root
    )


if __name__ == "__main__":
    app()
