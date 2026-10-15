"""Render supplied application coverage and paired prediction-agreement effects."""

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
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from alphanovo.utils.figures.defaults import plot_settings
from experiments.ablations.figures.shared import panel_style
from experiments.ablations.isolation_window.plot import (
    MODE_LABELS,
    MODES,
    _color,
    _configure_render_logging,
    _fit_panel,
    _new_axis,
    _require_fresh_artifacts,
)

app = typer.Typer(no_args_is_help=True)
APPLICATIONS = {
    "immunopeptidomics": "Immunopeptidomics",
    "metaproteomics": "Metaproteomics",
    "plasma": "Plasma",
}
OPERATING_POINTS = {"score_ge_zero": "Score ≥ 0", "all_emitted": "All emitted predictions"}
STATES = {
    "both_retained_unchanged": "Both retained, mass-equivalent",
    "both_retained_changed": "Both retained, mass-different",
    "ppm_only": "Retained only with 50 ppm",
    "window_only": "Retained only with recorded window",
    "neither_retained": "Neither retained",
}


def _state_style(state: str) -> dict:
    colors = {
        "both_retained_unchanged": mpl.colors.to_rgba(panel_style.BASELINE_GUIDE_COLOR, 0.3),
        "both_retained_changed": panel_style.GT_COLOR,
        "ppm_only": panel_style.REFERENCE_COLOR,
        "window_only": panel_style.model_color("alphanovo"),
        "neither_retained": "white",
    }
    return {
        "facecolor": colors[state],
        "edgecolor": panel_style.BASELINE_GUIDE_COLOR,
        "linewidth": plot_settings.linewidths["small"],
        "hatch": "//" if state == "both_retained_changed" else ".." if state == "neither_retained" else None,
    }


def _validate_transitions(emissions: pd.DataFrame, rows: pd.DataFrame, count: int) -> None:
    if len(rows) != len(STATES) or set(rows["state"]) != set(STATES):
        raise ValueError("Each operating point requires all five paired emission states exactly once.")
    if (rows["count"] < 0).any() or rows["count"].sum() != count:
        raise ValueError("Paired emission states must partition every evaluated spectrum.")
    if not np.isclose(
        rows["fraction_of_all_spectra"],
        rows["count"] / count,
        rtol=2 * np.finfo(float).eps,
        atol=np.finfo(float).eps,
    ).all():
        raise ValueError("Paired fractions must retain all evaluated spectra in the denominator.")
    states = rows.set_index("state")["count"]
    both = states["both_retained_unchanged"] + states["both_retained_changed"]
    for mode in MODES:
        retained = emissions.loc[emissions["mode"] == mode, "n_retained"].iloc[0]
        if retained != both + states[f"{mode}_only"]:
            raise ValueError("Coverage and paired-change tables disagree on retained spectrum counts.")


def _validate_application(summary: pd.DataFrame, changes: pd.DataFrame, application: str) -> None:
    emissions = summary.loc[summary["application"] == application]
    transitions = changes.loc[changes["application"] == application]
    expected = {(point, mode) for point in OPERATING_POINTS for mode in MODES}
    identities = emissions[["operating_point", "mode"]]
    if len(identities) != len(expected) or set(identities.itertuples(index=False, name=None)) != expected:
        raise ValueError("Each application requires both modes at both operating points.")
    count = emissions["n_spectra"].iloc[0]
    if count <= 0 or not emissions["n_spectra"].eq(count).all() or not transitions["n_spectra"].eq(count).all():
        raise ValueError("All application panels must share their original positive spectrum denominator.")
    if not np.isclose(
        emissions["coverage"], emissions["n_retained"] / count, rtol=2 * np.finfo(float).eps, atol=np.finfo(float).eps
    ).all():
        raise ValueError("Supplied coverage disagrees with its retained count and spectrum denominator.")
    if not emissions["n_retained"].between(0, count).all():
        raise ValueError("Retained counts must lie within the evaluated spectrum population.")
    if set(transitions["operating_point"]) != set(OPERATING_POINTS):
        raise ValueError("Prediction changes require exactly the two declared operating points.")
    for point in OPERATING_POINTS:
        _validate_transitions(
            emissions.loc[emissions["operating_point"] == point],
            transitions.loc[transitions["operating_point"] == point],
            int(count),
        )


def _validate(summary: pd.DataFrame, changes: pd.DataFrame) -> pd.DataFrame:
    selected = changes.loc[changes["agreement_definition"] == "mass_matched"].copy()
    if set(summary["application"]) != set(APPLICATIONS) or set(selected["application"]) != set(APPLICATIONS):
        raise ValueError("Application effects require the three approved application aggregates.")
    for application in APPLICATIONS:
        _validate_application(summary, selected, application)
    return selected


def _application_axis(summary: pd.DataFrame, xlabel: str) -> tuple[Figure, Axes]:
    fig, ax = _new_axis(xlabel, "")
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.set_ylim(len(APPLICATIONS) - 0.5, -0.5)
    labels = []
    for key, label in APPLICATIONS.items():
        count = int(summary.loc[summary["application"] == key, "n_spectra"].iloc[0])
        labels.append(f"{label}\nn = {count:,} spectra")
    ax.set_yticks(np.arange(len(labels)), labels, fontsize=plot_settings.axes["tick_size"])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    return fig, ax


def _coverage(summary: pd.DataFrame, point: str, output: Path) -> dict:
    selected = summary.loc[summary["operating_point"] == point]
    fig, ax = _application_axis(selected, "Retained / all spectra (%)")
    try:
        for index, application in enumerate(APPLICATIONS):
            rows = selected.loc[selected["application"] == application].set_index("mode")
            for mode, displacement in zip(MODES, (-0.12, 0.12), strict=True):
                (marker,) = ax.plot(
                    [100 * rows.loc[mode, "coverage"]],
                    [index + displacement],
                    color=_color(mode),
                    linestyle="none",
                    marker=panel_style.model_marker("alphanovo"),
                    markersize=np.sqrt(plot_settings.marker_sizes["medium"]),
                    markeredgewidth=plot_settings.linewidths["small"],
                )
                marker.set_gid(f"coverage-{application}-{mode}")
        _fit_panel(fig, ax, ("Prediction coverage", OPERATING_POINTS[point]))
        return {"operating_point": point, **panel_style.save_tile(fig, output, f"coverage_{point}")}
    finally:
        plt.close(fig)


def _changes(changes: pd.DataFrame, point: str, output: Path) -> dict:
    selected = changes.loc[changes["operating_point"] == point]
    fig, ax = _application_axis(selected, "Fraction of all spectra (%)")
    try:
        for index, application in enumerate(APPLICATIONS):
            rows = selected.loc[selected["application"] == application].set_index("state")
            left = 0.0
            for state in STATES:
                width = 100 * float(rows.loc[state, "fraction_of_all_spectra"])
                bars = ax.barh(index, width, left=left, height=0.55, **_state_style(state))
                bars[0].set_gid(f"paired-state-{application}-{state}")
                left += width
        _fit_panel(fig, ax, ("Paired prediction changes", f"{OPERATING_POINTS[point]}\nMass-equivalence agreement"))
        return {"operating_point": point, **panel_style.save_tile(fig, output, f"prediction_changes_{point}")}
    finally:
        plt.close(fig)


def _legend(handles: list[Line2D] | list[Patch], output: Path, name: str) -> dict:
    fig = plt.figure(figsize=(plot_settings.preset_sizes["single"] / 25.4, 1))
    try:
        legend = fig.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(0, 1),
            borderaxespad=0,
            borderpad=0,
            fontsize=plot_settings.legend["font_size"],
            handlelength=2,
            handletextpad=0.5,
        )
        fig.canvas.draw()
        bounds = legend.get_window_extent(fig.canvas.get_renderer())
        pad_x, pad_y = plot_settings.linewidths["large"] / 72, plot_settings.linewidths["small"] / 72
        fig.set_size_inches(bounds.width / fig.dpi + 2 * pad_x, bounds.height / fig.dpi + 2 * pad_y)
        legend.set_bbox_to_anchor((pad_x / fig.get_figwidth(), 1 - pad_y / fig.get_figheight()))
        return panel_style.save_tile(fig, output, name)
    finally:
        plt.close(fig)


def render_effects(summary: pd.DataFrame, changes: pd.DataFrame, output: Path) -> dict:
    """Render spectrum-weighted application effects without correctness estimates.

    Parameters
    ----------
    summary : pandas.DataFrame
        Supplied application emission counts and coverage at both operating points.
    changes : pandas.DataFrame
        Supplied complete paired prediction-state counts; selects mass-matched agreement.
    output : pathlib.Path
        Fresh ignored output directory for separate panels and legends.

    Returns
    -------
    dict
        Source-denominator descriptions, complete category identities and measured artwork geometry.
    """
    selected = _validate(summary, changes)
    stems = [f"{family}_{point}" for family in ("coverage", "prediction_changes") for point in OPERATING_POINTS]
    _require_fresh_artifacts(output, [*stems, "mode_legend", "change_legend"], "application_layout.json")
    report = {
        "denominator": "all evaluated spectra within each application",
        "aggregation": "supplied spectrum-weighted counts, not means of sample rates",
        "agreement": "production NOVOR peptide mass matching; prediction-to-prediction agreement, not correctness",
        "confidence_intervals": "none",
        "states": STATES,
        "panels": [],
    }
    with mpl.rc_context():
        panel_style.apply_panel_style()
        mpl.rcParams["hatch.linewidth"] = plot_settings.linewidths["small"]
        for point in OPERATING_POINTS:
            report["panels"].extend([_coverage(summary, point, output), _changes(selected, point, output)])
        mode_handles = [
            Line2D(
                [],
                [],
                color=_color(mode),
                linestyle="-",
                marker=panel_style.model_marker("alphanovo"),
                markeredgewidth=plot_settings.linewidths["small"],
                label=MODE_LABELS[mode],
            )
            for mode in MODES
        ]
        change_handles = [Patch(label=label, **_state_style(state)) for state, label in STATES.items()]
        report["mode_legend"] = _legend(mode_handles, output, "mode_legend")
        report["change_legend"] = _legend(change_handles, output, "change_legend")
    (output / "application_layout.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


@app.command()
def render(
    analysis_root: Annotated[Path, typer.Option(help="Directory containing application aggregate CSV tables.")],
    output_root: Annotated[Path, typer.Option()],
) -> None:
    """Export separate coverage/change panels and legends into fresh paths."""
    _configure_render_logging(output_root, "render.log")
    report = render_effects(
        pd.read_csv(analysis_root / "application_emission_summary.csv"),
        pd.read_csv(analysis_root / "application_prediction_changes.csv"),
        output_root,
    )
    logger.info("Rendered {} application effect panels to {}", len(report["panels"]), output_root)


if __name__ == "__main__":
    app()
