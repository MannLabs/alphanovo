"""Render supplied paired intervals and full-population correctness transitions."""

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
from matplotlib.ticker import MaxNLocator

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.logging import configure_logging
from experiments.ablations.figures.shared import panel_style
from experiments.ablations.isolation_window.analysis import sha256
from experiments.ablations.isolation_window.application_plot import _legend
from experiments.ablations.isolation_window.plot import COHORTS, _color, _fit_panel, _new_axis

app = typer.Typer(no_args_is_help=True)
POINTS = {"score_ge_zero": "Score ≥ 0", "all_emitted": "All emitted predictions"}
POINT_COLORS = {"score_ge_zero": "window", "all_emitted": "ppm"}


def correctness_transitions(spectra: pd.DataFrame) -> pd.DataFrame:
    """Count paired correct-emission gains and losses without changing source rows.

    Parameters
    ----------
    spectra : pandas.DataFrame
        The completed analysis's paired_spectra.csv with ungated correctness.

    Returns
    -------
    pandas.DataFrame
        Each cohort's four correctness states at both existing operating points.
    """
    if spectra.empty or spectra.duplicated(["dataset", "spec_idx"]).any():
        raise ValueError("Require nonempty unique dataset/spec_idx source rows.")
    if set(spectra["dataset"]) != set(COHORTS):
        raise ValueError("Paired effects require the complete five-species cohort.")
    rows = []
    for dataset in COHORTS:
        group = spectra.loc[spectra["dataset"] == dataset]
        for mode in ("ppm", "window"):
            for quantity in ("emitted", "correct"):
                values = group[f"{mode}_{quantity}"]
                if not pd.api.types.is_bool_dtype(values.dtype) or values.isna().any():
                    raise ValueError("Emission and correctness flags must be explicit booleans.")
            emitted, correct = group[f"{mode}_emitted"], group[f"{mode}_correct"]
            if (correct & ~emitted).any() or not np.isfinite(group.loc[emitted, f"{mode}_score"]).all():
                raise ValueError("Require finite emitted scores and no correct empty predictions.")
        for point in POINTS:
            correct = {
                mode: group[f"{mode}_correct"] & ((group[f"{mode}_score"] >= 0) if point == "score_ge_zero" else True)
                for mode in ("ppm", "window")
            }
            ppm, window = correct["ppm"], correct["window"]
            counts = {
                "both_correct": int((ppm & window).sum()),
                "window_gain": int((~ppm & window).sum()),
                "window_loss": int((ppm & ~window).sum()),
                "neither_correct": int((~ppm & ~window).sum()),
            }
            rows.append({"dataset": dataset, "operating_point": point, "n_spectra": len(group), **counts})
    return pd.DataFrame(rows)


def validate_effects(differences: pd.DataFrame, transitions: pd.DataFrame) -> pd.DataFrame:
    """Require supplied recall effects to agree with the paired transition counts."""
    rows = differences.loc[differences["metric"].isin(["precision", "recall"])].copy()
    expected = {
        (dataset, point, metric) for dataset in COHORTS for point in POINTS for metric in ("precision", "recall")
    }
    keys = ["dataset", "operating_point", "metric"]
    if len(rows) != len(expected) or set(rows[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError("Require both supplied metrics and operating points for every cohort.")
    for row in rows.itertuples(index=False):
        count = transitions.loc[
            (transitions.dataset == row.dataset) & (transitions.operating_point == row.operating_point)
        ].iloc[0]
        if row.n_spectra != count.n_spectra:
            raise ValueError("Supplied effects and paired spectra have different denominators.")
        if row.metric == "recall" and not np.isclose(
            row.delta_pp, 100 * (count.window_gain - count.window_loss) / count.n_spectra, atol=1e-10, rtol=0
        ):
            raise ValueError("Supplied recall effect disagrees with paired correctness gains/losses.")
        bounds = np.asarray([row.lower_pp, row.upper_pp], dtype=float)
        if row.status == "estimable":
            if not np.isfinite(bounds).all() or bounds[0] > bounds[1] or row.undefined_replicates:
                raise ValueError("Estimable intervals require finite ordered supplied bounds.")
        elif not np.isnan(bounds).all():
            raise ValueError("Unavailable intervals must remain undefined.")
    return rows


def _axis(counts: dict, xlabel: str) -> tuple[Figure, Axes]:
    fig, ax = _new_axis(xlabel, "")
    labels = [
        f"{COHORTS[name][0].split()[0][0]}. {' '.join(COHORTS[name][0].split()[1:])}\nn = {counts[name]:,} spectra"
        for name in COHORTS
    ]
    ax.set_yticks(np.arange(len(COHORTS)), labels, fontsize=plot_settings.axes["tick_size"])
    ax.set_ylim(len(COHORTS) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.axvline(0, color=panel_style.BASELINE_GUIDE_COLOR, linestyle=":", linewidth=plot_settings.linewidths["small"])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=2))
    return fig, ax


def _fit(fig: Figure, ax: Axes, title: str, subtitle: str) -> None:
    _fit_panel(fig, ax, (title, subtitle))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    label_height = max(label.get_window_extent(renderer).height for label in ax.get_yticklabels()) * 72 / fig.dpi
    required = len(COHORTS) * (label_height + plot_settings.font_sizes["small"])
    position = ax.get_position()
    old_height = fig.get_figheight() * 72
    extra = max(0, required - position.height * old_height)
    if extra:
        new_height = old_height + extra
        fig.set_size_inches(fig.get_figwidth(), new_height / 72)
        ax.set_position(
            [
                position.x0,
                position.y0 * old_height / new_height,
                position.width,
                (position.height * old_height + extra) / new_height,
            ]
        )
        for label in fig.texts:
            x, y = label.get_position()
            label.set_position((x, 1 - (1 - y) * old_height / new_height))


def _forest(rows: pd.DataFrame, metric: str, output: Path) -> dict:
    selected = rows.loc[rows.metric == metric]
    counts = selected.groupby("dataset")["n_spectra"].first().to_dict()
    denominator = "retained predictions" if metric == "precision" else "all spectra"
    fig, ax = _axis(counts, f"Window \N{MINUS SIGN} 50 ppm {metric} (pp)\nCorrect / {denominator}")
    try:
        undefined = 0
        for index, dataset in enumerate(COHORTS):
            for point, shift in zip(POINTS, (-0.14, 0.14), strict=True):
                row = selected.loc[(selected.dataset == dataset) & (selected.operating_point == point)].iloc[0]
                color = _color(POINT_COLORS[point])
                if np.isfinite(row.delta_pp):
                    line = ax.plot(
                        [row.delta_pp],
                        [index + shift],
                        color=color,
                        marker=panel_style.model_marker("alphanovo"),
                        markersize=np.sqrt(plot_settings.marker_sizes["medium"]),
                        linestyle="none",
                    )[0]
                    line.set_gid(f"effect-{dataset}-{point}")
                if row.status == "estimable":
                    ax.hlines(
                        index + shift,
                        row.lower_pp,
                        row.upper_pp,
                        color=color,
                        linewidth=plot_settings.linewidths["medium"],
                    )
                else:
                    undefined += 1
        ax.margins(x=0.08)
        subtitle = "Supplied paired 95% backbone intervals"
        if undefined:
            subtitle += f"\n{undefined} intervals unavailable"
        _fit(fig, ax, f"Paired {metric} difference", subtitle)
        return {
            "metric": metric,
            "unavailable_intervals": undefined,
            **panel_style.save_tile(fig, output, f"{metric}_difference"),
        }
    finally:
        plt.close(fig)


def _gains(rows: pd.DataFrame, point: str, output: Path) -> dict:
    selected = rows.loc[rows.operating_point == point].set_index("dataset")
    fig, ax = _axis(
        selected.n_spectra.to_dict(), "Window gains (+) / losses (\N{MINUS SIGN})\nFraction of all spectra (%)"
    )
    try:
        for index, dataset in enumerate(COHORTS):
            row = selected.loc[dataset]
            for column, sign, shift, mode in (("window_gain", 1, -0.14, "window"), ("window_loss", -1, 0.14, "ppm")):
                value = sign * 100 * row[column] / row.n_spectra
                bar = ax.barh(index + shift, value, height=0.24, color=_color(mode))[0]
                bar.set_gid(f"correctness-{dataset}-{column}")
                ax.annotate(
                    f"n = {int(row[column]):,}",
                    (value, index + shift),
                    xytext=(sign * plot_settings.font_sizes["small"], 0),
                    textcoords="offset points",
                    ha="left" if sign > 0 else "right",
                    va="center",
                    fontsize=plot_settings.font_sizes["small"],
                )
        ax.margins(x=0.45)
        _fit(fig, ax, "Paired correctness gains and losses", f"{POINTS[point]}; every spectrum retained")
        return {"operating_point": point, **panel_style.save_tile(fig, output, f"correctness_{point}")}
    finally:
        plt.close(fig)


def render_effects(differences: pd.DataFrame, spectra: pd.DataFrame, output: Path) -> dict:
    """Render supplied intervals and derived paired counts into a fresh directory."""
    transitions = correctness_transitions(spectra)
    rows = validate_effects(differences, transitions)
    output.mkdir(parents=True, exist_ok=False)
    configure_logging(output / "render.log")
    transitions.to_csv(output / "correctness_transitions.csv", index=False)
    report = {
        "new_bootstrap": False,
        "point_intervals": "supplied differences.csv",
        "counts_denominator": "all original spectra",
        "panels": [],
    }
    with mpl.rc_context():
        panel_style.apply_panel_style()
        report["panels"] = [_forest(rows, metric, output) for metric in ("recall", "precision")]
        report["panels"].extend(_gains(transitions, point, output) for point in POINTS)
        report["point_legend"] = _legend(
            [
                Line2D(
                    [], [], color=_color(POINT_COLORS[point]), marker=panel_style.model_marker("alphanovo"), label=label
                )
                for point, label in POINTS.items()
            ],
            output,
            "operating_point_legend",
        )
        report["gain_loss_legend"] = _legend(
            [
                Patch(color=_color(mode), label=label)
                for mode, label in (
                    ("window", "Correct only with recorded window"),
                    ("ppm", "Correct only with 50 ppm"),
                )
            ],
            output,
            "gain_loss_legend",
        )
    with (output / "effect_layout.json").open("x") as stream:
        json.dump(report, stream, indent=2)
    return report


@app.command()
def render(
    analysis_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    output_root: Annotated[Path, typer.Option()],
) -> None:
    """Read the completed pairing audit and render effects without new measurements."""
    audit_path = analysis_root / "pairing_audit.json"
    audit = json.loads(audit_path.read_text())
    identities = {}
    for filename in ("differences.csv", "paired_spectra.csv"):
        path = analysis_root / filename
        digest = sha256(path)
        if digest != audit["artifacts"][filename]:
            raise ValueError(f"Completed analysis changed: {filename}")
        identities[filename] = {"path": str(path.resolve()), "sha256": digest}
    report = render_effects(
        pd.read_csv(analysis_root / "differences.csv"), pd.read_csv(analysis_root / "paired_spectra.csv"), output_root
    )
    with (output_root / "source.json").open("x") as stream:
        json.dump(
            {
                "pairing_audit": {"path": str(audit_path.resolve()), "sha256": sha256(audit_path)},
                "artifacts": identities,
            },
            stream,
            indent=2,
        )
    logger.info("Rendered {} paired effect panels: {}", len(report["panels"]), output_root)


if __name__ == "__main__":
    app()
