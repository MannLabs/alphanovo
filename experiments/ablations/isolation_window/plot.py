"""Render audited signed offsets and supplied native-score precision-recall curves."""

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
from matplotlib.ticker import MaxNLocator

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.logging import configure_logging
from experiments.ablations.figures.intervals import _text_size
from experiments.ablations.figures.shared import panel_style

app = typer.Typer(no_args_is_help=True)
COHORTS = {
    "Monodelphis_domestica": ("Monodelphis domestica", "Primary validation", "nontryptic"),
    "Chromera_Velia": ("Chromera velia", "Test", "nontryptic"),
    "Oryzias_latipes": ("Oryzias latipes", "Test", "nontryptic"),
    "Phaeodactylum_tricornutum": ("Phaeodactylum tricornutum", "Test", "tryptic"),
    "N_crassa": ("Neurospora crassa", "Test", "phospho"),
}
MODES = ("window", "ppm")
MODE_LABELS = {"window": "Recorded window", "ppm": "50 ppm"}
OFFSET_LABELS = {
    "observed_offset_th": "Observed precursor \N{MINUS SIGN} window centre",
    "theoretical_offset_th": "Label precursor \N{MINUS SIGN} window centre",
}


def _cohorts(frame: pd.DataFrame) -> list[str]:
    datasets = set(frame["dataset"])
    if not datasets or datasets - COHORTS.keys():
        raise ValueError(f"Unknown or empty evaluation cohorts: {datasets}.")
    for dataset in datasets:
        regimes = set(frame.loc[frame["dataset"] == dataset, "regime"])
        if regimes != {COHORTS[dataset][2]}:
            raise ValueError(f"Unexpected regime for {dataset}: {regimes}.")
    return [dataset for dataset in COHORTS if dataset in datasets]


def _color(mode: str) -> str:
    return panel_style.model_color("alphanovo") if mode == "window" else panel_style.REFERENCE_COLOR


def _require_fresh_artifacts(output_root: Path, stems: list[str], manifest: str) -> None:
    paths = [output_root / f"{stem}.{extension}" for stem in stems for extension in panel_style.EXPORT_FORMATS]
    paths.append(output_root / manifest)
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise FileExistsError(f"Choose a fresh output path; existing artifacts must be preserved: {existing}.")


def _configure_render_logging(output_root: Path, filename: str) -> None:
    log_path = output_root / filename
    if log_path.exists():
        raise FileExistsError(f"Choose a fresh output path; existing log must be preserved: {log_path}.")
    output_root.mkdir(parents=True, exist_ok=True)
    configure_logging(log_path)


def _labels(dataset: str, n_spectra: int) -> tuple[str, str]:
    title, role, regime = COHORTS[dataset]
    return title, f"{role} · {regime}\nn = {n_spectra:,} spectra"


def _new_axis(xlabel: str, ylabel: str) -> tuple[Figure, Axes]:
    fig = plt.figure(figsize=(plot_settings.preset_sizes["single"] / 25.4, 2))
    ax = fig.add_axes([0.2, 0.25, 0.7, 0.6])
    ax.set_xlabel(xlabel, fontsize=plot_settings.axes["label_size"])
    ax.set_ylabel(ylabel, fontsize=plot_settings.axes["label_size"])
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1])
    return fig, ax


def _fit_panel(fig: Figure, ax: Axes, labels: tuple[str, str]) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    factor = 72 / fig.dpi
    pad = plot_settings.linewidths["large"]
    gap = plot_settings.font_sizes["small"] / 2
    axes_bounds = ax.get_window_extent(renderer)
    bounds = ax.get_tightbbox(renderer)
    left = (axes_bounds.x0 - bounds.x0) * factor + pad
    right = (bounds.x1 - axes_bounds.x1) * factor + pad
    bottom = (axes_bounds.y0 - bounds.y0) * factor + pad
    top = max(0, bounds.y1 - axes_bounds.y1) * factor
    xlabel_width = ax.xaxis.label.get_window_extent(renderer).width * factor
    tick_width = sum(tick.get_window_extent(renderer).width * factor + gap for tick in ax.get_xticklabels())
    title_size = _text_size(fig, labels[0], plot_settings.axes["title_size"])
    subtitle_size = _text_size(fig, labels[1], plot_settings.font_sizes["small"])
    required_width = max(
        left + right + max(xlabel_width, tick_width), title_size[0] + 2 * pad, subtitle_size[0] + 2 * pad
    )
    widths = sorted(set(plot_settings.preset_sizes.values()))
    selected = next((width for width in widths if width * 72 / 25.4 >= required_width), None)
    if selected is None:
        raise ValueError("Axis labels exceed the manuscript width limit.")
    width = selected * 72 / 25.4
    plot_width = width - left - right
    ylabel_height = ax.yaxis.label.get_window_extent(renderer).height * factor
    plot_height = max(plot_width * 0.75, ylabel_height + gap)
    height = bottom + plot_height + top + title_size[1] + subtitle_size[1] + 2 * gap + pad
    fig.set_size_inches(width / 72, height / 72)
    ax.set_position([left / width, bottom / height, plot_width / width, plot_height / height])
    fig.text(pad / width, 1 - pad / height, labels[0], va="top", fontsize=plot_settings.axes["title_size"])
    fig.text(
        pad / width,
        1 - (pad + title_size[1] + gap) / height,
        labels[1],
        va="top",
        fontsize=plot_settings.font_sizes["small"],
    )


def _ecdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Offset distributions require every audited row to be finite.")
    support, counts = np.unique(values, return_counts=True)
    cumulative = counts.cumsum() / values.size
    return np.r_[support[0], support], np.r_[0.0, cumulative]


def _offset_panel(frame: pd.DataFrame, dataset: str, column: str, output_root: Path, order: int) -> dict:
    values = frame[column].to_numpy(dtype=float)
    x, y = _ecdf(values)
    fig, ax = _new_axis(f"{OFFSET_LABELS[column]}\nSigned offset (Th)", "Cumulative fraction\nof all spectra")
    try:
        (line,) = ax.step(x, y, where="post", color=panel_style.model_color("alphanovo"))
        line.set_gid(f"ecdf-{column}")
        ax.axvline(
            0, color=panel_style.BASELINE_GUIDE_COLOR, linestyle="--", linewidth=plot_settings.linewidths["small"]
        )
        lower, upper = min(0.0, values.min()), max(0.0, values.max())
        if lower == upper:
            ax.set_xlim(auto=True)
        else:
            ax.set_xlim(lower, upper)
        ticks = MaxNLocator(nbins=3, min_n_ticks=2).tick_values(*ax.get_xlim())
        ticks = ticks[(ticks >= ax.get_xlim()[0]) & (ticks <= ax.get_xlim()[1])]
        ax.set_xticks(ticks, [f"{tick:g}".replace("-", "\N{MINUS SIGN}") for tick in ticks])
        _fit_panel(fig, ax, _labels(dataset, len(frame)))
        return {
            "dataset": dataset,
            "regime": COHORTS[dataset][2],
            "quantity": column,
            "n_spectra": len(frame),
            "minimum_th": float(values.min()),
            "maximum_th": float(values.max()),
            "unique_offsets": int(np.unique(values).size),
            **panel_style.save_tile(fig, output_root, f"{order:02d}_{dataset.lower()}_{column}"),
        }
    finally:
        plt.close(fig)


def render_offsets(offsets: pd.DataFrame, output_root: Path) -> dict:
    """Render separate observed and theoretical ECDFs without tail trimming.

    Parameters
    ----------
    offsets : pandas.DataFrame
        Audited rows with dataset, regime and both signed offset columns.
    output_root : pathlib.Path
        Local artifact directory for editable PDF and PNG panels.

    Returns
    -------
    dict
        Ordered panel manifest, full offset extrema and measured ink coverage.
    """
    datasets = _cohorts(offsets)
    stems = [
        f"{order:02d}_{dataset.lower()}_{column}"
        for order, dataset in enumerate(datasets, start=1)
        for column in OFFSET_LABELS
    ]
    _require_fresh_artifacts(output_root, stems, "offset_layout.json")
    report = {"denominator": "all evaluated spectra", "isotope_corrected": False, "panels": []}
    with mpl.rc_context():
        panel_style.apply_panel_style()
        for order, dataset in enumerate(datasets, start=1):
            frame = offsets.loc[offsets["dataset"] == dataset]
            for column in OFFSET_LABELS:
                report["panels"].append(_offset_panel(frame, dataset, column, output_root, order))
    (output_root / "offset_layout.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def _validate_curves(curves: pd.DataFrame, points: pd.DataFrame) -> list[str]:
    datasets = _cohorts(curves)
    if _cohorts(points) != datasets:
        raise ValueError("Curves and operating points must contain the same cohorts.")
    for dataset in datasets:
        n_spectra = curves.loc[curves["dataset"] == dataset, "n_spectra"].iloc[0]
        for frame in (curves, points):
            rows = frame.loc[frame["dataset"] == dataset]
            if set(rows["mode"]) != set(MODES) or not rows["n_spectra"].eq(n_spectra).all() or n_spectra <= 0:
                raise ValueError(f"Both modes need the same positive spectrum denominator: {dataset}.")
            retained = rows["n_retained"] > 0
            if not np.isfinite(rows.loc[retained, ["precision", "recall", "coverage"]]).all().all():
                raise ValueError("Retained predictions require finite precision, recall and coverage.")
            if rows.loc[~retained, "precision"].notna().any():
                raise ValueError("Zero-retained precision must remain undefined.")
        expected = {(mode, point) for mode in MODES for point in ("score_ge_zero", "all_emitted")}
        observed = points.loc[points["dataset"] == dataset, ["mode", "operating_point"]]
        if len(observed) != len(expected) or set(observed.itertuples(index=False, name=None)) != expected:
            raise ValueError("Each mode needs exactly its zero-score and all-emitted operating points.")
    return datasets


def _draw_pr(ax: Axes, curves: pd.DataFrame, points: pd.DataFrame) -> list[str]:
    undefined = []
    for mode in MODES:
        curve = curves.loc[(curves["mode"] == mode) & (curves["n_retained"] > 0)].sort_values("n_retained")
        (line,) = ax.plot(curve["recall"], curve["precision"], color=_color(mode))
        line.set_gid(f"native-pr-{mode}")
        point = points.loc[(points["mode"] == mode) & (points["operating_point"] == "score_ge_zero")].iloc[0]
        if point["n_retained"] == 0:
            undefined.append(MODE_LABELS[mode])
            continue
        (marker,) = ax.plot(
            [point["recall"]],
            [point["precision"]],
            linestyle="none",
            marker=panel_style.model_marker("alphanovo"),
            markersize=np.sqrt(plot_settings.marker_sizes["medium"]),
            markeredgewidth=plot_settings.linewidths["small"],
            color=_color(mode),
        )
        marker.set_gid(f"score-ge-zero-{mode}")
    return undefined


def _pr_panel(curves: pd.DataFrame, points: pd.DataFrame, dataset: str, output_root: Path, order: int) -> dict:
    fig, ax = _new_axis("Recall (correct / all spectra)", "Precision (correct / retained)")
    try:
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        undefined = _draw_pr(ax, curves, points)
        n_spectra = int(curves["n_spectra"].iloc[0])
        title, subtitle = _labels(dataset, n_spectra)
        if undefined:
            subtitle += "\nNo score ≥ 0 emissions: " + ", ".join(undefined)
        _fit_panel(fig, ax, (title, subtitle))
        return {
            "dataset": dataset,
            "regime": COHORTS[dataset][2],
            "n_spectra": n_spectra,
            "undefined_zero_score_precision": undefined,
            **panel_style.save_tile(fig, output_root, f"{order:02d}_{dataset.lower()}_native_pr"),
        }
    finally:
        plt.close(fig)


def _legend(output_root: Path) -> dict:
    handles = [Line2D([], [], color=_color(mode), label=MODE_LABELS[mode]) for mode in MODES]
    handles.append(
        Line2D(
            [],
            [],
            color=panel_style.GT_COLOR,
            linestyle="none",
            marker=panel_style.model_marker("alphanovo"),
            markeredgewidth=plot_settings.linewidths["small"],
            label="Score ≥ 0",
        )
    )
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
        pad_x = plot_settings.linewidths["large"] / 72
        pad_y = plot_settings.linewidths["small"] / 72
        fig.set_size_inches(bounds.width / fig.dpi + 2 * pad_x, bounds.height / fig.dpi + 2 * pad_y)
        legend.set_bbox_to_anchor((pad_x / fig.get_figwidth(), 1 - pad_y / fig.get_figheight()))
        return panel_style.save_tile(fig, output_root, "legend")
    finally:
        plt.close(fig)


def render_precision_recall(curves: pd.DataFrame, points: pd.DataFrame, output_root: Path) -> dict:
    """Render paired native-score curves and supplied zero-score operating points.

    Parameters
    ----------
    curves : pandas.DataFrame
        Threshold-sweep rows produced by the paired analysis, including negatives.
    points : pandas.DataFrame
        Zero-score and all-emitted point estimates from that same analysis.
    output_root : pathlib.Path
        Local artifact directory for separate species panels and shared legend.

    Returns
    -------
    dict
        Ordered panel manifest with measured artwork geometry.
    """
    datasets = _validate_curves(curves, points)
    stems = [f"{order:02d}_{dataset.lower()}_native_pr" for order, dataset in enumerate(datasets, start=1)]
    _require_fresh_artifacts(output_root, [*stems, "legend"], "pr_layout.json")
    report = {
        "score": "native confidence including the precursor-mismatch penalty",
        "precision_denominator": "retained predictions",
        "recall_denominator": "all evaluated spectra",
        "bands": "none; paired operating-point bootstrap intervals are in differences.csv",
        "panels": [],
    }
    with mpl.rc_context():
        panel_style.apply_panel_style()
        for order, dataset in enumerate(datasets, start=1):
            report["panels"].append(
                _pr_panel(
                    curves.loc[curves["dataset"] == dataset],
                    points.loc[points["dataset"] == dataset],
                    dataset,
                    output_root,
                    order,
                )
            )
        report["legend"] = _legend(output_root)
    (output_root / "pr_layout.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


@app.command()
def offsets(
    source: Annotated[Path, typer.Option(help="Audited per-spectrum offsets.csv.")],
    output_root: Annotated[Path, typer.Option()] = Path("logs/ablations/isolation_window/figures"),
) -> None:
    """Export both full-tail signed offset distributions for each audited cohort."""
    _configure_render_logging(output_root, "offset_render.log")
    report = render_offsets(pd.read_csv(source), output_root)
    logger.info("Rendered {} signed offset panels to {}", len(report["panels"]), output_root)


@app.command()
def precision_recall(
    analysis_root: Annotated[Path, typer.Option(help="Directory containing curves.csv and operating_points.csv.")],
    output_root: Annotated[Path, typer.Option()] = Path("logs/ablations/isolation_window/figures"),
) -> None:
    """Export native-score precision-recall panels and a separate shared legend."""
    _configure_render_logging(output_root, "pr_render.log")
    report = render_precision_recall(
        pd.read_csv(analysis_root / "curves.csv"),
        pd.read_csv(analysis_root / "operating_points.csv"),
        output_root,
    )
    logger.info("Rendered {} precision-recall panels to {}", len(report["panels"]), output_root)


if __name__ == "__main__":
    app()
