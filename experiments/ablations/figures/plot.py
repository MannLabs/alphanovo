"""Render supplied paired ablation effects; never compute estimates or intervals."""

import json
import math
import re
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from numbers import Integral
from pathlib import Path
from typing import Annotated

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import typer
from loguru import logger
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.logging import configure_logging
from experiments.ablations.figures.shared import panel_style

app = typer.Typer(no_args_is_help=True)
VARIANT_DISPLAY = {
    "baseline": "Baseline",
    "rope_off": "No RoPE",
    "pseudo_none": "No precursor pseudopeaks",
    "rope_off_pseudo_none": "No RoPE + pseudopeaks",
    "loss_ce_only": "Cross-entropy only",
    "direction_c_to_n_train": "C-to-N training only",
    "bootstrap_none": "No training-data expansion",
    "massive_deleaked": "MassiveKB",
    "direction_n_to_c": "N-to-C only",
    "direction_c_to_n": "C-to-N only",
    "direction_pooled": "Pooled, matched beams",
    "greedy": "Greedy decoding",
}


def _output_root(path: Path) -> Path:
    resolved = path.resolve()
    if resolved.is_relative_to(Path("/dais/fs/scratch/mleb")):
        raise ValueError("Shared source data is read-only.")
    return resolved


@dataclass(frozen=True)
class IntervalRow:
    """One supplied metric estimate and its already computed confidence interval."""

    variant: str
    label: str
    panel: str
    estimate: float
    lower: float
    upper: float
    status: str
    n_spectra: int
    n_groups: int
    is_reference: bool
    absolute: bool

    @property
    def ci_available(self) -> bool:
        """Whether the supplied row reports an estimable confidence interval."""
        return self.status in {"estimable", "reference"}


@dataclass(frozen=True)
class Layout:
    """Physical placement derived from rendered text extents, in points."""

    width: float
    height: float
    left: float
    right: float
    bottom: float
    plot_height: float
    title: str
    subtitle: str
    xlabel: str
    labels: tuple[str, ...]
    title_y: float
    subtitle_y: float
    xlabel_y: float


def _interval_values(record: Mapping, *, absolute: bool) -> tuple[list[float], str, bool]:
    keys = ("recall_percent", "lower_percent", "upper_percent") if absolute else ("delta_pp", "lower_pp", "upper_pp")
    values = [float(record[key]) for key in keys]
    status = str(record["status"]) if "status" in record else "estimable"
    if status not in {"estimable", "reference", "degenerate", "insufficient_units", "incomplete_support"}:
        raise ValueError(f"Unknown interval status: {status!r}.")
    if not math.isfinite(values[0]):
        raise ValueError("Supply finite observed point estimates.")
    if status in {"estimable", "reference"} and (
        not all(math.isfinite(value) for value in values[1:]) or values[1] > values[2]
    ):
        raise ValueError("An available confidence interval needs finite ordered endpoints.")
    if status == "reference" and values != [0.0, 0.0, 0.0]:
        raise ValueError("The reference row must have a zero effect and zero interval.")
    is_reference = record["is_reference"] if absolute else status == "reference"
    if not isinstance(is_reference, bool):
        raise TypeError("Reference membership must be explicit and boolean.")
    if absolute and (status == "reference" or any(not 0 <= value <= 100 for value in values if math.isfinite(value))):
        raise ValueError("Absolute recall requires empirical intervals and values between zero and 100 percent.")
    return values, status, is_reference


def _rows(records: Sequence[Mapping], *, absolute: bool = False) -> list[IntervalRow]:
    rows = []
    identities = set()
    for record in records:
        variant, panel = str(record["variant"]), str(record["panel"])
        identity = (variant, panel)
        if not variant or not panel or identity in identities:
            raise ValueError("Each panel requires one uniquely named row per model.")
        values, status, is_reference = _interval_values(record, absolute=absolute)
        counts = [record[key] for key in ("n_spectra", "n_groups")]
        if any(not isinstance(value, Integral) or isinstance(value, bool) or value <= 0 for value in counts):
            raise ValueError("Supply positive integer spectrum and group counts.")
        label = str(record["label"]) if "label" in record else VARIANT_DISPLAY.get(variant, variant)
        if not label:
            raise ValueError("Ablation labels must not be empty.")
        rows.append(IntervalRow(variant, label, panel, *values, status, *map(int, counts), is_reference, absolute))
        identities.add(identity)
    if not rows:
        raise ValueError("No completed ablation intervals were supplied.")
    return rows


def _text_size(fig: Figure, text: str, fontsize: float) -> tuple[float, float]:
    artist = fig.text(0, 0, text, fontsize=fontsize)
    fig.canvas.draw()
    bounds = artist.get_window_extent(fig.canvas.get_renderer())
    artist.remove()
    return bounds.width * 72 / fig.dpi, bounds.height * 72 / fig.dpi


def _wrap(fig: Figure, text: str, fontsize: float, width: float) -> str:
    lines = []
    for paragraph in text.splitlines():
        words = paragraph.split()
        line = ""
        for word in words:
            if _text_size(fig, word, fontsize)[0] > width:
                raise ValueError(f"Text cannot fit a manuscript panel: {word!r}.")
            candidate = f"{line} {word}".strip()
            if line and _text_size(fig, candidate, fontsize)[0] > width:
                lines.append(line)
                line = word
            else:
                line = candidate
        lines.append(line)
    return "\n".join(lines)


def _ticks(rows: Sequence[IntervalRow], *, absolute: bool = False) -> tuple[np.ndarray, tuple[str, ...]]:
    lower = min(min(row.lower, row.estimate) if row.ci_available else row.estimate for row in rows)
    upper = max(max(row.upper, row.estimate) if row.ci_available else row.estimate for row in rows)
    if not absolute:
        lower, upper = min(0.0, lower), max(0.0, upper)
    span = upper - lower or 1.0
    ticks = MaxNLocator(nbins=4, min_n_ticks=3).tick_values(lower - span * 0.05, upper + span * 0.05)
    if absolute:
        ticks = np.unique(np.clip(ticks, 0.0, 100.0))
    labels = tuple(f"{value:g}".replace("-", "\N{MINUS SIGN}") for value in ticks)
    return ticks, labels


def _row_labels(rows: Sequence[IntervalRow]) -> tuple[tuple[str, ...], str]:
    counts = {(row.n_spectra, row.n_groups) for row in rows}
    labels = tuple(row.label if row.ci_available else f"{row.label}\nCI unavailable" for row in rows)
    if len(counts) == 1:
        spectra, groups = next(iter(counts))
        return labels, f"n = {spectra:,} spectra; g = {groups:,} groups; 95% CI"
    return (
        tuple(
            f"{label}\nn = {row.n_spectra:,} spectra; g = {row.n_groups:,} groups"
            for row, label in zip(rows, labels, strict=True)
        ),
        "95% CI; sample counts shown per row",
    )


def _layout(fig: Figure, rows: Sequence[IntervalRow], tick_labels: Sequence[str], labels: tuple[str, str]) -> Layout:
    medium, small = plot_settings.axes["tick_size"], plot_settings.font_sizes["small"]
    pad, gap = plot_settings.linewidths["large"], small / 2
    row_labels, subtitle = _row_labels(rows)
    label_sizes = [_text_size(fig, text, medium) for text in row_labels]
    tick_sizes = [_text_size(fig, text, medium) for text in tick_labels]
    tick_width = sum((left[0] + right[0]) / 2 + gap for left, right in pairwise(tick_sizes))
    left = pad + max(size[0] for size in label_sizes) + gap
    right = pad + tick_sizes[-1][0] / 2
    required = (left + right + tick_width) * 25.4 / 72
    widths = sorted(set(plot_settings.preset_sizes.values()))
    selected = next((width for width in widths if width >= required), None)
    if selected is None:
        raise ValueError("Ablation labels and ticks exceed the maximum manuscript width.")
    width = selected * 72 / 25.4
    text_width = width - 2 * pad
    title = _wrap(fig, rows[0].panel, plot_settings.axes["title_size"], text_width)
    subtitle = _wrap(fig, subtitle, small, text_width)
    xlabel = _wrap(fig, f"{labels[0]}\nDenominator: {labels[1]}", plot_settings.axes["label_size"], text_width)
    title_height = _text_size(fig, title, plot_settings.axes["title_size"])[1]
    subtitle_height = _text_size(fig, subtitle, small)[1]
    xlabel_height = _text_size(fig, xlabel, plot_settings.axes["label_size"])[1]
    tick_height = max(size[1] for size in tick_sizes)
    tick_band = mpl.rcParams["xtick.major.size"] + mpl.rcParams["xtick.major.pad"] + tick_height
    bottom = pad + xlabel_height + gap + tick_band
    pitch = max(plot_settings.marker_sizes["small"], *(size[1] for size in label_sizes)) + gap
    plot_height = len(rows) * pitch
    subtitle_y = bottom + plot_height + gap + subtitle_height
    title_y = subtitle_y + gap + title_height
    height = title_y + pad
    if height * 25.4 / 72 > plot_settings.max_figure_height_mm:
        raise ValueError("Too many ablation rows for one manuscript panel.")
    return Layout(
        width, height, left, right, bottom, plot_height, title, subtitle, xlabel, row_labels, title_y, subtitle_y, pad
    )


def _draw(
    fig: Figure, rows: Sequence[IntervalRow], ticks: np.ndarray, tick_labels: tuple[str, ...], layout: Layout
) -> None:
    fig.set_size_inches(layout.width / 72, layout.height / 72)
    ax = fig.add_axes(
        [
            layout.left / layout.width,
            layout.bottom / layout.height,
            (layout.width - layout.left - layout.right) / layout.width,
            layout.plot_height / layout.height,
        ]
    )
    ax.set_xlim(ticks[0], ticks[-1])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xticks(ticks, tick_labels, fontsize=plot_settings.axes["tick_size"])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.axvline(0, color=panel_style.GT_COLOR, linestyle="--", linewidth=plot_settings.linewidths["small"], zorder=1)
    for index, row in enumerate(rows):
        color = panel_style.ablation_color(row.variant, reference=row.is_reference)
        if row.ci_available:
            panel_style.draw_interval(ax, (row.lower, row.upper), index, color=color, identity=row.variant)
        (point,) = ax.plot(
            [row.estimate],
            [index],
            linestyle="none",
            marker=panel_style.model_marker("alphanovo"),
            markersize=np.sqrt(plot_settings.marker_sizes["small"]),
            markeredgewidth=plot_settings.linewidths["small"],
            color=color,
        )
        point.set_gid(f"point-{row.variant}")
        y = (layout.bottom + layout.plot_height * (1 - (index + 0.5) / len(rows))) / layout.height
        fig.text(
            plot_settings.linewidths["large"] / layout.width,
            y,
            layout.labels[index],
            ha="left",
            va="center",
            fontsize=plot_settings.axes["tick_size"],
        )
    x = plot_settings.linewidths["large"] / layout.width
    fig.text(x, layout.title_y / layout.height, layout.title, va="top", fontsize=plot_settings.axes["title_size"])
    fig.text(
        x, layout.subtitle_y / layout.height, layout.subtitle, va="top", fontsize=plot_settings.font_sizes["small"]
    )
    fig.text(
        0.5,
        layout.xlabel_y / layout.height,
        layout.xlabel,
        ha="center",
        va="bottom",
        fontsize=plot_settings.axes["label_size"],
    )


def render_panels(records: Sequence[Mapping], output_root: Path, *, metric_label: str, denominator_label: str) -> dict:
    """Render one unlettered interval panel per supplied evaluation panel.

    Parameters
    ----------
    records : sequence of mapping
        ``variant``, ``panel``, ``delta_pp``, ``lower_pp``, ``upper_pp``,
        ``n_spectra``, and ``n_groups`` are required. ``label`` is optional.
        Every interval is used exactly as supplied; absent models stay absent.
        Explicit ``degenerate``, ``insufficient_units``, or ``incomplete_support`` statuses draw their
        finite point with "CI unavailable" and no confidence interval. A
        ``reference`` status selects the neutral zero-effect reference row.
    output_root : pathlib.Path
        Configurable ignored artifact directory; use separate roots per family.
    metric_label : str
        Explicit metric description and percentage-point units.
    denominator_label : str
        Explicit population forming the metric denominator.

    Returns
    -------
    dict
        Each panel's artifact paths, physical dimensions, and measured ink fill.
    """
    if not metric_label or not denominator_label:
        raise ValueError("Metric and denominator labels are required.")
    rows = _rows(records)
    output_root = _output_root(output_root)
    groups = OrderedDict()
    for row in rows:
        groups.setdefault(row.panel, []).append(row)
    ticks, tick_labels = _ticks(rows)
    report = {"metric_label": metric_label, "denominator_label": denominator_label, "panels": {}}
    stems = set()
    with mpl.rc_context():
        panel_style.apply_panel_style()
        for panel, panel_rows in groups.items():
            stem = re.sub(r"[^a-z0-9]+", "_", panel.lower()).strip("_")
            if not stem or stem in stems:
                raise ValueError("Panel names need distinct safe filename stems.")
            stems.add(stem)
            fig = plt.figure(figsize=(max(plot_settings.preset_sizes.values()) / 25.4, 1))
            try:
                layout = _layout(fig, panel_rows, tick_labels, (metric_label, denominator_label))
                _draw(fig, panel_rows, ticks, tick_labels, layout)
                report["panels"][panel] = {
                    "variants": [row.variant for row in panel_rows],
                    "points": len(panel_rows),
                    **panel_style.save_tile(fig, output_root, stem),
                }
            finally:
                plt.close(fig)
    (output_root / "layout.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


@app.command()
def render(
    intervals: Annotated[Path, typer.Option(help="JSON list of already computed interval rows.")],
    output_root: Annotated[Path, typer.Option()] = Path("logs/ablations/figures"),
    metric_label: Annotated[str, typer.Option()] = "Peptide recall difference vs baseline (%)",
    denominator_label: Annotated[str, typer.Option()] = "all evaluated spectra",
) -> None:
    """Export supplied intervals as editable PDF/SVG and compact PNG panels."""
    output_root = _output_root(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    configure_logging(output_root / "render.log")
    records = json.loads(intervals.read_text())
    report = render_panels(records, output_root, metric_label=metric_label, denominator_label=denominator_label)
    logger.info("Rendered {} panels to {}", len(report["panels"]), output_root)


if __name__ == "__main__":
    app()
