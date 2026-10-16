"""Validate interval rows and measure shared ablation-panel geometry."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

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
