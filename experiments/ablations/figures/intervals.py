"""Validate interval rows and measure shared ablation-panel geometry."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from matplotlib.ticker import MaxNLocator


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

    @property
    def ci_available(self) -> bool:
        """Whether the supplied row reports an estimable confidence interval."""
        return self.status == "estimable"


def _interval_values(record: Mapping) -> tuple[list[float], str, bool]:
    keys = ("recall_percent", "lower_percent", "upper_percent")
    values = [float(record[key]) for key in keys]
    status = str(record["status"])
    if status not in {"estimable", "degenerate", "insufficient_units", "incomplete_support"}:
        raise ValueError(f"Unknown interval status: {status!r}.")
    if not math.isfinite(values[0]):
        raise ValueError("Supply finite observed point estimates.")
    if status == "estimable" and (not all(math.isfinite(value) for value in values[1:]) or values[1] > values[2]):
        raise ValueError("An available confidence interval needs finite ordered endpoints.")
    is_reference = record["is_reference"]
    if any(not 0 <= value <= 100 for value in values if math.isfinite(value)):
        raise ValueError("Absolute recall requires empirical intervals and values between zero and 100 percent.")
    return values, status, is_reference


def _rows(records: Sequence[Mapping]) -> list[IntervalRow]:
    rows = []
    identities = set()
    for record in records:
        variant, panel = str(record["variant"]), str(record["panel"])
        identity = (variant, panel)
        if not variant or not panel or identity in identities:
            raise ValueError("Each panel requires one uniquely named row per model.")
        values, status, is_reference = _interval_values(record)
        counts = [record[key] for key in ("n_spectra", "n_groups")]
        if any(not isinstance(value, Integral) or isinstance(value, bool) or value <= 0 for value in counts):
            raise ValueError("Supply positive integer spectrum and group counts.")
        label = record["label"]
        if not label:
            raise ValueError("Ablation labels must not be empty.")
        estimate, lower, upper = values
        n_spectra, n_groups = map(int, counts)
        if n_groups > n_spectra:
            raise ValueError("The backbone count cannot exceed the spectrum count.")
        rows.append(
            IntervalRow(variant, label, panel, estimate, lower, upper, status, n_spectra, n_groups, is_reference)
        )
        identities.add(identity)
    if not rows:
        raise ValueError("No completed ablation intervals were supplied.")
    return rows


def _ticks(rows: Sequence[IntervalRow]) -> tuple[np.ndarray, tuple[str, ...]]:
    lower = min(min(row.lower, row.estimate) if row.ci_available else row.estimate for row in rows)
    upper = max(max(row.upper, row.estimate) if row.ci_available else row.estimate for row in rows)
    span = upper - lower or 1.0
    ticks = MaxNLocator(nbins=4, min_n_ticks=3).tick_values(lower - span * 0.05, upper + span * 0.05)
    ticks = np.unique(np.clip(ticks, 0.0, 100.0))
    labels = tuple(f"{value:g}" for value in ticks)
    return ticks, labels
