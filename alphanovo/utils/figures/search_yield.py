"""Stacked reference and AlphaNovo yields of a reference-only and an expanded search.

The metaproteome and plasma figures compare the same two searches of one set of spectra: one against
the reference alone and one with AlphaNovo candidates appended. Each search's bar stacks the counts
assigned to reference entries and to AlphaNovo entries, and the expanded bar carries the relative
change of the total.
"""

from collections.abc import Sequence

from matplotlib.axes import Axes
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator

from alphanovo.utils.figures import layout
from alphanovo.utils.figures.colors import BLUE, INK, MUTED
from alphanovo.utils.figures.units import PT_PER_INCH

SOURCES = (("reference", MUTED), ("AlphaNovo", BLUE))
SEARCHES = ("reference-only", "expanded")
BAR_HEIGHT = 0.6


def draw_search_yield(
    ax: Axes, reference_only: Sequence[float], expanded: Sequence[float], unit: float, suffix: str
) -> list[tuple[Rectangle, Text]]:
    """Stack each search's counts by source and annotate the expanded search's change.

    Parameters
    ----------
    ax : Axes
        Empty axes receiving the two bars.
    reference_only, expanded : sequence of float
        Counts assigned to reference and to AlphaNovo entries, in the order of ``SOURCES``.
    unit : float
        Divisor of every count on the axis and in the segment labels.
    suffix : str
        Unit suffix of the segment labels.

    Returns
    -------
    list of tuple of (Rectangle, Text)
        Each drawn segment with its label, for :func:`fit_search_yield`.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> from alphanovo.utils.figures.search_yield import draw_search_yield
    >>> fig, ax = plt.subplots()
    >>> labelled = draw_search_yield(ax, (1.81e6, 0), (1.77e6, 1.09e6), 1e6, "M")
    >>> [label.get_text() for _, label in labelled]
    ['1.81M', '1.77M', '1.09M']
    >>> ax.texts[-1].get_text()
    '+58.0%'
    """
    labelled = []
    for y, counts in ((1, reference_only), (0, expanded)):
        left = 0.0
        for count, (_, color) in zip(counts, SOURCES, strict=True):
            value = count / unit
            if not value:
                continue
            (bar,) = ax.barh(y, value, left=left, height=BAR_HEIGHT, color=color)
            label = ax.text(
                left + value / 2,
                y,
                f"{value:.2f}{suffix}",
                ha="center",
                va="center",
                color="white" if color == BLUE else INK,
            )
            labelled.append((bar, label))
            left += value
    before, after = sum(reference_only), sum(expanded)
    change = "undefined" if before == 0 else f"{100 * (after / before - 1):+.1f}%"
    ax.annotate(change, (after / unit, 0), xytext=(layout.BAR_LABEL_PAD_PT, 0), textcoords="offset points", va="center")
    longest = max(before, after) / unit
    ax.set_xticks([tick for tick in MaxNLocator(3).tick_values(0, longest) if tick <= longest])
    ax.set_yticks([1, 0], list(SEARCHES))
    ax.set_ylim(-0.5, 1.5)
    return labelled


def fit_search_yield(ax: Axes, labelled: list[tuple[Rectangle, Text]]) -> None:
    """Widen the x axis to hold the change label, then require every segment label to fit its bar.

    Parameters
    ----------
    ax : Axes
        Placed chart drawn by :func:`draw_search_yield`.
    labelled : list of tuple of (Rectangle, Text)
        The segments and labels :func:`draw_search_yield` returned.
    """
    renderer = ax.figure.canvas.get_renderer()
    padding = layout.BAR_LABEL_PAD_PT * ax.figure.dpi / PT_PER_INCH
    change = next(text for text in ax.texts if text not in {label for _, label in labelled})
    ax.set_xlim(0, change.xy[0] / (1 - (change.get_window_extent(renderer).width + 2 * padding) / ax.bbox.width))
    for bar, label in labelled:
        if label.get_window_extent(renderer).width + 2 * padding > bar.get_window_extent(renderer).width:
            raise ValueError(f"Search-yield label {label.get_text()} does not fit its bar")
