"""Shared prediction cuts, page measures and publication style for Figure 5."""

from collections.abc import Iterator
from contextlib import contextmanager

import matplotlib as mpl

mpl.use("Agg")
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.fonts import MANUSCRIPT_RCPARAMS, assert_manuscript_font

MIN_SCORE = 0.9
MIN_LENGTH = 9
# Spectrum-resolved positions are letters outside ambiguous bag brackets.
MIN_RESOLVED = 9

# The page measure this experiment's artwork is authored at.
DOUBLE_COLUMN_MM = plot_settings.preset_sizes["1"]
# The target journal's artwork ceiling. Nothing here chooses a height from it -- the composite
# solves its own -- but a solved height that crosses it is a layout bug, not a tall figure.
MAX_FIGURE_HEIGHT_MM = 170
# Every panel in this experiment is a dense tile, so its body type sits at the bottom of the
# journal's 5-7 pt band rather than in the middle of it: the shared manuscript rcParams put
# axis labels, ticks and legends one step up, which buys nothing here and costs the donut a
# third of its ring and the schematic real column width. The sizes still come from
# `plot_settings`, one step down the same scale, so no literal enters a `fontsize=` argument.
BODY_PT = plot_settings.font_sizes["small"]
EXPERIMENT_RCPARAMS = MANUSCRIPT_RCPARAMS | {
    "font.size": BODY_PT,
    "axes.labelsize": BODY_PT,
    "axes.titlesize": BODY_PT,
    "xtick.labelsize": BODY_PT,
    "ytick.labelsize": BODY_PT,
    "legend.fontsize": BODY_PT,
    "legend.title_fontsize": BODY_PT,
}


@contextmanager
def manuscript_style() -> Iterator[None]:
    """Draw under the experiment rcParams, refusing matplotlib's silent font fallback.

    Every geometry the figure modules solve -- label collisions, reserved bands, ink fill --
    is measured from rendered text extents, so a machine without Arimo would not merely
    restyle the figure, it would lay it out against a different face's metrics. Fail instead.
    """
    assert_manuscript_font()
    with mpl.rc_context(EXPERIMENT_RCPARAMS):
        yield


def mm_to_inches(value: float) -> float:
    """Convert millimetres to inches."""
    return value / 25.4


def publication_figure_size(width_mm: float, height_mm: float) -> tuple[float, float]:
    """Return a publication figure size in Matplotlib inches."""
    return mm_to_inches(width_mm), mm_to_inches(height_mm)
