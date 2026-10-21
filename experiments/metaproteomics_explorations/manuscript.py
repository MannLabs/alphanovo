"""Supply shared prediction thresholds and drawing settings for Figure 5.

Input-building modules import the minimum prediction score, peptide length and
number of resolved residues; the latter counts letters outside ambiguous bags.
Those callers apply the filters. This module only declares their shared values.

Drawing modules use the page dimensions, size conversions and
``manuscript_style`` context manager. The context checks that Arimo is installed,
temporarily applies the experiment's Matplotlib settings, then restores the
previous settings. These helpers return dimensions or configure drawing; they
do not load predictions, select scientific populations or write figure files.
"""

from collections.abc import Iterator
from contextlib import contextmanager

import matplotlib as mpl

mpl.use("Agg")
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.fonts import MANUSCRIPT_RCPARAMS, assert_manuscript_font

PREDICTION_SCORE_MIN = 0.9
PEPTIDE_LENGTH_MIN = 9
# Spectrum-resolved positions are letters outside ambiguous bag brackets.
RESOLVED_RESIDUE_COUNT_MIN = 9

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
BODY_FONT_SIZE_PT = plot_settings.font_sizes["small"]
EXPERIMENT_RCPARAMS = MANUSCRIPT_RCPARAMS | {
    "font.size": BODY_FONT_SIZE_PT,
    "axes.labelsize": BODY_FONT_SIZE_PT,
    "axes.titlesize": BODY_FONT_SIZE_PT,
    "xtick.labelsize": BODY_FONT_SIZE_PT,
    "ytick.labelsize": BODY_FONT_SIZE_PT,
    "legend.fontsize": BODY_FONT_SIZE_PT,
    "legend.title_fontsize": BODY_FONT_SIZE_PT,
}


@contextmanager
def manuscript_style() -> Iterator[None]:
    """Temporarily apply the experiment's drawing settings after checking Arimo.

    Figure layouts use rendered text measurements to place labels and reserve
    space. A different font would change those measurements, so a missing Arimo
    font raises an error instead of silently substituting another font.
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
