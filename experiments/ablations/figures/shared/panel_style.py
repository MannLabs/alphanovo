"""Portable ablation subset of the benchmark suite's shared panel style.

The AlphaNovo identity and layout follow
``experiments/immunopeptidomics/shared/panel_style.py`` on ``feat/benchmark-suite``.
Typography and sizes come from the installed manuscript figure utilities.
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.image as mpimg
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text

from alphanovo.utils.figures.baselines import BASELINE_COLORS
from alphanovo.utils.figures.defaults import (
    MAX_FONT_PT,
    MAX_LINEWIDTH_PT,
    MIN_FONT_PT,
    MIN_LINEWIDTH_PT,
    plot_settings,
)
from alphanovo.utils.figures.fonts import MANUSCRIPT_RCPARAMS, assert_manuscript_font

MODEL_ORDER = ("alphanovo",)
MODEL_DISPLAY = {"alphanovo": "AlphaNovo"}
MODEL_MARKERS = {"alphanovo": "o"}
GT_COLOR = "#333333"
BASELINE_GUIDE_COLOR = "#888888"
REFERENCE_COLOR = "#000000"
ABLATION_COLORS = {
    "rope_off": "#CCB974",
    "pseudo_none": "#8C8C8C",
    "rope_off_pseudo_none": "#4C72B0",
    "loss_ce_only": "#DA8BC3",
    "direction_c_to_n_train": "#937860",
    "bootstrap_none": "#55A868",
    "massive_deleaked": "#64B5CD",
    "direction_n_to_c": "#8172B3",
    "direction_c_to_n": "#C44E52",
    "no_beam_search": "#DD8452",
}


SPECIES_COLORS = {
    "Validation: Monodelphis domestica": "#0072B2",
    "Test: Phaeodactylum tricornutum": "#009E73",
    "Test: Chromera Velia": "#D55E00",
    "Test: Oryzias latipes": "#CC79A7",
    "Test: N crassa": "#E69F00",
}
SPECIES_MARKERS = {
    "Validation: Monodelphis domestica": "o",
    "Test: Phaeodactylum tricornutum": "s",
    "Test: Chromera Velia": "^",
    "Test: Oryzias latipes": "D",
    "Test: N crassa": "v",
}


def ablation_color(variant: str, *, reference: bool) -> str:
    """Return a consistent component colour or black for a supplied baseline.

    Parameters
    ----------
    variant : str
        Declared ablation identifier.
    reference : bool
        Whether this estimate is the comparison family's reference.

    Returns
    -------
    str
        Colour shared by the point, interval and caps across all cohorts.
    """
    return REFERENCE_COLOR if reference else ABLATION_COLORS[variant]


def model_color(key: str) -> str:
    """Return the canonical benchmark colour for a model.

    Parameters
    ----------
    key : str
        Model key in ``MODEL_DISPLAY``.

    Returns
    -------
    str
        Colour resolved from the repository's shared baseline palette.
    """
    return to_hex(BASELINE_COLORS[MODEL_DISPLAY[key]])


def model_marker(key: str) -> str:
    """Return the benchmark suite's canonical model glyph.

    Parameters
    ----------
    key : str
        Model key in ``MODEL_MARKERS``.

    Returns
    -------
    str
        Matplotlib marker identifier.
    """
    return MODEL_MARKERS[key]


def draw_interval(ax: Axes, endpoints: tuple[float, float], y: float, *, color: str, identity: str) -> None:
    """Draw supplied horizontal interval endpoints with vertical end caps.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Data axes containing the observed point estimate.
    endpoints : tuple of float
        Exact, finite, ordered confidence interval endpoints.
    y : float
        Row position in data coordinates.
    color : str
        Shared figure-family colour.
    identity : str
        Unique row identifier retained in the vector exports.
    """
    lower, upper = endpoints
    assert np.isfinite([lower, upper, y]).all()
    assert lower <= upper
    (interval,) = ax.plot([lower, upper], [y, y], color=color, linewidth=plot_settings.linewidths["large"])
    interval.set_gid(f"interval-{identity}")
    (caps,) = ax.plot(
        [lower, upper],
        [y, y],
        linestyle="none",
        marker="|",
        markersize=np.sqrt(plot_settings.marker_sizes["medium"]),
        markeredgewidth=plot_settings.linewidths["medium"],
        color=color,
    )
    caps.set_gid(f"caps-{identity}")


def apply_panel_style() -> None:
    """Apply strict manuscript typography and the benchmark panel geometry."""
    assert_manuscript_font()
    mpl.rcParams.update(MANUSCRIPT_RCPARAMS)
    mpl.rcParams.update(
        {
            "font.size": plot_settings.font_sizes["medium"],
            "axes.linewidth": plot_settings.linewidths["medium"],
            "grid.linewidth": plot_settings.linewidths["small"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": plot_settings.linewidths["large"],
            "lines.markersize": np.sqrt(plot_settings.marker_sizes["small"]),
            "patch.linewidth": plot_settings.linewidths["medium"],
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3.5,
            "xtick.major.width": plot_settings.linewidths["small"],
            "xtick.major.pad": 3.5,
            "ytick.major.width": plot_settings.linewidths["small"],
            "legend.frameon": False,
            "figure.dpi": plot_settings.resolution["dpi"],
            "savefig.dpi": plot_settings.resolution["dpi"],
            "savefig.bbox": None,
        }
    )


def _validate_artists(fig: Figure) -> None:
    """Reject overflowing text or visible strokes outside the artwork bands."""
    renderer = fig.canvas.get_renderer()
    bounds = fig.get_tightbbox(renderer).transformed(fig.dpi_scale_trans)
    if bounds.x0 < 0 or bounds.y0 < 0 or bounds.x1 > fig.bbox.width or bounds.y1 > fig.bbox.height:
        raise ValueError("Panel content overflows its authored canvas.")
    for artist in fig.findobj():
        if not artist.get_visible():
            continue
        if isinstance(artist, Text) and artist.get_text() and not MIN_FONT_PT <= artist.get_fontsize() <= MAX_FONT_PT:
            raise ValueError(f"Text outside manuscript type band: {artist.get_text()!r}.")
        widths = []
        if isinstance(artist, Line2D):
            if artist.get_linestyle() not in {None, "None", "none", "", " "}:
                widths.append(artist.get_linewidth())
            if artist.get_marker() not in {None, "None", "none", "", " "}:
                widths.append(artist.get_markeredgewidth())
        if isinstance(artist, Patch) and artist.get_edgecolor()[-1] > 0:
            widths.append(artist.get_linewidth())
        if any(width > 0 and not MIN_LINEWIDTH_PT <= width <= MAX_LINEWIDTH_PT for width in widths):
            raise ValueError("Panel stroke outside manuscript linewidth band.")


def ink_coverage(path: Path) -> dict[str, float | int]:
    """Measure emitted PNG ink bounds against the authored canvas.

    Parameters
    ----------
    path : pathlib.Path
        Rendered PNG with a white background.

    Returns
    -------
    dict
        Canvas dimensions and horizontal/vertical ink bounding-box fractions.
    """
    rgb = mpimg.imread(path)[..., :3]
    ys, xs = np.nonzero(np.min(rgb, axis=2) < 250 / 255)
    if len(xs) == 0:
        raise ValueError("Panel contains no rendered ink.")
    height, width = rgb.shape[:2]
    return {
        "width_px": width,
        "height_px": height,
        "ink_fraction_x": float((xs.max() - xs.min() + 1) / width),
        "ink_fraction_y": float((ys.max() - ys.min() + 1) / height),
    }


def save_tile(fig: Figure, output_root: Path, name: str) -> dict:
    """Save one compact unlettered panel at its authored physical size.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Fully laid out figure; the caller retains the manuscript style context.
    output_root : pathlib.Path
        Configurable local artifact directory.
    name : str
        Filename stem for the PNG, editable PDF, and editable SVG.

    Returns
    -------
    dict
        Artifact paths, authored dimensions, and measured ink coverage.
    """
    fig.canvas.draw()
    _validate_artists(fig)
    width, height = np.asarray(fig.get_size_inches()) * 25.4
    if width > max(plot_settings.preset_sizes.values()) or height > plot_settings.max_figure_height_mm:
        raise ValueError("Panel exceeds the manuscript physical-size limits.")
    output_root.mkdir(parents=True, exist_ok=True)
    paths = {extension: output_root / f"{name}.{extension}" for extension in ("png", "pdf", "svg")}
    for extension, path in paths.items():
        fig.savefig(path, format=extension, dpi=plot_settings.resolution["dpi"], facecolor="white", bbox_inches=None)
    coverage = ink_coverage(paths["png"])
    if min(coverage["ink_fraction_x"], coverage["ink_fraction_y"]) < 0.92:
        raise ValueError(f"Panel has excess blank margin: {coverage}.")
    return {
        "files": {extension: str(path) for extension, path in paths.items()},
        "width_mm": float(width),
        "height_mm": float(height),
        **coverage,
    }
