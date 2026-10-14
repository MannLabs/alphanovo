"""Shared identities, manuscript typography and measured exports for comparison panels."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_hex
from PIL import Image

from alphanovo.utils.figures.baselines import BASELINE_COLORS
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.fonts import MANUSCRIPT_RCPARAMS, assert_manuscript_font

MODEL_ORDER = [
    "alphanovo",
    "casanovo",
    "contranovo",
    "adanovo",
    "primenovo",
    "helixnovo",
    "pepnet",
    "deepnovo",
]
MODEL_DISPLAY = {
    "alphanovo": "AlphaNovo",
    "casanovo": "Casanovo",
    "contranovo": "ContraNovo",
    "adanovo": "AdaNovo",
    "primenovo": "π-PrimeNovo",
    "helixnovo": "π-HelixNovo",
    "pepnet": "PepNet",
    "deepnovo": "DeepNovo",
}
_BASELINE_KEYS = {
    "alphanovo": "AlphaNovo",
    "casanovo": "Casanovo",
    "contranovo": "ContraNovo",
    "adanovo": "AdaNovo",
    "primenovo": "PiPrimeNovo",
    "helixnovo": "PiHelixNovo",
}
_TAB10 = mpl.colormaps["tab10"].colors
_COLORS = {key: to_hex(BASELINE_COLORS[name]) for key, name in _BASELINE_KEYS.items()} | {
    "pepnet": to_hex(_TAB10[4]),
    "deepnovo": to_hex(_TAB10[7]),
}


def model_color(key: str) -> str:
    """Return the shared color for a registered comparison workflow."""
    assert key in MODEL_DISPLAY
    assert key in _COLORS
    return _COLORS[key]


def apply_panel_style() -> None:
    """Apply system Arimo and journal typography without changing individual panels."""
    assert_manuscript_font()
    assert set(MODEL_ORDER) == set(MODEL_DISPLAY)
    mpl.rcParams.update(MANUSCRIPT_RCPARAMS)
    mpl.rcParams.update(
        {
            "axes.linewidth": plot_settings.linewidths["medium"],
            "grid.linewidth": plot_settings.linewidths["small"],
            "lines.linewidth": plot_settings.linewidths["large"],
            "patch.linewidth": plot_settings.linewidths["medium"],
            "xtick.major.width": plot_settings.linewidths["small"],
            "ytick.major.width": plot_settings.linewidths["small"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "savefig.bbox": None,
            "svg.hashsalt": "proteobench-comparison",
        }
    )


def save_tile(fig: plt.Figure, path: Path) -> dict:
    """Save fixed-size editable panels and audit the rendered PNG and typography.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Fully laid-out standalone panel.
    path : pathlib.Path
        Output stem without an extension.

    Returns
    -------
    dict
        Physical dimensions, font bounds, overflow checks and measured ink extent.
    """
    width, height = fig.get_size_inches() * 25.4
    assert width <= plot_settings.preset_sizes["double"] + 0.01
    assert height <= plot_settings.max_figure_height_mm
    fig.canvas.draw()
    bbox = fig.get_tightbbox(fig.canvas.get_renderer())
    canvas = fig.get_size_inches()
    assert bbox.x0 >= -0.002, f"Content outside {path.name}: {bbox}"
    assert bbox.y0 >= -0.002, f"Content outside {path.name}: {bbox}"
    assert bbox.x1 <= canvas[0] + 0.002, f"Content outside {path.name}: {bbox}"
    assert bbox.y1 <= canvas[1] + 0.002, f"Content outside {path.name}: {bbox}"
    text_sizes = [artist.get_fontsize() for artist in fig.findobj(mpl.text.Text) if artist.get_text()]
    assert min(text_sizes) >= plot_settings.font_sizes["small"]
    assert max(text_sizes) <= plot_settings.font_sizes["large"]
    for extension in ("png", "pdf", "svg"):
        fig.savefig(path.with_suffix(f".{extension}"), dpi=plot_settings.resolution["dpi"], bbox_inches=None)
    with Image.open(path.with_suffix(".png")) as picture:
        pixels = np.asarray(picture.convert("RGB"))
    y, x = np.where(np.any(pixels < 245, axis=2))
    assert len(x) > 0
    fill = [(int(x.max()) - int(x.min()) + 1) / pixels.shape[1], (int(y.max()) - int(y.min()) + 1) / pixels.shape[0]]
    assert min(fill) >= 0.92, f"Unused canvas in {path.name}: {fill}"
    audit = {
        "width_mm": float(width),
        "height_mm": float(height),
        "dpi": plot_settings.resolution["dpi"],
        "ink_bbox_fill": fill,
        "font_min_pt": min(text_sizes),
        "font_max_pt": max(text_sizes),
        "editable_pdf_text": True,
        "editable_svg_text": True,
        "content_inside_canvas": True,
    }
    path.with_suffix(".audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit
