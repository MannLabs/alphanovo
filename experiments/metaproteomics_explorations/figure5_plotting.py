"""Pure Figure 5 panels, taxonomy drawing and publication exports."""

import copy
import functools
import math
import subprocess
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
import matplotlib.axes
import matplotlib.figure
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.transforms
import numpy as np
import pandas as pd
import seaborn as sns
from alphapepttools.pl.colors import BaseColormaps
from lxml import etree
from matplotlib.colors import to_hex, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Ellipse, FancyBboxPatch, Patch, Polygon, Rectangle
from matplotlib.transforms import Bbox
from PIL import Image

from alphanovo.utils.figures.baselines import BASELINE_COLORS
from alphanovo.utils.figures.colors import BaseColors, BasePalettes
from alphanovo.utils.figures.defaults import plot_settings
from experiments.metaproteomics_explorations.figure5_composition import COHORT_GROUPS
from experiments.metaproteomics_explorations.manuscript import (
    BODY_FONT_SIZE_PT,
    DOUBLE_COLUMN_MM,
    MAX_FIGURE_HEIGHT_MM,
    manuscript_style,
    mm_to_inches,
    publication_figure_size,
)

SOURCE_GROUPS = (
    ("microbial", "Bacteria / archaea"),
    ("plants", "Plants"),
    ("fungi", "Fungi"),
    ("human", "Human"),
    ("viral", "Viruses"),
    ("eukaryota", "Other eukaryotes"),
    ("unresolved", "Unresolved"),
)
SVG_NAMESPACE_TAG = "{http://www.w3.org/2000/svg}"


TREE_RANKS = ["phylum", "genus", "species"]


TAXONOMY_SPECIFICITY_RANKS = ["species", "genus", "family", "order", "class", "phylum", "domain"]


TAXONOMY_SPECIFICITY_LABELS = {rank: f"{rank.capitalize()}-level LCA" for rank in TAXONOMY_SPECIFICITY_RANKS}


TREE_CAPS = {"phylum": 5, "genus": 4, "species": 2}


TREE_MIN_PARENT_SHARE = 0.02


TREE_RING_RADII = {"root": 0.175, "phylum": 0.255, "genus": 0.46, "species": 0.615}


TREE_BAR_BASE = 0.635


TREE_BAR_SPAN = 0.115


TREE_BAR_WIDTH_FRACTION = 0.68


TREE_LABEL_RADIUS = 0.765


TREE_SECTOR_ALPHA = {"phylum": 0.34, "genus": 0.72, "species": 0.86}


TREE_LABEL_LIMIT = 0.985


TREE_HUB_LINESPACING = 1.45


TREE_HUB_PAD_MM = 0.6


TREE_FIT_PASSES = 4


TREE_FIT_TOLERANCE = 0.002


TREE_FIT_FILL = 0.985


TREE_GAP_DEGREES = 22.0


TREE_RANK_LABEL_DEGREES = 90.0


_QUALITATIVE_COLORS = BasePalettes.get("qualitative", n=9)


TREE_PHYLUM_COLORS = (
    to_hex(_QUALITATIVE_COLORS[0]),
    to_hex(_QUALITATIVE_COLORS[1]),
    to_hex(BaseColormaps.get("BuPu_r")(0.45)),
    to_hex(_QUALITATIVE_COLORS[3]),
    to_hex(_QUALITATIVE_COLORS[6]),
)


TREE_GENUS_TINT_FRACTIONS = (0.0, 0.16, 0.32, 0.48, 0.64)


TREE_POOLED_FILL = to_hex(BaseColors.get("grey", lighten=-0.55))


TREE_POOLED_TEXT = to_hex(BaseColors.get("grey", lighten=-1.9))


TREE_INK = to_hex(BaseColors.get("black"))


@functools.cache
def _text_extent_mm(text: str, point_size: float, linespacing: float) -> tuple[float, float]:
    """Advance width and full stack height of ``text`` in mm, set in the manuscript font."""
    with manuscript_style():
        fig = plt.figure(figsize=(1.0, 1.0), dpi=plot_settings.resolution["dpi"])
        artist = fig.text(0.0, 0.0, text, fontsize=point_size, linespacing=linespacing)
        box = artist.get_window_extent(fig.canvas.get_renderer())
        inches_per_mm, dpi = (mm_to_inches(1.0), fig.dpi)
        plt.close(fig)
    return (box.width / dpi / inches_per_mm, box.height / dpi / inches_per_mm)


OVERVIEW_FOOTER_PAD_MM = BODY_FONT_SIZE_PT * 25.4 / 72.0 / 5


SCHEMATIC_STAGES = ("Donor", "Stool", "Digest", "LC-MS/MS")


SCHEMATIC_BRANCH = {"Technical replicates": 3, "Workflow replicates": 2, "Intra-individual": 1, "Inter-individual": 0}


SCHEMATIC_STOOL_FILL = to_hex(BaseColors.get("grey", lighten=0.45))


SCHEMATIC_VARIANT_ALPHA = 0.1
FOOD_DISPLAY_LIMIT = 12


def _format_count(n: float) -> str:
    if n >= 1000000.0:
        return f"{n / 1000000.0:.1f}M"
    if n >= 1000.0:
        return f"{n / 1000.0:.0f}k"
    return f"{n:.0f}"


def _display_taxon(name: object) -> str:
    """Return a readable taxon name without database underscores."""
    return str(name).replace("_", " ")


@dataclass
class TaxonNode:
    """One displayed taxon in the radial containment hierarchy."""

    key: str
    name: str
    rank: str
    n_peptides: int
    phylum: str | None
    pooled: bool = False
    n_catalogue: int = 0
    n_appended: int = 0
    n_an_only_species: int = 0
    source_groups: tuple[str, ...] = ()
    children: list["TaxonNode"] = field(default_factory=list)
    theta: float = 0.0
    theta_min: float = 0.0
    theta_max: float = 0.0
    radius: float = 0.0
    baseline_compared: bool = True


def _walk_tree(node: TaxonNode) -> Iterator[TaxonNode]:
    """Yield ``node`` and every descendant, parents before children."""
    yield node
    for child in node.children:
        yield from _walk_tree(child)


def _tree_leaves(root: TaxonNode) -> list[TaxonNode]:
    """Return the childless nodes in depth-first order, which is the drawn slot order."""
    return [node for node in _walk_tree(root) if not node.children]


def _split_children(counts: pd.Series, cap: int, min_rows: float) -> tuple[list[tuple[str, int]], int, int]:
    """Split a rank's counts into named children and one pooled remainder."""
    ordered = [(str(name), int(rows)) for name, rows in counts.items()]
    named = [pair for pair in ordered[:cap] if pair[1] >= min_rows]
    remainder = ordered[len(named) :]
    if len(remainder) == 1:
        named = named + remainder
        remainder = []
    return (named, sum((rows for _, rows in remainder)), len(remainder))


TREE_POOL_PLURALS = {"phylum": "phyla", "genus": "genera", "species": "species"}


def _pooled_name(count: int, rank: str) -> str:
    """Name a pooled sibling in words, so the rim never shows a bare ``+N``."""
    assert count >= 2, f"a pool of {count} should have been named by _split_children, not pooled"
    return f"{count} more {TREE_POOL_PLURALS[rank]}"


def _select_taxonomy_children(resolved: pd.DataFrame, rank: str, parent_count: int) -> tuple[list[int], list[int]]:
    identity = f"{rank}_taxid"
    counts = resolved[identity].value_counts()
    floor = 0 if rank == "phylum" else TREE_MIN_PARENT_SHARE * parent_count
    named, _, _ = _split_children(counts, TREE_CAPS[rank], floor)
    selected = [int(taxid) for taxid, _ in named]
    reserved = []
    for mask in (resolved["source_group"].eq("viral"), resolved["an_only_species"]):
        candidates = set(resolved.loc[mask, identity])
        if candidates and (not candidates.intersection(reserved)):
            preferred = next((taxid for taxid in selected if taxid in candidates), None)
            if preferred is None:
                preferred = next(int(taxid) for taxid in counts.index if taxid in candidates)
            reserved.append(preferred)
    for taxid in reserved:
        if taxid not in selected:
            if len(selected) >= TREE_CAPS[rank]:
                selected.remove(next(value for value in reversed(selected) if value not in reserved))
            selected.append(taxid)
    remaining = [int(taxid) for taxid in counts.index if taxid not in selected]
    if len(remaining) == 1:
        selected.extend(remaining)
        remaining = []
    return (selected, remaining)


def _validate_taxonomy_population(lca: pd.DataFrame) -> None:
    """Require a disjoint contribution union with justified source annotations."""
    if lca["norm"].isna().any() or lca["norm"].duplicated().any():
        raise ValueError("taxonomy requires exactly one row per normalized peptide")
    if not lca["catalogue_only"].eq(lca["catalogue"] & ~lca["appended"]).all():
        raise ValueError("catalogue_only must exclude appended peptides")
    if not (lca["catalogue"] | lca["appended"]).all():
        raise ValueError("taxonomy peptides must have accepted AN+ assignment evidence")
    if not lca["source_group"].isin((key for key, _ in SOURCE_GROUPS)).all():
        raise ValueError("taxonomy contains an unknown source group")


def _build_taxonomy_tree(lca: pd.DataFrame) -> TaxonNode:
    """Contain distinct peptides, reserving named slots for AN-only species at every rank."""
    _validate_taxonomy_population(lca)
    baseline_compared = bool(lca["an_only_species"].notna().all())

    def node_for(frame: pd.DataFrame, key: str, name: str, rank: str, phylum: str | None) -> TaxonNode:
        return TaxonNode(
            key,
            name,
            rank,
            len(frame),
            phylum,
            n_catalogue=int(frame["catalogue_only"].sum()),
            n_appended=int(frame["appended"].sum()),
            n_an_only_species=int(frame.loc[frame["an_only_species"], "species_taxid"].nunique()),
            baseline_compared=baseline_compared,
            source_groups=tuple(frame["source_group"].unique()) if rank == "phylum" else (),
        )

    def add_children(parent: TaxonNode, frame: pd.DataFrame, level: int) -> None:
        rank = TREE_RANKS[level]
        identity = f"{rank}_taxid"
        resolved = frame.loc[frame[identity].notna() & frame[rank].notna()]
        selected, remaining = _select_taxonomy_children(resolved, rank, len(frame))
        for taxid in selected:
            subset = resolved.loc[resolved[identity].eq(taxid)]
            name = str(subset[rank].iloc[0])
            phylum = name if rank == "phylum" else parent.phylum
            child = node_for(subset, f"{parent.key}/{rank}:{taxid}", name, rank, phylum)
            parent.children.append(child)
            if level + 1 < len(TREE_RANKS):
                add_children(child, subset, level + 1)
        if remaining:
            subset = resolved.loc[resolved[identity].isin(remaining)]
            child = node_for(
                subset, f"{parent.key}/{rank}-pool", _pooled_name(len(remaining), rank), rank, parent.phylum
            )
            child.pooled = True
            parent.children.append(child)

    resolved = lca.loc[lca["phylum_taxid"].notna() & lca["phylum"].notna()]
    root = node_for(resolved, "hub", "Distinct peptides", "root", None)
    add_children(root, resolved, 0)
    return root


@dataclass(frozen=True)
class TreeGeometry:
    """Containment-band radii, bar track and label radius, all with rmax = 1."""

    rings: dict[str, float]
    bar_base: float
    bar_span: float
    label_radius: float


def _tree_geometry(scale: float) -> TreeGeometry:
    """Scale the nominal tree geometry so the rim labels end inside the axes."""
    return TreeGeometry(
        rings={rank: radius * scale for rank, radius in TREE_RING_RADII.items()},
        bar_base=TREE_BAR_BASE * scale,
        bar_span=TREE_BAR_SPAN * scale,
        label_radius=TREE_LABEL_RADIUS * scale,
    )


def _tree_leaf_label(leaf: TaxonNode, *, counts_first: bool = False) -> str:
    """Keep pooled annotations compact without dropping exact contribution counts."""
    stem = leaf.name if leaf.pooled else _species_row_label(leaf.name)
    if not leaf.pooled and leaf.rank == "species" and leaf.n_an_only_species:
        stem += "*"
    counts = f"{leaf.n_catalogue:,} | {leaf.n_appended:,}"
    if leaf.pooled and leaf.n_an_only_species:
        return f"{stem}\n{counts} ({leaf.n_an_only_species:,} AN-only)"
    return f"{counts} · {stem}" if counts_first else f"{stem} · {counts}"


def _place_tree(root: TaxonNode, geometry: TreeGeometry) -> float:
    """Assign equal leaf slots, descendant angular bounds and rank radii."""
    leaves = _tree_leaves(root)
    slot_deg = (360.0 - TREE_GAP_DEGREES) / len(leaves)
    slot = np.deg2rad(slot_deg)
    first = 90.0 - TREE_GAP_DEGREES / 2.0
    for index, leaf in enumerate(leaves):
        leaf.theta = np.deg2rad(first - (index + 0.5) * slot_deg)
        leaf.theta_min = leaf.theta - slot / 2.0
        leaf.theta_max = leaf.theta + slot / 2.0

    def place(node: TaxonNode) -> None:
        node.radius = geometry.rings[node.rank]
        if node.children:
            for child in node.children:
                place(child)
            node.theta = float(np.mean([child.theta for child in node.children]))
            node.theta_min = min(child.theta_min for child in node.children)
            node.theta_max = max(child.theta_max for child in node.children)

    place(root)
    return slot


def _tree_label_scale(ax: mpl.axes.Axes, leaves: list[TaxonNode], label_pt: float) -> float:
    """Measure every rim label against the box edge it actually points at, and return the scale."""
    figure = ax.get_figure()
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    probe = ax.text(0, 0, "", fontsize=label_pt, linespacing=1.0)
    box = ax.get_window_extent(renderer)
    radius_pixels = min(box.width, box.height) / 2
    usable = TREE_LABEL_LIMIT * radius_pixels
    scale = math.inf
    for leaf in leaves:
        probe.set_text(_tree_leaf_label(leaf, counts_first=90 < np.rad2deg(leaf.theta) % 360 < 270))
        probe.set_style("normal" if leaf.pooled else "italic")
        extent = probe.get_window_extent(renderer)
        length, half_height = (extent.width, extent.height / 2.0)
        along = (abs(math.cos(leaf.theta)), abs(math.sin(leaf.theta)))
        for reach, across in (along, along[::-1]):
            if reach <= 0.0:
                continue
            room = (usable - across * half_height) / reach - length
            scale = min(scale, room / (TREE_LABEL_RADIUS * radius_pixels))
    probe.remove()
    assert scale > 0.0, (
        f"the widest rim label leaves no radius for the tree at {TREE_LABEL_LIMIT:.3f} of the box; shrink TREE_CAPS or give the panel more height"
    )
    return scale


def _tree_phylum_colors(root: TaxonNode) -> dict[str, str]:
    """Map each named phylum to its cool containment hue, in descending-count order."""
    named = [node.name for node in root.children if not node.pooled]
    return {phylum: TREE_PHYLUM_COLORS[index % len(TREE_PHYLUM_COLORS)] for index, phylum in enumerate(named)}


def _tree_tint_color(color: str, fraction: float) -> str:
    """Mix a clade colour toward white without changing its hue family."""
    assert fraction >= 0.0
    assert fraction < 1.0
    rgb = mpl.colors.to_rgb(color)
    return to_hex(tuple(channel + (1.0 - channel) * fraction for channel in rgb))


def _tree_node_colors(root: TaxonNode) -> dict[str, str]:
    """Give each named genus a stable tint of its phylum hue."""
    assert root.rank == "root"
    assert len(TREE_GENUS_TINT_FRACTIONS) >= TREE_CAPS["genus"]
    phylum_colors = _tree_phylum_colors(root)
    colors: dict[str, str] = {}
    for phylum in root.children:
        if phylum.pooled:
            continue
        colors[phylum.key] = phylum_colors[phylum.name]
        genera = sorted((node for node in phylum.children if not node.pooled), key=lambda node: node.name)
        assert len(genera) <= len(TREE_GENUS_TINT_FRACTIONS)
        for genus, fraction in zip(genera, TREE_GENUS_TINT_FRACTIONS[: len(genera)], strict=True):
            shade = _tree_tint_color(phylum_colors[phylum.name], fraction)
            colors[genus.key] = shade
            colors.update({species.key: shade for species in genus.children if not species.pooled})
    named_keys = {node.key for node in _walk_tree(root) if node.rank != "root" and (not node.pooled)}
    assert colors.keys() == named_keys
    return colors


TREE_PARENT_RANK = {"phylum": "root", "genus": "phylum", "species": "genus"}


def _tree_sector_radial_bounds(node: TaxonNode, geometry: TreeGeometry) -> tuple[float, float]:
    """Return the inner and outer radii of ``node``'s rank band."""
    assert node.rank in TREE_PARENT_RANK, f"the root has no containment band: {node.key}"
    inner = geometry.rings[TREE_PARENT_RANK[node.rank]]
    outer = geometry.rings[node.rank]
    assert inner < outer, f"{node.rank} containment band must have positive radial width"
    return (inner, outer)


def _draw_taxonomy_sectors(
    ax: mpl.axes.Axes, root: TaxonNode, geometry: TreeGeometry, color_of: Callable[[TaxonNode], str]
) -> dict[str, Patch]:
    """Draw one annular sector per displayed taxon, using descendant leaf-slot bounds."""
    patches: dict[str, Patch] = {}
    for node in _walk_tree(root):
        if node.rank == "root":
            continue
        assert node.theta_min < node.theta_max, f"{node.key} has no descendant angular span"
        inner, outer = _tree_sector_radial_bounds(node, geometry)
        patch = ax.bar(
            0.5 * (node.theta_min + node.theta_max),
            outer - inner,
            width=node.theta_max - node.theta_min,
            bottom=inner,
            align="center",
            color=color_of(node),
            alpha=TREE_SECTOR_ALPHA[node.rank],
            edgecolor=BaseColors.get("white"),
            linewidth=plot_settings.linewidths["small"],
            zorder=1,
        )[0]
        patch.set_gid(f"taxonomy-sector:{node.key}")
        patches[node.key] = patch
    return patches


def _draw_tree_bars(  # noqa: PLR0913 -- native polar geometry and contribution scales
    ax: mpl.axes.Axes,
    leaves: list[TaxonNode],
    geometry: TreeGeometry,
    slot: float,
    color_of: Callable[[TaxonNode], str],
    max_rows: int,
) -> None:
    """Draw catalogue-only and appended AN+ counts side by side on one log1p scale."""
    for leaf in leaves:
        ax.plot(
            [leaf.theta, leaf.theta],
            [leaf.radius, geometry.bar_base],
            color=color_of(leaf),
            linewidth=plot_settings.linewidths["small"],
            linestyle=(0, (1, 2.5)),
            zorder=1,
        )
        width = slot * TREE_BAR_WIDTH_FRACTION / 2
        for offset, count, fill, kind in (
            (-0.5, leaf.n_catalogue, ASSIGNMENT_BASIS_FILL, "catalogue"),
            (0.5, leaf.n_appended, ASSIGNMENT_ALPHANOVO_FILL, "appended"),
        ):
            patch = ax.bar(
                leaf.theta + offset * width,
                geometry.bar_span * np.log1p(count) / np.log1p(max_rows),
                width=width * 0.9,
                bottom=geometry.bar_base,
                color=fill,
                edgecolor="none",
                zorder=3,
            )[0]
            patch.set_gid(f"taxonomy-bar:{kind}:{leaf.key}")


def _label_tree_leaves(ax: mpl.axes.Axes, leaves: list[TaxonNode], geometry: TreeGeometry, label_pt: float) -> None:
    """Keep each leaf name nearest the rim and its contribution counts farther out."""
    for leaf in leaves:
        degrees = np.rad2deg(leaf.theta) % 360
        flipped = 90 < degrees < 270
        ax.text(
            leaf.theta,
            geometry.label_radius,
            _tree_leaf_label(leaf, counts_first=flipped),
            rotation=degrees + 180 if flipped else degrees,
            rotation_mode="anchor",
            ha="right" if flipped else "left",
            va="center",
            fontsize=label_pt,
            color=TREE_POOLED_TEXT if leaf.pooled else TREE_INK,
            style="normal" if leaf.pooled else "italic",
            linespacing=1.0,
            clip_on=False,
        )


def _annotate_tree_ranks(ax: mpl.axes.Axes, geometry: TreeGeometry, label_pt: float) -> None:
    """Name each rank boundary in the 12 o'clock wedge, which carries no sectors."""
    for rank in TREE_RANKS:
        ax.text(
            np.deg2rad(TREE_RANK_LABEL_DEGREES),
            geometry.rings[rank],
            rank.capitalize(),
            ha="center",
            va="center",
            fontsize=label_pt,
            color=TREE_POOLED_TEXT,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
            zorder=6,
        )


def _annotate_tree_hub(ax: mpl.axes.Axes, geometry: TreeGeometry, text: str, label_pt: float) -> None:
    """Report the wheel's placed subset separately from the complete-hit cohort."""
    width_mm, height_mm = _text_extent_mm(text, label_pt, TREE_HUB_LINESPACING)
    box = ax.get_window_extent()
    mm_per_unit = 0.5 * min(box.width, box.height) * 25.4 / ax.get_figure().dpi / ax.get_ylim()[1]
    corner_mm = 0.5 * math.hypot(width_mm, height_mm) + TREE_HUB_PAD_MM
    radius = max(geometry.rings["root"], corner_mm / mm_per_unit)
    assert radius < geometry.rings["phylum"], (
        f"the hub text needs a {radius * mm_per_unit:.1f} mm disc, which reaches the phylum ring at {geometry.rings['phylum'] * mm_per_unit:.1f} mm; shorten the hub text or give the tree more room"
    )
    circle = np.linspace(0, 2 * np.pi, 361)
    ax.fill(circle, np.full_like(circle, radius), color="white", edgecolor="none", zorder=5)
    ax.plot(circle, np.full_like(circle, radius), color=TREE_POOLED_FILL, linewidth=0.4, zorder=5)
    ax.text(
        0,
        0,
        text,
        ha="center",
        va="center",
        fontsize=label_pt,
        color=TREE_INK,
        linespacing=TREE_HUB_LINESPACING,
        zorder=6,
        gid="taxonomy-hub",
    )


def _draw_taxonomy_tree(
    ax: mpl.axes.Axes, root: TaxonNode, lca: pd.DataFrame, label_pt: float | None = None, *, hub_text: str | None = None
) -> int:
    """Draw radial taxonomic containment bands in a polar axes, sized to fill it."""
    label_pt = plot_settings.font_sizes["small"] if label_pt is None else label_pt
    if hub_text is None:
        hub_text = f"{root.n_peptides:,} placed\n{len(lca):,} hits"
    if not root.children:
        ax.set_axis_off()
        ax.text(0.5, 0.5, hub_text, transform=ax.transAxes, ha="center", fontsize=label_pt, gid="taxonomy-hub")
        return 1
    leaves = _tree_leaves(root)
    colors = _tree_node_colors(root)
    max_rows = max(1, *(max(leaf.n_catalogue, leaf.n_appended) for leaf in leaves))

    def color_of(node: TaxonNode) -> str:
        return TREE_POOLED_FILL if node.pooled else colors[node.key]

    ax.set_rlim(0, 1.0)
    ax.set_axis_off()
    _place_tree(root, _tree_geometry(1.0))
    scale = _tree_label_scale(ax, leaves, label_pt)
    for _ in range(TREE_FIT_PASSES):
        ax.clear()
        ax.set_rlim(0, 1.0)
        ax.set_axis_off()
        geometry = _tree_geometry(scale)
        slot = _place_tree(root, geometry)
        _draw_taxonomy_sectors(ax, root, geometry, color_of)
        _draw_tree_bars(ax, leaves, geometry, slot, color_of, max_rows)
        _label_tree_leaves(ax, leaves, geometry, label_pt)
        _annotate_tree_ranks(ax, geometry, label_pt)
        _annotate_tree_hub(ax, geometry, hub_text, label_pt)
        headroom = _tree_ink_headroom(ax)
        if headroom <= 1.0 + TREE_FIT_TOLERANCE:
            break
        scale *= headroom
    return max_rows


def _tree_ink_headroom(ax: mpl.axes.Axes) -> float:
    """How much the drawn tree could grow before its ink reaches its own axes box."""
    figure = ax.get_figure()
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    box, ink = (ax.get_window_extent(renderer), ax.get_tightbbox(renderer))
    centre_x, centre_y = (0.5 * (box.x0 + box.x1), 0.5 * (box.y0 + box.y1))
    half_x = max(abs(ink.x0 - centre_x), abs(ink.x1 - centre_x))
    half_y = max(abs(ink.y0 - centre_y), abs(ink.y1 - centre_y))
    usable_x, usable_y = (0.5 * TREE_FIT_FILL * box.width, 0.5 * TREE_FIT_FILL * box.height)
    return min(usable_x / half_x, usable_y / half_y)


def _taxonomy_group_handles(root: TaxonNode) -> list[Patch]:
    """Pair broad taxonomic groups with the phylum colours shared by Figure 5."""
    colors = _tree_phylum_colors(root)
    group_labels = dict(SOURCE_GROUPS)
    handles = []
    for node in root.children:
        if node.pooled:
            continue
        group = (
            "Animals (incl. human)"
            if node.name == "Chordata"
            else " / ".join(group_labels[key] for key in node.source_groups)
        )
        handles.append(
            Patch(
                facecolor=colors[node.name],
                edgecolor="none",
                label=f"{group} · {_display_taxon(node.name)}  {_format_count(node.n_peptides)}",
            )
        )
    handles.append(Patch(facecolor=TREE_POOLED_FILL, edgecolor="none", label="pooled remainder"))
    return handles


def _taxonomy_contribution_handles() -> list[Patch]:
    return [
        Patch(facecolor=ASSIGNMENT_BASIS_FILL, edgecolor="none", label="Reference"),
        Patch(facecolor=ASSIGNMENT_ALPHANOVO_FILL, edgecolor="none", label="Appended AN"),
    ]


def _add_tree_phylum_key(fig: plt.Figure, panel: tuple, root: TaxonNode) -> None:
    """Name the displayed phyla in the wheel's open upper-left corner."""
    x, top, _, _ = panel
    width, height = fig.get_size_inches() * 25.4
    colors = _tree_phylum_colors(root)
    legend = fig.legend(
        handles=[
            Patch(facecolor=colors[node.name], edgecolor="none", label=_display_taxon(node.name))
            for node in root.children
            if not node.pooled
        ],
        title="Phyla",
        loc="upper left",
        bbox_to_anchor=((x + 3) / width, 1 - (top + 6.3) / height),
        bbox_transform=fig.transFigure,
        frameon=False,
        alignment="left",
        fontsize=plot_settings.font_sizes["small"],
        title_fontproperties={"size": plot_settings.font_sizes["small"], "weight": "bold"},
        borderpad=0,
        borderaxespad=0,
        handlelength=1.2,
        handletextpad=0.4,
        labelspacing=0.25,
    )
    legend.set_gid("taxonomy-phylum-key")


def _taxonomy_legend_figure(root: TaxonNode) -> mpl.figure.Figure:
    """Render the taxonomy key at the smallest preset width that holds its sections."""
    with manuscript_style():
        fig = plt.figure(
            figsize=publication_figure_size(DOUBLE_COLUMN_MM, MAX_FIGURE_HEIGHT_MM), dpi=plot_settings.resolution["dpi"]
        )
        width_mm, height_mm = _add_taxonomy_legend(fig, root, left_mm=0)
        fig.set_size_inches(*publication_figure_size(width_mm, height_mm))
    return fig


def _add_taxonomy_legend(
    fig: mpl.figure.Figure, root: TaxonNode, *, left_mm: float, width_mm: float | None = None
) -> tuple[float, float]:
    """Place separately titled, bottom-aligned legend blocks and return their footprint."""
    label_pt = plot_settings.font_sizes["small"]
    pad_mm = OVERVIEW_FOOTER_PAD_MM
    gap_mm = _text_extent_mm("Hg", label_pt, 1.0)[1]
    title = fig.text(
        0,
        0,
        "Taxonomy legend",
        va="top",
        fontsize=label_pt,
        weight="bold",
        transform=fig.dpi_scale_trans,
        gid="taxonomy-legend-title",
    )
    legend_args = {
        "loc": "lower left",
        "bbox_to_anchor": (0, 0),
        "bbox_transform": fig.dpi_scale_trans,
        "frameon": False,
        "fontsize": label_pt,
        "title_fontproperties": {"size": label_pt, "weight": "bold"},
        "alignment": "left",
        "borderpad": 0,
        "borderaxespad": 0,
        "handlelength": 1.2,
        "handletextpad": 0.4,
        "columnspacing": 0.6,
        "labelspacing": 0.25,
    }
    phyla = fig.legend(
        handles=_taxonomy_group_handles(root), title="Group · phylum · distinct peptides", ncol=1, **legend_args
    )
    contributions = fig.legend(
        handles=_taxonomy_contribution_handles(), title="Peptide contribution", ncol=1, **legend_args
    )
    notes = (
        fig.text(
            0,
            0,
            "* Not detected in AN\u2212",
            va="bottom",
            fontsize=label_pt,
            transform=fig.dpi_scale_trans,
            gid="taxonomy-legend-markers",
        )
        if root.baseline_compared
        else None
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_mm = mpl.transforms.Affine2D().scale(25.4 / fig.dpi)
    title_box, phylum_box, contribution_box = (
        artist.get_window_extent(renderer).transformed(to_mm) for artist in (title, phyla, contributions)
    )
    notes_box = notes.get_window_extent(renderer).transformed(to_mm) if notes is not None else None
    notes_height = notes_box.height + gap_mm if notes_box is not None else 0.0
    columns = (phylum_box.width, max(contribution_box.width, notes_box.width if notes_box is not None else 0.0))
    required_width = max(title_box.width, sum(columns) + gap_mm) + 2 * pad_mm
    if width_mm is None:
        width_mm = min(width for width in plot_settings.preset_sizes.values() if width >= required_width)
    if width_mm < required_width:
        raise ValueError("taxonomy legend blocks exceed their column width")
    body_height = max(phylum_box.height, contribution_box.height + notes_height)
    height_mm = 2 * pad_mm + title_box.height + gap_mm + body_height
    column_gap = width_mm - 2 * pad_mm - sum(columns)
    phylum_x = left_mm + pad_mm
    contribution_x = phylum_x + columns[0] + column_gap
    top = height_mm - pad_mm
    title.set_position((mm_to_inches(phylum_x), mm_to_inches(top)))
    for legend, left, bottom in ((phyla, phylum_x, pad_mm), (contributions, contribution_x, pad_mm + notes_height)):
        legend.set_bbox_to_anchor((mm_to_inches(left), mm_to_inches(bottom)), transform=fig.dpi_scale_trans)
    if notes is not None:
        notes.set_position((mm_to_inches(contribution_x), mm_to_inches(pad_mm)))
    return (width_mm, height_mm)


def _complete_uniref_hits(lca: pd.DataFrame) -> pd.DataFrame:
    """Select peptides whose UniRef100 taxonomy search completed with a hit."""
    hits = lca.loc[lca["status"].eq("complete_hit")]
    if hits.empty:
        raise ValueError("Figure 5 has no completed UniRef100 taxonomic hits")
    return hits


def _draw_composition_distance(ax: mpl.axes.Axes, pairs: pd.DataFrame) -> None:
    """Draw descriptive within-series genus composition distances."""
    group_order = [label for _, label in COHORT_GROUPS]
    if pairs.empty:
        raise ValueError("No within-series genus composition distances")
    sns.violinplot(
        data=pairs,
        x="group",
        y="braycurtis",
        order=group_order,
        orient="v",
        ax=ax,
        color=ASSIGNMENT_ALPHANOVO_FILL,
        saturation=1,
        alpha=0.18,
        inner=None,
        cut=0,
        density_norm="width",
        bw_adjust=0.7,
        linewidth=plot_settings.linewidths["small"],
        zorder=1,
    )
    sns.swarmplot(
        data=pairs,
        x="group",
        y="braycurtis",
        order=group_order,
        orient="v",
        ax=ax,
        color=ASSIGNMENT_ALPHANOVO_FILL,
        size=1.5,
        alpha=0.55,
        linewidth=0,
        warn_thresh=1.0,
        zorder=2,
    )
    line_color = BaseColors.get("black")
    line_width = plot_settings.linewidths["large"]
    box_data = [pairs.loc[pairs["group"].eq(group), "braycurtis"].to_numpy() for group in group_order]
    ax.boxplot(
        box_data,
        positions=np.arange(len(group_order)),
        widths=0.42,
        orientation="vertical",
        manage_ticks=False,
        patch_artist=False,
        showfliers=False,
        boxprops={"color": line_color, "linewidth": line_width, "zorder": 3},
        whiskerprops={"color": line_color, "linewidth": line_width, "zorder": 3},
        capprops={"color": line_color, "linewidth": line_width, "zorder": 3},
        medianprops={"color": line_color, "linewidth": line_width, "zorder": 4},
    )
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.2))
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.1f}"))
    ax.set_xlabel("")
    ax.set_ylabel("Bray\u2013Curtis distance", fontsize=BODY_FONT_SIZE_PT, labelpad=2)
    ax.set_xticks(range(len(group_order)), ["Tech.", "Workflow", "Intra", "Inter"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=2.5, pad=2)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color=BaseColors.get("grey", lighten=0.2), linewidth=plot_settings.linewidths["small"], zorder=0)
    ax.set_axisbelow(True)


ASSIGNMENT_ALPHANOVO_FILL = to_hex(BASELINE_COLORS["AlphaNovo"])


ASSIGNMENT_BASIS_FILL = to_hex(BaseColors.get("grey", lighten=-0.9))


def _taxonomy_specificity_summary(lca: pd.DataFrame) -> pd.DataFrame:
    """Count disjoint deepest LCAs and overlapping explicit named-rank assignments."""
    unique_lca = lca.drop_duplicates("norm")
    deepest_rank = pd.Series("unresolved", index=unique_lca.index, dtype="object")
    for rank in reversed(TAXONOMY_SPECIFICITY_RANKS):
        deepest_rank.loc[unique_lca[rank].notna()] = rank
    category_order = [*TAXONOMY_SPECIFICITY_RANKS, "unresolved"]
    counts = deepest_rank.value_counts().reindex(category_order, fill_value=0)
    summary = counts.rename_axis("deepest_lca_rank").rename("n_peptides").reset_index()
    summary["label"] = summary["deepest_lca_rank"].map(TAXONOMY_SPECIFICITY_LABELS)
    summary["percent"] = 100 * summary["n_peptides"] / max(1, int(summary["n_peptides"].sum()))
    assigned = {rank: int(unique_lca[rank].notna().sum()) for rank in TAXONOMY_SPECIFICITY_RANKS}
    assigned["unresolved"] = int(counts["unresolved"])
    summary["assigned_peptides"] = summary["deepest_lca_rank"].map(assigned)
    summary["assigned_percent"] = 100 * summary["assigned_peptides"] / max(1, len(unique_lca))
    summary["display"] = summary["deepest_lca_rank"].str.capitalize()
    summary["count_text"] = summary["n_peptides"].map(lambda count: f"{count:,}")
    summary["percent_text"] = summary["percent"].map(lambda percent: f"{percent:.1f}%")
    return summary[
        [
            "deepest_lca_rank",
            "label",
            "n_peptides",
            "percent",
            "display",
            "count_text",
            "percent_text",
            "assigned_peptides",
            "assigned_percent",
        ]
    ]


def _rank_assignment_rows(summary: pd.DataFrame) -> pd.DataFrame:
    """Return explicit named-rank counts without inventing missing ancestors."""
    rows = summary.loc[
        summary["deepest_lca_rank"] != "unresolved",
        ["deepest_lca_rank", "assigned_peptides", "assigned_percent", "display"],
    ].iloc[::-1]
    return rows.rename(columns={"assigned_peptides": "resolved", "assigned_percent": "share"}).reset_index(drop=True)


def _icon_donor(ax: mpl.axes.Axes, x: float, y: float, rx: float, ry: float) -> None:
    """Head over shoulders: the person a stool sample came from."""
    ax.add_patch(Ellipse((x, y + 0.55 * ry), 0.8 * rx, 0.8 * ry, facecolor="white", edgecolor=TREE_INK, linewidth=0.5))
    ax.add_patch(
        Arc((x, y - 0.75 * ry), 1.9 * rx, 1.4 * ry, theta1=25.0, theta2=155.0, edgecolor=TREE_INK, linewidth=0.5)
    )


def _icon_stool(ax: mpl.axes.Axes, x: float, y: float, rx: float, ry: float) -> None:
    """A stool sample, drawn as the blob this literature has settled on."""
    ax.add_patch(Ellipse((x, y), 1.9 * rx, 1.0 * ry, facecolor=SCHEMATIC_STOOL_FILL, edgecolor=TREE_INK, linewidth=0.5))


def _icon_tube(ax: mpl.axes.Axes, x: float, y: float, rx: float, ry: float) -> None:
    """A microcentrifuge tube: one independent extraction and digestion."""
    half, lid, top, taper, tip = (0.34 * rx, y + 0.95 * ry, y + 0.72 * ry, y - 0.15 * ry, y - 0.95 * ry)
    ax.add_patch(
        Polygon(
            [(x - half, top), (x + half, top), (x + half, taper), (x, tip), (x - half, taper)],
            closed=True,
            facecolor="white",
            edgecolor=TREE_INK,
            linewidth=0.5,
        )
    )
    ax.plot([x - 1.25 * half, x + 1.25 * half], [lid, lid], color=TREE_INK, linewidth=0.5)
    ax.plot([x - half, x - half], [top, lid], color=TREE_INK, linewidth=0.5)
    ax.plot([x + half, x + half], [top, lid], color=TREE_INK, linewidth=0.5)


def _icon_spectrum(ax: mpl.axes.Axes, x: float, y: float, rx: float, ry: float) -> None:
    """A stick spectrum: one LC-MS/MS acquisition."""
    heights = (0.55, 1.3, 0.35, 0.95, 0.5)
    base = y - 0.75 * ry
    for offset, height in zip(np.linspace(-0.7 * rx, 0.7 * rx, len(heights)), heights, strict=True):
        ax.plot(
            [x + offset, x + offset], [base, base + height * ry], color=TREE_INK, linewidth=0.5, solid_capstyle="butt"
        )
    ax.plot([x - rx, x + rx], [base, base], color=TREE_INK, linewidth=0.5)


SCHEMATIC_ICONS = (_icon_donor, _icon_stool, _icon_tube, _icon_spectrum)


def _workflow(fig: plt.Figure, panel: tuple, runs: dict[str, int]) -> None:
    """Show the four replicate hierarchies as stacked branching diagrams."""
    _, _, width, height = panel
    _title(fig, panel, "Replicate design")
    ax = _axes(fig, (0, 0, width, height), panel)
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.set_axis_off()
    positions = np.linspace(5.8, width - 4.1, len(SCHEMATIC_STAGES))
    labels = (*SCHEMATIC_STAGES[:-1], "LC-MS/\nMS")
    for x, name in zip(positions, labels, strict=True):
        ax.text(x, height - 4.4, name, ha="center", va="top", fontsize=BODY_FONT_SIZE_PT, linespacing=1.05, color=INK)
    radius, branch_offset = 0.75, 1.35
    pitch = (height - 12.6) / len(COHORT_GROUPS)
    for row, (_, label) in enumerate(COHORT_GROUPS):
        branch = SCHEMATIC_BRANCH[label]
        centre = height - (13.9 + row * pitch)
        ax.text(
            0.35,
            height - 9.8 - row * pitch,
            f"{label} · n = {runs[label]}",
            va="top",
            fontsize=BODY_FONT_SIZE_PT,
            color=INK,
        )
        pad = 0.25
        ax.add_patch(
            FancyBboxPatch(
                (positions[branch] - radius - pad, centre - branch_offset - radius - pad),
                positions[-1] - positions[branch] + 2 * (radius + pad),
                2 * (branch_offset + radius + pad),
                boxstyle="round,pad=0,rounding_size=0.5",
                facecolor=BLUE,
                edgecolor="none",
                alpha=SCHEMATIC_VARIANT_ALPHA,
                zorder=0,
            )
        )
        for stage, (x, icon) in enumerate(zip(positions, SCHEMATIC_ICONS, strict=True)):
            offsets = (0.0,) if stage < branch else (-branch_offset, branch_offset)
            if stage:
                previous = (0.0,) if stage - 1 < branch else (-branch_offset, branch_offset)
                for start in previous:
                    for end in offsets:
                        if len(previous) > 1 and start != end:
                            continue
                        ax.plot(
                            [positions[stage - 1] + radius + 0.2, x - radius - 0.2],
                            [centre + start, centre + end],
                            color=BLUE if stage >= branch else TREE_POOLED_FILL,
                            linewidth=plot_settings.linewidths["small"],
                            zorder=1,
                        )
            for offset in offsets:
                icon(ax, x, centre + offset, radius, radius)
    ax.text(0.35, 0.3, "n = acquisitions", va="bottom", fontsize=BODY_FONT_SIZE_PT, color=INK)


def _composition(fig: plt.Figure, panel: tuple, pairs: pd.DataFrame, coverage: pd.Series) -> None:
    """Show genus composition distances and their assigned-PSM denominator."""
    _, _, width, height = panel
    _title(fig, panel, "Genus PSM composition")
    ax = _axes(fig, (8.5, 8.6, width - 9.2, height - 12.7), panel)
    _draw_composition_distance(ax, pairs)
    x, top, _, _ = panel
    figure_width, figure_height = fig.get_size_inches() * 25.4
    fig.text(
        (x + 0.35) / figure_width,
        (figure_height - top - height + 0.35) / figure_height,
        "Normalized within genus-assigned PSMs\n"
        f"Coverage: {100 * coverage.min():.1f}\u2013{coverage.max():.1%} of all accepted PSMs",
        va="bottom",
        fontsize=BODY_FONT_SIZE_PT,
        linespacing=1.05,
        color=INK,
    )


def _run_counts(cohort: pd.DataFrame) -> dict[str, int]:
    """Count declared acquisitions independently of qualifying peptide support."""
    if cohort["sample"].isna().any() or cohort["sample"].duplicated().any():
        raise ValueError("Cohort acquisition identities must be present and unique")
    if not cohort["group"].isin(dict(COHORT_GROUPS)).all():
        raise ValueError("Cohort contains an undeclared replicate group")
    counts = cohort.groupby("group")["sample"].size()
    return {label: int(counts.get(code, 0)) for code, label in COHORT_GROUPS}


def _is_pooled_row(name: str) -> bool:
    """A pooled row's name is a count of taxa, so it starts with a digit and no binomial does."""
    return name[:1].isdigit()


def _species_row_label(name: str) -> str:
    """Abbreviate a binomial to its genus initial, as the containment panel's rim labels do."""
    if _is_pooled_row(name):
        return name
    genus, _, epithet = name.partition(" ")
    if not epithet:
        return _display_taxon(name)
    initial = f"[{genus[1]}.]" if genus.startswith("[") else f"{genus[0]}."
    return f"{initial} {_display_taxon(epithet)}"


BLUE = ASSIGNMENT_ALPHANOVO_FILL
GREY = ASSIGNMENT_BASIS_FILL
INK = TREE_INK
MINUS = "AN\u2212"
COLORS = {"primary": BLUE, "compatible": "#b0c6db", "neutral": "#d3d3d3", "ink": INK}


def _axes(fig: plt.Figure, box: tuple, panel: tuple, *, polar: bool = False) -> plt.Axes:
    x, top, _, height = panel
    left, bottom, span, rise = box
    total_width, total_height = fig.get_size_inches() * 25.4
    return fig.add_axes(
        (
            (x + left) / total_width,
            (total_height - top - height + bottom) / total_height,
            span / total_width,
            rise / total_height,
        ),
        projection="polar" if polar else None,
    )


def _title(fig: plt.Figure, panel: tuple, text: str) -> None:
    if fig.get_label() == "canonical-assembly" or any(artist.get_text() == text for artist in fig.texts):
        return
    x, top, _, _ = panel
    width, height = fig.get_size_inches() * 25.4
    fig.text((x + 3) / width, 1 - (top + 0.35) / height, text, va="top", fontsize=BODY_FONT_SIZE_PT, color=INK)


def _heldout(fig: plt.Figure, panel: tuple, yields: dict) -> None:
    _, _, width, height = panel
    _title(fig, panel, "Reference building and search")
    ax = _axes(fig, (0.35, 0.35, width - 0.7, height - 4), panel)
    ax.set(xlim=(0, width - 0.7), ylim=(height - 4, 0))
    ax.set_axis_off()
    inset, row_height = (8.5, (height - 4) / 13)
    span = (width - 0.7 - inset) / 3
    for column, (fold, injections) in enumerate((("A", "1/4/7/10"), ("B", "2/5/8/11"), ("C", "3/6/9/12"))):
        ax.text(
            inset + (column + 0.5) * span,
            0,
            fold + "\n" + injections,
            ha="center",
            va="top",
            fontsize=BODY_FONT_SIZE_PT,
        )
    for row, fold in enumerate("ABC"):
        y = 5 + row * row_height
        ax.text(0, y + row_height / 2, f"Split {fold}", va="center", fontsize=BODY_FONT_SIZE_PT)
        for column in range(3):
            ax.add_patch(
                Rectangle(
                    (inset + column * span, y),
                    span,
                    row_height,
                    facecolor=BLUE if row == column else "white",
                    alpha=0.25 if row == column else 1,
                    edgecolor=INK,
                    linewidth=plot_settings.linewidths["small"],
                )
            )
            ax.text(
                inset + (column + 0.5) * span,
                y + row_height / 2,
                "S" if row == column else "R",
                ha="center",
                va="center",
                fontsize=BODY_FONT_SIZE_PT,
            )
    note = "R: Reference building (8 injections)\nS: Search (4 injections)"
    note_top = 5 + 3 * row_height + 0.5
    line_height = _text_extent_mm("Hg", BODY_FONT_SIZE_PT, 1)[1]
    ax.text(0, note_top, note, va="top", fontsize=BODY_FONT_SIZE_PT)
    bar_top = note_top + _text_extent_mm(note, BODY_FONT_SIZE_PT, 1)[1] + 2 * line_height
    bar_bottom = height - 4 - 3 * line_height
    bar_pitch = (bar_bottom - bar_top) / 3
    maximum = max(100, *(row["yield_percent"] or 0 for row in yields["per_fold"]))
    for number, row in enumerate(sorted(yields["per_fold"], key=lambda value: value["fold"])):
        y = bar_top + (number + 0.5) * bar_pitch
        ax.text(0, y, f"Split {row['fold']}", va="center", fontsize=BODY_FONT_SIZE_PT)
        value = row["yield_percent"]
        if value is None:
            ax.text(inset, y, "Undefined (denominator 0)", va="center", fontsize=BODY_FONT_SIZE_PT)
        else:
            length = value / maximum * (width - 0.7 - inset)
            ax.barh(y, length, left=inset, height=bar_pitch * 0.55, color=BLUE)
            ax.text(
                inset + length / 2,
                y,
                f"{value:.1f}%",
                va="center",
                ha="center",
                color="white",
                fontsize=BODY_FONT_SIZE_PT,
            )
    line = inset + 100 / maximum * (width - 0.7 - inset)
    ax.plot([line, line], [bar_top, bar_bottom], color=INK, linestyle="--", linewidth=plot_settings.linewidths["small"])
    ax.text(
        (width - 0.7) / 2,
        height - 4,
        "AN-only group yield / all-12 (%)",
        ha="center",
        va="bottom",
        fontsize=BODY_FONT_SIZE_PT,
    )


def _assignment_row_geometry(height: float) -> tuple[float, float]:
    row_height = (height - 4) / 2
    label_height = _text_extent_mm("Hg", BODY_FONT_SIZE_PT, 1)[1]
    clearance = label_height / 4
    gaps = (0.28 * row_height - label_height - 1.2, 0.32 * row_height - 2.4, 0.4 * row_height - label_height - 1.6)
    if not math.isfinite(row_height) or min(gaps) < clearance:
        raise ValueError("Search-yield panel rows cannot fit their labels, bars and scale")
    return (row_height, label_height)


def _assignment_scale(ax: plt.Axes, geometry: tuple[float, float, float], maximum: int, units: str) -> None:
    inset, span, tick_top = geometry
    baseline = tick_top - 0.4
    ax.plot([inset, inset + span], [baseline, baseline], color=INK, linewidth=plot_settings.linewidths["small"])
    for x, text, anchor in (
        (inset, "0", "left"),
        (inset + span / 2, units, "center"),
        (inset + span, str(maximum), "right"),
    ):
        ax.text(x, tick_top, text, va="top", ha=anchor, fontsize=BODY_FONT_SIZE_PT)


def _assignment(fig: plt.Figure, panel: tuple, endpoints: dict) -> None:
    endpoints = copy.deepcopy(endpoints)
    for groups in endpoints["ambiguity_groups"].values():
        groups["unresolved_only"] = groups["total"] - sum(
            groups[key] for key in ("reference_only", "appended_only", "shared_source")
        )
    _, _, width, height = panel
    _title(fig, panel, "Search yield")
    ax = _axes(fig, (0.35, 0.35, width - 0.7, height - 4), panel)
    ax.set(xlim=(0, width - 0.7), ylim=(height - 4, 0))
    ax.set_axis_off()
    specifications = (
        ("psm", "PSMs", ("reference", "appended", "unresolved"), 1000000.0, "million PSMs"),
        (
            "ambiguity_groups",
            "Peptides",
            ("reference_only", "appended_only", "shared_source", "unresolved_only"),
            1000.0,
            "thousand groups",
        ),
    )
    row_height, label_height = _assignment_row_geometry(height)
    for number, (key, heading, columns, unit, units) in enumerate(specifications):
        rows = endpoints[key]
        top = number * row_height
        maximum = max(rows[label]["total"] for label in ("AN\u2212", "AN+")) / unit
        maximum = max(1, math.ceil(maximum))
        inset, span = (4.5, width - 0.7 - 4.5)
        change = (
            None if rows["AN\u2212"]["total"] == 0 else 100 * (rows["AN+"]["total"] / rows["AN\u2212"]["total"] - 1)
        )
        ax.text(0, top, heading, va="top", fontsize=BODY_FONT_SIZE_PT)
        ax.text(
            width - 0.7,
            top,
            "Undefined" if change is None else f"{change:+.1f}%",
            ha="right",
            va="top",
            fontsize=BODY_FONT_SIZE_PT,
        )
        for y, label in ((top + row_height * 0.28, "AN\u2212"), (top + row_height * 0.6, "AN+")):
            ax.text(0, y, label, va="center", fontsize=BODY_FONT_SIZE_PT)
            offset = 0
            for category in columns:
                count = rows[label][category]
                length = count / unit / maximum * span
                fill = (
                    GREY if category.startswith("reference") else BLUE if category.startswith("appended") else "white"
                )
                ax.barh(
                    y,
                    length,
                    left=inset + offset,
                    height=2.4,
                    color=fill,
                    hatch="////"
                    if category == "shared_source"
                    else ".."
                    if category.startswith("unresolved")
                    else None,
                    edgecolor=INK if fill == "white" else "none",
                    linewidth=plot_settings.linewidths["small"] if fill == "white" else 0,
                )
                if length > 8 and fill != "white":
                    ax.text(
                        inset + offset + length / 2,
                        y,
                        f"{count / unit:.2f}{('M' if unit == 1000000.0 else 'k')}",
                        ha="center",
                        va="center",
                        fontsize=BODY_FONT_SIZE_PT,
                        color="white" if fill == BLUE else INK,
                    )
                offset += length
        _assignment_scale(ax, (inset, span, top + row_height - label_height), maximum, units)


def _percentages(fig: plt.Figure, panel: tuple, rows: list[dict], title: str, denominator: int) -> None:
    _, _, width, height = panel
    _title(fig, panel, title)
    ax = _axes(fig, (0.35, 0.35, width - 0.7, height - 4), panel)
    ax.set(xlim=(0, width - 0.7), ylim=(height - 4, 0))
    ax.set_axis_off()
    pitch = (height - 7) / len(rows)
    gap = _text_extent_mm("Hg", BODY_FONT_SIZE_PT, 1)[1]
    start = max(_text_extent_mm(row["display"], BODY_FONT_SIZE_PT, 1)[0] for row in rows) + gap
    span = width - 0.7 - start - _text_extent_mm("100.0%", BODY_FONT_SIZE_PT, 1)[0] - gap
    if span <= 0:
        raise ValueError("Percentage labels leave no room for bars in the preserved panel")
    for number, row in enumerate(rows):
        y = pitch * (number + 0.35)
        value = 100 * row["count"] / denominator if denominator else 0
        ax.text(0, y, row["display"], va="center", fontsize=BODY_FONT_SIZE_PT)
        ax.barh(y, span * value / 100, left=start, height=min(1.6, pitch * 0.7), color=row["color"])
        ax.text(
            width - 0.7,
            y,
            f"{value:.1f}%" if value >= 0.1 or value == 0 else f"{value:.3f}%",
            ha="right",
            va="center",
            fontsize=BODY_FONT_SIZE_PT,
        )
    ax.text(0, height - 4, f"N = {denominator:,} UniRef hits", va="bottom", fontsize=BODY_FONT_SIZE_PT)


def _foods(fig: plt.Figure, panel: tuple, rows: list[dict]) -> None:
    """Show the reviewed named food species with the most appended peptides."""
    _, _, width, height = panel
    _title(fig, panel, "Food-associated AlphaNovo hits")
    selected = sorted(rows, key=lambda row: (-row["appended_peptides"], row["food_name"]))[:FOOD_DISPLAY_LIMIT]
    gap = _text_extent_mm("Hg", BODY_FONT_SIZE_PT, 1)[1]
    start = max(_text_extent_mm(row["food_name"], BODY_FONT_SIZE_PT, 1)[0] for row in selected) + gap
    maximum = max(1, *(row["appended_peptides"] for row in selected))
    count_width = _text_extent_mm(f"{maximum:,}", BODY_FONT_SIZE_PT, 1)[0]
    span, rise = width - 0.7, height - 5
    ax = _axes(fig, (0.35, 3.5, span, rise - 3.5), panel)
    ax.set(xlim=(0, span), ylim=(rise - 3.5, 0))
    ax.set_axis_off()
    bar_span = span - start - count_width - gap
    if bar_span <= 0:
        raise ValueError("Food labels leave no room for count bars")
    pitch = (rise - 3.5) / len(selected)
    for index, row in enumerate(selected):
        y = (index + 0.5) * pitch
        ax.text(0, y, row["food_name"], va="center", fontsize=BODY_FONT_SIZE_PT)
        count = row["appended_peptides"]
        ax.barh(y, bar_span * count / maximum, left=start, height=min(1.5, pitch * 0.7), color=BLUE)
        ax.text(span, y, f"{count:,}", ha="right", va="center", fontsize=BODY_FONT_SIZE_PT)
    x, top, _, _ = panel
    figure_width, figure_height = fig.get_size_inches() * 25.4
    fig.text(
        (x + 0.35) / figure_width,
        (figure_height - top - 2.7) / figure_height,
        f"Top {len(selected)} named species",
        va="top",
        fontsize=BODY_FONT_SIZE_PT,
        color=INK,
    )
    fig.text(
        (x + 0.35) / figure_width,
        (figure_height - top - height + 0.35) / figure_height,
        "Distinct peptides appended by AlphaNovo",
        va="bottom",
        fontsize=BODY_FONT_SIZE_PT,
        color=INK,
    )


def _taxonomy(fig: plt.Figure, panel: tuple, micro: pd.DataFrame) -> None:
    _, _, width, height = panel
    _title(fig, panel, "Common NCBI taxonomy")
    ax = _axes(fig, (0.35, 6.3, width - 0.7, height - 10), panel, polar=True)
    root = _build_taxonomy_tree(micro)
    _draw_taxonomy_tree(
        ax, root, micro, label_pt=BODY_FONT_SIZE_PT, hub_text=f"Phylum identified\n{root.n_peptides:,} peptides"
    )
    _add_tree_phylum_key(fig, panel, root)
    x, top, _, _ = panel
    figure_width, figure_height = fig.get_size_inches() * 25.4
    fig.text(
        (x + width / 2) / figure_width,
        (figure_height - top - height + 0.35) / figure_height,
        "Rim distinct peptide counts within AN+: reference-only | AlphaNovo-appended",
        ha="center",
        va="bottom",
        fontsize=BODY_FONT_SIZE_PT,
        color=INK,
    )


def _ink(path: Path) -> dict:
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB"))
        y, x = np.where(pixels.min(axis=2) < 235)
        if not len(x):
            raise ValueError(f"Empty artwork: {path}")
        return {
            "width": float((x.max() - x.min() + 1) / image.width),
            "height": float((y.max() - y.min() + 1) / image.height),
            "pixels": list(image.size),
        }


def _check_strokes(fig: plt.Figure) -> None:
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        for artist in [*ax.lines, *ax.spines.values(), *ax.patches, *ax.collections]:
            if not artist.get_visible() or artist.get_alpha() == 0:
                continue
            if isinstance(artist, Patch) and to_rgba(artist.get_edgecolor())[3] == 0:
                continue
            widths = np.atleast_1d(artist.get_linewidth())
            if any(value > 0 and (not 0.25 <= value <= 1) for value in widths):
                raise ValueError("Visible stroke outside 0.25-1 pt")


def _check_figure(fig: plt.Figure) -> dict:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [*fig.texts, *(text for ax in fig.axes if ax.get_visible() for text in ax.texts)]
    texts.extend(text for legend in fig.legends for text in legend.get_texts())
    for ax in fig.axes:
        if ax.get_visible() and ax.axison:
            texts.extend([ax.title, ax.xaxis.label, ax.yaxis.label])
            for ticks, labels, bounds in (
                (ax.get_xticks(), ax.get_xticklabels(), ax.get_xlim()),
                (ax.get_yticks(), ax.get_yticklabels(), ax.get_ylim()),
            ):
                texts.extend(
                    (label for value, label in zip(ticks, labels, strict=True) if min(bounds) <= value <= max(bounds))
                )
        if ax.get_visible() and ax.get_legend() is not None:
            texts.extend(ax.get_legend().get_texts())
    for text in texts:
        if not text.get_visible() or not text.get_text():
            continue
        if not 5 <= float(text.get_fontsize()) <= 7:
            raise ValueError(f"Text outside 5-7 pt: {text.get_text()}")
        box = text.get_window_extent(renderer)
        if box.x0 < -0.5 or box.y0 < -0.5 or box.x1 > fig.bbox.width + 0.5 or (box.y1 > fig.bbox.height + 0.5):
            raise ValueError(f"Clipped text: {text.get_text()}")
    _check_strokes(fig)
    width, height = fig.get_size_inches() * 25.4
    if width > 183.01 or height > 170.01:
        raise ValueError("Figure exceeds publication dimensions")
    return {
        "width_mm": float(width),
        "height_mm": float(height),
        "text_clipping": False,
        "text_band_pt": [5, 7],
        "stroke_band_pt": [0.25, 1],
        "dpi": plot_settings.resolution["dpi"],
    }


def _save(fig: plt.Figure, stem: Path, *, minimum_ink: bool = True) -> dict:
    stem.parent.mkdir(parents=True, exist_ok=True)
    checked = _check_figure(fig)
    outputs = {}
    for suffix in ("pdf", "svg", "png"):
        path = stem.with_suffix("." + suffix)
        fig.savefig(path, dpi=plot_settings.resolution["dpi"], bbox_inches=None, pad_inches=0)
        outputs[suffix] = str(path)
    ink = _ink(stem.with_suffix(".png"))
    if minimum_ink and min(ink["width"], ink["height"]) < 0.92:
        raise ValueError(f"Artwork ink fill below 92%: {stem.name}: {ink}")
    return checked | {"ink": ink, "outputs": outputs}


def _workflow_handles() -> list:
    """Return replicate-design and genus-distance semantic keys."""
    return [
        Line2D(
            [], [], color=TREE_POOLED_FILL, linewidth=plot_settings.linewidths["medium"], label="Shared upstream stage"
        ),
        Patch(
            facecolor=BLUE,
            alpha=SCHEMATIC_VARIANT_ALPHA,
            edgecolor="none",
            label="Varied stage and downstream replication",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=1.5,
            color=BLUE,
            alpha=0.55,
            label="One within-series pair (genus PSM composition)",
        ),
        Patch(
            facecolor="none",
            edgecolor=INK,
            linewidth=plot_settings.linewidths["large"],
            label="Box: interquartile range; line: median",
        ),
        Line2D(
            [],
            [],
            color=INK,
            linewidth=plot_settings.linewidths["large"],
            label="Whiskers: observations within 1.5 interquartile ranges",
        ),
    ]


def _letter_layer(fig: plt.Figure, positions: dict[str, tuple], stem: Path, *, baseline: bool = True) -> dict:
    width, height = fig.get_size_inches() * 25.4
    layer = plt.figure(figsize=fig.get_size_inches(), dpi=plot_settings.resolution["dpi"])
    layer.patch.set_alpha(0)
    for letter, (x, top) in positions.items():
        layer.text(
            x / width,
            1 - top / height,
            letter,
            va="baseline" if baseline else "top",
            fontsize=plot_settings.font_sizes["large"],
            weight=plot_settings.panel_label["weight"],
            gid=f"assembly-letter:{letter}",
        )
        fig.text(
            x / width,
            1 - top / height,
            letter,
            va="baseline" if baseline else "top",
            fontsize=plot_settings.font_sizes["large"],
            weight=plot_settings.panel_label["weight"],
            gid=f"assembly-letter:{letter}",
        )
    record = _save(layer, stem, minimum_ink=False)
    plt.close(layer)
    return record


def _group_letters(path: Path) -> None:
    tree = etree.parse(str(path))
    layer = etree.Element(SVG_NAMESPACE_TAG + "g", id="assembly-lettering")
    for node in list(tree.getroot().iter(SVG_NAMESPACE_TAG + "g")):
        if (node.get("id") or "").startswith("assembly-letter:"):
            node.getparent().remove(node)
            layer.append(node)
    tree.getroot().append(layer)
    tree.write(str(path), encoding="utf-8", xml_declaration=True)


def _figure(width: float, height: float) -> plt.Figure:
    return plt.figure(figsize=(width / 25.4, height / 25.4), dpi=plot_settings.resolution["dpi"])


def _svg_ink_bounds(path: Path, svg_renderer: Path) -> Bbox:
    point_pad = plot_settings.font_sizes["small"]
    dpi = plot_settings.resolution["dpi"]
    tree = etree.parse(str(path))
    root = tree.getroot()
    width, height = (float(root.attrib[name].removesuffix("pt")) for name in ("width", "height"))
    root.attrib.update(
        {
            "width": f"{width + 2 * point_pad}pt",
            "height": f"{height + 2 * point_pad}pt",
            "viewBox": f"{-point_pad} {-point_pad} {width + 2 * point_pad} {height + 2 * point_pad}",
        }
    )
    with TemporaryDirectory(prefix="legend-glyphs-") as temporary:
        padded, raster = (Path(temporary) / "padded.svg", Path(temporary) / "padded.png")
        tree.write(str(padded), encoding="utf-8", xml_declaration=True)
        subprocess.run(  # noqa: S603 -- explicitly configured SVG renderer
            [
                str(svg_renderer),
                "--format=png",
                "--dpi-x",
                str(dpi),
                "--dpi-y",
                str(dpi),
                "--output",
                str(raster),
                str(padded),
            ],
            check=True,
        )
        with Image.open(raster) as image:
            pixels = np.asarray(image.convert("RGBA"))
            ys, xs = np.where((pixels[:, :, 3] > 20) & (pixels[:, :, :3].min(axis=2) < 235))
        if not len(xs):
            raise ValueError("Legend SVG has no rendered glyphs")
    pad_pixels = point_pad / 72 * dpi
    return Bbox.from_extents(
        (xs.min() - pad_pixels) / dpi,
        (ys.min() - pad_pixels) / dpi,
        (xs.max() + 1 - pad_pixels) / dpi,
        (ys.max() + 1 - pad_pixels) / dpi,
    )


def _fit_legend(fig: plt.Figure, output: Path, svg_renderer: Path) -> dict:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inverse = fig.dpi_scale_trans.inverted()
    texts = [(text, inverse.transform(text.get_transform().transform(text.get_position()))) for text in fig.texts]
    anchors = [(legend, legend.get_bbox_to_anchor().transformed(inverse).frozen()) for legend in fig.legends]
    bounds = Bbox.union(
        [artist.get_window_extent(renderer).transformed(inverse) for artist in [*fig.texts, *fig.legends]]
    )
    measured = output / "legend_measurement.svg"
    fig.savefig(measured, bbox_inches=None, pad_inches=0)
    glyphs = _svg_ink_bounds(measured, svg_renderer)
    old_height = fig.get_size_inches()[1]
    glyphs = Bbox.from_extents(glyphs.x0, old_height - glyphs.y1, glyphs.x1, old_height - glyphs.y0)
    bounds = Bbox.union([bounds, glyphs])
    pad = max(plot_settings.linewidths["small"] / 72, 1 / fig.dpi)
    width = min(value / 25.4 for value in plot_settings.preset_sizes.values() if value / 25.4 >= bounds.width + 2 * pad)
    height = bounds.height + 2 * pad
    dx, dy = ((width - bounds.width) / 2 - bounds.x0, pad - bounds.y0)
    fig.set_size_inches(width, height)
    for text, position in texts:
        text.set_transform(fig.dpi_scale_trans)
        text.set_position((position[0] + dx, position[1] + dy))
    for legend, anchor in anchors:
        legend.set_bbox_to_anchor(
            (anchor.x0 + dx, anchor.y0 + dy, anchor.width, anchor.height), transform=fig.dpi_scale_trans
        )
    measured.unlink()
    return {
        "unscaled_native_artists": True,
        "measured_bounds_inches": list(bounds.bounds),
        "clearance_points": pad * 72,
        "svg_renderer": str(svg_renderer),
    }


def _legend(micro: pd.DataFrame, output: Path, svg_renderer: Path) -> dict:
    root = _build_taxonomy_tree(micro)
    fig = _taxonomy_legend_figure(root)
    handles = [
        Patch(facecolor=GREY, label="Reference primary assignment"),
        Patch(facecolor=BLUE, label="AlphaNovo primary assignment"),
        Patch(facecolor="white", hatch="////", label="Shared-source peptide group"),
        Patch(facecolor="white", hatch="..", label="Unresolved assignment"),
        *_workflow_handles(),
    ]
    legend = fig.legend(
        handles=handles,
        loc="upper center",
        ncol=1,
        frameon=False,
        fontsize=BODY_FONT_SIZE_PT,
        borderpad=0,
        borderaxespad=0,
    )
    fig.canvas.draw()
    box = legend.get_window_extent(fig.canvas.get_renderer())
    width, height = fig.get_size_inches()
    fig.set_size_inches(width, height + box.height / fig.dpi + 0.7 / 25.4)
    fit = _fit_legend(fig, output, svg_renderer)
    record = _save(fig, output / "fig5_legend")
    record["glyph_fit"] = fit
    plt.close(fig)
    return record
