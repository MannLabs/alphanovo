"""Draw Figure 5 around AlphaNovo search yield, replication and the taxonomy of gut metaproteomes.

The panels are drawn first, then placed in two rows whose boxes fit the measured ticks, labels
and titles, as Figures 3 and 6 are. Content whose geometry follows its box (the fold grid, the
replicate diagrams, bar-label room and the taxonomy wheel) is redrawn at every placement.
"""

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from alphapepttools.pl.colors import BaseColormaps
from matplotlib.axes import Axes
from matplotlib.font_manager import FontProperties
from matplotlib.legend import Legend
from matplotlib.patches import Arc, Ellipse, FancyBboxPatch, Patch, Polygon, Rectangle
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator, MultipleLocator, StrMethodFormatter

from alphanovo.utils.figures import layout
from alphanovo.utils.figures.colors import BLUE, INK, LIGHT_GREY, MUTED, BasePalettes, tint
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.units import MM_PER_INCH, PT_PER_INCH, PT_PER_MM
from experiments.metaproteomics_explorations.figure5_composition import COHORT_GROUPS

TEXT_PT = plot_settings.font_sizes["medium"]
LW = plot_settings.linewidths
COMPACT = plot_settings.legend["compact"]
TICK_OFFSET_PT = plot_settings.ticks["major"]["size"] + plot_settings.ticks["major"]["pad"]
MINUS = "AN\u2212"
BAR_HEIGHT = 0.6
FOOD_DISPLAY_LIMIT = 12
YIELD_SOURCES = (("reference", MUTED), ("AlphaNovo", BLUE))
YIELD_SEARCHES = ("reference-only", "expanded")
TREE_RANKS = ["phylum", "genus", "species"]
TAXONOMY_SPECIFICITY_RANKS = ["species", "genus", "family", "order", "class", "phylum", "domain"]
TREE_CAPS = {"phylum": 5, "genus": 4, "species": 2}
TREE_MIN_PARENT_SHARE = 0.02
TREE_RING_RADII = {"root": 0.175, "phylum": 0.255, "genus": 0.46, "species": 0.615}
TREE_BAR_BASE = 0.635
TREE_BAR_SPAN = 0.115
TREE_BAR_WIDTH_FRACTION = 0.68
TREE_LABEL_RADIUS = 0.765
TREE_SECTOR_ALPHA = {"phylum": 0.34, "genus": 0.72, "species": 0.86}
TREE_LABEL_LIMIT = 0.985
TREE_LABEL_GAP_EM = 0.6
TREE_HUB_LINESPACING = 1.45
TREE_HUB_PAD_PT = 0.6 * PT_PER_MM
TREE_FIT_PASSES = 4
TREE_FIT_TOLERANCE = 0.002
TREE_FIT_FILL = 0.985
TREE_GAP_DEGREES = 22.0
TREE_RANK_LABEL_DEGREES = 90.0
TREE_RIM_FONT_PT = plot_settings.font_sizes["small"]
TREE_PHYLA_KEY_CORNER = "upper left"
TREE_CONTRIBUTION_KEY_CORNER = "upper right"
_QUALITATIVE_COLORS = BasePalettes.get("qualitative", n=9)
TREE_PHYLUM_COLORS = tuple(
    plt.matplotlib.colors.to_hex(color)
    for color in (
        _QUALITATIVE_COLORS[0],
        _QUALITATIVE_COLORS[1],
        BaseColormaps.get("BuPu_r")(0.45),
        _QUALITATIVE_COLORS[3],
        _QUALITATIVE_COLORS[6],
    )
)
TREE_GENUS_TINT_FRACTIONS = (0.0, 0.16, 0.32, 0.48, 0.64)
TREE_POOL_PLURALS = {"phylum": "phyla", "genus": "genera", "species": "species"}
TREE_PARENT_RANK = {"phylum": "root", "genus": "phylum", "species": "genus"}
YIELD_CATEGORIES = {"psm": ("reference", "appended"), "ambiguity_groups": ("reference", "appended_only")}
YIELD_SCALES = {
    "psm": (1e6, "M", "million PSMs", "PSMs"),
    "ambiguity_groups": (1e3, "k", "thousand peptide groups", "peptide groups"),
}
SCHEMATIC_STAGES = ("donor", "stool", "digest", "LC-MS/MS")
SCHEMATIC_BRANCH = {"Technical replicates": 3, "Workflow replicates": 2, "Intra-individual": 1, "Inter-individual": 0}
SCHEMATIC_VARIANT_ALPHA = 0.1
SCHEMATIC_SEARCH_ALPHA = 0.25
COMPOSITION_TICKS = {
    "Technical replicates": "tech.",
    "Workflow replicates": "workflow",
    "Intra-individual": "intra",
    "Inter-individual": "inter",
}


def _display_taxon(name: object) -> str:
    """Return a readable taxon name without database underscores."""
    return str(name).replace("_", " ")


@dataclass
class TaxonNode:
    """One displayed taxon in the radial containment hierarchy.

    Attributes
    ----------
    key, name, rank : str
        Unique path through the tree, display name and taxonomic rank (``root`` for the hub).
    n_peptides : int
        Distinct peptides contained in the taxon.
    phylum : str or None
        Name of the enclosing named phylum.
    pooled : bool
        Whether the node pools several unnamed siblings.
    n_catalogue, n_appended : int
        Peptides with a reference assignment and peptides assigned only to appended entries.
    children : list of TaxonNode
        Displayed child taxa.
    theta, theta_min, theta_max, radius : float
        Polar placement assigned by :func:`_place_tree`.
    """

    key: str
    name: str
    rank: str
    n_peptides: int
    phylum: str | None
    pooled: bool = False
    n_catalogue: int = 0
    n_appended: int = 0
    children: list["TaxonNode"] = field(default_factory=list)
    theta: float = 0.0
    theta_min: float = 0.0
    theta_max: float = 0.0
    radius: float = 0.0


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


def build_taxonomy_tree(lca: pd.DataFrame) -> TaxonNode:
    """Contain distinct phylum-resolved peptides in named and pooled phyla, genera and species.

    Parameters
    ----------
    lca : pandas.DataFrame
        One row per I/L-normalized peptide with completed UniRef100 hits, its lineage and its
        reference-only and appended contributions.

    Returns
    -------
    TaxonNode
        The hub, holding every phylum-resolved peptide.
    """

    def node_for(frame: pd.DataFrame, key: str, name: str, rank: str, phylum: str | None) -> TaxonNode:
        return TaxonNode(
            key,
            name,
            rank,
            len(frame),
            phylum,
            n_catalogue=int(frame["catalogue"].sum()),
            n_appended=int(frame["appended_only"].sum()),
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
    if not root.children:
        raise ValueError("Figure 5 has no phylum-resolved peptides")
    return root


@dataclass(frozen=True)
class TreeGeometry:
    """Containment-band radii, bar track and label radius, all with rmax = 1.

    Attributes
    ----------
    rings : dict of str to float
        Outer radius of each rank's containment band.
    bar_base, bar_span : float
        Inner radius and full length of the contribution bars.
    label_radius : float
        Radius at which rim labels start.
    """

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


def _flipped(leaf: TaxonNode) -> bool:
    """Whether a rim label sits on the left half and is turned to read upright."""
    return 90 < np.rad2deg(leaf.theta) % 360 < 270


def _rim_pieces(leaf: TaxonNode) -> list[tuple[str, dict]]:
    """A rim label's name and reference-only and appended counts, outward from the rim.

    Each label reads name, reference-only count, appended count on the right half and in the
    reverse order on the left half, so the name always sits next to its bars.
    """
    name = (leaf.name, {"color": MUTED}) if leaf.pooled else (_species_row_label(leaf.name), {"style": "italic"})
    reference = (f"{leaf.n_catalogue:,}", {"color": MUTED})
    appended = (f"{leaf.n_appended:,}", {"color": BLUE})
    return [name, appended, reference] if _flipped(leaf) else [name, reference, appended]


def _rim_widths(ax: Axes, leaves: list[TaxonNode], size: float) -> tuple[dict[str, list[float]], float]:
    """Measure every rim label piece unrotated, in pixels, and the height of one label line."""
    renderer = ax.figure.canvas.get_renderer()
    probe = ax.text(0, 0, "", fontsize=size)
    widths = {}
    for leaf in leaves:
        widths[leaf.key] = []
        for text, properties in _rim_pieces(leaf):
            probe.set_text(text)
            probe.set_style(properties.get("style", "normal"))
            widths[leaf.key].append(probe.get_window_extent(renderer).width)
    height = probe.get_window_extent(renderer).height
    probe.remove()
    return widths, height


def _tree_label_scale(ax: Axes, leaves: list[TaxonNode], lengths: dict[str, float], height: float) -> float:
    """Measure every rim label against the box edge it actually points at, and return the scale."""
    box = ax.get_window_extent(ax.figure.canvas.get_renderer())
    radius_pixels = min(box.width, box.height) / 2
    usable = TREE_LABEL_LIMIT * radius_pixels
    scale = math.inf
    for leaf in leaves:
        along = (abs(math.cos(leaf.theta)), abs(math.sin(leaf.theta)))
        for reach, across in (along, along[::-1]):
            if reach <= 0.0:
                continue
            room = (usable - across * height / 2.0) / reach - lengths[leaf.key]
            scale = min(scale, room / (TREE_LABEL_RADIUS * radius_pixels))
    assert scale > 0.0, (
        f"the widest rim label leaves no radius for the tree at {TREE_LABEL_LIMIT:.3f} of the box; shrink TREE_CAPS or give the panel more height"
    )
    return scale


def _tree_phylum_colors(root: TaxonNode) -> dict[str, str]:
    """Map each named phylum to its cool containment hue, in descending-count order."""
    named = [node.name for node in root.children if not node.pooled]
    return {phylum: TREE_PHYLUM_COLORS[index % len(TREE_PHYLUM_COLORS)] for index, phylum in enumerate(named)}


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
            shade = tint(phylum_colors[phylum.name], fraction)
            colors[genus.key] = shade
            colors.update({species.key: shade for species in genus.children if not species.pooled})
    named_keys = {node.key for node in _walk_tree(root) if node.rank != "root" and (not node.pooled)}
    assert colors.keys() == named_keys
    return colors


def _tree_sector_radial_bounds(node: TaxonNode, geometry: TreeGeometry) -> tuple[float, float]:
    """Return the inner and outer radii of ``node``'s rank band."""
    assert node.rank in TREE_PARENT_RANK, f"the root has no containment band: {node.key}"
    inner = geometry.rings[TREE_PARENT_RANK[node.rank]]
    outer = geometry.rings[node.rank]
    assert inner < outer, f"{node.rank} containment band must have positive radial width"
    return (inner, outer)


def _draw_taxonomy_sectors(
    ax: Axes, root: TaxonNode, geometry: TreeGeometry, color_of: Callable[[TaxonNode], str]
) -> None:
    """Draw one annular sector per displayed taxon, using descendant leaf-slot bounds."""
    for node in _walk_tree(root):
        if node.rank == "root":
            continue
        assert node.theta_min < node.theta_max, f"{node.key} has no descendant angular span"
        inner, outer = _tree_sector_radial_bounds(node, geometry)
        ax.bar(
            0.5 * (node.theta_min + node.theta_max),
            outer - inner,
            width=node.theta_max - node.theta_min,
            bottom=inner,
            align="center",
            color=color_of(node),
            alpha=TREE_SECTOR_ALPHA[node.rank],
            edgecolor="white",
            linewidth=LW["small"],
            zorder=1,
        )


def _draw_tree_bars(  # noqa: PLR0913 -- native polar geometry and contribution scales
    ax: Axes,
    leaves: list[TaxonNode],
    geometry: TreeGeometry,
    slot: float,
    color_of: Callable[[TaxonNode], str],
    max_rows: int,
) -> None:
    """Draw reference-only and appended AN+ counts side by side on one log1p scale."""
    for leaf in leaves:
        ax.plot(
            [leaf.theta, leaf.theta],
            [leaf.radius, geometry.bar_base],
            color=color_of(leaf),
            linewidth=LW["small"],
            linestyle=(0, (1, 2.5)),
            zorder=1,
        )
        width = slot * TREE_BAR_WIDTH_FRACTION / 2
        for offset, count, fill in ((-0.5, leaf.n_catalogue, MUTED), (0.5, leaf.n_appended, BLUE)):
            ax.bar(
                leaf.theta + offset * width,
                geometry.bar_span * np.log1p(count) / np.log1p(max_rows),
                width=width * 0.9,
                bottom=geometry.bar_base,
                color=fill,
                edgecolor="none",
                zorder=3,
            )


def _rim_gap(ax: Axes, size: float) -> float:
    """Space between the pieces of one rim label, in pixels."""
    return TREE_LABEL_GAP_EM * size * ax.figure.dpi / PT_PER_INCH


def _label_tree_leaves(
    ax: Axes, leaves: list[TaxonNode], geometry: TreeGeometry, size: float, widths: dict[str, list[float]]
) -> None:
    """Write each rim label as separately coloured pieces along its leaf's radius."""
    box = ax.get_window_extent(ax.figure.canvas.get_renderer())
    radius_pixels = min(box.width, box.height) / 2
    gap = _rim_gap(ax, size)
    for leaf in leaves:
        degrees = np.rad2deg(leaf.theta) % 360
        flipped = _flipped(leaf)
        radius = geometry.label_radius
        for (text, properties), width in zip(_rim_pieces(leaf), widths[leaf.key], strict=True):
            ax.text(
                leaf.theta,
                radius,
                text,
                rotation=degrees + 180 if flipped else degrees,
                rotation_mode="anchor",
                ha="right" if flipped else "left",
                va="center",
                fontsize=size,
                clip_on=False,
                **properties,
            )
            radius += (width + gap) / radius_pixels


def _annotate_tree_ranks(ax: Axes, geometry: TreeGeometry, size: float) -> None:
    """Name each rank boundary in the 12 o'clock wedge, which carries no sectors."""
    for rank in TREE_RANKS:
        ax.text(
            np.deg2rad(TREE_RANK_LABEL_DEGREES),
            geometry.rings[rank],
            rank,
            ha="center",
            va="center",
            fontsize=size,
            color=MUTED,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
            zorder=6,
        )


def _annotate_tree_hub(ax: Axes, geometry: TreeGeometry, text: str) -> None:
    """Write the hub count on a white disc that stays inside the phylum ring."""
    hub = ax.text(0, 0, text, ha="center", va="center", linespacing=TREE_HUB_LINESPACING, zorder=6)
    renderer = ax.figure.canvas.get_renderer()
    extent = hub.get_window_extent(renderer)
    box = ax.get_window_extent(renderer)
    radius_pixels = min(box.width, box.height) / 2
    pad = TREE_HUB_PAD_PT * ax.figure.dpi / PT_PER_INCH
    radius = max(geometry.rings["root"], (0.5 * math.hypot(extent.width, extent.height) + pad) / radius_pixels)
    if radius >= geometry.rings["phylum"]:
        raise ValueError("The hub text reaches the phylum ring; shorten it or give the tree more room")
    circle = np.linspace(0, 2 * np.pi, 361)
    ax.fill(circle, np.full_like(circle, radius), color="white", edgecolor="none", zorder=5)
    ax.plot(circle, np.full_like(circle, radius), color=MUTED, linewidth=LW["medium"], zorder=5)


def _tree_ink_headroom(ax: Axes) -> float:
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


def _clear_polar(ax: Axes) -> None:
    """Empty the polar axes, keeping no angle or radius ticks that would lift its title."""
    ax.clear()
    ax.set_rlim(0, 1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_axis_off()


def _draw_taxonomy_tree(ax: Axes, root: TaxonNode, size: float, hub_text: str) -> None:
    """Draw radial taxonomic containment bands in a polar axes, sized to fill it."""
    leaves = _tree_leaves(root)
    colors = _tree_node_colors(root)
    max_rows = max(1, *(max(leaf.n_catalogue, leaf.n_appended) for leaf in leaves))

    def color_of(node: TaxonNode) -> str:
        return MUTED if node.pooled else colors[node.key]

    _clear_polar(ax)
    _place_tree(root, _tree_geometry(1.0))
    widths, height = _rim_widths(ax, leaves, size)
    gap = _rim_gap(ax, size)
    lengths = {key: sum(pieces) + gap * (len(pieces) - 1) for key, pieces in widths.items()}
    scale = _tree_label_scale(ax, leaves, lengths, height)
    for _ in range(TREE_FIT_PASSES):
        _clear_polar(ax)
        geometry = _tree_geometry(scale)
        slot = _place_tree(root, geometry)
        _draw_taxonomy_sectors(ax, root, geometry, color_of)
        _draw_tree_bars(ax, leaves, geometry, slot, color_of, max_rows)
        _label_tree_leaves(ax, leaves, geometry, size, widths)
        _annotate_tree_ranks(ax, geometry, size)
        _annotate_tree_hub(ax, geometry, hub_text)
        headroom = _tree_ink_headroom(ax)
        if headroom <= 1.0 + TREE_FIT_TOLERANCE:
            break
        scale *= headroom


def _draw_taxonomy(ax: Axes, root: TaxonNode) -> None:
    """Draw the wheel at its box size, then its phylum and contribution keys in the box corners."""
    _draw_taxonomy_tree(ax, root, TREE_RIM_FONT_PT, f"phylum identified\n{root.n_peptides:,} peptides")
    colors = _tree_phylum_colors(root)
    phyla = [
        Patch(facecolor=colors[node.name], label=_display_taxon(node.name)) for node in root.children if not node.pooled
    ]
    contributions = [Patch(facecolor=MUTED, label="reference"), Patch(facecolor=BLUE, label="AlphaNovo")]
    for handles, title, corner in (
        (phyla, "phyla", TREE_PHYLA_KEY_CORNER),
        (contributions, None, TREE_CONTRIBUTION_KEY_CORNER),
    ):
        ax.add_artist(
            Legend(
                ax,
                handles,
                [handle.get_label() for handle in handles],
                title=title,
                alignment="left",
                loc=corner,
                bbox_to_anchor=(0, 0, 1, 1),
                bbox_transform=ax.transAxes,
                **COMPACT,
            )
        )
    ax.set_title("common NCBI taxonomy")


def complete_uniref_hits(lca: pd.DataFrame) -> pd.DataFrame:
    """Select peptides whose UniRef100 taxonomy search completed with a hit.

    Parameters
    ----------
    lca : pandas.DataFrame
        One row per I/L-normalized peptide with its taxonomy search ``status``.

    Returns
    -------
    pandas.DataFrame
        Rows whose status is ``complete_hit``.
    """
    hits = lca.loc[lca["status"].eq("complete_hit")]
    if hits.empty:
        raise ValueError("Figure 5 has no completed UniRef100 taxonomic hits")
    return hits


def rank_assignments(lca: pd.DataFrame) -> pd.DataFrame:
    """Count peptides with an explicit assignment at each named rank, from domain to species.

    Parameters
    ----------
    lca : pandas.DataFrame
        One row per I/L-normalized peptide with one lineage column per rank.

    Returns
    -------
    pandas.DataFrame
        ``rank`` and ``resolved`` peptide counts; ranks overlap and ancestors are not inferred.
    """
    unique_lca = lca.drop_duplicates("norm")
    return pd.DataFrame(
        {
            "rank": TAXONOMY_SPECIFICITY_RANKS[::-1],
            "resolved": [int(unique_lca[rank].notna().sum()) for rank in TAXONOMY_SPECIFICITY_RANKS[::-1]],
        }
    )


def run_counts(cohort: pd.DataFrame) -> dict[str, int]:
    """Count declared acquisitions of each replicate series, including runs without accepted peptides.

    Parameters
    ----------
    cohort : pandas.DataFrame
        Acquisition ``sample`` names and replicate-series codes in ``group``.

    Returns
    -------
    dict of str to int
        Acquisitions per replicate-series label.
    """
    if cohort["sample"].isna().any() or cohort["sample"].duplicated().any():
        raise ValueError("Cohort acquisition identities must be present and unique")
    if not cohort["group"].isin(dict(COHORT_GROUPS)).all():
        raise ValueError("Cohort contains an undeclared replicate group")
    counts = cohort.groupby("group")["sample"].size()
    return {label: int(counts.get(code, 0)) for code, label in COHORT_GROUPS}


def _species_row_label(name: str) -> str:
    """Abbreviate a binomial to its genus initial, keeping pooled and single-word names whole."""
    if name[:1].isdigit():
        return name
    genus, _, epithet = name.partition(" ")
    if not epithet:
        return _display_taxon(name)
    initial = f"[{genus[1]}.]" if genus.startswith("[") else f"{genus[0]}."
    return f"{initial} {_display_taxon(epithet)}"


def _draw_yield(ax: Axes, rows: dict, key: str) -> list[tuple[Rectangle, Text]]:
    """Stack each search's PSMs or peptide groups by source and mark the expanded search's change.

    Returns each drawn segment with its label, for :func:`_fit_yield`.
    """
    unit, suffix, xlabel, ylabel = YIELD_SCALES[key]
    labelled = []
    for y, search in ((1, MINUS), (0, "AN+")):
        left = 0.0
        for category, (_, color) in zip(YIELD_CATEGORIES[key], YIELD_SOURCES, strict=True):
            value = rows[search][category] / unit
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
    before, after = (sum(rows[search][category] for category in YIELD_CATEGORIES[key]) for search in (MINUS, "AN+"))
    change = "undefined" if before == 0 else f"{100 * (after / before - 1):+.1f}%"
    ax.annotate(change, (after / unit, 0), xytext=(layout.BAR_LABEL_PAD_PT, 0), textcoords="offset points", va="center")
    longest = max(before, after) / unit
    ax.set_xticks([tick for tick in MaxNLocator(3).tick_values(0, longest) if tick <= longest])
    ax.set_yticks([1, 0], list(YIELD_SEARCHES))
    ax.set_ylim(-0.5, 1.5)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    return labelled


def _fit_yield(ax: Axes, labelled: list[tuple[Rectangle, Text]]) -> None:
    """Widen the x axis to hold the change label, then require every segment label to fit its bar."""
    renderer = ax.figure.canvas.get_renderer()
    change = next(text for text in ax.texts if text not in {label for _, label in labelled})
    ax.set_xlim(0, layout.label_room_limit(ax, change.xy[0], change))
    padding = layout.BAR_LABEL_PAD_PT * ax.figure.dpi / PT_PER_INCH
    for bar, label in labelled:
        if label.get_window_extent(renderer).width + 2 * padding > bar.get_window_extent(renderer).width:
            raise ValueError(f"Search-yield label {label.get_text()} does not fit its bar")


def key(ax: Axes, entries: Sequence[tuple[str, str]], ncols: int | None = None) -> Legend:
    """Key bar series inside the top of an axes, one legend gap right of its y axis.

    Parameters
    ----------
    ax : Axes
        Bar chart to key.
    entries : sequence of tuple of (str, str)
        Label and colour of each series.
    ncols : int, optional
        Entries per row; all entries share one row by default.

    Returns
    -------
    Legend
        The key, anchored at the upper left of the axes.
    """
    handles = [Patch(facecolor=color, label=label) for label, color in entries]
    return ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0, 1),
        bbox_transform=layout.key_transform(ax),
        ncols=len(handles) if ncols is None else ncols,
        **COMPACT,
    )


def reserve_key(ax: Axes, key: Legend, rows: int) -> None:
    """Raise the top of a chart of ``rows`` unit-pitch bars so its key sits above the bars inside the axes.

    Parameters
    ----------
    ax : Axes
        Placed bar chart whose rows sit at 0 to ``rows - 1``.
    key : Legend
        Key anchored to the top of the axes.
    rows : int
        Number of bar rows.
    """
    renderer = ax.figure.canvas.get_renderer()
    reserved = key.get_window_extent(renderer).height + layout.LEGEND_GAP_PT * ax.figure.dpi / PT_PER_INCH
    ax.set_ylim(-0.5, -0.5 + rows * ax.bbox.height / (ax.bbox.height - reserved))


def _line_height_pt(fig: plt.Figure) -> float:
    """Height of one line of standard text, from its top to the bottom of its descenders."""
    _, height, _ = fig.canvas.get_renderer().get_text_width_height_descent(
        "lp", FontProperties(size=TEXT_PT), ismath=False
    )
    return height * PT_PER_INCH / fig.dpi


def labelled_bar_pitch_pt(fig: plt.Figure) -> float:
    """Return the row pitch of horizontal bars thick enough to hold one padded line of label text.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure whose renderer measures the standard text line.

    Returns
    -------
    float
        Points from one bar row to the next, at ``BAR_HEIGHT`` of the pitch per bar.
    """
    return (_line_height_pt(fig) + 2 * layout.BAR_LABEL_PAD_PT) / BAR_HEIGHT


def _ticked_bar_pitch_pt(fig: plt.Figure) -> float:
    """Row pitch of bars labelled at their ends: one tick-label line and one label padding."""
    return _line_height_pt(fig) + layout.BAR_LABEL_PAD_PT


def _fold_headers(folds: dict[str, list[int]]) -> list[str]:
    return [f"{fold}\n{', '.join(map(str, injections))}" for fold, injections in folds.items()]


def _fold_header_pt(fig: plt.Figure, folds: dict[str, list[int]]) -> float:
    """Height of the tallest fold column header."""
    renderer = fig.canvas.get_renderer()
    probes = [fig.text(0, 0, header, fontsize=TEXT_PT) for header in _fold_headers(folds)]
    height = max(probe.get_window_extent(renderer).height for probe in probes)
    for probe in probes:
        probe.remove()
    return height * PT_PER_INCH / fig.dpi


def draw_fold_grid(ax: Axes, width: float, height: float, title: str, folds: dict[str, list[int]]) -> None:
    """Mark, for each fold, the injections it discovers candidates on and the held-out injections it searches.

    Columns name the four technical injections that each fold holds out. The axes spans its box in
    points with y running down, so cells and text share one scale.

    Parameters
    ----------
    ax : Axes
        Axes cleared and redrawn at every placement.
    width, height : float
        Box size in points.
    title : str
        Panel title, set again after clearing.
    folds : dict of str to list of int
        Held-out injection numbers of each fold.
    """
    ax.clear()
    ax.set_axis_off()
    ax.set(xlim=(0, width), ylim=(height, 0))
    cell_width = width / len(folds)
    for column, header in enumerate(_fold_headers(folds)):
        ax.text((column + 0.5) * cell_width, 0, header, ha="center", va="top")
    top = _fold_header_pt(ax.figure, folds) + layout.LEGEND_GAP_PT
    cell_height = (height - top) / len(folds)
    for row, fold in enumerate(folds):
        y = top + row * cell_height
        ax.text(-TICK_OFFSET_PT, y + cell_height / 2, f"fold {fold}", ha="right", va="center")
        for column in range(len(folds)):
            held_out = row == column
            ax.add_patch(
                Rectangle(
                    (column * cell_width, y),
                    cell_width,
                    cell_height,
                    facecolor=(*plt.matplotlib.colors.to_rgb(BLUE), SCHEMATIC_SEARCH_ALPHA) if held_out else "white",
                    edgecolor=INK,
                    linewidth=LW["small"],
                    clip_on=False,
                )
            )
            label = "searched" if held_out else "discovery"
            ax.text((column + 0.5) * cell_width, y + cell_height / 2, label, ha="center", va="center")
    ax.set_title(title)


def _draw_heldout(ax: Axes, yields: dict) -> None:
    """Bar each fold's additional peptide groups as a share of those from the search of all twelve injections."""
    rows = sorted(yields["per_fold"], key=lambda row: row["fold"])
    positions = np.arange(len(rows))[::-1]
    for y, row in zip(positions, rows, strict=True):
        value = row["yield_percent"]
        if value is None:
            ax.text(0, y, "undefined", va="center")
            continue
        ax.barh(y, value, height=BAR_HEIGHT, color=BLUE)
        ax.text(value / 2, y, f"{value:.1f}%", ha="center", va="center", color="white")
    ax.axvline(100, color=INK, linestyle="--", linewidth=LW["small"], clip_on=False)
    ax.set_yticks(positions, [f"fold {row['fold']}" for row in rows])
    longest = max(100, *(row["yield_percent"] or 0 for row in rows))
    ax.set(xlim=(0, longest), ylim=(-0.5, len(rows) - 0.5), xticks=[0, 50, 100])
    ax.set_xlabel("additional peptide groups recovered\n(% of 12-injection search)")


def _icon_donor(ax: Axes, x: float, y: float, r: float) -> None:
    """Head over shoulders: the person a stool sample came from."""
    ax.add_patch(Ellipse((x, y + 0.55 * r), 0.8 * r, 0.8 * r, facecolor="white", edgecolor=INK, linewidth=LW["medium"]))
    ax.add_patch(
        Arc((x, y - 0.75 * r), 1.9 * r, 1.4 * r, theta1=25.0, theta2=155.0, edgecolor=INK, linewidth=LW["medium"])
    )


def _icon_stool(ax: Axes, x: float, y: float, r: float) -> None:
    """A stool sample, drawn as the blob this literature has settled on."""
    ax.add_patch(Ellipse((x, y), 1.9 * r, 1.0 * r, facecolor=LIGHT_GREY, edgecolor=INK, linewidth=LW["medium"]))


def _icon_tube(ax: Axes, x: float, y: float, r: float) -> None:
    """A microcentrifuge tube: one independent extraction and digestion."""
    half, lid, top, taper, tip = (0.34 * r, y + 0.95 * r, y + 0.72 * r, y - 0.15 * r, y - 0.95 * r)
    ax.add_patch(
        Polygon(
            [(x - half, top), (x + half, top), (x + half, taper), (x, tip), (x - half, taper)],
            closed=True,
            facecolor="white",
            edgecolor=INK,
            linewidth=LW["medium"],
        )
    )
    for xs, ys in (
        ([x - 1.25 * half, x + 1.25 * half], [lid, lid]),
        ([x - half] * 2, [top, lid]),
        ([x + half] * 2, [top, lid]),
    ):
        ax.plot(xs, ys, color=INK, linewidth=LW["medium"])


def _icon_spectrum(ax: Axes, x: float, y: float, r: float) -> None:
    """A stick spectrum: one LC-MS/MS acquisition."""
    heights = (0.55, 1.3, 0.35, 0.95, 0.5)
    base = y - 0.75 * r
    for offset, height in zip(np.linspace(-0.7 * r, 0.7 * r, len(heights)), heights, strict=True):
        ax.plot([x + offset] * 2, [base, base + height * r], color=INK, linewidth=LW["medium"], solid_capstyle="butt")
    ax.plot([x - r, x + r], [base, base], color=INK, linewidth=LW["medium"])


SCHEMATIC_ICONS = (_icon_donor, _icon_stool, _icon_tube, _icon_spectrum)


def _draw_replicates(ax: Axes, width: float, height: float) -> None:
    """Show the four replicate hierarchies as branching diagrams, one row each.

    The axes spans its box in points with y running up, so icons, bands and text share one scale.
    """
    ax.clear()
    ax.set_axis_off()
    ax.set(xlim=(0, width), ylim=(0, height))
    renderer = ax.figure.canvas.get_renderer()
    first = layout.text_width(SCHEMATIC_STAGES[0], TEXT_PT) / 2
    last = width - layout.text_width(SCHEMATIC_STAGES[-1], TEXT_PT) / 2
    positions = np.linspace(first, last, len(SCHEMATIC_STAGES))
    headers = [
        ax.text(x, height, name, ha="center", va="top") for x, name in zip(positions, SCHEMATIC_STAGES, strict=True)
    ]
    header = max(text.get_window_extent(renderer).height for text in headers) * PT_PER_INCH / ax.figure.dpi
    pitch = (height - header) / len(COHORT_GROUPS)
    radius = (pitch - layout.LEGEND_GAP_PT) / (2 * (1.8 + 1 + 0.33))
    branch_offset, pad, clearance = 1.8 * radius, 0.33 * radius, 0.27 * radius
    for row, (_, label) in enumerate(COHORT_GROUPS):
        centre = height - header - row * pitch - (pitch + layout.LEGEND_GAP_PT) / 2
        ax.text(-TICK_OFFSET_PT, centre, label.lower(), ha="right", va="center")
        branch = SCHEMATIC_BRANCH[label]
        ax.add_patch(
            FancyBboxPatch(
                (positions[branch] - radius - pad, centre - branch_offset - radius - pad),
                positions[-1] - positions[branch] + 2 * (radius + pad),
                2 * (branch_offset + radius + pad),
                boxstyle=f"round,pad=0,rounding_size={2 * pad}",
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
                            [positions[stage - 1] + radius + clearance, x - radius - clearance],
                            [centre + start, centre + end],
                            color=BLUE if stage >= branch else MUTED,
                            linewidth=LW["small"],
                            zorder=1,
                        )
            for offset in offsets:
                icon(ax, x, centre + offset, radius)
    ax.set_title("replicate design")


def _draw_composition(ax: Axes, pairs: pd.DataFrame) -> None:
    """Draw within-series genus composition distances as violins, pairs and boxes."""
    order = [label for _, label in COHORT_GROUPS]
    if pairs.empty:
        raise ValueError("No within-series genus composition distances")
    common = {"data": pairs, "x": "group", "y": "braycurtis", "order": order, "orient": "v", "ax": ax, "color": BLUE}
    sns.violinplot(
        **common,
        saturation=1,
        alpha=0.18,
        inner=None,
        cut=0,
        density_norm="width",
        bw_adjust=0.7,
        linewidth=LW["small"],
        zorder=1,
    )
    sns.swarmplot(**common, size=1.5, alpha=0.55, linewidth=0, warn_thresh=1.0, zorder=2)
    lines = {"color": INK, "linewidth": LW["medium"], "zorder": 3}
    ax.boxplot(
        [pairs.loc[pairs["group"].eq(group), "braycurtis"].to_numpy() for group in order],
        positions=np.arange(len(order)),
        widths=0.42,
        manage_ticks=False,
        showfliers=False,
        boxprops=lines,
        whiskerprops=lines,
        capprops=lines,
        medianprops={**lines, "linewidth": LW["large"], "zorder": 4},
    )
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
    ax.set_xticks(range(len(order)), [COMPOSITION_TICKS[group] for group in order])
    ax.set(xlabel="", ylabel="Bray\u2013Curtis distance")
    ax.set_title("genus PSM composition")


def _percent(value: float) -> str:
    return f"{value:.1f}%" if value >= 0.1 or value == 0 else f"{value:.3f}%"


def _draw_resolution(ax: Axes, ranks: pd.DataFrame, denominator: int) -> None:
    """Bar the share of peptides with UniRef hits that each named rank resolves."""
    values = 100 * ranks["resolved"].to_numpy() / denominator
    positions = np.arange(len(ranks))[::-1]
    bars = ax.barh(positions, values, height=BAR_HEIGHT, color=BLUE)
    ax.bar_label(bars, labels=[_percent(value) for value in values], padding=layout.BAR_LABEL_PAD_PT)
    ax.set_yticks(positions, ranks["rank"])
    ax.set(ylim=(-0.5, len(ranks) - 0.5), xlabel="% of peptides with UniRef hits")
    ax.xaxis.set_major_locator(MultipleLocator(50))
    ax.set_title("taxonomic resolution")


def _draw_foods(ax: Axes, foods: list[dict]) -> None:
    """Bar the reviewed named food species with the most appended peptides."""
    selected = sorted(foods, key=lambda row: (-row["appended_peptides"], row["food_name"]))[:FOOD_DISPLAY_LIMIT]
    positions = np.arange(len(selected))[::-1]
    bars = ax.barh(positions, [row["appended_peptides"] for row in selected], height=BAR_HEIGHT, color=BLUE)
    ax.bar_label(bars, fmt="{:,.0f}", padding=layout.BAR_LABEL_PAD_PT)
    ax.set_yticks(positions, [row["food_name"] for row in selected])
    ax.set(ylim=(-0.5, len(selected) - 0.5), xlabel="peptides")
    ax.xaxis.set_major_locator(MaxNLocator(3, integer=True))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_title("food-associated AlphaNovo hits")


def _layout(
    fig: plt.Figure, axes: dict[str, Axes], settings: dict, key: Legend, folds: dict[str, list[int]]
) -> tuple[dict[str, tuple[float, float, float, float]], dict[str, float]]:
    """Boxes of every axes and the left edge of each panel letter, in page points.

    Bars that carry their label inside take the padded-label pitch, and the fold grid's cells are as thick
    as those bars, so row 1 is as tall as its taller column needs. The resolution and food charts take
    the tick-label pitch, and the composition panel takes what remains of the page height.
    """
    page_w, page_h = layout.page_size_pt(fig)
    dec = {name: layout.decorations_pt(ax) for name, ax in axes.items()}
    left_dec, top_dec, right_dec, bottom_dec = ({name: values[i] for name, values in dec.items()} for i in range(4))
    lead = layout.letter_lead(fig)
    gap, stack_gap = settings["column_gap_pt"], settings["stack_gap_pt"]
    labelled_pitch = labelled_bar_pitch_pt(fig)

    def most(values: dict, names: str) -> float:
        return max(values[name] for name in names.split())

    def cell(names: str) -> tuple[float, float, None, float]:
        return most(left_dec, names), most(right_dec, names), None, 1.0

    boxes: dict[str, tuple[float, float, float, float]] = {}
    letters: dict[str, float] = {}
    top1 = lead + most(top_dec, "psm design replicates")
    row1 = layout.columns(page_w, gap, [cell("psm groups"), cell("design heldout"), cell("replicates")])
    (letters["a"], yield_left, yield_width), (letters["b"], held_left, held_width), (letters["c"], *replicates) = row1
    reserved = (key.get_window_extent().height * PT_PER_INCH / fig.dpi) + layout.LEGEND_GAP_PT
    yield_between = bottom_dec["psm"] + stack_gap + top_dec["groups"]
    design_h = _fold_header_pt(fig, folds) + layout.LEGEND_GAP_PT + len(folds) * labelled_pitch * BAR_HEIGHT
    heldout_between = bottom_dec["design"] + stack_gap + top_dec["heldout"]
    row1_h = max(
        4 * labelled_pitch + reserved + yield_between,
        design_h + heldout_between + len(folds) * labelled_pitch,
    )
    groups_h = (row1_h - yield_between - reserved) / 2
    boxes["psm"] = (yield_left, top1, yield_width, groups_h + reserved)
    boxes["groups"] = (yield_left, top1 + row1_h - groups_h, yield_width, groups_h)
    boxes["design"] = (held_left, top1, held_width, design_h)
    heldout_top = top1 + design_h + heldout_between
    boxes["heldout"] = (held_left, heldout_top, held_width, top1 + row1_h - heldout_top)
    boxes["replicates"] = (replicates[0], top1, replicates[1], row1_h)
    ink1 = top1 + row1_h + most(bottom_dec, "groups heldout replicates")

    top2 = ink1 + layout.ROW_GAP_PT + lead + most(top_dec, "composition taxonomy")
    side = page_h - top2 - bottom_dec["taxonomy"]
    row2 = layout.columns(
        page_w,
        gap,
        [cell("composition resolution foods"), (left_dec["taxonomy"], right_dec["taxonomy"], side, 0.0)],
    )
    (letters["d"], column_left, column_width), (letters["g"], wheel_left, _) = row2
    letters["e"] = letters["f"] = letters["d"]
    boxes["taxonomy"] = (wheel_left, top2, side, side)
    ticked_pitch = _ticked_bar_pitch_pt(fig)
    resolution_h, foods_h = (len(axes[name].patches) * ticked_pitch for name in ("resolution", "foods"))
    before_resolution = bottom_dec["composition"] + layout.ROW_GAP_PT + lead + top_dec["resolution"]
    before_foods = bottom_dec["resolution"] + layout.ROW_GAP_PT + lead + top_dec["foods"]
    composition_h = page_h - bottom_dec["foods"] - foods_h - before_foods - resolution_h - before_resolution - top2
    boxes["composition"] = (column_left, top2, column_width, composition_h)
    resolution_top = top2 + composition_h + before_resolution
    boxes["resolution"] = (column_left, resolution_top, column_width, resolution_h)
    boxes["foods"] = (column_left, resolution_top + resolution_h + before_foods, column_width, foods_h)
    if min(groups_h, composition_h, column_width) <= 0:
        raise ValueError(
            f"Figure 5 does not fit its page: composition {composition_h:.1f} pt, column {column_width:.1f} pt"
        )
    return boxes, letters


def render(  # noqa: PLR0913
    output: Path,
    endpoints: dict,
    yields: dict,
    folds: dict[str, list[int]],
    pairs: pd.DataFrame,
    ranks: pd.DataFrame,
    denominator: int,
    foods: list[dict],
    root: TaxonNode,
    settings: dict,
) -> dict:
    """Draw every panel, fit the rows to the measured decorations and save the lettered figure.

    Parameters
    ----------
    output : Path
        Directory receiving ``fig5.pdf`` and its 300 dpi ``fig5.png`` preview.
    endpoints, yields : dict
        Pooled PSM and peptide-group counts per search and source; per-fold additional peptide-group yields.
    folds : dict of str to list of int
        Held-out injection numbers of each fold.
    pairs : pandas.DataFrame
        Within-series acquisition pairs with ``group`` and ``braycurtis``.
    ranks : pandas.DataFrame
        Named-rank ``rank`` and ``resolved`` counts from :func:`rank_assignments`.
    denominator : int
        Peptides with completed UniRef100 hits, the denominator of every rank share.
    foods : list of dict
        Reviewed named food species with ``food_name`` and ``appended_peptides``.
    root : TaxonNode
        Taxonomy wheel hub from :func:`build_taxonomy_tree`.
    settings : dict
        Page size, column and stacking gaps, and letter rows.

    Returns
    -------
    dict
        Page size in millimetres and the written files.
    """
    fig = plt.figure(figsize=np.array(settings["size_mm"]) / MM_PER_INCH, dpi=plot_settings.export["dpi"])
    page_w, page_h = layout.page_size_pt(fig)
    names = ("psm", "groups", "design", "heldout", "replicates", "composition", "resolution", "foods", "taxonomy")
    axes = {
        name: fig.add_axes(
            layout.page_rect(fig, 0, 0, page_w / 2, page_h / 2), projection="polar" if name == "taxonomy" else None
        )
        for name in names
    }
    labelled = {
        name: _draw_yield(axes[name], endpoints[category], category)
        for name, category in (("psm", "psm"), ("groups", "ambiguity_groups"))
    }
    yield_key = key(axes["psm"], YIELD_SOURCES)
    axes["psm"].set_title("search yield")
    _draw_heldout(axes["heldout"], yields)
    _draw_composition(axes["composition"], pairs)
    _draw_resolution(axes["resolution"], ranks, denominator)
    _draw_foods(axes["foods"], foods)
    fold_title = "recovery in held-out injections"
    for name, title in (("design", fold_title), ("replicates", "replicate design")):
        axes[name].set_axis_off()
        axes[name].set_title(title)
    _clear_polar(axes["taxonomy"])
    axes["taxonomy"].set_title("common NCBI taxonomy")

    def place() -> list[float]:
        boxes, _ = _layout(fig, axes, settings, yield_key, folds)
        for name, ax in axes.items():
            ax.set_position(layout.page_rect(fig, *boxes[name]))
        draw_fold_grid(axes["design"], *boxes["design"][2:], fold_title, folds)
        _draw_replicates(axes["replicates"], *boxes["replicates"][2:])
        _draw_taxonomy(axes["taxonomy"], root)
        for name in ("psm", "groups"):
            _fit_yield(axes[name], labelled[name])
        reserve_key(axes["psm"], yield_key, 2)
        for name in ("resolution", "foods"):
            layout.fit_bar_labels(axes[name])
        return [value for box in boxes.values() for value in box]

    layout.settle_layout(fig, place)
    _, letters = _layout(fig, axes, settings, yield_key, folds)
    for row, reference in settings["letter_rows"]:
        baseline = layout.title_baseline_pt(axes[reference])
        for letter in row:
            layout.panel_letter(fig, letters[letter], baseline, letter)
    layout.save_artwork(fig, output / "fig5.pdf")
    plt.close(fig)
    return {
        "size_mm": [page_w / PT_PER_MM, page_h / PT_PER_MM],
        "outputs": [str(output / "fig5.pdf"), str(output / "fig5.png")],
    }
