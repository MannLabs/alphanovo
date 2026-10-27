"""Native validation panels and editable Figure 5 supplementary assembly."""

import re
import subprocess
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lxml import etree
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.text import Text
from PIL import Image

from alphanovo.utils.figures.defaults import plot_settings
from experiments.metaproteomics_explorations import figure5_plotting as plotting
from experiments.metaproteomics_explorations.manuscript import manuscript_style

COLORS = plotting.COLORS | {"ink": "#252525"}
BODY_FONT_SIZE_PT = plot_settings.font_sizes["small"]
RECOVERY_LEGEND = [
    {"label": "Exact full-length recovery", "color": COLORS["primary"], "linestyle": "solid"},
    {"label": "Additional compatible-only support", "color": COLORS["compatible"], "linestyle": "solid"},
]
SVG_NAMESPACE_URI = "http://www.w3.org/2000/svg"
XLINK_NAMESPACE_URI = "http://www.w3.org/1999/xlink"
LETTER_LAYOUT = (
    ("crossfit_design", "a", 0.025, 0.0),
    ("candidate_recovery", "b", 0.0, 1.5),
    ("example_alignment", "c", 0.01, 0.0),
    ("example_spectrum", "d", 0.01, 0.0),
    ("clustering_evidence", "e", 0.0, 0.0),
    ("human_attribution", "f", 0.0, 0.0),
    ("unmapped", "g", 0.0, 0.0),
)

ATTRIBUTION_ASSIGNMENTS = (("All-hit LCA", COLORS["neutral"]), ("Human first", COLORS["primary"]))
ATTRIBUTION_GROUPS = (
    ("human", "Human"),
    ("microbial", "Bacteria / archaea"),
    ("plants", "Plants"),
    ("fungi", "Fungi"),
    ("viral", "Viruses"),
    ("eukaryota", "Other eukaryotes"),
    ("broad_lca", "Broad UniRef LCA"),
    ("no_uniref_hit", "No UniRef hit"),
    ("incomplete_evidence", "Incomplete evidence"),
)


def _save_panel(fig: plt.Figure, stem: Path) -> dict:
    fig.set_dpi(plot_settings.resolution["dpi"])
    (width_pt, height_pt) = fig.get_size_inches() * 72
    record = plotting._save(fig, stem)
    plt.close(fig)
    return record | {"width_pt": float(width_pt), "height_pt": float(height_pt)}


def _save_rows(fig: plt.Figure, output: Path, stem: str, rows: list[dict]) -> dict:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    extents = [
        {"text": text.get_text(), "bounds": list(text.get_window_extent(renderer).bounds)}
        for text in fig.findobj(Text)
        if text.get_visible() and text.get_text()
    ]
    metadata = _save_panel(fig, output / stem)
    metadata["numeric_rows"] = rows
    metadata["text_extents_px"] = extents
    plt.close(fig)
    return metadata


def _crossfit_design(output: Path, folds: dict) -> dict[str, dict]:
    output.mkdir(parents=True, exist_ok=True)
    order = tuple(sorted(folds))
    injection_count = len({item for fold in folds.values() for item in fold["heldout"]})
    discovery_count = len(folds[order[0]]["discovery"])
    heldout_count = len(folds[order[0]]["heldout"])
    small = plot_settings.font_sizes["small"]
    medium = plot_settings.font_sizes["medium"]
    large = plot_settings.font_sizes["large"]
    thin = plot_settings.linewidths["small"]
    with manuscript_style():
        (fig, ax) = plt.subplots(figsize=(plot_settings.preset_sizes["0.3"] / 25.4, 48 / 25.4))
        fig.subplots_adjust(left=0.025, right=0.975, bottom=0.025, top=0.975)
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")
        ax.text(0, 1, "Three-fold technical holdout", fontsize=large, weight="bold", va="top")
        ax.text(0, 0.895, f"{injection_count} injections · one digest", fontsize=medium, va="top")
        ax.text(0.61, 0.795, f"Injection groups ({heldout_count} each)", fontsize=small, ha="center")
        for column, group in enumerate(order):
            ax.text(0.355 + column * 0.255, 0.725, group, ha="center", fontsize=medium)
        design_rows = []
        for row_index, fold in enumerate(order):
            bottom = 0.54 - row_index * 0.155
            ax.text(0, bottom + 0.063, f"Fold {fold}", fontsize=medium, va="center")
            for column, group in enumerate(order):
                heldout = group == fold
                ax.add_patch(
                    Rectangle(
                        (0.23 + column * 0.255, bottom),
                        0.25,
                        0.125,
                        facecolor=COLORS["primary"] if heldout else COLORS["neutral"],
                        alpha=0.24 if heldout else 0.18,
                        linewidth=thin,
                        edgecolor=COLORS["ink"],
                    )
                )
                ax.text(
                    0.355 + column * 0.255,
                    bottom + 0.0625,
                    "Held out" if heldout else "Discovery",
                    fontsize=small,
                    ha="center",
                    va="center",
                    color=COLORS["ink"],
                )
            design_rows.append(
                {
                    "fold": fold,
                    "discovery_injections": len(folds[fold]["discovery"]),
                    "heldout_injections": len(folds[fold]["heldout"]),
                }
            )
        ax.text(
            0,
            0.175,
            f"{discovery_count} discovery → {heldout_count} held-out injections / fold",
            fontsize=small,
            va="top",
        )
        ax.text(0, 0.105, "Candidates frozen before held-out search", fontsize=small, va="top")
        ax.text(0, 0, "Technical replication; not biological replication", fontsize=small, va="bottom")
        return _save_rows(fig, output, "crossfit_design", design_rows)


def _candidate_recovery(output: Path, table: pd.DataFrame, folds: dict) -> dict[str, dict]:
    output.mkdir(parents=True, exist_ok=True)
    table = table.set_index("fold")
    order = tuple(sorted(folds))
    small = plot_settings.font_sizes["small"]
    large = plot_settings.font_sizes["large"]
    thin = plot_settings.linewidths["small"]
    with manuscript_style():
        (fig, ax) = plt.subplots(figsize=(plot_settings.preset_sizes["0.33"] / 25.4, 48 / 25.4))
        recovery_rows = []
        for index, fold in enumerate(order):
            row = table.loc[fold]
            denominator = int(row["frozen_candidate_denominator"])
            exact = int(row["exact_full_length_recovered"])
            total = int(row["full_length_recovered_at_least_once"])
            compatible_only = total - exact
            exact_pct = 100 * exact / denominator if denominator else None
            compatible_pct = 100 * compatible_only / denominator if denominator else None
            total_pct = 100 * total / denominator if denominator else None
            exact_label = "n/a" if exact_pct is None else f"{exact_pct:.1f}%"
            total_label = "n/a" if total_pct is None else f"{total_pct:.1f}%"
            y = 2 - index
            ax.barh(y, exact_pct or 0.0, height=0.4, color=COLORS["primary"])
            ax.barh(y, compatible_pct or 0.0, left=exact_pct or 0.0, height=0.4, color=COLORS["compatible"])
            ax.text(
                (exact_pct or 0.0) / 2, y, exact_label, fontsize=small, color=COLORS["ink"], ha="center", va="center"
            )
            ax.annotate(
                f"{total_label} total · {total:,}/{denominator:,}",
                xy=(0, y + 0.29),
                xytext=(plot_settings.ticks["major"]["pad"], 0),
                textcoords="offset points",
                fontsize=small,
                ha="left",
                va="bottom",
            )
            recovery_rows.append(
                {
                    "fold": fold,
                    "frozen_candidate_denominator": denominator,
                    "exact_full_length_recovered": exact,
                    "additional_compatible_only": compatible_only,
                    "full_length_recovered_at_least_once": total,
                    "exact_percent": exact_pct,
                    "total_percent": total_pct,
                }
            )
        ax.set(
            xlim=(0, 100),
            ylim=(-0.4, 2.85),
            yticks=(2, 1, 0),
            yticklabels=order,
            xticks=(0, 50, 100),
            xticklabels=("0", "50", "100"),
        )
        ax.set_title("Full-length candidate recovery", fontsize=large, weight="bold", loc="left", pad=4)
        ax.set_ylabel("Held-out fold", fontsize=small, labelpad=2)
        ax.set_xlabel("% of all frozen candidates\nShorter products excluded from recovery", fontsize=small, labelpad=3)
        ax.tick_params(labelsize=small, width=thin, length=2)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(pad=0.3)
        return _save_rows(fig, output, "candidate_recovery", recovery_rows)


def _draw_holdout(output: Path, table: pd.DataFrame, folds: dict) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    return {
        "crossfit_design": _crossfit_design(output, folds),
        "candidate_recovery": _candidate_recovery(output, table, folds),
    }


def _population(table: pd.DataFrame) -> dict:
    """Read published rows verbatim; display percentages against the eligible tier."""
    rows = {row["stage"]: row for row in table.to_dict("records")}
    stages = (
        "Appended-assigned AN+",
        "Exact full-baseline absence (eligible)",
        "Verified omission (at least one)",
        "Strongest supported subset",
        "Reference-compatible explanation",
    )
    selected = {
        stage: {
            **rows[stage],
            "peptides": int(rows[stage]["peptides"]),
            "denominator": int(rows[stage]["denominator"]),
            "fraction": float(rows[stage]["fraction"]),
        }
        for stage in stages
    }
    return {
        "appended": selected[stages[0]]["peptides"],
        "eligible": selected[stages[1]]["peptides"],
        "omission": selected[stages[2]]["peptides"],
        "strongest": selected[stages[3]]["peptides"],
        "reference_compatible": selected[stages[4]]["peptides"],
        "numeric_rows": list(selected.values()),
    }


def _clustering_text(values: dict) -> tuple:
    eligible = values["eligible"]
    (small, medium, large) = (plot_settings.font_sizes[key] for key in ("small", "medium", "large"))
    headers = [
        ("Clustering evidence: nested subsets", large, "bold"),
        (f"Separate pooled population: {values['appended']:,} appended-assigned AN+ peptides", small, "normal"),
        ("Not held-out folds or main search-yield groups", small, "normal"),
    ]
    nodes = [
        [
            (f"{eligible:,} eligible peptides", medium, "bold"),
            ("Exact UHGP-100 support; verified exact I/L-sequence absence", small, "normal"),
            ("from the full searched baseline", small, "normal"),
        ],
        [
            (
                f"{values['omission']:,} verified omissions ({100 * values['omission'] / eligible:.1f}% of {eligible:,})",
                medium,
                "bold",
            ),
            ("Verified cluster-member omission", small, "normal"),
        ],
        [
            (
                f"{values['strongest']:,} additionally supported ({100 * values['strongest'] / eligible:.1f}% of {eligible:,})",
                medium,
                "bold",
            ),
            ("Distinguishing fragments; completed alternative screen", small, "normal"),
            ("with no compatible baseline explanation", small, "normal"),
        ],
    ]
    footers = [
        (
            f"{values['reference_compatible']:,} reference-compatible cases: separate category, not subtracted",
            small,
            "normal",
        ),
        ("Unresolved / nonqualifying peptides are not called absent", small, "normal"),
        ("Descriptive tiers, not formal causes or an addition-specific / subset FDR", small, "normal"),
    ]
    return (headers, nodes, footers)


def _draw_clustering(output: Path, table: pd.DataFrame) -> dict[str, dict]:
    """Measure text space and use the smallest shared width that fits."""
    values = _population(table)
    eligible = values["eligible"]
    medium = plot_settings.font_sizes["medium"]
    thin = plot_settings.linewidths["small"]
    (headers, nodes, footers) = _clustering_text(values)
    with manuscript_style():
        fig = plt.figure(figsize=(1, 1), dpi=plot_settings.resolution["dpi"])
        renderer = fig.canvas.get_renderer()
        specs = headers + [item for node in nodes for item in node] + footers
        measured = {}
        for text, size, weight in specs:
            probe = fig.text(0, 0, text, fontsize=size, weight=weight)
            bounds = probe.get_window_extent(renderer)
            measured[text] = (bounds.width * 72 / fig.dpi, bounds.height * 72 / fig.dpi)
            probe.remove()
        (pad, indent, line_gap, arrow_gap) = (medium / 2, medium, thin * 2, medium * 1.5)
        outer = thin * 2

        def text_height(items: list[tuple]) -> float:
            return sum(measured[text][1] for (text, _, _) in items) + line_gap * (len(items) - 1)

        required = (
            max(
                *(measured[text][0] for (text, _, _) in headers + footers),
                *(
                    index * indent + 2 * pad + max(measured[text][0] for (text, _, _) in node)
                    for (index, node) in enumerate(nodes)
                ),
            )
            + 2 * outer
        )
        width_mm = next(
            value for value in sorted(set(plot_settings.preset_sizes.values())) if value / 25.4 * 72 >= required
        )
        width = width_mm / 25.4 * 72
        header_height = text_height(headers)
        node_heights = [text_height(node) + 2 * pad for node in nodes]
        height = 2 * outer + header_height + pad + sum(node_heights) + 2 * arrow_gap + pad + text_height(footers)
        fig.set_size_inches(width / 72, height / 72)
        texts = []

        def write_lines(items: list[tuple], x: float, top: float) -> None:
            for text, size, weight in items:
                artist = fig.text(
                    x / width, 1 - top / height, text, fontsize=size, weight=weight, va="top", color=COLORS["ink"]
                )
                texts.append(artist)
                top += measured[text][1] + line_gap

        write_lines(headers, outer, outer)
        top = outer + header_height + pad
        node_bounds = []
        for index, (node, node_height) in enumerate(zip(nodes, node_heights, strict=True)):
            left = outer + index * indent
            node_width = width - outer - left
            fig.add_artist(
                Rectangle(
                    (left / width, 1 - (top + node_height) / height),
                    node_width / width,
                    node_height / height,
                    transform=fig.transFigure,
                    facecolor=COLORS["neutral"] if index == 0 else COLORS["primary"],
                    alpha=0.18,
                    edgecolor=COLORS["ink"],
                    linewidth=thin,
                )
            )
            write_lines(node, left + pad, top + pad)
            node_bounds.append({"left_pt": left, "top_pt": top, "width_pt": node_width, "height_pt": node_height})
            bottom = top + node_height
            if index < len(nodes) - 1:
                center = (left + node_width / 2) / width
                fig.add_artist(
                    FancyArrowPatch(
                        (center, 1 - bottom / height),
                        (center, 1 - (bottom + arrow_gap) / height),
                        transform=fig.transFigure,
                        arrowstyle="-|>",
                        mutation_scale=medium,
                        shrinkA=0,
                        shrinkB=0,
                        linewidth=plot_settings.linewidths["medium"],
                        color=COLORS["primary"],
                    )
                )
            top = bottom + arrow_gap
        write_lines(footers, outer, bottom + pad)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        extents = [{"text": text.get_text(), "bounds": list(text.get_window_extent(renderer).bounds)} for text in texts]
        metadata = _save_panel(fig, output / "clustering_evidence")
        metadata.update(values)
        metadata.update(
            {
                "source": "data/population_flow.csv",
                "text_extents_px": extents,
                "node_bounds_pt": node_bounds,
                "required_text_width_pt": required,
                "selected_width_preset_mm": width_mm,
                "display_percentage_denominator": eligible,
                "population_scope": "Separate pooled all-accession appended-assigned PSM-derived I/L-normalized peptides; not main search-yield peptide-report groups or technical holdout folds",
                "interpretation": "Connected nested descriptive evidence tiers; no formal causal decomposition or addition-specific/subset FDR",
                "reference_compatible_policy": "Separate category; not subtracted from the strongest supported subset",
            }
        )
    return {"clustering_evidence": metadata}


def _census_panel(  # noqa: PLR0913 -- explicit native geometry and complete peptide population
    output: Path,
    stem: str,
    title: str,
    rows: list[dict],
    series: tuple[tuple[str, str], ...],
    *,
    denominator: int,
    note: str,
    width_mm: float,
) -> dict:
    """Draw labelled count bars against an explicit complete peptide population."""
    line = plotting._text_extent_mm("Hg", BODY_FONT_SIZE_PT, 1)[1]
    gap, pad = line / 2, plot_settings.linewidths["small"] * 25.4 / 72
    title_size = plot_settings.font_sizes["large"]
    title_height = plotting._text_extent_mm(title, title_size, 1)[1]
    pitch = (len(series) + 0.8) * line
    footer = f"Counts (% of all {denominator:,} distinct AN+ peptides)"
    note_height = plotting._text_extent_mm(note, BODY_FONT_SIZE_PT, 1)[1]
    height_mm = 2 * pad + title_height + gap + len(rows) * pitch + gap + note_height + line
    count_text = {}
    for row in rows:
        for name, _ in series:
            percent = 100 * row[name] / denominator
            share = f"{percent:.1f}%" if percent == 0 or percent >= 0.1 else f"{percent:.2g}%"
            count_text[row["category"], name] = f"{row[name]:,} ({share})"
    label_width = max(plotting._text_extent_mm(row["display"], BODY_FONT_SIZE_PT, 1)[0] for row in rows)
    count_width = max(plotting._text_extent_mm(text, BODY_FONT_SIZE_PT, 1)[0] for text in count_text.values())
    bar_start = label_width + gap
    bar_width = width_mm - 2 * pad - bar_start - count_width - gap
    if bar_width <= 0:
        raise ValueError("Peptide census labels leave no room for bars")
    maximum = max(1, *(row[name] for row in rows for name, _ in series))
    with manuscript_style():
        fig = plotting._figure(width_mm, height_mm)
        fig.text(
            pad / width_mm,
            1 - pad / height_mm,
            title,
            va="top",
            fontsize=title_size,
            weight="bold",
            color=COLORS["ink"],
        )
        table_height = len(rows) * pitch
        table_bottom = pad + note_height + line + gap
        ax = fig.add_axes(
            (pad / width_mm, table_bottom / height_mm, (width_mm - 2 * pad) / width_mm, table_height / height_mm)
        )
        ax.set(xlim=(0, width_mm - 2 * pad), ylim=(table_height, 0))
        ax.set_axis_off()
        for index, row in enumerate(rows):
            centre = (index + 0.5) * pitch
            ax.text(0, centre, row["display"], va="center", fontsize=BODY_FONT_SIZE_PT, color=COLORS["ink"])
            for offset, (name, color) in enumerate(series):
                y = centre + (offset - (len(series) - 1) / 2) * line * 1.1
                ax.barh(y, row[name] / maximum * bar_width, left=bar_start, height=line * 0.7, color=color)
                ax.text(
                    width_mm - 2 * pad,
                    y,
                    count_text[row["category"], name],
                    ha="right",
                    va="center",
                    fontsize=BODY_FONT_SIZE_PT,
                    color=COLORS["ink"],
                )
        fig.text(
            pad / width_mm,
            (pad + line) / height_mm,
            note,
            va="bottom",
            fontsize=BODY_FONT_SIZE_PT,
            color=COLORS["ink"],
            linespacing=1,
        )
        fig.text(pad / width_mm, pad / height_mm, footer, va="bottom", fontsize=BODY_FONT_SIZE_PT, color=COLORS["ink"])
        record = _save_rows(fig, output, stem, rows)
    return record | {"denominator": denominator, "series": [name for name, _ in series], "definition": note}


def _draw_attribution(
    output: Path,
    source_counts: pd.DataFrame,
    mapping_counts: pd.DataFrame,
    *,
    denominator: int,
    mapping_definition: str,
) -> dict:
    """Render exclusive source comparisons and a separate mapping coverage panel.

    Parameters
    ----------
    output : pathlib.Path
        Destination for unlettered panels.
    source_counts : pandas.DataFrame
        Long counts with ``assignment``, ``source_group`` and ``distinct_peptides``.
        Each assignment partitions the same complete AN+ peptide population.
    mapping_counts : pandas.DataFrame
        Counts with ``definition``, ``state`` and ``distinct_peptides``. Mapped,
        unmapped and incomplete states partition the complete peptide population.
    denominator : int
        Number of distinct I/L-normalized peptides in the complete AN+ population.
    mapping_definition : str
        Explicit ``any_reference`` or ``uniref100`` mapping definition.

    Returns
    -------
    dict
        Native artwork metadata for the human-attribution and unmapped panels.
    """
    source = source_counts.set_index(["assignment", "source_group"])["distinct_peptides"]
    if denominator <= 0 or source_counts.groupby("assignment").distinct_peptides.sum().to_dict() != {
        name: denominator for name, _ in ATTRIBUTION_ASSIGNMENTS
    }:
        raise ValueError("Source assignments must partition the complete peptide population")
    source = source.reindex(
        pd.MultiIndex.from_product(
            ([name for name, _ in ATTRIBUTION_ASSIGNMENTS], [group for group, _ in ATTRIBUTION_GROUPS])
        ),
        fill_value=0,
    )
    rows = [
        {
            "category": group,
            "display": display,
            **{name: int(source.loc[name, group]) for name, _ in ATTRIBUTION_ASSIGNMENTS},
        }
        for group, display in ATTRIBUTION_GROUPS
    ]
    sources = _census_panel(
        output,
        "human_attribution",
        "Taxonomic source attribution",
        rows,
        ATTRIBUTION_ASSIGNMENTS,
        denominator=denominator,
        note="Any human-compatible peptide is assigned to Human first.",
        width_mm=plot_settings.preset_sizes["0.5"],
    )
    definitions = {"any_reference": "UHGP90, human, cRAP or UniRef100", "uniref100": "UniRef100"}
    mapping = mapping_counts.loc[mapping_counts.definition.eq(mapping_definition)].set_index("state")
    if int(mapping.distinct_peptides.sum()) != denominator:
        raise ValueError("Mapping states must partition the complete peptide population")
    coverage = _census_panel(
        output,
        "unmapped",
        "Mapping coverage",
        [
            {"category": state, "display": label, "Peptides": int(mapping.loc[state, "distinct_peptides"])}
            for state, label in (
                ("mapped", "Mapped"),
                ("unmapped", "Unmapped"),
                ("incomplete_search", "No hit; incomplete search"),
            )
        ],
        (("Peptides", COLORS["primary"]),),
        denominator=denominator,
        note=(
            f"Reference: {definitions[mapping_definition]}\nKnown hits remain mapped if other searches are incomplete."
        ),
        width_mm=plot_settings.preset_sizes["0.4"],
    )
    return {"human_attribution": sources, "unmapped": coverage}


def _text(fig: plt.Figure, x: float, y: float, text: str, **kwargs) -> Text:
    return fig.text(x, y, text, fontsize=plot_settings.font_sizes["medium"], color=COLORS["ink"], **kwargs)


def _check_text(fig: plt.Figure) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for artist in fig.texts:
        box = artist.get_window_extent(renderer)
        if box.x0 < 0 or box.y0 < 0 or box.x1 > fig.bbox.width or (box.y1 > fig.bbox.height):
            raise ValueError(f"Text exceeds panel canvas: {artist.get_text()}")


def _alignment(output: Path, example: dict, pair: SimpleNamespace, locus: SimpleNamespace) -> dict:
    (start, end) = (int(locus.alignment_start0), int(locus.alignment_end0))
    (member, representative) = (pair.member_alignment[start:end], pair.representative_alignment[start:end])
    if not locus.interpretable or not locus.verified_omission or member.replace("L", "I") != example["norm"]:
        raise ValueError("Example does not carry the selected verified I/L-equivalent locus")
    sequences = [example["source_sequence"], member, representative]
    labels = ["Accepted AN+", "UHGP-100 member", "UHGP-90 representative"]
    fig = plt.figure(figsize=(plot_settings.preset_sizes["0.4"] / 25.4, 21 / 25.4))
    _text(fig, 0.006, 0.99, "Distinct pooled example: representative omission", va="top", weight="bold")
    probe = _text(fig, 0, 0, "W")
    fig.canvas.draw()
    cell = probe.get_window_extent(fig.canvas.get_renderer()).width * 1.2 / fig.bbox.width
    probe.set_text(labels[-1])
    label_end = probe.get_window_extent(fig.canvas.get_renderer()).width / fig.bbox.width + 0.03
    probe.remove()
    x0 = max(label_end, 0.99 - len(member) * cell)
    for row, (label, sequence) in enumerate(zip(labels, sequences, strict=True)):
        y = 0.73 - row * 0.21
        _text(fig, 0.006, y, label, va="center")
        for column, residue in enumerate(sequence):
            color = COLORS["primary"] if member[column] != representative[column] else COLORS["ink"]
            fig.text(
                x0 + (column + 0.5) * cell,
                y,
                residue,
                ha="center",
                va="center",
                fontsize=plot_settings.font_sizes["medium"],
                color=color,
                weight="bold" if member[column] != representative[column] else "normal",
            )
    fig.text(
        0.006,
        0.015,
        f"Member {int(locus.start0) + 1}\u2013{int(locus.end0)}; I/L-equivalent matching (not a sequence edit)",
        fontsize=plot_settings.font_sizes["small"],
        va="bottom",
        color=COLORS["ink"],
    )
    _check_text(fig)
    result = _save_panel(fig, output / "example_alignment")
    result.update(
        {
            "pair_id": example["pair_id"],
            "locus_id": example["locus_id"],
            "alignment_start0": start,
            "alignment_end0": end,
            "member_sequence": member,
            "representative_sequence": representative,
            "accepted_sequence": example["source_sequence"],
            "sources": ["data/selected_alignment.json", "data/frozen_examples.json"],
        }
    )
    return result


def _spectrum(example: dict, output: Path, colors: dict) -> dict:
    (peaks, intensity) = (np.asarray(example["peak_mz"]), np.asarray(example["peak_intensity"]))
    if not len(peaks) or intensity.max() <= 0:
        raise ValueError("Fresh example lacks measured nonzero spectrum peaks")
    intensity = intensity / intensity.max() * 100
    ions = [ion for form in example["local_distinguishing_ions"] for ion in form["ions"] if ion["observed_mz"] in peaks]
    ion = min(ions, key=lambda item: (item["ion_type"], item["ion_number"], item["observed_mz"]))
    (observed, alternative) = (ion["observed_mz"], ion["reference_nearest_mz"])
    height = float(intensity[peaks == observed].max())
    label = f"{ion['ion_type']}:{ion['ion_number']}"
    with manuscript_style():
        fig = plotting._figure(plot_settings.preset_sizes["0.5"], 35)
        fig.text(
            0.006,
            0.99,
            "Observed fragment supports the omitted peptide",
            va="top",
            fontsize=plot_settings.font_sizes["medium"],
            weight="bold",
        )
        fig.text(
            0.006,
            0.91,
            f"Scan {example['scan']} · precursor {example['precursor_mz']:.4f} m/z · charge {example['charge']}+",
            va="top",
            fontsize=BODY_FONT_SIZE_PT,
        )
        ax = fig.add_axes((0.09, 0.24, 0.87, 0.55))
        ax.vlines(peaks, 0, intensity, color=colors["neutral"], linewidth=plot_settings.linewidths["small"])
        ax.vlines(observed, 0, height, color=colors["primary"], linewidth=plot_settings.linewidths["large"])
        ax.vlines(
            alternative, -23, 0, color=colors["ink"], linestyles="dashed", linewidth=plot_settings.linewidths["medium"]
        )
        arrows = {"arrowstyle": "-", "color": colors["ink"], "linewidth": plot_settings.linewidths["small"]}
        ax.annotate(
            f"{label} observed\n{observed:.4f}",
            xy=(observed, height),
            xytext=(0.27, 0.99),
            textcoords="axes fraction",
            ha="center",
            va="top",
            fontsize=BODY_FONT_SIZE_PT,
            color=colors["primary"],
            arrowprops=arrows,
        )
        ax.annotate(
            f"Hypothetical expected\n{alternative:.4f}",
            xy=(alternative, -20),
            xytext=(0.7, 0.72),
            textcoords="axes fraction",
            ha="center",
            va="top",
            fontsize=BODY_FONT_SIZE_PT,
            color=colors["ink"],
            arrowprops=arrows,
        )
        ax.set(xlim=(min(0, peaks.min()), peaks.max() * 1.015), ylim=(-25, 145), yticks=[0, 100])
        ax.set_xlabel("m/z", fontsize=BODY_FONT_SIZE_PT, labelpad=1)
        ax.set_ylabel("Relative intensity (%)", fontsize=BODY_FONT_SIZE_PT, labelpad=1)
        ax.tick_params(labelsize=BODY_FONT_SIZE_PT, width=plot_settings.linewidths["small"], length=2, pad=1)
        for spine in ax.spines.values():
            spine.set_linewidth(plot_settings.linewidths["small"])
        constraint = fig.text(
            0.006,
            0.065,
            "Measured fragment is a positive constraint, not a missing-peak argument.",
            fontsize=BODY_FONT_SIZE_PT,
            va="bottom",
        )
        fig.text(
            0.006,
            0.015,
            "Alternative position is hypothetical; precursor and baseline screen also apply.",
            fontsize=BODY_FONT_SIZE_PT,
            va="bottom",
        )
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        gap = plot_settings.ticks["major"]["pad"] / 72 * fig.dpi
        shift = (
            constraint.get_window_extent(renderer).y1 + gap - ax.xaxis.label.get_window_extent(renderer).y0
        ) / fig.bbox.height
        (left, bottom, width, height) = ax.get_position().bounds
        ax.set_position((left, bottom + shift, width, height - shift))
        checked = plotting._save(fig, output / "example_spectrum")
        plt.close(fig)
    return {
        "width_pt": checked["width_mm"] / 25.4 * 72,
        "height_pt": checked["height_mm"] / 25.4 * 72,
        "ink": checked["ink"],
        "outputs": checked["outputs"],
        "observation_id": example["observation_id"],
        "displayed_excluding_ions": [ion],
        "raw_peak_count": len(peaks),
        "global_status": example["global_status"],
    }


def _layout(panels: dict) -> tuple:
    """Reserve measured letter gutters without scaling any panel or its text."""
    size = plot_settings.font_sizes["large"]
    with manuscript_style():
        probe = plt.figure(figsize=(1, 1), dpi=plot_settings.resolution["dpi"])
        renderer = probe.canvas.get_renderer()
        font = FontProperties(family="Arimo", weight="bold", size=size)
        widths = {
            letter: renderer.get_text_width_height_descent(letter, font, ismath=False)[0] * 72 / probe.dpi
            for (_, letter, _, _) in LETTER_LAYOUT
        }
        plt.close(probe)
    inset = plot_settings.linewidths["small"]
    clearance = plot_settings.font_sizes["medium"] / 2
    gutter = inset + max(widths.values()) + clearance
    gap = plot_settings.font_sizes["medium"]
    top_width = sum(panels[name]["width_pt"] for name in ("crossfit_design", "candidate_recovery")) + gap + 2 * gutter
    left_width = max(panels[name]["width_pt"] for name in ("example_alignment", "example_spectrum"))
    middle_width = left_width + panels["clustering_evidence"]["width_pt"] + gap + 2 * gutter
    bottom_width = sum(panels[name]["width_pt"] for name in ("human_attribution", "unmapped")) + gap + 2 * gutter
    width = max(top_width, middle_width, bottom_width)
    top_left = (width - top_width) / 2 + gutter
    placements = [
        ("crossfit_design", top_left, 0.0, panels["crossfit_design"]),
        (
            "candidate_recovery",
            top_left + panels["crossfit_design"]["width_pt"] + gap + gutter,
            0.0,
            panels["candidate_recovery"],
        ),
    ]
    top = max(panels[name]["height_pt"] for name in ("crossfit_design", "candidate_recovery")) + gap
    middle_top = top
    for name in ("example_alignment", "example_spectrum"):
        left = gutter + (left_width - panels[name]["width_pt"]) / 2
        placements.append((name, left, top, panels[name]))
        top += panels[name]["height_pt"] + gap
    placements.append(
        (
            "clustering_evidence",
            width - panels["clustering_evidence"]["width_pt"],
            middle_top,
            panels["clustering_evidence"],
        )
    )
    top = max(top - gap, middle_top + panels["clustering_evidence"]["height_pt"]) + gap
    placements.extend(
        (
            ("human_attribution", gutter, top, panels["human_attribution"]),
            ("unmapped", width - panels["unmapped"]["width_pt"], top, panels["unmapped"]),
        )
    )
    height = top + max(panels[name]["height_pt"] for name in ("human_attribution", "unmapped"))
    letters = [
        {
            "panel": bound_name,
            "letter": letter,
            "x_pt": x - gutter + inset,
            "top_pt": panel_top + fraction * metadata["height_pt"] + offset,
            "measured_width_pt": widths[letter],
        }
        for ((name, x, panel_top, metadata), (bound_name, letter, fraction, offset)) in zip(
            placements, LETTER_LAYOUT, strict=True
        )
    ]
    return (
        width,
        height,
        placements,
        {
            "coordinate_system": "points from top-left; native-size panels; no scaling",
            "font_family": "Arimo",
            "font_weight": "bold",
            "font_size_pt": size,
            "font_size_source": "plot_settings.font_sizes.large",
            "letter_gutter_pt": gutter,
            "minimum_letter_to_panel_gap_pt": clearance,
            "outer_inset_pt": inset,
            "letters": letters,
            "layer_policy": "In-memory transparent assembly layer; not a public data panel or standalone ink-validation target",
        },
    )


def _render_layer(width: float, height: float, metadata: dict) -> dict:
    """Emit one transparent editable letter layer at identical native coordinates."""
    layers = {}
    with manuscript_style():
        fig = plt.figure(figsize=(width / 72, height / 72), dpi=plot_settings.resolution["dpi"])
        for item in metadata["letters"]:
            fig.text(
                item["x_pt"] / width,
                1 - item["top_pt"] / height,
                item["letter"],
                ha="left",
                va="top",
                family="Arimo",
                weight="bold",
                fontsize=plot_settings.font_sizes["large"],
                color=COLORS["ink"],
            )
        for suffix in ("pdf", "svg", "png"):
            buffer = BytesIO()
            fig.savefig(
                buffer,
                format=suffix,
                dpi=plot_settings.resolution["dpi"],
                transparent=True,
                bbox_inches=None,
                pad_inches=0,
            )
            buffer.seek(0)
            layers[suffix] = buffer
        plt.close(fig)
    return layers


def _add_svg(destination: etree._Element, path: Path | BytesIO, x: float, y: float, prefix: str) -> None:
    """Embed an unscaled tile while isolating its clipping and element identifiers."""
    source = etree.parse(str(path) if isinstance(path, Path) else path).getroot()
    identifiers = {node.attrib["id"]: prefix + node.attrib["id"] for node in source.iter() if "id" in node.attrib}
    for node in source.iter():
        if "id" in node.attrib:
            node.attrib["id"] = identifiers[node.attrib["id"]]
        for name, value in list(node.attrib.items()):
            replaced = re.sub("url\\(#([^)]*)\\)", lambda match: "url(#" + identifiers[match.group(1)] + ")", value)
            if (
                name in ("href", "{" + XLINK_NAMESPACE_URI + "}href")
                and replaced.startswith("#")
                and (replaced[1:] in identifiers)
            ):
                replaced = "#" + identifiers[replaced[1:]]
            node.attrib[name] = replaced
    source.attrib.update({"x": f"{x:.8f}", "y": f"{y:.8f}"})
    for name in ("width", "height"):
        source.attrib[name] = str(float(source.attrib[name].removesuffix("pt")))
    destination.append(source)


def _assemble(panels: dict, output: Path, svg_renderer: Path, legend: dict) -> dict:
    """Place native panels, lettering and the shared legend in an editable PDF."""
    version = subprocess.run(  # noqa: S603 -- explicitly configured installed renderer
        [str(svg_renderer), "--version"], capture_output=True, text=True, check=True
    ).stdout.strip()
    (width, height, placements, lettering) = _layout(panels)
    gap = plot_settings.font_sizes["medium"]
    placements.append(("legend", (width - legend["width_pt"]) / 2, height + gap, legend))
    height += gap + legend["height_pt"]
    if width / 72 * 25.4 > 183 or height / 72 * 25.4 > 170:
        raise ValueError("Supplementary composition exceeds publication dimensions")
    svg = etree.Element(
        "{" + SVG_NAMESPACE_URI + "}svg",
        nsmap={None: SVG_NAMESPACE_URI, "xlink": XLINK_NAMESPACE_URI},
        width=f"{width}pt",
        height=f"{height}pt",
        viewBox=f"0 0 {width} {height}",
    )
    scale = plot_settings.resolution["dpi"] / 72
    raster = Image.new("RGB", (round(width * scale), round(height * scale)), "white")
    layout = []
    for index, (name, x, top, metadata) in enumerate(placements):
        _add_svg(svg, Path(metadata["outputs"]["svg"]), x, top, f"tile{index}_")
        with Image.open(metadata["outputs"]["png"]) as image:
            raster.paste(image.convert("RGB"), (round(x * scale), round(top * scale)))
        layout.append(
            {
                "panel": name,
                "x_pt": x,
                "top_pt": top,
                "width_pt": metadata["width_pt"],
                "height_pt": metadata["height_pt"],
            }
        )
    layer = _render_layer(width, height, lettering)
    _add_svg(svg, layer["svg"], 0, 0, "assembly_letters_")
    svg[-1].set("id", "assembly-lettering")
    with Image.open(layer["png"]) as image:
        raster.paste(image, (0, 0), image)
    stem = output / "figure5_supplementary"
    etree.ElementTree(svg).write(str(stem.with_suffix(".svg")), encoding="utf-8", xml_declaration=True)
    raster.save(stem.with_suffix(".png"), dpi=(plot_settings.resolution["dpi"],) * 2)
    subprocess.run(  # noqa: S603 -- explicitly configured installed renderer
        [str(svg_renderer), "--format=pdf", "--output", str(stem.with_suffix(".pdf")), str(stem.with_suffix(".svg"))],
        check=True,
    )
    ink = plotting._ink(stem.with_suffix(".png"))
    if min(ink["width"], ink["height"]) < 0.92:
        raise ValueError(f"Composite ink fill below 92%: {ink}")
    return {
        "width_mm": width / 72 * 25.4,
        "height_mm": height / 72 * 25.4,
        "layout": layout,
        "lettering": lettering,
        "ink": ink,
        "svg_renderer": {"binary": str(svg_renderer), "version": version},
        "outputs": [str(stem.with_suffix("." + suffix)) for suffix in ("pdf", "svg", "png")],
    }


def _legend(output: Path) -> dict:
    """Render recovery, spectrum and source-assignment comparison keys."""
    (colors, settings) = (COLORS, plot_settings)
    groups = [
        ("Candidate support", RECOVERY_LEGEND),
        (
            "Spectral evidence",
            [
                {"label": "Measured distinguishing fragment", "color": colors["primary"], "linestyle": "-"},
                {"label": "Expected alternative position", "color": colors["ink"], "linestyle": "--"},
                {"label": "Other measured peaks", "color": colors["neutral"], "linestyle": "-"},
            ],
        ),
        (
            "Source assignment",
            [{"label": name, "color": color, "linestyle": "-"} for name, color in ATTRIBUTION_ASSIGNMENTS],
        ),
    ]
    dpi = settings.resolution["dpi"]
    with manuscript_style():
        fig = plt.figure(figsize=(1, 1), dpi=dpi)
        probes = []
        for heading, entries in groups:
            probes.append(fig.text(0, 0, heading, fontsize=settings.font_sizes["medium"], weight="bold"))
            probes.extend(fig.text(0, 0, row["label"], fontsize=settings.font_sizes["small"]) for row in entries)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        line = max(item.get_window_extent(renderer).height for item in probes) / dpi * 72
        (key_width, gap, pad) = (line, line / 2, settings.linewidths["small"])
        (widths, offset) = ([], 0)
        for _, entries in groups:
            group = probes[offset : offset + len(entries) + 1]
            widths.append(max(item.get_window_extent(renderer).width / dpi * 72 for item in group) + key_width + gap)
            offset += len(entries) + 1
        required = sum(widths) + (len(groups) - 1) * gap + 2 * pad
        width = next(
            value / 25.4 * 72 for value in sorted(set(settings.preset_sizes.values())) if value / 25.4 * 72 >= required
        )
        height = (1 + max(len(entries) for (_, entries) in groups)) * line + 2 * pad
        fig.clear()
        fig.set_size_inches(width / 72, height / 72)
        column_gap = (width - 2 * pad - sum(widths)) / (len(groups) - 1)
        positions = [pad]
        for group_width in widths[:-1]:
            positions.append(positions[-1] + group_width + column_gap)
        for x, (heading, entries) in zip(positions, groups, strict=True):
            fig.text(
                x / width, 1 - pad / height, heading, va="top", fontsize=settings.font_sizes["medium"], weight="bold"
            )
            for index, row in enumerate(entries, 1):
                y = height - pad - index * line
                fig.add_artist(
                    plt.Line2D(
                        [x / width, (x + key_width) / width],
                        [(y - line / 2) / height] * 2,
                        transform=fig.transFigure,
                        color=row["color"],
                        linestyle=row["linestyle"],
                        linewidth=settings.linewidths["large"],
                    )
                )
                fig.text(
                    (x + key_width + gap) / width,
                    y / height,
                    row["label"],
                    va="top",
                    fontsize=settings.font_sizes["small"],
                )
        return _save_panel(fig, output / "figure5_supplementary_legend")
