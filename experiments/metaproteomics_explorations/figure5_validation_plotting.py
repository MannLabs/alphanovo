"""Draw the Figure 5 supplement from technical-injection recovery, pooled clustering and source attribution.

The panels are drawn first, then placed in three rows whose boxes fit the measured ticks, labels and titles,
as the main figure is. The holdout grid, the sequence alignment and the clustering tiers are drawn in points
and redrawn at every placement.
"""

from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

from alphanovo.utils.figures import layout
from alphanovo.utils.figures.colors import BLUE, INK, ION_COLORS, LIGHT_GREY, MUTED
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.spectra import ion_label
from alphanovo.utils.figures.units import MM_PER_INCH, PT_PER_INCH, PT_PER_MM
from experiments.metaproteomics_explorations import figure5_plotting as plotting

TEXT_PT = plot_settings.font_sizes["medium"]
LW = plot_settings.linewidths
COMPACT = plot_settings.legend["compact"]
COMPATIBLE = plotting.tint(BLUE, 0.6)
NODE_ALPHA = 0.18
NODE_INDENT_PT = TEXT_PT
NODE_PAD_PT = TEXT_PT / 2
PAIRED_BAR_HEIGHT = 0.38
ALIGNMENT_LABELS = ("accepted, expanded search", "UHGP-100 member", "UHGP-90 representative")
ATTRIBUTION_ASSIGNMENTS = (("All-hit LCA", MUTED), ("Human first", BLUE))
ATTRIBUTION_GROUPS = (
    ("human", "human"),
    ("microbial", "bacteria and archaea"),
    ("plants", "plants"),
    ("fungi", "fungi"),
    ("viral", "viruses"),
    ("eukaryota", "other eukaryotes"),
    ("broad_lca", "broad UniRef LCA"),
    ("no_uniref_hit", "no UniRef hit"),
    ("incomplete_evidence", "incomplete evidence"),
)
MAPPING_STATES = (("mapped", "mapped"), ("unmapped", "unmapped"), ("incomplete_search", "incompletely searched"))
MAPPING_DEFINITIONS = {"any_reference": "UHGP90, human, cRAP or UniRef100", "uniref100": "UniRef100"}
CLUSTERING_STAGES = (
    "Appended-assigned AN+",
    "Exact full-baseline absence (eligible)",
    "Verified omission (at least one)",
    "Strongest supported subset",
    "Reference-compatible explanation",
)


def crossfit_rows(folds: dict) -> list[dict]:
    """Count the discovery and held-out injections of each fold.

    Parameters
    ----------
    folds : dict
        Discovery and held-out acquisitions per fold.

    Returns
    -------
    list of dict
        One row per fold.
    """
    return [
        {
            "fold": fold,
            "discovery_injections": len(folds[fold]["discovery"]),
            "heldout_injections": len(folds[fold]["heldout"]),
        }
        for fold in sorted(folds)
    ]


def recovery_rows(table: pd.DataFrame, folds: dict) -> list[dict]:
    """Split each fold's full-length recovery into exact and compatible-only support.

    Parameters
    ----------
    table : pandas.DataFrame
        Per-fold frozen candidates and their exact and total full-length recovery.
    folds : dict
        Folds to report, in sorted order.

    Returns
    -------
    list of dict
        Counts and percentages of all frozen candidates, ``None`` when a fold froze none.
    """
    table = table.set_index("fold")
    rows = []
    for fold in sorted(folds):
        row = table.loc[fold]
        denominator = int(row["frozen_candidate_denominator"])
        exact = int(row["exact_full_length_recovered"])
        total = int(row["full_length_recovered_at_least_once"])
        rows.append(
            {
                "fold": fold,
                "frozen_candidate_denominator": denominator,
                "exact_full_length_recovered": exact,
                "additional_compatible_only": total - exact,
                "full_length_recovered_at_least_once": total,
                "exact_percent": 100 * exact / denominator if denominator else None,
                "total_percent": 100 * total / denominator if denominator else None,
            }
        )
    return rows


def clustering_values(table: pd.DataFrame) -> dict:
    """Read the published nested clustering tiers verbatim.

    Parameters
    ----------
    table : pandas.DataFrame
        Population flow with one row per stage.

    Returns
    -------
    dict
        Peptides per tier and the selected rows; displayed percentages use the eligible tier.
    """
    rows = {row["stage"]: row for row in table.to_dict("records")}
    selected = {
        stage: {
            **rows[stage],
            "peptides": int(rows[stage]["peptides"]),
            "denominator": int(rows[stage]["denominator"]),
            "fraction": float(rows[stage]["fraction"]),
        }
        for stage in CLUSTERING_STAGES
    }
    values = dict(
        zip(
            ("appended", "eligible", "omission", "strongest", "reference_compatible"),
            (selected[stage]["peptides"] for stage in CLUSTERING_STAGES),
            strict=True,
        )
    )
    return {
        **values,
        "numeric_rows": list(selected.values()),
        "source": "data/population_flow.csv",
        "display_percentage_denominator": values["eligible"],
        "population_scope": "Separate pooled all-accession appended-assigned PSM-derived I/L-normalized peptides; not main search-yield peptide-report groups or technical holdout folds",
        "interpretation": "Connected nested descriptive evidence tiers; no formal causal decomposition or addition-specific/subset FDR",
        "reference_compatible_policy": "Separate category; not subtracted from the strongest supported subset",
    }


def attribution_rows(source_counts: pd.DataFrame, denominator: int) -> list[dict]:
    """Count each source group under all-hit LCA and human-first assignment.

    Parameters
    ----------
    source_counts : pandas.DataFrame
        Long counts with ``assignment``, ``source_group`` and ``distinct_peptides``.
        Each assignment partitions the same complete AN+ peptide population.
    denominator : int
        Number of distinct I/L-normalized peptides in the complete AN+ population.

    Returns
    -------
    list of dict
        One row per source group with a count per assignment.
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
    return [
        {
            "category": group,
            "display": display,
            **{name: int(source.loc[name, group]) for name, _ in ATTRIBUTION_ASSIGNMENTS},
        }
        for group, display in ATTRIBUTION_GROUPS
    ]


def mapping_rows(mapping_counts: pd.DataFrame, definition: str, denominator: int) -> list[dict]:
    """Count mapped, unmapped and incompletely searched peptides under one reference definition.

    Parameters
    ----------
    mapping_counts : pandas.DataFrame
        Counts with ``definition``, ``state`` and ``distinct_peptides``.
    definition : str
        ``any_reference`` or ``uniref100``.
    denominator : int
        Number of distinct I/L-normalized peptides in the complete AN+ population.

    Returns
    -------
    list of dict
        One row per mapping state.
    """
    mapping = mapping_counts.loc[mapping_counts.definition.eq(definition)].set_index("state")
    if int(mapping.distinct_peptides.sum()) != denominator:
        raise ValueError("Mapping states must partition the complete peptide population")
    return [
        {"category": state, "display": label, "Peptides": int(mapping.loc[state, "distinct_peptides"])}
        for state, label in MAPPING_STATES
    ]


def example_ion(example: dict) -> dict:
    """Select the measured distinguishing fragment shown in the example spectrum.

    Parameters
    ----------
    example : dict
        Selected example with its peaks and local distinguishing ions.

    Returns
    -------
    dict
        The lowest measured distinguishing ion by type, number and m/z.
    """
    peaks = np.asarray(example["peak_mz"])
    ions = [ion for form in example["local_distinguishing_ions"] for ion in form["ions"] if ion["observed_mz"] in peaks]
    return min(ions, key=lambda item: (item["ion_type"], item["ion_number"], item["observed_mz"]))


def _draw_recovery(ax: Axes, rows: list[dict]) -> plt.Artist:
    """Stack exact and compatible-only full-length recovery per held-out fold and key them above the bars."""
    positions = np.arange(len(rows))[::-1]
    for y, row in zip(positions, rows, strict=True):
        exact, total = row["exact_percent"], row["total_percent"]
        ax.barh(y, exact or 0.0, height=plotting.BAR_HEIGHT, color=BLUE)
        ax.barh(y, (total or 0.0) - (exact or 0.0), left=exact or 0.0, height=plotting.BAR_HEIGHT, color=COMPATIBLE)
        ax.text(
            (exact or 0.0) / 2,
            y,
            "n/a" if exact is None else f"{exact:.1f}%",
            ha="center",
            va="center",
            color="white",
        )
        ax.annotate(
            "n/a" if total is None else f"{total:.1f}%",
            (total or 0.0, y),
            xytext=(layout.BAR_LABEL_PAD_PT, 0),
            textcoords="offset points",
            va="center",
        )
    ax.set_yticks(positions, [row["fold"] for row in rows])
    ax.set(
        xlim=(0, 100),
        xticks=[0, 50, 100],
        xlabel="% of candidates fixed before the held-out search",
        ylabel="held-out fold",
    )
    ax.set_title("full-length candidate recovery")
    handles = [
        Patch(facecolor=BLUE, label="exact full-length recovery"),
        Patch(facecolor=COMPATIBLE, label="additional compatible-only support"),
    ]
    return ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, 1), ncols=len(handles), **COMPACT)


def _alignment_grid() -> tuple[float, float]:
    """Width of the label column and pitch of one residue in the sequence alignment, in points."""
    start = max(layout.text_width(label, TEXT_PT) for label in ALIGNMENT_LABELS) + TEXT_PT
    return start, 1.2 * layout.text_width("W", TEXT_PT)


def _draw_alignment(ax: Axes, width: float, height: float, spellings: tuple[str, str, str]) -> None:
    """Align the accepted peptide with its UHGP-100 member and UHGP-90 representative, in points with y down."""
    ax.clear()
    ax.set_axis_off()
    ax.set(xlim=(0, width), ylim=(height, 0))
    start, cell = _alignment_grid()
    _, member, representative = spellings
    left = (width - start - len(member) * cell) / 2
    pitch = height / len(ALIGNMENT_LABELS)
    for row, (label, sequence) in enumerate(zip(ALIGNMENT_LABELS, spellings, strict=True)):
        y = (row + 0.5) * pitch
        ax.text(left, y, label, va="center")
        for column, residue in enumerate(sequence):
            differs = member[column] != representative[column]
            ax.text(
                left + start + (column + 0.5) * cell,
                y,
                residue,
                ha="center",
                va="center",
                color=BLUE if differs else INK,
                weight="bold" if differs else "normal",
            )
    ax.set_title("example alignment")


def _draw_spectrum(ax: Axes, example: dict, ion: dict) -> None:
    """Draw the measured spectrum and label the distinguishing fragment and the alternative's position below zero."""
    peaks, intensity = np.asarray(example["peak_mz"]), np.asarray(example["peak_intensity"])
    if not len(peaks) or intensity.max() <= 0:
        raise ValueError("Fresh example lacks measured nonzero spectrum peaks")
    intensity = intensity / intensity.max() * 100
    series, charge = ion["ion_type"].split("_z")
    color = ION_COLORS[series]
    observed, alternative = ion["observed_mz"], ion["reference_nearest_mz"]
    ax.vlines(peaks, 0, intensity, color=MUTED, linewidth=LW["small"])
    ax.vlines(observed, 0, float(intensity[peaks == observed].max()), color=color, linewidth=LW["large"])
    ax.vlines(alternative, -100, 0, color=INK, linestyles="dashed", linewidth=LW["medium"])
    pad = layout.BAR_LABEL_PAD_PT
    ax.annotate(
        f"{ion_label(series, int(ion['ion_number']), int(charge))} observed\n{observed:.4f}",
        (observed, 0),
        xytext=(-pad, -pad),
        textcoords="offset points",
        ha="right",
        va="top",
        color=color,
    )
    ax.annotate(
        f"hypothetical expected\n{alternative:.4f}",
        (alternative, 0),
        xytext=(pad, -pad),
        textcoords="offset points",
        ha="left",
        va="top",
    )
    ax.set(xlim=(min(0, peaks.min()), peaks.max() * 1.015), yticks=[0, 100])
    ax.set(xlabel="m/z", ylabel="relative intensity (%)")
    ax.spines["left"].set_bounds(0, 100)
    ax.set_title("example spectrum")


def _fit_spectrum(ax: Axes) -> None:
    """Run the intensity axis from the room its position labels take below zero to the tallest peak."""
    renderer = ax.figure.canvas.get_renderer()
    scale = PT_PER_INCH / ax.figure.dpi
    room = max(text.get_window_extent(renderer).height for text in ax.texts) * scale + 2 * layout.BAR_LABEL_PAD_PT
    ax.set_ylim(-100 * room / (ax.bbox.height * scale - room), 100)


def _clustering_lines(values: dict) -> tuple[str, ...]:
    """Label the eligible, omitted and supported tiers with their peptides and shares of the eligible tier."""
    eligible = values["eligible"]
    return (
        f"{eligible:,} eligible peptides",
        f"{values['omission']:,} verified omissions ({100 * values['omission'] / eligible:.1f}% of {eligible:,})",
        f"{values['strongest']:,} additionally supported ({100 * values['strongest'] / eligible:.1f}% of {eligible:,})",
    )


def _example_width(member: str, lines: tuple[str, ...], titles: tuple[str, ...]) -> float:
    """Narrowest column holding the alignment, the clustering tiers and both titles clear of the letters, in points."""
    start, cell = _alignment_grid()
    letter = layout.text_width("c", plot_settings.panel_label["size"]) + layout.LEGEND_GAP_PT
    return max(
        start + len(member) * cell,
        *(
            LW["small"] + index * NODE_INDENT_PT + 2 * NODE_PAD_PT + layout.text_width(line, TEXT_PT)
            for index, line in enumerate(lines)
        ),
        *(layout.text_width(title, TEXT_PT) + 2 * letter for title in titles),
    )


def _draw_clustering(ax: Axes, width: float, height: float, lines: tuple[str, ...]) -> None:
    """Draw the eligible, omitted and supported tiers as nested boxes, in points with y down."""
    ax.clear()
    ax.set_axis_off()
    ax.set(xlim=(0, width), ylim=(height, 0))
    pad = NODE_PAD_PT
    border = LW["small"] / 2
    renderer = ax.figure.canvas.get_renderer()
    probe = ax.text(0, 0, lines[0])
    node_height = probe.get_window_extent(renderer).height * PT_PER_INCH / ax.figure.dpi + 2 * pad
    probe.remove()
    arrow_gap = (height - 2 * border - len(lines) * node_height) / (len(lines) - 1)
    top = border
    for index, text in enumerate(lines):
        left = border + index * NODE_INDENT_PT
        ax.add_patch(
            Rectangle(
                (left, top),
                width - border - left,
                node_height,
                facecolor=LIGHT_GREY if index == 0 else (*to_rgb(BLUE), NODE_ALPHA),
                edgecolor=INK,
                linewidth=LW["small"],
                clip_on=False,
            )
        )
        ax.text(left + pad, top + node_height / 2, text, va="center")
        bottom = top + node_height
        if index < len(lines) - 1:
            centre = left + (width - left) / 2
            ax.add_patch(
                FancyArrowPatch(
                    (centre, bottom),
                    (centre, bottom + arrow_gap),
                    arrowstyle="-|>",
                    mutation_scale=TEXT_PT,
                    shrinkA=0,
                    shrinkB=0,
                    linewidth=LW["medium"],
                    color=BLUE,
                    clip_on=False,
                )
            )
        top = bottom + arrow_gap
    ax.set_title("clustering evidence")


def _share(count: int, denominator: int) -> str:
    percent = 100 * count / denominator
    return f"{percent:.1f}%" if percent == 0 or percent >= 0.1 else f"{percent:.2g}%"


def _draw_census(ax: Axes, rows: list[dict], series: tuple[tuple[str, str], ...], denominator: int, title: str) -> None:
    """Bar each category's distinct peptides per series, labelled with counts and shares of the population."""
    positions = np.arange(len(rows))[::-1]
    height = plotting.BAR_HEIGHT if len(series) == 1 else PAIRED_BAR_HEIGHT
    for index, (name, color) in enumerate(series):
        offset = ((len(series) - 1) / 2 - index) * height * 1.1
        values = [row[name] for row in rows]
        bars = ax.barh(positions + offset, values, height=height, color=color)
        labels = [f"{value:,} ({_share(value, denominator)})" for value in values]
        ax.bar_label(bars, labels=labels, padding=layout.BAR_LABEL_PAD_PT)
    ax.set_yticks(positions, [row["display"] for row in rows])
    ax.set(ylim=(-0.5, len(rows) - 0.5), xlabel=f"distinct peptides, expanded search (% of {denominator:,})")
    ax.xaxis.set_major_locator(MaxNLocator(3, integer=True))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_title(title)


def _attribution_key(ax: Axes) -> plt.Artist:
    handles = [Patch(facecolor=color, label=name[0].lower() + name[1:]) for name, color in ATTRIBUTION_ASSIGNMENTS]
    return ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, 1), ncols=len(handles), **COMPACT)


def _layout(
    fig: plt.Figure, axes: dict[str, Axes], settings: dict, keys: dict, rows: dict
) -> tuple[dict[str, tuple[float, float, float, float]], dict[str, float]]:
    """Boxes of every axes and the left edge of each panel letter, in page points.

    Below the first row, the example panels c to e fill the column under a and the census panels f and g
    the column under b.
    """
    page_w, page_h = layout.page_size_pt(fig)
    dec = {name: layout.decorations_pt(ax) for name, ax in axes.items()}
    left_dec, top_dec, right_dec, bottom_dec = ({name: values[i] for name, values in dec.items()} for i in range(4))
    lead = layout.letter_lead(fig)
    gap, widths = settings["column_gap_pt"], settings["widths"]

    def most(values: dict, names: str) -> float:
        return max(values[name] for name in names.split())

    def cell(names: str, weight: float) -> tuple[float, float, None, float]:
        return most(left_dec, names), most(right_dec, names), None, weight

    boxes: dict[str, tuple[float, float, float, float]] = {}
    letters: dict[str, float] = {}
    top1 = lead + most(top_dec, "crossfit recovery")
    row1 = layout.columns(page_w, gap, [cell("crossfit", widths["crossfit"]), cell("recovery", widths["recovery"])])
    for letter, name, (ink, left, width) in zip("ab", ("crossfit", "recovery"), row1, strict=True):
        letters[letter] = ink
        boxes[name] = (left, top1, width, settings["row1_pt"])
    ink1 = top1 + settings["row1_pt"] + most(bottom_dec, "crossfit recovery")

    top2 = ink1 + layout.ROW_GAP_PT + lead + most(top_dec, "alignment attribution")
    split = letters["b"]
    example_cell = split - gap
    letters.update(c=0.0, d=0.0, e=0.0, f=split, g=split)
    boxes["alignment"] = (0.0, top2, example_cell, settings["alignment_pt"])
    spectrum_top = top2 + settings["alignment_pt"] + layout.ROW_GAP_PT + lead + top_dec["spectrum"]
    clustering_top = page_h - settings["clustering_pt"]
    spectrum_bottom = clustering_top - top_dec["clustering"] - lead - layout.ROW_GAP_PT - bottom_dec["spectrum"]
    spectrum_width = example_cell - left_dec["spectrum"] - right_dec["spectrum"]
    boxes["spectrum"] = (left_dec["spectrum"], spectrum_top, spectrum_width, spectrum_bottom - spectrum_top)
    boxes["clustering"] = (0.0, clustering_top, example_cell, settings["clustering_pt"])

    census_left = split + most(left_dec, "attribution mapping")
    spine_cap = axes["attribution"].spines["bottom"].get_linewidth() / 2
    census_width = page_w - census_left - max(most(right_dec, "attribution mapping"), spine_cap)
    reserved = keys["attribution"].get_window_extent().height * PT_PER_INCH / fig.dpi + layout.LEGEND_GAP_PT
    between = bottom_dec["attribution"] + layout.ROW_GAP_PT + lead + top_dec["mapping"]
    pitch = (page_h - bottom_dec["mapping"] - top2 - reserved - between) / (rows["attribution"] + rows["mapping"])
    attribution_height = reserved + pitch * rows["attribution"]
    boxes["attribution"] = (census_left, top2, census_width, attribution_height)
    boxes["mapping"] = (census_left, top2 + attribution_height + between, census_width, pitch * rows["mapping"])
    if min(pitch, spectrum_bottom - spectrum_top, census_width) <= 0:
        raise ValueError(f"The Figure 5 supplement does not fit its page: row pitch {pitch:.1f} pt")
    return boxes, letters


def render(  # noqa: PLR0913
    output: Path,
    recovery: list[dict],
    example: dict,
    alignment: dict,
    clustering: dict,
    attribution: list[dict],
    mapping: list[dict],
    denominator: int,
    settings: dict,
) -> dict:
    """Draw every supplementary panel, fit the rows to the measured decorations and save the lettered figure.

    Parameters
    ----------
    output : Path
        Directory receiving ``figure5_supplementary.pdf`` and its 300 dpi PNG preview.
    recovery : list of dict
        Rows from :func:`recovery_rows`.
    example : dict
        Selected pooled example with its measured peaks and distinguishing ions.
    alignment : dict
        Accepted, member and representative spellings of the selected locus.
    clustering : dict
        Tiers from :func:`clustering_values`.
    attribution, mapping : list of dict
        Rows from :func:`attribution_rows` and :func:`mapping_rows`.
    denominator : int
        Distinct I/L-normalized AN+ peptides, the population of both census panels.
    settings : dict
        Page size, gaps, row heights, cell widths and letter rows.

    Returns
    -------
    dict
        Page size in millimetres and the written files.
    """
    fig = plt.figure(figsize=np.array(settings["size_mm"]) / MM_PER_INCH, dpi=plot_settings.export["dpi"])
    page_w, page_h = layout.page_size_pt(fig)
    names = ("crossfit", "recovery", "alignment", "spectrum", "clustering", "attribution", "mapping")
    axes = {name: fig.add_axes(layout.page_rect(fig, 0, 0, page_w / 2, page_h / 2)) for name in names}
    keys = {"recovery": _draw_recovery(axes["recovery"], recovery)}
    _draw_spectrum(axes["spectrum"], example, example_ion(example))
    census = (
        ("attribution", attribution, ATTRIBUTION_ASSIGNMENTS, "taxonomic source attribution"),
        ("mapping", mapping, (("Peptides", BLUE),), "mapping coverage"),
    )
    for name, rows, series, title in census:
        _draw_census(axes[name], rows, series, denominator, title)
    keys["attribution"] = _attribution_key(axes["attribution"])
    counts = {"attribution": len(attribution), "mapping": len(mapping)}
    lines = _clustering_lines(clustering)
    spellings = (alignment["accepted_sequence"], alignment["member_sequence"], alignment["representative_sequence"])

    def draw_schematics(boxes: dict[str, tuple[float, float, float, float]]) -> None:
        plotting.draw_fold_grid(axes["crossfit"], *boxes["crossfit"][2:], "three-fold technical holdout")
        _draw_alignment(axes["alignment"], *boxes["alignment"][2:], spellings)
        _draw_clustering(axes["clustering"], *boxes["clustering"][2:], lines)

    draw_schematics(dict.fromkeys(names, (0.0, 0.0, page_w / 2, page_h / 2)))
    titles = tuple(axes[name].get_title() for name in ("alignment", "clustering"))
    example_width = _example_width(alignment["member_sequence"], lines, titles)

    def place() -> list[float]:
        boxes, _ = _layout(fig, axes, settings, keys, counts)
        for name, ax in axes.items():
            ax.set_position(layout.page_rect(fig, *boxes[name]))
        draw_schematics(boxes)
        _fit_spectrum(axes["spectrum"])
        plotting.reserve_key(axes["recovery"], keys["recovery"], len(recovery))
        plotting.reserve_key(axes["attribution"], keys["attribution"], len(attribution))
        for name in ("attribution", "mapping"):
            layout.fit_bar_labels(axes[name])
        return [value for box in boxes.values() for value in box]

    layout.settle_layout(fig, place)
    boxes, letters = _layout(fig, axes, settings, keys, counts)
    if example_width > boxes["alignment"][2]:
        raise ValueError(f"The Figure 5 supplement example column needs {example_width:.1f} pt")
    for row, reference in settings["letter_rows"]:
        baseline = layout.title_baseline_pt(axes[reference])
        for letter in row:
            layout.panel_letter(fig, letters[letter], baseline, letter)
    layout.save_artwork(fig, output / "figure5_supplementary.pdf")
    plt.close(fig)
    return {
        "size_mm": [page_w / PT_PER_MM, page_h / PT_PER_MM],
        "outputs": [str(output / "figure5_supplementary.pdf"), str(output / "figure5_supplementary.png")],
    }


def alignment_record(example: dict, pair: SimpleNamespace, locus: SimpleNamespace) -> dict:
    """Cut the selected locus from the member and representative alignment and check it carries the example.

    Parameters
    ----------
    example : dict
        Selected example with its normalized and accepted sequences.
    pair : SimpleNamespace
        Member and representative alignment of the selected pair.
    locus : SimpleNamespace
        Alignment coordinates and verification flags of the selected locus.

    Returns
    -------
    dict
        Identifiers, coordinates and the three aligned spellings.
    """
    start, end = int(locus.alignment_start0), int(locus.alignment_end0)
    member, representative = pair.member_alignment[start:end], pair.representative_alignment[start:end]
    if not locus.interpretable or not locus.verified_omission or member.replace("L", "I") != example["norm"]:
        raise ValueError("Example does not carry the selected verified I/L-equivalent locus")
    return {
        "pair_id": example["pair_id"],
        "locus_id": example["locus_id"],
        "alignment_start0": start,
        "alignment_end0": end,
        "member_sequence": member,
        "representative_sequence": representative,
        "accepted_sequence": example["source_sequence"],
        "sources": ["data/selected_alignment.json", "data/frozen_examples.json"],
    }
