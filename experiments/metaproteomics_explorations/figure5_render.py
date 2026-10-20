"""Render Figure 5 and its consolidated supplement from completed scientific tables."""

import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from loguru import logger
from PIL import Image

from alphanovo.utils.entrapment import REPORTED_PSM_ACCEPTANCE
from experiments.metaproteomics_explorations import figure5_plotting as plotting
from experiments.metaproteomics_explorations import figure5_validation_plotting as validation
from experiments.metaproteomics_explorations import file_relations
from experiments.metaproteomics_explorations import package_mapping_figures as figure_data
from experiments.metaproteomics_explorations.figure5_composition import genus_psm_braycurtis
from experiments.metaproteomics_explorations.manuscript import manuscript_style

DEFAULT_LAYOUT = Path(__file__).with_name("figure5_layout.json")
app = typer.Typer(add_completion=False)
MAIN_ORDER = ("assignment", "heldout", "workflow", "composition", "resolution", "foods", "taxonomy")
QUALIFICATION = (
    "Candidates are screened using discovery injections only. "
    "Absence and non-recovery require completed evidence; incomplete or invalid assessments remain explicit. "
    "The all-twelve discovery condition includes evaluation injections; technical injections are not biological replicates."
)


@dataclass(frozen=True)
class RenderInputs:
    """Locations of prepared scientific tables and the publication layout.

    Attributes
    ----------
    results_root, taxonomy_root, reinjection_root, clustering_root : Path
        Completed aggregate, taxonomy, crossfit and pooled validation tables.
    example_data : Path
        Selected example JSON with ``example``, ``pairs`` and ``loci`` fields.
    svg_renderer : Path
        Installed rsvg-convert executable used for editable supplementary PDF export.
    cohort : Path
        Explicit acquisition sample/group CSV, including runs without accepted peptides.
    layout : Path
        Static geometry and named-food display choices, without scientific counts.
    food_catalogue : Path | None
        Explicit food count table; otherwise the taxonomy stage's food_counts.csv.
    qualification : str
        Scientific scope and completion qualifications supplied by the analysis.
    """

    results_root: Path
    taxonomy_root: Path
    reinjection_root: Path
    clustering_root: Path
    example_data: Path
    svg_renderer: Path
    cohort: Path
    layout: Path = DEFAULT_LAYOUT
    food_catalogue: Path | None = None
    qualification: str = QUALIFICATION


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _json_value(value: np.ndarray | np.generic) -> list | float | int | bool:
    return value.tolist() if isinstance(value, np.ndarray) else value.item()


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".figure5-record-", dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=_json_value) + "\n")
        file_relations._publish(temporary, path, exclusive=True)


def _report_receipt(value: dict) -> None:
    if (
        value["schema"] != "figure5_intact_results/v1"
        or value["status"] != "complete"
        or value["scope"] not in {"all", "pooled"}
    ):
        raise ValueError("Rendering requires completed Figure 5 scientific reporting")
    policy = value["policy"]
    fields = ("reported_psm_probability_minimum", "probability_comparator", "probability_field")
    if any(policy.get(key) != REPORTED_PSM_ACCEPTANCE[key] for key in fields):
        raise ValueError("Rendering requires the inclusive reported PSM probability policy")


def _scientific_inputs(inputs: RenderInputs, tables: dict, endpoints: dict) -> tuple[dict, dict, dict]:
    report_path, taxonomy_path = inputs.results_root / "COMPLETE.json", inputs.taxonomy_root / "COMPLETE.json"
    report, taxonomy = _read(report_path), _read(taxonomy_path)
    _report_receipt(report)
    if report["scope"] != "all":
        raise ValueError("Combined Figure 5 artwork requires the complete pooled and reinjection aggregate")
    if (
        taxonomy["schema"] != "figure5_intact_taxonomy/v1"
        or taxonomy["status"] != "complete"
        or taxonomy["complete"] is not True
        or taxonomy["execution_complete"] is not True
        or taxonomy["acceptance"] != REPORTED_PSM_ACCEPTANCE
    ):
        raise ValueError("Rendering requires completed probability-filtered taxonomy")
    prepared = report["inputs"]["prepared"]
    preparation = _read(Path(prepared))
    if preparation["status"] != "complete":
        raise ValueError("Rendering requires completed search preparation")
    paths = {
        "report_complete": str(report_path),
        "taxonomy_complete": str(taxonomy_path),
        "prepared": prepared,
        **{label: str(path) for label, path in (tables | endpoints).items()},
    }
    return paths, report, preparation


def _validation_inputs(inputs: RenderInputs) -> tuple[dict, dict, dict, dict]:
    reinjection_path = inputs.reinjection_root / "results/report/COMPLETE.json"
    clustering_path = inputs.clustering_root / "summary/COMPLETE.json"
    reinjection, clustering = _read(reinjection_path), _read(clustering_path)
    if reinjection["status"] != "complete" or clustering["complete"] is not True:
        raise ValueError("Validation requires completed scientific reports")
    for report in (reinjection, clustering):
        if report["acceptance"] != REPORTED_PSM_ACCEPTANCE:
            raise ValueError("Validation requires the reported PSM probability acceptance policy")
        if type(report["scientific_coverage_complete"]) is not bool:
            raise ValueError("Validation requires explicit scientific coverage")
    paths = {
        "reinjection_complete": str(reinjection_path),
        "clustering_complete": str(clustering_path),
        "preflight": reinjection["preflight"],
        "per_fold": str(inputs.reinjection_root / "results/report/per_fold.csv"),
        "population_flow": str(inputs.clustering_root / "summary/population_flow.csv"),
        "example_data": str(inputs.example_data),
    }
    preflight = _read(Path(paths["preflight"]))
    if preflight["status"] != "complete" or preflight["settings"]["acceptance"] != REPORTED_PSM_ACCEPTANCE:
        raise ValueError("Validation preflight uses another acceptance policy or is incomplete")
    return paths, reinjection, clustering, preflight


def _main_layout(drawers: dict, output: Path, layout: dict) -> dict:
    panels = {}
    for name in MAIN_ORDER:
        width, height = layout["panels_mm"][name]
        fig = plotting._figure(width, height)
        drawers[name](fig, (0, 0, width, height))
        panels[name] = plotting._save(fig, output / "panels" / f"fig5_{name}")
        plt.close(fig)
    width, height = layout["dimensions_mm"]
    fig = plotting._figure(width, height)
    fig.set_label("canonical-assembly")
    for x, y, title in layout["titles_mm"].values():
        fig.text(x / width, 1 - y / height, title, va="baseline", fontsize=plotting.PT, color=plotting.INK)
    for name in MAIN_ORDER:
        drawers[name](fig, tuple(layout["placements_mm"][name]))
    lettering = plotting._letter_layer(fig, layout["letters_mm"], output / "assembly/fig5_letters")
    composite = plotting._save(fig, output / "fig5")
    plt.close(fig)
    plotting._group_letters(output / "fig5.svg")
    return {"panels": panels, "composite": composite, "lettering": lettering, "placements_mm": layout["placements_mm"]}


def render_main(inputs: RenderInputs, output: Path) -> dict:
    """Render the main panels, standalone legend and editable letter layer.

    Parameters
    ----------
    inputs : RenderInputs
        Prepared filtered scientific tables and static layout.
    output : Path
        Destination for this family.

    Returns
    -------
    dict
        Numeric endpoints, denominators and native artwork geometry.
    """
    lca_path = inputs.taxonomy_root / "data/fig5_peptide_lca.parquet"
    food_path = (
        inputs.food_catalogue if inputs.food_catalogue is not None else inputs.taxonomy_root / "data/food_counts.csv"
    )
    endpoint_paths = {
        "pooled_endpoints": inputs.results_root / "pooled_endpoints.json",
        "reinjection_yields": inputs.results_root / "reinjection_yields.json",
    }
    observations = inputs.results_root / "pooled_observations.parquet"
    paths, reporting, prepared = _scientific_inputs(
        inputs,
        {"peptide_lca": lca_path, "food_counts": food_path},
        endpoint_paths | {"pooled_observations": observations},
    )
    paths["layout"] = str(inputs.layout)
    paths["cohort"] = str(inputs.cohort)
    endpoints, yields = (_read(path) for path in endpoint_paths.values())
    if endpoints["policy"] != reporting["policy"] or yields["policy"] != reporting["policy"]:
        raise ValueError("Plotted endpoints use another acceptance policy")
    _validate_endpoints(endpoints, yields)
    layout = _read(inputs.layout)
    lca = pd.read_parquet(lca_path)
    micro = plotting._complete_uniref_hits(lca)
    foods = _food_display(pd.read_csv(food_path), layout)
    rank = plotting._rank_assignment_rows(plotting._taxonomy_specificity_summary(micro))
    rank_rows = [
        {"display": row.display, "count": int(row.resolved), "color": plotting.BLUE} for row in rank.itertuples()
    ]
    cohort = pd.read_csv(inputs.cohort, usecols=["sample", "group"])
    searches = [search for search in prepared["searches"] if search["name"] == "pooled_augmented"]
    if len(searches) != 1 or set(cohort["sample"]) != set(searches[0]["run_stems"]):
        raise ValueError("Workflow cohort differs from the prepared pooled acquisition population")
    counts = plotting._run_counts(cohort)
    pairs, coverage = genus_psm_braycurtis(observations, lca, cohort)
    if int(coverage["accepted_psms"].sum()) != endpoints["psm"]["AN+"]["total"]:
        raise ValueError("Genus composition does not cover every accepted AN+ PSM")
    if pairs.groupby("group").size().to_dict() != {group: math.comb(size, 2) for group, size in counts.items()}:
        raise ValueError("Workflow pairs do not exhaust declared run groups")
    drawers = {
        "workflow": lambda fig, panel: plotting._workflow(fig, panel, counts),
        "heldout": lambda fig, panel: plotting._heldout(fig, panel, yields),
        "assignment": lambda fig, panel: plotting._assignment(fig, panel, endpoints),
        "resolution": lambda fig, panel: plotting._percentages(
            fig, panel, rank_rows, "Taxonomic resolution", len(micro)
        ),
        "composition": lambda fig, panel: plotting._composition(
            fig, panel, pairs, coverage["genus_assigned_psm_fraction"]
        ),
        "foods": lambda fig, panel: plotting._foods(fig, panel, foods),
        "taxonomy": lambda fig, panel: plotting._taxonomy(fig, panel, micro),
    }
    output.mkdir(parents=True)
    with manuscript_style():
        artwork = _main_layout(drawers, output, layout["main"])
        artwork["legend"] = plotting._legend(micro, output, inputs.svg_renderer)
    pairs.to_csv(output / "genus_braycurtis_pairs.csv", index=False, float_format="%.17g")
    coverage.to_csv(output / "genus_psm_coverage.csv", index=False, float_format="%.17g")
    (output / "MAIN_CAPTION.md").write_text(_main_caption(endpoints, yields, lca, coverage, inputs.qualification))
    with Image.open(output / "fig5.png") as image:
        image.resize((round(image.width * 2 / 3), round(image.height * 2 / 3)), Image.Resampling.LANCZOS).save(
            output / "fig5_preview.png", dpi=(200, 200)
        )
    record = {
        "status": "complete",
        "acceptance": REPORTED_PSM_ACCEPTANCE,
        "endpoints": endpoints,
        "reinjection_yields": yields,
        "food_display": foods,
        "food_display_limit": plotting.FOOD_DISPLAY_LIMIT,
        "taxonomy_denominator": len(micro),
        "run_counts": counts,
        "pair_counts": pairs.groupby("group").size().to_dict(),
        "composition_pairs": str(output / "genus_braycurtis_pairs.csv"),
        "composition_coverage": str(output / "genus_psm_coverage.csv"),
        "composition": {
            "metric": "braycurtis",
            "features": "complete-hit named-genus PSM counts",
            "normalization": "within each acquisition's genus-assigned PSMs",
            "coverage_minimum": float(coverage["genus_assigned_psm_fraction"].min()),
            "coverage_median": float(coverage["genus_assigned_psm_fraction"].median()),
            "coverage_maximum": float(coverage["genus_assigned_psm_fraction"].max()),
            "within_group_medians": pairs.groupby("group")["braycurtis"].median().to_dict(),
        },
        "inputs": paths,
        "artwork": artwork,
    }
    _write(output / "MAIN_ARTWORK.json", record)
    return record


def render_validation(inputs: RenderInputs, output: Path) -> dict:
    """Draw the consolidated supplement from complete validation and mapping evidence.

    Parameters
    ----------
    inputs : RenderInputs
        Per-fold recovery, pooled flow and selected measured example.
    output : Path
        Destination for the validation family.

    Returns
    -------
    dict
        Selected example, numeric panel rows and unscaled assembly geometry.
    """
    paths, reinjection, clustering, preflight = _validation_inputs(inputs)
    lca_path = inputs.taxonomy_root / "data/fig5_peptide_lca.parquet"
    taxonomy_paths, _, _ = _scientific_inputs(inputs, {"peptide_lca": lca_path}, {})
    paths.update(taxonomy_paths)
    lca = pd.read_parquet(lca_path)
    source_counts = figure_data.supplementary_source_counts(lca)
    mapping_counts = figure_data.supplementary_mapping_summary(lca)
    output.mkdir(parents=True)
    artwork = output / "artwork"
    folds = preflight["folds"]
    recovery = pd.read_csv(inputs.reinjection_root / "results/report/per_fold.csv")
    flow = pd.read_csv(inputs.clustering_root / "summary/population_flow.csv")
    data = output / "data"
    data.mkdir()
    shutil.copyfile(inputs.reinjection_root / "results/report/per_fold.csv", data / "per_fold.csv")
    shutil.copyfile(inputs.clustering_root / "summary/population_flow.csv", data / "population_flow.csv")
    shutil.copyfile(inputs.example_data, data / "example_data.json")
    selected = _read(inputs.example_data)
    example, pair, locus = (
        selected["example"],
        SimpleNamespace(**selected["pairs"]),
        SimpleNamespace(**selected["loci"]),
    )
    qualifier = (
        "All validation assessment owners completed."
        if reinjection["scientific_coverage_complete"] and clustering["scientific_coverage_complete"]
        else "Invalid/incomplete assessment owners remain explicit; exhaustive non-recovery is not certified for those owners."
    )
    panels = validation._draw_holdout(artwork / "panels", recovery, folds)
    panels.update(validation._draw_clustering(artwork / "panels", flow))
    with manuscript_style():
        panels["example_alignment"] = validation._alignment(artwork / "panels", example, pair, locus)
    panels["example_spectrum"] = validation._spectrum(example, artwork / "panels", validation.COLORS)
    source_counts.to_csv(data / "source_assignments.csv", index=False)
    mapping_counts.to_csv(data / "mapping_coverage.csv", index=False)
    panels.update(
        validation._draw_attribution(
            artwork / "panels",
            source_counts,
            mapping_counts,
            denominator=len(lca),
            mapping_definition="any_reference",
        )
    )
    legend = validation._legend(artwork)
    composite = validation._assemble(panels, artwork, inputs.svg_renderer, legend)
    (artwork / "CAPTION.md").write_text(
        _validation_caption(panels, example, qualifier, inputs.qualification, mapping_counts)
    )
    record = {
        "status": "complete",
        "acceptance": REPORTED_PSM_ACCEPTANCE,
        "inputs": paths,
        "panels": panels,
        "composite": composite,
        "legend": legend,
        "selected_example": {
            key: example[key] for key in ("norm", "observation_id", "pair_id", "locus_id", "global_status")
        },
    }
    _write(output / "COMPLETE.json", record)
    return record


@app.command()
def render(  # noqa: PLR0913 -- explicit scientific table families and export destination
    results_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    taxonomy_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    reinjection_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    clustering_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    example_data: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    cohort: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output: Annotated[Path, typer.Option()],
    svg_renderer: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    layout: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path(__file__).with_name(
        "figure5_layout.json"
    ),
    food_catalogue: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
    family: Annotated[str, typer.Option()] = "all",
) -> None:
    """Render prepared scientific tables into a new completed artwork directory.

    Parameters
    ----------
    results_root, taxonomy_root, reinjection_root, clustering_root : Path
        Completed scientific tables from the raw-input analysis pipeline.
    example_data, cohort, layout, food_catalogue : Path
        Selected measured evidence, static geometry and optional food count table.
    output : Path
        New destination containing successful completion markers for each family.
    svg_renderer : Path
        Installed rsvg-convert executable.
    family : str
        ``main``, ``supplement`` or ``all``.
    """
    if output.exists():
        raise FileExistsError(output)
    functions = {"main": render_main, "supplement": render_validation}
    if family != "all" and family not in functions:
        raise ValueError(f"Unknown figure family: {family}")
    inputs = RenderInputs(
        results_root,
        taxonomy_root,
        reinjection_root,
        clustering_root,
        example_data,
        svg_renderer,
        cohort,
        layout,
        food_catalogue,
    )
    output.mkdir(parents=True)
    records = {name: function(inputs, output / name) for name, function in functions.items() if family in {"all", name}}
    _write(output / "COMPLETE.json", {"status": "complete", "families": records})
    logger.info("Wrote completed Figure 5 artwork to {}", output)


def _validate_endpoints(endpoints: dict, yields: dict) -> None:
    """Validate source partitions and ratio denominators before drawing.

    Parameters
    ----------
    endpoints : dict
        Qualifying pooled PSM and supported peptide-report group counts.
    yields : dict
        Matched reinjection AN-only group yields for A, B and C.
    """
    for label in ("AN\u2212", "AN+"):
        (psm, groups) = (endpoints["psm"][label], endpoints["ambiguity_groups"][label])
        for row in (psm, groups):
            if any(type(value) is not int or value < 0 for value in row.values()):
                raise ValueError("Endpoint counts must be nonnegative integers")
        if sum(psm[key] for key in ("reference", "appended", "unresolved")) != psm["total"]:
            raise ValueError("PSM source partition does not reconcile")
        known = sum(groups[key] for key in ("reference_only", "appended_only", "shared_source"))
        if not 0 <= groups["total"] - known <= groups["unresolved"]:
            raise ValueError("Peptide-report group sources do not reconcile with the unresolved audit")
        if groups["any_appended"] != groups["appended_only"] + groups["shared_source"]:
            raise ValueError("Any-appended count does not reconcile")
    _validate_yields(yields)


def _validate_yields(yields: dict) -> None:
    rows = yields["per_fold"]
    if len(rows) != 3 or {row["fold"] for row in rows} != {"A", "B", "C"}:
        raise ValueError("Require exactly the three matched reinjection folds")
    for row in rows:
        (numerator, denominator) = (row["heldout_an_only_groups"], row["all12_an_only_groups"])
        if numerator < 0 or denominator < 0:
            raise ValueError("Negative group yield")
        if denominator == 0:
            if row["yield_percent"] is not None:
                raise ValueError("Zero denominator must have explicitly undefined yield")
        elif row["yield_percent"] is None or not math.isclose(row["yield_percent"], 100 * numerator / denominator):
            raise ValueError("Yield percentage does not match its denominator")


def _food_display(rows: pd.DataFrame, canonical: dict) -> list[dict]:
    """Count appended peptides for the reviewed named food species.

    Parameters
    ----------
    rows : pandas.DataFrame
        Fresh counts for the unchanged FoodOn-associated species catalogue.
    canonical : dict
        Bound current artwork defining the named displayed taxa.

    Returns
    -------
    list of dict
        Reviewed named species with explicit member identities.
    """
    if rows.species_taxid.duplicated().any() or rows.appended_peptides.lt(0).any():
        raise ValueError("Food counts repeat species or contain negative values")
    groups = canonical["food_named"]
    display = []
    for group in canonical["food_group_order"]:
        definition = groups[group]
        current = rows.loc[rows.food_group.eq(group)].set_index("species_taxid")
        named = [row for row in definition["display_rows"] if row["represented_species"] == 1]
        named_ids = {int(row["member_taxids"][0]) for row in named}
        if named_ids - set(current.index):
            raise ValueError("Frozen named food taxa are missing from the new catalogue")
        for row in named:
            taxid = int(row["member_taxids"][0])
            display.append(
                {
                    "food_group": group,
                    "food_name": row["food_name"],
                    "member_taxids": [taxid],
                    "appended_peptides": int(current.loc[taxid, "appended_peptides"]),
                    "represented_species": 1,
                }
            )
    represented = [taxid for row in display for taxid in row["member_taxids"]]
    if len(represented) != len(set(represented)):
        raise ValueError("Food display repeats reviewed species")
    return display


def _main_caption(endpoints: dict, yields: dict, lca: pd.DataFrame, coverage: pd.DataFrame, qualification: str) -> str:
    micro = plotting._complete_uniref_hits(lca)
    ratios = []
    for row in sorted(yields["per_fold"], key=lambda value: value["fold"]):
        ratio = "undefined" if row["yield_percent"] is None else f"{row['yield_percent']:.1f}%"
        ratios.append(f"{row['fold']}: {row['heldout_an_only_groups']:,}/{row['all12_an_only_groups']:,} ({ratio})")
    (psm, groups) = (endpoints["psm"], endpoints["ambiguity_groups"])
    counts = plotting._run_counts(coverage)
    pair_description = "; ".join(
        f"{group}: {math.comb(size, 2)} pairs from {size} acquisitions" for group, size in counts.items()
    )
    assigned = coverage["genus_assigned_psm_fraction"]
    incomplete = int(lca.status.str.startswith("incomplete").sum())
    phylum = int((micro.phylum_taxid.notna() & micro.phylum.notna()).sum())
    return (
        f"**AlphaNovo search yields and taxonomic evidence in complex metaproteomes.**\n\n**a, Search yield.** Independently accepted {plotting.MINUS} and AN+ searches contain {psm[plotting.MINUS]['total']:,} and {psm['AN+']['total']:,} target PSMs and {groups[plotting.MINUS]['total']:,} and {groups['AN+']['total']:,} peptide mass-equivalence groups. PSM attribution uses primary assignments; group attribution aggregates accepted peptide-ID source flags. Shared-source and unresolved groups remain explicit. AN-only groups exclude reference or unresolved members. The sequence-only mass grouping has no group-specific FDR estimate.\n\n**Acceptance.** Every target search condition requires reported PSM Probability >= 0.99 inclusively before counting or peptide aggregation. Peptide-report membership requires qualifying PSM support.\n\n**b, Reference building and search.** Twelve technical injections of one digest form three disjoint four-injection evaluation groups. Extensions built from eight or all twelve injections are searched against the same evaluation group. AN-only group yields relative to the all-twelve extension are "
        + "; ".join(ratios)
        + f". These are yield ratios, not accuracy or recovery estimates; the sets need not be nested.\n\n**c, Replicate design.** The four branching diagrams show shared and repeated donor, stool, digest and LC-MS/MS stages. Blue bands mark the varied stage and its downstream replication; icons are schematic and n denotes acquisitions.\n\n**d, Genus PSM composition.** Accepted AN+ target PSMs are grouped by the complete-hit named-genus assignment of their I/L-normalized peptide. Each acquisition is normalized by its genus-assigned PSM total. Bray\u2013Curtis distance is sum(|p - q|) / sum(p + q) between these relative profiles; smaller values indicate closer assigned-genus compositions. Genus-assigned PSMs cover {assigned.min():.1%}\u2013{assigned.max():.1%} of accepted PSMs per acquisition (median {assigned.median():.1%}); unresolved and incomplete assignments are excluded from the profile. All within-group acquisition pairs are retained ({pair_description}). Every acquisition must have a positive assigned-PSM denominator. Points show pairs, boxes show the median and interquartile range, and whiskers extend to observations within 1.5 interquartile ranges. PSM composition is spectral-count composition. Pairs share acquisitions and are dependent. Cross-series donor matching is unavailable; the longitudinal series used a different instrument and acquisition month, so these contrasts do not isolate causal variance components.\n\n**e, Taxonomic resolution.** Named-rank coverage among {len(micro):,} distinct I/L-normalized AN+ peptides with completed UniRef100 hits. Every percentage uses this denominator; ranks overlap.\n\n**f, Food-associated AlphaNovo hits.** The {plotting.FOOD_DISPLAY_LIMIT} named species with the most appended peptides among the reviewed foods share one linear count scale. Pooled categories are omitted; complete food counts remain in the underlying tables. These counts do not establish dietary intake or species-unique evidence.\n\n**g, Taxonomic containment.** The NCBI hierarchy shows catalogue/appended contributions within AN+. The hub contains {phylum:,} phylum-identified peptides out of {len(micro):,} completed-hit peptides. Rim labels give reference-only | AlphaNovo-appended distinct peptide counts within AN+, in that order; these are paired counts, not a numerator and denominator. Any appended-primary observation takes precedence across acquisitions, so the two counts are disjoint and sum to the leaf total. Neither count represents AN\u2212. Equal leaf slots encode hierarchy; the outer bars show counts on a common log1p scale.\n\n**Coverage.** {incomplete:,} distinct peptide summaries retain incomplete search or taxonomy states in the underlying tables and remain outside the completed-hit denominator. Incomplete evidence never establishes reference absence or exhaustive LCA resolution.\n\n**Qualification.** Reference proteins are digested under the frozen MSFragger settings; AlphaNovo entries are intact, retaining internal cleavage sites and leading methionines. Targets and decoys compete together. Native peptide-to-protein ownership is corrected before confidence estimation on each complete search population. Search-level error control does not establish an AlphaNovo-specific or recovered-subset FDR. "
        + qualification
        + "\n"
    )


def _validation_caption(
    panels: dict, example: dict, qualifier: str, qualification: str, mapping_counts: pd.DataFrame
) -> str:
    caption = (
        f"Technical-injection validation and catalogue-linked clustering evidence. a, The unchanged twelve-injection technical crossfit design. b, Full intact-parent recovery among every frozen candidate; exact recovery uses I/L-equivalent full-length sequence identity, and additional compatible-only support excludes exact recovery. c-d, A fresh pooled verified omission and its linked raw measured spectrum. Example {example['norm']}, observation {example['observation_id']}; displayed ion {panels['example_spectrum']['displayed_excluding_ions'][0]['ion_type']}:{panels['example_spectrum']['displayed_excluding_ions'][0]['ion_number']}. Its global assessment state is {example['global_status']}. e, Nested descriptive clustering-evidence tiers in the separate pooled all-accession PSM-derived population; reference-compatible cases remain separate. Target PSMs require reported Probability >= 0.99 inclusively before counting and peptide aggregation in every search condition; peptide identities require qualifying PSM support and retain their declared report membership. Counts and denominators are bound in data/population_flow.csv and data/per_fold.csv. "
        + qualifier
        + " "
        + qualification
    )
    recovered = panels["candidate_recovery"]["numeric_rows"]
    flow = panels["clustering_evidence"]
    recoveries = []
    for row in recovered:
        percentage = "n/a" if row["total_percent"] is None else f"{row['total_percent']:.1f}%"
        recoveries.append(
            f"{row['fold']}: {row['exact_full_length_recovered']:,} exact plus {row['additional_compatible_only']:,} compatible-only = {row['full_length_recovered_at_least_once']:,}/{row['frozen_candidate_denominator']:,} ({percentage})"
        )
    caption += "\n\nCandidate recoveries: " + "; ".join(recoveries)
    caption += f". Pooled evidence: {flow['appended']:,} appended-assigned peptides; {flow['eligible']:,} exact-supported, full-baseline-absent eligible peptides; {flow['omission']:,}/{flow['eligible']:,} verified omissions and {flow['strongest']:,}/{flow['eligible']:,} additionally supported peptides. The {flow['reference_compatible']:,}/{flow['eligible']:,} reference-compatible peptides remain separate."
    human = next(row for row in panels["human_attribution"]["numeric_rows"] if row["category"] == "human")
    denominator = panels["human_attribution"]["denominator"]
    mapping = mapping_counts.loc[mapping_counts.definition.eq("any_reference")].set_index("state")
    caption += (
        f"\n\n**f, Human-first exclusive attribution.** Among all {denominator:,} distinct I/L-normalized AN+ peptides, "
        f"{human['All-hit LCA']:,} have a human all-hit LCA, whereas {human['Human first']:,} have positive human-compatible evidence. "
        "Human receives priority whenever a peptide maps to the provided human reference, a UniRef human lineage, or an explicitly human UniRef representative. "
        "All other peptides retain their LCA/evidence category, so each assignment partitions the same population exactly once. "
        "The comparison changes priority attribution only; the main taxonomy wheel and food counts retain their all-hit LCA definitions. "
        "Compatibility and a priority assignment do not establish biological origin.\n\n"
        "**g, Mapping coverage.** A peptide is mapped when any compatible hit exists in UHGP90, human, cRAP or UniRef100. "
        "It is unmapped only when every reference search completed without a hit. No-hit peptides with incomplete searches remain separate. "
        f"The disjoint counts are {int(mapping.loc['mapped', 'distinct_peptides']):,} mapped, "
        f"{int(mapping.loc['unmapped', 'distinct_peptides']):,} unmapped and "
        f"{int(mapping.loc['incomplete_search', 'distinct_peptides']):,} with no hit and incomplete searches, out of {denominator:,} peptides. "
        f"The mapped class includes {int(mapping.loc['mapped', 'incomplete_search_peptides']):,} peptides with known positive evidence and remaining searches incomplete. "
        "Taxonomy incompleteness does not erase positive mapping evidence. Counts use distinct accepted peptide sequences, not PSM counts."
    )
    return caption + "\n"


if __name__ == "__main__":
    app()
