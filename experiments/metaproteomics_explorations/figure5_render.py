"""Render Figure 5 and its consolidated supplement from completed scientific tables."""

import json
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

from alphanovo.utils.entrapment import REPORTED_PSM_ACCEPTANCE
from alphanovo.utils.figures.figure import apply_panel_style
from experiments.metaproteomics_explorations import figure5_plotting as plotting
from experiments.metaproteomics_explorations import figure5_validation_plotting as validation
from experiments.metaproteomics_explorations import package_mapping_figures as figure_data
from experiments.metaproteomics_explorations import relations
from experiments.metaproteomics_explorations.figure5_composition import genus_psm_braycurtis

DEFAULT_LAYOUT = Path(__file__).with_name("figure5_layout.json")
app = typer.Typer(add_completion=False)


@dataclass(frozen=True)
class RenderInputs:
    """Locations of prepared scientific tables.

    Attributes
    ----------
    results_root, taxonomy_root, reinjection_root, clustering_root : Path
        Completed aggregate, taxonomy, crossfit and pooled validation tables.
    example_data : Path
        Selected example JSON with ``example``, ``pairs`` and ``loci`` fields.
    cohort : Path
        Explicit acquisition sample/group CSV, including runs without accepted peptides.
    inputs_record : Path
        Completed inputs record whose ``folds`` name each fold's held-out acquisitions.
    food_catalogue : Path
        Food count table written by the taxonomy stage.
    """

    results_root: Path
    taxonomy_root: Path
    reinjection_root: Path
    clustering_root: Path
    example_data: Path
    cohort: Path
    inputs_record: Path
    food_catalogue: Path


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _json_value(value: np.ndarray | np.generic) -> list | float | int | bool:
    return value.tolist() if isinstance(value, np.ndarray) else value.item()


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".figure5-record-", dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=_json_value) + "\n")
        relations.publish(temporary, path, exclusive=True)


def render_main(inputs: RenderInputs, output: Path) -> dict:
    """Render the lettered main figure and its composition tables.

    Parameters
    ----------
    inputs : RenderInputs
        Prepared filtered scientific tables and static layout.
    output : Path
        Destination for this family.

    Returns
    -------
    dict
        Numeric endpoints, denominators and the artwork's page size and files.
    """
    lca_path = inputs.taxonomy_root / "data/fig5_peptide_lca.parquet"
    endpoint_paths = {
        "pooled_endpoints": inputs.results_root / "pooled_endpoints.json",
        "reinjection_yields": inputs.results_root / "reinjection_yields.json",
    }
    observations = inputs.results_root / "pooled_observations.parquet"
    paths = {
        **{name: str(path) for name, path in endpoint_paths.items()},
        "peptide_lca": str(lca_path),
        "food_counts": str(inputs.food_catalogue),
        "pooled_observations": str(observations),
        "layout": str(DEFAULT_LAYOUT),
        "cohort": str(inputs.cohort),
        "inputs_record": str(inputs.inputs_record),
    }
    endpoints, yields = (_read(path) for path in endpoint_paths.values())
    layout = _read(DEFAULT_LAYOUT)
    lca = pd.read_parquet(lca_path)
    micro = plotting.complete_uniref_hits(lca)
    foods = _food_display(pd.read_csv(inputs.food_catalogue), layout["food_named"])
    cohort = pd.read_csv(inputs.cohort, usecols=["sample", "group"])
    counts = plotting.run_counts(cohort)
    injections = pd.read_csv(inputs.cohort, usecols=["sample", "injection"]).set_index("sample").injection
    folds = {
        fold: sorted(int(injections[sample]) for sample in split["heldout"])
        for fold, split in _read(inputs.inputs_record)["folds"].items()
    }
    pairs, coverage = genus_psm_braycurtis(observations, lca, cohort)
    output.mkdir(parents=True)
    artwork = plotting.render(
        output,
        endpoints,
        yields,
        folds,
        pairs,
        plotting.rank_assignments(micro),
        len(micro),
        foods,
        plotting.build_taxonomy_tree(micro),
        layout["main"],
    )
    pairs.to_csv(output / "genus_braycurtis_pairs.csv", index=False, float_format="%.17g")
    coverage.to_csv(output / "genus_psm_coverage.csv", index=False, float_format="%.17g")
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
        Selected example, numeric panel rows and the artwork's page size and files.
    """
    lca_path = inputs.taxonomy_root / "data/fig5_peptide_lca.parquet"
    paths = {
        "reinjection_complete": str(inputs.reinjection_root / "COMPLETE.json"),
        "clustering_complete": str(inputs.clustering_root / "summary/COMPLETE.json"),
        "per_fold": str(inputs.reinjection_root / "per_fold.csv"),
        "population_flow": str(inputs.clustering_root / "summary/population_flow.csv"),
        "example_data": str(inputs.example_data),
        "peptide_lca": str(lca_path),
    }
    reinjection = _read(Path(paths["reinjection_complete"]))
    lca = pd.read_parquet(lca_path)
    source_counts = figure_data.supplementary_source_counts(lca)
    mapping_counts = figure_data.supplementary_mapping_summary(lca)
    output.mkdir(parents=True)
    data = output / "data"
    data.mkdir()
    shutil.copyfile(inputs.reinjection_root / "per_fold.csv", data / "per_fold.csv")
    shutil.copyfile(inputs.clustering_root / "summary/population_flow.csv", data / "population_flow.csv")
    shutil.copyfile(inputs.example_data, data / "example_data.json")
    source_counts.to_csv(data / "source_assignments.csv", index=False)
    mapping_counts.to_csv(data / "mapping_coverage.csv", index=False)
    selected = _read(inputs.example_data)
    example = selected["example"]
    folds = reinjection["folds"]
    recovery = validation.recovery_rows(pd.read_csv(Path(paths["per_fold"])), folds)
    clustering_values = validation.clustering_values(pd.read_csv(Path(paths["population_flow"])))
    alignment = validation.alignment_record(
        example, SimpleNamespace(**selected["pairs"]), SimpleNamespace(**selected["loci"])
    )
    attribution = validation.attribution_rows(source_counts, len(lca))
    mapping = validation.mapping_rows(mapping_counts, "any_reference", len(lca))
    artwork = validation.render(
        output / "artwork",
        recovery,
        example,
        alignment,
        clustering_values,
        attribution,
        mapping,
        len(lca),
        _read(DEFAULT_LAYOUT)["supplement"],
    )
    panels = {
        "candidate_recovery": {"numeric_rows": recovery},
        "example_alignment": alignment,
        "example_spectrum": {
            "observation_id": example["observation_id"],
            "window": example["window"],
            "raw_peak_count": len(example["peak_mz"]),
        },
        "clustering_evidence": clustering_values,
        "human_attribution": {
            "numeric_rows": attribution,
            "denominator": len(lca),
            "series": [name for name, _ in validation.ATTRIBUTION_ASSIGNMENTS],
            "definition": "Any human-compatible peptide is assigned to Human first.",
        },
        "unmapped": {
            "numeric_rows": mapping,
            "denominator": len(lca),
            "series": ["Peptides"],
            "definition": f"Reference: {validation.MAPPING_DEFINITIONS['any_reference']}\n"
            "Known hits remain mapped if other searches are incomplete.",
        },
    }
    record = {
        "status": "complete",
        "acceptance": REPORTED_PSM_ACCEPTANCE,
        "inputs": paths,
        "panels": panels,
        "artwork": artwork,
        "selected_example": {key: example[key] for key in ("norm", "observation_id", "pair_id", "locus_id")},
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
    inputs_record: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output: Annotated[Path, typer.Option()],
    food_catalogue: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    family: Annotated[str, typer.Option()] = "all",
) -> None:
    """Render prepared scientific tables into a new completed artwork directory.

    Parameters
    ----------
    results_root, taxonomy_root, reinjection_root, clustering_root : Path
        Completed scientific tables from the raw-input analysis pipeline.
    example_data, cohort, inputs_record, food_catalogue : Path
        Selected measured evidence, acquisition folds and the food count table.
    output : Path
        New destination containing successful completion markers for each family.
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
        cohort,
        inputs_record,
        food_catalogue,
    )
    plt.switch_backend("Agg")
    apply_panel_style()
    output.mkdir(parents=True)
    records = {name: function(inputs, output / name) for name, function in functions.items() if family in {"all", name}}
    _write(output / "COMPLETE.json", {"status": "complete", "families": records})
    logger.info("Wrote completed Figure 5 artwork to {}", output)


def _food_display(rows: pd.DataFrame, named: dict[str, list[list]]) -> list[dict]:
    """Count appended peptides for the reviewed named food species.

    Parameters
    ----------
    rows : pandas.DataFrame
        Counts for the FoodOn-associated species catalogue, one row per species.
    named : dict of str to list
        Displayed ``[food_name, species_taxid]`` pairs of each food group.

    Returns
    -------
    list of dict
        Food group, name, species and appended-peptide count of each displayed species.
    """
    counts = rows.set_index("species_taxid")["appended_peptides"]
    return [
        {"food_group": group, "food_name": name, "species_taxid": taxid, "appended_peptides": int(counts[taxid])}
        for group, species in named.items()
        for name, taxid in species
    ]


if __name__ == "__main__":
    app()
