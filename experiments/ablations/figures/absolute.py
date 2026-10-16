"""Compute absolute peptide-recall intervals and render species ablation figures."""

import csv
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import numpy as np
import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging
from experiments.ablations.figures.combined import render_combined
from experiments.ablations.figures.data import InferenceSelection, load_aligned_panel
from experiments.ablations.figures.regimes import (
    NONTRYPTIC,
    SPECIES_COHORTS,
    SPECIES_GROUPS,
    TEST_REGIMES,
    validate_regimes,
)
from experiments.ablations.figures.run import (
    panel_groups,
    read_study,
    selection_ready,
    study_labels,
    validate_direction_budget,
    validate_inference_checkpoints,
)
from experiments.ablations.figures.statistics import absolute_bootstrap
from experiments.ablations.run import validate_output_root

app = typer.Typer()
MEASURE = "spectrum_weighted_absolute_peptide_recall"


def absolute_groups(study: dict) -> list[tuple[str, str, list[str], dict[str, InferenceSelection], str]]:
    """Retain every original panel and add the pooled nontryptic sources.

    Parameters
    ----------
    study : dict
        Exact evaluation manifests and dataset cohorts from the frozen study.

    Returns
    -------
    list of tuple
        Families, panel names, datasets, profile selections, and references.
    """
    groups = panel_groups(study)
    nontryptic = [
        (family, "Test: nontryptic", list(NONTRYPTIC), selections, reference)
        for family, name, _, selections, reference in groups
        if name == "Test: all four species"
    ]
    return [*groups, *nontryptic]


def _check_study(path: Path, digest: str) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("The queued scientific study specification changed.")


def _collect_statistics(study: dict, *, allow_partial: bool) -> tuple[list, list, list, dict[str, np.ndarray]]:
    rows, sources, pending, draws = [], [], [], {}
    for index, (family, name, datasets, selections, reference) in enumerate(absolute_groups(study)):
        ready = {alias: selection for alias, selection in selections.items() if selection_ready(selection, datasets)}
        missing = sorted(set(selections) - set(ready))
        if missing:
            pending.append({"family": family, "panel": name, "variants": missing})
            if not allow_partial:
                raise RuntimeError(f"Final absolute figures require every evaluation: {family}, {name}, {missing}.")
        if reference not in ready:
            raise RuntimeError(f"Absolute figures require a completed reference: {family}, {name}, {reference}.")
        panel = load_aligned_panel(ready, name=name, datasets=datasets, reference=reference)
        validate_inference_checkpoints(panel, family)
        validate_direction_budget(panel, family, study)
        result = absolute_bootstrap(
            panel, replicates=study["bootstrap"]["replicates"], seed=study["bootstrap"]["seed"], chunk_size=32
        )
        for row in result.rows:
            row.update(family=family, label=study_labels(study)[row["variant"]])
        key = f"panel_{index}"
        rows.extend(result.rows)
        sources.append(
            {
                "family": family,
                "panel": name,
                "variants": list(panel.variants),
                "replicates_key": key,
                **result.metadata,
            }
        )
        draws[key] = result.replicates
        logger.info("Computed absolute recall: {}, {}", family, name)
    return rows, sources, pending, draws


def _write_statistics(report: dict, draws: dict[str, np.ndarray], output_root: Path) -> None:
    output_root.mkdir(parents=True, exist_ok=False)
    (output_root / "analysis.json").write_text(json.dumps(report, indent=2) + "\n")
    with (output_root / "intervals.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report["rows"][0]))
        writer.writeheader()
        writer.writerows(report["rows"])
    np.savez_compressed(output_root / "paired_replicates.npz", **draws)


def analyze_absolute(study_path: Path, output_root: Path, *, study_sha256: str, allow_partial: bool) -> dict:
    """Write absolute intervals from exact prediction sources and shared draws.

    Parameters
    ----------
    study_path : pathlib.Path
        Frozen specification of checkpoints, manifests, and bootstrap settings.
    output_root : pathlib.Path
        Fresh artifact directory containing a new statistics subdirectory.
    study_sha256 : str
        Required SHA-256 of the specification, checked before and after analysis.
    allow_partial : bool
        Whether missing ablations may remain explicitly pending; each reference
        must be available to establish the shared spectrum population.

    Returns
    -------
    dict
        Absolute recall estimates, intervals, source provenance, and coverage.
    """
    _check_study(study_path, study_sha256)
    study = read_study(study_path)
    validate_regimes(study)
    if f"Validation: {study['validation_dataset'].replace('_', ' ')}" != SPECIES_COHORTS[0][0]:
        raise ValueError("Absolute views require the declared Monodelphis validation cohort.")
    output_root = validate_output_root(output_root)
    output_root.mkdir(parents=True, exist_ok=False)
    configure_logging(output_root / "absolute.log")
    rows, sources, pending, draws = _collect_statistics(study, allow_partial=allow_partial)
    _check_study(study_path, study_sha256)
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "study": str(study_path.resolve()),
        "study_sha256": study_sha256,
        "measure": MEASURE,
        "complete": not pending,
        "pending": pending,
        "bootstrap": study["bootstrap"],
        "direction_total_beams": 20 if "direction_comparison" in study else 10,
        "test_regimes": TEST_REGIMES,
        "training_seed_uncertainty": "not_estimated_one_seed_per_checkpoint",
        "rows": rows,
        "sources": sources,
    }
    _write_statistics(report, draws, output_root / "statistics")
    return report


def render_views(report: dict, output_root: Path) -> None:
    """Render absolute species figures from the interval table.

    Parameters
    ----------
    report : dict
        Absolute statistics for validation, each test species, and both pools.
    output_root : pathlib.Path
        Artifact root with a fresh by_species directory.
    """
    render_combined(
        report, output_root / "by_species", cohorts=SPECIES_COHORTS, column_groups=SPECIES_GROUPS, absolute=True
    )


@app.command()
def refresh(
    study: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_root: Annotated[Path, typer.Option()],
    study_sha256: Annotated[str, typer.Option()],
    *,
    allow_partial: Annotated[bool, typer.Option()] = False,
) -> None:
    """Compute genuine absolute intervals and render species ablation figures.

    Parameters
    ----------
    study : pathlib.Path
        Frozen checkpoint, dataset, and bootstrap specification.
    output_root : pathlib.Path
        Fresh destination for statistics and species figures.
    study_sha256 : str
        Required digest of the exact study specification.
    allow_partial : bool, default=False
        Whether unavailable ablations may remain explicitly pending.
    """
    study, output_root = Path(study), Path(output_root)
    report = analyze_absolute(study, output_root, study_sha256=study_sha256, allow_partial=allow_partial)
    render_views(report, output_root)
    _check_study(study, study_sha256)
    logger.info("Rendered absolute species figures to {}", output_root)


if __name__ == "__main__":
    app()
