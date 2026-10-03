"""Add paired nontryptic intervals and render regime and species comparisons."""

import csv
import hashlib
import json
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import numpy as np
import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging
from experiments.ablations.figures.bootstrap import paired_bootstrap
from experiments.ablations.figures.combined import ColumnGroup, render_combined
from experiments.ablations.figures.data import load_aligned_panel
from experiments.ablations.figures.run import LABELS, panel_groups, read_study, selection_ready
from experiments.ablations.run import validate_output_root

app = typer.Typer()
TEST_REGIMES = {
    "Phaeodactylum_tricornutum": "tryptic",
    "Chromera_Velia": "nontryptic",
    "Oryzias_latipes": "nontryptic",
    "N_crassa": "phospho",
}
NONTRYPTIC = ("Chromera_Velia", "Oryzias_latipes")
REGIME_COHORTS = (
    ("Validation: Monodelphis domestica", "Monodelphis\ndomestica"),
    ("Test: Phaeodactylum tricornutum", "Phaeodactylum\ntricornutum"),
    ("Test: nontryptic", "C. velia + O. latipes"),
    ("Test: N crassa", "N. crassa"),
)
SPECIES_COHORTS = (
    REGIME_COHORTS[0],
    REGIME_COHORTS[1],
    ("Test: Chromera Velia", "Chromera\nvelia"),
    ("Test: Oryzias latipes", "Oryzias\nlatipes"),
    REGIME_COHORTS[3],
)
REGIME_GROUPS = (
    ColumnGroup("Validation", 0, 1),
    ColumnGroup("Test: tryptic", 1, 2),
    ColumnGroup("Test: nontryptic", 2, 3),
    ColumnGroup("Test: phospho", 3, 4),
)
SPECIES_GROUPS = (
    ColumnGroup("Validation", 0, 1),
    ColumnGroup("Test: tryptic", 1, 2),
    ColumnGroup("Test: nontryptic", 2, 4),
    ColumnGroup("Test: phospho", 4, 5),
)


def validate_regimes(study: dict) -> None:
    """Require the established species-to-regime mapping in the source manifest.

    Parameters
    ----------
    study : dict
        Explicit study sources; the baseline manifest supplies dataset provenance.
    """
    if set(study["test_datasets"]) != set(TEST_REGIMES):
        raise ValueError("Regime figures require the four established test species.")
    record = json.loads(Path(study["models"]["baseline"]["test_manifest"]).read_text())
    regimes = {item["name"]: item["regime"] for item in record["datasets"] if item["name"] in TEST_REGIMES}
    if regimes != TEST_REGIMES:
        raise ValueError("The declared test regimes differ from verified evaluation provenance.")


def add_nontryptic(report: dict, study: dict, *, allow_partial: bool) -> tuple[dict, dict[str, np.ndarray]]:
    """Pool the nontryptic spectra and recompute their paired backbone intervals.

    Parameters
    ----------
    report : dict
        Existing per-species and validation effects, retained exactly as supplied.
    study : dict
        Exact checkpoint and prediction manifests and existing bootstrap settings.
    allow_partial : bool
        Whether explicitly pending comparisons may remain without estimates.

    Returns
    -------
    tuple of dict and dict
        Extended analysis and new paired draws for each comparison family.
    """
    validate_regimes(study)
    if report["bootstrap"] != study["bootstrap"]:
        raise ValueError("The existing bootstrap settings must be retained.")
    if any(row["panel"] == "Test: nontryptic" for row in report["rows"]):
        raise ValueError("Supply the original analysis without an existing nontryptic pool.")
    result, draws = deepcopy(report), {}
    for family, panel_name, _, selections, reference in panel_groups(study):
        if panel_name != "Test: all four species":
            continue
        ready = {
            alias: selection for alias, selection in selections.items() if selection_ready(selection, list(NONTRYPTIC))
        }
        missing = sorted(set(selections) - set(ready))
        if missing:
            result["pending"].append({"family": family, "panel": "Test: nontryptic", "variants": missing})
            if not allow_partial:
                raise RuntimeError(f"Regime figures require every evaluation: {family}, {missing}.")
        if reference not in ready or len(ready) < 2:
            raise RuntimeError(f"The nontryptic pool requires completed reference and ablation predictions: {family}.")
        panel = load_aligned_panel(ready, name="Test: nontryptic", datasets=list(NONTRYPTIC), reference=reference)
        bootstrapped = paired_bootstrap(
            panel, replicates=study["bootstrap"]["replicates"], seed=study["bootstrap"]["seed"], chunk_size=32
        )
        for row in bootstrapped.rows:
            row.update(family=family, label=LABELS[row["variant"]])
        result["rows"].extend(bootstrapped.rows)
        result["sources"].append({"family": family, "panel": "Test: nontryptic", **bootstrapped.metadata})
        draws[family.replace("/", "_")] = bootstrapped.replicates
    result["complete"] = not result["pending"]
    if not allow_partial and not result["complete"]:
        raise RuntimeError("Final regime figures require complete source analysis.")
    result["test_regimes"] = TEST_REGIMES
    result["regime_created_at"] = datetime.now(UTC).isoformat()
    return result, draws


def _save_statistics(report: dict, draws: dict[str, np.ndarray], output_root: Path) -> None:
    output_root.mkdir(parents=True, exist_ok=False)
    (output_root / "analysis.json").write_text(json.dumps(report, indent=2) + "\n")
    with (output_root / "intervals.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report["rows"][0]))
        writer.writeheader()
        writer.writerows(report["rows"])
    np.savez_compressed(output_root / "nontryptic_paired_replicates.npz", **draws)


def render_views(report: dict, output_root: Path) -> None:
    """Render both ordered views from the same paired interval table.

    Parameters
    ----------
    report : dict
        Analysis containing validation, every species, and the nontryptic pool.
    output_root : pathlib.Path
        Ignored root with fresh ``by_regime`` and ``by_species`` directories.
    """
    for name, cohorts, groups in (
        ("by_regime", REGIME_COHORTS, REGIME_GROUPS),
        ("by_species", SPECIES_COHORTS, SPECIES_GROUPS),
    ):
        render_combined(report, output_root / name, cohorts=cohorts, column_groups=groups)
        caption = output_root / name / "caption.md"
        caption.write_text(
            caption.read_text() + "Test regimes: tryptic, Phaeodactylum tricornutum; nontryptic, Chromera velia and "
            "Oryzias latipes; phospho, N. crassa. The nontryptic regime pools spectra from both "
            "species and resamples shared backbone clusters globally; the species view preserves "
            "their separate estimates.\n"
        )


@app.command()
def refresh(
    study: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    analysis: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_root: Annotated[Path, typer.Option()],
    study_sha256: Annotated[str, typer.Option()],
    *,
    allow_partial: Annotated[bool, typer.Option()] = False,
) -> None:
    """Reuse existing intervals, add the nontryptic pool, and render both views."""
    digest = hashlib.sha256(study.read_bytes()).hexdigest()
    report = json.loads(analysis.read_text())
    if digest != study_sha256 or report["study_sha256"] != digest:
        raise ValueError("The queued study or source analysis differs from its declared digest.")
    output_root = validate_output_root(output_root)
    output_root.mkdir(parents=True, exist_ok=False)
    configure_logging(output_root / "regimes.log")
    report, draws = add_nontryptic(report, read_study(study), allow_partial=allow_partial)
    report["source_analysis"] = {
        "path": str(analysis.resolve()),
        "sha256": hashlib.sha256(analysis.read_bytes()).hexdigest(),
    }
    _save_statistics(report, draws, output_root / "statistics")
    render_views(report, output_root)
    logger.info("Rendered regime and species views to {}", output_root)


if __name__ == "__main__":
    app()
