"""Compute absolute peptide-recall intervals for species ablation panels."""

import csv
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from loguru import logger

from alphanovo.utils.bootstrap import BootstrapSettings, cluster_bootstrap
from alphanovo.utils.logging import configure_logging
from experiments.ablations.figures.inference_results import (
    InferenceSelection,
    PairedSpectrumCorrectness,
    load_aligned_panel,
)
from experiments.ablations.figures.regimes import (
    NONTRYPTIC,
    TEST_REGIMES,
    validate_regimes,
)
from experiments.ablations.figures.study_inputs import (
    panel_groups,
    read_study,
    validate_direction_budget,
    validate_inference_checkpoints,
)
from experiments.ablations.inference.validation import validate_output_root
from experiments.ablations.labels import LABELS

MEASURE = "spectrum_weighted_absolute_peptide_recall"


@dataclass(frozen=True)
class BootstrapResult:
    """Store checkpoint recall intervals, paired draws and sampling settings.

    Parameters
    ----------
    rows : list of dict
        Absolute peptide recall and confidence intervals in percent per checkpoint.
    metadata : dict
        Sampling unit, replicate count, seeds and conditional inference scope.
    replicates : numpy.ndarray
        Paired sampled values shaped ``(replicates, variants)``.
    """

    rows: list[dict]
    metadata: dict
    replicates: np.ndarray


def _metadata(panel: PairedSpectrumCorrectness, n_groups: int, replicates: int, seed: int) -> dict:
    return {
        "num_replicates": replicates,
        "bootstrap_seed": seed,
        "resampling_unit": "unmodified_I_to_L_backbone",
        "draw_size": n_groups,
        "estimand": "spectrum_weighted_absolute_peptide_recall",
        "confidence_level": 0.95,
        "interval_method": "paired_percentile",
        "inference_scope": "evaluation_sample_conditional_on_fixed_trained_checkpoints",
        "training_seed": {
            variant: {dataset: settings[variant]["training_seed"] for dataset, settings in panel.metadata.items()}
            for variant in panel.variants
        },
        "metric": "recorded_mass_peptide_recall_with_score_ge_zero",
        "source_settings": panel.metadata,
        "reference": panel.reference,
    }


def absolute_bootstrap(
    panel: PairedSpectrumCorrectness, *, replicates: int = 2000, seed: int = 42, chunk_size: int = 32
) -> BootstrapResult:
    """Estimate absolute peptide recall with shared backbone-cluster draws.

    Parameters
    ----------
    panel : PairedSpectrumCorrectness
        Aligned per-spectrum successes and global reference backbone identities.
    replicates : int, default=2000
        Monte Carlo replicate count.
    seed : int, default=42
        Resampling RNG seed, independent of model training seeds.
    chunk_size : int, default=32
        Bound on replicate multiplicity vectors held together.

    Returns
    -------
    BootstrapResult
        Spectrum-weighted absolute recall in percent and empirical percentile
        intervals for every checkpoint, including the reference.
    """
    n_spectra = len(panel.spectrum_ids)
    if panel.correctness.shape != (n_spectra, len(panel.variants)) or panel.correctness.dtype != np.bool_:
        raise ValueError("Panel must contain boolean correctness for every spectrum and variant.")
    if len(set(panel.spectrum_ids)) != n_spectra or panel.reference not in panel.variants:
        raise ValueError("Panel requires unique spectrum IDs and its explicit reference.")
    result = cluster_bootstrap(
        panel.correctness,
        panel.backbone_ids,
        reference=None,
        settings=BootstrapSettings(replicates=replicates, seed=seed, chunk_size=chunk_size, confidence_level=0.95),
        scale=100,
    )
    rows = []
    for column, variant in enumerate(panel.variants):
        row = {
            "variant": variant,
            "panel": panel.name,
            "recall_percent": float(result.estimates[column]),
            "lower_percent": float(result.lower[column]),
            "upper_percent": float(result.upper[column]),
            "n_spectra": n_spectra,
            "n_groups": result.n_units,
            "status": result.statuses[column],
            "is_reference": variant == panel.reference,
        }
        rows.append(row)
    metadata = _metadata(panel, result.n_units, replicates, seed)
    return BootstrapResult(rows, metadata, result.replicates)


def recall_groups(study: dict) -> list[tuple[str, str, list[str], dict[str, InferenceSelection], str]]:
    """Retain every original panel and add the pooled nontryptic sources.

    Parameters
    ----------
    study : dict
        Selected evaluation manifests and dataset cohorts.

    Returns
    -------
    list of tuple
        Comparisons, panel names, datasets, profile selections, and references.
    """
    groups = panel_groups(study)
    nontryptic = [
        (comparison, "Test: nontryptic", list(NONTRYPTIC), selections, reference)
        for comparison, name, _, selections, reference in groups
        if name == "Test: all four species"
    ]
    return [*groups, *nontryptic]


def _collect_statistics(study: dict) -> tuple[list, list, dict[str, np.ndarray]]:
    rows, sources, draws = [], [], {}
    for index, (comparison, name, datasets, selections, reference) in enumerate(recall_groups(study)):
        panel = load_aligned_panel(selections, name=name, datasets=datasets, reference=reference)
        validate_inference_checkpoints(panel, comparison)
        validate_direction_budget(panel, comparison, study)
        result = absolute_bootstrap(panel, **study["bootstrap"])
        for row in result.rows:
            row.update(comparison=comparison, label=LABELS[row["variant"]])
        key = f"panel_{index}"
        rows.extend(result.rows)
        sources.append(
            {
                "comparison": comparison,
                "panel": name,
                "variants": list(panel.variants),
                "replicates_key": key,
                **result.metadata,
            }
        )
        draws[key] = result.replicates
        logger.info("Computed absolute recall: {}, {}", comparison, name)
    return rows, sources, draws


def _write_statistics(report: dict, draws: dict[str, np.ndarray], output_root: Path) -> None:
    output_root.mkdir(parents=True, exist_ok=False)
    (output_root / "analysis.json").write_text(json.dumps(report, indent=2) + "\n")
    with (output_root / "intervals.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report["rows"][0]))
        writer.writeheader()
        writer.writerows(report["rows"])
    np.savez_compressed(output_root / "paired_replicates.npz", **draws)


def analyze_peptide_recall(study_path: Path, output_root: Path) -> dict:
    """Write absolute intervals from exact prediction sources and shared draws.

    Parameters
    ----------
    study_path : pathlib.Path
        Selected checkpoints, manifests and bootstrap settings.
    output_root : pathlib.Path
        Fresh artifact directory containing a new statistics subdirectory.

    Returns
    -------
    dict
        Absolute recall estimates, intervals, scientific settings and coverage.
    """
    study = read_study(study_path)
    validate_regimes(study)
    output_root = validate_output_root(output_root, [])
    output_root.mkdir(parents=True, exist_ok=False)
    configure_logging(output_root / "recall.log")
    rows, sources, draws = _collect_statistics(study)
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "study": str(study_path.resolve()),
        "measure": MEASURE,
        "bootstrap": study["bootstrap"],
        "direction_total_beams": 20 if "direction_comparison" in study else 10,
        "test_regimes": TEST_REGIMES,
        "training_seed_uncertainty": "not_estimated_one_seed_per_checkpoint",
        "rows": rows,
        "sources": sources,
    }
    _write_statistics(report, draws, output_root / "statistics")
    return report
