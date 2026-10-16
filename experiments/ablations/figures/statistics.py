"""Adapt generic cluster-bootstrap estimates to the ablation interval tables."""

from dataclasses import dataclass

import numpy as np

from alphanovo.utils.bootstrap import BootstrapSettings, cluster_bootstrap
from experiments.ablations.figures.data import PanelData


@dataclass(frozen=True)
class BootstrapResult:
    """Store interval rows, paired draws and their statistical provenance.

    Parameters
    ----------
    rows : list of dict
        Values and confidence intervals in percent or percentage points.
    metadata : dict
        Sampling unit, replicate count, seeds and conditional inference scope.
    replicates : numpy.ndarray
        Paired sampled values shaped ``(replicates, variants)``.
    """

    rows: list[dict]
    metadata: dict
    replicates: np.ndarray


def _metadata(panel: PanelData, n_groups: int, replicates: int, seed: int) -> dict:
    return {
        "num_replicates": replicates,
        "bootstrap_seed": seed,
        "resampling_unit": "unmodified_I_to_L_backbone",
        "draw_size": n_groups,
        "estimand": "spectrum_weighted_ablation_minus_baseline",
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


def _bootstrap(panel: PanelData, *, absolute: bool, replicates: int, seed: int, chunk_size: int) -> BootstrapResult:
    n_spectra = len(panel.spectrum_ids)
    if panel.correctness.shape != (n_spectra, len(panel.variants)) or panel.correctness.dtype != np.bool_:
        raise ValueError("Panel must contain boolean correctness for every spectrum and variant.")
    if len(set(panel.spectrum_ids)) != n_spectra or panel.reference not in panel.variants:
        raise ValueError("Panel requires unique spectrum IDs and its explicit reference.")
    result = cluster_bootstrap(
        panel.correctness,
        panel.backbone_ids,
        reference=None if absolute else panel.variants.index(panel.reference),
        settings=BootstrapSettings(replicates=replicates, seed=seed, chunk_size=chunk_size, confidence_level=0.95),
        scale=100,
    )
    fields = ("recall_percent", "lower_percent", "upper_percent") if absolute else ("delta_pp", "lower_pp", "upper_pp")
    rows = []
    for column, variant in enumerate(panel.variants):
        row = {
            "variant": variant,
            "panel": panel.name,
            fields[0]: float(result.estimates[column]),
            fields[1]: float(result.lower[column]),
            fields[2]: float(result.upper[column]),
            "n_spectra": n_spectra,
            "n_groups": result.n_units,
            "status": result.statuses[column],
        }
        if absolute:
            row["is_reference"] = variant == panel.reference
        rows.append(row)
    metadata = _metadata(panel, result.n_units, replicates, seed)
    if absolute:
        metadata["estimand"] = "spectrum_weighted_absolute_peptide_recall"
    return BootstrapResult(rows, metadata, result.replicates)


def paired_bootstrap(
    panel: PanelData, *, replicates: int = 2000, seed: int = 42, chunk_size: int = 32
) -> BootstrapResult:
    """Estimate paired peptide-recall differences from the declared reference.

    Parameters
    ----------
    panel : PanelData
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
        Spectrum-weighted effects in percentage points, paired percentile
        intervals and original source metadata.
    """
    return _bootstrap(panel, absolute=False, replicates=replicates, seed=seed, chunk_size=chunk_size)


def absolute_bootstrap(
    panel: PanelData, *, replicates: int = 2000, seed: int = 42, chunk_size: int = 32
) -> BootstrapResult:
    """Estimate absolute peptide recall with shared backbone-cluster draws.

    Parameters
    ----------
    panel : PanelData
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
    return _bootstrap(panel, absolute=True, replicates=replicates, seed=seed, chunk_size=chunk_size)
