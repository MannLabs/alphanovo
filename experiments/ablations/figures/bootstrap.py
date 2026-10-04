"""Paired backbone-cluster intervals for spectrum-weighted peptide recall."""

from dataclasses import dataclass

import numpy as np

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


def _validate_panel(panel: PanelData, replicates: int, chunk_size: int) -> None:
    n_spectra = len(panel.spectrum_ids)
    if not n_spectra or panel.correctness.shape != (n_spectra, len(panel.variants)):
        raise ValueError("Panel correctness must cover every spectrum and variant.")
    if panel.correctness.dtype != np.bool_ or len(panel.backbone_ids) != n_spectra:
        raise ValueError("Panel must contain boolean correctness and one backbone per spectrum.")
    if len(set(panel.spectrum_ids)) != n_spectra or panel.reference not in panel.variants:
        raise ValueError("Panel requires unique spectrum IDs and its explicit reference.")
    if replicates < 2 or not 1 <= chunk_size <= 32:
        raise ValueError("Use at least two replicates and a chunk size from one to 32.")


def _interval(samples: np.ndarray, n_groups: int, *, reference: bool) -> tuple[float, float, str]:
    if reference:
        return 0.0, 0.0, "reference"
    if n_groups < 2:
        status = "insufficient_units"
    elif not np.isfinite(samples).all():
        status = "incomplete_support"
    elif np.ptp(samples) == 0:
        status = "degenerate"
    else:
        low, high = map(float, np.quantile(samples, [0.025, 0.975]))
        if low < high:
            return low, high, "estimable"
        status = "degenerate"
    return float("nan"), float("nan"), status


def _summary_rows(panel: PanelData, points: np.ndarray, draws: np.ndarray, n_groups: int) -> list[dict]:
    rows = []
    for column, variant in enumerate(panel.variants):
        low, high, status = _interval(draws[:, column], n_groups, reference=variant == panel.reference)
        rows.append(
            {
                "variant": variant,
                "panel": panel.name,
                "delta_pp": float(points[column]),
                "lower_pp": low,
                "upper_pp": high,
                "n_spectra": len(panel.spectrum_ids),
                "n_groups": n_groups,
                "status": status,
            }
        )
    return rows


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


def _resample(counts: np.ndarray, numerators: np.ndarray, *, replicates: int, seed: int, chunk_size: int) -> np.ndarray:
    n_groups = len(counts)
    draws = np.empty((replicates, numerators.shape[1]))
    rng = np.random.default_rng(seed)
    probabilities = np.full(n_groups, 1 / n_groups)
    for start in range(0, replicates, chunk_size):
        stop = min(start + chunk_size, replicates)
        weights = rng.multinomial(n_groups, probabilities, size=stop - start)
        if not np.all(weights.sum(axis=1) == n_groups):
            raise RuntimeError("Bootstrap multiplicities do not retain the full cluster draw size.")
        denominators = weights @ counts
        draws[start:stop] = (weights @ numerators) / denominators[:, None] * 100
    return draws


def paired_bootstrap(
    panel: PanelData, *, replicates: int = 2000, seed: int = 42, chunk_size: int = 32
) -> BootstrapResult:
    """Resample every observed backbone cluster with shared exact-size draws.

    Parameters
    ----------
    panel : PanelData
        Aligned per-spectrum successes and global reference backbone identities.
    replicates : int, default=2000
        Monte Carlo replicate count, independent of evaluation sample size.
    seed : int, default=42
        Resampling RNG seed; this does not create additional training seeds.
    chunk_size : int, default=32
        Bounded number of replicates materialized together.

    Returns
    -------
    BootstrapResult
        Full-data effects and paired percentile intervals conditional on the
        supplied trained checkpoints.
    """
    _validate_panel(panel, replicates, chunk_size)
    n_spectra = len(panel.spectrum_ids)
    groups, membership, counts = np.unique(panel.backbone_ids, return_inverse=True, return_counts=True)
    n_groups = len(groups)
    successes = np.zeros((n_groups, len(panel.variants)), dtype=np.int64)
    np.add.at(successes, membership, panel.correctness)
    baseline = panel.variants.index(panel.reference)
    differences = successes - successes[:, baseline, None]
    points = differences.sum(axis=0) / n_spectra * 100
    draws = _resample(counts, differences, replicates=replicates, seed=seed, chunk_size=chunk_size)
    return BootstrapResult(
        _summary_rows(panel, points, draws, n_groups), _metadata(panel, n_groups, replicates, seed), draws
    )


def _absolute_summary_rows(panel: PanelData, points: np.ndarray, draws: np.ndarray, n_groups: int) -> list[dict]:
    rows = []
    for column, variant in enumerate(panel.variants):
        low, high, status = _interval(draws[:, column], n_groups, reference=False)
        rows.append(
            {
                "variant": variant,
                "panel": panel.name,
                "recall_percent": float(points[column]),
                "lower_percent": low,
                "upper_percent": high,
                "n_spectra": len(panel.spectrum_ids),
                "n_groups": n_groups,
                "status": status,
                "is_reference": variant == panel.reference,
            }
        )
    return rows


def absolute_bootstrap(
    panel: PanelData, *, replicates: int = 2000, seed: int = 42, chunk_size: int = 32
) -> BootstrapResult:
    """Estimate absolute recall with shared full-size backbone-cluster draws.

    Parameters
    ----------
    panel : PanelData
        Aligned per-spectrum successes and global reference backbone identities.
    replicates : int, default=2000
        Monte Carlo replicate count, independent of evaluation sample size.
    seed : int, default=42
        Resampling RNG seed, independent of model training seeds.
    chunk_size : int, default=32
        Bounded number of replicates materialized together.

    Returns
    -------
    BootstrapResult
        Spectrum-weighted absolute recall in percent and paired percentile
        intervals for every checkpoint, including the declared reference.
    """
    _validate_panel(panel, replicates, chunk_size)
    groups, membership, counts = np.unique(panel.backbone_ids, return_inverse=True, return_counts=True)
    n_groups = len(groups)
    successes = np.zeros((n_groups, len(panel.variants)), dtype=np.int64)
    np.add.at(successes, membership, panel.correctness)
    points = successes.sum(axis=0) / len(panel.spectrum_ids) * 100
    draws = _resample(counts, successes, replicates=replicates, seed=seed, chunk_size=chunk_size)
    metadata = _metadata(panel, n_groups, replicates, seed)
    metadata["estimand"] = "spectrum_weighted_absolute_peptide_recall"
    return BootstrapResult(_absolute_summary_rows(panel, points, draws, n_groups), metadata, draws)
