"""Methods to evaluate peptide-spectrum predictions."""

import torchmetrics
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassF1Score,
    MulticlassPrecision,
    MulticlassRecall,
)

from alphanovo.tokenizers import Alphabet
from alphanovo.utils.metrics import (
    AminoAcidMetric,
    MassAUC,
    MassER,
    MassMatchesPrecursor,
    MassPrecisionRecall,
    MassPrecisionRecallBatched,
    PeptideJaccard,
    PeptideJaccardCount,
    PeptideLevenshtein,
    PeptideRecovery,
    PrecursorMatchRate,
)


def get_batchable_metrics(  # noqa: PLR0913
    prefix: str,
    alphabet: Alphabet,
    max_len: int = 100,
    *,
    precursor_mass_tol: float,
    isotope_error_range: tuple[int, int],
    precursor_match_mode: str,
) -> dict[str, torchmetrics.Metric]:
    """Build peptide metrics that accumulate results across batches.

    Parameters
    ----------
    prefix : str
        Prefix to add to metric names to distinguish between training/validation/test.
    alphabet : Alphabet
        The alphabet object containing the mapping between tokens and indices.
    max_len : int, optional
        Expected maximum token sequence length for padding in mass-based metrics.
        The padding width expands to fit longer inputs, so sequences are never truncated.
    precursor_mass_tol : float
        Ppm tolerance for ppm-mode precursor matching.
    isotope_error_range : tuple[int, int]
        Inclusive isotope-error range used by the match-rate metric.
    precursor_match_mode : str
        Matching mode. ``'window'`` adds ``match_rate_window``, which requires
        an isolation window for each spectrum.

    Returns
    -------
    Dict[str, torchmetrics.Metric]
        Metrics keyed by prefixed names.
    """
    metrics: dict[str, torchmetrics.Metric] = {
        f"{prefix}/f1": AminoAcidMetric(
            metric_class=MulticlassF1Score,
            alphabet=alphabet,
            num_classes=len(alphabet.tokens),
            ignore_index=alphabet.padding_idx,
            average="micro",
        ),
        f"{prefix}/precision": AminoAcidMetric(
            metric_class=MulticlassPrecision,
            alphabet=alphabet,
            num_classes=len(alphabet.tokens),
            ignore_index=alphabet.padding_idx,
            average="micro",
        ),
        f"{prefix}/recall": AminoAcidMetric(
            metric_class=MulticlassRecall,
            alphabet=alphabet,
            num_classes=len(alphabet.tokens),
            ignore_index=alphabet.padding_idx,
            average="micro",
        ),
        f"{prefix}/acc": AminoAcidMetric(
            metric_class=MulticlassAccuracy,
            alphabet=alphabet,
            num_classes=len(alphabet.tokens),
            ignore_index=alphabet.padding_idx,
            average="micro",
        ),
        f"{prefix}/pep_acc": PeptideRecovery(alphabet=alphabet),
        f"{prefix}/editdist": PeptideLevenshtein(alphabet=alphabet),
        f"{prefix}/jaccard": PeptideJaccard(alphabet=alphabet),
        f"{prefix}/jaccardcount": PeptideJaccardCount(alphabet=alphabet),
        f"{prefix}/mass_er": MassER(alphabet=alphabet, max_len=max_len),
        f"{prefix}/mass_matches_precursor": MassMatchesPrecursor(alphabet=alphabet, max_len=max_len),
        f"{prefix}/mass_precision_recall_batched": MassPrecisionRecallBatched(alphabet=alphabet, max_len=max_len),
    }
    # Window match-rate requires a complete per-spectrum isolation window for every spectrum;
    # only emit it in window mode so ppm-mode validation/eval never requires windows.
    if precursor_match_mode == "window":
        metrics[f"{prefix}/match_rate_window"] = PrecursorMatchRate(
            alphabet,
            match_mode="window",
            precursor_mass_tol=precursor_mass_tol,
            isotope_error_range=isotope_error_range,
            max_len=max_len,
        )
    return metrics


def get_unbatchable_metrics(prefix: str, alphabet: Alphabet, max_len: int = 100) -> dict[str, torchmetrics.Metric]:
    """Build peptide metrics that require the full dataset.

    Parameters
    ----------
    prefix : str
        Prefix to add to metric names to distinguish between training/validation/test.
    alphabet : Alphabet
        The alphabet object containing the mapping between tokens and indices.
    max_len : int, optional
        Expected maximum token sequence length for padding in mass-based metrics.
        The padding width expands to fit longer inputs, so sequences are never truncated.

    Returns
    -------
    Dict[str, torchmetrics.Metric]
        Metrics keyed by prefixed names; call ``compute_unbatched()`` to score them.
    """
    return {
        f"{prefix}/mass_auc": MassAUC(alphabet=alphabet, max_len=max_len),
        f"{prefix}/mass_precision_recall": MassPrecisionRecall(alphabet=alphabet, max_len=max_len),
    }
